//! Thin-I/O CPU reference contracts and CUDA parity. GPU work is queued by the caller.

use bitlearn::chem::{
    encode_addr_at, encode_ip, encode_opcode, eval_genome_trace_with_history_mode, BitPrediction,
    EvalStats, Opcode,
};
use bitlearn::config::{
    encode_width, Config, Device, BULK_START, INSN_STRIDE, IP_IDX, K_IN_IDX, K_OUT_IDX, LEN_IDX,
    MOTOR_BASE, MOTOR_BITS_MAX, SENSOR_BASE, SENSOR_BITS_MAX,
};
use bitlearn::data::BitSlice;
use bitlearn::eval::{
    evaluate_pop, evaluate_pop_cpu, evaluate_pop_cpu_cross_byte_ablated,
    evaluate_pop_cpu_cross_byte_l1, evaluate_pop_cross_byte_ablated, evaluate_pop_cross_byte_l1,
    evaluate_pop_windowed_cuda,
};
use bitlearn::fitness::AgentScore;
use bitlearn::genome::{birth, pair_distance, seeds};

fn insn(g: &mut [f32], word: usize, op: Opcode, d: usize, a: usize, b: usize) {
    let at = BULK_START + word * INSN_STRIDE;
    g[at..at + INSN_STRIDE].copy_from_slice(&[
        encode_opcode(op),
        encode_addr_at(d, at),
        encode_addr_at(a, at),
        encode_addr_at(b, at),
    ]);
}

fn reader(slot: usize, mutate_widths: bool, dirty_sensor: bool) -> Vec<f32> {
    let mut g = vec![0.5; 1024];
    g[IP_IDX] = encode_ip(BULK_START);
    // Deliberately maximal ports: thin mode must not use these.
    g[K_IN_IDX] = encode_width(SENSOR_BITS_MAX, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(MOTOR_BITS_MAX, MOTOR_BITS_MAX);
    g[900] = 1.0;
    insn(&mut g, 0, Opcode::Copy, MOTOR_BASE, SENSOR_BASE + slot, 0);
    let mut word = 1;
    if mutate_widths {
        insn(&mut g, word, Opcode::Copy, K_IN_IDX, SENSOR_BASE, 0);
        word += 1;
        insn(&mut g, word, Opcode::Copy, K_OUT_IDX, SENSOR_BASE, 0);
        word += 1;
    }
    if dirty_sensor {
        g[SENSOR_BASE + slot] = 1.0;
        insn(&mut g, word, Opcode::Copy, SENSOR_BASE + slot, 900, 0);
        word += 1;
    }
    insn(&mut g, word, Opcode::Halt, 0, BULK_START, 0);
    g
}

// A test-only tape explicitly constructs a one-step delay in writable state.
// No production organism receives this program.
fn delayed_reader(state: usize) -> Vec<f32> {
    let mut g = reader(0, false, false);
    g[state] = 0.25;
    insn(&mut g, 0, Opcode::Copy, MOTOR_BASE, state, 0);
    insn(&mut g, 1, Opcode::Copy, state, SENSOR_BASE, 0);
    insn(&mut g, 2, Opcode::Halt, 0, BULK_START, 0);
    g
}

fn config(device: Device) -> Config {
    Config {
        thin_io: true,
        device,
        parallel: false,
        ops_per_step: 128,
        hard_ops_budget: 1_000_000,
        ..Config::default()
    }
}

fn trace(g: &[f32], bytes: &[u8], masked: bool, cfg: &Config) -> (EvalStats, Vec<BitPrediction>) {
    eval_genome_trace_with_history_mode(
        g,
        &BitSlice { bytes },
        cfg.ops_per_step,
        cfg.eps,
        cfg.hard_ops_budget,
        masked,
        cfg.thin_io,
    )
}

#[test]
fn previous_bit_is_the_only_input_and_widths_cannot_change_emissions() {
    let bytes = [0b1010_0110, 0b1101_0011];
    let w = BitSlice { bytes: &bytes };
    let cfg = config(Device::Cpu);
    for mutate in [false, true] {
        let g = reader(0, mutate, false);
        let (stats, predictions) = trace(&g, &bytes, false, &cfg);
        assert_eq!(stats.n_steps, w.n_bits());
        assert_eq!(stats.n_bits, w.n_bits());
        assert_eq!(stats.ops_granted, cfg.ops_per_step * w.n_bits());
        assert_eq!(predictions.len(), w.n_bits());
        for (pos, prediction) in predictions.iter().enumerate() {
            let expected = if pos == 0 { 0.5 } else { w.bit(pos - 1) as f64 };
            assert_eq!(prediction.p, expected.clamp(cfg.eps, 1.0 - cfg.eps));
            assert_eq!(
                (
                    prediction.pos,
                    prediction.slot,
                    prediction.s_bits,
                    prediction.m_bits
                ),
                (pos, 0, 1, 1)
            );
        }
        let score = evaluate_pop_cpu(&[g], &w, &cfg).remove(0);
        assert_eq!(score.motor_sketch, stats.motor_sketch);
        assert_eq!(score.bpb, stats.bpb());
    }
}

#[test]
fn equal_prefixes_have_identical_predictions_through_first_divergent_target() {
    let cfg = config(Device::Cpu);
    let a = [0b1010_0000, 0];
    let b = [0b1010_1111, 255];
    let mut genomes = seeds::unseeded_population(12, 1024, 34);
    genomes.push(reader(0, true, true));
    for g in &genomes {
        let (_, left) = trace(g, &a, false, &cfg);
        let (_, right) = trace(g, &b, false, &cfg);
        for pos in 0..=4 {
            assert_eq!(left[pos].p, right[pos].p, "future leaked at {pos}");
        }
    }
    // A positive control distinguishes a causal path from an inert machine.
    let g = reader(0, false, false);
    let (_, left) = trace(&g, &a, false, &cfg);
    let (_, right) = trace(&g, &b, false, &cfg);
    assert_ne!(left[5].p, right[5].p);
    let (_, short) = trace(&g, &a[..1], false, &cfg);
    for pos in 0..8 {
        assert_eq!(short[pos].p, left[pos].p, "window length leaked at {pos}");
    }
}

#[test]
fn formerly_reserved_cells_can_carry_multi_step_program_state() {
    let cfg = config(Device::Cpu);
    let bytes = [0b1010_0110, 0b1101_0011];
    let w = BitSlice { bytes: &bytes };
    for state in (1..MOTOR_BASE).filter(|&i| i != SENSOR_BASE) {
        let g = delayed_reader(state);
        let (_, predictions) = trace(&g, &bytes, false, &cfg);
        let (_, masked) = trace(&g, &bytes, true, &cfg);
        assert_eq!(predictions[0].p, 0.25, "inherited state {state}");
        assert_eq!(predictions[1].p, 0.5, "initial absent input");
        for pos in 2..w.n_bits() {
            assert_eq!(
                predictions[pos].p,
                (w.bit(pos - 2) as f64).clamp(cfg.eps, 1.0 - cfg.eps),
                "state {state}, step {pos}"
            );
        }
        assert_eq!(masked[0].p, 0.25, "mask erased inherited state {state}");
        assert!(masked[1..].iter().all(|p| p.p == 0.5));
    }
}

#[test]
fn thin_birth_preserves_all_copied_information_except_ip_and_input() {
    let parent = seeds::unseeded_population(1, 1024, 712).remove(0);
    let cfg = Config {
        n_min: 1024,
        n_max: 1024,
        replication_ops: 0,
        birth_mutation_cells: 0.0,
        birth_heavy_tail_p: 0.0,
        birth_length_p: 0.0,
        ..config(Device::Cpu)
    };
    let mut rng = bitlearn::rng::stream_rng(83, 0);
    let (child, stats) = birth(&mut rng, &parent, None, &cfg);
    for i in 0..parent.len() {
        let expected = match i {
            IP_IDX => encode_ip(seeds::predict_entry(parent.len())),
            SENSOR_BASE => 0.5,
            _ => parent[i],
        };
        assert_eq!(child[i].to_bits(), expected.to_bits(), "cell {i}");
    }
    assert_eq!(stats.cells_before, 0);
    assert_eq!(stats.cells_after, 0);
    assert_eq!(pair_distance(&parent, &child, true).heritable_changed, 0);
}

#[test]
fn thin_birth_mutations_reach_all_and_only_heritable_cells_uniformly() {
    let parent = vec![0.5; 1024];
    let cfg = Config {
        n_min: parent.len(),
        n_max: parent.len(),
        replication_ops: 0,
        birth_mutation_cells: 1.0,
        birth_heavy_tail_p: 0.0,
        birth_mutation_jump_p: 0.0,
        birth_mutation_min_step: 0.1,
        birth_length_p: 0.0,
        ..config(Device::Cpu)
    };
    let mut rng = bitlearn::rng::stream_rng(715, 0);
    let mut hits = vec![0usize; parent.len()];
    for _ in 0..32_768 {
        let (child, stats) = birth(&mut rng, &parent, None, &cfg);
        assert_eq!(stats.mutation_events, 1);
        assert_eq!(stats.cells_after, 1);
        assert_eq!(pair_distance(&parent, &child, true).heritable_changed, 1);
        assert_eq!(child[IP_IDX], encode_ip(seeds::predict_entry(parent.len())));
        assert_eq!(child[SENSOR_BASE], 0.5);
        for i in 1..parent.len() {
            if child[i] != parent[i] {
                hits[i] += 1;
            }
        }
    }
    for (i, count) in hits.into_iter().enumerate() {
        if i == IP_IDX || i == SENSOR_BASE {
            assert_eq!(count, 0, "harness-owned cell {i}");
        } else {
            // Mean is about 32 hits. Broad bounds catch excluded cells or
            // an overweighted legacy region without pinning a random stream.
            assert!((8..=64).contains(&count), "cell {i}: {count} mutations");
        }
    }
}

#[test]
fn thin_chemistry_can_write_len_without_requesting_resize() {
    let mut parent = delayed_reader(SENSOR_BASE + 1);
    let re = seeds::replicate_entry(parent.len());
    parent[900] = 1.0;
    insn(
        &mut parent,
        (re - BULK_START) / INSN_STRIDE,
        Opcode::Copy,
        LEN_IDX,
        900,
        0,
    );
    let mut cfg = Config {
        n_min: parent.len(),
        n_max: 2048,
        replication_ops: 1,
        birth_mutation_cells: 0.0,
        birth_heavy_tail_p: 0.0,
        birth_length_p: 0.0,
        ..config(Device::Cpu)
    };
    let mut rng = bitlearn::rng::stream_rng(916, 0);
    let (child, stats) = birth(&mut rng, &parent, None, &cfg);
    assert_eq!(child.len(), parent.len());
    assert_eq!(child[LEN_IDX], 1.0);
    assert_eq!(stats.cells_before, 1);
    assert_eq!(stats.chem.insns, 1);

    // Removing the external LEN port does not remove physical length mutation.
    cfg.birth_length_p = 1.0;
    let (grown, stats) = birth(&mut rng, &parent, None, &cfg);
    assert!(stats.length_step_applied);
    assert!(grown.len() > parent.len() && grown.len() <= cfg.n_max);
    assert_eq!(grown[LEN_IDX], 1.0);
}

#[test]
fn input_mask_removes_the_entire_channel_including_byte_boundaries() {
    let cfg = config(Device::Cpu);
    let g = reader(0, true, true);
    let (_, masked) = trace(&g, &[255, 0], true, &cfg);
    let (_, other) = trace(&g, &[0, 255], true, &cfg);
    assert!(masked.iter().chain(&other).all(|p| p.p == 0.5));
    let w = BitSlice { bytes: &[255, 0] };
    let genomes = [g];
    let score = evaluate_pop_cpu_cross_byte_ablated(&genomes, &w, &cfg).remove(0);
    assert_eq!(score.bpb, 8.0);
    let l1 = evaluate_pop_cpu_cross_byte_l1(&genomes, &w, &cfg)[0];
    assert!((l1 - (15.0 / 16.0) * (0.5 - cfg.eps)).abs() < 1e-15);
}

#[test]
fn each_target_gets_a_fixed_offer_and_hard_budget_freezes_execution_not_scoring() {
    let mut cfg = config(Device::Cpu);
    cfg.ops_per_step = 1;
    cfg.hard_ops_budget = 3;
    let g = reader(0, false, false);
    let (stats, predictions) = trace(&g, &[0b1010_1010], false, &cfg);
    // COPY at t=0, HALT at t=1, COPY(previous=0) at t=2, then frozen.
    assert_eq!(predictions[0].p, 0.5);
    assert_eq!(predictions[1].p, 0.5);
    assert!(predictions[2..].iter().all(|p| p.p == cfg.eps));
    assert_eq!(stats.ops_executed, 3);
    assert_eq!(stats.ops_granted, 3);
    assert_eq!(stats.n_steps, 8);
    assert_eq!(stats.n_bits, 8);
}

#[test]
fn native_mode_retains_program_selected_emission_width() {
    let mut cfg = config(Device::Cpu);
    cfg.thin_io = false;
    let g = reader(0, false, false);
    let (stats, predictions) = trace(&g, &[255, 0], false, &cfg);
    assert_eq!(stats.n_steps, 1);
    assert_eq!(predictions.len(), 16);
    assert_eq!(predictions[15].slot, 15);
    assert_eq!(predictions[15].m_bits, MOTOR_BITS_MAX);
}

#[test]
fn unseeded_tapes_replay_without_planted_programs_or_fixed_ports() {
    let pop = seeds::unseeded_population(32, 1024, 73);
    assert_eq!(pop, seeds::unseeded_population(32, 1024, 73));
    assert_ne!(pop, seeds::unseeded_population(32, 1024, 74));
    let planted = seeds::seed_predictor_identity_replicator(1024);
    let code = BULK_START..BULK_START + seeds::predictor_words() * INSN_STRIDE;
    for g in &pop {
        assert!(g.iter().all(|v| (0.0..1.0).contains(v)));
        assert_ne!(g[code.clone()], planted[code.clone()]);
    }
    // All formerly reserved defaults must vary across organisms, not merely bulk.
    for cell in 1..BULK_START {
        assert!(
            pop[1..].iter().any(|g| g[cell] != pop[0][cell]),
            "fixed cell {cell}"
        );
    }
    let mut rng = bitlearn::rng::stream_rng(91, 0);
    let random = seeds::init_population(&mut rng, 128, 1024, 0.0, 0.0, 6);
    assert!(random
        .iter()
        .all(|g| g[code.clone()] != planted[code.clone()]));
}

fn gpu_ok<T>(result: anyhow::Result<T>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) if format!("{error:#}").contains("CUDA_ERROR_OUT_OF_MEMORY") => {
            assert!(
                std::env::var_os("BITLEARN_REQUIRE_CUDA").is_none(),
                "CUDA required for this verification job: {error:#}"
            );
            eprintln!("skip thin VM parity: CUDA is busy ({error:#})");
            None
        }
        Err(error) => panic!("thin VM CUDA evaluation failed: {error:#}"),
    }
}

fn parity(cpu: &[AgentScore], gpu: &[AgentScore]) {
    assert_eq!(cpu.len(), gpu.len());
    for (c, g) in cpu.iter().zip(gpu) {
        assert_eq!(c.n_steps, g.n_steps);
        assert_eq!(c.n_pred, g.n_pred);
        assert_eq!(c.ops_executed, g.ops_executed);
        assert_eq!(c.ops_granted, g.ops_granted);
        assert_eq!(c.motor_sketch.to_bits(), g.motor_sketch.to_bits());
        assert!((c.bpb - g.bpb).abs() < 1e-9);
        assert!(
            (c.description_bits - g.description_bits).abs()
                < 1e-9 * c.description_bits.abs().max(1.0)
        );
    }
}

#[test]
fn cuda_matches_thin_reference_and_full_input_intervention() {
    if !bitlearn::eval::cuda_available() {
        assert!(
            std::env::var_os("BITLEARN_REQUIRE_CUDA").is_none(),
            "CUDA required for this verification job"
        );
        eprintln!("skip thin VM parity: no CUDA device");
        return;
    }
    let mut genomes = seeds::unseeded_population(12, 1024, 90);
    genomes.push(reader(0, true, true));
    genomes.extend((1..SENSOR_BITS_MAX).map(|slot| reader(slot, false, true)));
    genomes.extend(
        (1..MOTOR_BASE)
            .filter(|&i| i != SENSOR_BASE)
            .map(delayed_reader),
    );
    let w = BitSlice {
        bytes: &[0b1010_0000, 0b1111_0011, 0, 255],
    };
    let cpu_cfg = config(Device::Cpu);
    let gpu_cfg = config(Device::Cuda);
    let cpu = evaluate_pop_cpu(&genomes, &w, &cpu_cfg);
    let Some(gpu) = gpu_ok(evaluate_pop(&genomes, &w, &gpu_cfg)) else {
        return;
    };
    parity(&cpu, &gpu);
    let cpu_masked = evaluate_pop_cpu_cross_byte_ablated(&genomes, &w, &cpu_cfg);
    let Some(gpu_masked) = gpu_ok(evaluate_pop_cross_byte_ablated(&genomes, &w, &gpu_cfg)) else {
        return;
    };
    parity(&cpu_masked, &gpu_masked);
    let cpu_l1 = evaluate_pop_cpu_cross_byte_l1(&genomes, &w, &cpu_cfg);
    let Some(gpu_l1) = gpu_ok(evaluate_pop_cross_byte_l1(&genomes, &w, &gpu_cfg)) else {
        return;
    };
    for (c, g) in cpu_l1.iter().zip(&gpu_l1) {
        assert!((c - g).abs() < 1e-12);
    }

    let capped_cpu = Config {
        ops_per_step: 1,
        hard_ops_budget: 3,
        ..cpu_cfg
    };
    let capped_gpu = Config {
        device: Device::Cuda,
        ..capped_cpu.clone()
    };
    let cpu = evaluate_pop_cpu(&genomes, &w, &capped_cpu);
    let Some(gpu) = gpu_ok(evaluate_pop(&genomes, &w, &capped_gpu)) else {
        return;
    };
    parity(&cpu, &gpu);
}

fn serial_windowed(
    genomes: &[Vec<f32>],
    bytes: &[u8],
    window_bytes: usize,
    cfg: &Config,
    masked: bool,
) -> Vec<f64> {
    let mut total = vec![0.0; genomes.len()];
    for bytes in bytes.chunks(window_bytes) {
        let life_cfg = Config {
            hard_ops_budget: cfg.ops_per_step * bytes.len() * 8,
            ..cfg.clone()
        };
        let stream = BitSlice { bytes };
        let scores = if masked {
            evaluate_pop_cross_byte_ablated(genomes, &stream, &life_cfg)
        } else {
            evaluate_pop(genomes, &stream, &life_cfg)
        }
        .expect("serial window evaluation");
        for (sum, score) in total.iter_mut().zip(scores) {
            *sum += score.bpb * bytes.len() as f64;
        }
    }
    for sum in &mut total {
        *sum /= bytes.len() as f64;
    }
    total
}

#[test]
fn windowed_cuda_rejects_undefined_lives() {
    let cfg = config(Device::Cuda);
    assert!(evaluate_pop_windowed_cuda(&[], &[1], 0, &cfg, false).is_err());
    assert!(evaluate_pop_windowed_cuda(&[], &[], 1, &cfg, false).is_err());
    let zero_offer = Config {
        ops_per_step: 0,
        ..cfg
    };
    assert!(evaluate_pop_windowed_cuda(&[], &[1], 1, &zero_offer, false).is_err());
}

#[test]
#[ignore = "requires a CUDA device; run through mlq with --include-ignored"]
fn windowed_cuda_matches_serial_gpu_and_cpu_for_ragged_independent_lives() {
    let bytes = (0u8..35)
        .map(|i| i.wrapping_mul(73) ^ 0xa5)
        .collect::<Vec<_>>();
    let mut genomes = seeds::unseeded_population(3, 1024, 617);
    genomes.push(reader(0, true, true));
    genomes.push(reader(SENSOR_BITS_MAX - 1, true, true));
    genomes.push(reader(0, false, true));
    genomes[0].resize(BULK_START, 0.5);
    genomes[1].resize(1053, 0.5);
    genomes[2].resize(3001, 0.5);
    genomes[4].resize(2049, 0.5);
    // Native emission width changes at runtime; tails can truncate emissions.
    genomes[4][K_OUT_IDX] = encode_width(13, MOTOR_BITS_MAX);
    for thin_io in [false, true] {
        let cfg = Config {
            thin_io,
            // Intentionally unrelated: windowed evaluation derives each life
            // budget rather than accidentally sharing this caller budget.
            hard_ops_budget: 1,
            ..config(Device::Cuda)
        };
        let cpu_cfg = Config {
            device: Device::Cpu,
            ..cfg.clone()
        };
        for masked in [false, true] {
            for window_bytes in [1, 7, 17, bytes.len(), bytes.len() + 11] {
                let gpu = evaluate_pop_windowed_cuda(&genomes, &bytes, window_bytes, &cfg, masked)
                    .expect("windowed CUDA must not skip or fall back");
                let serial = serial_windowed(&genomes, &bytes, window_bytes, &cfg, masked);
                let cpu = serial_windowed(&genomes, &bytes, window_bytes, &cpu_cfg, masked);
                assert_eq!(gpu.len(), genomes.len());
                for (i, ((actual, serial), cpu)) in gpu.iter().zip(&serial).zip(&cpu).enumerate() {
                    assert_eq!(
                        actual.to_bits(), serial.to_bits(),
                        "serial GPU genome={i} thin={thin_io} masked={masked} window={window_bytes}"
                    );
                    assert!(
                        (actual - cpu).abs() < 1e-9,
                        "CPU genome={i} thin={thin_io} masked={masked} window={window_bytes}: {actual} != {cpu}"
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a CUDA device; run through mlq with --include-ignored"]
fn windowed_cuda_preserves_order_across_workspace_batches_and_reuse() {
    // More than the largest active-life batch. A one-byte life isolates
    // mutable sensor/port/IP state while keeping serial GPU reference cheap.
    let bytes = (0..1025).map(|i| (i * 73 + 19) as u8).collect::<Vec<_>>();
    let mut genomes = (0..65)
        .map(|i| {
            let mut g = reader(0, true, true);
            g[900] = (i as f32 + 0.5) / 65.0;
            insn(&mut g, 0, Opcode::Avg, MOTOR_BASE, SENSOR_BASE, 900);
            g
        })
        .collect::<Vec<_>>();
    let cfg = config(Device::Cuda);
    let cpu_cfg = config(Device::Cpu);
    for (bytes, window_bytes) in [(bytes.as_slice(), 1), (&bytes[..19], 9)] {
        let gpu = evaluate_pop_windowed_cuda(&genomes, bytes, window_bytes, &cfg, false)
            .expect("batched windowed CUDA");
        let serial = serial_windowed(&genomes, bytes, window_bytes, &cfg, false);
        let cpu = serial_windowed(&genomes, bytes, window_bytes, &cpu_cfg, false);
        for ((actual, serial), cpu) in gpu.iter().zip(&serial).zip(&cpu) {
            assert_eq!(actual.to_bits(), serial.to_bits());
            assert!((actual - cpu).abs() < 1e-9);
        }
        if window_bytes == 1 {
            // Changing original order and source values must be reflected on
            // reuse even though device buffers retain their larger capacity.
            genomes.reverse();
            genomes[0][900] = 0.3;
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires real CUDA; run via mlq with --include-ignored"]
fn raw_loss_specialization_preserves_predictions_and_retired_work() {
    let mut genomes = seeds::unseeded_population(40, 1024, 921);
    genomes.extend([
        reader(0, true, true),
        reader(167, false, true),
        delayed_reader(SENSOR_BASE + 1),
        bitlearn::genome::online_chain_scaffold(2048, 0.04),
        bitlearn::genome::cross_byte_chain_scaffold(9184, 0.12),
    ]);
    let bytes = b"same interpreter; trace side effects must not affect its execution";
    let window = BitSlice { bytes };
    let mut cfg = config(Device::Cuda);
    for thin in [false, true] {
        cfg.thin_io = thin;
        for budget in [1, 128 * window.n_bits()] {
            cfg.hard_ops_budget = budget;
            for mask in [false, true] {
                let full = if mask {
                    evaluate_pop_cross_byte_ablated(&genomes, &window, &cfg).unwrap()
                } else {
                    evaluate_pop(&genomes, &window, &cfg).unwrap()
                };
                let raw =
                    bitlearn::eval::evaluate_pop_raw_cuda(&genomes, &window, &cfg, mask).unwrap();
                assert_eq!(raw.len(), full.len());
                for (raw, full) in raw.iter().zip(full) {
                    assert_eq!(raw.bpb, full.bpb, "raw specialization changed a prediction");
                    assert_eq!(
                        raw.work, full.ops_executed as u64,
                        "raw specialization changed execution"
                    );
                }
            }
        }
    }
}
