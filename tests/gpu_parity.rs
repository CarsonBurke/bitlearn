//! CPU vs CUDA score parity (skipped softly if CUDA unavailable).

use bitlearn::chem::isa::{encode_addr_at, encode_ip, encode_opcode, Opcode};
use bitlearn::chem::{binary_nll_bits, block_mac_cost, Machine};
use bitlearn::config::{
    encode_width, Config, Device, BULK_START, IP_IDX, K_IN_IDX, K_OUT_IDX, K_TILE, MOTOR_BASE,
    MOTOR_BITS_MAX, SENSOR_BASE, SENSOR_BITS_MAX,
};
use bitlearn::data::{BitSlice, ByteStream};
use bitlearn::eval::{
    evaluate_pop, evaluate_pop_cpu, evaluate_pop_cpu_cross_byte_ablated,
    evaluate_pop_cpu_cross_byte_l1, evaluate_pop_cross_byte_ablated, evaluate_pop_cross_byte_l1,
};
use bitlearn::genome::init_population;
use bitlearn::rng::stream_rng;

/// Lanes the hand-built fixtures wire up: one byte's worth of stream bits.
///
/// The substrate emits raw bits and the emission length is the program's own
/// choice, so a fixture has to *pick* one. Eight is the width at which a step
/// covers exactly one byte, which keeps the arithmetic checkable by hand — but
/// nothing in the chemistry privileges it, and the fuzz fixtures below sweep
/// widths that are not byte-aligned precisely because nothing does.
const LANES: usize = 8;

/// Is there a GPU here at all? Cheap pre-check so a CPU-only machine skips
/// before doing any work.
#[must_use]
fn gpu_or_skip(what: &str) -> bool {
    if bitlearn::eval::cuda_available() {
        return true;
    }
    eprintln!("skip {what}: no CUDA device on this machine");
    false
}

/// Unwrap a device result, skipping only when the GPU is *unavailable* rather
/// than wrong.
///
/// `Device::Cuda` no longer falls back to CPU (see `eval::evaluate_pop`),
/// which is what makes these tests mean anything: under the old fallback a
/// missing device, an OOM, a PTX arch mismatch or a launch error all produced a
/// CPU result that the test then compared against another CPU result and passed
/// green — silently testing nothing exactly when the GPU path was broken.
///
/// So the default here is `panic!`. The one carve-out is
/// `CUDA_ERROR_OUT_OF_MEMORY`: this repo runs its GPU work through `mlq`, and a
/// queued evolve holding the card makes every allocation here fail for reasons
/// that say nothing about correctness. That is "come back later", not "the
/// kernel is wrong", and it is the only error treated that way.
fn gpu_ok<T>(what: &str, r: anyhow::Result<T>) -> Option<T> {
    match r {
        Ok(v) => Some(v),
        Err(e) if format!("{e:#}").contains("CUDA_ERROR_OUT_OF_MEMORY") => {
            eprintln!("skip {what}: GPU is busy ({e:#})");
            None
        }
        Err(e) => panic!("{what}: CUDA failed on a present device: {e:#}"),
    }
}

fn cfg_dev(device: Device) -> Config {
    Config {
        // `n_min` is the shipped floor: an absolute operand names any cell in
        // `ADDR_ABS_WINDOW`, so on a shorter tape part of that window dangles
        // for reasons that have nothing to do with the program — a parity
        // fixture there is not the regime the run is in.
        n_init: 1024,
        n_min: 1024,
        n_max: 2048,
        hard_ops_budget: 1_000_000,
        ops_per_step: 0,
        device,
        parallel: false,
        analytics_every: 0,
        chain_low5_seed_share: 0.0,
        ..Config::default()
    }
}

/// The bpb a motor whose every scored lane sits at `p` would earn on `w`.
///
/// The hand-built fixtures below drive all their lanes to one known value, so
/// this is the exact score they must produce — a stronger statement than "not
/// the value an untouched p=0.5 motor would leave", and it catches a backend
/// that reaches the score with the *wrong* arithmetic as well as one that does
/// not reach it at all.
fn uniform_lane_bpb(w: &BitSlice<'_>, p: f64) -> f64 {
    let nll: f64 = (0..w.n_bits()).map(|i| binary_nll_bits(w.bit(i), p)).sum();
    nll / w.n_bytes() as f64
}

/// Description bits must agree across backends. The role masks are integer
/// state, so the only permissible slack is `log2` libm rounding — one ulp per
/// cell, summed — which a 1e-9 relative bound covers with orders to spare.
/// Exact equality is deliberately not asserted; requiring it would pin two
/// libm implementations to each other.
fn assert_description_parity(
    cpu: &[bitlearn::fitness::AgentScore],
    gpu: &[bitlearn::fitness::AgentScore],
    what: &str,
) {
    let mut max_rel = 0.0f64;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let (dc, dg) = (c.description_bits, g.description_bits);
        let rel = (dc - dg).abs() / dc.abs().max(1.0);
        max_rel = max_rel.max(rel);
        assert!(rel < 1e-9, "{what} agent {i}: cpu_desc={dc} gpu_desc={dg}");
    }
    eprintln!("{what}: max_rel_desc_diff={max_rel:.3e}");
}

/// Behavior fingerprints must agree across backends **bit-exactly** —
/// `n_steps` is integer state, and `motor_sketch` is pure integer-hash weights
/// times the same eps-clamped `p` the likelihood uses, accumulated in the same
/// order with contraction disabled on the device (`__dadd_rn`/`__dmul_rn`).
/// No libm enters, so unlike bpb there is no rounding to forgive. The QD causal
/// descriptor has its own paired-L1 parity assertion below.
fn assert_behavior_parity(
    cpu: &[bitlearn::fitness::AgentScore],
    gpu: &[bitlearn::fitness::AgentScore],
    what: &str,
) {
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        assert_eq!(c.n_steps, g.n_steps, "{what} agent {i}: n_steps mismatch");
        assert!(
            c.motor_sketch.to_bits() == g.motor_sketch.to_bits(),
            "{what} agent {i}: cpu_sketch={:?} gpu_sketch={:?} (must be bit-exact)",
            c.motor_sketch,
            g.motor_sketch
        );
    }
}

#[test]
fn cuda_matches_cpu_on_small_batch() {
    if !gpu_or_skip("cuda_matches_cpu_on_small_batch") {
        return;
    }
    let mut rng = stream_rng(7, 0);
    let genomes = init_population(&mut rng, 16, 512, 0.7, 0.0, 4);
    let stream = ByteStream::from_str(&"The quick brown fox jumps. ".repeat(8));
    let sl = stream.slice(0, stream.n_cp());
    let cpu_cfg = cfg_dev(Device::Cpu);
    let gpu_cfg = cfg_dev(Device::Cuda);

    let cpu = evaluate_pop_cpu(&genomes, &sl, &cpu_cfg);
    let Some(gpu) = gpu_ok(
        "cuda_matches_cpu_on_small_batch",
        evaluate_pop(&genomes, &sl, &gpu_cfg),
    ) else {
        return;
    };

    assert_eq!(cpu.len(), gpu.len());
    let mut max_abs = 0.0f64;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        let d = (c.bpb - g.bpb).abs();
        max_abs = max_abs.max(d);
        assert!(
            d < 1e-3 || (c.bpb.is_infinite() && g.bpb.is_infinite()),
            "agent {i}: cpu_bpb={} gpu_bpb={} diff={d}",
            c.bpb,
            g.bpb
        );
        assert_eq!(c.ops_executed, g.ops_executed, "agent {i} ops mismatch");
        assert_eq!(c.ops_granted, g.ops_granted, "agent {i} granted mismatch");
        assert_eq!(c.n_pred, g.n_pred, "agent {i} n_pred mismatch");
        // The fixture must actually exercise the charge: every live organism
        // reads at least the harness cells before writing them.
        assert!(
            c.description_bits > 0.0,
            "agent {i}: free parameters on CPU"
        );
    }
    assert_description_parity(&cpu, &gpu, "small_batch");
    assert_behavior_parity(&cpu, &gpu, "small_batch");
    // A sketch of all-zero would mean the term never reached the kernel.
    assert!(
        cpu.iter().any(|s| s.motor_sketch != 0.0),
        "no organism produced a nonzero sketch — the fixture cannot verify it"
    );
    eprintln!("cuda parity max_abs_bpb_diff={max_abs:.6e}");
    assert!(genomes[0].len() >= BULK_START);
}

/// The chain-rule reference tape is the first organism whose **instruction
/// operand cells change during life**: every step it computes an address value
/// and stores it into the `src_a` slot of its own load instruction, and the
/// next dispatch of that instruction must decode the freshly written cell. Both
/// interpreters claim to fetch operands from the live tape; this is the fixture
/// where an interpreter that caches decoded operands, or rounds the address
/// arithmetic differently, actually diverges. The random-population fixtures
/// cannot catch that — a random tape's pokes land on junk whose misdecoding is
/// indistinguishable from noise.
#[test]
fn chain_rule_tape_agrees_across_backends() {
    use bitlearn::genome::reference::{chain_rule_unigram, ChainFit};

    if !gpu_or_skip("chain_rule_tape_agrees_across_backends") {
        return;
    }
    let stream =
        ByteStream::from_str(&"le café 日本 abracadabra, une phrase répétée 0123 ".repeat(40));
    let sl = stream.slice(0, stream.n_cp());
    let fit = ChainFit::from_window(&sl);
    let genomes = vec![chain_rule_unigram(1024, &fit)];
    // At **shipping physics**, unlike the other fixtures here: `cfg_dev`'s
    // auto-derived share lands in the mid-50s on a window this size, below the
    // 64-unit floor `Config::validate` enforces. The share is what decides how
    // many of the 17 words run before the step ends, and a body cut mid-descent
    // is exactly where a backend could disagree — so this one pins the real
    // 128-unit allowance and a budget that covers the whole window.
    let with_share = |device| Config {
        ops_per_step: 128,
        hard_ops_budget: 128 * sl.n_bits(),
        ..cfg_dev(device)
    };
    let cpu_cfg = with_share(Device::Cpu);
    let gpu_cfg = with_share(Device::Cuda);

    let cpu = evaluate_pop_cpu(&genomes, &sl, &cpu_cfg);
    let Some(gpu) = gpu_ok(
        "chain_rule_tape_agrees_across_backends",
        evaluate_pop(&genomes, &sl, &gpu_cfg),
    ) else {
        return;
    };

    // The CPU side must be running the construction, not merely agreeing with
    // the GPU about something broken: the emitted chain must reproduce the
    // analytic fit, in-sample.
    let want = fit.bpb(&sl, cpu_cfg.eps);
    assert!(
        (cpu[0].bpb - want).abs() < 1e-4,
        "cpu tape scored {}, analytic chain rule {want}",
        cpu[0].bpb
    );
    assert!(
        (cpu[0].bpb - gpu[0].bpb).abs() < 1e-6,
        "cpu_bpb={} gpu_bpb={}",
        cpu[0].bpb,
        gpu[0].bpb
    );
    assert_eq!(cpu[0].ops_executed, gpu[0].ops_executed, "ops mismatch");
    assert_eq!(cpu[0].n_pred, gpu[0].n_pred, "n_pred mismatch");
    assert_description_parity(&cpu, &gpu, "chain_rule_tape");
    assert_behavior_parity(&cpu, &gpu, "chain_rule_tape");
}

/// Pin the compact history-ready scaffold and its lag-8 positive control on the
/// actual device kernel, including full-width sensor injection and indirect
/// table writes.
#[test]
fn adaptive_chain_tape_agrees_across_backends() {
    use bitlearn::genome::{lag8_chain_reference, online_chain_scaffold};

    if !gpu_or_skip("adaptive_chain_tape_agrees_across_backends") {
        return;
    }
    let stream =
        ByteStream::from_str(&"le café 日本 abracadabra, une phrase répétée 0123 ".repeat(40));
    let sl = stream.slice(0, stream.n_cp());
    let genomes = vec![
        online_chain_scaffold(1024, 0.04),
        lag8_chain_reference(1024, 0.04),
    ];
    let with_share = |device| Config {
        ops_per_step: 128,
        hard_ops_budget: 128 * sl.n_bits(),
        ..cfg_dev(device)
    };
    let cpu = evaluate_pop_cpu(&genomes, &sl, &with_share(Device::Cpu));
    let Some(gpu) = gpu_ok(
        "adaptive_chain_tape_agrees_across_backends",
        evaluate_pop(&genomes, &sl, &with_share(Device::Cuda)),
    ) else {
        return;
    };

    for score in &cpu {
        assert!(score.bpb < 8.0, "fixture did not learn: {}", score.bpb);
    }
    assert!(
        (cpu[0].bpb - gpu[0].bpb).abs() < 1e-6,
        "cpu_bpb={} gpu_bpb={}",
        cpu[0].bpb,
        gpu[0].bpb
    );
    assert_eq!(cpu[0].ops_executed, gpu[0].ops_executed, "ops mismatch");
    assert_eq!(cpu[0].n_pred, gpu[0].n_pred, "n_pred mismatch");
    assert_description_parity(&cpu, &gpu, "adaptive_chain_tape");
    assert_behavior_parity(&cpu, &gpu, "adaptive_chain_tape");

    let cpu_ablated = evaluate_pop_cpu_cross_byte_ablated(&genomes, &sl, &with_share(Device::Cpu));
    let Some(gpu_ablated) = gpu_ok(
        "adaptive_chain_causal_ablation_agrees_across_backends",
        evaluate_pop_cross_byte_ablated(&genomes, &sl, &with_share(Device::Cuda)),
    ) else {
        return;
    };
    assert_description_parity(&cpu_ablated, &gpu_ablated, "adaptive_chain_ablated");
    assert_behavior_parity(&cpu_ablated, &gpu_ablated, "adaptive_chain_ablated");

    let cpu_l1 = evaluate_pop_cpu_cross_byte_l1(&genomes, &sl, &with_share(Device::Cpu));
    let Some(gpu_l1) = gpu_ok(
        "adaptive_chain_causal_l1_agrees_across_backends",
        evaluate_pop_cross_byte_l1(&genomes, &sl, &with_share(Device::Cuda)),
    ) else {
        return;
    };
    assert_eq!(cpu_l1[0], 0.0, "within-byte learner must be invariant");
    assert_eq!(gpu_l1[0], 0.0, "CUDA within-byte learner must be invariant");
    assert!(cpu_l1[1] > 1e-7, "lag-8 control must react causally");
    for (i, (c, g)) in cpu_l1.iter().zip(&gpu_l1).enumerate() {
        assert!(
            (c - g).abs() < 1e-12,
            "causal L1 agent {i}: cpu={c} gpu={g}"
        );
    }
}

#[test]
fn auto_device_returns_finite() {
    let mut rng = stream_rng(1, 1);
    let genomes = init_population(&mut rng, 8, 512, 0.5, 0.0, 3);
    let stream = ByteStream::from_str("hello world!!!!");
    let sl = stream.slice(0, stream.n_cp());
    let cfg = cfg_dev(Device::Auto);
    let scores = evaluate_pop(&genomes, &sl, &cfg).unwrap();
    assert!(scores
        .iter()
        .all(|s| s.bpb.is_finite() || s.bpb.is_infinite()));
}

/// Deterministic BLOCK_MAC: CPU vs CUDA with efficiency-weighted cost.
#[test]
fn block_mac_cpu_cuda_tile_parity() {
    if !gpu_or_skip("block_mac_cpu_cuda_tile_parity") {
        return;
    }
    let k = K_TILE;
    let tile = k * k;
    // The MAC must write **into the motor patch**, otherwise `bpb` is identical
    // no matter what the GPU computes and this test only ever covered
    // `block_mac_cost`. Scored motor lanes are MOTOR_BASE..MOTOR_BASE+LANES,
    // which sit inside this tile, so any tile-arithmetic divergence moves bpb.
    let c_base = MOTOR_BASE;
    let a_base = ((c_base + tile + k - 1) / k) * k;
    let b_base = a_base + tile;
    let insn_at = b_base + tile;
    let jmp_at = insn_at + 4;
    let n = jmp_at + 8;
    assert!(n > insn_at + 4);
    // Disjoint tiles, and A/B aligned so only C's offset drives the waste factor.
    assert!(c_base + tile <= a_base && a_base + tile <= b_base);

    let mut g = vec![0.0f32; n];
    g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(LANES, MOTOR_BITS_MAX);
    // Centered MAC: a'=+1, b'=−0.5 → dot = −k/2 → ΔC = −0.5. Start C high enough
    // that the result lands strictly inside [0,1], so the clamp cannot mask a
    // CPU/GPU arithmetic divergence.
    for i in 0..tile {
        g[a_base + i] = 1.0;
        g[b_base + i] = 0.25;
        g[c_base + i] = 0.9;
    }
    g[insn_at] = encode_opcode(Opcode::BlockMac);
    g[insn_at + 1] = encode_addr_at(c_base, insn_at);
    g[insn_at + 2] = encode_addr_at(a_base, insn_at);
    g[insn_at + 3] = encode_addr_at(b_base, insn_at);
    g[jmp_at] = encode_opcode(Opcode::Jmp);
    g[jmp_at + 1] = encode_addr_at(0, jmp_at);
    g[jmp_at + 2] = encode_addr_at(jmp_at, jmp_at);
    g[jmp_at + 3] = encode_addr_at(0, jmp_at);
    g[IP_IDX] = encode_ip(insn_at);

    let cost = block_mac_cost(n, a_base, b_base, c_base);
    let mut m = Machine::from_genome(&g, cost);
    assert_eq!(m.run_ops(cost), cost);
    for i in 0..tile {
        assert!(
            (m.c[c_base + i] - 0.4).abs() < 1e-5,
            "cpu C[{i}]={}",
            m.c[c_base + i]
        );
    }

    // One byte, one step: the whole life is a single emission, so the MAC's
    // share is the whole budget and every scored lane reads the tile result.
    // (Split across two steps the first would score the *pre-MAC* motor, and
    // the expected bpb would stop being a single clean number.)
    let stream = ByteStream::from_str("a");
    let sl = stream.slice(0, stream.n_cp());
    // The allowance is `hard_ops_budget / n_bits` per step, so the budget has to
    // be scaled by the window's bit count for one step to afford the tile op.
    let budget = (cost + 32) * sl.n_bits();
    let mut cfg_cpu = cfg_dev(Device::Cpu);
    cfg_cpu.hard_ops_budget = budget;
    cfg_cpu.n_init = n;
    cfg_cpu.n_min = n;
    cfg_cpu.n_max = n.max(512);
    let mut cfg_gpu = cfg_dev(Device::Cuda);
    cfg_gpu.hard_ops_budget = budget;
    cfg_gpu.n_init = n;
    cfg_gpu.n_min = n;
    cfg_gpu.n_max = n.max(512);

    let genomes = vec![g];
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cfg_cpu);
    let Some(gpu) = gpu_ok(
        "block_mac_cpu_cuda_tile_parity",
        evaluate_pop(&genomes, &sl, &cfg_gpu),
    ) else {
        return;
    };
    assert_eq!(cpu[0].ops_executed, gpu[0].ops_executed);
    // Guard that bpb is actually a function of the tile result: all LANES
    // scored lanes end at 0.4, so bpb must be exactly that BNLL — not the 8.0
    // a no-op MAC would leave behind on an untouched p=0.5 motor.
    let want = uniform_lane_bpb(&sl, 0.4);
    assert!(
        (cpu[0].bpb - want).abs() < 1e-4,
        "bpb={} but every scored lane ends at 0.4, which is {want} — the MAC is \
         not reaching the score",
        cpu[0].bpb
    );
    assert!(
        (cpu[0].bpb - gpu[0].bpb).abs() < 1e-4
            || (cpu[0].bpb.is_infinite() && gpu[0].bpb.is_infinite()),
        "cpu_bpb={} gpu_bpb={}",
        cpu[0].bpb,
        gpu[0].bpb
    );
    assert!(
        cpu[0].ops_executed >= cost,
        "ops={} cost={}",
        cpu[0].ops_executed,
        cost
    );
}

/// The CUDA sensor patch is a virtual per-step overlay: program writes must
/// override it immediately, including when those writes construct executable
/// instruction words inside the patch. This fixture builds `Copy motor <-
/// injected_sensor` plus its trailing `Halt` in sensor cells 4..11 on every
/// step, then jumps into them. It therefore covers injected reads, scalar
/// sensor writes, opcode/operand fetch from dirty sensor cells, and the reset of
/// those dirty cells at the following step.
#[test]
fn virtual_sensor_self_modifying_code_cpu_cuda_parity() {
    if !gpu_or_skip("virtual_sensor_self_modifying_code_cpu_cuda_parity") {
        return;
    }

    let prog = BULK_START;
    let jmp_at = prog + 8 * 4;
    let constants = jmp_at + 4;
    let n = 1024;
    let mut g = vec![0.5f32; n];
    g[K_IN_IDX] = encode_width(SENSOR_BITS_MAX, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
    g[IP_IDX] = encode_ip(prog);

    // Raw cells of two instructions as they must decode in their eventual
    // sensor-patch frames. Source slot 100 is old enough to exercise both the
    // absent prefix and real injected history over this stream.
    let planted = [
        encode_opcode(Opcode::Copy),
        encode_addr_at(MOTOR_BASE, SENSOR_BASE),
        encode_addr_at(SENSOR_BASE + 100, SENSOR_BASE),
        encode_addr_at(0, SENSOR_BASE),
        encode_opcode(Opcode::Halt),
        encode_addr_at(0, SENSOR_BASE + 4),
        encode_addr_at(prog, SENSOR_BASE + 4),
        encode_addr_at(0, SENSOR_BASE + 4),
    ];
    for (k, &value) in planted.iter().enumerate() {
        g[constants + k] = value;
        let at = prog + k * 4;
        g[at] = encode_opcode(Opcode::Copy);
        g[at + 1] = encode_addr_at(SENSOR_BASE + k, at);
        g[at + 2] = encode_addr_at(constants + k, at);
        g[at + 3] = encode_addr_at(0, at);
    }
    g[jmp_at] = encode_opcode(Opcode::Jmp);
    g[jmp_at + 1] = encode_addr_at(0, jmp_at);
    g[jmp_at + 2] = encode_addr_at(SENSOR_BASE, jmp_at);
    g[jmp_at + 3] = encode_addr_at(0, jmp_at);

    let stream =
        ByteStream::from_str("virtual sensors must preserve self modifying execution across steps");
    let sl = stream.slice(0, stream.n_cp());
    let mut cpu_cfg = cfg_dev(Device::Cpu);
    let mut gpu_cfg = cfg_dev(Device::Cuda);
    for c in [&mut cpu_cfg, &mut gpu_cfg] {
        c.ops_per_step = 128;
        c.hard_ops_budget = 128 * sl.n_bits();
    }
    let genomes = vec![g];
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cpu_cfg);
    let Some(gpu) = gpu_ok(
        "virtual_sensor_self_modifying_code_cpu_cuda_parity",
        evaluate_pop(&genomes, &sl, &gpu_cfg),
    ) else {
        return;
    };
    assert_description_parity(&cpu, &gpu, "virtual_sensor_self_modifying_code");
    assert_behavior_parity(&cpu, &gpu, "virtual_sensor_self_modifying_code");
    assert_eq!(cpu[0].ops_executed, gpu[0].ops_executed);
    assert!(
        (cpu[0].bpb - gpu[0].bpb).abs() < 1e-4,
        "cpu_bpb={} gpu_bpb={}",
        cpu[0].bpb,
        gpu[0].bpb
    );
}

/// BlockMac snapshots all three input tiles before writing C. Its CUDA path
/// must therefore read the injected sensor overlay, write dirty sensor slots,
/// and make those writes visible to a following scalar instruction in the same
/// step. C starts at the sensor patch; the following Copy exposes C[0] through
/// the scored motor.
#[test]
fn block_mac_virtual_sensor_overlap_cpu_cuda_parity() {
    if !gpu_or_skip("block_mac_virtual_sensor_overlap_cpu_cuda_parity") {
        return;
    }

    let tile = K_TILE * K_TILE;
    let c_base = SENSOR_BASE;
    let a_base = 512;
    let b_base = 768;
    let mac_at = 1024;
    let copy_at = mac_at + 4;
    let halt_at = copy_at + 4;
    let n = halt_at + 4;
    let mut g = vec![0.5f32; n];
    g[K_IN_IDX] = encode_width(SENSOR_BITS_MAX, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(8, MOTOR_BITS_MAX);
    g[IP_IDX] = encode_ip(mac_at);
    for i in 0..tile {
        g[a_base + i] = 0.75;
        g[b_base + i] = 0.75;
        g[c_base + i] = 0.2;
    }
    g[mac_at] = encode_opcode(Opcode::BlockMac);
    g[mac_at + 1] = encode_addr_at(c_base, mac_at);
    g[mac_at + 2] = encode_addr_at(a_base, mac_at);
    g[mac_at + 3] = encode_addr_at(b_base, mac_at);
    g[copy_at] = encode_opcode(Opcode::Copy);
    g[copy_at + 1] = encode_addr_at(MOTOR_BASE, copy_at);
    g[copy_at + 2] = encode_addr_at(SENSOR_BASE, copy_at);
    g[copy_at + 3] = encode_addr_at(0, copy_at);
    g[halt_at] = encode_opcode(Opcode::Halt);
    g[halt_at + 1] = encode_addr_at(0, halt_at);
    g[halt_at + 2] = encode_addr_at(mac_at, halt_at);
    g[halt_at + 3] = encode_addr_at(0, halt_at);

    let stream = ByteStream::from_str("sensor tile parity");
    let sl = stream.slice(0, stream.n_cp());
    let cost = block_mac_cost(n, a_base, b_base, c_base);
    let mut cpu_cfg = cfg_dev(Device::Cpu);
    let mut gpu_cfg = cfg_dev(Device::Cuda);
    for c in [&mut cpu_cfg, &mut gpu_cfg] {
        c.n_init = n;
        c.n_min = n;
        c.n_max = n;
        c.ops_per_step = cost + 2;
        c.hard_ops_budget = (cost + 2) * sl.n_bits();
    }
    let genomes = vec![g];
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cpu_cfg);
    let Some(gpu) = gpu_ok(
        "block_mac_virtual_sensor_overlap_cpu_cuda_parity",
        evaluate_pop(&genomes, &sl, &gpu_cfg),
    ) else {
        return;
    };
    assert_description_parity(&cpu, &gpu, "block_mac_virtual_sensor_overlap");
    assert_behavior_parity(&cpu, &gpu, "block_mac_virtual_sensor_overlap");
    assert_eq!(cpu[0].ops_executed, gpu[0].ops_executed);
    assert!(
        (cpu[0].bpb - gpu[0].bpb).abs() < 1e-4,
        "cpu_bpb={} gpu_bpb={}",
        cpu[0].bpb,
        gpu[0].bpb
    );
}

/// Both blend opcodes must produce bit-comparable results on both backends.
///
/// The mixer is the primitive that makes conditioning evolvable, so a silent
/// CPU/CUDA divergence here would mean train and val disagree about exactly the
/// structure the run is trying to select for. Every lane is written from a
/// *sensor* cell at a distinct weight, so the scored bpb is a function of both
/// the arithmetic and the input — a no-op or a constant-fold on either side
/// moves it.
///
/// Run for `Lerp` and `NLerp` alike: they differ by one sign inside the same
/// expression, which is exactly the kind of edit that lands in one interpreter
/// and not the other three.
#[test]
fn lerp_cpu_cuda_parity() {
    let mut bpb = Vec::new();
    for op in [Opcode::Lerp, Opcode::NLerp] {
        if let Some(b) = blend_parity(op) {
            bpb.push(b);
        }
    }
    // The two opcodes must not be scoring the same thing, or this fixture would
    // pass just as well with `NLerp` wired to `Lerp`'s arithmetic on both sides.
    if bpb.len() == 2 {
        assert!(
            (bpb[0] - bpb[1]).abs() > 0.1,
            "Lerp and NLerp scored the same ({:?}) — the fixture does not \
             distinguish them",
            bpb
        );
    }
}

fn blend_parity(op: Opcode) -> Option<f64> {
    let prog = BULK_START;
    let jmp_at = prog + LANES * 4;
    let w_base = jmp_at + 4;
    let n = w_base + LANES;

    let mut g = vec![0.5f32; n];
    // Sensor reach equal to the emission, so lane `b` of the patch holds a real
    // stream bit on every step past the first.
    g[K_IN_IDX] = encode_width(LANES, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(LANES, MOTOR_BITS_MAX);
    g[IP_IDX] = encode_ip(prog);
    for b in 0..LANES {
        // Distinct interior weights and starting probabilities: no clamp can
        // mask a divergence, and no two lanes share a value.
        g[w_base + b] = (b as f32 + 1.0) / (LANES as f32 + 1.0);
        g[MOTOR_BASE + b] = 0.3 + 0.02 * b as f32;
        // Not 0.5: the complement of 0.5 is 0.5, so a blank source would make
        // the machine-level check below identical for the two opcodes.
        g[SENSOR_BASE + b] = 0.1 + 0.03 * b as f32;
        let at = prog + b * 4;
        g[at] = encode_opcode(op);
        g[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
        g[at + 2] = encode_addr_at(SENSOR_BASE + b, at);
        g[at + 3] = encode_addr_at(w_base + b, at);
    }
    g[jmp_at] = encode_opcode(Opcode::Jmp);
    g[jmp_at + 1] = encode_addr_at(0, jmp_at);
    g[jmp_at + 2] = encode_addr_at(prog, jmp_at);
    g[jmp_at + 3] = encode_addr_at(0, jmp_at);

    // Machine-level check first. `Machine::from_genome` loads the tape verbatim
    // (the sensor patch is only cleared on the eval path), so each lane must
    // land on `d + (0.5 − d)·w`.
    let mut m = Machine::from_genome(&g, LANES);
    assert_eq!(m.run_ops(LANES), LANES);
    for b in 0..LANES {
        let d = 0.3 + 0.02 * b as f32;
        let s = 0.1 + 0.03 * b as f32;
        let src = if op == Opcode::Lerp { s } else { 1.0 - s };
        let want = d + (src - d) * g[w_base + b];
        assert!(
            (m.c[MOTOR_BASE + b] - want).abs() < 1e-6,
            "{op:?} cpu motor[{b}]={} want {want}",
            m.c[MOTOR_BASE + b]
        );
    }

    let stream = ByteStream::from_str("abcabcabcabcabcd");
    let sl = stream.slice(0, stream.n_cp());
    let budget = 4096;
    let mut cfg_cpu = cfg_dev(Device::Cpu);
    let mut cfg_gpu = cfg_dev(Device::Cuda);
    for c in [&mut cfg_cpu, &mut cfg_gpu] {
        c.hard_ops_budget = budget;
        c.n_init = n;
        c.n_min = n;
        c.n_max = n.max(512);
    }

    let genomes = vec![g];
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cfg_cpu);
    if !gpu_or_skip("lerp_cpu_cuda_parity") {
        return None;
    }
    let gpu = gpu_ok(
        "lerp_cpu_cuda_parity",
        evaluate_pop(&genomes, &sl, &cfg_gpu),
    )?;
    assert!(
        cpu[0].bpb.is_finite() && (cpu[0].bpb - 8.0).abs() > 0.5,
        "{op:?}: bpb={} looks like an untouched p=0.5 motor — the blend is not reaching the score",
        cpu[0].bpb
    );
    assert_eq!(cpu[0].ops_executed, gpu[0].ops_executed);
    assert!(
        (cpu[0].bpb - gpu[0].bpb).abs() < 1e-4,
        "{op:?}: cpu_bpb={} gpu_bpb={}",
        cpu[0].bpb,
        gpu[0].bpb
    );
    Some(cpu[0].bpb)
}

/// `Opcode::Halt` must stop the share on *both* backends, at the same
/// instruction, for the same cost.
///
/// A divergence here is worse than an arithmetic one: if only one side stopped,
/// the two would disagree about how many times the body ran, so every
/// non-idempotent program would score differently on train and val. The genome
/// is a ramp — deliberately budget-sensitive — so a missed HALT saturates the
/// motor and the bpb separates by whole bits rather than by an epsilon.
#[test]
fn halt_cpu_cuda_parity() {
    if !gpu_or_skip("halt_cpu_cuda_parity") {
        return;
    }
    let prog = BULK_START;
    let halt_at = prog + LANES * 4;
    let konst = halt_at + 4;
    let n = konst + 4;

    let mut g = vec![0.5f32; n];
    g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(LANES, MOTOR_BITS_MAX);
    g[IP_IDX] = encode_ip(prog);
    g[konst] = 0.03;
    for b in 0..LANES {
        g[MOTOR_BASE + b] = 0.2 + 0.01 * b as f32;
        let at = prog + b * 4;
        g[at] = encode_opcode(Opcode::SatAdd);
        g[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
        g[at + 2] = encode_addr_at(MOTOR_BASE + b, at);
        g[at + 3] = encode_addr_at(konst, at);
    }
    g[halt_at] = encode_opcode(Opcode::Halt);
    g[halt_at + 1] = encode_addr_at(0, halt_at);
    g[halt_at + 2] = encode_addr_at(prog, halt_at);
    g[halt_at + 3] = encode_addr_at(0, halt_at);

    let stream = ByteStream::from_str("abcabcabcabcabcd");
    let sl = stream.slice(0, stream.n_cp());
    // Far more budget than the body needs: a backend that ignores HALT will
    // spend all of it and saturate every lane.
    let budget = 65_536;
    let mut cfg_cpu = cfg_dev(Device::Cpu);
    let mut cfg_gpu = cfg_dev(Device::Cuda);
    for c in [&mut cfg_cpu, &mut cfg_gpu] {
        c.hard_ops_budget = budget;
        c.n_init = n;
        c.n_min = n;
        c.n_max = n.max(512);
    }

    let genomes = vec![g];
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cfg_cpu);
    let Some(gpu) = gpu_ok(
        "halt_cpu_cuda_parity",
        evaluate_pop(&genomes, &sl, &cfg_gpu),
    ) else {
        return;
    };
    // One instruction per lane plus the HALT, once per emission; the emission
    // is LANES bits wide, so the life is `n_bits / LANES` steps long.
    let per_step = LANES + 1;
    let n_steps = sl.n_bits().div_ceil(LANES);
    assert_eq!(
        cpu[0].ops_executed,
        per_step * n_steps,
        "CPU spent {} units, not {per_step}/step — HALT did not stop the share",
        cpu[0].ops_executed
    );
    assert_eq!(cpu[0].ops_executed, gpu[0].ops_executed);
    assert!(cpu[0].bpb.is_finite());
    assert!(
        (cpu[0].bpb - gpu[0].bpb).abs() < 1e-4,
        "cpu_bpb={} gpu_bpb={}",
        cpu[0].bpb,
        gpu[0].bpb
    );
}

/// Per-step share used for the census cross-checks below — the shipping
/// allowance, so the schedule the census is verified on is the one it runs at.
const CENSUS_SHARE: usize = 128;

/// Drive `m` over `probe` exactly the way `chem::profile_dynamic` does.
///
/// The census reads tallies off the real interpreter now, so this is not an
/// interpreter-parity check any more — it verifies the census *accounting* is
/// complete (every charged unit lands in a bin, stalls included) and that the
/// profiler's drive schedule matches this one, soft widths and all.
fn drive_like_the_profiler(m: &mut Machine, probe: &BitSlice<'_>, share: usize) {
    let n_bits = probe.n_bits();
    let mut pos = 0usize;
    while pos < n_bits && m.ops_left > 0 {
        let s_bits = m.sensor_bits();
        let m_bits = m.emit_bits();
        let remaining = n_bits - pos;
        m.inject_sensor_bits(probe, pos, s_bits);
        m.run_ops(share.min(m.ops_left));
        pos += m_bits.min(remaining);
    }
}

/// Two interpreters implement `Halt`: `Machine::run_ops` and the CUDA kernel.
/// A divergence means train and val disagree about how many times a body ran,
/// so this fuzzes them against each other on genomes *salted* with Halts —
/// random tape alone would reach bin 10 too rarely to be evidence. The census
/// accounting is cross-checked on the same fixture, since Halt's early
/// end-of-step is exactly where a bin tally would go missing.
#[test]
fn halt_rich_fuzz_agrees_across_all_three_interpreters() {
    if !gpu_or_skip("halt_rich_fuzz") {
        return;
    }
    use bitlearn::chem::isa::{decode_bin, INSN_STRIDE};
    use bitlearn::chem::profile::CHEM_PROBE_BYTES;
    use rand::{Rng, SeedableRng};

    let (n, pop) = (512usize, 128usize);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0x4841_4c54);
    let genomes: Vec<Vec<f32>> = (0..pop)
        .map(|_| {
            let mut g: Vec<f32> = (0..n).map(|_| rng.gen_range(0.0f32..1.0)).collect();
            g[IP_IDX] = encode_ip(BULK_START);
            // Widths that are mostly *not* byte-aligned: the emission length is
            // the program's own choice now, and the ragged tail of the last
            // step is where an off-by-one between backends would hide.
            g[K_IN_IDX] = encode_width(rng.gen_range(1..=40), SENSOR_BITS_MAX);
            g[K_OUT_IDX] = encode_width(rng.gen_range(1..=24), MOTOR_BITS_MAX);
            let mut i = BULK_START;
            while i + INSN_STRIDE <= n {
                if rng.gen_bool(0.25) {
                    g[i] = encode_opcode(Opcode::Halt);
                    g[i + 2] = encode_addr_at(rng.gen_range(0..n), i);
                } else if rng.gen_bool(0.2) {
                    g[i] = encode_opcode(Opcode::Jmp);
                }
                i += INSN_STRIDE;
            }
            g
        })
        .collect();
    let halts: usize = genomes
        .iter()
        .map(|g| {
            (BULK_START..n - 3)
                .step_by(INSN_STRIDE)
                .filter(|&i| decode_bin(g[i]) == 10)
                .count()
        })
        .sum();
    assert!(halts > 1000, "fixture is not Halt-rich: {halts} words");

    let stream = ByteStream::from_str(
        "the quick brown fox jumps over the lazy dog 0123456789 \u{e9}\u{1f600} more text here",
    );
    let sl = stream.slice(0, stream.n_cp());

    // (1) census accounting is complete: every unit `run_ops` charges lands in
    // a `dynamic_cost` bin (stalls at their 1-unit price), on the profiler's
    // exact schedule.
    let probe = sl.sub(0, CHEM_PROBE_BYTES);
    for (i, g) in genomes.iter().enumerate() {
        let prof = bitlearn::chem::profile_dynamic(g, &probe, CENSUS_SHARE);
        let mut m = Machine::from_genome(g, CENSUS_SHARE * probe.n_bits());
        drive_like_the_profiler(&mut m, &probe, CENSUS_SHARE);
        let profiled: u64 = prof.dynamic_cost.iter().sum();
        assert_eq!(
            profiled, m.ops_done as u64,
            "agent {i}: census loses charged units"
        );
    }

    // (2) CPU vs CUDA.
    let mut cfg = Config {
        n_init: n,
        n_min: n,
        n_max: n,
        hard_ops_budget: 65_536,
        ops_per_step: 0,
        parallel: false,
        analytics_every: 0,
        ..Config::default()
    };
    cfg.device = Device::Cpu;
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cfg);
    cfg.device = Device::Cuda;
    let Some(gpu) = gpu_ok("halt_rich_fuzz", evaluate_pop(&genomes, &sl, &cfg)) else {
        return;
    };
    let mut max_abs = 0.0f64;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        assert_eq!(c.ops_executed, g.ops_executed, "agent {i} ops mismatch");
        assert_eq!(c.ops_granted, g.ops_granted, "agent {i} granted mismatch");
        assert_eq!(c.n_pred, g.n_pred, "agent {i} n_pred mismatch");
        let d = (c.bpb - g.bpb).abs();
        if d.is_finite() {
            max_abs = max_abs.max(d);
        }
        assert!(
            d < 1e-3 || (c.bpb.is_infinite() && g.bpb.is_infinite()),
            "agent {i}: cpu={} gpu={}",
            c.bpb,
            g.bpb
        );
    }
    assert_behavior_parity(&cpu, &gpu, "halt_rich_fuzz");
    eprintln!("halt fuzz: {halts} HALT words, max_abs_bpb_diff={max_abs:.3e}");
}

/// The two behaviours the addressing change added — **dangling operands** and
/// **computed jumps** — must be identical in both interpreters.
///
/// They are the easiest things to get wrong independently: a dangling read is
/// `NULL_READ` in one place and a wrapped index in another; a computed jump
/// resolves in the operand frame here and the IP frame there. Neither shows up
/// in a bpb diff on a tame fixture, so the fixture is built to force both —
/// `n = 2048` puts half the tape outside `ADDR_ABS_WINDOW` so the PC-relative
/// branch and its dangling tail are live, and one word in eight is a `Copy`
/// whose destination is `IP_IDX`.
#[test]
fn computed_jumps_and_dangling_operands_agree_across_all_three_interpreters() {
    if !gpu_or_skip("computed_jumps") {
        return;
    }
    use bitlearn::chem::isa::{decode_addr, INSN_STRIDE};
    use bitlearn::chem::profile::CHEM_PROBE_BYTES;
    use rand::{Rng, SeedableRng};

    use bitlearn::chem::isa::{ADDR_ABS_WINDOW, ADDR_FINE_REACH, ADDR_MAX_REACH, ADDR_UNITS};

    let (n, pop) = (2048usize, 96usize);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xC0FFEE);
    let (mut planted_jumps, mut planted_dangles) = (0usize, 0usize);
    let mut genomes: Vec<Vec<f32>> = Vec::with_capacity(pop);
    for _ in 0..pop {
        let mut g: Vec<f32> = (0..n).map(|_| rng.gen_range(0.0f32..1.0)).collect();
        g[IP_IDX] = encode_ip(BULK_START);
        g[K_IN_IDX] = encode_width(rng.gen_range(1..=40), SENSOR_BITS_MAX);
        g[K_OUT_IDX] = encode_width(rng.gen_range(1..=24), MOTOR_BITS_MAX);
        let mut i = BULK_START;
        while i + INSN_STRIDE <= n {
            if rng.gen_bool(0.125) {
                // Computed jump: `Copy IP, src`.
                g[i] = encode_opcode(Opcode::Copy);
                g[i + 1] = encode_addr_at(IP_IDX, i);
                // Reachable targets only; `encode_addr_at` would panic on
                // a target that is neither absolute nor within reach.
                let lo = BULK_START.max(i.saturating_sub(ADDR_FINE_REACH - 1));
                let hi = n.min(i + ADDR_FINE_REACH);
                g[i + 2] = encode_addr_at(rng.gen_range(lo..hi), i);
                planted_jumps += 1;
            } else if rng.gen_bool(0.5) {
                // A deliberately dangling operand, written as a raw cell value
                // because there is no `encode_addr` for "nowhere".
                //
                // Index `t = −ADDR_REL_REACH` is the most negative relative
                // slot, and under the quadratic `rel_offset` it means
                // `−ADDR_MAX_REACH` cells — far enough that it resolves below
                // zero from *every* position on this tape. Under the old linear
                // map only the two ends of the tape could hold a dangling
                // reference at all (an instruction at `512 ≤ i ≤ n − 512` could
                // name nothing outside `[0, n)`), so this plant used to be
                // position-dependent and silently a no-op in the middle.
                assert!(n < ADDR_MAX_REACH);
                // t = −ADDR_REL_REACH is the first slot of the relative region.
                let u = ADDR_ABS_WINDOW;
                g[i] = encode_opcode(Opcode::Lerp);
                g[i + 1] = (u as f32 + 0.5) / ADDR_UNITS as f32;
                assert_eq!(decode_addr(g[i + 1], i, n), None, "plant at {i} is live");
                planted_dangles += 1;
            }
            i += INSN_STRIDE;
        }
        genomes.push(g);
    }
    // The fixture has to actually contain what it claims to test, and the
    // *planted* counts are what prove that — a count of dangling operands alone
    // would be satisfied by the 6.25% of random cell values that dangle at
    // `n = 2048` anyway.
    assert!(
        planted_jumps > 2000,
        "too few planted computed jumps: {planted_jumps}"
    );
    assert!(
        planted_dangles > 2000,
        "too few planted dangling operands: {planted_dangles}"
    );
    let dangling: usize = genomes
        .iter()
        .map(|g| {
            (BULK_START..n - 3)
                .step_by(INSN_STRIDE)
                .filter(|&i| (1..=3).any(|o| decode_addr(g[i + o], i, n).is_none()))
                .count()
        })
        .sum();
    assert!(
        dangling > planted_dangles,
        "fixture lost its dangling operands: {dangling}"
    );
    eprintln!("dangling fixture: {planted_jumps} planted jumps, {planted_dangles} planted dangles, {dangling} dangling words");

    let stream = ByteStream::from_str(
        "the quick brown fox jumps over the lazy dog 0123456789 \u{e9}\u{1f600} more text here",
    );
    let sl = stream.slice(0, stream.n_cp());

    // (1) census accounting is complete on a fixture rich in dangling operands
    // and computed jumps — the walks the tallies would most plausibly lose.
    let probe = sl.sub(0, CHEM_PROBE_BYTES);
    for (i, g) in genomes.iter().enumerate() {
        let prof = bitlearn::chem::profile_dynamic(g, &probe, CENSUS_SHARE);
        let mut m = Machine::from_genome(g, CENSUS_SHARE * probe.n_bits());
        drive_like_the_profiler(&mut m, &probe, CENSUS_SHARE);
        let profiled: u64 = prof.dynamic_cost.iter().sum();
        assert_eq!(
            profiled, m.ops_done as u64,
            "agent {i}: census loses charged units"
        );
        assert_eq!(
            prof.null_ops, m.null_ops as u64,
            "agent {i}: null_ops diverge"
        );
        assert_eq!(
            prof.stalled_ops, m.stalled_ops as u64,
            "agent {i}: stalled_ops diverge"
        );
    }

    // (2) CPU vs CUDA.
    let mut cfg = Config {
        n_init: n,
        n_min: n,
        n_max: n,
        hard_ops_budget: 65_536,
        ops_per_step: 0,
        parallel: false,
        analytics_every: 0,
        ..Config::default()
    };
    cfg.device = Device::Cpu;
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cfg);
    cfg.device = Device::Cuda;
    let Some(gpu) = gpu_ok("computed_jumps", evaluate_pop(&genomes, &sl, &cfg)) else {
        return;
    };
    let mut max_abs = 0.0f64;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        assert_eq!(c.ops_executed, g.ops_executed, "agent {i} ops mismatch");
        assert_eq!(c.ops_granted, g.ops_granted, "agent {i} granted mismatch");
        assert_eq!(c.n_pred, g.n_pred, "agent {i} n_pred mismatch");
        let d = (c.bpb - g.bpb).abs();
        if d.is_finite() {
            max_abs = max_abs.max(d);
        }
        assert!(
            d < 1e-3 || (c.bpb.is_infinite() && g.bpb.is_infinite()),
            "agent {i}: cpu={} gpu={}",
            c.bpb,
            g.bpb
        );
    }
    assert_description_parity(&cpu, &gpu, "computed_jumps");
    assert_behavior_parity(&cpu, &gpu, "computed_jumps");
    eprintln!("computed-jump fuzz: {dangling} dangling words, max_abs_bpb_diff={max_abs:.3e}");
}

/// Population-scale fuzz: a wide, mutated population (halters, jumpers,
/// dangling operands) must score identically on both backends.
#[test]
fn wide_population_agrees_across_backends() {
    if !gpu_or_skip("wide_population") {
        return;
    }
    let mut rng = stream_rng(11, 0);
    let genomes = init_population(&mut rng, 64, 1024, 0.6, 0.0, 5);
    let stream = ByteStream::from_str(&"Fjords vex quick waltz nymph! ".repeat(20));
    let sl = stream.slice(0, stream.n_cp()).sub(0, 512);

    let cpu = evaluate_pop_cpu(&genomes, &sl, &cfg_dev(Device::Cpu));
    let Some(gpu) = gpu_ok(
        "wide_population",
        evaluate_pop(&genomes, &sl, &cfg_dev(Device::Cuda)),
    ) else {
        return;
    };
    let mut max_abs = 0.0f64;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        assert_eq!(c.ops_executed, g.ops_executed, "agent {i} ops mismatch");
        assert_eq!(c.n_pred, g.n_pred, "agent {i} n_pred mismatch");
        let d = (c.bpb - g.bpb).abs();
        if d.is_finite() {
            max_abs = max_abs.max(d);
        }
        assert!(
            d < 1e-3 || (c.bpb.is_infinite() && g.bpb.is_infinite()),
            "agent {i}: cpu={} gpu={}",
            c.bpb,
            g.bpb
        );
    }
    assert_description_parity(&cpu, &gpu, "wide_population");
    assert_behavior_parity(&cpu, &gpu, "wide_population");
    eprintln!("wide population parity: max_abs_bpb_diff={max_abs:.3e}");
}

/// Exercises the full indexed learner and the host's ragged length cohorts in
/// one call. Keeping the population order deliberately interleaved catches an
/// otherwise easy-to-miss score/L1 scatter bug after warp packing.
#[test]
fn cross_byte_low5_ragged_population_agrees_across_backends() {
    if !gpu_or_skip("cross_byte_low5_ragged_population") {
        return;
    }
    let genomes = vec![
        bitlearn::genome::cross_byte_chain_scaffold(
            bitlearn::genome::CROSS_BYTE_CHAIN_MIN_LEN,
            0.12,
        ),
        bitlearn::genome::online_chain_scaffold(1024, 0.04),
        bitlearn::genome::cross_byte_chain_scaffold(16_384, 0.08),
        bitlearn::genome::online_chain_scaffold(1024, 0.03),
    ];
    let stream = ByteStream::from_str(
        &"Indexed online models must preserve ragged output order. ".repeat(20),
    );
    let sl = stream.slice(0, stream.n_cp()).sub(0, 1024);
    let cfg = Config {
        n_max: 16_384,
        ops_per_step: 128,
        hard_ops_budget: 128 * sl.n_bits(),
        parallel: false,
        analytics_every: 0,
        ..Config::default()
    };
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cfg);
    let Some(gpu) = gpu_ok(
        "cross_byte_low5_ragged_population",
        evaluate_pop(
            &genomes,
            &sl,
            &Config {
                device: Device::Cuda,
                ..cfg.clone()
            },
        ),
    ) else {
        return;
    };
    for (i, (c, g)) in cpu.iter().zip(&gpu).enumerate() {
        assert_eq!(c.ops_executed, g.ops_executed, "agent {i} ops");
        assert_eq!(c.n_pred, g.n_pred, "agent {i} predicted bits");
        assert!((c.bpb - g.bpb).abs() < 1e-3, "agent {i}: {c:?} vs {g:?}");
    }
    assert_description_parity(&cpu, &gpu, "cross_byte_low5_ragged");
    assert_behavior_parity(&cpu, &gpu, "cross_byte_low5_ragged");

    let cpu_l1 = evaluate_pop_cpu_cross_byte_l1(&genomes, &sl, &cfg);
    let Some(gpu_l1) = gpu_ok(
        "cross_byte_low5_ragged_l1",
        evaluate_pop_cross_byte_l1(
            &genomes,
            &sl,
            &Config {
                device: Device::Cuda,
                ..cfg
            },
        ),
    ) else {
        return;
    };
    assert!(cpu_l1[0] > 0.0 && cpu_l1[2] > 0.0);
    for (i, (&c, &g)) in cpu_l1.iter().zip(&gpu_l1).enumerate() {
        assert!((c - g).abs() < 1e-12, "agent {i}: cpu_l1={c} gpu_l1={g}");
    }
}
