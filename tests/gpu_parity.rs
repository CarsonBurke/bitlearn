//! CPU vs CUDA score parity (skipped softly if CUDA unavailable).

use bitlearn::chem::isa::{encode_addr_at, encode_ip, encode_opcode, Opcode};
use bitlearn::chem::{block_mac_cost, Machine};
use bitlearn::config::{
    encode_k, Config, Device, BULK_START, CP_BITS, IP_IDX, K_IN_IDX, K_OUT_IDX, K_TILE, MOTOR_BASE,
    SENSOR_BASE,
};
use bitlearn::data::CpStream;
use bitlearn::eval::{evaluate_pop, evaluate_pop_cpu};
use bitlearn::genome::init_population;
use bitlearn::rng::stream_rng;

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
        ops_per_bit: 0,
        device,
        parallel: false,
        analytics_every: 0,
        ..Config::default()
    }
}

#[test]
fn cuda_matches_cpu_on_small_batch() {
    let mut rng = stream_rng(7, 0);
    let genomes = init_population(&mut rng, 16, 512, 0.7, 4);
    let stream = CpStream::from_str(&"The quick brown fox jumps. ".repeat(8));
    let sl = stream.slice(0, stream.n_cp());
    let cpu_cfg = cfg_dev(Device::Cpu);
    let gpu_cfg = cfg_dev(Device::Cuda);

    let cpu = evaluate_pop_cpu(&genomes, &sl, &cpu_cfg);
    let gpu = match evaluate_pop(&genomes, &sl, &gpu_cfg) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip cuda parity: {e}");
            return;
        }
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
        assert_eq!(c.n_pred, g.n_pred, "agent {i} n_pred mismatch");
    }
    eprintln!("cuda parity max_abs_bpb_diff={max_abs:.6e}");
    assert!(genomes[0].len() >= BULK_START);
}

#[test]
fn auto_device_returns_finite() {
    let mut rng = stream_rng(1, 1);
    let genomes = init_population(&mut rng, 8, 512, 0.5, 3);
    let stream = CpStream::from_str("hello world!!!!");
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
    let k = K_TILE;
    let tile = k * k;
    // The MAC must write **into the motor patch**, otherwise `bpb` is identical
    // no matter what the GPU computes and this test only ever covered
    // `block_mac_cost`. Scored motor lanes are MOTOR_BASE..MOTOR_BASE+CP_BITS,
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
    g[K_IN_IDX] = encode_k(1);
    g[K_OUT_IDX] = encode_k(1);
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

    let stream = CpStream::from_str("ab");
    let sl = stream.slice(0, stream.n_cp());
    let budget = cost + 32;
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
    let gpu = match evaluate_pop(&genomes, &sl, &cfg_gpu) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip block_mac cuda parity: {e}");
            return;
        }
    };
    assert_eq!(cpu[0].ops_executed, gpu[0].ops_executed);
    // Guard that bpb is actually a function of the tile result: all 21 scored
    // lanes end at 0.4, so bpb must be the corresponding BNLL, not the p=0.5
    // value a no-op MAC would leave behind.
    assert!(
        cpu[0].bpb.is_finite() && (cpu[0].bpb - 21.0).abs() > 0.5,
        "bpb={} looks like an untouched p=0.5 motor — the MAC is not reaching the score",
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
    let jmp_at = prog + CP_BITS * 4;
    let w_base = jmp_at + 4;
    let n = w_base + CP_BITS;

    let mut g = vec![0.5f32; n];
    g[K_IN_IDX] = encode_k(1);
    g[K_OUT_IDX] = encode_k(1);
    g[IP_IDX] = encode_ip(prog);
    for b in 0..CP_BITS {
        // Distinct interior weights and starting probabilities: no clamp can
        // mask a divergence, and no two lanes share a value.
        g[w_base + b] = (b as f32 + 1.0) / (CP_BITS as f32 + 1.0);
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
    let mut m = Machine::from_genome(&g, CP_BITS);
    assert_eq!(m.run_ops(CP_BITS), CP_BITS);
    for b in 0..CP_BITS {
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

    let stream = CpStream::from_str("abcabcabcabcabcd");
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
    let gpu = match evaluate_pop(&genomes, &sl, &cfg_gpu) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip {op:?} cuda parity: {e}");
            return None;
        }
    };
    assert!(
        cpu[0].bpb.is_finite() && (cpu[0].bpb - 21.0).abs() > 0.5,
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
    let prog = BULK_START;
    let halt_at = prog + CP_BITS * 4;
    let konst = halt_at + 4;
    let n = konst + 4;

    let mut g = vec![0.5f32; n];
    g[K_IN_IDX] = encode_k(1);
    g[K_OUT_IDX] = encode_k(1);
    g[IP_IDX] = encode_ip(prog);
    g[konst] = 0.03;
    for b in 0..CP_BITS {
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

    let stream = CpStream::from_str("abcabcabcabcabcd");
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
    let gpu = match evaluate_pop(&genomes, &sl, &cfg_gpu) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip halt cuda parity: {e}");
            return;
        }
    };
    let per_step = CP_BITS + 1;
    assert_eq!(
        cpu[0].ops_executed,
        per_step * sl.n_cp,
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

/// Three interpreters now implement `Halt`: `Machine::run_ops`, the profiler's
/// duplicate in `chem/profile.rs`, and the CUDA kernel. A divergence in any of
/// them means train and val disagree about how many times a body ran, so this
/// fuzzes all three against each other on genomes *salted* with Halts — random
/// tape alone would reach bin 10 too rarely to be evidence.
#[test]
fn halt_rich_fuzz_agrees_across_all_three_interpreters() {
    use bitlearn::chem::isa::{decode_bin, INSN_STRIDE};
    use rand::{Rng, SeedableRng};

    let (n, pop) = (512usize, 128usize);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0x4841_4c54);
    let genomes: Vec<Vec<f32>> = (0..pop)
        .map(|_| {
            let mut g: Vec<f32> = (0..n).map(|_| rng.gen_range(0.0f32..1.0)).collect();
            g[IP_IDX] = encode_ip(BULK_START);
            g[K_IN_IDX] = encode_k(rng.gen_range(1..=4));
            g[K_OUT_IDX] = encode_k(rng.gen_range(1..=3));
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

    let stream = CpStream::from_str(
        "the quick brown fox jumps over the lazy dog 0123456789 \u{e9}\u{1f600} more text here",
    );
    let sl = stream.slice(0, stream.n_cp());

    // (1) profiler's duplicate interpreter vs `Machine::run_ops`, same schedule.
    let probe = sl.window(0, sl.n_cp.min(32));
    for (i, g) in genomes.iter().enumerate() {
        let prof = bitlearn::chem::profile_dynamic(g, &probe);
        let mut m = Machine::from_genome(g, bitlearn::chem::CHEM_PROBE_BUDGET);
        let mut pos = 0usize;
        while pos < probe.n_cp && m.ops_left > 0 {
            let (k_in, k_out) = (m.k_in(), m.k_out());
            let remaining = probe.n_cp - pos;
            m.inject_sensor_patch(&probe, pos, k_in);
            let share =
                bitlearn::chem::ops_this_step(0, m.ops_left, remaining.div_ceil(k_out).max(1));
            m.run_ops(share);
            pos += k_out.min(remaining).max(1);
        }
        let profiled: u64 = prof.dynamic_cost.iter().sum();
        assert_eq!(
            profiled, m.ops_done as u64,
            "agent {i}: profiler ops diverge"
        );
    }

    // (2) CPU vs CUDA.
    let mut cfg = Config {
        n_init: n,
        n_min: n,
        n_max: n,
        hard_ops_budget: 65_536,
        ops_per_bit: 0,
        parallel: false,
        analytics_every: 0,
        ..Config::default()
    };
    cfg.device = Device::Cpu;
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cfg);
    cfg.device = Device::Cuda;
    let gpu = match evaluate_pop(&genomes, &sl, &cfg) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip halt fuzz cuda half: {e}");
            return;
        }
    };
    let mut max_abs = 0.0f64;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        assert_eq!(c.ops_executed, g.ops_executed, "agent {i} ops mismatch");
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
    eprintln!("halt fuzz: {halts} HALT words, max_abs_bpb_diff={max_abs:.3e}");
}

/// The two behaviours the addressing change added — **dangling operands** and
/// **computed jumps** — must be identical in all three interpreters.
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
    use bitlearn::chem::isa::{decode_addr, INSN_STRIDE};
    use rand::{Rng, SeedableRng};

    use bitlearn::chem::isa::{ADDR_ABS_WINDOW, ADDR_FINE_REACH, ADDR_MAX_REACH, ADDR_UNITS};

    let (n, pop) = (2048usize, 96usize);
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(0xC0FFEE);
    let (mut planted_jumps, mut planted_dangles) = (0usize, 0usize);
    let mut genomes: Vec<Vec<f32>> = Vec::with_capacity(pop);
    for _ in 0..pop {
        let mut g: Vec<f32> = (0..n).map(|_| rng.gen_range(0.0f32..1.0)).collect();
        g[IP_IDX] = encode_ip(BULK_START);
        g[K_IN_IDX] = encode_k(rng.gen_range(1..=4));
        g[K_OUT_IDX] = encode_k(rng.gen_range(1..=3));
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

    let stream = CpStream::from_str(
        "the quick brown fox jumps over the lazy dog 0123456789 \u{e9}\u{1f600} more text here",
    );
    let sl = stream.slice(0, stream.n_cp());

    // (1) profiler's duplicate interpreter vs `Machine::run_ops`.
    let probe = sl.window(0, sl.n_cp.min(32));
    for (i, g) in genomes.iter().enumerate() {
        let prof = bitlearn::chem::profile_dynamic(g, &probe);
        let mut m = Machine::from_genome(g, bitlearn::chem::CHEM_PROBE_BUDGET);
        let mut pos = 0usize;
        while pos < probe.n_cp && m.ops_left > 0 {
            let (k_in, k_out) = (m.k_in(), m.k_out());
            let remaining = probe.n_cp - pos;
            m.inject_sensor_patch(&probe, pos, k_in);
            let share =
                bitlearn::chem::ops_this_step(0, m.ops_left, remaining.div_ceil(k_out).max(1));
            m.run_ops(share);
            pos += k_out.min(remaining).max(1);
        }
        let profiled: u64 = prof.dynamic_cost.iter().sum();
        assert_eq!(
            profiled, m.ops_done as u64,
            "agent {i}: profiler ops diverge"
        );
        assert_eq!(
            prof.null_ops, m.null_ops as u64,
            "agent {i}: null_ops diverge"
        );
    }

    // (2) CPU vs CUDA.
    let mut cfg = Config {
        n_init: n,
        n_min: n,
        n_max: n,
        hard_ops_budget: 65_536,
        ops_per_bit: 0,
        parallel: false,
        analytics_every: 0,
        ..Config::default()
    };
    cfg.device = Device::Cpu;
    let cpu = evaluate_pop_cpu(&genomes, &sl, &cfg);
    cfg.device = Device::Cuda;
    let gpu = match evaluate_pop(&genomes, &sl, &cfg) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("skip computed-jump cuda half: {e}");
            return;
        }
    };
    let mut max_abs = 0.0f64;
    for (i, (c, g)) in cpu.iter().zip(gpu.iter()).enumerate() {
        assert_eq!(c.ops_executed, g.ops_executed, "agent {i} ops mismatch");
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
    eprintln!("computed-jump fuzz: {dangling} dangling words, max_abs_bpb_diff={max_abs:.3e}");
}
