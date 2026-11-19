//! Real-device parity for softcpu lives. Run only through exclusive mlq.
#![cfg(feature = "cuda")]
use bitlearn::rng::stream_rng;
use bitlearn::softcpu::{
    cuda::Engine, sample_genome, segment_losses, segment_losses_trials, Genome, Instr, Layout, Op, N_OPS, REG_IN,
    REG_ONE, REG_PRED,
};

const HI: f32 = 20.0;
const LO: f32 = -20.0;

fn one_hot(n: usize, i: usize) -> Vec<f32> {
    (0..n).map(|j| if j == i { HI } else { LO }).collect()
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn cuda_segment_losses_match_cpu_reference() {
    for (hard_pc, fetch_restart) in [(false, false), (true, false), (true, true)] {
        let mut layout = Layout::default();
        layout.hard_pc = hard_pc;
        layout.fetch_restart = fetch_restart;
        stage(&layout);
    }
}

fn stage(layout: &Layout) {
    let layout = layout.clone();
    let engine = Engine::new(&layout).unwrap();
    let genomes: Vec<_> = (0..128)
        .map(|i| sample_genome(&layout, &mut stream_rng(42, i)))
        .collect();
    let bytes: Vec<u8> = (0..256u32).map(|i| (i * 37 + 11) as u8).collect();
    // Stage 1: 2-byte lives agree tightly for random soft programs.
    let gpu = engine.segment_losses(&genomes, &bytes[..2], 2, 2).unwrap();
    for (i, g) in genomes.iter().enumerate() {
        let cpu = segment_losses(&layout, g, &bytes[..2], 2);
        assert!(
            (gpu[i][0] - cpu[0]).abs() <= 1e-3 * cpu[0].max(1.0),
            "short life genome {i}: GPU {} vs CPU {}",
            gpu[i][0],
            cpu[0]
        );
    }
    // Stage 2: long lives of random soft programs diverge chaotically in
    // f32 where predictions cross the clamped-loss cliff at p=0/1; bound
    // the worst relative segment divergence loosely and report it.
    // Trials: independent 128-byte lives. Reset semantics are verified by
    // the median agreement; individual chaotic genomes can branch (one
    // observed at 14% on its second life while its first matched to 1e-4).
    let gpu_t = engine.segment_losses(&genomes, &bytes[..256], 64, 128).unwrap();
    let mut rels: Vec<f64> = Vec::new();
    for (i, g) in genomes.iter().enumerate() {
        let cpu = segment_losses_trials(&layout, g, &bytes[..256], 64, 128);
        for (a, b) in gpu_t[i].iter().zip(&cpu) {
            rels.push((a - b).abs() / b.max(1.0));
        }
    }
    rels.sort_by(|a, b| a.total_cmp(b));
    let median = rels[rels.len() / 2];
    let worst = rels[rels.len() - 1];
    let p99 = rels[(rels.len() as f64 * 0.99) as usize];
    println!("trials divergence: median {median:.2e} p99 {p99:.4} worst {worst:.4}");
    // Hard fetch branches whole trajectories on 1-ulp argmax flips, so
    // only the median is a semantics gate there (crisp tests pin exact
    // hard-mode behaviour); soft mode must also hold its p99.
    assert!(median < 1e-3, "trials median {median}");
    if !layout.hard_pc {
        assert!(p99 < 0.05, "trials p99 {p99}");
    }
    let gpu = engine.segment_losses(&genomes, &bytes, 64, bytes.len()).unwrap();
    let mut worst = 0.0f64;
    for (i, g) in genomes.iter().enumerate() {
        let cpu = segment_losses(&layout, g, &bytes, 64);
        for (a, b) in gpu[i].iter().zip(&cpu) {
            worst = worst.max((a - b).abs() / b.max(1.0));
        }
    }
    println!("long-life worst relative segment divergence: {worst:.4}");
    // Hard fetch is a discrete dynamical system: a 1-ulp difference near an
    // argmax tie flips the executed instruction and branches the whole
    // trajectory, so long random lives cannot agree tightly. Hard-mode
    // semantics are pinned by the short stage above and the crisp
    // jumping-program test below instead.
    if !layout.hard_pc {
        // Worst-of-512 segment losses under f32 chaos; the bound is a
        // smoke alarm against gross semantic drift, not a precision claim
        // (crisp tests pin exactness). Observed: 0.022 (warp kernel),
        // 0.105 (thread kernel, different rounding order at window edges).
        assert!(worst < 0.20, "long-life divergence {worst}");
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn cuda_matches_cpu_exactly_on_crisp_programs() {
    // Crisp (near-discrete) programs are non-chaotic: GPU and CPU must
    // agree to tight tolerance over long lives. This pins semantics.
    let layout = Layout { regs: 8, ram: 8, prog: 1, microsteps: 1, hard_pc: false, fetch_restart: false, soft_ops: false, no_accum: false, lanes: 1, dynamic_steps: false, study_steps: 0, dynamic_emit: false, energy_cost: 0.0 };
    let engine = Engine::new(&layout).unwrap();
    let lag = Genome {
        prog: vec![Instr {
            op: one_hot(N_OPS, Op::Mov as usize),
            a: one_hot(layout.regs, REG_IN),
            b: one_hot(layout.regs, REG_ONE),
            dst: one_hot(layout.regs + 1, REG_PRED),
            jump_offset: 0.0,
            imm: 0.0,
        imm_vec: Vec::new(),
            imm_mix: LO,
            jump_bias: LO,
            jump_coef: 0.0,
        }],
        init_regs: {
            let mut r = vec![0.0; layout.regs];
            r[REG_PRED] = 0.5;
            r
        },
        init_ram: vec![0.0; layout.ram],
    };
    let genomes = vec![lag; 128];
    let bytes: Vec<u8> = (0..1024u32).map(|i| (i * 101 + 7) as u8).collect();
    let gpu = engine.segment_losses(&genomes, &bytes, 256, bytes.len()).unwrap();
    let cpu = segment_losses(&layout, &genomes[0], &bytes, 256);
    for (s, (a, b)) in gpu[0].iter().zip(&cpu).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6 * b.max(1.0),
            "crisp segment {s}: GPU {a} vs CPU {b}"
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn cuda_matches_cpu_on_crisp_jumping_program_hard_pc() {
    // Two-slot loop under discrete fetch: slot0 copies IN to R4 and jumps
    // to slot1; slot1 copies R4 to PRED and jumps back. Two microsteps
    // per bit execute exactly one loop iteration. Crisp margins make the
    // trajectory non-chaotic, so GPU and CPU must agree tightly over a
    // long life — this pins hard-PC fetch/jump semantics on device.
    let layout = Layout { regs: 8, ram: 8, prog: 2, microsteps: 2, hard_pc: true, fetch_restart: false, soft_ops: false, no_accum: false, lanes: 1, dynamic_steps: false, study_steps: 0, dynamic_emit: false, energy_cost: 0.0 };
    let engine = Engine::new(&layout).unwrap();
    let mk = |op: Op, a: usize, dst: usize, target: f32| Instr {
        op: one_hot(N_OPS, op as usize),
        a: one_hot(layout.regs, a),
        b: one_hot(layout.regs, REG_ONE),
        dst: one_hot(layout.regs + 1, dst),
        jump_offset: target,
        imm: 0.0,
        imm_vec: Vec::new(),
        imm_mix: LO,
        jump_bias: HI,
        jump_coef: 0.0,
    };
    let genome = Genome {
        prog: vec![mk(Op::Mov, REG_IN, 4, 1.0), mk(Op::Mov, 4, REG_PRED, -1.0)],
        init_regs: {
            let mut r = vec![0.0; layout.regs];
            r[REG_PRED] = 0.5;
            r
        },
        init_ram: vec![0.0; layout.ram],
    };
    let genomes = vec![genome; 128];
    let bytes: Vec<u8> = (0..1024u32).map(|i| (i * 57 + 3) as u8).collect();
    let gpu = engine.segment_losses(&genomes, &bytes, 256, bytes.len()).unwrap();
    let cpu = segment_losses(&layout, &genomes[0], &bytes, 256);
    for (s, (a, b)) in gpu[0].iter().zip(&cpu).enumerate() {
        assert!(
            (a - b).abs() <= 1e-6 * b.max(1.0),
            "crisp jumping segment {s}: GPU {a} vs CPU {b}"
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn debug_trials_segments() {
    let layout = Layout::default(); // soft PC
    let engine = Engine::new(&layout).unwrap();
    let genomes: Vec<_> = (0..128)
        .map(|i| sample_genome(&layout, &mut stream_rng(42, i)))
        .collect();
    let bytes: Vec<u8> = (0..256u32).map(|i| (i * 37 + 11) as u8).collect();
    let gpu = engine.segment_losses(&genomes, &bytes, 64, 128).unwrap();
    for i in [0usize, 1, 29, 30, 31] {
        let cpu = segment_losses_trials(&layout, &genomes[i], &bytes, 64, 128);
        let cpu_full = segment_losses(&layout, &genomes[i], &bytes, 64);
        println!("genome {i}: gpu {:?} cpu_trials {:?} cpu_full {:?}", gpu[i], cpu, cpu_full);
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn cuda_matches_cpu_on_online_markov_context_learner() {
    use bitlearn::softcpu::REG_ERR;
    let layout = Layout {
        regs: 12,
        ram: 32,
        prog: 4,
        microsteps: 4,
        hard_pc: true,
        fetch_restart: true,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    let engine = Engine::new(&layout).unwrap();
    let mk = |op: Op, a: usize, b: usize, dst: usize, imm: f32, imm_mix: f32| Instr {
        op: one_hot(N_OPS, op as usize),
        a: one_hot(layout.regs, a),
        b: one_hot(layout.regs, b),
        dst: one_hot(layout.regs + 1, dst),
        jump_offset: 0.0,
        imm,
        imm_mix,
        jump_bias: LO,
        jump_coef: 0.0,
    };
    let learner = Genome {
        prog: vec![
            mk(Op::Accum, 4, REG_ERR, layout.regs, 0.0, 0.0),
            mk(Op::Add, 4, 4, 4, 0.0, LO),
            mk(Op::Add, 4, REG_IN, 4, 0.0, LO),
            mk(Op::Load, 4, REG_ONE, REG_PRED, 0.0, LO),
        ],
        init_regs: vec![0.0; layout.regs],
        init_ram: vec![0.0; layout.ram],
    };
    let genomes = vec![learner; 64];
    let bytes: Vec<u8> = (0..4096u32).map(|i| if i % 2 == 0 { 0x3C } else { 0xA5 }).collect();
    let gpu = engine.segment_losses(&genomes, &bytes, 512, 2048).unwrap();
    let cpu = segment_losses_trials(&layout, &genomes[0], &bytes, 512, 2048);
    for (s, (a, b)) in gpu[0].iter().zip(&cpu).enumerate() {
        assert!(
            (a - b).abs() <= 1e-5 * b.max(1.0),
            "online markov learner segment {s}: GPU {a} vs CPU {b}"
        );
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn cuda_matches_cpu_on_hard_pc_soft_ops() {
    for no_accum in [false, true] {
        let layout = Layout {
            regs: 12,
            ram: 32,
            prog: 16,
            microsteps: 4,
            hard_pc: true,
            fetch_restart: false,
            soft_ops: true,
            no_accum,
            lanes: 1,
            dynamic_steps: false,
            study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
        };
        let engine = Engine::new(&layout).unwrap();
        let genomes: Vec<_> = (0..64)
            .map(|i| sample_genome(&layout, &mut stream_rng(99, i)))
            .collect();
        let bytes: Vec<u8> = (0..512u32).map(|i| (i * 73 + 19) as u8).collect();
        let gpu = engine.segment_losses(&genomes, &bytes, 128, 256).unwrap();
        for (gi, g) in genomes.iter().enumerate() {
            let cpu = segment_losses_trials(&layout, g, &bytes, 128, 256);
            for (s, (a, b)) in gpu[gi].iter().zip(&cpu).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4 * b.max(1.0),
                    "hard_pc+soft_ops(no_accum={no_accum}) genome {gi} segment {s}: GPU {a} vs CPU {b}"
                );
            }
        }
    }
}
