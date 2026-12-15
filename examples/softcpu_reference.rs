//! Reference lines for the softcpu substrate: what constructed in-life
//! learners reach on held-out text, as a function of RAM size and life
//! length. These are measurements of reachability, never seeds.
//!
//! Learner (4 instructions, one bit per pass, blank RAM, log-odds output):
//!   STORE sink <- ram[R4] += lr * ERR   (online logistic SGD on the last context)
//!   ADD   R4   <- R4 + R4               (shift history; general registers wrap mod 2M)
//!   ADD   R4   <- R4 + IN               (append revealed bit)
//!   LOAD  PRED <- ram[R4]               (predict from the new context)
//! With RAM = 2^k the context is exactly the last k revealed bits.
//!
//! Run: `cargo run --release --example softcpu_reference -- <data.bin>`

use bitlearn::softcpu::{
    segment_losses, Genome, Instr, Layout, Op, N_OPS, REG_ERR, REG_IN, REG_ONE, REG_PRED,
};
use rayon::prelude::*;

const HI: f32 = 20.0;
const LO: f32 = -20.0;

fn one_hot(n: usize, i: usize) -> Vec<f32> {
    (0..n).map(|j| if j == i { HI } else { LO }).collect()
}

fn instr(layout: &Layout, op: Op, a: usize, b: usize, dst: usize) -> Instr {
    Instr {
        op: one_hot(N_OPS, op as usize),
        a: one_hot(layout.regs, a),
        b: one_hot(layout.regs, b),
        dst: one_hot(layout.regs + 1, dst),
        jump_offset: 0.0,
        imm: 0.0,
        imm_vec: Vec::new(),
        imm_mix: LO,
        jump_bias: LO,
        jump_coef: 0.0,
    }
}

fn history_learner(layout: &Layout, lr: f32) -> Genome {
    let mut store = instr(layout, Op::Accum, 4, REG_ERR, layout.regs);
    store.imm = 0.0;
    store.imm_mix = if lr >= 1.0 { LO } else { ((1.0 - lr) / lr).ln() };
    Genome {
        prog: vec![
            store,
            instr(layout, Op::Add, 4, 4, 4),
            instr(layout, Op::Add, 4, REG_IN, 4),
            instr(layout, Op::Load, 4, REG_ONE, REG_PRED),
        ],
        init_regs: vec![0.0; layout.regs],
        init_ram: vec![0.0; layout.ram],
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read data");
    // Unexposed region (evolution cursors never pass 20 MB in these runs).
    let base = 20_000_000usize;
    let lives = [1024usize, 8192, 65536];
    let n_windows = 8usize;
    println!("| RAM (k bits) | lr | life 1 KiB | life 8 KiB | life 64 KiB |");
    println!("|---|---|---|---|---|");
    for k in [5u32, 8, 10, 12] {
        let layout = Layout {
            regs: 12,
            ram: 1 << k,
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
        for lr in [0.25f32, 0.5, 1.0] {
            let g = history_learner(&layout, lr);
            let row: Vec<f64> = lives
                .iter()
                .map(|&life| {
                    let bpbs: Vec<f64> = (0..n_windows)
                        .into_par_iter()
                        .map(|w| {
                            let start = base + w * 1_000_000;
                            let bytes = &data[start..start + life];
                            segment_losses(&layout, &g, bytes, life).iter().sum::<f64>()
                                / life as f64
                        })
                        .collect();
                    bpbs.iter().sum::<f64>() / bpbs.len() as f64
                })
                .collect();
            println!(
                "| {} ({k}) | {lr} | {:.4} | {:.4} | {:.4} |",
                1usize << k,
                row[0],
                row[1],
                row[2]
            );
        }
    }
}
