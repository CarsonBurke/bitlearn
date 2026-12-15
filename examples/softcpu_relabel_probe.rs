//! Does per-life byte relabeling flip the ranking between a fitted
//! champion and a constructed within-life context learner?
//!
//! Scores three genomes on the same underlying windows, plain and
//! relabeled per life: the saved stationary champion, a constructed
//! 5-bit context learner (diagnostic witness only, never a seed), and a
//! constant p=0.5 control. Run:
//! `cargo run --release --example softcpu_relabel_probe -- <data.bin> <champion.json>`

use bitlearn::softcpu::{relabeled_window, segment_losses_trials, Genome, Instr, Layout, Op, N_OPS};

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

fn bpb(layout: &Layout, g: &Genome, bytes: &[u8], life: usize) -> f64 {
    segment_losses_trials(layout, g, bytes, bytes.len(), life)
        .iter()
        .sum::<f64>()
        / bytes.len() as f64
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("data");
    let champion: Genome =
        serde_json::from_slice(&std::fs::read(&args[2]).expect("champion")).expect("champion json");

    // Machine flags follow the champion under test (pass the same
    // --fetch-restart / --microsteps the champion evolved with).
    let mut layout = Layout::default();
    layout.hard_pc = true;
    layout.fetch_restart = args.iter().any(|s| s == "--fetch-restart");
    layout.microsteps = args
        .iter()
        .position(|s| s == "--microsteps")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    layout.prog = 256;

    // Constructed context learner padded to the 6-step per-bit cycle:
    // ACCUM/ shift/ append/ LOAD plus two sink NOPs, blank RAM at birth.
    let mut s0 = instr(&layout, Op::Accum, 4, 2, layout.regs);
    s0.imm = 0.0;
    s0.imm_mix = 0.0; // 1 - sigmoid(0) = 0.5 step size
    let learner = Genome {
        prog: vec![
            s0,
            instr(&layout, Op::Add, 4, 4, 4),
            instr(&layout, Op::Add, 4, 0, 4),
            instr(&layout, Op::Load, 4, 3, 1),
            instr(&layout, Op::Mov, 3, 3, layout.regs),
            instr(&layout, Op::Mov, 3, 3, layout.regs),
        ],
        init_regs: vec![0.0; layout.regs],
        init_ram: vec![0.0; layout.ram],
    };
    // Constant control: never writes PRED, so p = sigmoid(0) = 0.5.
    let constant = Genome {
        prog: vec![instr(&layout, Op::Mov, 3, 3, layout.regs)],
        init_regs: vec![0.0; layout.regs],
        init_ram: vec![0.0; layout.ram],
    };

    // Score at the champion's native 1 KiB life and at 8 KiB, plain and
    // relabeled per life. Relabeled bytes are built once at 1 KiB grain;
    // an 8 KiB life then spans eight permutations (a harder, changing
    // world), which is labelled as such rather than hidden.
    let grain = 1024usize;
    let plain: Vec<u8> = (0..8)
        .flat_map(|w| data[20_000_000 + w * 1_000_000..20_000_000 + w * 1_000_000 + 8192].to_vec())
        .collect();
    let relabeled = relabeled_window(1, 0, &plain, grain);

    for life in [1024usize, 8192] {
        for (label, bytes) in [("plain", &plain), ("relabeled", &relabeled)] {
            println!(
                "life {life} {label}: champion {:.4} | context-learner {:.4} | constant {:.4}",
                bpb(&layout, &champion, bytes, life),
                bpb(&layout, &learner, bytes, life),
                bpb(&layout, &constant, bytes, life),
            );
        }
    }
}
