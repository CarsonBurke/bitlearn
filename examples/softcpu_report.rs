//! Report on an evolved softcpu program: effective listing, execution
//! census, prediction behaviour, and a bit-level transcript excerpt.
//!
//! Run: `cargo run --release --example softcpu_report -- <genome.json> <data.bin> <report.md>`

use bitlearn::softcpu::{
    describe_program, segment_losses, suffix_loss_after_prefix, trace_life, Genome, Layout,
    PrefixMode, REG_ERR, REG_IN, REG_PRED,
};
use std::fmt::Write as _;

fn fmt_vec(v: &[f32], n: usize) -> String {
    v[..n.min(v.len())]
        .iter()
        .map(|x| format!("{x:+.3}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let genome: Genome =
        serde_json::from_slice(&std::fs::read(&args[1]).expect("read genome")).expect("genome");
    let data = std::fs::read(&args[2]).expect("read data");
    let mut layout = Layout::default();
    layout.hard_pc = args.iter().any(|s| s == "--hard-pc");
    layout.soft_ops = args.iter().any(|s| s == "--soft-ops");
    layout.no_accum = args.iter().any(|s| s == "--no-accum");
    layout.fetch_restart = args.iter().any(|s| s == "--fetch-restart");
    if let Some(i) = args.iter().position(|s| s == "--microsteps") {
        layout.microsteps = args[i + 1].parse().expect("microsteps");
    }
    let window = &data[1_000_000..1_000_000 + 8192];
    let trace = trace_life(&layout, &genome, &window[..1024]);
    let total_loss: f64 = segment_losses(&layout, &genome, window, 4096).iter().sum();
    let bpb = total_loss / window.len() as f64;

    let total_pc: f32 = trace.pc_mass.iter().sum();
    let total_op: f32 = trace.op_mass.iter().sum();
    let total_rw: f32 = trace.reg_write_mass.iter().sum();
    const OPS: [&str; 18] = [
        "MOV", "ADD", "SUB", "MUL", "DIV", "NEG", "ABS", "MIN", "MAX", "CMP", "LOAD", "STORE",
        "ACCUM", "SUM", "PERM", "LANE", "YIELD", "RDBUF",
    ];

    // Prediction behaviour statistics over the traced life.
    let preds: Vec<f64> = trace.bits.iter().map(|b| b.p).collect();
    let mean_p = preds.iter().sum::<f64>() / preds.len() as f64;
    let var_p = preds.iter().map(|p| (p - mean_p).powi(2)).sum::<f64>() / preds.len() as f64;
    let mean_bit = trace.bits.iter().map(|b| b.bit as f64).sum::<f64>() / trace.bits.len() as f64;
    // Correlation of prediction with the previous revealed bit and with
    // position-in-byte (a clock would load on the latter).
    let (mut cov_prev, mut cov_pos) = (0.0, 0.0);
    for (i, b) in trace.bits.iter().enumerate().skip(1) {
        cov_prev += (b.p - mean_p) * (trace.bits[i - 1].bit as f64 - mean_bit);
        let pos_mean_p: f64 = preds.iter().step_by(8).sum::<f64>() / (preds.len() / 8) as f64;
        let _ = pos_mean_p;
        cov_pos += 0.0;
        let _ = cov_pos;
        break;
    }
    let mut p_by_pos = [0.0f64; 8];
    let mut bit_by_pos = [0.0f64; 8];
    for (i, b) in trace.bits.iter().enumerate() {
        p_by_pos[i % 8] += b.p;
        bit_by_pos[i % 8] += b.bit as f64;
    }
    let n_pos = (trace.bits.len() / 8) as f64;
    for v in p_by_pos.iter_mut().chain(bit_by_pos.iter_mut()) {
        *v /= n_pos;
    }
    // Lag correlation: prediction vs bit k steps ago, k=1..8.
    let mut lag_corr = Vec::new();
    for lag in 1..=8usize {
        let mut cov = 0.0;
        let mut n = 0.0;
        for i in lag..trace.bits.len() {
            cov += (trace.bits[i].p - mean_p) * (trace.bits[i - lag].bit as f64 - mean_bit);
            n += 1.0;
        }
        let var_bit = mean_bit * (1.0 - mean_bit);
        lag_corr.push(cov / n / (var_p.sqrt() * var_bit.sqrt()).max(1e-12));
    }
    let _ = cov_prev;

    // RAM/register usage over the life.
    let mut ram_max = vec![0.0f32; layout.ram];
    let mut reg_max = vec![0.0f32; layout.regs];
    for b in &trace.bits {
        for (i, v) in b.ram.iter().enumerate() {
            ram_max[i] = ram_max[i].max(v.abs());
        }
        for (i, v) in b.regs.iter().enumerate() {
            reg_max[i] = reg_max[i].max(v.abs());
        }
    }
    let ram_used = ram_max.iter().filter(|&&v| v > 0.01).count();
    let final_ram_entropy_state = &trace.bits.last().unwrap().ram;

    let (mut inf, mut neu, mut opp, mut nb) = (0.0, 0.0, 0.0, 0.0);
    for chunk in window.chunks(4096) {
        inf += suffix_loss_after_prefix(&layout, &genome, chunk, 2048, PrefixMode::Informative);
        neu += suffix_loss_after_prefix(&layout, &genome, chunk, 2048, PrefixMode::Neutral);
        opp += suffix_loss_after_prefix(&layout, &genome, chunk, 2048, PrefixMode::Opposite);
        nb += (chunk.len() - 2048) as f64;
    }

    let mut out = String::new();
    let _ = writeln!(out, "# Evolved softcpu program — inspection report\n");
    let _ = writeln!(
        out,
        "Genome: `{}` · Life data: bytes 1,000,000..1,008,192 of `{}` (disjoint from the run's first window) · Traced life: first 1024 bytes of that window.\n",
        args[1], args[2]
    );
    let _ = writeln!(out, "## Headline numbers\n");
    let _ = writeln!(out, "- Life bpb over 8192 bytes: **{bpb:.4}** (fair coin 8.0; best single constant ≈7.95 on this corpus)");
    let _ = writeln!(
        out,
        "- Suffix bpb after informative / neutral / opposite 2048-byte prefix: {:.4} / {:.4} ({:+.4}) / {:.4} ({:+.4})",
        inf / nb,
        neu / nb,
        neu / nb - inf / nb,
        opp / nb,
        opp / nb - inf / nb
    );
    let _ = writeln!(
        out,
        "- Prediction mean {:.4}, sd {:.4}; bit mean {:.4}",
        mean_p,
        var_p.sqrt(),
        mean_bit
    );
    let _ = writeln!(
        out,
        "- Lag correlations of prediction with bits 1..8 steps ago: {}",
        lag_corr.iter().map(|c| format!("{c:+.3}")).collect::<Vec<_>>().join(" ")
    );
    let _ = writeln!(out, "- Mean prediction by bit position in byte: {}", p_by_pos.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" "));
    let _ = writeln!(out, "- Mean actual bit by position:       {}", bit_by_pos.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(" "));
    let _ = writeln!(out, "- RAM cells ever exceeding |0.01|: {ram_used}/{}\n", layout.ram);

    let _ = writeln!(out, "## Effective program (argmax per slot, weights in parentheses)\n");
    let _ = writeln!(out, "```");
    for line in describe_program(&layout, &genome) {
        let _ = writeln!(out, "{line}");
    }
    let _ = writeln!(out, "```\n");

    let _ = writeln!(out, "## Execution census (traced life, {} microsteps)\n", trace.bits.len() * layout.microsteps);
    let _ = writeln!(out, "PC mass by slot (%): {}", trace.pc_mass.iter().map(|m| format!("{:.1}", 100.0 * m / total_pc)).collect::<Vec<_>>().join(" "));
    let _ = writeln!(
        out,
        "Opcode mass (%): {}",
        OPS.iter()
            .zip(&trace.op_mass)
            .map(|(n, m)| format!("{n} {:.1}", 100.0 * m / total_op))
            .collect::<Vec<_>>()
            .join(" · ")
    );
    let _ = writeln!(
        out,
        "Register write mass (%): {}",
        trace
            .reg_write_mass
            .iter()
            .enumerate()
            .map(|(i, m)| format!("R{i} {:.1}", 100.0 * m / total_rw))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let _ = writeln!(out, "Max |register| reached: {}", fmt_vec(&reg_max, layout.regs));
    let _ = writeln!(out, "Max |RAM cell| reached: {}", fmt_vec(&ram_max, layout.ram));
    let _ = writeln!(out, "Final RAM: {}\n", fmt_vec(final_ram_entropy_state, layout.ram));

    let _ = writeln!(out, "## Transcript excerpt (first 8 bytes = 64 bits)\n");
    let _ = writeln!(out, "Columns: bit index, byte (hex/char), position, actual bit, prediction p (before reveal), loss, then registers after the bit's {} microsteps: IN PRED ERR ONE R4..R7, and top PC slot.\n", layout.microsteps);
    let _ = writeln!(out, "```");
    for (i, b) in trace.bits.iter().take(64).enumerate() {
        let ch = if b.byte.is_ascii_graphic() || b.byte == b' ' {
            (b.byte as char).to_string()
        } else {
            ".".into()
        };
        let top_pc = b
            .pc
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.total_cmp(y.1))
            .map(|(k, &w)| format!("slot {k} ({w:.2})"))
            .unwrap();
        let _ = writeln!(
            out,
            "bit {:3} byte {:02x} '{}' pos {} bit {} p {:.4} loss {:6.3} | IN {:+.3} PRED {:+.3} ERR {:+.3} ONE {:+.2} R4..7 {} | pc {}",
            i,
            b.byte,
            ch,
            i % 8,
            b.bit as u32,
            b.p,
            b.loss,
            b.regs[REG_IN],
            b.regs[REG_PRED],
            b.regs[REG_ERR],
            b.regs[3],
            fmt_vec(&b.regs[4..8.min(layout.regs)], 4),
            top_pc
        );
    }
    let _ = writeln!(out, "```\n");

    let _ = writeln!(out, "## Byte-level rollup (every 16th byte of the traced life)\n");
    let _ = writeln!(out, "```");
    for byte_i in (0..trace.bits.len() / 8).step_by(16) {
        let chunk = &trace.bits[byte_i * 8..byte_i * 8 + 8];
        let loss: f64 = chunk.iter().map(|b| b.loss).sum();
        let last = chunk.last().unwrap();
        let _ = writeln!(
            out,
            "byte {:4} '{:02x}' loss {:6.3} PRED {:+.3} ram[0..8] {}",
            byte_i,
            last.byte,
            loss,
            last.regs[REG_PRED],
            fmt_vec(&last.ram, 8)
        );
    }
    let _ = writeln!(out, "```");

    std::fs::write(&args[3], &out).expect("write report");
    println!("wrote {}", args[3]);
    print!("{out}");
}
