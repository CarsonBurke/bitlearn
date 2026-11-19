//! Rollout transcripts as TensorBoard text: one markdown transcript per
//! checkpoint (all windows), visible in tensorwatch's Text tab. No JSONL.
//!
//! Run: `cargo run --release --example softcpu_transcripts -- <data.bin> <tb_logdir> \
//!        label=path:microsteps:restart:step ...`

use bitlearn::softcpu::{trace_life, Genome, Layout};
use bitlearn::tb::TbLogger;
use std::fmt::Write as _;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let data = std::fs::read(&args[1]).expect("read data");
    let mut tb = TbLogger::create(&args[2], 0).expect("TensorBoard logdir");
    for spec in &args[3..] {
        let (label, rest) = spec.split_once('=').unwrap();
        let parts: Vec<&str> = rest.split(':').collect();
        let (path, microsteps, restart, step) = (parts[0], parts[1], parts[2], parts[3]);
        let mut layout = Layout::default();
        layout.hard_pc = true;
        layout.microsteps = microsteps.parse().unwrap();
        layout.fetch_restart = restart == "1";
        layout.prog = 256;
        let genome: Genome =
            serde_json::from_slice(&std::fs::read(path).expect("read genome")).expect("genome");
        let mut md = format!(
            "## {label}\n\ngenome `{path}` · prog_len {} · microsteps {} · fetch_restart {}\n",
            genome.prog.len(),
            layout.microsteps,
            layout.fetch_restart
        );
        let mut total_loss = 0.0;
        for w in 0..8usize {
            let offset = 1_000_000 + w * 65_536;
            let window = &data[offset..offset + 256];
            let trace = trace_life(&layout, &genome, window);
            let loss_bpb = trace.bits.iter().map(|b| b.loss).sum::<f64>() / window.len() as f64;
            total_loss += loss_bpb;
            let correct = trace
                .bits
                .iter()
                .filter(|b| (b.p >= 0.5) == (b.bit == 1.0))
                .count() as f64
                / trace.bits.len() as f64;
            let _ = writeln!(
                md,
                "\n### window {w} @ {offset} — loss {loss_bpb:.3} bpb, bit acc {correct:.3}\n"
            );
            let _ = writeln!(md, "```\nTEXT:\n{}\n", String::from_utf8_lossy(window));
            for i in (0..trace.bits.len()).step_by(64) {
                let chunk = &trace.bits[i..i + 64];
                let actual: String = chunk.iter().map(|b| if b.bit == 1.0 { '1' } else { '0' }).collect();
                let pred: String = chunk.iter().map(|b| if b.p >= 0.5 { '1' } else { '0' }).collect();
                let marks: String = chunk
                    .iter()
                    .map(|b| if (b.p >= 0.5) != (b.bit == 1.0) { '^' } else { ' ' })
                    .collect();
                let exec: String = chunk
                    .iter()
                    .map(|b| {
                        let (slot, &mass) = b
                            .pc
                            .iter()
                            .enumerate()
                            .max_by(|x, y| x.1.total_cmp(y.1))
                            .unwrap();
                        if mass < 0.5 {
                            '.'
                        } else {
                            char::from_digit(slot as u32, 36).unwrap_or('?')
                        }
                    })
                    .collect();
                let _ = writeln!(md, "actual {actual}\npred   {pred}\n       {marks}\ntrace  {exec}\n");
            }
            let last = trace.bits.last().unwrap();
            let _ = writeln!(
                md,
                "final regs {:?}\nfinal ram {:?}\n```",
                last.regs.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>(),
                last.ram.iter().map(|x| (x * 100.0).round() / 100.0).collect::<Vec<_>>()
            );
        }
        let step: i64 = step.parse().unwrap_or(0);
        tb.add_text(&format!("transcripts/{label}"), &md, step).unwrap();
        tb.add_scalar(
            &format!("transcripts/{label}/mean_window_bpb"),
            total_loss / 8.0,
            step,
        )
        .unwrap();
        tb.flush().unwrap();
        println!("{label}: transcript written (step {step})");
    }
}
