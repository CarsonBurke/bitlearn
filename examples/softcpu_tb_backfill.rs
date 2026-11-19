//! Backfill TensorBoard events from a softcpu history JSON into a logdir.
//!
//! Run: `cargo run --release --example softcpu_tb_backfill -- <history.json> <tb_logdir>`

use bitlearn::tb::TbLogger;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let history: Vec<serde_json::Value> =
        serde_json::from_slice(&std::fs::read(&args[1]).expect("read history"))
            .expect("history json");
    let mut tb = TbLogger::create(&args[2], 0).expect("TensorBoard logdir");
    for h in &history {
        let step = h["generation"].as_i64().unwrap();
        tb.add_scalar("train/mean_bpb", h["mean_bpb"].as_f64().unwrap(), step)
            .unwrap();
        tb.add_scalar("train/best_bpb", h["best_bpb"].as_f64().unwrap(), step)
            .unwrap();
        if let Some(segs) = h["best_segment_bpbs"].as_array() {
            for (i, b) in segs.iter().enumerate() {
                tb.add_scalar(&format!("train/best_segment{i}_bpb"), b.as_f64().unwrap(), step)
                    .unwrap();
            }
        }
    }
    tb.flush().unwrap();
    println!("wrote {} generations to {}", history.len(), args[2]);
}
