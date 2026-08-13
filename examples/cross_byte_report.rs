//! Generate a self-contained HTML report from one complete held-out prediction
//! episode of the constructed cross-byte learner.
//!
//! Run: `cargo run --release --example cross_byte_report`

use std::fmt::Write as _;
use std::path::Path;

use bitlearn::chem::eval_genome_trace;
use bitlearn::config::Config;
use bitlearn::data::load_corpus;
use bitlearn::genome::{cross_byte_chain_scaffold, CROSS_BYTE_CHAIN_MIN_LEN};

const REPORT_PATH: &str = "runs/cross_byte_chain/prediction_report.html";
const SAMPLE_START: usize = 512;
const SAMPLE_LEN: usize = 96;

#[derive(Debug)]
struct BytePrediction {
    actual: u8,
    hard: u8,
    nll: f64,
    correct_bits: usize,
    probabilities: [f64; 8],
}

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
}

fn byte_glyph(byte: u8) -> String {
    match byte {
        b' ' => "␠".into(),
        b'\n' => "↵".into(),
        b'\r' => "␍".into(),
        b'\t' => "⇥".into(),
        0x21..=0x7e => html_escape(&(byte as char).to_string()),
        _ => "·".into(),
    }
}

fn mean_bpb(rows: &[BytePrediction]) -> f64 {
    rows.iter().map(|r| r.nll).sum::<f64>() / rows.len().max(1) as f64
}

fn line_svg(values: &[f64], width: f64, height: f64) -> String {
    let observed_lo = values.iter().copied().fold(f64::INFINITY, f64::min);
    let observed_hi = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let lo = observed_lo.min(8.0).floor();
    let hi = observed_hi.max(8.0).ceil();
    let span = (hi - lo).max(1e-9);
    let left = 45.0;
    let right = 10.0;
    let top = 8.0;
    let bottom = 24.0;
    let plot_width = width - left - right;
    let plot_height = height - top - bottom;
    let points = values
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let x = left + i as f64 * plot_width / values.len().saturating_sub(1).max(1) as f64;
            let y = top + (hi - v) / span * plot_height;
            format!("{x:.1},{y:.1}")
        })
        .collect::<Vec<_>>()
        .join(" ");
    let baseline_y = top + (hi - 8.0) / span * plot_height;
    let plot_bottom = top + plot_height;
    let mut grid = String::new();
    for tick in lo as i32..=hi as i32 {
        let y = top + (hi - tick as f64) / span * plot_height;
        let color = if tick == 8 { "#fb7185" } else { "#263348" };
        let dash = if tick == 8 { "5 5" } else { "2 4" };
        write!(
            grid,
            r##"<line x1="{left}" y1="{y:.1}" x2="{}" y2="{y:.1}" stroke="{color}" stroke-dasharray="{dash}" opacity=".65"/><text x="37" y="{:.1}" fill="#90a0b7" font-size="11" text-anchor="end">{tick}</text>"##,
            width - right,
            y + 4.0,
        )
        .expect("writing to String cannot fail");
    }
    format!(
        r##"<svg viewBox="0 0 {width} {height}" role="img" aria-label="Rolling bits per byte, y-axis from {lo:.0} to {hi:.0}">
<defs><linearGradient id="area" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7dd3fc" stop-opacity=".35"/><stop offset="1" stop-color="#7dd3fc" stop-opacity="0"/></linearGradient></defs>
{grid}
<text x="8" y="14" fill="#90a0b7" font-size="10">bpb</text>
<text x="{}" y="{:.1}" fill="#fb7185" font-size="10" text-anchor="end">blank 8.0</text>
<polyline points="{left},{plot_bottom} {points} {},{plot_bottom}" fill="url(#area)" stroke="none"/>
<polyline points="{points}" fill="none" stroke="#7dd3fc" stroke-width="2.4" vector-effect="non-scaling-stroke"/>
</svg>"##,
        width - right - 4.0,
        baseline_y - 5.0,
        width - right
    )
}

fn main() -> anyhow::Result<()> {
    let cfg = Config::default();
    let corpus = load_corpus(&cfg.data)?;
    let (_, _, val) = corpus.train_pool_and_val(cfg.train_bytes, cfg.val_bytes)?;
    let episode = val
        .byte_windows(cfg.train_bytes)
        .next()
        .expect("validation must contain one complete episode");
    let genome = cross_byte_chain_scaffold(CROSS_BYTE_CHAIN_MIN_LEN, 0.12);
    let (stats, trace) = eval_genome_trace(
        &genome,
        &episode,
        cfg.ops_per_step,
        cfg.eps,
        cfg.hard_ops_budget,
    );
    assert_eq!(trace.len(), episode.n_bits());

    let mut rows = Vec::with_capacity(episode.n_bytes());
    for (byte_i, bits) in trace.chunks_exact(8).enumerate() {
        let mut hard = 0u8;
        let mut probabilities = [0.0; 8];
        let mut correct_bits = 0usize;
        for (phase, record) in bits.iter().enumerate() {
            let guess = u8::from(record.p >= 0.5);
            hard |= guess << (7 - phase);
            probabilities[phase] = record.p;
            correct_bits += usize::from(guess == record.true_bit);
        }
        rows.push(BytePrediction {
            actual: episode.bytes[byte_i],
            hard,
            nll: bits.iter().map(|r| r.nll_bits).sum(),
            correct_bits,
            probabilities,
        });
    }

    let bit_accuracy =
        rows.iter().map(|r| r.correct_bits).sum::<usize>() as f64 / episode.n_bits() as f64;
    let brier = trace
        .iter()
        .map(|r| (r.p - r.true_bit as f64).powi(2))
        .sum::<f64>()
        / trace.len() as f64;
    let mean_confidence =
        trace.iter().map(|r| (r.p - 0.5).abs() * 2.0).sum::<f64>() / trace.len() as f64;
    let first_1k = mean_bpb(&rows[..rows.len().min(1024)]);
    let last_1k = mean_bpb(&rows[rows.len().saturating_sub(1024)..]);
    let rolling = rows.chunks(128).map(mean_bpb).collect::<Vec<_>>();

    let mut calibration = [(0usize, 0usize, 0.0f64); 10];
    for r in &trace {
        let bin = ((r.p * 10.0).floor() as usize).min(9);
        calibration[bin].0 += 1;
        calibration[bin].1 += r.true_bit as usize;
        calibration[bin].2 += r.p;
    }

    let sample_start = SAMPLE_START.min(rows.len());
    let sample_end = (sample_start + SAMPLE_LEN).min(rows.len());
    let sample_text = String::from_utf8_lossy(&episode.bytes[sample_start..sample_end]);
    let mut table = String::new();
    for (offset, row) in rows[sample_start..sample_end].iter().enumerate() {
        let probs = row
            .probabilities
            .iter()
            .enumerate()
            .map(|(phase, p)| {
                let truth = (row.actual >> (7 - phase)) & 1;
                let correct = (u8::from(*p >= 0.5) == truth) as u8;
                format!(
                    "<span class=\"prob {}\" title=\"bit {phase}: truth={truth}, p(1)={p:.4}\">{p:.2}</span>",
                    if correct == 1 { "right" } else { "wrong" }
                )
            })
            .collect::<Vec<_>>()
            .join("");
        writeln!(
            table,
            "<tr data-errors=\"{}\"><td>{}</td><td class=\"glyph\">{}</td><td><code>{:02X}</code></td><td class=\"glyph\">{}</td><td><code>{:02X}</code></td><td>{}/8</td><td>{:.3}</td><td class=\"probs\">{}</td></tr>",
            8 - row.correct_bits,
            sample_start + offset,
            byte_glyph(row.actual),
            row.actual,
            byte_glyph(row.hard),
            row.hard,
            row.correct_bits,
            row.nll,
            probs,
        )?;
    }

    let mut calibration_html = String::new();
    for (i, &(count, ones, p_sum)) in calibration.iter().enumerate() {
        let predicted = if count == 0 {
            0.0
        } else {
            p_sum / count as f64
        };
        let observed = if count == 0 {
            0.0
        } else {
            ones as f64 / count as f64
        };
        writeln!(
            calibration_html,
            "<div class=\"cal-row\"><span>{:.1}–{:.1}</span><div class=\"bar\"><i style=\"width:{:.1}%\"></i><b style=\"left:{:.1}%\"></b></div><strong>{:.3}</strong><small>n={}</small></div>",
            i as f64 / 10.0,
            (i + 1) as f64 / 10.0,
            100.0 * observed,
            100.0 * predicted,
            observed,
            count,
        )?;
    }

    let report = format!(
        r#"<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>bitlearn · held-out prediction episode</title>
<style>
:root{{--bg:#080c14;--panel:#101826;--panel2:#151f31;--text:#e6edf7;--muted:#90a0b7;--blue:#7dd3fc;--green:#5eead4;--red:#fb7185;--line:#263348}}
*{{box-sizing:border-box}} body{{margin:0;background:radial-gradient(circle at 15% 0,#12223a 0,transparent 34%),var(--bg);color:var(--text);font:14px/1.5 Inter,ui-sans-serif,system-ui,sans-serif}}
main{{max-width:1180px;margin:auto;padding:54px 28px 80px}} .eyebrow{{color:var(--blue);font-size:12px;font-weight:750;letter-spacing:.15em;text-transform:uppercase}}
h1{{font-size:clamp(32px,5vw,58px);line-height:1.03;letter-spacing:-.045em;margin:10px 0 14px;max-width:850px}} .lede{{color:var(--muted);font-size:17px;max-width:800px;margin-bottom:32px}}
.grid{{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}} .card,.panel{{background:linear-gradient(145deg,var(--panel2),var(--panel));border:1px solid var(--line);border-radius:15px;box-shadow:0 16px 50px #0005}}
.card{{padding:18px}} .card small{{display:block;color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.09em}} .card strong{{font-size:28px;letter-spacing:-.03em}} .card em{{display:block;color:var(--green);font-style:normal;font-size:12px}}
.panel{{padding:22px;margin-top:14px}} h2{{font-size:19px;margin:0 0 4px}} .sub{{color:var(--muted);margin:0 0 18px}} svg{{width:100%;height:220px;overflow:visible}}
.two{{display:grid;grid-template-columns:1.4fr 1fr;gap:14px}} .sample{{font:13px/1.6 ui-monospace,SFMono-Regular,monospace;background:#080d17;border:1px solid var(--line);border-radius:9px;padding:13px;white-space:pre-wrap;overflow-wrap:anywhere;color:#c9d6e8}}
.cal-row{{display:grid;grid-template-columns:58px 1fr 48px 62px;gap:8px;align-items:center;margin:7px 0;color:var(--muted);font-size:11px}} .bar{{height:8px;background:#09101c;border-radius:9px;position:relative;overflow:visible}} .bar i{{height:100%;display:block;background:var(--green);border-radius:9px}} .bar b{{position:absolute;width:2px;height:14px;top:-3px;background:var(--blue)}}
.table-wrap{{overflow:auto;max-height:620px;border:1px solid var(--line);border-radius:10px}} table{{border-collapse:collapse;width:100%;min-width:940px}} th{{position:sticky;top:0;background:#111a29;color:var(--muted);z-index:1;text-align:left;font-size:11px;letter-spacing:.06em;text-transform:uppercase}} th,td{{padding:9px 10px;border-bottom:1px solid #202b3c}} td{{font-variant-numeric:tabular-nums}} .glyph{{font-size:17px}} code{{color:#b7c8dc}} .probs{{white-space:nowrap}} .prob{{display:inline-block;padding:3px 4px;margin:1px;border-radius:4px;font:10px ui-monospace,monospace}} .right{{background:#173934;color:#8ef1df}} .wrong{{background:#46202b;color:#ff9caf}}
.controls{{display:flex;justify-content:flex-end;margin:-34px 0 10px}} button{{background:#182438;color:var(--text);border:1px solid #30405a;border-radius:8px;padding:7px 11px;cursor:pointer}} footer{{color:var(--muted);margin-top:22px;font-size:12px}}
@media(max-width:850px){{.grid{{grid-template-columns:repeat(2,1fr)}}.two{{grid-template-columns:1fr}}}} @media(max-width:520px){{main{{padding:32px 14px}}.grid{{grid-template-columns:1fr 1fr}}.card strong{{font-size:22px}}}}
</style></head><body><main>
<div class="eyebrow">bitlearn · real held-out trace</div><h1>One genome learning while it predicts.</h1>
<p class="lede">A complete 8,192-byte validation episode, predicted one UTF-8 bit at a time. The 8,160-entry table began at exactly 0.5 and adapted online. Later-bit byte guesses below are teacher-forced: each conditional sees the actual preceding bits of that byte.</p>
<section class="grid">
<div class="card"><small>Raw episode bpb</small><strong>{:.4}</strong><em>before compute + description charges</em></div>
<div class="card"><small>Bit accuracy</small><strong>{:.1}%</strong><em>{} predictions</em></div>
<div class="card"><small>Brier score</small><strong>{:.4}</strong><em>lower is better</em></div>
<div class="card"><small>Mean confidence</small><strong>{:.1}%</strong><em>distance from p = 0.5</em></div>
</section>
<section class="panel"><h2>Surprisal through the episode</h2><p class="sub">Bits per byte in consecutive 128-byte blocks. Dashed line is an unlearned p=0.5 model. First 1 KiB: {:.3} bpb · last 1 KiB: {:.3} bpb. Content difficulty also changes, so this is descriptive rather than a causal learning curve.</p>{}</section>
<section class="two"><div class="panel"><h2>Sample input</h2><p class="sub">Held-out bytes {}–{} after 512 bytes of online adaptation.</p><div class="sample">{}</div></div>
<div class="panel"><h2>Calibration</h2><p class="sub">Green is observed frequency of 1; blue marker is mean predicted probability.</p>{}</div></section>
<section class="panel"><h2>Teacher-forced prediction detail</h2><p class="sub">A hard byte guess thresholds each conditional bit probability at 0.5. Hover a probability for truth and exact p(1).</p><div class="controls"><button id="toggle">Show errors only</button></div><div class="table-wrap"><table><thead><tr><th>Offset</th><th>Actual</th><th>Hex</th><th>Hard guess</th><th>Hex</th><th>Bits right</th><th>Surprisal</th><th>p(bit=1), MSB → LSB</th></tr></thead><tbody>{}</tbody></table></div></section>
<footer>Genome: previous-byte-low5 × within-byte-prefix online learner · rate 0.12 selected on a disjoint train-pool calibration grid · L={} cells · {} scalar ops/bit · state resets at episode boundary · this is the first complete episode from the named validation split.</footer>
</main><script>const b=document.querySelector('#toggle');let errors=false;b.onclick=()=>{{errors=!errors;document.querySelectorAll('tbody tr').forEach(r=>r.hidden=errors&&r.dataset.errors==='0');b.textContent=errors?'Show all':'Show errors only';}};</script></body></html>"#,
        stats.bpb(),
        100.0 * bit_accuracy,
        trace.len(),
        brier,
        100.0 * mean_confidence,
        first_1k,
        last_1k,
        line_svg(&rolling, 1000.0, 220.0),
        sample_start,
        sample_end,
        html_escape(&sample_text),
        calibration_html,
        table,
        genome.len(),
        stats.ops_executed / stats.n_steps.max(1),
    );

    let path = Path::new(REPORT_PATH);
    std::fs::create_dir_all(path.parent().unwrap())?;
    std::fs::write(path, report)?;
    println!("wrote {}", path.display());
    println!(
        "episode: bpb={:.6}, bit_accuracy={:.3}%, brier={:.6}",
        stats.bpb(),
        100.0 * bit_accuracy,
        brier,
    );
    Ok(())
}
