//! Standalone playback of CUDA-captured Boolean program states.
use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

use anyhow::{ensure, Context, Result};
use serde_json::Value;

use super::{fill_feedback, validate_genome, validate_state, Genome, Layout, State, MODEL};

const TEMPLATE: &str = include_str!("viewer.html");
const TRACE_MARKER: &str = "__SUBSTRATE_TRACE_JSON__";

/// Validate complete topology and captured transitions, then write an offline viewer.
/// No existing export is replaced. Gate inspection is not production inference.
pub fn write_html(path: &Path, trace: &Value) -> Result<()> {
    ensure!(
        trace["schema"].as_u64() == Some(5) && trace["kind"].as_str() == Some("substrate_trace"),
        "unsupported substrate trace schema/kind"
    );
    let layout: Layout =
        serde_json::from_value(trace["layout"].clone()).context("invalid trace layout")?;
    let genome: Genome =
        serde_json::from_value(trace["genome"].clone()).context("invalid trace genome")?;
    validate_genome(&layout, &genome)?;
    ensure!(
        trace["metadata"]["model"].as_str() == Some(MODEL),
        "unsupported trace model"
    );
    let frames = trace["frames"]
        .as_array()
        .context("trace frames must be an array")?;
    ensure!(
        !frames.is_empty(),
        "trace must contain at least one transition"
    );
    let mut previous = vec![genome.initial(); 3];
    let names = ["informative", "neutral_prefix", "opposite_prefix"];
    for (bit, frame) in frames.iter().enumerate() {
        ensure!(
            frame["bit"].as_u64() == Some(bit as u64),
            "trace must capture consecutive bits beginning at zero"
        );
        ensure!(
            matches!(frame["target"].as_u64(), Some(0 | 1)),
            "invalid trace target"
        );
        ensure!(
            frame["scored"].is_boolean(),
            "missing score interval marker"
        );
        let conditions = frame["conditions"]
            .as_array()
            .context("frame conditions must be an array")?;
        ensure!(
            conditions.len() == names.len(),
            "trace must contain all three feedback conditions"
        );
        for (i, condition) in conditions.iter().enumerate() {
            ensure!(
                condition["name"].as_str() == Some(names[i]),
                "incorrect feedback condition order"
            );
            let before: State = serde_json::from_value(condition["before"].clone())
                .context("invalid pre-reveal state")?;
            let after: State = serde_json::from_value(condition["after"].clone())
                .context("invalid post-reveal state")?;
            validate_state(&layout, &before)?;
            validate_state(&layout, &after)?;
            ensure!(
                before == previous[i],
                "captured trajectory is discontinuous"
            );
            let valid = condition["valid"]
                .as_bool()
                .context("missing feedback validity")?;
            let outcome = if valid {
                let value = condition["revealed_input"]
                    .as_u64()
                    .context("missing revealed input")?;
                ensure!(value <= 1, "revealed input is not a bit");
                value != 0
            } else {
                ensure!(
                    condition["revealed_input"].is_null(),
                    "neutral trace exposes a revealed input"
                );
                false
            };
            let ports: Vec<u8> = serde_json::from_value(condition["ports"].clone())
                .context("invalid feedback ports")?;
            let mut expected = vec![0; layout.port_count()];
            fill_feedback(&layout, &mut expected, before.prediction, outcome, valid);
            ensure!(
                ports == expected,
                "captured feedback does not match prediction/input/valid"
            );
            let residual = if valid {
                (outcome as i64) * (1i64 << (layout.prediction_bits + 1))
                    - (2 * before.prediction as i64 + 1)
            } else {
                0
            };
            ensure!(
                condition["error_numerator"].as_i64() == Some(residual),
                "incorrect feedback error numerator"
            );
            let values: Vec<u8> = serde_json::from_value(condition["gate_values"].clone())
                .context("invalid gate values")?;
            ensure!(values.len() == layout.gates, "missing gate values");
            let mut wires = Vec::with_capacity(layout.wire_count());
            wires.extend_from_slice(&before.bits);
            wires.extend_from_slice(&ports);
            for (gate, value) in genome.gates.iter().zip(&values) {
                let index = wires[gate.sources[0] as usize]
                    | (wires[gate.sources[1] as usize] << 1)
                    | (wires[gate.sources[2] as usize] << 2);
                ensure!(
                    *value == (gate.table >> index) & 1,
                    "captured gate value disagrees with truth table"
                );
                wires.push(*value);
            }
            ensure!(
                genome
                    .next_state
                    .iter()
                    .enumerate()
                    .all(|(index, &source)| after.bits[index] == wires[source as usize]),
                "post-reveal memory disagrees with routing"
            );
            let prediction = genome
                .outputs
                .iter()
                .enumerate()
                .fold(0u32, |q, (index, &source)| {
                    q | ((wires[source as usize] as u32) << index)
                });
            ensure!(
                prediction == after.prediction,
                "post-reveal prediction disagrees with routing"
            );
            previous[i] = after;
        }
    }
    // Prevent embedded metadata from closing the JSON script element.
    let json = serde_json::to_string(trace)?
        .replace('&', "\\u0026")
        .replace('<', "\\u003c")
        .replace('>', "\\u003e")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029");
    let (before, after) = TEMPLATE
        .split_once(TRACE_MARKER)
        .context("viewer trace marker is missing")?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .with_context(|| {
            format!(
                "cannot create viewer {} (existing exports are never replaced)",
                path.display()
            )
        })?;
    file.write_all(before.as_bytes())?;
    file.write_all(json.as_bytes())?;
    file.write_all(after.as_bytes())?;
    file.flush()
        .with_context(|| format!("cannot finish viewer {}", path.display()))
}
