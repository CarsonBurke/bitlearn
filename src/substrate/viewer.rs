//! Standalone playback of captured substrate states; no simulation runs in the viewer.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;

use super::{Boundary, Shape};

const TEMPLATE: &str = include_str!("viewer.html");
const TRACE_MARKER: &str = "__SUBSTRATE_TRACE_JSON__";
const MAX_JS_INTEGER: u64 = 9_007_199_254_740_991;

/// Export a validated trace without replacing an existing file.
///
/// Values and optional paired_values are exact particle occupancy words.
/// Differences are derived from observables, never by subtracting word masks.
pub fn write_html(path: &Path, trace: &Value) -> Result<()> {
    ensure!(
        trace["schema"].as_u64() == Some(3),
        "unsupported substrate trace schema"
    );
    ensure!(
        trace["kind"].as_str() == Some("substrate_trace"),
        "not a substrate trace"
    );
    let shape: Shape =
        serde_json::from_value(trace["shape"].clone()).context("invalid substrate trace shape")?;
    shape.validate()?;
    ensure!(
        shape.volume() as u64 <= MAX_JS_INTEGER,
        "shape volume exceeds exact browser integer range"
    );
    let boundary: Boundary = serde_json::from_value(trace["boundary"].clone())
        .context("invalid substrate trace boundary")?;
    boundary.validate(&shape)?;
    ensure!(
        trace["metadata"].is_object(),
        "trace metadata must be an object"
    );
    let frames = trace["frames"]
        .as_array()
        .context("trace frames must be an array")?;
    ensure!(!frames.is_empty(), "trace must contain at least one frame");
    let mut previous_step = 0;
    for (index, frame) in frames.iter().enumerate() {
        let step = frame["step"]
            .as_u64()
            .with_context(|| format!("frame {index}: invalid step"))?;
        ensure!(
            step <= MAX_JS_INTEGER,
            "frame {index}: step exceeds exact browser integer range"
        );
        ensure!(
            step >= previous_step,
            "frame {index}: steps must not decrease"
        );
        previous_step = step;
        validate_samples(frame.get("values"), &shape, "values", index)?;
        if frame.get("paired_values").is_some() {
            validate_samples(frame.get("paired_values"), &shape, "paired_values", index)?;
        }
    }

    // Escaping '<' prevents embedded data (including metadata) closing the script
    // element. Escape the other HTML-sensitive characters and JS line separators
    // too; JSON.parse reconstructs their original values without HTML parsing.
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
                "cannot create viewer {} (existing files are not replaced)",
                path.display()
            )
        })?;
    file.write_all(before.as_bytes())?;
    file.write_all(json.as_bytes())?;
    file.write_all(after.as_bytes())?;
    file.flush()
        .with_context(|| format!("cannot finish viewer {}", path.display()))
}

fn validate_samples(
    samples: Option<&Value>,
    shape: &Shape,
    name: &str,
    frame: usize,
) -> Result<()> {
    let samples = samples
        .and_then(Value::as_array)
        .with_context(|| format!("frame {frame}: {name} must be an array"))?;
    let volume = shape.volume();
    ensure!(
        samples.len() == volume,
        "frame {frame}: {name} length {} does not match shape volume {volume}",
        samples.len()
    );
    for (site, value) in samples.iter().enumerate() {
        match value.as_u64() {
            Some(mask) if mask & !shape.valid_mask() == 0 => {}
            _ => bail!("frame {frame}: {name}[{site}] must be an integer occupancy mask using only this shape's channels"),
        }
    }
    Ok(())
}
