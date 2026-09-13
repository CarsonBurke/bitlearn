//! The journal must be validated before a restart can purge existing charts.
use bitlearn::substrate::tensorboard::{export, ExportArgs};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

static NEXT: AtomicUsize = AtomicUsize::new(0);

struct Fixture(PathBuf);

impl Fixture {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "bitlearn-substrate-tb-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }

    fn commit(&self, rows: &[Value], tail: &[u8]) {
        let mut bytes = Vec::new();
        for row in rows {
            serde_json::to_writer(&mut bytes, row).unwrap();
            bytes.push(b'\n');
        }
        let footer = json!({
            "schema": rows.last().unwrap()["schema"],
            "kind": "substrate_checkpoint",
            "generation": rows.last().unwrap()["generation"],
            "metrics_bytes": bytes.len(),
            "metrics_sha256": format!("{:x}", Sha256::digest(&bytes)),
        });
        fs::write(
            self.0.join("latest.json"),
            serde_json::to_vec(&footer).unwrap(),
        )
        .unwrap();
        bytes.extend_from_slice(tail);
        fs::write(self.0.join("metrics.jsonl"), bytes).unwrap();
    }

    fn export(&self, destination: &str) -> anyhow::Result<()> {
        export(ExportArgs {
            run_dir: self.0.clone(),
            log_dir: self.0.join(destination),
        })
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn files(dir: &Path) -> Vec<(PathBuf, Vec<u8>)> {
    let mut files: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|entry| {
            let path = entry.unwrap().path();
            let bytes = fs::read(&path).unwrap();
            (path, bytes)
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    files
}

fn row(event: &str, generation: u64) -> Value {
    json!({
        "schema": 3,
        "kind": "substrate_metrics",
        "event": event,
        "generation": generation,
        "train_best_bpb": 7.0,
        "train_mean_bpb": 7.5,
        "train_median_bpb": 7.4,
        "population": 4,
        "mean_site_variance": 0.1,
        "evidence_windows_per_candidate": 3,
        "scored_bytes_per_candidate": 15,
        "evaluated_bytes": 60,
        "site_steps": 7680,
        "mutation_dose": 0,
        "copied_sites": 0,
        "elapsed_seconds": 2.0,
        "round_seconds": 1.0,
        "best_bpb": 7.0,
        "best_selection_source": "training_windows",
    })
}

fn varint(bytes: &mut &[u8]) -> u64 {
    let mut value = 0;
    for shift in (0..70).step_by(7) {
        let byte = bytes[0];
        *bytes = &bytes[1..];
        value |= u64::from(byte & 127) << shift;
        if byte & 128 == 0 {
            return value;
        }
    }
    panic!("invalid protobuf varint")
}

fn fields(mut bytes: &[u8]) -> Vec<(u64, &[u8])> {
    let mut result = Vec::new();
    while !bytes.is_empty() {
        let key = varint(&mut bytes);
        let len = match key & 7 {
            0 => {
                varint(&mut bytes);
                continue;
            }
            1 => 8,
            2 => usize::try_from(varint(&mut bytes)).unwrap(),
            5 => 4,
            wire => panic!("unsupported protobuf wire type {wire}"),
        };
        let (value, rest) = bytes.split_at(len);
        result.push((key >> 3, value));
        bytes = rest;
    }
    result
}

fn scalars(dir: &Path) -> std::collections::BTreeMap<String, f64> {
    let mut scalars = std::collections::BTreeMap::new();
    for (path, bytes) in files(dir) {
        if !path
            .file_name()
            .unwrap()
            .to_string_lossy()
            .starts_with("events.out.tfevents.")
        {
            continue;
        }
        let mut records = bytes.as_slice();
        while !records.is_empty() {
            let len = u64::from_le_bytes(records[..8].try_into().unwrap()) as usize;
            for (_, summary) in fields(&records[12..12 + len])
                .into_iter()
                .filter(|(n, _)| *n == 5)
            {
                for (_, value) in fields(summary).into_iter().filter(|(n, _)| *n == 1) {
                    let value = fields(value);
                    let tag = value.iter().find(|(n, _)| *n == 1).unwrap().1;
                    let scalar = if let Some((_, bytes)) = value.iter().find(|(n, _)| *n == 2) {
                        f32::from_le_bytes((*bytes).try_into().unwrap()) as f64
                    } else {
                        let tensor = fields(value.iter().find(|(n, _)| *n == 8).unwrap().1);
                        f64::from_le_bytes(
                            tensor
                                .iter()
                                .find(|(n, _)| *n == 6)
                                .unwrap()
                                .1
                                .try_into()
                                .unwrap(),
                        )
                    };
                    let tag = std::str::from_utf8(tag).unwrap().to_owned();
                    assert!(scalars.insert(tag, scalar).is_none());
                }
            }
            records = &records[16 + len..];
        }
    }
    scalars
}

#[test]
fn archived_scalar_field_variance_survives_tensorboard_export() {
    let fixture = Fixture::new();
    let mut large = row("initial", 0);
    large["schema"] = json!(2);
    large["mean_site_variance"] = json!(1e60);
    fixture.commit(&[large], b"");
    fixture.export("charts").unwrap();
    assert_eq!(
        scalars(&fixture.0.join("charts"))["state/mean_site_variance"],
        1e60
    );
}

#[test]
fn current_and_archived_journals_preserve_distinct_work_units() {
    let current = Fixture::new();
    current.commit(&[row("initial", 0), row("stop", 0)], b"");
    current.export("charts").unwrap();
    let current_scalars = scalars(&current.0.join("charts"));
    assert_eq!(current_scalars["compute/site_steps"], 7680.0);
    assert_eq!(current_scalars["compute/site_steps_per_second"], 3840.0);
    assert!(!current_scalars.contains_key("compute/block_updates"));
    assert!(!current_scalars.contains_key("compute/block_updates_per_second"));

    // Archive projection requires neither an executable nor a model state.
    let archived = Fixture::new();
    let mut old = row("initial", 0);
    old["schema"] = json!(1);
    old.as_object_mut().unwrap().remove("site_steps");
    old["block_updates"] = json!(1920);
    archived.commit(&[old.clone()], b"{uncommitted append");
    archived.export("charts").unwrap();
    let archived_scalars = scalars(&archived.0.join("charts"));
    assert_eq!(archived_scalars["compute/block_updates"], 1920.0);
    assert_eq!(archived_scalars["compute/block_updates_per_second"], 960.0);
    assert!(!archived_scalars.contains_key("compute/site_steps"));
    assert!(!archived_scalars.contains_key("compute/site_steps_per_second"));

    let mut live = bitlearn::tb::TbLogger::create(archived.0.join("live"), 0).unwrap();
    assert!(bitlearn::substrate::tensorboard::write_row(&mut live, &old).is_err());

    let scalar_archive = Fixture::new();
    let mut scalar = row("initial", 0);
    scalar["schema"] = json!(2);
    scalar_archive.commit(&[scalar.clone()], b"");
    scalar_archive.export("charts").unwrap();
    let scalar_scalars = scalars(&scalar_archive.0.join("charts"));
    assert_eq!(scalar_scalars["compute/site_steps"], 7680.0);
    assert_eq!(scalar_scalars["compute/site_steps_per_second"], 3840.0);
    assert!(!scalar_scalars.contains_key("compute/block_updates"));
    assert!(bitlearn::substrate::tensorboard::write_row(&mut live, &scalar).is_err());
}

#[test]
fn malformed_committed_rows_cannot_purge_existing_charts_or_create_output() {
    let f = Fixture::new();
    let initial = row("initial", 0);
    f.commit(&[initial.clone()], b"");
    f.export("charts").unwrap();
    let before = files(&f.0.join("charts"));

    // These fail late in scalar extraction, in step conversion, in an otherwise
    // skipped stop row, and in a derived scalar rather than JSON parsing.
    let mut missing_selected = row("round", 1);
    missing_selected.as_object_mut().unwrap().remove("best_bpb");
    let invalid_step = row("round", u64::MAX);
    let mut invalid_stop = row("stop", 0);
    invalid_stop["round_seconds"] = Value::Null;
    let mut overflow_throughput = row("round", 1);
    overflow_throughput["elapsed_seconds"] = json!(1e-308);
    let mut old_counter = row("round", 1);
    old_counter.as_object_mut().unwrap().remove("site_steps");
    old_counter["block_updates"] = json!(1920);
    let mut mixed_schema = row("round", 1);
    mixed_schema["schema"] = json!(1);
    for invalid in [
        missing_selected,
        invalid_step,
        invalid_stop,
        overflow_throughput,
        old_counter,
        mixed_schema,
    ] {
        f.commit(&[initial.clone(), invalid], b"");
        assert!(f.export("charts").is_err());
        assert_eq!(before, files(&f.0.join("charts")));
        assert!(f.export("absent").is_err());
        assert!(!f.0.join("absent").exists());
    }
}

#[test]
fn export_ignores_uncommitted_bytes_but_rejects_a_corrupt_committed_prefix() {
    let f = Fixture::new();
    f.commit(&[row("initial", 0), row("stop", 0)], b"{interrupted append");
    let journal = fs::read(f.0.join("metrics.jsonl")).unwrap();
    f.export("charts").unwrap();
    assert_eq!(journal, fs::read(f.0.join("metrics.jsonl")).unwrap());
    let before = files(&f.0.join("charts"));
    let mut corrupt = journal;
    corrupt[0] = b'!';
    fs::write(f.0.join("metrics.jsonl"), corrupt).unwrap();
    assert!(f.export("charts").is_err());
    assert_eq!(before, files(&f.0.join("charts")));
}

#[test]
fn backfill_cannot_strand_an_active_live_writer() {
    let f = Fixture::new();
    f.commit(&[row("initial", 0)], b"");
    let mut live = bitlearn::tb::TbLogger::create(f.0.join("charts"), 0).unwrap();
    live.add_scalar("fitness/best_bpb", 7.0, 0).unwrap();
    live.flush().unwrap();
    let before = files(&f.0.join("charts"));
    assert!(f.export("charts").is_err());
    assert_eq!(before, files(&f.0.join("charts")));
    live.add_scalar("fitness/best_bpb", 6.0, 1).unwrap();
    live.flush().unwrap();
    drop(live);
    f.export("charts").unwrap();
}
