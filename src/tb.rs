//! Minimal TensorBoard event-file writer (scalars only, no TensorFlow dep).
//!
//! Writes TF records with scalar summaries; large values use DT_DOUBLE tensors.
//! Compatible with `tensorboard --logdir <dir>`.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static EVENT_FILE_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Live TensorBoard logger for one run directory.
pub struct TbLogger {
    file: File,
    dir: PathBuf,
    _writer_lock: File,
}

impl TbLogger {
    /// Open the sole writer for this run and replace samples from `start_step` onward.
    pub fn create(logdir: impl AsRef<Path>, start_step: i64) -> io::Result<Self> {
        let logdir = logdir.as_ref();
        std::fs::create_dir_all(logdir)?;
        let writer_lock = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(logdir.join(".writer.lock"))?;
        writer_lock.try_lock().map_err(|error| {
            io::Error::other(format!(
                "cannot exclusively own TensorBoard directory {}: {error}",
                logdir.display()
            ))
        })?;
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default();
        let host = hostname_fallback();
        let sequence = EVENT_FILE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let name = format!(
            "events.out.tfevents.{}.{:09}.{host}.{}.{sequence:020}",
            now.as_secs(),
            now.subsec_nanos(),
            std::process::id()
        );
        let path = logdir.join(name);
        let mut file = OpenOptions::new()
            .create_new(true)
            .write(true)
            .open(&path)?;
        let mut version = Vec::new();
        write_proto_double(&mut version, 1, now.as_secs_f64());
        write_proto_string(&mut version, 3, "brain.Event:2");
        write_tf_record(&mut file, &version)?;
        let mut writer = Self {
            file,
            dir: logdir.to_path_buf(),
            _writer_lock: writer_lock,
        };
        writer.restart(start_step)?;
        Ok(writer)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn add_scalar(&mut self, tag: &str, value: f64, step: i64) -> io::Result<()> {
        if !value.is_finite() {
            return Ok(());
        }
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let event = encode_scalar_event(wall, step, tag, value);
        write_tf_record(&mut self.file, &event)?;
        Ok(())
    }

    /// Write a markdown text summary (TensorBoard Text plugin).
    pub fn add_text(&mut self, tag: &str, text: &str, step: i64) -> io::Result<()> {
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        let event = encode_text_event(wall, step, tag, text);
        write_tf_record(&mut self.file, &event)?;
        Ok(())
    }

    /// Emit the protocol restart marker for this writer's initial step.
    fn restart(&mut self, step: i64) -> io::Result<()> {
        let mut session = Vec::new();
        write_proto_varint_field(&mut session, 1, 1); // SessionLog.START
        let mut event = Vec::new();
        let wall = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs_f64();
        write_proto_double(&mut event, 1, wall);
        write_proto_varint_field(&mut event, 2, step as u64);
        write_proto_bytes(&mut event, 7, &session);
        write_tf_record(&mut self.file, &event)
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

fn hostname_fallback() -> String {
    std::env::var("HOSTNAME")
        .or_else(|_| std::env::var("HOST"))
        .unwrap_or_else(|_| "localhost".into())
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

/// TF record: u64 len | u32 masked_crc(len) | data | u32 masked_crc(data)
fn write_tf_record<W: Write>(w: &mut W, data: &[u8]) -> io::Result<()> {
    let len = data.len() as u64;
    let len_bytes = len.to_le_bytes();
    w.write_all(&len_bytes)?;
    w.write_all(&masked_crc32c(&len_bytes).to_le_bytes())?;
    w.write_all(data)?;
    w.write_all(&masked_crc32c(data).to_le_bytes())?;
    Ok(())
}

fn masked_crc32c(data: &[u8]) -> u32 {
    let c = crc32c(data);
    ((c >> 15) | (c << 17)).wrapping_add(0xa282_ead8)
}

/// Castagnoli CRC32C (poly 0x82f63b78 reflected).
fn crc32c(data: &[u8]) -> u32 {
    let mut crc: u32 = 0xffff_ffff;
    for &b in data {
        crc ^= b as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0x82f6_3b78 & mask);
        }
    }
    !crc
}

fn encode_scalar_event(wall_time: f64, step: i64, tag: &str, value: f64) -> Vec<u8> {
    // Event { wall_time=1, step=2, summary=5 }
    // Summary { value=1 repeated }
    // Value { tag=1, simple_value=2 }
    let mut value_msg = Vec::new();
    write_proto_string(&mut value_msg, 1, tag);
    if (value as f32).is_finite() {
        write_proto_float(&mut value_msg, 2, value as f32);
    } else {
        // A rank-zero DT_DOUBLE tensor preserves valid values outside simple_value's range.
        let mut tensor = Vec::new();
        write_proto_varint_field(&mut tensor, 1, 2); // DT_DOUBLE
        write_proto_bytes(&mut tensor, 2, &[]); // scalar TensorShapeProto
        write_proto_double(&mut tensor, 6, value); // double_val
        write_proto_bytes(&mut value_msg, 8, &tensor);
        let mut plugin = Vec::new();
        write_proto_string(&mut plugin, 1, "scalars");
        let mut metadata = Vec::new();
        write_proto_bytes(&mut metadata, 1, &plugin);
        write_proto_bytes(&mut value_msg, 9, &metadata);
    }

    let mut summary = Vec::new();
    write_proto_bytes(&mut summary, 1, &value_msg);

    let mut event = Vec::new();
    write_proto_double(&mut event, 1, wall_time);
    write_proto_varint_field(&mut event, 2, step as u64);
    write_proto_bytes(&mut event, 5, &summary);
    event
}

fn encode_text_event(wall_time: f64, step: i64, tag: &str, text: &str) -> Vec<u8> {
    // Value { tag=1, tensor=8 (DT_STRING scalar), metadata=9 { plugin "text" } }
    let mut tensor = Vec::new();
    write_proto_varint_field(&mut tensor, 1, 7); // DT_STRING
    write_proto_bytes(&mut tensor, 2, &[]); // scalar TensorShapeProto
    write_proto_bytes(&mut tensor, 7, text.as_bytes()); // string_val
    let mut plugin = Vec::new();
    write_proto_string(&mut plugin, 1, "text");
    let mut metadata = Vec::new();
    write_proto_bytes(&mut metadata, 1, &plugin);
    let mut value_msg = Vec::new();
    write_proto_string(&mut value_msg, 1, tag);
    write_proto_bytes(&mut value_msg, 8, &tensor);
    write_proto_bytes(&mut value_msg, 9, &metadata);
    let mut summary = Vec::new();
    write_proto_bytes(&mut summary, 1, &value_msg);
    let mut event = Vec::new();
    write_proto_double(&mut event, 1, wall_time);
    write_proto_varint_field(&mut event, 2, step as u64);
    write_proto_bytes(&mut event, 5, &summary);
    event
}

fn write_proto_varint(buf: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7f) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        buf.push(b);
        if v == 0 {
            break;
        }
    }
}

fn write_proto_key(buf: &mut Vec<u8>, field: u32, wire: u32) {
    write_proto_varint(buf, ((field as u64) << 3) | (wire as u64));
}

fn write_proto_varint_field(buf: &mut Vec<u8>, field: u32, v: u64) {
    write_proto_key(buf, field, 0);
    write_proto_varint(buf, v);
}

fn write_proto_bytes(buf: &mut Vec<u8>, field: u32, data: &[u8]) {
    write_proto_key(buf, field, 2);
    write_proto_varint(buf, data.len() as u64);
    buf.extend_from_slice(data);
}

fn write_proto_string(buf: &mut Vec<u8>, field: u32, s: &str) {
    write_proto_bytes(buf, field, s.as_bytes());
}

fn write_proto_float(buf: &mut Vec<u8>, field: u32, v: f32) {
    write_proto_key(buf, field, 5); // 32-bit
    buf.extend_from_slice(&v.to_le_bytes());
}

fn write_proto_double(buf: &mut Vec<u8>, field: u32, v: f64) {
    write_proto_key(buf, field, 1); // 64-bit
    buf.extend_from_slice(&v.to_le_bytes());
}

/// Log all scalar fields from a GenMetrics-like map.
pub fn log_metrics_map(tb: &mut TbLogger, step: i64, pairs: &[(&str, f64)]) -> io::Result<()> {
    for &(tag, v) in pairs {
        tb.add_scalar(tag, v, step)?;
    }
    tb.flush()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn writers_are_exclusive_and_sequential_writers_preserve_history() {
        let dir = env::temp_dir().join(format!("bitlearn_tb_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut first = TbLogger::create(&dir, 0).unwrap();
        first.add_scalar("fitness/best_bpb", 7.5, 0).unwrap();
        first.flush().unwrap();
        let original_path = std::fs::read_dir(&dir)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .find(|path| {
                path.file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with("events.out.tfevents.")
            })
            .unwrap();
        let original_bytes = std::fs::read(&original_path).unwrap();
        assert!(TbLogger::create(&dir, 1).is_err());
        assert_eq!(std::fs::read(&original_path).unwrap(), original_bytes);
        drop(first);
        let mut second = TbLogger::create(&dir, 1).unwrap();
        second.add_scalar("fitness/best_bpb", 7.4, 1).unwrap();
        second.flush().unwrap();
        assert_eq!(std::fs::read(original_path).unwrap(), original_bytes);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
