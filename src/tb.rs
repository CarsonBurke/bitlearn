//! Minimal TensorBoard event-file writer (scalars only, no TensorFlow dep).
//!
//! Writes the standard TF record framing + Event protobuf with Summary.simple_value.
//! Compatible with `tensorboard --logdir <dir>`.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Live TensorBoard logger for one run directory.
pub struct TbLogger {
    file: File,
    dir: PathBuf,
}

impl TbLogger {
    /// Create `logdir/events.out.tfevents.<time>.<host>` and return a writer.
    pub fn create(logdir: impl AsRef<Path>) -> io::Result<Self> {
        let logdir = logdir.as_ref();
        std::fs::create_dir_all(logdir)?;
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let host = hostname_fallback();
        let name = format!("events.out.tfevents.{ts}.{host}");
        let path = logdir.join(name);
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)?;
        Ok(Self {
            file,
            dir: logdir.to_path_buf(),
        })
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
        let event = encode_scalar_event(wall, step, tag, value as f32);
        write_tf_record(&mut self.file, &event)?;
        Ok(())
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

fn encode_scalar_event(wall_time: f64, step: i64, tag: &str, value: f32) -> Vec<u8> {
    // Event { wall_time=1, step=2, summary=5 }
    // Summary { value=1 repeated }
    // Value { tag=1, simple_value=2 }
    let mut value_msg = Vec::new();
    write_proto_string(&mut value_msg, 1, tag);
    write_proto_float(&mut value_msg, 2, value);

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
    fn writes_event_file() {
        let dir = env::temp_dir().join(format!("bitlearn_tb_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut tb = TbLogger::create(&dir).unwrap();
        tb.add_scalar("fitness/best_bpb", 7.5, 0).unwrap();
        tb.add_scalar("fitness/best_bpb", 7.4, 1).unwrap();
        tb.flush().unwrap();
        let entries: Vec<_> = std::fs::read_dir(&dir).unwrap().collect();
        assert!(!entries.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
