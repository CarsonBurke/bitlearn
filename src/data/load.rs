//! Load UTF-8 corpora from parameter-golf-style paths or raw files.

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde::Deserialize;
use thiserror::Error;

use super::bitstream::{BitSlice, ByteStream};

#[derive(Debug, Error)]
pub enum DataError {
    #[error("path not found: {0}")]
    NotFound(PathBuf),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("json: {0}")]
    Json(#[from] serde_json::Error),
    #[error("no text loaded from {0}")]
    Empty(PathBuf),
    #[error("{0}")]
    Msg(String),
}

#[derive(Debug, Deserialize)]
struct JsonlRecord {
    text: String,
}

/// Loaded corpus: raw bytes plus the codepoint index windows snap to.
#[derive(Debug, Clone)]
pub struct Corpus {
    pub bytes: Vec<u8>,
    pub stream: ByteStream,
    pub source: PathBuf,
    /// `(train_end_cp, val_start_cp)` when a directory supplied explicit
    /// `train.jsonl` and `val.jsonl`. The separator between them belongs to
    /// neither split. Keeping this provenance prevents unused validation bytes
    /// from silently joining the rotating training pool.
    named_split: Option<(usize, usize)>,
}

impl Corpus {
    pub fn from_bytes(bytes: Vec<u8>, source: PathBuf) -> Self {
        let stream = ByteStream::from_utf8_bytes(&bytes);
        Self {
            bytes,
            stream,
            source,
            named_split: None,
        }
    }

    fn from_named_split(train: Vec<u8>, val: Vec<u8>, source: PathBuf) -> Self {
        let train_len = train.len();
        let mut bytes = train;
        bytes.push(b'\n');
        let val_start = bytes.len();
        bytes.extend(val);
        let stream = ByteStream::from_utf8_bytes(&bytes);
        let cp_at = |byte: usize| match stream.cp_starts.binary_search(&byte) {
            Ok(i) | Err(i) => i.min(stream.n_cp()),
        };
        Self {
            bytes,
            named_split: Some((cp_at(train_len), cp_at(val_start))),
            stream,
            source,
        }
    }

    pub fn n_bytes(&self) -> usize {
        self.bytes.len()
    }

    pub fn n_cp(&self) -> usize {
        self.stream.n_cp()
    }

    pub fn n_bits(&self) -> usize {
        self.stream.n_bits()
    }

    /// Train/val split by consecutive UTF-8 bytes → character-aligned windows.
    pub fn train_val(
        &self,
        train_bytes: usize,
        val_bytes: usize,
    ) -> Result<(BitSlice<'_>, BitSlice<'_>), DataError> {
        let need = train_bytes.saturating_add(val_bytes);
        if self.stream.n_bytes() < need {
            return Err(DataError::Msg(format!(
                "corpus has {} decoded bytes; need train+val = {} (train={}, val={})",
                self.stream.n_bytes(),
                need,
                train_bytes,
                val_bytes
            )));
        }
        let n_cp = self.stream.n_cp();
        let train = self.stream.slice_bytes_in_range(0, n_cp, train_bytes);
        // `slice_bytes_in_range` returns bytes, and windows start on a
        // character; recover where train ended by counting the characters it
        // covered rather than assuming one byte each.
        let train_end_cp = self.cp_after(0, train.n_bytes());
        let val = self
            .stream
            .slice_bytes_in_range(train_end_cp, n_cp, val_bytes);
        if train.is_empty() || val.is_empty() {
            return Err(DataError::Msg("empty train or val after split".into()));
        }
        Ok((train, val))
    }

    /// First codepoint index at or past `start_cp` whose byte offset is
    /// `len_bytes` beyond `start_cp`'s.
    fn cp_after(&self, start_cp: usize, len_bytes: usize) -> usize {
        let base = self
            .stream
            .cp_starts
            .get(start_cp)
            .copied()
            .unwrap_or(self.bytes.len());
        match self.stream.cp_starts.binary_search(&(base + len_bytes)) {
            Ok(i) => i,
            Err(i) => i.min(self.stream.n_cp()),
        }
    }

    /// Large train pool + fixed val, returning the pool's end codepoint for the
    /// evolution loop. With named `train.jsonl` / `val.jsonl`, the pool never
    /// crosses that boundary even when only part of validation is requested.
    /// For a single undifferentiated file, the legacy tail split applies.
    pub fn train_pool_and_val(
        &self,
        train_bytes: usize,
        val_bytes: usize,
    ) -> Result<(usize, BitSlice<'_>, BitSlice<'_>), DataError> {
        let need = train_bytes.saturating_add(val_bytes);
        if self.stream.n_bytes() < need {
            return Err(DataError::Msg(format!(
                "corpus has {} decoded bytes; need at least train+val = {} (train={}, val={})",
                self.stream.n_bytes(),
                need,
                train_bytes,
                val_bytes
            )));
        }
        let (pool_end, val_start) = if let Some((train_end, named_val_start)) = self.named_split {
            let named_val = self
                .stream
                .slice(named_val_start, self.stream.n_cp() - named_val_start);
            if named_val.n_bytes() < val_bytes {
                return Err(DataError::Msg(format!(
                    "named validation split has {} decoded bytes; requested {val_bytes}",
                    named_val.n_bytes()
                )));
            }
            // `split_val_bytes` rounds a cutoff inside a UTF-8 codepoint
            // forward, which can realize fewer bytes than requested. For
            // windowed validation that can discard a whole train-length life
            // when `val_bytes` is an exact multiple. Round backward instead:
            // validation may exceed the request by at most three bytes and can
            // never contain fewer complete lives than promised.
            let cut = self.stream.n_bytes().saturating_sub(val_bytes);
            let tail_start = match self.stream.cp_starts.binary_search(&cut) {
                Ok(i) => i,
                Err(i) => i.saturating_sub(1),
            };
            debug_assert!(tail_start >= named_val_start);
            (train_end, tail_start)
        } else {
            let (tail_start, _) = self.stream.split_val_bytes(val_bytes);
            (tail_start, tail_start)
        };
        if pool_end == 0 {
            return Err(DataError::Msg("val region consumes entire corpus".into()));
        }
        let pool = self.stream.slice(0, pool_end);
        let val = self.stream.slice(val_start, self.stream.n_cp() - val_start);
        if pool.n_bytes() < train_bytes {
            return Err(DataError::Msg(format!(
                "train pool {} bytes too small for a {train_bytes}-byte train window",
                pool.n_bytes()
            )));
        }
        Ok((pool_end, pool, val))
    }
}

/// Load corpus from a file or directory.
///
/// - Directory: prefers `train.jsonl` + optional concat; if only one jsonl, uses it.
///   Also loads `*.txt`, `*.bin`, `*.utf8`.
/// - `.jsonl`: NDJSON with `{"text": "..."}` records.
/// - Other files: raw bytes.
pub fn load_corpus(path: &Path) -> Result<Corpus, DataError> {
    if !path.exists() {
        return Err(DataError::NotFound(path.to_path_buf()));
    }
    if path.is_dir() {
        load_dir(path)
    } else {
        load_file(path)
    }
}

pub fn load_bytes_from_path(path: &Path) -> Result<Vec<u8>, DataError> {
    Ok(load_corpus(path)?.bytes)
}

fn load_dir(dir: &Path) -> Result<Corpus, DataError> {
    let train_jsonl = dir.join("train.jsonl");
    let val_jsonl = dir.join("val.jsonl");

    let mut bytes = Vec::new();
    if train_jsonl.is_file() {
        let train = load_jsonl_bytes(&train_jsonl)?;
        if val_jsonl.is_file() {
            let val = load_jsonl_bytes(&val_jsonl)?;
            if train.is_empty() || val.is_empty() {
                return Err(DataError::Empty(dir.to_path_buf()));
            }
            return Ok(Corpus::from_named_split(train, val, dir.to_path_buf()));
        }
        bytes.extend(train);
        if bytes.is_empty() {
            return Err(DataError::Empty(dir.to_path_buf()));
        }
        return Ok(Corpus::from_bytes(bytes, dir.to_path_buf()));
    }

    // Any jsonl in directory.
    let mut jsonls: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|x| x.to_str())
                .map(|x| x.eq_ignore_ascii_case("jsonl"))
                .unwrap_or(false)
        })
        .collect();
    jsonls.sort();
    if !jsonls.is_empty() {
        for (i, p) in jsonls.iter().enumerate() {
            if i > 0 {
                bytes.push(b'\n');
            }
            bytes.extend(load_jsonl_bytes(p)?);
        }
        if bytes.is_empty() {
            return Err(DataError::Empty(dir.to_path_buf()));
        }
        return Ok(Corpus::from_bytes(bytes, dir.to_path_buf()));
    }

    // Raw text-like files.
    let mut files: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_file())
        .filter(|p| {
            matches!(
                p.extension()
                    .and_then(|x| x.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase()
                    .as_str(),
                "txt" | "bin" | "utf8" | "text" | "md"
            )
        })
        .collect();
    files.sort();
    if files.is_empty() {
        return Err(DataError::Msg(format!(
            "no jsonl/txt/bin corpus files in {}",
            dir.display()
        )));
    }
    for (i, p) in files.iter().enumerate() {
        if i > 0 {
            bytes.push(b'\n');
        }
        bytes.extend(fs::read(p)?);
    }
    if bytes.is_empty() {
        return Err(DataError::Empty(dir.to_path_buf()));
    }
    Ok(Corpus::from_bytes(bytes, dir.to_path_buf()))
}

fn load_file(path: &Path) -> Result<Corpus, DataError> {
    let ext = path
        .extension()
        .and_then(|x| x.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let bytes = if ext == "jsonl" {
        load_jsonl_bytes(path)?
    } else {
        fs::read(path)?
    };
    if bytes.is_empty() {
        return Err(DataError::Empty(path.to_path_buf()));
    }
    Ok(Corpus::from_bytes(bytes, path.to_path_buf()))
}

fn load_jsonl_bytes(path: &Path) -> Result<Vec<u8>, DataError> {
    let f = File::open(path)?;
    let reader = BufReader::new(f);
    let mut out = Vec::new();
    for line in reader.lines() {
        let line = line?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let rec: JsonlRecord = serde_json::from_str(line)?;
        if !out.is_empty() {
            out.push(b'\n');
        }
        out.extend(rec.text.as_bytes());
    }
    if out.is_empty() {
        return Err(DataError::Empty(path.to_path_buf()));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::{self, File};
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn load_jsonl_dir() {
        let t = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("bitlearn_test_{t}"));
        fs::create_dir_all(&path).unwrap();
        {
            let mut f = File::create(path.join("train.jsonl")).unwrap();
            writeln!(f, "{{\"text\": \"ab\"}}").unwrap();
            writeln!(f, "{{\"text\": \"cd\"}}").unwrap();
        }
        {
            let mut f = File::create(path.join("val.jsonl")).unwrap();
            writeln!(f, "{{\"text\": \"ef\"}}").unwrap();
        }
        let c = load_corpus(&path).unwrap();
        let _ = fs::remove_dir_all(&path);
        assert!(c.n_bytes() >= 6);
        assert!(c.n_cp() >= 5);
        assert_eq!(c.n_bits(), c.n_bytes() * 8);
        let (pool_end, pool, val) = c.train_pool_and_val(2, 2).unwrap();
        assert_eq!(pool.bytes, b"ab\ncd");
        assert_eq!(val.bytes, b"ef");
        assert_eq!(pool_end, pool.bytes.len());
    }

    #[test]
    fn named_validation_rounds_outward_at_a_multibyte_cutoff() {
        let train = "training".as_bytes().to_vec();
        // Requesting the last 4 bytes cuts inside the three-byte euro sign.
        // The named split must round backward and return >= 4 bytes, not the
        // shorter forward-rounded tail.
        let val_bytes = "€abc".as_bytes().to_vec();
        let c = Corpus::from_named_split(train, val_bytes, PathBuf::from("fixture"));
        let (_, _, val) = c.train_pool_and_val(4, 4).unwrap();
        assert!(val.n_bytes() >= 4);
        assert_eq!(std::str::from_utf8(val.bytes).unwrap(), "€abc");
    }
}
