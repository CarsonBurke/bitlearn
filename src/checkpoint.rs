//! Durable run artifacts and exact evolutionary recovery.
//!
//! `best_genome.json` is an event-driven model-selection artifact. Recovery is
//! separate: two bounded binary slots contain the complete state at a safe
//! post-birth generation boundary. A slot is replaced only after a streamed
//! payload has been flushed with `sync_data`, and the older slot remains a
//! corruption fallback.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::chem::{
    context_dependence, context_sensitivity, eval_genome_trace, ChemProfile, EvalStats,
};
use crate::data::BitSlice;
use crate::pop::analytics::BirthStats;
use crate::pop::GenMetrics;

pub const VAL_PREVIEW_CPS: usize = 96;
pub const RECOVERY_SCHEMA: u32 = 1;
const RECOVERY_MAGIC: &[u8; 8] = b"BTRECOV1";
const RECOVERY_HEADER_LEN: u64 = 8 + 4 + 8 + 8 + 4;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValPreviewChar {
    pub ch: String,
    pub nll: f64,
    /// 0 = easy .. 9 = hard (for heat strings).
    pub heat: u8,
    pub match_map: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ValSnapshot {
    pub generation: usize,
    pub genome_len: usize,
    pub train_bpb: f64,
    pub train_score: f64,
    pub val_bpb: f64,
    pub val_score: f64,
    /// Ops executed **per life**, averaged over the val windows.
    pub val_ops: usize,
    pub unigram_val_bpb: f64,
    pub gap_vs_unigram: f64,
    pub preview_text: String,
    pub preview_heat: String,
    pub preview_chars: Vec<ValPreviewChar>,
    /// bpb of the first complete validation-window life.
    pub preview_bpb: f64,
    #[serde(default)]
    pub context_sensitivity: f64,
    #[serde(default)]
    pub context_dependence: Option<f64>,
    #[serde(default)]
    pub chem: Option<ChemProfile>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChemSnapshot {
    pub generation: usize,
    pub train_bpb: f64,
    pub train_score: f64,
    pub chem: ChemProfile,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RecoveryTerminal {
    Running,
    Completed,
    EarlyStop,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CarriedAggregates {
    pub last_birth: BirthStats,
    pub entropy_before: f64,
    pub entropy_after: f64,
    pub mean_mutation_events: f64,
    pub content_before: f64,
    pub content_after: f64,
    pub cells_before: f64,
    pub cells_after: f64,
    pub length_before: f64,
    pub length_after: f64,
    pub frac_length_step: f64,
    pub chem_insn_frac: f64,
    pub frac_chem_exhausted: f64,
    pub expressed_frac: f64,
    pub expressed_n: usize,
    pub cells_before_top_decile: f64,
}

/// Complete state immediately after a generation's birth has finished.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecoveryState {
    pub schema: u32,
    pub config_identity: u64,
    pub corpus_identity: u64,
    pub next_generation: usize,
    pub population: Vec<Vec<f32>>,
    /// QD elites from the just-evaluated generation. They rejoin the child
    /// cohort before the next evaluation and therefore are recovery state.
    pub archive_genomes: Vec<Vec<f32>>,
    /// The exact ChaCha8 stream state is reconstructed from seed/stream and
    /// restored to this word position.
    pub rng_seed: u64,
    pub rng_stream: u64,
    pub rng_word_pos: u128,
    pub global_best_genome: Vec<f32>,
    pub global_best_train_bpb: f64,
    pub global_best_train_score: f64,
    pub global_best_val_bpb: f64,
    pub have_val_champion: bool,
    pub best_val_plateau: f64,
    pub gens_without_improve: usize,
    pub history: Vec<GenMetrics>,
    pub carried: CarriedAggregates,
    pub terminal: RecoveryTerminal,
}

pub trait RecoveryClock {
    fn now(&self) -> Duration;
}

pub struct MonotonicClock {
    started: Instant,
}

impl Default for MonotonicClock {
    fn default() -> Self {
        Self {
            started: Instant::now(),
        }
    }
}

impl RecoveryClock for MonotonicClock {
    fn now(&self) -> Duration {
        self.started.elapsed()
    }
}

#[derive(Debug)]
pub struct LoadedRecovery {
    pub sequence: u64,
    pub state: RecoveryState,
}

pub struct RecoveryManager<C = MonotonicClock> {
    run_dir: PathBuf,
    cadence: Duration,
    deadline: Duration,
    clock: C,
    last_sequence: u64,
    last_boundary: Option<(usize, u128, RecoveryTerminal)>,
}

impl RecoveryManager<MonotonicClock> {
    pub fn start(run_dir: impl Into<PathBuf>, cadence_secs: u64, sequence: u64) -> Self {
        Self::with_clock(
            run_dir,
            Duration::from_secs(cadence_secs),
            sequence,
            MonotonicClock::default(),
        )
    }
}

impl<C: RecoveryClock> RecoveryManager<C> {
    pub fn with_clock(
        run_dir: impl Into<PathBuf>,
        cadence: Duration,
        sequence: u64,
        clock: C,
    ) -> Self {
        let now = clock.now();
        Self {
            run_dir: run_dir.into(),
            cadence,
            deadline: now.saturating_add(cadence),
            clock,
            last_sequence: sequence,
            last_boundary: None,
        }
    }

    pub fn should_commit(
        &self,
        next_generation: usize,
        rng_word_pos: u128,
        terminal: RecoveryTerminal,
        force: bool,
    ) -> bool {
        if self.cadence.is_zero()
            || self.last_boundary == Some((next_generation, rng_word_pos, terminal))
        {
            return false;
        }
        force || self.clock.now() >= self.deadline
    }

    /// Commit only at a caller-provided safe boundary. `force` is reserved for
    /// completed and early-stop boundaries; a duplicate force at the same
    /// boundary is suppressed without serializing the population again.
    pub fn commit(&mut self, state: &RecoveryState, force: bool) -> io::Result<bool> {
        let boundary = (state.next_generation, state.rng_word_pos, state.terminal);
        if !self.should_commit(
            state.next_generation,
            state.rng_word_pos,
            state.terminal,
            force,
        ) {
            return Ok(false);
        }
        let now = self.clock.now();
        let sequence = self.last_sequence.saturating_add(1);
        write_recovery_slot(&self.run_dir, sequence, state)?;
        self.last_sequence = sequence;
        self.last_boundary = Some(boundary);
        self.deadline = now.saturating_add(self.cadence);
        Ok(true)
    }
}

pub fn load_latest_recovery(
    run_dir: &Path,
    config_identity: u64,
    corpus_identity: u64,
) -> io::Result<LoadedRecovery> {
    let mut headers = Vec::new();
    let mut errors = Vec::new();
    for slot in recovery_slot_paths(run_dir) {
        match read_recovery_header(&slot) {
            Ok((sequence, _, _)) => headers.push((sequence, slot)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => errors.push(format!("{}: {e}", slot.display())),
        }
    }
    headers.sort_unstable_by(|a, b| b.0.cmp(&a.0));
    for (_, slot) in headers {
        match read_recovery_slot(&slot) {
            Ok(loaded)
                if loaded.state.schema == RECOVERY_SCHEMA
                    && loaded.state.config_identity == config_identity
                    && loaded.state.corpus_identity == corpus_identity =>
            {
                return Ok(loaded);
            }
            Ok(_) => errors.push(format!("{}: run identity mismatch", slot.display())),
            Err(e) => errors.push(format!("{}: {e}", slot.display())),
        }
    }
    if errors.is_empty() {
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("no recovery slots in {}", run_dir.display()),
        ))
    } else {
        Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("no valid recovery slot ({})", errors.join("; ")),
        ))
    }
}

pub fn recovery_slot_paths(run_dir: &Path) -> [PathBuf; 2] {
    [
        run_dir.join("recovery-A.bin"),
        run_dir.join("recovery-B.bin"),
    ]
}

fn write_recovery_slot(run_dir: &Path, sequence: u64, state: &RecoveryState) -> io::Result<()> {
    fs::create_dir_all(run_dir)?;
    let slots = recovery_slot_paths(run_dir);
    let target = &slots[(sequence & 1) as usize];
    let temp = target.with_extension("bin.tmp");
    let mut file = File::create(&temp)?;
    write_header(&mut file, sequence, 0, 0)?;
    let (payload_len, checksum) = {
        let mut writer = ChecksumWriter::new(&mut file, sequence);
        bincode::serialize_into(&mut writer, state).map_err(binary_io)?;
        writer.finish()
    };
    file.seek(SeekFrom::Start(0))?;
    write_header(&mut file, sequence, payload_len, checksum)?;
    file.sync_data()?;
    drop(file);
    fs::rename(&temp, target)?;
    sync_directory(run_dir)
}

fn read_recovery_slot(path: &Path) -> io::Result<LoadedRecovery> {
    let mut file = File::open(path)?;
    let (sequence, payload_len, expected_checksum) = read_header(&mut file)?;
    let expected_file_len = RECOVERY_HEADER_LEN
        .checked_add(payload_len)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "recovery length overflow"))?;
    if file.metadata()?.len() != expected_file_len {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "recovery payload length mismatch",
        ));
    }
    let mut reader = ChecksumReader::new(file.take(payload_len), sequence);
    let state: RecoveryState = bincode::deserialize_from(&mut reader).map_err(binary_io)?;
    let (read_len, checksum) = reader.finish();
    if read_len != payload_len || checksum != expected_checksum {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "recovery checksum mismatch",
        ));
    }
    Ok(LoadedRecovery { sequence, state })
}

fn read_recovery_header(path: &Path) -> io::Result<(u64, u64, u32)> {
    let mut file = File::open(path)?;
    read_header(&mut file)
}

fn write_header(file: &mut File, sequence: u64, payload_len: u64, checksum: u32) -> io::Result<()> {
    file.write_all(RECOVERY_MAGIC)?;
    file.write_all(&RECOVERY_SCHEMA.to_le_bytes())?;
    file.write_all(&sequence.to_le_bytes())?;
    file.write_all(&payload_len.to_le_bytes())?;
    file.write_all(&checksum.to_le_bytes())
}

fn read_header(reader: &mut impl Read) -> io::Result<(u64, u64, u32)> {
    let mut magic = [0; 8];
    reader.read_exact(&mut magic)?;
    if &magic != RECOVERY_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "bad recovery magic",
        ));
    }
    let schema = read_u32(reader)?;
    if schema != RECOVERY_SCHEMA {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("unsupported recovery schema {schema}"),
        ));
    }
    let sequence = read_u64(reader)?;
    let payload_len = read_u64(reader)?;
    let checksum = read_u32(reader)?;
    Ok((sequence, payload_len, checksum))
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> io::Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

struct ChecksumWriter<W> {
    inner: W,
    hasher: crc32fast::Hasher,
    written: u64,
}

impl<W> ChecksumWriter<W> {
    fn new(inner: W, sequence: u64) -> Self {
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(RECOVERY_MAGIC);
        hasher.update(&RECOVERY_SCHEMA.to_le_bytes());
        hasher.update(&sequence.to_le_bytes());
        Self {
            inner,
            hasher,
            written: 0,
        }
    }

    fn finish(self) -> (u64, u32) {
        (self.written, self.hasher.finalize())
    }
}

impl<W: Write> Write for ChecksumWriter<W> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(buf)?;
        self.hasher.update(&buf[..n]);
        self.written += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

struct ChecksumReader<R> {
    inner: R,
    hasher: crc32fast::Hasher,
    read: u64,
}

impl<R> ChecksumReader<R> {
    fn new(inner: R, sequence: u64) -> Self {
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(RECOVERY_MAGIC);
        hasher.update(&RECOVERY_SCHEMA.to_le_bytes());
        hasher.update(&sequence.to_le_bytes());
        Self {
            inner,
            hasher,
            read: 0,
        }
    }

    fn finish(self) -> (u64, u32) {
        (self.read, self.hasher.finalize())
    }
}

impl<R: Read> Read for ChecksumReader<R> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        self.hasher.update(&buf[..n]);
        self.read += n as u64;
        Ok(n)
    }
}

pub struct RunCheckpoints {
    pub run_dir: PathBuf,
}

impl RunCheckpoints {
    pub fn create(run_dir: impl Into<PathBuf>) -> io::Result<Self> {
        let run_dir = run_dir.into();
        fs::create_dir_all(&run_dir)?;
        let ckpt = Self { run_dir };
        for path in [
            ckpt.chem_history_path(),
            ckpt.val_history_path(),
            ckpt.chem_latest_path(),
            ckpt.val_latest_path(),
            ckpt.best_genome_path(),
            ckpt.run_dir.join("best_genome.f32"),
            ckpt.run_dir.join("last_gen_best.json"),
            ckpt.run_dir.join("last_gen_best.f32"),
        ]
        .into_iter()
        .chain(recovery_slot_paths(&ckpt.run_dir))
        {
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        Ok(ckpt)
    }

    pub fn open(run_dir: impl Into<PathBuf>) -> io::Result<Self> {
        let run_dir = run_dir.into();
        fs::create_dir_all(&run_dir)?;
        Ok(Self { run_dir })
    }

    pub fn from_tb_logdir(tb: &Path, resume: Option<&Path>) -> io::Result<Self> {
        if let Some(run_dir) = resume {
            return Self::open(run_dir);
        }
        let run_dir = tb
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from("runs/default"));
        Self::create(run_dir)
    }

    pub fn best_genome_path(&self) -> PathBuf {
        self.run_dir.join("best_genome.json")
    }

    pub fn val_history_path(&self) -> PathBuf {
        self.run_dir.join("val_history.jsonl")
    }

    pub fn val_latest_path(&self) -> PathBuf {
        self.run_dir.join("val_latest.json")
    }

    pub fn save_best_genome(&self, genome: &[f32]) -> io::Result<()> {
        atomic_json(&self.best_genome_path(), genome)
    }

    pub fn ensure_best_genome(&self, genome: &[f32]) -> io::Result<bool> {
        let path = self.best_genome_path();
        let already_current = fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Vec<f32>>(&bytes).ok())
            .is_some_and(|saved| saved == genome);
        if already_current {
            return Ok(false);
        }
        atomic_json(&path, genome)?;
        Ok(true)
    }

    /// Append-only history. The convenience latest view is published only when
    /// recovery commits (or at the forced terminal boundary).
    pub fn record_val(&self, snap: &ValSnapshot) -> io::Result<()> {
        append_jsonl(&self.val_history_path(), snap)
    }

    pub fn chem_latest_path(&self) -> PathBuf {
        self.run_dir.join("chem_latest.json")
    }

    pub fn chem_history_path(&self) -> PathBuf {
        self.run_dir.join("chem_history.jsonl")
    }

    pub fn record_chem(&self, snap: &ChemSnapshot) -> io::Result<()> {
        append_jsonl(&self.chem_history_path(), snap)
    }

    pub fn publish_latest(
        &self,
        chem: Option<&ChemSnapshot>,
        val: Option<&ValSnapshot>,
    ) -> io::Result<()> {
        if let Some(chem) = chem {
            atomic_json(&self.chem_latest_path(), chem)?;
        }
        if let Some(val) = val {
            atomic_json(&self.val_latest_path(), val)?;
        }
        Ok(())
    }

    pub fn prepare_resume_histories(&self, next_generation: usize) -> io::Result<()> {
        truncate_jsonl_at_generation(&self.chem_history_path(), next_generation)?;
        truncate_jsonl_at_generation(&self.val_history_path(), next_generation)?;
        // A latest view may describe telemetry after the fallback boundary.
        // Remove it rather than expose state newer than the recovery slot; the
        // next periodic/final commit republishes a coherent latest snapshot.
        for path in [self.chem_latest_path(), self.val_latest_path()] {
            match fs::remove_file(path) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                Err(error) => return Err(error),
            }
        }
        sync_directory(&self.run_dir)
    }
}

pub fn truncate_jsonl_at_generation(path: &Path, next_generation: usize) -> io::Result<()> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    let mut kept = Vec::new();
    for line in text.lines() {
        let generation = serde_json::from_str::<serde_json::Value>(line)
            .ok()
            .and_then(|value| value.get("generation")?.as_u64())
            .map(|generation| generation as usize);
        if generation.is_some_and(|generation| generation < next_generation) {
            kept.push(line);
        }
    }
    let temp = path.with_extension("jsonl.tmp");
    let mut file = File::create(&temp)?;
    for line in kept {
        file.write_all(line.as_bytes())?;
        file.write_all(b"\n")?;
    }
    file.sync_data()?;
    drop(file);
    fs::rename(temp, path)?;
    sync_parent_directory(path)
}

fn append_jsonl(path: &Path, value: &impl Serialize) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let mut file = OpenOptions::new().create(true).append(true).open(path)?;
    serde_json::to_writer(&mut file, value).map_err(json_io)?;
    file.write_all(b"\n")
}

pub fn atomic_json<T: Serialize + ?Sized>(path: &Path, value: &T) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let temp = path.with_extension(format!(
        "{}.tmp",
        path.extension()
            .and_then(|ext| ext.to_str())
            .unwrap_or("json")
    ));
    let mut file = File::create(&temp)?;
    serde_json::to_writer(&mut file, value).map_err(json_io)?;
    file.sync_data()?;
    drop(file);
    fs::rename(temp, path)?;
    sync_parent_directory(path)
}

fn sync_parent_directory(path: &Path) -> io::Result<()> {
    match path.parent() {
        Some(parent) => sync_directory(parent),
        None => Ok(()),
    }
}

fn sync_directory(path: &Path) -> io::Result<()> {
    File::open(path)?.sync_all()
}

pub fn config_identity(config: &crate::config::Config) -> io::Result<u64> {
    let mut normalized = config.clone();
    // These fields control duration or sinks, not evolutionary transitions.
    normalized.gens = 0;
    normalized.data.clear();
    normalized.metrics_jsonl = None;
    normalized.tb_logdir = None;
    normalized.checkpoint_every_secs = 0;
    normalized.resume = None;
    let mut writer = FnvWriter::default();
    serde_json::to_writer(&mut writer, &normalized).map_err(json_io)?;
    Ok(writer.hash)
}

pub fn corpus_identity(
    stream: &crate::data::ByteStream,
    pool_n_cp: usize,
    val: &BitSlice<'_>,
) -> u64 {
    let mut writer = FnvWriter::default();
    let _ = writer.write_all(&(pool_n_cp as u64).to_le_bytes());
    let _ = writer.write_all(&(val.n_bytes() as u64).to_le_bytes());
    let _ = writer.write_all(&stream.bytes);
    let _ = writer.write_all(val.bytes);
    writer.hash
}

struct FnvWriter {
    hash: u64,
}

impl Default for FnvWriter {
    fn default() -> Self {
        Self {
            hash: 0xcbf29ce484222325,
        }
    }
}

impl Write for FnvWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        for byte in bytes {
            self.hash ^= u64::from(*byte);
            self.hash = self.hash.wrapping_mul(0x100000001b3);
        }
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn binary_io(e: Box<bincode::ErrorKind>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, e)
}

fn json_io(e: serde_json::Error) -> io::Error {
    io::Error::new(io::ErrorKind::Other, e)
}

/// Validation preview: one **full-length** val life, rendered truncated.
///
/// The life must span a whole `window_bytes` window even though only the first
/// `max_chars` characters are shown. `hard_ops_budget` is a per-life total split
/// across the life's steps, so a 96-character preview life would run at a
/// several-hundred-fold larger ops-per-step share than the organism was ever
/// selected under — which is why `preview_bpb` used to bear no relation to
/// `val_bpb`. Render a slice of the real life instead of living a slice.
#[derive(Debug, Clone)]
pub struct ValPreview {
    /// Stats for the whole window life, not just the rendered prefix.
    pub stats: EvalStats,
    /// True characters in order.
    pub text: String,
    /// Same-length heat digits (surprisal decile, against 8 bits per byte).
    pub heat: String,
    pub chars: Vec<ValPreviewChar>,
    pub bpb: f64,
    /// See [`context_sensitivity`]: 0.0 ⇒ the motor never moves at all.
    pub context_sensitivity: f64,
    /// See [`context_dependence`]: `Some(0.0)` ⇒ output is a function of time,
    /// not input. `None` when the val stream has no second disjoint window.
    pub context_dependence: Option<f64>,
}

pub fn build_val_preview(
    genome: &[f32],
    val: &BitSlice<'_>,
    window_bytes: usize,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
    max_chars: usize,
) -> ValPreview {
    let mut windows = val.byte_windows(window_bytes);
    let Some(first) = windows.next().filter(|w| !w.is_empty()) else {
        return ValPreview {
            stats: EvalStats::default(),
            text: String::new(),
            heat: String::new(),
            chars: Vec::new(),
            bpb: f64::INFINITY,
            context_sensitivity: 0.0,
            context_dependence: None,
        };
    };
    let (stats, trace) = eval_genome_trace(genome, &first, ops_per_step, eps, hard_ops_budget);
    let preview_bpb = stats.bpb();

    // Fold the per-bit trace back into bytes. The organism's emission length is
    // its own decision and need not divide 8, so records are grouped by their
    // stream position rather than by step.
    let n_bytes = first.n_bytes();
    let mut nll_by_byte = vec![0.0f64; n_bytes];
    let mut matched = vec![true; n_bytes];
    for rec in &trace {
        let i = rec.pos / 8;
        if i >= n_bytes {
            continue;
        }
        nll_by_byte[i] += rec.nll_bits;
        // MAP decode of this bit against the truth. A byte "matches" only if
        // every one of its eight bits did.
        matched[i] &= u8::from(rec.p >= 0.5) == rec.true_bit;
    }

    // Windows cut on byte counts, so one may start mid-character; the lossy
    // decode renders that as U+FFFD instead of dropping the prefix.
    let text_src = String::from_utf8_lossy(first.bytes).into_owned();
    let mut text = String::new();
    let mut heat = String::new();
    let mut chars = Vec::with_capacity(max_chars);
    for (off, ch) in text_src.char_indices().take(max_chars) {
        let len = ch.len_utf8();
        // A replacement char stands in for bytes that are not a character at
        // all, so its span in the source may differ from `len_utf8`; clamping
        // keeps the accounting inside the window either way.
        let end = (off + len).min(n_bytes);
        let nll: f64 = nll_by_byte[off.min(n_bytes)..end].iter().sum();
        let hit = matched[off.min(n_bytes)..end].iter().all(|&m| m);
        let disp = match ch {
            '\n' => "↵".to_string(),
            '\t' => "\\t".to_string(),
            c if c.is_control() => format!("U+{:04X}", c as u32),
            c => c.to_string(),
        };
        // Scaled against 8 bits per byte — the blank tape's price, and the top
        // of the range anything not actively wrong can reach.
        let per_byte = if end > off {
            nll / (end - off) as f64
        } else {
            0.0
        };
        let h = ((per_byte / 8.0) * 9.0).round().clamp(0.0, 9.0) as u8;
        heat.push(char::from(b'0' + h));
        if ch == '\n' {
            text.push('↵');
        } else if ch.is_control() {
            text.push('·');
        } else {
            text.push(ch);
        }
        chars.push(ValPreviewChar {
            ch: disp,
            nll,
            heat: h,
            match_map: hit,
        });
    }
    // Second, disjoint window of the same val stream: if the champion emits the
    // identical sequence on both, its output does not depend on its input.
    let dependence = windows.next().filter(|w| !w.is_empty()).map(|other| {
        context_dependence(genome, &first, &other, ops_per_step, eps, hard_ops_budget)
    });

    ValPreview {
        context_sensitivity: context_sensitivity(&trace),
        context_dependence: dependence,
        stats,
        text,
        heat,
        chars,
        bpb: preview_bpb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(dep: Option<f64>) -> ValSnapshot {
        ValSnapshot {
            generation: 3,
            genome_len: 512,
            train_bpb: 5.8,
            train_score: 6.1,
            val_bpb: 5.79,
            val_score: 6.0,
            val_ops: 12,
            unigram_val_bpb: 13.8,
            gap_vs_unigram: -8.0,
            preview_text: "abc".into(),
            preview_heat: "234".into(),
            preview_chars: Vec::new(),
            preview_bpb: 5.5,
            context_sensitivity: 0.0,
            context_dependence: dep,
            chem: None,
        }
    }

    /// `val_history.jsonl` must survive a round-trip. A NaN sentinel here would
    /// serialize to `null`, which `#[serde(default)]` does not rescue for a bare
    /// `f64` — one short val stream would make the whole history unreadable.
    #[test]
    fn val_snapshot_round_trips_with_and_without_dependence() {
        for dep in [None, Some(0.0), Some(0.125)] {
            let s = serde_json::to_string(&snap(dep)).expect("serialize");
            let back: ValSnapshot = serde_json::from_str(&s).expect("deserialize");
            assert_eq!(back.context_dependence, dep, "json was: {s}");
        }
    }

    /// Old snapshots written before these fields existed must still load.
    #[test]
    fn val_snapshot_tolerates_missing_new_fields() {
        let mut v = serde_json::to_value(snap(Some(0.5))).unwrap();
        let obj = v.as_object_mut().unwrap();
        obj.remove("context_dependence");
        obj.remove("context_sensitivity");
        let back: ValSnapshot = serde_json::from_value(v).expect("deserialize legacy");
        assert_eq!(back.context_dependence, None);
        assert_eq!(back.context_sensitivity, 0.0);
    }

    #[derive(Clone)]
    struct FakeClock(std::rc::Rc<std::cell::Cell<Duration>>);

    impl RecoveryClock for FakeClock {
        fn now(&self) -> Duration {
            self.0.get()
        }
    }

    fn temp_dir(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "bitlearn-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&path).unwrap();
        path
    }

    fn recovery_state(next_generation: usize) -> RecoveryState {
        RecoveryState {
            schema: RECOVERY_SCHEMA,
            config_identity: 7,
            corpus_identity: 11,
            next_generation,
            population: vec![vec![0.25, 0.5]],
            archive_genomes: vec![vec![0.75]],
            rng_seed: 5,
            rng_stream: 0,
            rng_word_pos: next_generation as u128 * 13,
            global_best_genome: vec![0.25, 0.5],
            global_best_train_bpb: 4.0,
            global_best_train_score: 4.1,
            global_best_val_bpb: 4.2,
            have_val_champion: true,
            best_val_plateau: 4.2,
            gens_without_improve: 3,
            history: Vec::new(),
            carried: CarriedAggregates::default(),
            terminal: RecoveryTerminal::Running,
        }
    }

    #[test]
    fn recovery_uses_monotonic_deadline_and_suppresses_duplicate_terminal() {
        let dir = temp_dir("cadence");
        let now = std::rc::Rc::new(std::cell::Cell::new(Duration::ZERO));
        let mut manager =
            RecoveryManager::with_clock(&dir, Duration::from_secs(600), 0, FakeClock(now.clone()));
        let mut state = recovery_state(1);
        now.set(Duration::from_secs(599));
        assert!(!manager.should_commit(1, state.rng_word_pos, state.terminal, false));
        assert!(!manager.commit(&state, false).unwrap());
        now.set(Duration::from_secs(600));
        assert!(manager.should_commit(1, state.rng_word_pos, state.terminal, false));
        assert!(manager.commit(&state, false).unwrap());
        state.next_generation = 2;
        state.rng_word_pos += 1;
        state.terminal = RecoveryTerminal::Completed;
        assert!(manager.commit(&state, true).unwrap());
        assert!(!manager.commit(&state, true).unwrap());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn recovery_retains_two_slots_and_falls_back_from_corruption() {
        let dir = temp_dir("fallback");
        let now = std::rc::Rc::new(std::cell::Cell::new(Duration::ZERO));
        let mut manager =
            RecoveryManager::with_clock(&dir, Duration::from_secs(600), 0, FakeClock(now));
        for generation in 1..=3 {
            let mut state = recovery_state(generation);
            state.terminal = RecoveryTerminal::Completed;
            assert!(manager.commit(&state, true).unwrap());
        }
        let slots = recovery_slot_paths(&dir);
        assert!(slots.iter().all(|path| path.is_file()));
        let newest = &slots[(3 & 1) as usize];
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(newest)
            .unwrap();
        file.seek(SeekFrom::Start(RECOVERY_HEADER_LEN + 1)).unwrap();
        let mut byte = [0];
        file.read_exact(&mut byte).unwrap();
        byte[0] ^= 0xff;
        file.seek(SeekFrom::Start(RECOVERY_HEADER_LEN + 1)).unwrap();
        file.write_all(&byte).unwrap();
        drop(file);
        let loaded = load_latest_recovery(&dir, 7, 11).unwrap();
        assert_eq!(loaded.sequence, 2);
        assert_eq!(loaded.state.next_generation, 2);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn corrupted_header_sequence_cannot_win_slot_selection() {
        let dir = temp_dir("sequence-fallback");
        let now = std::rc::Rc::new(std::cell::Cell::new(Duration::ZERO));
        let mut manager =
            RecoveryManager::with_clock(&dir, Duration::from_secs(600), 0, FakeClock(now));
        for generation in 1..=2 {
            let mut state = recovery_state(generation);
            state.terminal = RecoveryTerminal::Completed;
            assert!(manager.commit(&state, true).unwrap());
        }
        let newest = &recovery_slot_paths(&dir)[0];
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .open(newest)
            .unwrap();
        file.seek(SeekFrom::Start(12)).unwrap();
        let mut byte = [0];
        file.read_exact(&mut byte).unwrap();
        byte[0] ^= 0x40;
        file.seek(SeekFrom::Start(12)).unwrap();
        file.write_all(&byte).unwrap();
        drop(file);
        let loaded = load_latest_recovery(&dir, 7, 11).unwrap();
        assert_eq!(loaded.sequence, 1);
        assert_eq!(loaded.state.next_generation, 1);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn resume_removes_latest_views_ahead_of_retained_history() {
        let dir = temp_dir("latest-trim");
        let checkpoints = RunCheckpoints::open(&dir).unwrap();
        fs::write(
            checkpoints.chem_history_path(),
            b"{\"generation\":1}\n{\"generation\":3}\n",
        )
        .unwrap();
        fs::write(checkpoints.val_history_path(), b"{\"generation\":3}\n").unwrap();
        fs::write(checkpoints.chem_latest_path(), b"{\"generation\":3}").unwrap();
        fs::write(checkpoints.val_latest_path(), b"{\"generation\":3}").unwrap();
        checkpoints.prepare_resume_histories(2).unwrap();
        assert_eq!(
            fs::read_to_string(checkpoints.chem_history_path()).unwrap(),
            "{\"generation\":1}\n"
        );
        assert_eq!(
            fs::read_to_string(checkpoints.val_history_path()).unwrap(),
            ""
        );
        assert!(!checkpoints.chem_latest_path().exists());
        assert!(!checkpoints.val_latest_path().exists());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn corpus_identity_includes_validation_contents() {
        let stream = crate::data::ByteStream::from_str("train");
        let a = BitSlice { bytes: b"aa" };
        let b = BitSlice { bytes: b"ab" };
        assert_ne!(
            corpus_identity(&stream, stream.n_cp(), &a),
            corpus_identity(&stream, stream.n_cp(), &b)
        );
    }

    #[test]
    fn canonical_best_is_json_only() {
        let dir = temp_dir("best-json");
        let checkpoints = RunCheckpoints::create(&dir).unwrap();
        checkpoints.save_best_genome(&[0.25, 0.5]).unwrap();
        assert!(checkpoints.best_genome_path().is_file());
        assert!(!dir.join("best_genome.f32").exists());
        fs::remove_dir_all(dir).unwrap();
    }
}
