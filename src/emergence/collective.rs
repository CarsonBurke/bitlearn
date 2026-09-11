//! Fixed-slot graph collectives with optional evolved conditional authority.
//! Development selects whole saved populations. Only CUDA performs inference.

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::{Args, ValueEnum};
use serde::{Deserialize, Serialize};

pub const RESIDENTS: usize = 64;
/// Rolling categorical forecasts cover the maximum UTF-8 code-point width.
pub use crate::emergence::collective_genome::LOOKAHEAD_BYTES;
pub const SCHEMA: u32 = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuthorityMode {
    Uniform,
    Evolved,
}

#[derive(Args, Clone, Debug, Serialize, Deserialize)]
pub struct RunArgs {
    /// Explicit raw UTF-8 training file (at least 1 + confirmation-lives full lives).
    #[arg(long)]
    pub train: PathBuf,
    /// Distinct raw UTF-8 development file; never used for replacement.
    #[arg(long)]
    pub development: PathBuf,
    /// Must not already exist. Use collective-resume for an existing run.
    #[arg(long)]
    pub run_dir: PathBuf,
    /// Fixed resident capacity K, independent of proposal count.
    #[arg(long, default_value_t = RESIDENTS)]
    pub residents: usize,
    #[arg(long, default_value_t = 16384)]
    pub candidates: usize,
    /// Maximum proposal genomes/traces staged at once.
    #[arg(long, default_value_t = 2048)]
    pub candidate_batch: usize,
    /// Total CUDA working-set budget, including categorical traces and caches.
    #[arg(long, default_value_t = 17_179_869_184u64)]
    pub gpu_memory_bytes: u64,
    /// Best proposal-window replacements retained per victim slot.
    #[arg(long, default_value_t = 4)]
    pub shortlist: usize,
    /// Independent, disjoint confirmation lives, in addition to the proposal life.
    #[arg(long, default_value_t = 4)]
    pub confirmation_lives: usize,
    #[arg(long, value_enum, default_value_t = AuthorityMode::Uniform)]
    pub authority: AuthorityMode,
    /// Reallocate slots using frozen cached donor traces before mutation.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub rebalancing: bool,
    /// Retain distinct proposal behaviors rather than redundant traces.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub diverse_shortlists: bool,
    /// Permit a fair-coin exact-neutral birth when no positive birth is available.
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pub neutral_replacement: bool,
    #[arg(long, default_value_t = 8192)]
    pub window_bytes: usize,
    #[arg(long, default_value_t = 32)]
    pub graph_initial_nodes: usize,
    /// Maximum node updates per organism per revealed input bit.
    #[arg(long, default_value_t = 128)]
    pub work_per_bit: usize,
    /// Per-organism graph, categorical germline, state and frozen forecast bytes.
    #[arg(long, default_value_t = 65536)]
    pub memory_bytes: usize,
    #[arg(long, default_value_t = 2.0)]
    pub mutation_events: f64,
    #[arg(long, default_value_t = 0.02)]
    pub length_p: f64,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    #[arg(long, default_value_t = 10000)]
    pub generations: usize,
    #[arg(long, default_value_t = 5)]
    pub development_every: usize,
    /// Per-invocation wall-time cap, checked between GPU stages; 0 disables.
    #[arg(long, default_value_t = 570)]
    pub time_limit_seconds: u64,
    #[arg(long, default_value_t = 30)]
    pub checkpoint_seconds: u64,
    /// Development evaluations without strict champion improvement; 0 disables.
    #[arg(long, default_value_t = 0)]
    pub patience: usize,
}

pub fn run(args: RunArgs) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        runtime::run(args)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = args;
        anyhow::bail!("collective requires CUDA; CPU inference fallback is forbidden")
    }
}

pub fn resume(run_dir: &Path, additional_generations: Option<usize>) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        runtime::resume(run_dir, additional_generations)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (run_dir, additional_generations);
        anyhow::bail!("collective requires CUDA; CPU inference fallback is forbidden")
    }
}

/// Without --fresh-test, only the checkpoint's exact development bytes replay.
/// With it, training/development identities are forbidden; nothing is written.
pub fn evaluate(checkpoint: &Path, data: &Path, fresh_test: bool) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        runtime::evaluate(checkpoint, data, fresh_test)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (checkpoint, data, fresh_test);
        anyhow::bail!("collective requires CUDA; CPU inference fallback is forbidden")
    }
}

#[cfg(feature = "cuda")]
mod runtime {
    use super::*;
    use std::fs::{self, File, OpenOptions};
    use std::io::{BufRead, BufReader};
    use std::time::Instant;

    use anyhow::{ensure, Context};
    use rand::{seq::SliceRandom, Rng};
    use sha2::{Digest, Sha256};

    use crate::emergence::collective_cuda::{Engine, Mixture, Predictions};
    use crate::emergence::collective_genome::{utf8_unit_len, Member, BYTE_VALUES};
    use crate::emergence::runner::{
        atomic_json, identity, json_line, load_source, lock_run, SourceIdentity,
    };
    use crate::rng::stream_rng;
    use crate::tb::TbLogger;

    // Separate seed domains keep mutation dose and batch size from changing
    // parent/victim choices, windows, or the sequential replacement order.
    const INITIAL: u64 = 0x434f_4c4c_494e_4954;
    const PARENT: u64 = 0x434f_4c4c_5041_5245;
    const VICTIM: u64 = 0x434f_4c4c_5649_4354;
    const MUTATION: u64 = 0x434f_4c4c_4d55_5441;
    const WINDOWS: u64 = 0x434f_4c4c_5749_4e44;
    const ORDER: u64 = 0x434f_4c4c_4f52_4445;
    const AUTHORITY_INITIAL: u64 = 0x434f_4c4c_4155_5448;
    const REPRESENTATIVE: u64 = 0x434f_4c4c_5245_5052;
    const GROUP_TIE: u64 = 0x434f_4c4c_4752_4f55;
    const ACCEPT_TIE: u64 = 0x434f_4c4c_4143_4345;
    const NEUTRAL_CHOICE: u64 = 0x434f_4c4c_4e45_5554;
    const NEUTRAL_COIN: u64 = 0x434f_4c4c_434f_494e;
    const NEUTRAL_POOL: u64 = 0x434f_4c4c_504f_4f4c;
    const REBALANCE: u64 = 0x5245_4241_4c41_4e43;

    impl RunArgs {
        fn max_nodes(&self) -> usize {
            self.work_per_bit
                .min(Member::max_nodes_for_memory(self.memory_bytes))
        }

        fn evolved_authority(&self) -> bool {
            self.authority == AuthorityMode::Evolved
        }

        fn trace_bytes(&self) -> u64 {
            self.window_bytes as u64 * (BYTE_VALUES as u64 + 1) * 4
        }

        fn retained_rows(&self) -> usize {
            self.residents * (self.shortlist + usize::from(self.neutral_replacement))
        }

        // Reserve 1/16 for context/allocator overhead. Account for coexisting
        // mixtures, frozen phase caches, retained rows, and alias-copy staging.
        fn generation_fixed_bytes(&self) -> u64 {
            let trace = self.trace_bytes() as u128;
            let lives = self.confirmation_lives as u128 + 1;
            let residents = self.residents as u128;
            let per_slot = (self.shortlist + usize::from(self.neutral_replacement)) as u128;
            let sums = self.window_bytes as u128
                * 16
                * lives
                * (1 + if self.evolved_authority() {
                    residents
                } else {
                    0
                });
            let fixed = 2 * residents * trace * lives
                + self.retained_rows() as u128 * trace
                + 3 * per_slot * trace * lives
                + sums
                + (residents + self.retained_rows() as u128) * self.memory_bytes as u128;
            fixed.min(u64::MAX as u128) as u64
        }

        fn effective_candidate_batch(&self) -> Result<usize> {
            let available = (self.gpu_memory_bytes / 16 * 15)
                .checked_sub(self.generation_fixed_bytes())
                .context("gpu-memory-bytes cannot hold resident and shortlist categorical caches; reduce residents, shortlist, confirmation-lives or window-bytes")?;
            let per_row = 3 * self.trace_bytes() as u128
                + 2 * self.memory_bytes as u128
                + self.window_bytes.div_ceil(1024) as u128 * 8
                + 64;
            let rows = (available as u128 / per_row).min(self.candidate_batch as u128) as usize;
            ensure!(
                rows > 0,
                "gpu-memory-bytes cannot stage even one categorical candidate"
            );
            Ok(rows)
        }

        fn evaluation_chunk_bytes(&self) -> Result<usize> {
            // Evaluation may retain a snapshot alongside the mixture.
            let per_life = 2 * self.residents as u128 * self.trace_bytes() as u128
                + self.window_bytes as u128
                    * 16
                    * (1 + if self.evolved_authority() {
                        self.residents as u128
                    } else {
                        0
                    });
            let staging = self.residents as u128 * self.memory_bytes as u128 * 2;
            let available = (self.gpu_memory_bytes / 16 * 15) as u128;
            let lives = available.saturating_sub(staging) / per_life;
            ensure!(
                lives > 0,
                "gpu-memory-bytes cannot hold one resident evaluation life"
            );
            self.window_bytes
                .checked_mul(
                    lives.min((self.candidate_batch / self.residents).max(1) as u128) as usize,
                )
                .context("development chunk size overflow")
        }

        fn validate(&self) -> Result<()> {
            ensure!(
                self.residents > 0 && self.residents <= u32::MAX as usize,
                "residents must be in 1..=2^32-1"
            );
            ensure!(
                self.candidates > 0 && self.candidates <= u32::MAX as usize,
                "candidates must be in 1..=2^32-1"
            );
            ensure!(
                self.candidate_batch > 0 && self.candidate_batch <= self.candidates,
                "candidate-batch must be in 1..=candidates"
            );
            ensure!(
                self.shortlist > 0 && self.shortlist <= self.candidates,
                "shortlist must be in 1..=candidates"
            );
            ensure!(
                self.generations > 0 && self.generations < u32::MAX as usize,
                "generations must be in 1..2^32-1"
            );
            ensure!(
                self.window_bytes > 0
                    && self
                        .window_bytes
                        .checked_mul(8)
                        .and_then(|n| n.checked_mul(self.work_per_bit))
                        .is_some(),
                "invalid per-life budget"
            );
            ensure!(
                self.work_per_bit > 0
                    && self.work_per_bit <= i32::MAX as usize
                    && self.memory_bytes <= u32::MAX as usize,
                "invalid graph resource caps"
            );
            ensure!(
                self.graph_initial_nodes > 0 && self.graph_initial_nodes <= self.max_nodes(),
                "initial graph exceeds work or memory cap"
            );
            ensure!(
                self.mutation_events.is_finite() && (0.0..=64.0).contains(&self.mutation_events),
                "mutation-events must be finite in 0..=64"
            );
            ensure!(
                self.length_p.is_finite() && (0.0..=1.0).contains(&self.length_p),
                "length-p must be finite in 0..=1"
            );
            ensure!(
                self.development_every > 0 && self.checkpoint_seconds > 0,
                "development/checkpoint cadence must be positive"
            );
            ensure!(
                self.confirmation_lives > 0
                    && self.confirmation_lives.checked_add(1).is_some()
                    && self
                        .window_bytes
                        .checked_mul(self.confirmation_lives)
                        .is_some(),
                "confirmation-lives must be positive and fit the scoring allocation"
            );
            ensure!(
                (self.residents as u64)
                    .checked_mul(self.residents as u64)
                    .and_then(|n| n.checked_add(self.candidates as u64))
                    .and_then(|n| n.checked_mul(self.generations as u64))
                    .and_then(|n| n.checked_add(self.residents as u64))
                    .is_some(),
                "lineage id space overflow"
            );
            let retained = self
                .residents
                .checked_mul(
                    self.shortlist
                        .checked_add(usize::from(self.neutral_replacement))
                        .context("shortlist size overflow")?,
                )
                .context("shortlist capacity overflow")?;
            let rows = self.candidate_batch.max(retained).max(self.residents);
            ensure!(
                rows.checked_mul(self.window_bytes)
                    .and_then(|n| n.checked_mul((BYTE_VALUES + 1) * 4))
                    .and_then(|n| n.checked_mul(self.confirmation_lives))
                    .is_some(),
                "prediction allocation size overflow"
            );
            self.evaluation_chunk_bytes()?;
            self.effective_candidate_batch()?;
            Ok(())
        }
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Lineage {
        id: u64,
        founder: usize,
        parent: Option<u64>,
        born_generation: usize,
    }

    #[derive(Clone, Debug, Serialize, Deserialize)]
    struct Snapshot {
        schema: u32,
        args: RunArgs,
        train: SourceIdentity,
        development: SourceIdentity,
        /// Number of fully committed generations; zero is the random population.
        generation: usize,
        population: Vec<Member>,
        population_sha256: String,
        lineage: Vec<Lineage>,
        /// None unless this exact population has been evaluated on development.
        development_bpb: Option<f64>,
        provenance: Provenance,
    }

    #[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
    struct Provenance {
        package_version: String,
        source_sha256: String,
        backend: String,
        epsilon_bits: u64,
    }

    fn provenance() -> Provenance {
        let mut hash = Sha256::new();
        hash.update(include_bytes!("collective.rs"));
        hash.update(include_bytes!("collective_cuda.rs"));
        hash.update(include_bytes!("collective_genome.rs"));
        hash.update(include_bytes!("graph.rs"));
        hash.update(include_bytes!("../rng.rs"));
        hash.update(include_bytes!("../../kernels/collective.cu"));
        hash.update(include_bytes!("../../kernels/graph_common.cuh"));
        hash.update(include_bytes!("../../build.rs"));
        hash.update(include_bytes!("../../kernels/eval_graph.cu"));
        hash.update(include_bytes!(concat!(env!("OUT_DIR"), "/collective.ptx")));
        Provenance {
            package_version: env!("CARGO_PKG_VERSION").to_owned(),
            source_sha256: format!("{:x}", hash.finalize()),
            backend: format!("cuda; rolling {LOOKAHEAD_BYTES} categorical 256-way byte softmax forecasts; completed-codepoint feedback, frozen carryover and byte authority; normalized f32 distributions; f64 weighted sums, leave-one-out sums and log reductions"),
            epsilon_bits: (crate::config::DEFAULT_EPS as f64).to_bits(),
        }
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    struct Work {
        prediction_calls: u64,
        graph_lives: u64,
        graph_bytes: u64,
        node_updates: u64,
        forecast_distributions: u64,
        categorical_logits_evaluated: u64,
        prediction_trace_storage_bytes: u64,
        gain_calls: u64,
        gain_rows: u64,
        gain_row_bytes: u64,
        mixture_build_bytes: u64,
        loss_bytes: u64,
        individual_loss_row_bytes: u64,
        replacement_bytes: u64,
        cached_row_bytes: u64,
        fingerprint_row_bytes: u64,
        equality_row_bytes: u64,
        evaluator_seconds: f64,
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    struct SelectionStats {
        proposed: u64,
        exact_genotype_parent_copies: u64,
        proven_computation_aliases: u64,
        novel_inference_candidates: u64,
        alias_lives_reused: u64,
        proposal_equal_parent: u64,
        proposal_equal_victim: u64,
        shortlist_equivalence_matches: u64,
        shortlist_proven_equivalence_matches: u64,
        fingerprint_collisions: u64,
        proposal_gain_ties: u64,
        retained_candidates: u64,
        covered_victims: u64,
        confirmation_equivalent_shortlist: u64,
        neutral_eligible: u64,
        neutral_reservoir_proposals: u64,
        neutral_reservoir_retained: u64,
        positive_births: u64,
        neutral_births: u64,
        exact_genotype_copy_births: u64,
        computation_alias_births: u64,
        observed_parent_prediction_copy_births: u64,
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    struct Counters {
        proposal: Work,
        confirmation: Work,
        development: Work,
        resident_proposal: Work,
        resident_confirmation: Work,
        rebalancing_proposal: Work,
        rebalancing_confirmation: Work,
        rebalancing_births: u64,
        innovation_births: u64,
        neutral_births: u64,
        generated_candidates: u64,
        accepted_births: u64,
        completed_generations: u64,
        interrupted_generations: u64,
        development_evaluations: u64,
        elapsed_seconds: f64,
    }

    #[derive(Serialize, Deserialize)]
    struct Recovery {
        #[serde(flatten)]
        snapshot: Snapshot,
        champion: Option<Snapshot>,
        counters: Counters,
        metrics_len: u64,
        ancestry_len: u64,
        development_without_improvement: usize,
        stop_reason: Option<String>,
    }

    fn population_hash(population: &[Member]) -> Result<String> {
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(population)?)
        ))
    }

    fn read_checkpoint<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T> {
        let value: serde_json::Value = serde_json::from_reader(File::open(path)?)?;
        ensure!(
            value.get("schema").and_then(serde_json::Value::as_u64) == Some(SCHEMA as u64),
            "unsupported collective checkpoint protocol; expected categorical schema {SCHEMA}; old scalar checkpoints require their original executable"
        );
        Ok(serde_json::from_value(value)?)
    }

    fn validate_snapshot(snapshot: &Snapshot) -> Result<()> {
        ensure!(
            snapshot.schema == SCHEMA,
            "unsupported collective checkpoint schema {}; expected {SCHEMA} (categorical byte softmax with completed-codepoint feedback); old scalar protocols require their original executable",
            snapshot.schema
        );
        snapshot.args.validate()?;
        ensure!(
            snapshot.provenance == provenance(),
            "collective source/backend provenance changed; refusing incompatible replay"
        );
        ensure!(
            snapshot.population.len() == snapshot.args.residents
                && snapshot.lineage.len() == snapshot.args.residents,
            "checkpoint must contain every resident graph and lineage"
        );
        ensure!(
            snapshot.generation <= snapshot.args.generations,
            "checkpoint generation exceeds configured horizon"
        );
        ensure!(
            snapshot.population_sha256 == population_hash(&snapshot.population)?,
            "population hash mismatch"
        );
        ensure!(
            snapshot.development_bpb.is_none_or(|x| x.is_finite()),
            "invalid development score"
        );
        for member in &snapshot.population {
            member.validate(snapshot.args.max_nodes())?;
            ensure!(
                member.memory_bytes() <= snapshot.args.memory_bytes,
                "member exceeds memory cap"
            );
        }
        Ok(())
    }

    fn load_inputs(args: &RunArgs) -> Result<(Vec<u8>, Vec<u8>, SourceIdentity, SourceIdentity)> {
        let train = load_source(&args.train)?;
        let development = load_source(&args.development)?;
        ensure!(
            train.len() / args.window_bytes > args.confirmation_lives,
            "training requires 1 + confirmation-lives complete, disjoint windows"
        );
        let t = identity(&args.train, &train)?;
        let d = identity(&args.development, &development)?;
        ensure!(
            t.path != d.path && t.sha256 != d.sha256,
            "training and development must be distinct files and contents"
        );
        Ok((train, development, t, d))
    }

    fn expired(args: &RunArgs, started: Instant) -> bool {
        args.time_limit_seconds != 0 && started.elapsed().as_secs() >= args.time_limit_seconds
    }

    fn predict(
        engine: &mut Engine,
        graphs: &[Member],
        bytes: &[u8],
        window: usize,
        evolved_authority: bool,
        work: &mut Work,
    ) -> Result<Predictions> {
        let started = Instant::now();
        let result = engine.predict_members(graphs, evolved_authority, bytes, window);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        let result = result?;
        work.prediction_calls += 1;
        work.graph_lives += (graphs.len() * bytes.len().div_ceil(window)) as u64;
        work.graph_bytes += graphs.len() as u64 * bytes.len() as u64;
        // The kernel stops once the final in-life forecasts are committed;
        // trailing feedback and out-of-life heads are deliberately not executed.
        let revealed_bytes: usize = bytes
            .chunks(window)
            .map(|life| {
                let mut consumed = 0usize;
                while consumed.saturating_add(LOOKAHEAD_BYTES) < life.len() {
                    consumed += utf8_unit_len(&life[consumed..]);
                }
                consumed
            })
            .sum();
        work.node_updates +=
            graphs.iter().map(|g| g.node_count() as u64).sum::<u64>() * revealed_bytes as u64 * 8;
        let forecasts = graphs.len() as u64 * bytes.len() as u64;
        work.forecast_distributions += forecasts;
        work.categorical_logits_evaluated += forecasts * BYTE_VALUES as u64;
        work.prediction_trace_storage_bytes +=
            graphs.len() as u64 * bytes.len() as u64 * (BYTE_VALUES as u64 + 1) * 4;
        Ok(result)
    }

    fn mixture(engine: &mut Engine, predictions: Predictions, work: &mut Work) -> Result<Mixture> {
        let bytes = predictions.len() as u64 * predictions.n_bytes() as u64;
        let started = Instant::now();
        let result = engine.mixture(predictions);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        let result = result?;
        work.mixture_build_bytes += bytes;
        Ok(result)
    }

    fn gains(
        engine: &mut Engine,
        mixture: &Mixture,
        predictions: &Predictions,
        victims: &[usize],
        work: &mut Work,
    ) -> Result<Vec<f64>> {
        let started = Instant::now();
        let result = engine.gains(mixture, predictions, victims);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        let result = result?;
        ensure!(
            result.len() == victims.len() && result.iter().all(|x| x.is_finite()),
            "invalid replacement gains"
        );
        work.gain_calls += 1;
        work.gain_rows += victims.len() as u64;
        work.gain_row_bytes += victims.len() as u64 * mixture.n_bytes() as u64;
        Ok(result)
    }

    fn loss(engine: &mut Engine, mixture: &Mixture, work: &mut Work) -> Result<f64> {
        let started = Instant::now();
        let result = engine.loss(mixture);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        let result = result?;
        ensure!(result.is_finite(), "invalid collective loss");
        work.loss_bytes += mixture.n_bytes() as u64;
        Ok(result)
    }

    /// Batch complete lives while preserving resets and the short tail's true
    /// byte weight. Full categorical trace space is bounded by the GPU budget.
    fn score_file(
        engine: &mut Engine,
        population: &[Member],
        bytes: &[u8],
        args: &RunArgs,
        started: Option<Instant>,
        work: &mut Work,
    ) -> Result<Option<f64>> {
        let mut weighted = 0.0;
        for chunk in bytes.chunks(args.evaluation_chunk_bytes()?) {
            if started.is_some_and(|s| expired(args, s)) {
                return Ok(None);
            }
            let predictions = predict(
                engine,
                population,
                chunk,
                args.window_bytes,
                args.evolved_authority(),
                work,
            )?;
            let mixture = mixture(engine, predictions, work)?;
            weighted += loss(engine, &mixture, work)? * chunk.len() as f64;
        }
        Ok(Some(weighted / bytes.len() as f64))
    }

    struct Candidate {
        member: Member,
        index: usize,
        parent_slot: usize,
        proposal_gain: f64,
        fingerprint: [u64; 2],
        representative_priority: u64,
        group_priority: u64,
        alias: Option<usize>,
        neutral_only: bool,
        proposal_trace: Option<Predictions>,
    }

    #[derive(Serialize)]
    struct CandidateGain {
        proposal_index: usize,
        parent_slot: usize,
        parent_id: u64,
        frozen_proposal_gain_bpb: f64,
        current_proposal_gain_bpb: f64,
        confirmation_gain_bpb: f64,
        proposal_equal_current_victim: bool,
        confirmation_equal_current_victim: bool,
        proven_parent_computation_alias: bool,
        proposal_equal_frozen_parent: bool,
        confirmation_equal_frozen_parent: bool,
        neutral_only: bool,
    }

    #[derive(Serialize)]
    struct SlotEvent {
        generation: usize,
        phase: &'static str,
        parent_population_sha256: String,
        order: usize,
        victim_slot: usize,
        victim_id: u64,
        candidates: Vec<CandidateGain>,
        accepted_proposal: Option<usize>,
        birth_kind: Option<&'static str>,
        birth: Option<Lineage>,
        accepted_member_sha256: Option<String>,
    }

    struct Generation {
        population: Vec<Member>,
        lineage: Vec<Lineage>,
        events: Vec<SlotEvent>,
        proposal_window: usize,
        confirmation_windows: Vec<usize>,
        proposal_bpb: f64,
        confirmation_before_bpb: f64,
        confirmation_after_bpb: f64,
        rebalanced_confirmation_bpb: f64,
        mutation_parent_population_sha256: String,
        rebalancing: SelectionStats,
        innovation: SelectionStats,
        births: u64,
    }

    fn cached_gather(
        engine: &mut Engine,
        predictions: &Predictions,
        rows: &[usize],
        work: &mut Work,
    ) -> Result<Predictions> {
        let started = Instant::now();
        let result = engine.gather(predictions, rows);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        work.cached_row_bytes += rows.len() as u64 * predictions.n_bytes() as u64;
        result
    }

    fn cached_snapshot(
        engine: &mut Engine,
        mixture: &Mixture,
        work: &mut Work,
    ) -> Result<Predictions> {
        let started = Instant::now();
        let result = engine.snapshot(mixture);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        let result = result?;
        work.cached_row_bytes += result.len() as u64 * result.n_bytes() as u64;
        Ok(result)
    }

    fn fingerprints(
        engine: &mut Engine,
        predictions: &Predictions,
        work: &mut Work,
    ) -> Result<Vec<[u64; 2]>> {
        let started = Instant::now();
        let result = engine.fingerprints(predictions);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        work.fingerprint_row_bytes += predictions.len() as u64 * predictions.n_bytes() as u64;
        result
    }

    fn equal_rows(
        engine: &mut Engine,
        left: &Predictions,
        right: &Predictions,
        left_rows: &[usize],
        right_rows: &[usize],
        work: &mut Work,
    ) -> Result<Vec<bool>> {
        let started = Instant::now();
        let result = engine.equal_rows(left, right, left_rows, right_rows);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        work.equality_row_bytes += left_rows.len() as u64 * left.n_bytes() as u64;
        result
    }

    /// Only proven parent-computation aliases bypass inference. Observed equality
    /// of effective authority and all 256 categorical probabilities
    /// is deliberately not a license to reuse a different life's trace.
    fn predict_aliases(
        engine: &mut Engine,
        members: &[Member],
        aliases: &[Option<usize>],
        cached: &Predictions,
        bytes: &[u8],
        args: &RunArgs,
        work: &mut Work,
        stats: &mut SelectionStats,
    ) -> Result<Predictions> {
        ensure!(
            !members.is_empty() && members.len() == aliases.len(),
            "invalid alias batch"
        );
        let cached_rows: Vec<usize> = aliases.iter().flatten().copied().collect();
        let novel: Vec<Member> = members
            .iter()
            .zip(aliases)
            .filter(|(_, alias)| alias.is_none())
            .map(|(member, _)| member.clone())
            .collect();
        stats.alias_lives_reused +=
            cached_rows.len() as u64 * bytes.len().div_ceil(args.window_bytes) as u64;
        if novel.is_empty() {
            return cached_gather(engine, cached, &cached_rows, work);
        }
        let inferred = predict(
            engine,
            &novel,
            bytes,
            args.window_bytes,
            args.evolved_authority(),
            work,
        )?;
        if cached_rows.is_empty() {
            return Ok(inferred);
        }
        let reused = cached_gather(engine, cached, &cached_rows, work)?;
        let started = Instant::now();
        let joined = engine.concatenate(&[&reused, &inferred])?;
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        work.cached_row_bytes += joined.len() as u64 * joined.n_bytes() as u64;
        let mut old = 0;
        let mut new = cached_rows.len();
        let order: Vec<usize> = aliases
            .iter()
            .map(|alias| {
                if alias.is_some() {
                    let row = old;
                    old += 1;
                    row
                } else {
                    let row = new;
                    new += 1;
                    row
                }
            })
            .collect();
        cached_gather(engine, &joined, &order, work)
    }

    fn gains_for(
        engine: &mut Engine,
        mixture: &Mixture,
        predictions: &Predictions,
        rows: &[usize],
        victims: &[usize],
        work: &mut Work,
    ) -> Result<Vec<f64>> {
        let started = Instant::now();
        let result = engine.gains_for(mixture, predictions, rows, victims);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        let result = result?;
        ensure!(
            result.len() == rows.len() && result.iter().all(|x| x.is_finite()),
            "invalid sequential gains"
        );
        work.gain_calls += 1;
        work.gain_rows += rows.len() as u64;
        work.gain_row_bytes += rows.len() as u64 * mixture.n_bytes() as u64;
        Ok(result)
    }

    fn replace(
        engine: &mut Engine,
        mixture: &mut Mixture,
        slot: usize,
        predictions: &Predictions,
        row: usize,
        work: &mut Work,
    ) -> Result<()> {
        let started = Instant::now();
        let result = engine.replace(mixture, slot, predictions, row);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        work.replacement_bytes += mixture.n_bytes() as u64;
        result
    }

    fn priority(args: &RunArgs, generation: usize, domain: u64, index: usize) -> u64 {
        stream_rng(
            args.seed ^ domain,
            ((generation as u64) << 32) ^ index as u64,
        )
        .r#gen()
    }

    fn candidate(
        args: &RunArgs,
        generation: usize,
        phase_domain: u64,
        member: Member,
        index: usize,
        parent_slot: usize,
        victim_slot: usize,
        proposal_gain: f64,
        fingerprint: [u64; 2],
        alias: Option<usize>,
    ) -> Candidate {
        // Group tie rank depends on behavior, not its multiplicity. The separate
        // representative rank chooses uniformly among latent variants in a group.
        let group_priority = stream_rng(
            args.seed ^ GROUP_TIE ^ phase_domain ^ fingerprint[0],
            fingerprint[1] ^ ((generation as u64) << 32) ^ victim_slot as u64,
        )
        .r#gen();
        let representative_priority =
            priority(args, generation, REPRESENTATIVE ^ phase_domain, index);
        Candidate {
            member,
            index,
            parent_slot,
            proposal_gain,
            fingerprint,
            representative_priority,
            group_priority: if args.diverse_shortlists {
                group_priority
            } else {
                representative_priority
            },
            alias,
            neutral_only: false,
            proposal_trace: None,
        }
    }

    /// Streaming top distinct groups: a discarded group cannot outrank the
    /// retained frontier later, since its gain and behavior-derived tie rank are
    /// fixed. Thus no all-candidate trace archive or batch-dependent tie is needed.
    /// Hashes only locate possible matches; equality requires a computation
    /// proof (including identical cached aliases), or an exact CUDA comparison.
    fn retain(
        engine: &mut Engine,
        mut candidate: Candidate,
        predictions: &Predictions,
        row: usize,
        shortlist: &mut Vec<Candidate>,
        args: &RunArgs,
        work: &mut Work,
        stats: &mut SelectionStats,
    ) -> Result<()> {
        if args.diverse_shortlists {
            let fingerprint = candidate.fingerprint;
            for old in shortlist
                .iter_mut()
                .filter(|old| old.fingerprint == fingerprint)
            {
                let proven_equal = (candidate.alias.is_some() && candidate.alias == old.alias)
                    || candidate
                        .member
                        .same_computation(&old.member, args.evolved_authority());
                if proven_equal
                    || equal_rows(
                        engine,
                        predictions,
                        old.proposal_trace.as_ref().expect("retained trace"),
                        &[row],
                        &[0],
                        work,
                    )?[0]
                {
                    stats.shortlist_proven_equivalence_matches += u64::from(proven_equal);
                    stats.shortlist_equivalence_matches += 1;
                    if (candidate.representative_priority, candidate.index)
                        < (old.representative_priority, old.index)
                    {
                        // Same exact observable behavior on this life: retain its
                        // scoring row, replacing latent genotype and ancestry only.
                        candidate.proposal_trace = old.proposal_trace.take();
                        *old = candidate;
                    }
                    return Ok(());
                }
                stats.fingerprint_collisions += 1;
            }
        }
        stats.proposal_gain_ties += shortlist
            .iter()
            .filter(|old| old.proposal_gain == candidate.proposal_gain)
            .count() as u64;
        let position = shortlist.partition_point(|old| {
            old.proposal_gain > candidate.proposal_gain
                || (old.proposal_gain == candidate.proposal_gain
                    && (
                        old.group_priority,
                        old.fingerprint,
                        old.representative_priority,
                        old.index,
                    ) < (
                        candidate.group_priority,
                        candidate.fingerprint,
                        candidate.representative_priority,
                        candidate.index,
                    ))
        });
        if position < args.shortlist {
            candidate.proposal_trace = Some(cached_gather(engine, predictions, &[row], work)?);
            shortlist.insert(position, candidate);
            if shortlist.len() > args.shortlist {
                shortlist.pop();
            }
        }
        Ok(())
    }

    fn select_phase(
        engine: &mut Engine,
        snapshot: &Snapshot,
        phase: &'static str,
        phase_domain: u64,
        parents: &[Member],
        parent_lineage: &[Lineage],
        mut shortlists: Vec<Vec<Candidate>>,
        cached_proposal: &Predictions,
        cached_confirmation: &Predictions,
        confirmation_bytes: &[u8],
        proposal: &mut Mixture,
        confirmation: &mut Mixture,
        population: &mut [Member],
        lineage: &mut [Lineage],
        started: Instant,
        proposal_work: &mut Work,
        confirmation_work: &mut Work,
        stats: &mut SelectionStats,
    ) -> Result<Option<Vec<SlotEvent>>> {
        let args = &snapshot.args;
        let generation = snapshot.generation;
        let parent_hash = population_hash(parents)?;
        stats.retained_candidates = shortlists.iter().map(Vec::len).sum::<usize>() as u64;
        stats.covered_victims = shortlists.iter().filter(|rows| !rows.is_empty()).count() as u64;
        let mut order: Vec<usize> = (0..args.residents).collect();
        order.shuffle(&mut stream_rng(
            args.seed ^ ORDER ^ phase_domain,
            generation as u64,
        ));
        let mut events = Vec::new();
        for (ordinal, slot) in order.into_iter().enumerate() {
            if expired(args, started) {
                return Ok(None);
            }
            let mut candidates = std::mem::take(&mut shortlists[slot]);
            if candidates.is_empty() {
                continue;
            }
            // Confirm one victim's shortlist at a time. All source traces and
            // parent genomes remain frozen; only the current mixture changes.
            let members: Vec<Member> = candidates.iter().map(|c| c.member.clone()).collect();
            let aliases: Vec<Option<usize>> = candidates.iter().map(|c| c.alias).collect();
            let confirmed = predict_aliases(
                engine,
                &members,
                &aliases,
                cached_confirmation,
                confirmation_bytes,
                args,
                confirmation_work,
                stats,
            )?;
            let traces: Vec<&Predictions> = candidates
                .iter()
                .map(|c| c.proposal_trace.as_ref().expect("retained trace"))
                .collect();
            let before = Instant::now();
            let proposed = engine.concatenate(&traces)?;
            proposal_work.evaluator_seconds += before.elapsed().as_secs_f64();
            proposal_work.cached_row_bytes += proposed.len() as u64 * proposed.n_bytes() as u64;
            for c in &mut candidates {
                c.proposal_trace = None;
            }
            let rows: Vec<usize> = (0..candidates.len()).collect();
            let victims = vec![slot; rows.len()];
            // Both credits are refreshed after every preceding replacement.
            let proposal_scores =
                gains_for(engine, proposal, &proposed, &rows, &victims, proposal_work)?;
            let scores = gains_for(
                engine,
                confirmation,
                &confirmed,
                &rows,
                &victims,
                confirmation_work,
            )?;
            // This slot has not yet been replaced in this phase: its exact row
            // equals the frozen phase parent. Other slots may already be newborns.
            let confirmation_equal = equal_rows(
                engine,
                &confirmed,
                cached_confirmation,
                &rows,
                &victims,
                confirmation_work,
            )?;
            let proposal_equal = equal_rows(
                engine,
                &proposed,
                cached_proposal,
                &rows,
                &victims,
                proposal_work,
            )?;
            let parent_rows: Vec<usize> = rows
                .iter()
                .map(|&row| candidates[row].parent_slot)
                .collect();
            let proposal_parent_equal = equal_rows(
                engine,
                &proposed,
                cached_proposal,
                &rows,
                &parent_rows,
                proposal_work,
            )?;
            let confirmation_parent_equal = equal_rows(
                engine,
                &confirmed,
                cached_confirmation,
                &rows,
                &parent_rows,
                confirmation_work,
            )?;
            stats.confirmation_equivalent_shortlist +=
                confirmation_equal.iter().filter(|&&x| x).count() as u64;
            let mut best: Option<usize> = None;
            for (i, &score) in scores.iter().enumerate() {
                if !candidates[rows[i]].neutral_only
                    && score > 0.0
                    && best.is_none_or(|old| {
                        score > scores[old]
                            || (score == scores[old]
                                && priority(
                                    args,
                                    generation,
                                    ACCEPT_TIE ^ phase_domain,
                                    candidates[rows[i]].index,
                                ) < priority(
                                    args,
                                    generation,
                                    ACCEPT_TIE ^ phase_domain,
                                    candidates[rows[old]].index,
                                ))
                    })
                {
                    best = Some(i);
                }
            }
            let mut neutral = false;
            if best.is_none() && args.neutral_replacement && phase == "innovation" {
                let eligible: Vec<usize> = (0..rows.len())
                    .filter(|&i| {
                        proposal_equal[i]
                            && confirmation_equal[i]
                            && candidates[rows[i]].member != population[slot]
                    })
                    .collect();
                stats.neutral_eligible += eligible.len() as u64;
                if !eligible.is_empty() {
                    let stream = ((generation as u64) << 32) | slot as u64;
                    let choice =
                        stream_rng(args.seed ^ NEUTRAL_CHOICE, stream).gen_range(0..eligible.len());
                    if stream_rng(args.seed ^ NEUTRAL_COIN, stream).gen_bool(0.5) {
                        best = Some(eligible[choice]);
                        neutral = true;
                    }
                }
            }
            let mut event = SlotEvent {
                generation: generation + 1,
                phase,
                parent_population_sha256: parent_hash.clone(),
                order: ordinal,
                victim_slot: slot,
                victim_id: lineage[slot].id,
                candidates: rows
                    .iter()
                    .enumerate()
                    .map(|(i, &row)| CandidateGain {
                        proposal_index: candidates[row].index,
                        neutral_only: candidates[row].neutral_only,
                        parent_slot: candidates[row].parent_slot,
                        parent_id: parent_lineage[candidates[row].parent_slot].id,
                        frozen_proposal_gain_bpb: candidates[row].proposal_gain,
                        current_proposal_gain_bpb: proposal_scores[i],
                        confirmation_gain_bpb: scores[i],
                        proposal_equal_current_victim: proposal_equal[i],
                        confirmation_equal_current_victim: confirmation_equal[i],
                        proven_parent_computation_alias: candidates[row].alias.is_some(),
                        proposal_equal_frozen_parent: proposal_parent_equal[i],
                        confirmation_equal_frozen_parent: confirmation_parent_equal[i],
                    })
                    .collect(),
                accepted_proposal: None,
                birth_kind: None,
                birth: None,
                accepted_member_sha256: None,
            };
            if let Some(best) = best {
                let row = rows[best];
                let candidate = &candidates[row];
                replace(engine, proposal, slot, &proposed, row, proposal_work)?;
                replace(
                    engine,
                    confirmation,
                    slot,
                    &confirmed,
                    row,
                    confirmation_work,
                )?;
                let parent = &parent_lineage[candidate.parent_slot];
                let stride = args.candidates as u64 + args.residents as u64 * args.residents as u64;
                let offset = if phase == "rebalancing" {
                    0
                } else {
                    args.residents as u64 * args.residents as u64
                };
                let birth = Lineage {
                    id: args.residents as u64
                        + generation as u64 * stride
                        + offset
                        + candidate.index as u64,
                    founder: parent.founder,
                    parent: Some(parent.id),
                    born_generation: generation + 1,
                };
                event.accepted_proposal = Some(candidate.index);
                event.birth_kind = Some(if neutral { "neutral" } else { phase });
                event.birth = Some(birth.clone());
                event.accepted_member_sha256 =
                    Some(population_hash(std::slice::from_ref(&candidate.member))?);
                stats.exact_genotype_copy_births +=
                    u64::from(candidate.member == parents[candidate.parent_slot]);
                stats.observed_parent_prediction_copy_births +=
                    u64::from(proposal_parent_equal[best] && confirmation_parent_equal[best]);
                stats.computation_alias_births += u64::from(candidate.alias.is_some());
                if neutral {
                    stats.neutral_births += 1;
                } else {
                    stats.positive_births += 1;
                }
                population[slot] = candidate.member.clone();
                lineage[slot] = birth;
            }
            events.push(event);
        }
        Ok(Some(events))
    }

    fn generation(
        engine: &mut Engine,
        snapshot: &Snapshot,
        train: &[u8],
        started: Instant,
        counters: &mut Counters,
    ) -> Result<Option<Generation>> {
        let args = &snapshot.args;
        let generation = snapshot.generation;
        let complete_windows = train.len() / args.window_bytes;
        let mut windows_rng = stream_rng(args.seed ^ WINDOWS, generation as u64);
        let windows = rand::seq::index::sample(
            &mut windows_rng,
            complete_windows,
            args.confirmation_lives + 1,
        )
        .into_vec();
        let proposal_window = windows[0];
        let confirmation_windows = windows[1..].to_vec();
        let proposal_start = proposal_window * args.window_bytes;
        let proposal_bytes = &train[proposal_start..proposal_start + args.window_bytes];
        let mut confirmation_bytes =
            Vec::with_capacity(args.window_bytes * args.confirmation_lives);
        for &window in &confirmation_windows {
            let start = window * args.window_bytes;
            confirmation_bytes.extend_from_slice(&train[start..start + args.window_bytes]);
        }
        if expired(args, started) {
            return Ok(None);
        }
        let initial_proposal = predict(
            engine,
            &snapshot.population,
            proposal_bytes,
            args.window_bytes,
            args.evolved_authority(),
            &mut counters.resident_proposal,
        )?;
        let mut proposal = mixture(engine, initial_proposal, &mut counters.resident_proposal)?;
        let proposal_bpb = loss(engine, &proposal, &mut counters.resident_proposal)?;
        if expired(args, started) {
            return Ok(None);
        }
        let initial_confirmation = predict(
            engine,
            &snapshot.population,
            &confirmation_bytes,
            args.window_bytes,
            args.evolved_authority(),
            &mut counters.resident_confirmation,
        )?;
        let mut confirmation = mixture(
            engine,
            initial_confirmation,
            &mut counters.resident_confirmation,
        )?;
        let confirmation_before_bpb =
            loss(engine, &confirmation, &mut counters.resident_confirmation)?;
        let mut population = snapshot.population.clone();
        let mut lineage = snapshot.lineage.clone();
        let mut events = Vec::new();
        let mut rebalancing = SelectionStats::default();
        let mut innovation = SelectionStats::default();
        if args.rebalancing {
            let frozen_proposal =
                cached_snapshot(engine, &proposal, &mut counters.rebalancing_proposal)?;
            let frozen_confirmation = cached_snapshot(
                engine,
                &confirmation,
                &mut counters.rebalancing_confirmation,
            )?;
            let hashes =
                fingerprints(engine, &frozen_proposal, &mut counters.rebalancing_proposal)?;
            let mut shortlists: Vec<Vec<Candidate>> =
                (0..args.residents).map(|_| Vec::new()).collect();
            let donors: Vec<usize> = (0..args.residents).collect();
            for victim in 0..args.residents {
                if expired(args, started) {
                    return Ok(None);
                }
                let victims = vec![victim; args.residents];
                let scores = gains_for(
                    engine,
                    &proposal,
                    &frozen_proposal,
                    &donors,
                    &victims,
                    &mut counters.rebalancing_proposal,
                )?;
                let equivalent = equal_rows(
                    engine,
                    &frozen_proposal,
                    &frozen_proposal,
                    &donors,
                    &victims,
                    &mut counters.rebalancing_proposal,
                )?;
                for donor in 0..args.residents {
                    rebalancing.proposed += 1;
                    rebalancing.exact_genotype_parent_copies += 1;
                    rebalancing.proven_computation_aliases += 1;
                    rebalancing.alias_lives_reused += 1;
                    rebalancing.proposal_equal_parent += 1;
                    rebalancing.proposal_equal_victim += u64::from(equivalent[donor]);
                    let candidate = candidate(
                        args,
                        generation,
                        REBALANCE,
                        snapshot.population[donor].clone(),
                        victim * args.residents + donor,
                        donor,
                        victim,
                        scores[donor],
                        hashes[donor],
                        Some(donor),
                    );
                    retain(
                        engine,
                        candidate,
                        &frozen_proposal,
                        donor,
                        &mut shortlists[victim],
                        args,
                        &mut counters.rebalancing_proposal,
                        &mut rebalancing,
                    )?;
                }
            }
            let Some(phase_events) = select_phase(
                engine,
                snapshot,
                "rebalancing",
                REBALANCE,
                &snapshot.population,
                &snapshot.lineage,
                shortlists,
                &frozen_proposal,
                &frozen_confirmation,
                &confirmation_bytes,
                &mut proposal,
                &mut confirmation,
                &mut population,
                &mut lineage,
                started,
                &mut counters.rebalancing_proposal,
                &mut counters.rebalancing_confirmation,
                &mut rebalancing,
            )?
            else {
                return Ok(None);
            };
            events.extend(phase_events);
        }
        let rebalanced_confirmation_bpb = loss(
            engine,
            &confirmation,
            &mut counters.rebalancing_confirmation,
        )?;
        // This is the single mutation-parent freeze: no innovation newborn can
        // become another innovation's parent within this generation.
        let parents = population.clone();
        let parent_lineage = lineage.clone();
        let mutation_parent_population_sha256 = population_hash(&parents)?;
        let frozen_proposal = cached_snapshot(engine, &proposal, &mut counters.proposal)?;
        let frozen_confirmation =
            cached_snapshot(engine, &confirmation, &mut counters.confirmation)?;
        let mut shortlists: Vec<Vec<Candidate>> = (0..args.residents).map(|_| Vec::new()).collect();
        let mut neutral_reservoirs: Vec<Option<(u64, Candidate)>> =
            (0..args.residents).map(|_| None).collect();
        let candidate_batch = args.effective_candidate_batch()?;
        for start in (0..args.candidates).step_by(candidate_batch) {
            if expired(args, started) {
                return Ok(None);
            }
            let end = (start + candidate_batch).min(args.candidates);
            let mut members = Vec::with_capacity(end - start);
            let mut parent_slots = Vec::with_capacity(end - start);
            let mut victims = Vec::with_capacity(end - start);
            let mut aliases = Vec::with_capacity(end - start);
            for index in start..end {
                let stream = ((generation as u64) << 32) | index as u64;
                let parent = stream_rng(args.seed ^ PARENT, stream).gen_range(0..args.residents);
                let victim = stream_rng(args.seed ^ VICTIM, stream).gen_range(0..args.residents);
                let mut member = parents[parent].clone();
                member.mutate(
                    &mut stream_rng(args.seed ^ MUTATION, stream),
                    args.max_nodes(),
                    args.mutation_events,
                    args.length_p,
                );
                let alias = member
                    .same_computation(&parents[parent], args.evolved_authority())
                    .then_some(parent);
                innovation.exact_genotype_parent_copies += u64::from(member == parents[parent]);
                innovation.proven_computation_aliases += u64::from(alias.is_some());
                innovation.novel_inference_candidates += u64::from(alias.is_none());
                members.push(member);
                parent_slots.push(parent);
                victims.push(victim);
                aliases.push(alias);
            }
            innovation.proposed += members.len() as u64;
            counters.generated_candidates += members.len() as u64;
            let predictions = predict_aliases(
                engine,
                &members,
                &aliases,
                &frozen_proposal,
                proposal_bytes,
                args,
                &mut counters.proposal,
                &mut innovation,
            )?;
            if expired(args, started) {
                return Ok(None);
            }
            let scores = gains(
                engine,
                &proposal,
                &predictions,
                &victims,
                &mut counters.proposal,
            )?;
            let hashes = fingerprints(engine, &predictions, &mut counters.proposal)?;
            let rows: Vec<usize> = (0..members.len()).collect();
            let parent_equal = equal_rows(
                engine,
                &predictions,
                &frozen_proposal,
                &rows,
                &parent_slots,
                &mut counters.proposal,
            )?;
            let victim_equal = equal_rows(
                engine,
                &predictions,
                &frozen_proposal,
                &rows,
                &victims,
                &mut counters.proposal,
            )?;
            innovation.proposal_equal_parent += parent_equal.iter().filter(|&&x| x).count() as u64;
            innovation.proposal_equal_victim += victim_equal.iter().filter(|&&x| x).count() as u64;
            for (row, member) in members.into_iter().enumerate() {
                let victim = victims[row];
                if args.neutral_replacement && victim_equal[row] && member != parents[victim] {
                    innovation.neutral_reservoir_proposals += 1;
                    let rank = priority(args, generation, NEUTRAL_POOL, start + row);
                    if neutral_reservoirs[victim]
                        .as_ref()
                        .is_none_or(|(old, _)| rank < *old)
                    {
                        let mut reserved = candidate(
                            args,
                            generation,
                            0,
                            member.clone(),
                            start + row,
                            parent_slots[row],
                            victim,
                            scores[row],
                            hashes[row],
                            aliases[row],
                        );
                        reserved.neutral_only = true;
                        reserved.proposal_trace = Some(cached_gather(
                            engine,
                            &predictions,
                            &[row],
                            &mut counters.proposal,
                        )?);
                        neutral_reservoirs[victim] = Some((rank, reserved));
                    }
                }
                let candidate = candidate(
                    args,
                    generation,
                    0,
                    member,
                    start + row,
                    parent_slots[row],
                    victims[row],
                    scores[row],
                    hashes[row],
                    aliases[row],
                );
                retain(
                    engine,
                    candidate,
                    &predictions,
                    row,
                    &mut shortlists[victims[row]],
                    args,
                    &mut counters.proposal,
                    &mut innovation,
                )?;
            }
        }
        for (slot, reservoir) in neutral_reservoirs.into_iter().enumerate() {
            if let Some((_, candidate)) = reservoir {
                if !shortlists[slot]
                    .iter()
                    .any(|old| old.index == candidate.index)
                {
                    shortlists[slot].push(candidate);
                    innovation.neutral_reservoir_retained += 1;
                }
            }
        }
        let Some(phase_events) = select_phase(
            engine,
            snapshot,
            "innovation",
            0,
            &parents,
            &parent_lineage,
            shortlists,
            &frozen_proposal,
            &frozen_confirmation,
            &confirmation_bytes,
            &mut proposal,
            &mut confirmation,
            &mut population,
            &mut lineage,
            started,
            &mut counters.proposal,
            &mut counters.confirmation,
            &mut innovation,
        )?
        else {
            return Ok(None);
        };
        events.extend(phase_events);
        if expired(args, started) {
            return Ok(None);
        }
        let confirmation_after_bpb = loss(engine, &confirmation, &mut counters.confirmation)?;
        let births =
            rebalancing.positive_births + innovation.positive_births + innovation.neutral_births;
        Ok(Some(Generation {
            population,
            lineage,
            events,
            proposal_window,
            confirmation_windows,
            proposal_bpb,
            confirmation_before_bpb,
            confirmation_after_bpb,
            rebalanced_confirmation_bpb,
            mutation_parent_population_sha256,
            rebalancing,
            innovation,
            births,
        }))
    }

    fn resources(population: &[Member], args: &RunArgs) -> serde_json::Value {
        let nodes: usize = population.iter().map(Member::node_count).sum();
        let trace = args.trace_bytes();
        let lives = args.confirmation_lives as u64;
        let residents = args.residents as u64;
        let weighted = args.evolved_authority();
        let batch = args
            .effective_candidate_batch()
            .expect("validated memory budget");
        let evaluation_lives = args
            .evaluation_chunk_bytes()
            .expect("validated memory budget")
            / args.window_bytes;
        serde_json::json!({
            "authority_mode": args.authority,
            "resident_graphs": population.len(), "resident_total_nodes": nodes,
            "resident_semantic_bytes": population.iter().map(Member::memory_bytes).sum::<usize>(),
            "resident_inherited_bytes": population.len() * (40 + LOOKAHEAD_BYTES * BYTE_VALUES * 16) + nodes * 50,
            "authority_allele_bytes": population.len() * 8,
            "categorical_logits_per_resident": LOOKAHEAD_BYTES * BYTE_VALUES,
            "authority_readouts_per_forecast": usize::from(weighted),
            "resident_double_buffered_node_state_bytes": nodes * 8,
            "resident_frozen_forecast_bytes": population.len() * LOOKAHEAD_BYTES * (BYTE_VALUES + 1) * 4,
            "inference_node_updates_per_revealed_input_bit": nodes,
            "inference_node_updates_per_byte": nodes * 8,
            "resident_trace_bytes_per_full_life": residents * trace,
            "mixture_sum_bytes_per_full_life": args.window_bytes as u64 * 16,
            "mixture_leave_one_out_bytes_per_full_life": if weighted { residents * args.window_bytes as u64 * 16 } else { 0 },
            "gpu_memory_budget_bytes": args.gpu_memory_bytes,
            "generation_fixed_allocation_estimate_bytes": args.generation_fixed_bytes(),
            "configured_candidate_batch": args.candidate_batch,
            "effective_candidate_batch": batch,
            "proposal_batch_trace_bytes": batch as u64 * trace,
            "retained_proposal_trace_bytes_upper_bound": residents * (args.shortlist as u64 + u64::from(args.neutral_replacement)) * trace,
            "per_victim_confirmation_trace_bytes_upper_bound": (args.shortlist as u64 + u64::from(args.neutral_replacement)) * trace * lives,
            "resident_proposal_and_confirmation_trace_bytes": residents * trace * (1 + lives),
            "retained_shortlist_genomes_upper_bound": args.residents * (args.shortlist + usize::from(args.neutral_replacement)),
            "neutral_reservoir_slots_upper_bound": if args.neutral_replacement { args.residents } else { 0 },
            "development_lives_per_chunk": evaluation_lives,
            "development_resident_trace_bytes_upper_bound": residents * evaluation_lives as u64 * trace,
            "memory_accounting": "categorical f32 traces contain 256 probabilities and one authority per byte; individual buffer sizes above are not a peak sum; batch planning includes coexisting caches, alias copies and conservative staging, and reserves 1/16 of the configured GPU budget for context/allocator overhead; corpus and host genomes are additional host memory"
        })
    }

    fn tensorboard(tb: &mut TbLogger, row: &serde_json::Value) -> Result<()> {
        let Some(step) = row["generation"].as_i64() else {
            return Ok(());
        };
        if row["kind"] == "stop" {
            return Ok(());
        }
        for (field, tag) in [
            ("collective_development_bpb", "collective/development_bpb"),
            (
                "champion_development_bpb",
                "collective/champion_development_bpb",
            ),
            ("proposal_collective_bpb", "collective/proposal_bpb"),
            (
                "confirmation_collective_before_bpb",
                "collective/confirmation_before_bpb",
            ),
            (
                "confirmation_collective_after_bpb",
                "collective/confirmation_after_bpb",
            ),
            (
                "confirmed_collective_gain_bpb",
                "collective/confirmation_gain_bpb",
            ),
            ("accepted_births", "collective/accepted_births"),
            (
                "rebalanced_confirmation_bpb",
                "collective/rebalanced_confirmation_bpb",
            ),
            ("rebalancing_births", "selection/rebalancing_births"),
            ("innovation_births", "selection/innovation_births"),
            ("neutral_births", "selection/neutral_births"),
        ] {
            if let Some(value) = row[field].as_f64() {
                tb.add_scalar(tag, value, step)?;
            }
        }
        if let Some(resources) = row["resources"].as_object() {
            for (name, value) in resources {
                if let Some(value) = value.as_f64() {
                    tb.add_scalar(&format!("resources/{name}"), value, step)?;
                }
            }
        }
        for section in ["rebalancing", "innovation", "counters"] {
            if let Some(values) = row[section].as_object() {
                for (name, value) in values {
                    if let Some(number) = value.as_f64() {
                        tb.add_scalar(&format!("{section}/{name}"), number, step)?;
                    } else if let Some(work) = value.as_object() {
                        for (unit, amount) in work {
                            if let Some(number) = amount.as_f64() {
                                tb.add_scalar(&format!("{section}/{name}/{unit}"), number, step)?;
                            }
                        }
                    }
                }
            }
        }
        tb.flush()?;
        Ok(())
    }

    fn metric(file: &mut File, tb: &mut TbLogger, row: &serde_json::Value) -> Result<()> {
        json_line(file, row)?;
        tensorboard(tb, row)
    }

    fn restore_tensorboard(run_dir: &Path) -> Result<TbLogger> {
        let directory = run_dir.join("tb");
        // TensorBoard is a derived view, not a second commit protocol. Rebuild
        // from the repaired journal, removing any uncommitted future steps.
        if directory.exists() {
            fs::remove_dir_all(&directory)?;
        }
        let mut tb = TbLogger::create(&directory)?;
        for line in BufReader::new(File::open(run_dir.join("metrics.jsonl"))?).lines() {
            tensorboard(&mut tb, &serde_json::from_str(&line?)?)?;
        }
        Ok(tb)
    }

    fn journal(path: &Path, committed: u64, resuming: bool) -> Result<File> {
        let file = if resuming {
            OpenOptions::new()
                .read(true)
                .append(true)
                .open(path)
                .with_context(|| format!("opening committed journal {}", path.display()))?
        } else {
            OpenOptions::new()
                .read(true)
                .append(true)
                .create_new(true)
                .open(path)?
        };
        ensure!(
            file.metadata()?.len() >= committed,
            "journal shorter than committed checkpoint: {}",
            path.display()
        );
        file.set_len(committed)?;
        file.sync_all()?;
        Ok(file)
    }

    // Journals become durable first. latest.json is the commit marker; after an
    // interrupted append, resume truncates both journals to these exact lengths.
    fn checkpoint(state: &mut Recovery, metrics: &File, ancestry: &File) -> Result<()> {
        metrics.sync_all()?;
        ancestry.sync_all()?;
        state.metrics_len = metrics.metadata()?.len();
        state.ancestry_len = ancestry.metadata()?.len();
        atomic_json(&state.snapshot.args.run_dir.join("latest.json"), state)?;
        if let Some(champion) = &state.champion {
            atomic_json(&state.snapshot.args.run_dir.join("champion.json"), champion)?;
        }
        Ok(())
    }

    fn select_champion(state: &mut Recovery, score: f64) {
        state.snapshot.development_bpb = Some(score);
        state.counters.development_evaluations += 1;
        if state
            .champion
            .as_ref()
            .is_none_or(|old| score < old.development_bpb.expect("scored champion"))
        {
            state.champion = Some(state.snapshot.clone());
            state.development_without_improvement = 0;
        } else {
            state.development_without_improvement += 1;
        }
    }

    fn drive(
        state: &mut Recovery,
        engine: &mut Engine,
        train: &[u8],
        development: &[u8],
        started: Instant,
        metrics: &mut File,
        ancestry: &mut File,
        tb: &mut TbLogger,
        journal_dirty: &mut bool,
    ) -> Result<()> {
        let mut last_checkpoint = Instant::now();
        let elapsed_before = state.counters.elapsed_seconds;
        if state.champion.is_none() {
            let Some(score) = score_file(
                engine,
                &state.snapshot.population,
                development,
                &state.snapshot.args,
                Some(started),
                &mut state.counters.development,
            )?
            else {
                state.stop_reason = Some("time_limit_during_initial_development".to_owned());
                return Ok(());
            };
            select_champion(state, score);
            state.counters.elapsed_seconds = elapsed_before + started.elapsed().as_secs_f64();
            *journal_dirty = true;
            metric(
                metrics,
                tb,
                &serde_json::json!({ "kind": "initial", "generation": 0, "collective_development_bpb": score, "resources": resources(&state.snapshot.population, &state.snapshot.args), "counters": state.counters }),
            )?;
            *journal_dirty = false;
            atomic_json(
                &state.snapshot.args.run_dir.join("initial.json"),
                &state.snapshot,
            )?;
            checkpoint(state, metrics, ancestry)?;
        }
        while state.snapshot.generation < state.snapshot.args.generations {
            if state.snapshot.args.patience > 0
                && state.development_without_improvement >= state.snapshot.args.patience
            {
                state.stop_reason = Some("development_patience".to_owned());
                return Ok(());
            }
            if expired(&state.snapshot.args, started) {
                state.stop_reason = Some("time_limit_between_generations".to_owned());
                return Ok(());
            }
            let generation_started = Instant::now();
            let Some(next) =
                generation(engine, &state.snapshot, train, started, &mut state.counters)?
            else {
                state.counters.interrupted_generations += 1;
                state.stop_reason = Some("time_limit_uncommitted_generation_discarded".to_owned());
                return Ok(());
            };
            let completed = state.snapshot.generation + 1;
            let needs_development = completed % state.snapshot.args.development_every == 0;
            let development_bpb = if needs_development {
                let Some(score) = score_file(
                    engine,
                    &next.population,
                    development,
                    &state.snapshot.args,
                    Some(started),
                    &mut state.counters.development,
                )?
                else {
                    state.counters.interrupted_generations += 1;
                    state.stop_reason =
                        Some("time_limit_uncommitted_development_discarded".to_owned());
                    return Ok(());
                };
                Some(score)
            } else {
                None
            };
            // No checkpoint ever observes the tentative replacement population.
            // All confirmation and required development stages have finished.
            let hash = population_hash(&next.population)?;
            *journal_dirty = true;
            for event in &next.events {
                json_line(ancestry, event)?;
            }
            state.snapshot.population = next.population;
            state.snapshot.lineage = next.lineage;
            state.snapshot.population_sha256 = hash;
            state.snapshot.generation = completed;
            state.snapshot.development_bpb = None;
            state.counters.accepted_births += next.births;
            state.counters.rebalancing_births += next.rebalancing.positive_births;
            state.counters.innovation_births += next.innovation.positive_births;
            state.counters.neutral_births += next.innovation.neutral_births;
            state.counters.completed_generations += 1;
            if let Some(score) = development_bpb {
                select_champion(state, score);
            }
            state.counters.elapsed_seconds = elapsed_before + started.elapsed().as_secs_f64();
            metric(
                metrics,
                tb,
                &serde_json::json!({
                    "kind": "generation", "generation": completed,
                    "proposal_window_byte_offset": next.proposal_window * state.snapshot.args.window_bytes,
                    "confirmation_window_byte_offsets": next.confirmation_windows.iter().map(|w| w * state.snapshot.args.window_bytes).collect::<Vec<_>>(),
                    "confirmation_lives": state.snapshot.args.confirmation_lives,
                    "authority": state.snapshot.args.authority,
                    "window_bytes": state.snapshot.args.window_bytes,
                    "proposal_collective_bpb": next.proposal_bpb,
                    "confirmation_collective_before_bpb": next.confirmation_before_bpb,
                    "confirmation_collective_after_bpb": next.confirmation_after_bpb,
                    "confirmed_collective_gain_bpb": next.confirmation_before_bpb - next.confirmation_after_bpb,
                    "rebalanced_confirmation_bpb": next.rebalanced_confirmation_bpb,
                    "mutation_parent_population_sha256": next.mutation_parent_population_sha256,
                    "mutation_parentage": "frozen post-rebalancing population; uniform independent parent and victim; no innovation newborn cascade",
                    "rebalancing": next.rebalancing, "innovation": next.innovation,
                    "rebalancing_births": next.rebalancing.positive_births,
                    "innovation_births": next.innovation.positive_births,
                    "neutral_births": next.innovation.neutral_births,
                    "collective_development_bpb": development_bpb,
                    "champion_development_bpb": state.champion.as_ref().and_then(|s| s.development_bpb),
                    "accepted_births": next.births, "generation_seconds": generation_started.elapsed().as_secs_f64(),
                    "resources": resources(&state.snapshot.population, &state.snapshot.args), "counters": state.counters,
                    "population_sha256": state.snapshot.population_sha256,
                }),
            )?;
            *journal_dirty = false;
            println!("collective generation={completed} births={} confirmation_bpb={:.9} development_bpb={development_bpb:?}", next.births, next.confirmation_after_bpb);
            if last_checkpoint.elapsed().as_secs() >= state.snapshot.args.checkpoint_seconds {
                checkpoint(state, metrics, ancestry)?;
                last_checkpoint = Instant::now();
            }
        }
        state.stop_reason = Some("generation_limit".to_owned());
        Ok(())
    }

    fn evolve(
        mut state: Recovery,
        mut engine: Engine,
        train: Vec<u8>,
        development: Vec<u8>,
        started: Instant,
        resuming: bool,
    ) -> Result<()> {
        let mut metrics = journal(
            &state.snapshot.args.run_dir.join("metrics.jsonl"),
            state.metrics_len,
            resuming,
        )?;
        let mut ancestry = journal(
            &state.snapshot.args.run_dir.join("ancestry.jsonl"),
            state.ancestry_len,
            resuming,
        )?;
        let mut tb = restore_tensorboard(&state.snapshot.args.run_dir)?;
        // latest.json is authoritative; a crash can precede this derived export.
        if let Some(champion) = &state.champion {
            atomic_json(&state.snapshot.args.run_dir.join("champion.json"), champion)?;
        }
        if state.snapshot.generation >= state.snapshot.args.generations {
            return Ok(());
        }
        state.stop_reason = None;
        let mut journal_dirty = false;
        let elapsed_before = state.counters.elapsed_seconds;
        let result = drive(
            &mut state,
            &mut engine,
            &train,
            &development,
            started,
            &mut metrics,
            &mut ancestry,
            &mut tb,
            &mut journal_dirty,
        );
        state.counters.elapsed_seconds = elapsed_before + started.elapsed().as_secs_f64();
        if let Err(error) = &result {
            state.stop_reason = Some(format!("error: {error:#}"));
        }
        // GPU/stage errors leave the previous complete in-memory population
        // intact and can checkpoint its work counters and error cause. A failed
        // journal transaction instead leaves the previous disk commit intact.
        if result.is_ok() || !journal_dirty {
            json_line(
                &mut metrics,
                &serde_json::json!({ "kind": "stop", "generation": state.snapshot.generation, "reason": state.stop_reason, "counters": state.counters }),
            )?;
            checkpoint(&mut state, &metrics, &ancestry)?;
            println!(
                "collective stopped generation={} reason={} checkpoint={}",
                state.snapshot.generation,
                state.stop_reason.as_deref().unwrap_or("unknown"),
                state.snapshot.args.run_dir.join("latest.json").display()
            );
        }
        result
    }

    pub(super) fn run(mut args: RunArgs) -> Result<()> {
        let started = Instant::now();
        args.validate()?;
        let (train_bytes, development_bytes, train, development) = load_inputs(&args)?;
        let engine = Engine::new().context("collective requires working CUDA; no CPU fallback")?;
        args.train = train.path.clone();
        args.development = development.path.clone();
        if let Some(parent) = args.run_dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        fs::create_dir(&args.run_dir).with_context(|| {
            format!(
                "creating fresh collective run {}; use collective-resume for existing runs",
                args.run_dir.display()
            )
        })?;
        args.run_dir = args.run_dir.canonicalize()?;
        let _lock = lock_run(&args.run_dir)?;
        let population: Vec<Member> = (0..args.residents)
            .map(|slot| {
                Member::random(
                    &mut stream_rng(args.seed ^ INITIAL, slot as u64),
                    &mut stream_rng(args.seed ^ AUTHORITY_INITIAL, slot as u64),
                    args.graph_initial_nodes,
                )
            })
            .collect();
        let snapshot = Snapshot {
            schema: SCHEMA,
            population_sha256: population_hash(&population)?,
            population,
            lineage: (0..args.residents)
                .map(|slot| Lineage {
                    id: slot as u64,
                    founder: slot,
                    parent: None,
                    born_generation: 0,
                })
                .collect(),
            args,
            train,
            development,
            generation: 0,
            development_bpb: None,
            provenance: provenance(),
        };
        let state = Recovery {
            snapshot,
            champion: None,
            counters: Counters::default(),
            metrics_len: 0,
            ancestry_len: 0,
            development_without_improvement: 0,
            stop_reason: None,
        };
        atomic_json(
            &state.snapshot.args.run_dir.join("manifest.json"),
            &serde_json::json!({
                "schema": SCHEMA, "args": state.snapshot.args, "train": state.snapshot.train,
                "development": state.snapshot.development, "provenance": state.snapshot.provenance,
                "initial_population_sha256": state.snapshot.population_sha256,
                "initialization": "K corpus-blind random graphs, random sources and near-uniform real-valued categorical logits; authority alleles on an isolated RNG stream, identical across modes; no planted seeds or fitted priors",
                "lookahead_bytes": LOOKAHEAD_BYTES,
                "prediction_timing": "commit four 256-way distributions and scalar byte authorities from initial graph state before any input; consume d frozen forecasts for a completed UTF-8 codepoint, reveal all d bytes MSB-first with one recurrent tick per bit, preserve 4-d forecasts exactly, append heads 4-d..3 from updated state; invalid/truncated bytes are single-byte units; reset per life; targets never enter dynamics",
                "prediction": "stable f64 categorical softmax mixed with DEFAULT_EPS total uniform mass before f32 storage, with no independent probability clamps; uniform a=1 or evolved authority a in [0,1]; sum(a*P(byte))/sum(a); all-abstain uniform 1/256; loss=-log2(P(actual byte)); no learned router",
                "replacement_gain": "exact current weighted numerator AND denominator replacement gain; stable f64 reductions; proposal ranks/screens; strictly positive aggregate confirmation credit alone decides positive births",
                "proposal": "cached frozen-donor rebalancing first, then freeze rebalanced parents; independently uniform mutation parent and victim; no innovation newborn parent cascade",
                "confirmation": "confirmation-lives disjoint aligned training lives, all distinct from proposal; reset per life; randomized phase-specific victim order; refresh both proposal and confirmation gains sequentially",
                "shortlist": "when diverse-shortlists enabled, top distinct proposal-life behaviors: exact effective authority and every active categorical probability; private values at zero authority are irrelevant; device hashes locate matches, computation proofs or exact device comparison confirm equality; independent randomized group ties and latent representatives; one-life equality is not universal identity",
                "equivalence_measurement": "equality includes every byte authority and all 256 active probabilities, not just realized-target likelihood; private values at zero authority are irrelevant; hashes only shortlist; all proposal rows compared with frozen parent and victim; shortlist_equivalence_matches counts retained-group matches only; shortlist_proven_equivalence_matches counts computation proofs; confirmation_equivalent_shortlist compares current victims on every confirmation byte; observed_parent_prediction_copy_births is observational rather than universal identity",
                "neutral": "innovation only when enabled; independent randomized proposal-exact/genotype-distinct reservoir per victim in addition to the positive shortlist; reservoir-only rows cannot compete for positive births; absent a positive shortlisted replacement, uniformly choose retained genotype-distinct rows exactly equal in active categorical probabilities and authorities on proposal and every confirmation byte, then flip an independent fair coin; no equal-average-loss or tolerance acceptance",
                "selection": "only collective bpb; no standalone score, diversity reward, synthetic training, or fixed gain threshold",
                "development": "full explicit file, reset per life including short tail, byte weighted; selects whole saved champion only",
                "test": "never opened during evolution; collective-eval --fresh-test explicitly opts in and rejects training/development identities",
                "recovery": "latest.json is commit marker; journal byte lengths are authoritative; incomplete generations discarded and deterministic namespaces replayed",
                "work_units": "graph_bytes, cached_row_bytes, fingerprint_row_bytes, equality_row_bytes and gain_row_bytes count organism/operation-row corpus bytes, not physical storage or unique corpus bytes; each categorical trace sample stores 256 f32 probabilities plus one f32 authority (1028 bytes); fingerprints/equality inspect all categories; graph_lives counts actual inference, aliases count avoided inference; node_updates counts actual nodes x revealed input bits, omitting trailing feedback that cannot affect in-life predictions; forecast_distributions counts in-life committed byte distributions only; proposal/confirmation are innovation work, resident and rebalancing counters are separate",
                "resources": resources(&state.snapshot.population, &state.snapshot.args),
            }),
        )?;
        atomic_json(
            &state.snapshot.args.run_dir.join("initial.json"),
            &state.snapshot,
        )?;
        // Publish latest only after both empty journals exist durably.
        File::create(state.snapshot.args.run_dir.join("metrics.jsonl"))?.sync_all()?;
        File::create(state.snapshot.args.run_dir.join("ancestry.jsonl"))?.sync_all()?;
        atomic_json(&state.snapshot.args.run_dir.join("latest.json"), &state)?;
        evolve(state, engine, train_bytes, development_bytes, started, true)
    }

    pub(super) fn resume(run_dir: &Path, additional_generations: Option<usize>) -> Result<()> {
        let started = Instant::now();
        let _lock = lock_run(run_dir)?;
        let mut state: Recovery = read_checkpoint(&run_dir.join("latest.json"))?;
        validate_snapshot(&state.snapshot)?;
        if let Some(champion) = &state.champion {
            validate_snapshot(champion)?;
        }
        state.snapshot.args.run_dir = run_dir.canonicalize()?;
        if let Some(additional) = additional_generations {
            ensure!(additional > 0, "additional-generations must be positive");
            state.snapshot.args.generations = state
                .snapshot
                .args
                .generations
                .checked_add(additional)
                .context("generation horizon overflow")?;
            state.snapshot.args.validate()?;
        }
        if let Some(champion) = &mut state.champion {
            champion.args.run_dir = state.snapshot.args.run_dir.clone();
        }
        let (train, development, t, d) = load_inputs(&state.snapshot.args)?;
        ensure!(
            t.sha256 == state.snapshot.train.sha256
                && d.sha256 == state.snapshot.development.sha256
                && t.bytes == state.snapshot.train.bytes
                && d.bytes == state.snapshot.development.bytes,
            "data changed since collective checkpoint"
        );
        let engine = Engine::new().context("collective requires working CUDA; no CPU fallback")?;
        evolve(state, engine, train, development, started, true)
    }

    pub(super) fn evaluate(checkpoint_path: &Path, data: &Path, fresh_test: bool) -> Result<()> {
        let snapshot: Snapshot = read_checkpoint(checkpoint_path)?;
        validate_snapshot(&snapshot)?;
        let bytes = load_source(data)?;
        let source = identity(data, &bytes)?;
        if fresh_test {
            ensure!(
                source.path != snapshot.train.path
                    && source.path != snapshot.development.path
                    && source.sha256 != snapshot.train.sha256
                    && source.sha256 != snapshot.development.sha256,
                "fresh test must differ from both training and development paths and hashes"
            );
        } else {
            ensure!(
                source.sha256 == snapshot.development.sha256
                    && source.bytes == snapshot.development.bytes,
                "without --fresh-test only the frozen development file may be replayed"
            );
        }
        let mut engine =
            Engine::new().context("collective requires working CUDA; no CPU fallback")?;
        let mut work = Work::default();
        let residents = snapshot.args.residents;
        let mut standalone = vec![0.0; residents];
        let mut mean_authority = vec![0.0; residents];
        let mut active_bytes = vec![0_u64; residents];
        let mut all_abstain_bytes = 0_u64;
        let mut weighted_collective = 0.0;
        let pairs = residents
            .checked_mul(residents)
            .context("copy diagnostics size overflow")?;
        let mut all_copy_gains = vec![0.0; pairs];
        for chunk in bytes.chunks(snapshot.args.evaluation_chunk_bytes()?) {
            let predictions = predict(
                &mut engine,
                &snapshot.population,
                chunk,
                snapshot.args.window_bytes,
                snapshot.args.evolved_authority(),
                &mut work,
            )?;
            let started = Instant::now();
            let individual = engine.individual_losses(&predictions)?;
            work.evaluator_seconds += started.elapsed().as_secs_f64();
            work.individual_loss_row_bytes += residents as u64 * chunk.len() as u64;
            ensure!(
                individual.len() == residents && individual.iter().all(|x| x.is_finite()),
                "invalid individual losses"
            );
            for (total, score) in standalone.iter_mut().zip(individual) {
                *total += score * chunk.len() as f64;
            }
            // Download only for reporting summaries, never for inference,
            // population mixing, equality decisions, or replacement scoring.
            let started = Instant::now();
            let authorities = engine.download_authorities(&predictions)?;
            work.evaluator_seconds += started.elapsed().as_secs_f64();
            let samples = chunk.len();
            ensure!(
                authorities.len() == residents * samples,
                "invalid authority trace dimensions"
            );
            let mut abstain = vec![true; samples];
            for (slot, trace) in authorities.chunks_exact(samples).enumerate() {
                for (byte, &authority) in trace.iter().enumerate() {
                    ensure!(
                        authority.is_finite() && (0.0..=1.0).contains(&authority),
                        "invalid authority trace"
                    );
                    mean_authority[slot] += authority as f64;
                    active_bytes[slot] += u64::from(authority > 0.0);
                    abstain[byte] &= authority == 0.0;
                }
            }
            all_abstain_bytes += abstain.into_iter().filter(|&x| x).count() as u64;
            drop(authorities);
            let mixture = mixture(&mut engine, predictions, &mut work)?;
            let cached = cached_snapshot(&mut engine, &mixture, &mut work)?;
            weighted_collective += loss(&mut engine, &mixture, &mut work)? * chunk.len() as f64;
            for start in (0..pairs).step_by(snapshot.args.candidate_batch) {
                let end = (start + snapshot.args.candidate_batch).min(pairs);
                let donors: Vec<usize> = (start..end).map(|i| i % residents).collect();
                let victims: Vec<usize> = (start..end).map(|i| i / residents).collect();
                let scores =
                    gains_for(&mut engine, &mixture, &cached, &donors, &victims, &mut work)?;
                for (total, score) in all_copy_gains[start..end].iter_mut().zip(scores) {
                    *total += score * chunk.len() as f64;
                }
            }
        }
        for score in &mut standalone {
            *score /= bytes.len() as f64;
        }
        for gain in &mut all_copy_gains {
            *gain /= bytes.len() as f64;
        }
        let total_bytes = bytes.len() as f64;
        for authority in &mut mean_authority {
            *authority /= total_bytes;
        }
        let authority_coverage: Vec<f64> = active_bytes
            .iter()
            .map(|&n| n as f64 / total_bytes)
            .collect();
        let bpb = weighted_collective / bytes.len() as f64;
        let best = (0..residents)
            .min_by(|&a, &b| standalone[a].total_cmp(&standalone[b]).then(a.cmp(&b)))
            .context("empty population")?;
        let copy_gains: Vec<f64> = (0..residents)
            .map(|victim| all_copy_gains[victim * residents + best])
            .collect();
        let best_copy_donors: Vec<usize> = (0..residents)
            .map(|victim| {
                (0..residents)
                    .max_by(|&a, &b| {
                        all_copy_gains[victim * residents + a]
                            .total_cmp(&all_copy_gains[victim * residents + b])
                            .then(b.cmp(&a))
                    })
                    .expect("nonempty residents")
            })
            .collect();
        let best_copy_gains: Vec<f64> = best_copy_donors
            .iter()
            .enumerate()
            .map(|(victim, &donor)| all_copy_gains[victim * residents + donor])
            .collect();
        let complementarity_slots: Vec<usize> = (0..residents)
            .filter(|&slot| standalone[slot] > standalone[best] && copy_gains[slot] < 0.0)
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "checkpoint": checkpoint_path.canonicalize()?, "generation": snapshot.generation,
                "checkpoint_schema": snapshot.schema, "lookahead_bytes": LOOKAHEAD_BYTES,
                "population_sha256": snapshot.population_sha256, "source": source,
                "split": if fresh_test { "fresh_test" } else { "frozen_development" },
                "collective_bpb": bpb, "resources": resources(&snapshot.population, &snapshot.args),
                "authority": snapshot.args.authority,
                "resident_mean_effective_authority": mean_authority,
                "resident_positive_authority_byte_fraction": authority_coverage,
                "all_abstain_byte_fraction": all_abstain_bytes as f64 / total_bytes,
                "resident_standalone_bpb": standalone, "best_standalone_slot": best,
                "replace_each_slot_with_best_standalone_gain_bpb": copy_gains,
                "best_copy_donor_per_victim": best_copy_donors,
                "best_copy_gain_bpb_per_victim": best_copy_gains,
                "copy_semantics": "copy the complete donor member, including probability and authority readouts; gains evaluated on CUDA against the unchanged saved collective",
                "complementarity_witness_slots": complementarity_slots,
                "complementarity_interpretation": "a worse standalone resident whose replacement by the best standalone graph has negative collective gain contributes complementary probabilities on this file; these diagnostics never select training replacements",
                "work": work, "provenance": snapshot.provenance,
                "read_only": true, "updates": 0,
            }))?
        );
        Ok(())
    }
}
