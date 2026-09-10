//! Fixed-slot, equal-probability graph collectives. Development selects a saved
//! population, never a parent or a replacement. Only CUDA performs inference.

use std::path::{Path, PathBuf};

use anyhow::Result;
use clap::Args;
use serde::{Deserialize, Serialize};

pub const RESIDENTS: usize = 64;
#[cfg(feature = "cuda")]
const SCHEMA: u32 = 1;

#[derive(Args, Clone, Debug, Serialize, Deserialize)]
pub struct RunArgs {
    /// Explicit raw UTF-8 training file (at least two complete lives).
    #[arg(long)]
    pub train: PathBuf,
    /// Distinct raw UTF-8 development file; never used for replacement.
    #[arg(long)]
    pub development: PathBuf,
    /// Must not already exist. Use collective-resume for an existing run.
    #[arg(long)]
    pub run_dir: PathBuf,
    /// Fixed equal-weight resident capacity K, independent of proposal count.
    #[arg(long, default_value_t = RESIDENTS)]
    pub residents: usize,
    #[arg(long, default_value_t = 16384)]
    pub candidates: usize,
    /// Maximum proposal genomes/traces staged at once.
    #[arg(long, default_value_t = 2048)]
    pub candidate_batch: usize,
    /// Best proposal-window replacements retained per victim slot.
    #[arg(long, default_value_t = 4)]
    pub shortlist: usize,
    #[arg(long, default_value_t = 8192)]
    pub window_bytes: usize,
    #[arg(long, default_value_t = 32)]
    pub graph_initial_nodes: usize,
    /// Maximum node updates per organism per bit, not a population-wide budget.
    #[arg(long, default_value_t = 128)]
    pub work_per_bit: usize,
    /// Per-organism semantic germline plus double-buffered life-state bytes.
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
    use crate::emergence::graph::{self, Graph};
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

    impl RunArgs {
        fn max_nodes(&self) -> usize {
            self.work_per_bit
                .min(graph::max_nodes_for_memory(self.memory_bytes))
        }

        fn evaluation_chunk_bytes(&self) -> Result<usize> {
            self.window_bytes
                .checked_mul((self.candidate_batch / self.residents).max(1))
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
            let retained = self
                .residents
                .checked_mul(self.shortlist)
                .context("shortlist capacity overflow")?;
            let rows = self.candidate_batch.max(retained).max(self.residents);
            ensure!(
                rows.checked_mul(self.window_bytes)
                    .and_then(|n| n.checked_mul(8 * 4))
                    .is_some(),
                "prediction allocation size overflow"
            );
            self.evaluation_chunk_bytes()?;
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
        population: Vec<Graph>,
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
            backend: "cuda; f32 graph probabilities, f64 clipped-probability sums/log1p reductions"
                .to_owned(),
            epsilon_bits: (crate::config::DEFAULT_EPS as f64).to_bits(),
        }
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    struct Work {
        prediction_calls: u64,
        graph_lives: u64,
        graph_bytes: u64,
        node_updates: u64,
        gain_calls: u64,
        gain_rows: u64,
        gain_row_bytes: u64,
        mixture_build_bytes: u64,
        loss_bytes: u64,
        individual_loss_row_bytes: u64,
        replacement_bytes: u64,
        evaluator_seconds: f64,
    }

    #[derive(Clone, Debug, Default, Serialize, Deserialize)]
    struct Counters {
        proposal: Work,
        confirmation: Work,
        development: Work,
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

    fn population_hash(population: &[Graph]) -> Result<String> {
        Ok(format!(
            "{:x}",
            Sha256::digest(serde_json::to_vec(population)?)
        ))
    }

    fn validate_snapshot(snapshot: &Snapshot) -> Result<()> {
        ensure!(
            snapshot.schema == SCHEMA,
            "unsupported collective checkpoint schema"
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
        for graph in &snapshot.population {
            graph.validate(snapshot.args.max_nodes())?;
        }
        Ok(())
    }

    fn load_inputs(args: &RunArgs) -> Result<(Vec<u8>, Vec<u8>, SourceIdentity, SourceIdentity)> {
        let train = load_source(&args.train)?;
        let development = load_source(&args.development)?;
        ensure!(
            train.len() / args.window_bytes >= 2,
            "training requires at least two complete, disjoint windows"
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
        graphs: &[Graph],
        bytes: &[u8],
        window: usize,
        work: &mut Work,
    ) -> Result<Predictions> {
        let started = Instant::now();
        let result = engine.predict(graphs, bytes, window);
        work.evaluator_seconds += started.elapsed().as_secs_f64();
        let result = result?;
        work.prediction_calls += 1;
        work.graph_lives += (graphs.len() * bytes.len().div_ceil(window)) as u64;
        work.graph_bytes += graphs.len() as u64 * bytes.len() as u64;
        work.node_updates +=
            graphs.iter().map(|g| g.node_count() as u64).sum::<u64>() * bytes.len() as u64 * 8;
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
    /// byte weight. Trace space is bounded by max(K, candidate_batch) lives.
    fn score_file(
        engine: &mut Engine,
        population: &[Graph],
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
            let predictions = predict(engine, population, chunk, args.window_bytes, work)?;
            let mixture = mixture(engine, predictions, work)?;
            weighted += loss(engine, &mixture, work)? * chunk.len() as f64;
        }
        Ok(Some(weighted / bytes.len() as f64))
    }

    struct Candidate {
        graph: Graph,
        index: usize,
        parent_slot: usize,
        victim_slot: usize,
        proposal_gain: f64,
    }

    #[derive(Serialize)]
    struct CandidateGain {
        proposal_index: usize,
        parent_slot: usize,
        parent_id: u64,
        proposal_gain_bpb: f64,
        confirmation_gain_bpb: f64,
    }

    #[derive(Serialize)]
    struct SlotEvent {
        generation: usize,
        order: usize,
        victim_slot: usize,
        victim_id: u64,
        candidates: Vec<CandidateGain>,
        accepted_proposal: Option<usize>,
        birth: Option<Lineage>,
        accepted_graph_sha256: Option<String>,
    }

    struct Generation {
        population: Vec<Graph>,
        lineage: Vec<Lineage>,
        events: Vec<SlotEvent>,
        proposal_window: usize,
        confirmation_window: usize,
        proposal_bpb: f64,
        confirmation_before_bpb: f64,
        confirmation_after_bpb: f64,
        births: u64,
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
        let mut windows = stream_rng(args.seed ^ WINDOWS, generation as u64);
        let complete_windows = train.len() / args.window_bytes;
        let proposal_window = windows.gen_range(0..complete_windows);
        let other = windows.gen_range(0..complete_windows - 1);
        let confirmation_window = other + usize::from(other >= proposal_window);
        let proposal_start = proposal_window * args.window_bytes;
        let confirmation_start = confirmation_window * args.window_bytes;
        let proposal_bytes = &train[proposal_start..proposal_start + args.window_bytes];
        let confirmation_bytes = &train[confirmation_start..confirmation_start + args.window_bytes];
        if expired(args, started) {
            return Ok(None);
        }
        let predictions = predict(
            engine,
            &snapshot.population,
            proposal_bytes,
            args.window_bytes,
            &mut counters.proposal,
        )?;
        let proposal = mixture(engine, predictions, &mut counters.proposal)?;
        let proposal_bpb = loss(engine, &proposal, &mut counters.proposal)?;
        let mut shortlists: Vec<Vec<Candidate>> = (0..args.residents).map(|_| Vec::new()).collect();
        for start in (0..args.candidates).step_by(args.candidate_batch) {
            if expired(args, started) {
                return Ok(None);
            }
            let end = (start + args.candidate_batch).min(args.candidates);
            let mut graphs = Vec::with_capacity(end - start);
            let mut parents = Vec::with_capacity(end - start);
            let mut victims = Vec::with_capacity(end - start);
            for index in start..end {
                let stream = ((generation as u64) << 32) | index as u64;
                let parent = stream_rng(args.seed ^ PARENT, stream).gen_range(0..args.residents);
                let victim = stream_rng(args.seed ^ VICTIM, stream).gen_range(0..args.residents);
                let mut graph = snapshot.population[parent].clone();
                graph.mutate(
                    &mut stream_rng(args.seed ^ MUTATION, stream),
                    args.max_nodes(),
                    args.mutation_events,
                    args.length_p,
                );
                graphs.push(graph);
                parents.push(parent);
                victims.push(victim);
            }
            counters.generated_candidates += graphs.len() as u64;
            let predictions = predict(
                engine,
                &graphs,
                proposal_bytes,
                args.window_bytes,
                &mut counters.proposal,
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
            for (row, graph) in graphs.into_iter().enumerate() {
                let candidate = Candidate {
                    graph,
                    index: start + row,
                    parent_slot: parents[row],
                    victim_slot: victims[row],
                    proposal_gain: scores[row],
                };
                let shortlist = &mut shortlists[candidate.victim_slot];
                // Stable index tie-breaking is deterministic and never itself
                // causes a birth: confirmation still requires strictly G > 0.
                let position = shortlist.partition_point(|old| {
                    old.proposal_gain > candidate.proposal_gain
                        || (old.proposal_gain == candidate.proposal_gain
                            && old.index < candidate.index)
                });
                if position < args.shortlist {
                    shortlist.insert(position, candidate);
                    if shortlist.len() > args.shortlist {
                        shortlist.pop();
                    }
                }
            }
        }
        drop(proposal);
        if expired(args, started) {
            return Ok(None);
        }
        let predictions = predict(
            engine,
            &snapshot.population,
            confirmation_bytes,
            args.window_bytes,
            &mut counters.confirmation,
        )?;
        let mut confirmation = mixture(engine, predictions, &mut counters.confirmation)?;
        let confirmation_before_bpb = loss(engine, &confirmation, &mut counters.confirmation)?;
        if expired(args, started) {
            return Ok(None);
        }
        // Stage the bounded retained set together: default K*shortlist=256
        // independent graphs, rather than 64 underfilled four-graph launches.
        let retained = shortlists.iter().map(Vec::len).sum();
        let mut graphs = Vec::with_capacity(retained);
        let mut proposals = Vec::with_capacity(retained);
        let mut slot_rows = Vec::with_capacity(args.residents);
        for shortlist in shortlists {
            let start = graphs.len();
            for candidate in shortlist {
                graphs.push(candidate.graph);
                proposals.push((
                    candidate.index,
                    candidate.parent_slot,
                    candidate.proposal_gain,
                ));
            }
            slot_rows.push(start..graphs.len());
        }
        let predictions = predict(
            engine,
            &graphs,
            confirmation_bytes,
            args.window_bytes,
            &mut counters.confirmation,
        )?;
        // Move accepted genomes out by stable row without cloning or shifting
        // the row indices used by the device predictions.
        let mut graphs: Vec<Option<Graph>> = graphs.into_iter().map(Some).collect();
        let mut order: Vec<usize> = (0..args.residents).collect();
        order.shuffle(&mut stream_rng(args.seed ^ ORDER, generation as u64));
        let mut population = snapshot.population.clone();
        let mut lineage = snapshot.lineage.clone();
        let mut events = Vec::new();
        let mut births = 0;
        for (ordinal, slot) in order.into_iter().enumerate() {
            if expired(args, started) {
                return Ok(None);
            }
            let rows: Vec<usize> = slot_rows[slot].clone().collect();
            if rows.is_empty() {
                continue;
            }
            let before = Instant::now();
            let scores =
                engine.gains_for(&confirmation, &predictions, &rows, &vec![slot; rows.len()])?;
            counters.confirmation.evaluator_seconds += before.elapsed().as_secs_f64();
            ensure!(
                scores.len() == rows.len() && scores.iter().all(|x| x.is_finite()),
                "invalid confirmation gains"
            );
            counters.confirmation.gain_calls += 1;
            counters.confirmation.gain_rows += rows.len() as u64;
            counters.confirmation.gain_row_bytes += rows.len() as u64 * args.window_bytes as u64;
            let mut best = None;
            for (index, &score) in scores.iter().enumerate() {
                if score > 0.0
                    && best.is_none_or(|old: usize| {
                        score > scores[old]
                            || (score == scores[old]
                                && proposals[rows[index]].0 < proposals[rows[old]].0)
                    })
                {
                    best = Some(index);
                }
            }
            let mut event = SlotEvent {
                generation: generation + 1,
                order: ordinal,
                victim_slot: slot,
                victim_id: lineage[slot].id,
                candidates: rows
                    .iter()
                    .zip(&scores)
                    .map(|(&row, &gain)| CandidateGain {
                        proposal_index: proposals[row].0,
                        parent_slot: proposals[row].1,
                        parent_id: snapshot.lineage[proposals[row].1].id,
                        proposal_gain_bpb: proposals[row].2,
                        confirmation_gain_bpb: gain,
                    })
                    .collect(),
                accepted_proposal: None,
                birth: None,
                accepted_graph_sha256: None,
            };
            if let Some(best) = best {
                let row = rows[best];
                let (proposal_index, parent_slot, _) = proposals[row];
                let graph = graphs[row]
                    .take()
                    .context("selected shortlist graph missing")?;
                let before = Instant::now();
                engine.replace(&mut confirmation, slot, &predictions, row)?;
                counters.confirmation.evaluator_seconds += before.elapsed().as_secs_f64();
                counters.confirmation.replacement_bytes += args.window_bytes as u64;
                let parent = &snapshot.lineage[parent_slot];
                let birth = Lineage {
                    id: args.residents as u64
                        + generation as u64 * args.candidates as u64
                        + proposal_index as u64,
                    founder: parent.founder,
                    parent: Some(parent.id),
                    born_generation: generation + 1,
                };
                event.accepted_proposal = Some(proposal_index);
                event.birth = Some(birth.clone());
                event.accepted_graph_sha256 = Some(population_hash(std::slice::from_ref(&graph))?);
                lineage[slot] = birth;
                population[slot] = graph;
                births += 1;
            }
            events.push(event);
        }
        if expired(args, started) {
            return Ok(None);
        }
        let confirmation_after_bpb = loss(engine, &confirmation, &mut counters.confirmation)?;
        Ok(Some(Generation {
            population,
            lineage,
            events,
            proposal_window,
            confirmation_window,
            proposal_bpb,
            confirmation_before_bpb,
            confirmation_after_bpb,
            births,
        }))
    }

    fn resources(population: &[Graph], args: &RunArgs) -> serde_json::Value {
        let nodes: usize = population.iter().map(Graph::node_count).sum();
        serde_json::json!({
            "resident_graphs": population.len(), "resident_total_nodes": nodes,
            "resident_semantic_bytes": population.iter().map(Graph::memory_bytes).sum::<usize>(),
            "resident_inherited_bytes": population.len() * 24 + nodes * 50,
            "resident_writable_life_bytes": nodes * 8,
            "inference_node_updates_per_bit": nodes,
            "inference_node_updates_per_byte": nodes * 8,
            "resident_trace_bytes_per_full_life": args.residents * args.window_bytes * 8 * 4,
            "mixture_sum_bytes_per_full_life": args.window_bytes * 8 * 8,
            "proposal_trace_bytes_upper_bound": args.candidate_batch * args.window_bytes * 8 * 4,
            "confirmation_trace_bytes_upper_bound": args.residents * args.shortlist * args.window_bytes * 8 * 4,
            "retained_shortlist_genomes_upper_bound": args.residents * args.shortlist,
            "development_lives_per_chunk": (args.candidate_batch / args.residents).max(1),
            "development_resident_trace_bytes_upper_bound": args.residents * (args.candidate_batch / args.residents).max(1) * args.window_bytes * 8 * 4,
            "memory_accounting": "semantic resident storage and explicit trace/sum buffers; excludes allocator, CUDA context/module, packed staging, temporary reduction buffers and corpus"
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
                    "confirmation_window_byte_offset": next.confirmation_window * state.snapshot.args.window_bytes,
                    "window_bytes": state.snapshot.args.window_bytes,
                    "proposal_collective_bpb": next.proposal_bpb,
                    "confirmation_collective_before_bpb": next.confirmation_before_bpb,
                    "confirmation_collective_after_bpb": next.confirmation_after_bpb,
                    "confirmed_collective_gain_bpb": next.confirmation_before_bpb - next.confirmation_after_bpb,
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
        let population: Vec<Graph> = (0..args.residents)
            .map(|slot| {
                Graph::random(
                    &mut stream_rng(args.seed ^ INITIAL, slot as u64),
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
                "initialization": "K independently random existing Graph::random genomes; no planted seeds",
                "prediction": "equal arithmetic mixture of per-graph clipped observed-bit probabilities; no logits/learned weights/router",
                "replacement_gain": "sum(log2(1+(p_candidate-p_victim)/(K*P)))) / nbytes; f64 log1p",
                "proposal": "frozen residents; independently uniform parent and victim per candidate; existing Graph::mutate",
                "confirmation": "distinct nonoverlapping aligned training life; randomized victim order; rescore each shortlist against current mixture; strictly positive best gain only",
                "selection": "no standalone score, diversity reward, synthetic training, or fixed gain threshold",
                "development": "full explicit file, reset per life including short tail, byte weighted; selects whole saved champion only",
                "test": "never opened during evolution; collective-eval --fresh-test explicitly opts in and rejects training/development identities",
                "recovery": "latest.json is commit marker; journal byte lengths are authoritative; incomplete generations discarded and deterministic namespaces replayed",
                "work_units": "graph_bytes and gain_row_bytes are organism/replacement-row bytes, not unique corpus bytes; node_updates counts graph nodes x target bits; not FLOPs",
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
        let mut state: Recovery =
            serde_json::from_reader(File::open(run_dir.join("latest.json"))?)?;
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
        let snapshot: Snapshot = serde_json::from_reader(File::open(checkpoint_path)?)?;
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
        let mut weighted_collective = 0.0;
        for chunk in bytes.chunks(snapshot.args.evaluation_chunk_bytes()?) {
            let predictions = predict(
                &mut engine,
                &snapshot.population,
                chunk,
                snapshot.args.window_bytes,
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
            let mixture = mixture(&mut engine, predictions, &mut work)?;
            weighted_collective += loss(&mut engine, &mixture, &mut work)? * chunk.len() as f64;
        }
        for score in &mut standalone {
            *score /= bytes.len() as f64;
        }
        let bpb = weighted_collective / bytes.len() as f64;
        let best = (0..residents)
            .min_by(|&a, &b| standalone[a].total_cmp(&standalone[b]).then(a.cmp(&b)))
            .context("empty population")?;
        let mut copy_gains = vec![0.0; residents];
        let victims: Vec<usize> = (0..residents).collect();
        let candidate_indices = vec![0; residents];
        for chunk in bytes.chunks(snapshot.args.evaluation_chunk_bytes()?) {
            let predictions = predict(
                &mut engine,
                &snapshot.population,
                chunk,
                snapshot.args.window_bytes,
                &mut work,
            )?;
            let mixture = mixture(&mut engine, predictions, &mut work)?;
            let best_predictions = predict(
                &mut engine,
                &snapshot.population[best..best + 1],
                chunk,
                snapshot.args.window_bytes,
                &mut work,
            )?;
            let started = Instant::now();
            let scores =
                engine.gains_for(&mixture, &best_predictions, &candidate_indices, &victims)?;
            work.evaluator_seconds += started.elapsed().as_secs_f64();
            ensure!(
                scores.len() == residents && scores.iter().all(|x| x.is_finite()),
                "invalid best-copy gains"
            );
            work.gain_calls += 1;
            work.gain_rows += residents as u64;
            work.gain_row_bytes += residents as u64 * chunk.len() as u64;
            for (total, score) in copy_gains.iter_mut().zip(scores) {
                *total += score * chunk.len() as f64;
            }
        }
        for gain in &mut copy_gains {
            *gain /= bytes.len() as f64;
        }
        let complementarity_slots: Vec<usize> = (0..residents)
            .filter(|&slot| standalone[slot] > standalone[best] && copy_gains[slot] < 0.0)
            .collect();
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({
                "checkpoint": checkpoint_path.canonicalize()?, "generation": snapshot.generation,
                "population_sha256": snapshot.population_sha256, "source": source,
                "split": if fresh_test { "fresh_test" } else { "frozen_development" },
                "collective_bpb": bpb, "resources": resources(&snapshot.population, &snapshot.args),
                "resident_standalone_bpb": standalone, "best_standalone_slot": best,
                "replace_each_slot_with_best_standalone_gain_bpb": copy_gains,
                "complementarity_witness_slots": complementarity_slots,
                "complementarity_interpretation": "a worse standalone resident whose replacement by the best standalone graph has negative collective gain contributes complementary probabilities on this file; these diagnostics never select training replacements",
                "work": work, "provenance": snapshot.provenance,
                "read_only": true, "updates": 0,
            }))?
        );
        Ok(())
    }
}
