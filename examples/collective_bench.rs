//! Matched categorical CUDA benchmark; run only through mlq.
//! cargo run --release --example collective_bench -- --run-dir RUN --corpus CORPUS
//!     --batch 289 --development-lives 14 --reps 5 --output before.json
//! Repeat with the other executable and --compare before.json for exact parity.
#[cfg(not(feature = "cuda"))]
fn main() -> anyhow::Result<()> {
    anyhow::bail!("collective_bench requires CUDA; no CPU inference fallback exists")
}

#[cfg(feature = "cuda")]
fn main() -> anyhow::Result<()> {
    benchmark::run()
}

#[cfg(feature = "cuda")]
mod benchmark {
    use anyhow::{ensure, Context, Result};
    use bitlearn::{
        emergence::{collective::SCHEMA, collective_cuda::Engine, collective_genome::Member},
        rng::stream_rng,
    };
    use clap::Parser;
    use rand::Rng;
    use serde::Deserialize;
    use serde_json::{json, Value};
    use sha2::{Digest, Sha256};
    use std::{fs, path::PathBuf, time::Instant};

    const WINDOW: usize = 8192;
    const RESIDENTS: usize = 64;
    // Production stream domains, with the next checkpoint generation as stream.
    const PARENT: u64 = 0x434f_4c4c_5041_5245;
    const VICTIM: u64 = 0x434f_4c4c_5649_4354;
    const MUTATION: u64 = 0x434f_4c4c_4d55_5441;

    #[derive(Parser)]
    struct Args {
        #[arg(long)]
        run_dir: PathBuf,
        /// Valid UTF-8 source. Use the same file for both binaries.
        #[arg(long)]
        corpus: PathBuf,
        #[arg(long, default_value_t = 289)]
        batch: usize,
        #[arg(long, default_value_t = 5)]
        reps: usize,
        #[arg(long, default_value_t = 1)]
        warmup: usize,
        #[arg(long, default_value_t = 14)]
        development_lives: usize,
        /// Byte offset; lives reset every 8192 bytes exactly as in training.
        #[arg(long, default_value_t = 0)]
        offset: usize,
        #[arg(long)]
        output: Option<PathBuf>,
        /// Require identical workloads and bit-exact results from a prior report.
        #[arg(long)]
        compare: Option<PathBuf>,
    }

    #[derive(Deserialize)]
    struct SavedArgs {
        authority: String,
        residents: usize,
        window_bytes: usize,
        work_per_bit: usize,
        memory_bytes: usize,
        mutation_events: f64,
        length_p: f64,
        seed: u64,
    }

    #[derive(Deserialize)]
    struct Snapshot {
        schema: u32,
        args: SavedArgs,
        generation: usize,
        population: Vec<Member>,
        population_sha256: String,
    }

    fn hash(bytes: &[u8]) -> String {
        format!("{:x}", Sha256::digest(bytes))
    }

    fn losses(values: &[f64]) -> Result<Value> {
        ensure!(values.iter().all(|x| x.is_finite()), "nonfinite GPU result");
        // Decimal strings and IEEE bits survive cross-binary JSON round trips
        // without introducing parser rounding differences into exact comparison.
        Ok(json!({
            "decimal": values.iter().map(ToString::to_string).collect::<Vec<_>>(),
            "f64_bits": values.iter().map(|x| format!("{:016x}", x.to_bits())).collect::<Vec<_>>()
        }))
    }

    fn fingerprints(values: &[[u64; 2]]) -> Value {
        json!(values
            .iter()
            .map(|pair| format!("{:016x}{:016x}", pair[0], pair[1]))
            .collect::<Vec<_>>())
    }

    // All durations end after synchronous public GPU downloads. No prediction
    // matrices are downloaded. Stages include their named scoring/hash work;
    // these are end-to-end CPU wall times, not asynchronous launch timings.
    fn measure(
        args: &Args,
        stages: &[&str],
        member_bytes: usize,
        mut operation: impl FnMut() -> Result<(Vec<f64>, Value)>,
    ) -> Result<Value> {
        let mut reference = None;
        let mut samples = Vec::with_capacity(args.reps);
        for iteration in 0..args.warmup + args.reps {
            let (seconds, result) = operation()?;
            ensure!(seconds.len() == stages.len(), "invalid stage count");
            if let Some(expected) = &reference {
                ensure!(
                    expected == &result,
                    "GPU results changed across identical repetitions"
                );
            } else {
                reference = Some(result);
            }
            if iteration >= args.warmup {
                samples.push(seconds);
            }
        }
        let totals: Vec<f64> = samples.iter().map(|row| row.iter().sum()).collect();
        let mean = totals.iter().sum::<f64>() / totals.len() as f64;
        let mut sorted = totals.clone();
        sorted.sort_by(f64::total_cmp);
        let timing = stages
            .iter()
            .enumerate()
            .map(|(index, name)| {
                let seconds: Vec<f64> = samples.iter().map(|row| row[index]).collect();
                let mean_seconds = seconds.iter().sum::<f64>() / seconds.len() as f64;
                (
                    name.to_string(),
                    json!({"seconds": seconds, "mean_seconds": mean_seconds}),
                )
            })
            .collect::<serde_json::Map<String, Value>>();
        Ok(json!({
            "member_bytes_per_repetition": member_bytes,
            "timing": {
                "stages": timing,
                "total_seconds": totals,
                "mean_seconds": mean,
                "median_seconds": (sorted[(sorted.len() - 1) / 2] + sorted[sorted.len() / 2]) / 2.0,
                "member_bytes_per_second": member_bytes as f64 / mean,
                "member_lives_per_second": member_bytes as f64 / WINDOW as f64 / mean,
            },
            "correctness": reference.context("no benchmark repetitions")?,
        }))
    }

    pub fn run() -> Result<()> {
        let args = Args::parse();
        ensure!(
            args.batch > 0 && args.reps > 0 && args.warmup > 0,
            "batch, reps and warmup must be positive"
        );
        ensure!(
            args.development_lives > 1,
            "development needs multiple lives"
        );
        args.warmup
            .checked_add(args.reps)
            .context("repetition count overflow")?;
        args.batch
            .checked_mul(WINDOW)
            .and_then(|n| n.checked_mul(2))
            .context("candidate workload overflow")?;
        let development_bytes = args
            .development_lives
            .checked_mul(WINDOW)
            .context("life count overflow")?;
        development_bytes
            .checked_mul(RESIDENTS)
            .context("development workload overflow")?;
        let end = args
            .offset
            .checked_add(development_bytes)
            .context("corpus offset overflow")?;
        let source =
            fs::read(&args.corpus).with_context(|| format!("reading {}", args.corpus.display()))?;
        std::str::from_utf8(&source).context("corpus must be valid UTF-8")?;
        ensure!(
            end <= source.len(),
            "corpus needs at least {end} bytes for the requested full lives"
        );
        let development = &source[args.offset..end];
        let proposal = &development[..WINDOW];
        let mut engine = Engine::new().context("benchmark requires working CUDA")?;
        let mut results = Vec::new();
        let mut identities = Vec::new();
        for name in ["initial", "champion"] {
            let checkpoint = fs::read(args.run_dir.join(format!("{name}.json")))?;
            let saved: Snapshot = serde_json::from_slice(&checkpoint)?;
            ensure!(
                SCHEMA == 4 && saved.schema == 4,
                "benchmark requires categorical schema 4"
            );
            ensure!(
                saved.args.window_bytes == WINDOW,
                "checkpoint must use 8192-byte lives"
            );
            ensure!(
                saved.args.residents == RESIDENTS && saved.population.len() == RESIDENTS,
                "checkpoint must contain 64 residents"
            );
            ensure!(
                hash(&serde_json::to_vec(&saved.population)?) == saved.population_sha256,
                "checkpoint population hash mismatch"
            );
            let evolved = match saved.args.authority.as_str() {
                "uniform" => false,
                "evolved" => true,
                other => anyhow::bail!("unsupported authority {other}"),
            };
            ensure!(
                saved.args.mutation_events.is_finite() && saved.args.mutation_events >= 0.0,
                "invalid mutation events"
            );
            ensure!(
                (0.0..=1.0).contains(&saved.args.length_p),
                "invalid length mutation probability"
            );
            let max_nodes = saved
                .args
                .work_per_bit
                .min(Member::max_nodes_for_memory(saved.args.memory_bytes));
            for member in &saved.population {
                member.validate(max_nodes)?;
                ensure!(
                    member.memory_bytes() <= saved.args.memory_bytes,
                    "resident exceeds memory cap"
                );
            }
            let generation = saved
                .generation
                .checked_add(1)
                .context("generation overflow")?;
            ensure!(
                generation <= u32::MAX as usize && args.batch <= u32::MAX as usize,
                "mutation stream exceeds production namespace"
            );
            let mut children = Vec::with_capacity(args.batch);
            let mut parents = Vec::with_capacity(args.batch);
            let mut victims = Vec::with_capacity(args.batch);
            for index in 0..args.batch {
                let stream = ((generation as u64) << 32) | index as u64;
                let parent = stream_rng(saved.args.seed ^ PARENT, stream).gen_range(0..RESIDENTS);
                let victim = stream_rng(saved.args.seed ^ VICTIM, stream).gen_range(0..RESIDENTS);
                let mut child = saved.population[parent].clone();
                child.mutate(
                    &mut stream_rng(saved.args.seed ^ MUTATION, stream),
                    max_nodes,
                    saved.args.mutation_events,
                    saved.args.length_p,
                );
                child.validate(max_nodes)?;
                parents.push(parent);
                victims.push(victim);
                children.push(child);
            }
            identities.push(json!({
                "checkpoint": name,
                "checkpoint_sha256": hash(&checkpoint),
                "generation": saved.generation,
                "population_sha256": saved.population_sha256,
                "children_sha256": hash(&serde_json::to_vec(&children)?),
                "resident_node_counts": saved.population.iter().map(Member::node_count).collect::<Vec<_>>(),
                "child_node_counts": children.iter().map(Member::node_count).collect::<Vec<_>>(),
                "parent_slots": parents,
                "victim_slots": victims,
                "authority": saved.args.authority,
            }));
            let resident = measure(
                &args,
                &["predict_individual_losses", "fingerprints", "mixture_loss"],
                RESIDENTS * WINDOW,
                || {
                    let started = Instant::now();
                    let predictions =
                        engine.predict_members(&saved.population, evolved, proposal, WINDOW)?;
                    let individual = engine.individual_losses(&predictions)?;
                    let predict_seconds = started.elapsed().as_secs_f64();
                    let started = Instant::now();
                    let hashes = engine.fingerprints(&predictions)?;
                    let fingerprint_seconds = started.elapsed().as_secs_f64();
                    let started = Instant::now();
                    let mixture = engine.mixture(predictions)?;
                    let loss = engine.loss(&mixture)?;
                    let mixture_seconds = started.elapsed().as_secs_f64();
                    Ok((
                        vec![predict_seconds, fingerprint_seconds, mixture_seconds],
                        json!({
                            "individual_bpb": losses(&individual)?,
                            "mixture_bpb": losses(&[loss])?,
                            "probability_authority_fingerprints": fingerprints(&hashes),
                        }),
                    ))
                },
            )?;
            // Resident inference/setup is deliberately excluded from candidate
            // timing, as a generation reuses this same frozen resident mixture.
            let resident_predictions =
                engine.predict_members(&saved.population, evolved, proposal, WINDOW)?;
            let mut frozen = engine.mixture(resident_predictions)?;
            let frozen_loss = engine.loss(&frozen)?;
            let candidates = measure(
                &args,
                &["predict_replacement_gains", "fingerprints"],
                args.batch * WINDOW,
                || {
                    let started = Instant::now();
                    let predictions =
                        engine.predict_members(&children, evolved, proposal, WINDOW)?;
                    let gains = engine.gains(&frozen, &predictions, &victims)?;
                    let predict_seconds = started.elapsed().as_secs_f64();
                    let started = Instant::now();
                    let hashes = engine.fingerprints(&predictions)?;
                    let fingerprint_seconds = started.elapsed().as_secs_f64();
                    Ok((
                        vec![predict_seconds, fingerprint_seconds],
                        json!({
                            "frozen_mixture_bpb": losses(&[frozen_loss])?,
                            "replacement_gain_bpb": losses(&gains)?,
                            "probability_authority_fingerprints": fingerprints(&hashes),
                        }),
                    ))
                },
            )?;
            let cached_residents = engine.snapshot(&frozen)?;
            let cached_children = engine.predict_members(&children, evolved, proposal, WINDOW)?;
            engine.individual_losses(&cached_children)?;
            let rows: Vec<usize> = (0..args.batch).collect();
            let equal = measure(
                &args,
                &["equal_rows_identical", "equal_rows_mutant_parent"],
                2 * args.batch * WINDOW,
                || {
                    let started = Instant::now();
                    let identical =
                        engine.equal_rows(&cached_children, &cached_children, &rows, &rows)?;
                    let equal_seconds = started.elapsed().as_secs_f64();
                    ensure!(
                        identical.iter().all(|&value| value),
                        "identical rows differ"
                    );
                    let started = Instant::now();
                    let mutated =
                        engine.equal_rows(&cached_children, &cached_residents, &rows, &parents)?;
                    let mutated_seconds = started.elapsed().as_secs_f64();
                    Ok((
                        vec![equal_seconds, mutated_seconds],
                        json!({"identical": identical, "mutant_parent": mutated}),
                    ))
                },
            )?;
            let contiguous: Vec<usize> = (0..RESIDENTS).collect();
            let scattered: Vec<usize> = (0..RESIDENTS).rev().collect();
            let copies = measure(
                &args,
                &[
                    "gather_contiguous_fingerprints",
                    "gather_scattered_fingerprints",
                    "gather_single_fingerprints",
                    "replace_loss",
                ],
                (RESIDENTS * 2 + 2) * WINDOW,
                || {
                    let mut durations = Vec::new();
                    let mut hashes = Vec::new();
                    for selected in [&contiguous[..], &scattered[..], &[RESIDENTS / 2][..]] {
                        let started = Instant::now();
                        let gathered = engine.gather(&cached_residents, selected)?;
                        let fingerprint = engine.fingerprints(&gathered)?;
                        durations.push(started.elapsed().as_secs_f64());
                        hashes.push(fingerprints(&fingerprint));
                    }
                    let started = Instant::now();
                    // Idempotent replacement makes every warmup/repetition identical.
                    engine.replace(&mut frozen, victims[0], &cached_children, 0)?;
                    let replaced_loss = engine.loss(&frozen)?;
                    durations.push(started.elapsed().as_secs_f64());
                    Ok((
                        durations,
                        json!({"gather_fingerprints": hashes, "replaced_mixture_bpb": losses(&[replaced_loss])?}),
                    ))
                },
            )?;
            drop(cached_children);
            drop(cached_residents);
            drop(frozen);
            // One development chunk launches 64 * development_lives blocks,
            // matching production batching while resetting each 8192-byte life.
            let dev = measure(
                &args,
                &["predict_individual_losses", "fingerprints", "mixture_loss"],
                RESIDENTS * development_bytes,
                || {
                    let started = Instant::now();
                    let predictions =
                        engine.predict_members(&saved.population, evolved, development, WINDOW)?;
                    let individual = engine.individual_losses(&predictions)?;
                    let predict_seconds = started.elapsed().as_secs_f64();
                    let started = Instant::now();
                    let hashes = engine.fingerprints(&predictions)?;
                    let fingerprint_seconds = started.elapsed().as_secs_f64();
                    let started = Instant::now();
                    let mixture = engine.mixture(predictions)?;
                    let loss = engine.loss(&mixture)?;
                    let mixture_seconds = started.elapsed().as_secs_f64();
                    Ok((
                        vec![predict_seconds, fingerprint_seconds, mixture_seconds],
                        json!({
                            "individual_bpb": losses(&individual)?,
                            "mixture_bpb": losses(&[loss])?,
                            "probability_authority_fingerprints": fingerprints(&hashes),
                        }),
                    ))
                },
            )?;
            results.push(json!({"checkpoint": name, "residents": resident, "candidates": candidates, "development": dev, "equality": equal, "copies": copies}));
        }
        let workload = json!({
            "schema": 4, "life_bytes": WINDOW, "residents": RESIDENTS,
            "candidate_batch": args.batch, "development_lives": args.development_lives,
            "reps": args.reps, "warmup": args.warmup, "offset": args.offset,
            "corpus_sha256": hash(&source), "corpus_bytes": source.len(),
            "proposal_sha256": hash(proposal), "development_sha256": hash(development),
            "snapshots": identities,
            "candidate_alias_inference": "all children evaluated, including computational aliases",
        });
        let correctness: Vec<Value> = results
            .iter()
            .map(|result| {
                json!({
                    "checkpoint": result["checkpoint"],
                    "residents": result["residents"]["correctness"],
                    "candidates": result["candidates"]["correctness"],
                    "development": result["development"]["correctness"],
                    "equality": result["equality"]["correctness"],
                    "copies": result["copies"]["correctness"],
                })
            })
            .collect();
        let correctness = json!(correctness);
        let comparison = if let Some(path) = &args.compare {
            let previous: Value = serde_json::from_slice(&fs::read(path)?)?;
            json!({
                "reference": path,
                "identical_workload": previous["workload"] == workload,
                "exact_results": previous["correctness"] == correctness,
            })
        } else {
            Value::Null
        };
        let report = json!({
            "benchmark": "collective_categorical_v1",
            "workload": workload,
            "correctness": correctness,
            "results": results,
            "comparison": comparison,
            "implementation": {
                "kernel_source_sha256": hash(include_bytes!("../kernels/collective.cu")),
                "executable_sha256": hash(&fs::read(std::env::current_exe()?)?),
            },
            "timing_contract": "CPU wall time through synchronous public loss/gain/fingerprint downloads; includes allocation, packing, upload and named reductions; no full distribution downloads; model setup and child mutation excluded",
            "fingerprint_contract": "Engine behavior fingerprints inspect every category and committed authority; abstaining distributions have no observable mixture effect",
        });
        let encoded = serde_json::to_string_pretty(&report)?;
        if let Some(path) = &args.output {
            fs::write(path, &encoded).with_context(|| format!("writing {}", path.display()))?;
        }
        println!("{encoded}");
        if args.compare.is_some() {
            ensure!(
                report["comparison"]["identical_workload"] == true,
                "comparison workload differs"
            );
            ensure!(
                report["comparison"]["exact_results"] == true,
                "comparison detected non-bit-exact results"
            );
        }
        Ok(())
    }
}
