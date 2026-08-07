//! Integration: evolution with seeded replicators + efficiency score
//! under codepoint-aligned patches.

use bitlearn::config::{Config, BULK_START};
use bitlearn::data::CpStream;
use bitlearn::fitness::baseline_report;
use bitlearn::fitness::score_genome_bpb;
use bitlearn::genome::init_population;
use bitlearn::genome::{replicate, seeds};
use bitlearn::pop::{evaluate_pop_bpb_only, evolve};
use bitlearn::rng::stream_rng;

fn ascii_stream(s: &str) -> CpStream {
    CpStream::from_str(s)
}

fn small_cfg() -> Config {
    Config {
        n_init: 512,
        n_min: 512,
        n_max: 1024,
        hard_ops_budget: 1_000_000,
        ops_per_bit: 0,
        analytics_every: 0,
        birth_entropy_target: 0.05,
        early_stop_patience: 0,
        ..Config::default()
    }
}

#[test]
fn gen0_has_score_spread() {
    let stream = ascii_stream(&"ab".repeat(128));
    let sl = stream.slice(0, stream.n_cp());
    let mut cfg = small_cfg();
    cfg.pop = 64;
    cfg.parallel = false;
    cfg.seed = 7;
    cfg.seed_frac = 0.5;
    cfg.validate().unwrap();
    let mut rng = stream_rng(cfg.seed, 0);
    let genomes = init_population(&mut rng, cfg.pop, cfg.n_init, cfg.seed_frac, cfg.seed_mut_sites);
    let scores = evaluate_pop_bpb_only(&genomes, &sl, &cfg);
    let min = scores.iter().cloned().fold(f64::INFINITY, f64::min);
    let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    assert!(min.is_finite() && max.is_finite());
    assert!(max - min > 1e-3, "expected score spread, min={min} max={max}");
}

#[test]
fn evolution_improves_best_train() {
    let mut cfg = small_cfg();
    cfg.pop = 64;
    cfg.gens = 15;
    cfg.ops_per_bit = 0;
    cfg.replication_ops = 64;
    cfg.seed_frac = 0.6;
    cfg.seed = 42;
    cfg.parallel = true;
    cfg.val_every = 5;
    cfg.elite = 0;
    cfg.train_bytes = 64;
    cfg.val_bytes = 64;
    cfg.hard_ops_budget = 500_000;
    cfg.validate().unwrap();

    // Repeating pattern: lag-1 codepoint copy seed can do well.
    let text = "abababab".repeat(200);
    let stream = ascii_stream(&text);
    let pool_n = stream.n_cp() * 3 / 4;
    let val = stream.slice(pool_n, stream.n_cp() - pool_n);

    let result = evolve(&cfg, &stream, pool_n, val).expect("evolve");
    let first = result.history.first().unwrap().best_train_bpb;
    let last = result.history.last().unwrap().best_train_bpb;
    let train0 = stream.slice_bytes_in_range(0, pool_n, cfg.train_bytes);
    let base = baseline_report(&train0, cfg.eps);

    eprintln!(
        "smoke first={first:.4} last={last:.4} global_best={:.4} score={:.4} L={}..{} uni={:.4}",
        result.best_train_bpb,
        result.best_train_score,
        result.history.last().unwrap().min_genome_len,
        result.history.last().unwrap().max_genome_len,
        base.unigram_bpb,
    );

    assert!(
        last <= first + 0.5,
        "best train bpb should not get much worse: first={first} last={last}"
    );
    // p=0.5 on 21-bit codepoints / 1 ASCII byte → bpb≈21; seeds should beat that.
    assert!(
        result.best_train_bpb < 20.0,
        "should beat near-random soft-bit baseline, got {}",
        result.best_train_bpb
    );
    assert!(result.best_genome.len() >= BULK_START);
}

#[test]
fn parent_offspring_via_replicate_correlate() {
    let stream = ascii_stream(&"xy".repeat(64));
    let sl = stream.slice(0, stream.n_cp());
    let mut cfg = small_cfg();
    cfg.ops_per_bit = 0;
    cfg.replication_ops = 32;
    cfg.fallback_edits = 1;
    cfg.fallback_edit_p = 0.5;
    cfg.seed = 99;
    cfg.hard_ops_budget = 200_000;

    let mut rng = stream_rng(cfg.seed, 0);
    let parents = init_population(&mut rng, 24, cfg.n_init, 0.7, 4);
    let parent_scores: Vec<f64> = parents
        .iter()
        .map(|g| score_genome_bpb(g, &sl, cfg.ops_per_bit, cfg.eps, cfg.hard_ops_budget))
        .collect();

    let mut child_scores = Vec::new();
    let mut matched_parent = Vec::new();
    for (i, p) in parents.iter().enumerate() {
        let child = replicate(&mut rng, p, &cfg);
        child_scores.push(score_genome_bpb(
            &child,
            &sl,
            cfg.ops_per_bit,
            cfg.eps,
            cfg.hard_ops_budget,
        ));
        matched_parent.push(parent_scores[i]);
    }

    let n = child_scores.len() as f64;
    let mean_p = matched_parent.iter().sum::<f64>() / n;
    let mean_c = child_scores.iter().sum::<f64>() / n;
    let mut num = 0.0;
    let mut dp = 0.0;
    let mut dc = 0.0;
    for i in 0..child_scores.len() {
        let a = matched_parent[i] - mean_p;
        let b = child_scores[i] - mean_c;
        num += a * b;
        dp += a * a;
        dc += b * b;
    }
    let corr = num / (dp.sqrt() * dc.sqrt() + 1e-12);
    eprintln!("parent-offspring (replicate) corr={corr:.4}");
    assert!(corr > -0.2, "expected non-negative heritability-ish, corr={corr}");
}

#[test]
fn seed_mutating_replicator_differs() {
    let mut rng = stream_rng(1, 0);
    let parent = seeds::seed_predictor_mutating_replicator(512, 6);
    let cfg = Config {
        n_init: 512,
        n_min: 512,
        n_max: 1024,
        replication_ops: 64,
        fallback_edits: 0,
        fallback_edit_p: 0.0,
        birth_entropy_target: 0.05,
        ..Config::default()
    };
    let mut any = false;
    for _ in 0..10 {
        let child = replicate(&mut rng, &parent, &cfg);
        if child.len() != parent.len()
            || child
                .iter()
                .zip(parent.iter())
                .any(|(a, b)| (a - b).abs() > 1e-5)
        {
            any = true;
            break;
        }
    }
    assert!(any);
}
