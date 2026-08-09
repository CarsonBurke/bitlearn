//! Does lexicase actually spread reproduction, and does the case partition
//! decide whether it does?
//!
//! ε-lexicase's whole claim is that it keeps specialists alive: an organism that
//! is mediocre overall but best on *some* case still parents. That claim is
//! conditional on the cases disagreeing. If every case ranks the population the
//! same way, the first shuffled case already selects the aggregate winner and
//! lexicase degenerates into argmax — the exact failure the rank scheme was
//! introduced to fix (`pop::select`).
//!
//! This substrate offers two natural ways to cut a window into cases and they
//! are not equivalent:
//!
//! * **contiguous** — case `c` is a stretch of the text. The GP reading of "test
//!   case", and wrong here: a population of near-constant emitters is ranked by
//!   *which constant* it emits, and every stretch of English prose prefers the
//!   same constant. The stretches are near-duplicates of one test.
//! * **lane** — case `c` is every bit at `p ≡ c (mod C)`. At `C = 8` these are
//!   the eight bit-lanes of a UTF-8 byte, and the measured ladder runs along
//!   exactly this axis: 8.0 → 6.0846 is learning the per-lane marginals, which
//!   differ enormously by lane (lane 0 is ~0 bits on ASCII, lane 5 is ~1).
//!
//! Three readouts per configuration:
//!
//! * **disagree** — over random pairs of agents, the fraction of case pairs that
//!   order that agent pair *oppositely*. 0 means every case is a copy of every
//!   other and lexicase can only see one test; 0.5 would be cases with no common
//!   signal at all. This is a property of the population and the partition
//!   alone, measured before any sampler is built.
//! * **groups** — distinct error vectors. Lexicase cannot resolve below this.
//! * **eff_n** — `exp(H)` over `pop` actual parent draws, the same statistic the
//!   run logs as `select/effective_n_realized`. The rank scheme is shown on the
//!   same populations as the reference line.
//!
//! The population is advanced by **plain truncation** selection, never by either
//! sampler under test, so both schemes are measured on identical populations and
//! neither gets credit for the diversity it caused. Truncation is harsher than
//! either, which makes this a conservative test: it converges the population
//! faster than a real run would.
//!
//! Run: `cargo run --release --example lexicase_cases`

use bitlearn::config::Config;
use bitlearn::data::ByteStream;
use bitlearn::eval::evaluate_pop_cases;
use bitlearn::fitness::CasePartition;
use bitlearn::genome::replicate;
use bitlearn::genome::seeds::init_population;
use bitlearn::pop::{
    rank_indices, realized_effective_n, LexicaseSampler, ParentSampler, RankSampler,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

/// Population size. Small enough to run on CPU in a minute, large enough that
/// `exp(H)` over `pop` draws is not itself the bottleneck: a perfectly uniform
/// sampler over this many parents realises ~1300, so a reading of "hundreds"
/// still means "not collapsed" rather than "hit the ceiling".
const POP: usize = 2048;

/// Generations of truncation selection between readouts.
const STRIDE: usize = 4;
const ROUNDS: usize = 5;

/// Agent pairs sampled for the disagreement statistic.
const PAIRS: usize = 4096;

/// Fraction kept by the truncation step that advances the population.
const KEEP: f64 = 0.25;

/// Fraction of case pairs that order a random agent pair oppositely.
///
/// Ties count as agreement — a case that cannot separate two organisms is not
/// evidence that the cases disagree — so this is a lower bound on discord.
fn disagreement<R: Rng + ?Sized>(rng: &mut R, err: &[f64], n_cases: usize, pop: usize) -> f64 {
    if n_cases < 2 || pop < 2 {
        return 0.0;
    }
    let mut opposed = 0usize;
    let mut total = 0usize;
    let mut signs = vec![0i8; n_cases];
    for _ in 0..PAIRS {
        let a = rng.gen_range(0..pop);
        let b = rng.gen_range(0..pop);
        if a == b {
            continue;
        }
        for (c, s) in signs.iter_mut().enumerate() {
            let (x, y) = (err[c * pop + a], err[c * pop + b]);
            *s = if x < y {
                -1
            } else if x > y {
                1
            } else {
                0
            };
        }
        for i in 0..n_cases {
            for j in (i + 1)..n_cases {
                total += 1;
                if signs[i] * signs[j] < 0 {
                    opposed += 1;
                }
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        opposed as f64 / total as f64
    }
}

fn main() -> anyhow::Result<()> {
    let corpus = bitlearn::data::load_corpus(std::path::Path::new(
        "../parameter-golf/data/tokenizer_corpus",
    ))?;
    let stream: &ByteStream = &corpus.stream;
    let cfg = Config {
        pop: POP,
        parallel: true,
        ..Config::default()
    };
    let (pool_n_cp, _) = stream.split_val_bytes(cfg.val_bytes);
    let max_start = stream.max_window_start(pool_n_cp, cfg.train_bytes);

    let modes = [
        (CasePartition::Lane, 8usize),
        (CasePartition::Lane, 16),
        (CasePartition::Contiguous, 8),
        (CasePartition::Contiguous, 16),
    ];

    println!(
        "pop {POP}, {} train bytes/window, truncation-advanced (keep {:.0}%).\n\
         disagree: fraction of case pairs ordering a random agent pair oppositely \
         (0 = the cases\nare copies of each other, and lexicase is argmax). \
         eff_n: exp(H) over {POP} parent draws.\n",
        cfg.train_bytes,
        KEEP * 100.0
    );
    println!(
        "{:>4}  {:>10}  {:>5}  {:>8}  {:>7}  {:>9}  {:>9}",
        "gen", "partition", "cases", "disagree", "groups", "lex_eff_n", "rank_eff_n"
    );

    let mut rng = ChaCha8Rng::seed_from_u64(20260807);
    let mut genomes = init_population(
        &mut rng,
        cfg.pop,
        cfg.n_init,
        cfg.seed_frac,
        cfg.seed_mut_sites,
    );

    for round in 0..=ROUNDS {
        let gen = round * STRIDE;
        let train =
            stream.slice_bytes_in_range(rng.gen_range(0..=max_start), pool_n_cp, cfg.train_bytes);

        // The rank line is scheme-under-test-independent of the partition, so
        // evaluate once without cases for it and reuse across the four rows.
        let scalar = evaluate_pop_cases(&genomes, &train, &cfg, 0, CasePartition::Lane)?;
        let scores: Vec<f64> = scalar.scores.iter().map(|s| s.score).collect();
        let ranked = rank_indices(&scores);
        let rank_eff = {
            let s = ParentSampler::Rank(RankSampler::new(
                &scores,
                &ranked,
                cfg.select_frac,
                cfg.select_rank_temp,
            ));
            let pairs = s.sample_pairs(&mut rng, &ranked, cfg.pop);
            realized_effective_n(&pairs, cfg.pop)
        };

        for (mode, n_cases) in modes {
            let ev = evaluate_pop_cases(&genomes, &train, &cfg, n_cases, mode)?;
            let dis = disagreement(&mut rng, &ev.cases.err, n_cases, cfg.pop);
            let sampler =
                ParentSampler::Lexicase(LexicaseSampler::new(&ev.cases, cfg.lexicase_eps_scale));
            let groups = sampler.effective_n();
            let pairs = sampler.sample_pairs(&mut rng, &ranked, cfg.pop);
            println!(
                "{gen:>4}  {:>10}  {n_cases:>5}  {dis:>8.4}  {groups:>7.0}  {:>9.1}  {rank_eff:>10.1}",
                format!("{mode:?}").to_lowercase(),
                realized_effective_n(&pairs, cfg.pop),
            );
        }
        println!();

        if round == ROUNDS {
            break;
        }
        // Advance by truncation: keep the top `KEEP`, refill uniformly from it.
        for _ in 0..STRIDE {
            let scores: Vec<f64> =
                evaluate_pop_cases(&genomes, &train, &cfg, 0, CasePartition::Lane)?
                    .scores
                    .iter()
                    .map(|s| s.score)
                    .collect();
            let ranked = rank_indices(&scores);
            let keep = ((cfg.pop as f64) * KEEP).ceil() as usize;
            let keep = keep.clamp(1, cfg.pop);
            genomes = (0..cfg.pop)
                .map(|_| {
                    let p = &genomes[ranked[rng.gen_range(0..keep)]];
                    replicate(&mut rng, p, &cfg)
                })
                .collect();
        }
    }

    Ok(())
}
