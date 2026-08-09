//! ε-lexicase parent selection.
//!
//! Lexicase (Spector 2012; Helmuth, Spector & Matheson 2015) never aggregates
//! fitness. Each parent draw shuffles the *cases* into a fresh random order and
//! filters the population down case by case, keeping only those that are best
//! (within `ε`) on the current case, until one candidate is left. `ε`-lexicase
//! (La Cava et al. 2016) is the continuous-error variant; the `λ` form used here
//! sets `ε` per case from the population's median absolute deviation, so there
//! is no threshold to tune.
//!
//! This is the *semi-dynamic* variant: `ε` is computed once per generation from
//! the whole population, but the threshold each filter applies is
//! `min(surviving candidates) + ε`, not `min(population) + ε`. Recomputing `ε`
//! itself from the shrinking candidate set would let a pool of near-clones widen
//! its own tolerance and stop discriminating at exactly the point selection has
//! to.
//!
//! # Why here
//!
//! `bpb` is already a sum of per-bit code lengths, so cases cost nothing to
//! produce: the eval backends bucket the window into [`Config::lexicase_cases`]
//! cases by [`CasePartition`] and report each case's NLL. What the scalar `bpb`
//! throws away is *which part of the stream* an organism got right, and that is
//! exactly the information a converged population needs. An organism that has
//! found the first bit of order-1 structure is worth ~0.026 bpb on aggregate
//! (`examples/online_prize`) — a third of the window-to-window noise — but on the
//! cases where that structure is dense it can be the outright best in the
//! population, and lexicase selects it for *that*, not for its average.
//!
//! **Which partition is not a detail.** Lexicase resolves organisms only as far
//! as its cases disagree about them; cases that rank the population identically
//! collapse it back to argmax on the aggregate. Contiguous chunks of one text do
//! exactly that here — the population is mostly constant emitters and every
//! stretch of prose prefers the same constant — so the default is
//! [`CasePartition::Lane`], whose cases are the bit-lanes of a UTF-8 byte and
//! genuinely differ. Measured in `examples/lexicase_cases.rs`.
//!
//! The compute rent is folded into every case error, so it shifts an organism
//! identically on all cases and keeps discriminating exactly where `bpb` ties.
//!
//! # Cost
//!
//! Two structures make this cheap enough to run every generation at
//! `pop = 16384`:
//!
//! - **Behaviour groups.** Organisms with bit-identical case-error vectors are
//!   indistinguishable to lexicase, and a converged population is mostly clones.
//!   Filtering runs over groups; the final draw is weighted by group size, which
//!   makes the result identical in distribution to filtering over individuals.
//! - **Precomputed first filters.** Only `n_cases` distinct filters can come
//!   first, so they are computed once per generation instead of once per draw.
//!   The first pass is the widest one; after it the candidate set is typically
//!   halved per case.

use rand::Rng;

use crate::fitness::score::CaseErrors;
#[allow(unused_imports)] // referenced from the module docs
use crate::fitness::score::CasePartition;

/// Reusable per-draw working memory (one per generation, not one per draw).
#[derive(Debug, Clone, Default)]
pub struct LexScratch {
    cand: Vec<u32>,
    order: Vec<u32>,
}

#[derive(Debug, Clone)]
pub struct LexicaseSampler {
    n_cases: usize,
    n_groups: usize,
    /// Group-major errors: `group_err[case * n_groups + group]`.
    group_err: Vec<f64>,
    /// Per-case ε (scaled MAD over the population).
    eps: Vec<f64>,
    /// Groups surviving case `c` used as the first filter.
    first: Vec<Vec<u32>>,
    /// CSR member lists: `members[member_start[g] .. member_start[g + 1]]`.
    member_start: Vec<u32>,
    members: Vec<u32>,
}

impl LexicaseSampler {
    /// Build from one generation's per-case errors.
    ///
    /// `eps_scale` multiplies the automatic per-case MAD; `1.0` is the published
    /// λ-ε-lexicase default. `0.0` gives strict lexicase (exact ties only).
    pub fn new(cases: &CaseErrors, eps_scale: f64) -> Self {
        let (n_cases, pop) = (cases.n_cases, cases.pop);
        if n_cases == 0 || pop == 0 {
            return Self::degenerate(pop);
        }

        // --- ε per case: median absolute deviation over finite errors ---
        let mut eps = vec![0.0f64; n_cases];
        let mut buf: Vec<f64> = Vec::with_capacity(pop);
        for (c, e) in eps.iter_mut().enumerate() {
            let col = &cases.err[c * pop..(c + 1) * pop];
            buf.clear();
            buf.extend(col.iter().copied().filter(|v| v.is_finite()));
            if buf.is_empty() {
                continue;
            }
            let med = median_in_place(&mut buf);
            for v in buf.iter_mut() {
                *v = (*v - med).abs();
            }
            *e = median_in_place(&mut buf) * eps_scale.max(0.0);
        }

        // --- behaviour groups: agents with bit-identical error vectors ---
        // Transpose to agent-major first. The sort's comparator reads a whole
        // error vector; case-major would stride it by `pop * 8` bytes, so a
        // single comparison would touch `n_cases` separate cache lines and the
        // ~n·log n comparisons would each miss. Agent-major makes a vector two
        // adjacent cache lines at `n_cases = 16`, and the whole table is 2 MiB
        // at `pop = 16384` — resident.
        let mut rows = vec![0.0f64; pop * n_cases];
        for c in 0..n_cases {
            let col = &cases.err[c * pop..(c + 1) * pop];
            for (a, &v) in col.iter().enumerate() {
                rows[a * n_cases + c] = v;
            }
        }
        let row = |a: u32| &rows[a as usize * n_cases..(a as usize + 1) * n_cases];

        let mut order: Vec<u32> = (0..pop as u32).collect();
        order.sort_unstable_by(|&a, &b| {
            for (x, y) in row(a).iter().zip(row(b)) {
                match x.total_cmp(y) {
                    std::cmp::Ordering::Equal => continue,
                    o => return o,
                }
            }
            std::cmp::Ordering::Equal
        });

        let same = |a: u32, b: u32| row(a) == row(b);

        let mut member_start: Vec<u32> = vec![0];
        let mut n_groups = 0usize;
        for i in 1..pop {
            if !same(order[i - 1], order[i]) {
                member_start.push(i as u32);
                n_groups += 1;
            }
        }
        n_groups += 1;
        member_start.push(pop as u32);
        debug_assert_eq!(member_start.len(), n_groups + 1);

        // Representative per group (the first member in sorted order). Stored
        // case-major, which is the axis the filter loop scans.
        let mut group_err = vec![0.0f64; n_cases * n_groups];
        for g in 0..n_groups {
            let rep = row(order[member_start[g] as usize]);
            for (c, &v) in rep.iter().enumerate() {
                group_err[c * n_groups + g] = v;
            }
        }

        // --- precomputed first filters ---
        let first: Vec<Vec<u32>> = (0..n_cases)
            .map(|c| {
                let col = &group_err[c * n_groups..(c + 1) * n_groups];
                let mn = col.iter().copied().fold(f64::INFINITY, f64::min);
                let thr = mn + eps[c];
                (0..n_groups as u32)
                    .filter(|&g| col[g as usize] <= thr)
                    .collect()
            })
            .collect();

        Self {
            n_cases,
            n_groups,
            group_err,
            eps,
            first,
            member_start,
            members: order,
        }
    }

    fn degenerate(pop: usize) -> Self {
        Self {
            n_cases: 0,
            n_groups: 1,
            group_err: Vec::new(),
            eps: Vec::new(),
            first: Vec::new(),
            member_start: vec![0, pop as u32],
            members: (0..pop as u32).collect(),
        }
    }

    pub fn n_cases(&self) -> usize {
        self.n_cases
    }

    pub fn n_groups(&self) -> usize {
        self.n_groups
    }

    /// Every organism is reachable — lexicase has no truncation gate. A
    /// specialist that is worst on aggregate still parents if it is best on one
    /// case, which is the whole reason to run it.
    pub fn pool(&self) -> usize {
        self.members.len()
    }

    pub fn scratch(&self) -> LexScratch {
        LexScratch {
            cand: Vec::with_capacity(self.n_groups),
            order: (0..self.n_cases as u32).collect(),
        }
    }

    /// One parent draw. Returns a genome index.
    pub fn sample_parent<R: Rng + ?Sized>(&self, rng: &mut R, sc: &mut LexScratch) -> usize {
        let pop = self.members.len();
        if pop == 0 {
            return 0;
        }
        if self.n_cases == 0 {
            return self.members[rng.gen_range(0..pop)] as usize;
        }

        let LexScratch { cand, order } = sc;
        // Fisher-Yates: `order` stays a permutation across draws, so it is
        // re-shuffled rather than rebuilt.
        for i in (1..order.len()).rev() {
            order.swap(i, rng.gen_range(0..=i));
        }

        cand.clear();
        cand.extend_from_slice(&self.first[order[0] as usize]);
        for &co in &order[1..] {
            if cand.len() <= 1 {
                break;
            }
            let c = co as usize;
            let col = &self.group_err[c * self.n_groups..(c + 1) * self.n_groups];
            let mut mn = f64::INFINITY;
            for &g in cand.iter() {
                let e = col[g as usize];
                if e < mn {
                    mn = e;
                }
            }
            let thr = mn + self.eps[c];
            cand.retain(|&g| col[g as usize] <= thr);
        }

        // Weight the final draw by group size so this matches individual-level
        // lexicase exactly rather than over-weighting rare behaviours.
        let total: u64 = cand.iter().map(|&g| self.group_len(g) as u64).sum();
        if total == 0 {
            return self.members[rng.gen_range(0..pop)] as usize;
        }
        let mut r = rng.gen_range(0..total);
        for &g in cand.iter() {
            let len = self.group_len(g) as u64;
            if r < len {
                let base = self.member_start[g as usize] as u64;
                return self.members[(base + r) as usize] as usize;
            }
            r -= len;
        }
        self.members[self.member_start[cand[0] as usize] as usize] as usize
    }

    #[inline]
    fn group_len(&self, g: u32) -> u32 {
        self.member_start[g as usize + 1] - self.member_start[g as usize]
    }
}

fn median_in_place(v: &mut [f64]) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    v.sort_unstable_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    /// Build case-major errors from an agent-major table.
    fn cases(rows: &[&[f64]]) -> CaseErrors {
        let pop = rows.len();
        let n_cases = rows[0].len();
        let mut err = vec![0.0; pop * n_cases];
        for (a, r) in rows.iter().enumerate() {
            for (c, &v) in r.iter().enumerate() {
                err[c * pop + a] = v;
            }
        }
        CaseErrors { n_cases, pop, err }
    }

    fn draw_counts(s: &LexicaseSampler, pop: usize, n: usize, seed: u64) -> Vec<usize> {
        let mut rng = ChaCha8Rng::seed_from_u64(seed);
        let mut sc = s.scratch();
        let mut counts = vec![0usize; pop];
        for _ in 0..n {
            counts[s.sample_parent(&mut rng, &mut sc)] += 1;
        }
        counts
    }

    /// The property the whole scheme exists for: agent 2 has the *worst* mean
    /// error, and would never clear a top-quarter aggregate gate, but it is the
    /// outright best on case 3. Lexicase must reproduce it.
    #[test]
    fn a_specialist_parents_despite_the_worst_aggregate() {
        let c = cases(&[
            &[1.0, 1.0, 1.0, 1.0],
            &[1.0, 1.0, 1.0, 1.0],
            &[9.0, 9.0, 9.0, 0.0],
        ]);
        let means: Vec<f64> = (0..3)
            .map(|a| (0..4).map(|k| c.err[k * 3 + a]).sum::<f64>() / 4.0)
            .collect();
        assert!(means[2] > means[0], "the premise: {means:?}");

        let s = LexicaseSampler::new(&c, 0.0);
        let counts = draw_counts(&s, 3, 4000, 1);
        // Case 3 comes first in 1/4 of draws, and wins outright there.
        assert!(counts[2] > 700, "specialist starved: {counts:?}");
        assert!(counts[2] < 1400, "specialist over-selected: {counts:?}");
    }

    #[test]
    fn a_dominated_agent_never_parents() {
        // Agent 1 is strictly worse on every case, by more than any MAD.
        let c = cases(&[&[0.0, 0.0], &[5.0, 5.0], &[0.0, 0.0]]);
        let s = LexicaseSampler::new(&c, 0.0);
        let counts = draw_counts(&s, 3, 2000, 2);
        assert_eq!(counts[1], 0, "{counts:?}");
    }

    /// Clones must not be discriminated against by their index — the group draw
    /// is weighted by group size precisely so that a behaviour held by many
    /// organisms is not down-weighted relative to a behaviour held by one.
    #[test]
    fn clones_share_weight_uniformly() {
        let rows: Vec<&[f64]> = vec![&[1.0, 2.0], &[1.0, 2.0], &[1.0, 2.0], &[1.0, 2.0]];
        let c = cases(&rows);
        let s = LexicaseSampler::new(&c, 0.0);
        assert_eq!(s.n_groups(), 1);
        let counts = draw_counts(&s, 4, 8000, 3);
        for &k in &counts {
            assert!((k as f64 - 2000.0).abs() < 250.0, "{counts:?}");
        }
    }

    #[test]
    fn group_draw_matches_individual_frequencies() {
        // Behaviour A is held by 3 clones, behaviour B by 1; both are optimal on
        // one case each. Selecting groups uniformly would give B 50%; weighting
        // by size gives it 25% of the case-B half plus nothing elsewhere.
        let rows: Vec<&[f64]> = vec![&[0.0, 9.0], &[0.0, 9.0], &[0.0, 9.0], &[9.0, 0.0]];
        let c = cases(&rows);
        let s = LexicaseSampler::new(&c, 0.0);
        assert_eq!(s.n_groups(), 2);
        let counts = draw_counts(&s, 4, 8000, 4);
        let a: usize = counts[..3].iter().sum();
        assert!(
            (a as f64 - 4000.0).abs() < 300.0,
            "behaviour A should take the case-0 half: {counts:?}"
        );
        for &k in &counts[..3] {
            assert!((k as f64 - 4000.0 / 3.0).abs() < 250.0, "{counts:?}");
        }
    }

    /// A halted organism scores `INFINITY` on the cases it never reached. It
    /// must lose to anything finite, and must not poison `min`/`ε`.
    #[test]
    fn infinite_cases_lose_to_finite_ones() {
        let c = cases(&[&[1.0, 1.0], &[0.5, f64::INFINITY], &[f64::INFINITY, 0.5]]);
        let s = LexicaseSampler::new(&c, 1.0);
        let counts = draw_counts(&s, 3, 4000, 5);
        assert_eq!(counts[0], 0, "{counts:?}");
        assert!(counts[1] > 1000 && counts[2] > 1000, "{counts:?}");
    }

    #[test]
    fn eps_admits_near_ties() {
        // Errors differ by 0.01 on both cases; the MAD is ~0.01, so ε should let
        // the near-tie through instead of handing everything to one organism.
        let c = cases(&[&[0.00, 0.00], &[0.01, 0.01], &[1.00, 1.00]]);
        let strict = LexicaseSampler::new(&c, 0.0);
        assert_eq!(draw_counts(&strict, 3, 2000, 6)[1], 0);
        let soft = LexicaseSampler::new(&c, 1.0);
        assert!(draw_counts(&soft, 3, 2000, 6)[1] > 400);
    }

    #[test]
    fn zero_cases_is_uniform() {
        let c = CaseErrors {
            n_cases: 0,
            pop: 5,
            err: Vec::new(),
        };
        let s = LexicaseSampler::new(&c, 1.0);
        let counts = draw_counts(&s, 5, 5000, 7);
        for &k in &counts {
            assert!((k as f64 - 1000.0).abs() < 200.0, "{counts:?}");
        }
    }

    /// Every ordering of the cases, each exactly once.
    fn for_each_case_order(order: &mut Vec<usize>, k: usize, f: &mut dyn FnMut(&[usize])) {
        if k == order.len() {
            f(order);
            return;
        }
        for i in k..order.len() {
            order.swap(k, i);
            for_each_case_order(order, k + 1, f);
            order.swap(k, i);
        }
    }

    /// The textbook algorithm over *individuals*, evaluated exactly: shuffle the
    /// case order, keep the candidates within `min + ε` on each case in turn,
    /// draw uniformly from the survivors. Averaging over every ordering with
    /// equal weight *is* the distribution a uniform shuffle induces, so this is
    /// the exact answer rather than a second sampler to disagree with.
    ///
    /// `ε` is fixed per case from the whole population (the semi-dynamic λ-ε
    /// form [`LexicaseSampler`] implements); only `min` moves with the candidate
    /// set. Nothing here knows about behaviour groups or precomputed filters —
    /// that is the point.
    fn exact_lexicase_dist(err: &[f64], n_cases: usize, pop: usize, eps_scale: f64) -> Vec<f64> {
        let mut eps = vec![0.0f64; n_cases];
        for (c, e) in eps.iter_mut().enumerate() {
            let mut buf: Vec<f64> = err[c * pop..(c + 1) * pop]
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            if buf.is_empty() {
                continue;
            }
            let med = median_in_place(&mut buf);
            for v in buf.iter_mut() {
                *v = (*v - med).abs();
            }
            *e = median_in_place(&mut buf) * eps_scale;
        }

        let mut probs = vec![0.0f64; pop];
        let mut n_orders = 0usize;
        let mut order: Vec<usize> = (0..n_cases).collect();
        for_each_case_order(&mut order, 0, &mut |ord: &[usize]| {
            n_orders += 1;
            let mut cand: Vec<usize> = (0..pop).collect();
            for &c in ord {
                if cand.len() <= 1 {
                    break;
                }
                let col = &err[c * pop..(c + 1) * pop];
                let mn = cand.iter().map(|&a| col[a]).fold(f64::INFINITY, f64::min);
                let thr = mn + eps[c];
                cand.retain(|&a| col[a] <= thr);
            }
            if cand.is_empty() {
                // Only reachable if a whole case is non-finite and not INFINITY;
                // both sides then fall back to a uniform draw.
                for p in probs.iter_mut() {
                    *p += 1.0 / pop as f64;
                }
            } else {
                let w = 1.0 / cand.len() as f64;
                for &a in &cand {
                    probs[a] += w;
                }
            }
        });
        for p in probs.iter_mut() {
            *p /= n_orders as f64;
        }
        probs
    }

    /// [`LexicaseSampler`] must reproduce individual-level ε-lexicase exactly.
    ///
    /// The behaviour grouping, the group-size weighting, the precomputed first
    /// filters and the re-shuffled `order` buffer are all *optimisations of this
    /// one algorithm*, and none of them is pinned down by the hand-built
    /// fixtures above — those check specific behaviours, not the distribution.
    /// Each shortcut fails this loudly when broken: replacing the group-size
    /// weight with 1, `0..=i` with `0..i` in the shuffle, the candidate `min`
    /// with the population `min`, `<= thr` with `< thr` in `first`, or
    /// `members[base + r]` with `members[base]` each fail by trial 7 or earlier.
    ///
    /// Tolerance: at `DRAWS = 25_000` an empirical frequency has binomial sd at
    /// most `0.5 / sqrt(25_000) = 0.00316`, so `TOL = 0.02` is 6.3 sd; over the
    /// 216 (trial, agent) comparisons made here that is a ~3e-8 chance of a
    /// spurious failure. The seeds are fixed, so the outcome is in fact
    /// deterministic — the margin only says the shipped seed is not a lucky one.
    /// Measured worst deviation on a correct sampler is 0.0085.
    #[test]
    fn matches_exact_individual_level_lexicase() {
        const TRIALS: usize = 48;
        const DRAWS: usize = 25_000;
        const TOL: f64 = 0.02;

        let mut pop_rng = ChaCha8Rng::seed_from_u64(0x1E_CA5E);
        for trial in 0..TRIALS {
            let pop = pop_rng.gen_range(2..=7usize);
            let n_cases = pop_rng.gen_range(1..=5usize);
            let eps_scale = if trial % 2 == 0 { 0.0 } else { 1.0 };
            // Few distinct error levels, so exact ties, clones and whole
            // behaviour groups actually occur — the regime the grouping exists
            // for, and one a continuous fixture would never reach.
            let levels = pop_rng.gen_range(2..=4u32) as f64;
            let mut err: Vec<f64> = (0..n_cases * pop)
                .map(|_| (pop_rng.gen::<f64>() * levels).floor())
                .collect();
            // A halted organism reads INFINITY on the cases it never reached.
            if trial % 5 == 0 {
                for _ in 0..2 {
                    let i = pop_rng.gen_range(0..err.len());
                    err[i] = f64::INFINITY;
                }
            }

            let expected = exact_lexicase_dist(&err, n_cases, pop, eps_scale);
            let s = LexicaseSampler::new(
                &CaseErrors {
                    n_cases,
                    pop,
                    err: err.clone(),
                },
                eps_scale,
            );
            let mut sc = s.scratch();
            let mut rng = ChaCha8Rng::seed_from_u64(0x5EED + trial as u64);
            let mut counts = vec![0usize; pop];
            for _ in 0..DRAWS {
                counts[s.sample_parent(&mut rng, &mut sc)] += 1;
            }
            for a in 0..pop {
                let got = counts[a] as f64 / DRAWS as f64;
                assert!(
                    (got - expected[a]).abs() < TOL,
                    "trial {trial} (pop={pop} n_cases={n_cases} eps_scale={eps_scale}) \
                     agent {a}: sampled {got:.4}, exact {:.4}\ncase-major errors: {err:?}",
                    expected[a],
                );
            }
        }
    }
}
