//! Synchronous replacement with identical two-draw tournaments in both arms.

use anyhow::{ensure, Result};
use clap::ValueEnum;
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum Ecology {
    Global,
    Local,
}

/// Five-site von Neumann neighbourhood on a square torus, including self.
/// Requiring side >= 3 prevents repeated sites from biasing the local draw.
fn neighbours(site: usize, side: usize) -> [usize; 5] {
    let row = site / side;
    let col = site % side;
    [
        site,
        ((row + side - 1) % side) * side + col,
        ((row + 1) % side) * side + col,
        row * side + (col + side - 1) % side,
        row * side + (col + 1) % side,
    ]
}

pub fn grid_side(pop: usize) -> Result<usize> {
    let side = (pop as f64).sqrt() as usize;
    ensure!(
        side >= 3 && side.checked_mul(side) == Some(pop),
        "population must be a square of side >= 3 in both matched arms"
    );
    Ok(side)
}

/// Parents are drawn with replacement. Even the worst resident can reproduce
/// by being drawn twice. This is nonzero support, not protection from extinction.
pub fn parents(rng: &mut impl Rng, scores: &[f64], ecology: Ecology) -> Result<Vec<usize>> {
    let side = grid_side(scores.len())?;
    ensure!(
        scores.iter().all(|x| x.is_finite()),
        "nonfinite selection score"
    );
    Ok((0..scores.len())
        .map(|site| {
            let local = neighbours(site, side);
            let mut draw = || match ecology {
                Ecology::Global => rng.gen_range(0..scores.len()),
                Ecology::Local => local[rng.gen_range(0..local.len())],
            };
            let a = draw();
            let b = draw();
            if scores[a] < scores[b] || (scores[a] == scores[b] && rng.gen_bool(0.5)) {
                a
            } else {
                b
            }
        })
        .collect())
}

/// Uncorrected exp(H) of the observed categorical distribution. Not an iid
/// estimate or a claim about functional diversity.
pub fn effective_count(counts: &[usize]) -> f64 {
    let total = counts.iter().sum::<usize>() as f64;
    if total == 0.0 {
        return 0.0;
    }
    (-counts
        .iter()
        .filter(|&&n| n > 0)
        .map(|&n| {
            let p = n as f64 / total;
            p * p.ln()
        })
        .sum::<f64>())
    .exp()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::stream_rng;

    #[test]
    fn local_offspring_only_use_neighbours_and_worst_can_reproduce() {
        let scores: Vec<_> = (0..25).map(|i| i as f64).collect();
        let mut rng = stream_rng(8, 1);
        let mut worst_survived = false;
        for _ in 0..512 {
            for (site, parent) in parents(&mut rng, &scores, Ecology::Local)
                .unwrap()
                .into_iter()
                .enumerate()
            {
                assert!(neighbours(site, 5).contains(&parent));
                worst_survived |= parent == 24;
            }
        }
        assert!(
            worst_survived,
            "with-replacement tournament must not truncate the worst"
        );
    }

    #[test]
    fn tournaments_read_order_not_spacing() {
        let ranks: Vec<_> = (0..25).map(|i| (i / 3) as f64).collect();
        let spaced: Vec<_> = ranks.iter().map(|&x| x.exp()).collect();
        for ecology in [Ecology::Global, Ecology::Local] {
            assert_eq!(
                parents(&mut stream_rng(7, 2), &ranks, ecology).unwrap(),
                parents(&mut stream_rng(7, 2), &spaced, ecology).unwrap()
            );
        }
    }

    #[test]
    fn tied_global_tournaments_do_not_privilege_low_indices() {
        let mut rng = stream_rng(9, 1);
        let mut counts = [0usize; 9];
        for _ in 0..4096 {
            for p in parents(&mut rng, &[1.0; 9], Ecology::Global).unwrap() {
                counts[p] += 1;
            }
        }
        assert!(
            counts.iter().all(|&n| (3700..4500).contains(&n)),
            "{counts:?}"
        );
    }
}
