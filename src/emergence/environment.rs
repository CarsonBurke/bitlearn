//! Hidden prediction-environment diagnostics, not natural-text compression scores.
//!
//! Each adjacent pair contains one independently sampled life and its exact bitwise
//! complement. Callers must reset the organism before every life: an input-blind
//! predictor then emits the same probability at each position of both lives, so
//! its aggregate loss is at least 8 bits/byte, even if it has an autonomous clock.
//! Latent parameters and fitted statistics are never organism inputs or rewards.

use anyhow::{bail, ensure, Context, Result};
use clap::ValueEnum;
use rand::Rng;
use serde::{Deserialize, Serialize};

use crate::rng::stream_rng;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Environment {
    #[default]
    Text,
    HiddenBias,
    HiddenMarkov,
}

pub struct GeneratedBatch {
    /// MSB-first packed bits, in adjacent complementary lives of `window_bytes`.
    pub bytes: Vec<u8>,
    /// Realized loss under the true latent distribution, in bits per byte.
    pub oracle_bpb: f64,
    /// In-sample loss of one shared lag-one mapping fitted across all lives,
    /// with a fair first bit per life. Not a causal predictor or text score.
    pub lag1_oracle_bpb: f64,
    pub lives: usize,
}

/// Generate only observations and report-only diagnostics, independently of the
/// search RNG. `Text` is handled by the caller's actual corpus-window selection.
pub fn generate(
    kind: Environment,
    seed: u64,
    stream: u64,
    window_bytes: usize,
    lives: usize,
) -> Result<GeneratedBatch> {
    if kind == Environment::Text {
        bail!("text environments require actual corpus windows selected by the caller");
    }
    ensure!(window_bytes > 0, "synthetic window_bytes must be positive");
    ensure!(
        lives > 0 && lives % 2 == 0,
        "synthetic lives must be positive and even for complementary reset pairs"
    );
    let total_bytes = window_bytes
        .checked_mul(lives)
        .context("synthetic batch byte size overflow")?;
    let pair_bytes = window_bytes
        .checked_mul(2)
        .context("synthetic pair byte size overflow")?;
    // The shared transition counts are bounded by all bits in the batch.
    total_bytes
        .checked_mul(8)
        .context("synthetic batch bit size overflow")?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(total_bytes)
        .context("allocating synthetic prediction-environment bytes")?;
    bytes.resize(total_bytes, 0);

    let mut rng = stream_rng(seed, stream);
    let mut oracle_bits = 0.0;
    let mut lag1_counts = [[0usize; 2]; 2];
    for pair in bytes.chunks_exact_mut(pair_bytes) {
        let p0 = rng.gen_range(0.05..=0.95);
        let p1 = match kind {
            Environment::HiddenBias => p0,
            Environment::HiddenMarkov => rng.gen_range(0.05..=0.95),
            Environment::Text => unreachable!(),
        };
        let probabilities = [p0, p1];
        let mut previous: Option<usize> = None;
        let mut marginal = [0usize; 2];
        let mut transitions = [[0usize; 2]; 2];
        let (original, complement) = pair.split_at_mut(window_bytes);
        for (byte, inverse) in original.iter_mut().zip(complement) {
            let mut packed = 0u8;
            for _ in 0..8 {
                let p = match previous {
                    Some(prev) => probabilities[prev],
                    None if kind == Environment::HiddenMarkov => 0.5,
                    None => p0,
                };
                let bit = usize::from(rng.gen_bool(p));
                packed = (packed << 1) | bit as u8;
                marginal[bit] += 1;
                if let Some(prev) = previous {
                    transitions[prev][bit] += 1;
                }
                previous = Some(bit);
            }
            *byte = packed;
            *inverse = !packed;
        }
        let true_loss = match kind {
            Environment::HiddenBias => latent_loss(marginal, p0),
            Environment::HiddenMarkov => {
                1.0 + latent_loss(transitions[0], p0) + latent_loss(transitions[1], p1)
            }
            Environment::Text => unreachable!(),
        };
        // Complementing bias maps p to 1-p; complementing Markov parameters
        // maps (p0, p1) to (1-p1, 1-p0). True loss is invariant under this
        // relabelling; shared fit counts include both lives without rescanning.
        oracle_bits += 2.0 * true_loss;
        for prev in 0..2 {
            for bit in 0..2 {
                lag1_counts[prev][bit] += transitions[prev][bit];
                lag1_counts[1 - prev][1 - bit] += transitions[prev][bit];
            }
        }
    }
    let lag1_bits = lives as f64 + fitted_loss(lag1_counts[0]) + fitted_loss(lag1_counts[1]);
    Ok(GeneratedBatch {
        bytes,
        oracle_bpb: oracle_bits / total_bytes as f64,
        lag1_oracle_bpb: lag1_bits / total_bytes as f64,
        lives,
    })
}

fn latent_loss(counts: [usize; 2], p: f64) -> f64 {
    -(counts[0] as f64 * (1.0 - p).log2() + counts[1] as f64 * p.log2())
}

/// Maximum-likelihood conditional loss, with 0 log(0) = 0. An unvisited
/// previous-bit state contributes zero, not an invented pseudocount.
fn fitted_loss(counts: [usize; 2]) -> f64 {
    let total = (counts[0] + counts[1]) as f64;
    counts
        .into_iter()
        .filter(|&count| count != 0)
        .map(|count| -(count as f64) * (count as f64 / total).log2())
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_is_deterministic_and_pairs_every_byte_including_tails() {
        for kind in [Environment::HiddenBias, Environment::HiddenMarkov] {
            // Odd byte windows exercise tails and pair boundaries, rather than
            // silently dropping bytes to align with a machine word.
            for window in [1, 3, 9] {
                let a = generate(kind, 19, 71, window, 6).unwrap();
                let b = generate(kind, 19, 71, window, 6).unwrap();
                assert_eq!(a.bytes, b.bytes);
                assert_eq!(a.oracle_bpb, b.oracle_bpb);
                assert_eq!(a.lag1_oracle_bpb, b.lag1_oracle_bpb);
                assert_eq!(a.lives, 6);
                assert_eq!(a.bytes.len(), window * 6);
                for pair in a.bytes.chunks_exact(window * 2) {
                    for offset in 0..window {
                        assert_eq!(pair[offset] ^ pair[window + offset], u8::MAX);
                    }
                }
                // Extending a batch cannot change an earlier reset pair.
                let prefix = generate(kind, 19, 71, window, 2).unwrap();
                assert_eq!(&a.bytes[..window * 2], prefix.bytes);
            }
        }
    }

    #[test]
    fn packed_observations_and_oracles_match_reset_aware_accounting() {
        for kind in [Environment::HiddenBias, Environment::HiddenMarkov] {
            for window in [1, 3, 9] {
                let batch = generate(kind, 43, 29, window, 6).unwrap();
                let mut rng = stream_rng(43, 29);
                let mut expected_true_bits = 0.0;
                let mut expected_lag1_counts = [[0usize; 2]; 2];
                for pair in batch.bytes.chunks_exact(window * 2) {
                    let p0 = rng.gen_range(0.05..=0.95);
                    let p1 = if kind == Environment::HiddenMarkov {
                        rng.gen_range(0.05..=0.95)
                    } else {
                        p0
                    };
                    let mut previous = None;
                    for &byte in &pair[..window] {
                        for shift in (0..8).rev() {
                            let p = match previous {
                                None if kind == Environment::HiddenMarkov => 0.5,
                                Some(1) => p1,
                                _ => p0,
                            };
                            let observed = (byte >> shift) & 1;
                            assert_eq!(observed, u8::from(rng.gen_bool(p)));
                            previous = Some(observed);
                        }
                    }
                    // Score both actual lives, transforming the complementary
                    // latent parameters explicitly, without joining boundaries.
                    for (life_index, life) in pair.chunks_exact(window).enumerate() {
                        let parameters = if life_index == 0 {
                            [p0, p1]
                        } else {
                            [1.0 - p1, 1.0 - p0]
                        };
                        let bits: Vec<_> = life
                            .iter()
                            .flat_map(|byte| (0..8).rev().map(move |shift| (byte >> shift) & 1))
                            .collect();
                        for (index, &bit) in bits.iter().enumerate() {
                            let p = if index == 0 {
                                if kind == Environment::HiddenMarkov {
                                    0.5
                                } else {
                                    parameters[0]
                                }
                            } else {
                                parameters[bits[index - 1] as usize]
                            };
                            expected_true_bits -= if bit == 1 { p } else { 1.0 - p }.log2();
                        }
                        for transition in bits.windows(2) {
                            expected_lag1_counts[transition[0] as usize][transition[1] as usize] +=
                                1;
                        }
                    }
                }
                let mut expected_lag1_bits = batch.lives as f64;
                for counts in expected_lag1_counts {
                    let total = (counts[0] + counts[1]) as f64;
                    for count in counts.into_iter().filter(|&count| count > 0) {
                        expected_lag1_bits -= count as f64 * (count as f64 / total).log2();
                    }
                }
                let bytes = batch.bytes.len() as f64;
                assert!((batch.oracle_bpb - expected_true_bits / bytes).abs() < 1e-12);
                assert!((batch.lag1_oracle_bpb - expected_lag1_bits / bytes).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn empty_and_deterministic_transition_rows_have_zero_fitted_loss() {
        assert_eq!(fitted_loss([0, 0]), 0.0);
        assert_eq!(fitted_loss([7, 0]), 0.0);
        assert_eq!(fitted_loss([0, 7]), 0.0);
        assert_eq!(fitted_loss([3, 3]), 6.0);
    }

    #[test]
    fn rejects_text_invalid_dimensions_and_size_overflow() {
        assert!(generate(Environment::Text, 1, 2, 1, 2)
            .err()
            .unwrap()
            .to_string()
            .contains("corpus windows"));
        for kind in [Environment::HiddenBias, Environment::HiddenMarkov] {
            for (window, lives) in [(0, 2), (1, 0), (1, 1), (1, 3), (usize::MAX, 2)] {
                assert!(generate(kind, 1, 2, window, lives).is_err());
            }
            assert!(generate(kind, 1, 2, usize::MAX / 8 + 1, 2).is_err());
        }
    }
}
