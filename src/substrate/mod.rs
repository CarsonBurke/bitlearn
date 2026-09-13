//! Homogeneous reversible stream-and-collide lattice gas.
//! Particle velocities and mass-conserving reactions are physics; no circuits are seeded.
//! The 2D planar subsystem is Margolus's mirrorless soft-sphere model, including
//! rest particles. Computational universality needs constructed configurations and
//! scalable space/time; it is not a claim about this fixed online task boundary.
use anyhow::{ensure, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod diagnostics;
pub mod runner;
pub mod tensorboard;
pub mod viewer;
pub const EPS: f64 = 1.0 / 65536.0;
pub const PHYSICS: &str = "soft-sphere-lattice-gas-v5";
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shape {
    pub dims: Vec<usize>,
}

impl Shape {
    pub fn uniform(dimensions: usize, side: usize) -> Result<Self> {
        ensure!(
            (2..=4).contains(&dimensions),
            "dimensions must be 2, 3, or 4"
        );
        let shape = Self {
            dims: vec![side; dimensions],
        };
        shape.validate()?;
        Ok(shape)
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            (2..=4).contains(&self.dims.len()),
            "dimensions must be 2, 3, or 4"
        );
        ensure!(
            self.dims.iter().all(|&d| d >= 2),
            "every axis must have length >= 2"
        );
        let count = self.dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        ensure!(
            count.is_some_and(|n| n <= i32::MAX as usize),
            "shape exceeds supported CUDA indexing"
        );
        Ok(())
    }

    /// Saturation allows untrusted shapes to reach validation without overflow.
    pub fn volume(&self) -> usize {
        self.dims.iter().fold(1usize, |n, &d| n.saturating_mul(d))
    }

    pub fn strides(&self) -> Vec<usize> {
        let mut stride = 1usize;
        self.dims
            .iter()
            .map(|&d| {
                let current = stride;
                stride = stride.saturating_mul(d);
                current
            })
            .collect()
    }

    pub fn channel_count(&self) -> usize {
        1 + 4 * self.dims.len() * (self.dims.len() - 1)
    }
    pub fn valid_mask(&self) -> u64 {
        (1u64 << self.channel_count()) - 1
    }
    pub fn default_steps_per_bit(&self) -> u32 {
        1
    }

    /// Rest, then four diagonals and four compounds for each coordinate plane.
    pub fn velocities(&self) -> Vec<Vec<i8>> {
        let d = self.dims.len();
        let mut out = vec![vec![0; d]];
        for a in 0..d {
            for b in a + 1..d {
                for (va, vb) in [
                    (1, 1),
                    (1, -1),
                    (-1, 1),
                    (-1, -1),
                    (1, 0),
                    (-1, 0),
                    (0, 1),
                    (0, -1),
                ] {
                    let mut v = vec![0; d];
                    v[a] = va;
                    v[b] = vb;
                    out.push(v);
                }
            }
        }
        out
    }

    /// Caller has validated the shape, axis and site.
    pub fn neighbor(&self, site: usize, axis: usize, forward: bool) -> usize {
        let stride = self.dims[..axis].iter().product();
        neighbor_at(site, self.dims[axis], stride, forward)
    }
}

fn neighbor_at(site: usize, length: usize, stride: usize, forward: bool) -> usize {
    let coordinate = site / stride % length;
    if forward {
        if coordinate + 1 == length {
            site - (length - 1) * stride
        } else {
            site + stride
        }
    } else if coordinate == 0 {
        site + (length - 1) * stride
    } else {
        site - stride
    }
}

/// A perpendicular diagonal pair reversibly forms its moving mass-two compound.
/// Every other encounter passes through, including encounters with a rest particle.
pub fn collide(mask: u64) -> u64 {
    let count = mask.count_ones();
    if mask & 1 != 0 || !(count == 1 || count == 2) {
        return mask;
    }
    let first = mask.trailing_zeros() as usize - 1;
    let base = 1 + 8 * (first / 8);
    let local = mask >> base;
    if count == 1 {
        let position = first % 8;
        if position < 4 {
            return mask;
        }
        let pair = match position - 4 {
            0 => 3,
            1 => 12,
            2 => 5,
            _ => 10,
        };
        return pair << base;
    }
    let compound = match local {
        3 => 4,
        12 => 5,
        5 => 6,
        10 => 7,
        _ => return mask,
    };
    1u64 << (base + compound)
}

pub fn validate_state(shape: &Shape, state: &[u64]) -> Result<()> {
    shape.validate()?;
    ensure!(
        state.len() == shape.volume(),
        "state length does not match shape"
    );
    let forbidden = !shape.valid_mask();
    ensure!(
        state.iter().all(|&word| word & forbidden == 0),
        "state contains unsupported particle channels"
    );
    Ok(())
}

/// Exact integer oracle; production evolution uses CUDA only.
pub fn advance_reference(shape: &Shape, state: &mut [u64], steps: u64) -> Result<()> {
    validate_state(shape, state)?;
    let velocities = shape.velocities();
    let strides = shape.strides();
    let mut next = vec![0u64; state.len()];
    for _ in 0..steps {
        for (site, word) in next.iter_mut().enumerate() {
            let mut arrival = 0u64;
            for (channel, velocity) in velocities.iter().enumerate() {
                let mut source = site;
                for (axis, &v) in velocity.iter().enumerate() {
                    if v != 0 {
                        source = neighbor_at(source, shape.dims[axis], strides[axis], v < 0);
                    }
                }
                arrival |= state[source] & (1u64 << channel);
            }
            *word = collide(arrival);
        }
        state.copy_from_slice(&next);
    }
    Ok(())
}

pub fn density(shape: &Shape, word: u64) -> f64 {
    (word & !1).count_ones() as f64 / (shape.channel_count() - 1) as f64
}

/// Integer mass and momentum, excluding no physical species. A compound has mass two.
pub fn conserved(shape: &Shape, state: &[u64]) -> Result<(u64, Vec<i64>)> {
    validate_state(shape, state)?;
    let velocities = shape.velocities();
    let mut mass = 0u64;
    let mut momentum = vec![0i64; shape.dims.len()];
    for &word in state {
        for (channel, v) in velocities.iter().enumerate() {
            if word & (1u64 << channel) == 0 {
                continue;
            }
            let weight = if channel > 0 && (channel - 1) % 8 >= 4 {
                2
            } else {
                1
            };
            mass += weight;
            for (p, &speed) in momentum.iter_mut().zip(v) {
                *p += weight as i64 * speed as i64;
            }
        }
    }
    Ok((mass, momentum))
}

/// Corpus-blind independent occupancy, not an engineered pattern.
pub fn sample_state<R: Rng + ?Sized>(shape: &Shape, rng: &mut R) -> Vec<u64> {
    (0..shape.volume())
        .map(|_| {
            let mut word = 0;
            for bit in 0..shape.channel_count() {
                if rng.gen_ratio(1, 8) {
                    word |= 1u64 << bit;
                }
            }
            word
        })
        .collect()
}

pub fn probability(mean: f64) -> f64 {
    EPS + (1.0 - 2.0 * EPS) * mean
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Boundary {
    pub input: usize,
    pub output_start: usize,
    pub output_count: usize,
    pub steps_per_bit: u32,
}

impl Boundary {
    pub fn validate(&self, shape: &Shape) -> Result<()> {
        shape.validate()?;
        ensure!(
            self.input < shape.volume(),
            "input site is outside the world"
        );
        ensure!(
            self.output_count > 0
                && self
                    .output_start
                    .checked_add(self.output_count)
                    .is_some_and(|end| end <= shape.volume()),
            "output region is outside the world"
        );
        ensure!(self.steps_per_bit > 0, "steps_per_bit must be positive");
        Ok(())
    }

    pub fn for_shape(shape: &Shape, steps_per_bit: u32) -> Self {
        Self {
            input: 0,
            output_start: shape.volume() / 2,
            output_count: 32.min(shape.volume() / 2),
            steps_per_bit: if steps_per_bit == 0 {
                shape.default_steps_per_bit()
            } else {
                steps_per_bit
            },
        }
    }
}

#[derive(Clone, Debug)]
pub struct ScoreRequest {
    pub boundary: Boundary,
    pub neutral_prefix_bits: usize,
    pub score_start_bit: usize,
    pub score_end_bit: usize,
    pub capture_terminal: bool,
}

impl ScoreRequest {
    pub fn validate(&self, shape: &Shape, inputs: &[u8], targets: &[u8]) -> Result<()> {
        self.boundary.validate(shape)?;
        ensure!(
            !inputs.is_empty() && inputs.len() == targets.len(),
            "input and target byte lengths must agree and be nonzero"
        );
        let bits = inputs
            .len()
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("bit count overflow"))?;
        ensure!(
            self.score_start_bit < self.score_end_bit && self.score_end_bit <= bits,
            "invalid scored bit interval"
        );
        ensure!(
            self.neutral_prefix_bits <= bits,
            "neutral prefix exceeds input"
        );
        ensure!(
            (bits as u64)
                .checked_mul(self.boundary.steps_per_bit as u64)
                .is_some(),
            "prediction step counter overflow"
        );
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct BatchScore {
    pub loss_bits: Vec<f64>,
    pub terminal: Option<Vec<Vec<u64>>>,
}

/// Predict before changing only the input channel; targets never enter state.
pub fn score_reference(
    shape: &Shape,
    state: &[u64],
    inputs: &[u8],
    targets: &[u8],
    request: &ScoreRequest,
) -> Result<(f64, Vec<u64>)> {
    validate_state(shape, state)?;
    request.validate(shape, inputs, targets)?;
    let mut state = state.to_vec();
    let boundary = &request.boundary;
    let mut loss = 0.0;
    for bit in 0..inputs.len() * 8 {
        if (request.score_start_bit..request.score_end_bit).contains(&bit) {
            let occupied: u64 = state
                [boundary.output_start..boundary.output_start + boundary.output_count]
                .iter()
                .map(|&w| (w & !1).count_ones() as u64)
                .sum();
            let mean = occupied as f64
                / (boundary.output_count as f64 * (shape.channel_count() - 1) as f64);
            let p = probability(mean);
            let target = (targets[bit / 8] >> (7 - bit % 8)) & 1;
            loss -= if target == 1 {
                p.log2()
            } else {
                (1.0 - p).log2()
            };
        }
        let revealed =
            bit >= request.neutral_prefix_bits && (inputs[bit / 8] >> (7 - bit % 8)) & 1 != 0;
        state[boundary.input] = (state[boundary.input] & !2) | if revealed { 2 } else { 0 };
        advance_reference(shape, &mut state, boundary.steps_per_bit as u64)?;
    }
    Ok((loss, state))
}
