//! Homogeneous, writable polynomial cellular computation.
//!
//! Each phase applies the conservative multiaffine billiard-ball rule to disjoint
//! 2x2 blocks in one coordinate plane. Every plane receives both Margolus
//! partitions. Boolean configurations reproduce the published universal BBM.
//! Copying a Boolean 2D configuration identically along extra coordinates makes
//! every extra-plane block empty, full, or an adjacent pair (all fixed points),
//! so the original universal computation embeds in the higher-dimensional law.
//! This is a computational-capability result, not a claim of evolved learning.

use anyhow::{ensure, Result};
use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod diagnostics;
pub mod runner;
pub mod tensorboard;
pub mod viewer;

pub const BBM: [u8; 16] = [0, 8, 4, 3, 2, 5, 9, 7, 1, 6, 10, 11, 12, 13, 14, 15];
pub const EPS: f64 = 1.0 / 65536.0;
pub const PHYSICS: &str = "conservative-multiaffine-bbm-all-planes-v3";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Shape {
    pub dims: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Phase {
    pub axis_a: usize,
    pub axis_b: usize,
    pub parity: usize,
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
            self.dims.iter().all(|&d| d >= 2 && d % 2 == 0),
            "every axis must have positive even length >= 2"
        );
        let count = self.dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
        ensure!(
            count.is_some_and(|n| n <= i32::MAX as usize),
            "shape exceeds supported CUDA indexing"
        );
        Ok(())
    }

    /// Saturation allows validation of untrusted shapes without arithmetic panic.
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

    pub fn schedule(&self) -> Vec<Phase> {
        let mut phases = Vec::new();
        for axis_a in 0..self.dims.len() {
            for axis_b in axis_a + 1..self.dims.len() {
                for parity in 0..2 {
                    phases.push(Phase {
                        axis_a,
                        axis_b,
                        parity,
                    });
                }
            }
        }
        phases
    }

    /// Caller has validated shape, phase, and block < volume/4.
    /// Corner order is [00, 10, 01, 11], with axis_a the first bit.
    pub fn corners(&self, mut block: usize, phase: Phase) -> [usize; 4] {
        let mut stride = 1usize;
        let mut origin = 0usize;
        let mut delta_a = 0isize;
        let mut delta_b = 0isize;
        for (axis, &length) in self.dims.iter().enumerate() {
            let paired = axis == phase.axis_a || axis == phase.axis_b;
            let blocks = if paired { length / 2 } else { length };
            let coordinate = block % blocks;
            block /= blocks;
            let coordinate = if paired {
                2 * coordinate + phase.parity
            } else {
                coordinate
            };
            origin += coordinate * stride;
            let delta = if coordinate + 1 == length {
                -((length - 1) as isize * stride as isize)
            } else {
                stride as isize
            };
            if axis == phase.axis_a {
                delta_a = delta;
            }
            if axis == phase.axis_b {
                delta_b = delta;
            }
            stride *= length;
        }
        [
            origin,
            (origin as isize + delta_a) as usize,
            (origin as isize + delta_b) as usize,
            (origin as isize + delta_a + delta_b) as usize,
        ]
    }
}

/// Successive affine interpolation defines an unambiguous f32 operation order.
/// The rule is polynomial in real arithmetic; corners are exact in f32.
/// Conserves the sum in real arithmetic, as every Boolean collision does.
/// No restoration: graded data can travel through or remain inside Boolean
/// structures without being forced to an endpoint. Generic soft fields can mix;
/// neither conservation nor Boolean universality establishes discoverability.
pub fn block_update(input: [f32; 4]) -> [f32; 4] {
    let mut values = [[0.0f32; 4]; 16];
    for (word, row) in values.iter_mut().enumerate() {
        for (bit, value) in row.iter_mut().enumerate() {
            *value = ((BBM[word] >> bit) & 1) as f32;
        }
    }
    let mut count = 16;
    for weight in input {
        count /= 2;
        for row in 0..count {
            for bit in 0..4 {
                let a = values[2 * row][bit];
                let b = values[2 * row + 1][bit];
                values[row][bit] = a + (b - a) * weight;
            }
        }
    }
    values[0]
}

pub fn validate_state(shape: &Shape, state: &[f32]) -> Result<()> {
    shape.validate()?;
    ensure!(
        state.len() == shape.volume(),
        "state length does not match shape"
    );
    ensure!(
        state
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
        "state must contain finite values in [0,1]"
    );
    Ok(())
}

pub fn advance_reference(
    shape: &Shape,
    state: &mut [f32],
    start_phase: u64,
    phases: u64,
) -> Result<()> {
    validate_state(shape, state)?;
    ensure!(
        start_phase.checked_add(phases).is_some(),
        "phase counter overflow"
    );
    let schedule = shape.schedule();
    for offset in 0..phases {
        let phase = schedule[((start_phase + offset) % schedule.len() as u64) as usize];
        for block in 0..shape.volume() / 4 {
            let indices = shape.corners(block, phase);
            let values = block_update(indices.map(|i| state[i]));
            for (i, value) in indices.into_iter().zip(values) {
                state[i] = value;
            }
        }
    }
    validate_state(shape, state)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Boundary {
    pub input: usize,
    pub output_start: usize,
    pub output_count: usize,
    pub phases_per_bit: u32,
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
        ensure!(self.phases_per_bit > 0, "phases_per_bit must be positive");
        Ok(())
    }

    pub fn for_shape(shape: &Shape, phases_per_bit: u32) -> Self {
        let output_count = 32.min(shape.volume() / 2);
        // A whole all-plane cycle removes bit-dependent schedule aliasing.
        // In the default 4D side-8 world it also spans the port light cone.
        let phases_per_bit = if phases_per_bit == 0 {
            (shape.dims.len() * (shape.dims.len() - 1)) as u32
        } else {
            phases_per_bit
        };
        Self {
            input: 0,
            output_start: shape.volume() / 2,
            output_count,
            phases_per_bit,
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
                .checked_mul(self.boundary.phases_per_bit as u64)
                .is_some(),
            "prediction phase counter overflow"
        );
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct BatchScore {
    pub loss_bits: Vec<f64>,
    pub terminal: Option<Vec<Vec<f32>>>,
}

/// Small deterministic correctness oracle, never a production inference backend.
pub fn score_reference(
    shape: &Shape,
    state: &[f32],
    inputs: &[u8],
    targets: &[u8],
    request: &ScoreRequest,
) -> Result<(f64, Vec<f32>)> {
    validate_state(shape, state)?;
    request.validate(shape, inputs, targets)?;
    let mut state = state.to_vec();
    let boundary = &request.boundary;
    let mut loss = 0.0f64;
    let mut phase = 0u64;
    for bit in 0..inputs.len() * 8 {
        if (request.score_start_bit..request.score_end_bit).contains(&bit) {
            let total: f64 = state
                [boundary.output_start..boundary.output_start + boundary.output_count]
                .iter()
                .map(|&v| v as f64)
                .sum();
            let p = EPS + (1.0 - 2.0 * EPS) * total / boundary.output_count as f64;
            let target = (targets[bit / 8] >> (7 - bit % 8)) & 1;
            loss -= if target == 1 {
                p.log2()
            } else {
                (1.0 - p).log2()
            };
        }
        state[boundary.input] = if bit < request.neutral_prefix_bits {
            0.5
        } else {
            ((inputs[bit / 8] >> (7 - bit % 8)) & 1) as f32
        };
        advance_reference(shape, &mut state, phase, boundary.phases_per_bit as u64)?;
        phase += boundary.phases_per_bit as u64;
    }
    Ok((loss, state))
}
