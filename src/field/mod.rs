//! Pure bilinear self-routing field computer.
//!
//! A unified writable field of `N` vector cells `s_0 .. s_{N-1} ∈ R^8`.
//! No separate code vs RAM vs global registers, no discrete opcodes, no coded
//! gates, no coded activations, no coded residual skips, and no supplied ML
//! layers or optimizers.
//!
//! Each parallel step, every cell `i` reads two dynamically addressed cells:
//!   `a = field[i + s_i[0]]`,  `b = field[i + s_i[1]]`  (smooth ring_lerp)
//! and applies one shared pure bilinear map:
//!   `[s'_i, deposit] = W_0 + W_s*s_i + W_a*a + W_b*b + W_ab*(a ⊙ b) + W_sa*(s_i ⊙ a)`
//! updating `next[i] += s'_i` and `next[i + s_i[1]] += deposit` (clamped only
//! to prevent floating-point overflow).

use crate::rng::stream_rng;
use crate::softcpu::{complement_paired_window, relabeled_window, xor_masked_window, PrefixMode};
use rand::Rng;
use serde::{Deserialize, Serialize};

pub const D: usize = 8;
pub const CLAMP: f32 = 16.0;

// Boundary port channels on cell 0 (pointers live in channels 0..2).
// Raw sensory input only (`CH_IN` in {-1.0, +1.0}, 0.0 = neutral):
// zero precomputed BCE gradient / error injection.
pub const CH_ADDR_A: usize = 0;
pub const CH_ADDR_B: usize = 1;
pub const CH_PRED: usize = 2;
pub const CH_IN: usize = 3;
pub const CH_ONE: usize = 4;

/// Total continuous parameters in one bilinear field rule:
/// 2 outputs (`s'_i` and `deposit`, each `D = 8` floats) × (1 bias + 5 × 8 inputs)
/// = 16 × 41 = 656 floats.
pub const N_INPUTS: usize = 5 * D; // s_i, a, b, a*b, s_i*a
pub const N_OUTPUTS: usize = 2 * D; // s'_i (0..8), deposit (8..16)
pub const N_PARAMS: usize = N_OUTPUTS * (1 + N_INPUTS); // 656

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldLayout {
    pub n_cells: usize,
    pub steps_per_bit: usize,
}

impl Default for FieldLayout {
    fn default() -> Self {
        Self {
            n_cells: 32,
            steps_per_bit: 2,
        }
    }
}

fn default_mut_scale() -> f32 {
    0.02
}

/// Purely continuous genome encoding the shared bilinear field physics:
/// for each output channel `o in 0..16`:
///   `out[o] = params[o*41] + sum_{k=0..40} params[o*41 + 1 + k] * feat[k]`
/// where `feat = [s_i (0..8), a (8..16), b (16..24), a*b (24..32), s_i*a (32..40)]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldGenome {
    pub params: Vec<f32>,
    /// Heritable mutation scale (biological evolvability; not an optimizer state).
    #[serde(default = "default_mut_scale")]
    pub mut_scale: f32,
}

impl FieldGenome {
    /// Neutral conservation-of-state genome: `s'_i = s_i`, `deposit = 0`.
    pub fn identity() -> Self {
        Self::scaled_identity(1.0)
    }

    /// Scaled identity genome: `s'_i = diag * s_i`, `deposit = 0`.
    /// Starting with `diag < 1.0` (e.g. `0.85`) places initial perturbations
    /// strictly inside the stable spectral disk while leaving evolution free
    /// to move any eigenvalue to `>= 1.0`.
    pub fn scaled_identity(diag: f32) -> Self {
        let mut params = vec![0.0f32; N_PARAMS];
        for o in 0..D {
            params[o * (1 + N_INPUTS) + 1 + o] = diag;
        }
        Self {
            params,
            mut_scale: default_mut_scale(),
        }
    }

    /// Random perturbation around neutral conservation-of-state (`W_s = I + eps`).
    pub fn random<R: Rng + ?Sized>(rng: &mut R, init_scale: f32) -> Self {
        let mut g = Self::identity();
        for p in &mut g.params {
            *p += gauss(rng) * init_scale;
        }
        g
    }

    /// Diverse initial organism: random spectral diagonal in `[0.5, 0.98]`,
    /// log-uniform heritable mutation scale in `[0.005, 0.08]`, plus light sparse seed noise.
    pub fn random_diverse<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let diag = rng.gen_range(0.50f32..0.98f32);
        let mut g = Self::scaled_identity(diag);
        g.mut_scale = (rng.gen_range((-5.3f32)..(-2.5f32))).exp(); // ~0.005 .. 0.082
        let k = rng.gen_range(4..=16);
        for _ in 0..k {
            let idx = rng.gen_range(0..N_PARAMS);
            g.params[idx] = (g.params[idx] + gauss(rng) * 0.05).clamp(-20.0, 20.0);
        }
        g
    }

    pub fn add_scaled_noise<R: Rng + ?Sized>(&self, rng: &mut R, sigma: f32, sign: f32) -> Self {
        let mut out = self.params.clone();
        let s = sigma * sign;
        for p in &mut out {
            *p += gauss(rng) * s;
        }
        Self {
            params: out,
            mut_scale: self.mut_scale,
        }
    }

    /// Biological mutation with heritable scale:
    /// - 50% sparse heavy-tailed point mutations (`k = min(floor(u^-2), 32)`) so
    ///   evolution can tune a single eigenvalue or routing weight cleanly.
    /// - 50% isotropic whole-genome drift (L2-normalized by `1/sqrt(N_PARAMS)`).
    pub fn mutate_bio<R: Rng + ?Sized>(&self, rng: &mut R) -> Self {
        let mut out = self.clone();
        out.mut_scale = (out.mut_scale * (0.15 * gauss(rng)).exp()).clamp(1e-4, 0.25);
        if rng.gen::<f32>() < 0.5 {
            // Heavy-tailed sparse point mutation burst
            let u = rng.gen::<f32>().clamp(1e-4, 1.0);
            let k = ((u * u).recip().floor() as usize).clamp(1, 32);
            let scale = out.mut_scale * 2.0;
            for _ in 0..k {
                let idx = rng.gen_range(0..N_PARAMS);
                out.params[idx] = (out.params[idx] + gauss(rng) * scale).clamp(-20.0, 20.0);
            }
        } else {
            // Subtle whole-genome drift
            let scale = out.mut_scale / (N_PARAMS as f32).sqrt();
            for p in &mut out.params {
                *p = (*p + gauss(rng) * scale).clamp(-20.0, 20.0);
            }
        }
        out
    }

    /// Channel-level biological recombination (exon crossover): each channel
    /// `k in 0..D` inherits BOTH its local update (`s'_i[k]`) and its remote
    /// deposit (`deposit[k]`) together from one parent, preserving paired wiring.
    pub fn crossover_channels<R: Rng + ?Sized>(&self, other: &Self, rng: &mut R) -> Self {
        let stride = 1 + N_INPUTS;
        let mut params = vec![0.0f32; N_PARAMS];
        for k in 0..D {
            let src = if rng.gen::<bool>() {
                &self.params
            } else {
                &other.params
            };
            let lo_s = k * stride;
            params[lo_s..lo_s + stride].copy_from_slice(&src[lo_s..lo_s + stride]);
            let lo_d = (D + k) * stride;
            params[lo_d..lo_d + stride].copy_from_slice(&src[lo_d..lo_d + stride]);
        }
        let mut_scale = if rng.gen::<bool>() {
            self.mut_scale
        } else {
            other.mut_scale
        };
        Self { params, mut_scale }
    }
}

#[inline]
fn gauss<R: Rng + ?Sized>(rng: &mut R) -> f32 {
    let u1: f32 = rng.gen::<f32>().max(1e-7);
    let u2: f32 = rng.gen::<f32>();
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-20.0, 20.0)).exp())
}

#[inline(always)]
fn ring_taps_pow2(addr: f32, mask: usize) -> (usize, usize, f32, f32) {
    let ac = if addr.is_finite() {
        addr.clamp(-1.0e5, 1.0e5)
    } else {
        0.0
    };
    let base = ac.floor();
    let frac = ac - base;
    let i0 = (base as i64 as usize) & mask;
    let i1 = (i0 + 1) & mask;
    (i0, i1, 1.0 - frac, frac)
}

#[inline(always)]
fn ring_taps_any(addr: f32, n: usize) -> (usize, usize, f32, f32) {
    if n.is_power_of_two() {
        return ring_taps_pow2(addr, n - 1);
    }
    let m = n as f32;
    let ac = if addr.is_finite() {
        addr.clamp(-1.0e5, 1.0e5)
    } else {
        0.0
    };
    let wrapped = ac.rem_euclid(m);
    let base = wrapped.floor();
    let i0 = (base as usize).min(n - 1);
    let i1 = if i0 + 1 < n { i0 + 1 } else { 0 };
    let frac = wrapped - base;
    (i0, i1, 1.0 - frac, frac)
}

#[inline(always)]
fn read_cell(field: &[[f32; D]], i0: usize, i1: usize, w0: f32, w1: f32) -> [f32; D] {
    let c0 = field[i0];
    let c1 = field[i1];
    let mut out = [0.0f32; D];
    for k in 0..D {
        out[k] = w0 * c0[k] + w1 * c1[k];
    }
    out
}

/// One parallel synchronous step of the pure bilinear self-routing field.
/// Transposed 64-byte-aligned weight layout `[41][16]` puts both `s_next[0..8]`
/// and `deposit[0..8]` into a single 16-wide AVX-512 `zmm` register (or two
/// 8-wide AVX2 `ymm` registers) per feature row for straight-line FMA.
#[repr(C, align(64))]
pub struct CompiledField {
    w: [[f32; N_OUTPUTS]; 1 + N_INPUTS],
}

impl CompiledField {
    pub fn compile(genome: &FieldGenome) -> Self {
        assert_eq!(genome.params.len(), N_PARAMS);
        let mut w = [[0.0f32; N_OUTPUTS]; 1 + N_INPUTS];
        let stride = 1 + N_INPUTS;
        for o in 0..N_OUTPUTS {
            for r in 0..stride {
                w[r][o] = genome.params[o * stride + r];
            }
        }
        Self { w }
    }

    #[inline(always)]
    pub fn step(&self, field: &[[f32; D]], next: &mut [[f32; D]]) {
        let n = field.len();
        debug_assert!(n > 0 && next.len() == n);
        let is_pow2 = n.is_power_of_two();
        let mask = n.wrapping_sub(1);
        for cell in next.iter_mut() {
            *cell = [0.0; D];
        }
        for i in 0..n {
            let s = field[i];
            let (ia0, ia1, wa0, wa1) = if is_pow2 {
                ring_taps_pow2(i as f32 + s[CH_ADDR_A], mask)
            } else {
                ring_taps_any(i as f32 + s[CH_ADDR_A], n)
            };
            let (ib0, ib1, wb0, wb1) = if is_pow2 {
                ring_taps_pow2(i as f32 + s[CH_ADDR_B], mask)
            } else {
                ring_taps_any(i as f32 + s[CH_ADDR_B], n)
            };
            let a = read_cell(field, ia0, ia1, wa0, wa1);
            let b = read_cell(field, ib0, ib1, wb0, wb1);

            let mut ab = [0.0f32; D];
            let mut sa = [0.0f32; D];
            for k in 0..D {
                ab[k] = a[k] * b[k];
                sa[k] = s[k] * a[k];
            }

            // Straight-line branchless 4-accumulator 16-wide FMA over all 40 features:
            // each row is 16 f32s = 1 AVX-512 zmm register (or 2 AVX2 ymm registers).
            // 4 independent accumulators saturate both Zen 5 512-bit FMA pipes.
            let mut out0 = self.w[0];
            let mut out1 = [0.0f32; N_OUTPUTS];
            let mut out2 = [0.0f32; N_OUTPUTS];
            let mut out3 = [0.0f32; N_OUTPUTS];

            let groups: [[f32; D]; 5] = [s, a, b, ab, sa];
            for (g_idx, grp) in groups.iter().enumerate() {
                let base = 1 + g_idx * D;
                for k in (0..D).step_by(4) {
                    let f0 = grp[k];
                    let f1 = grp[k + 1];
                    let f2 = grp[k + 2];
                    let f3 = grp[k + 3];
                    let w0 = &self.w[base + k];
                    let w1 = &self.w[base + k + 1];
                    let w2 = &self.w[base + k + 2];
                    let w3 = &self.w[base + k + 3];
                    for o in 0..N_OUTPUTS {
                        out0[o] = f0.mul_add(w0[o], out0[o]);
                        out1[o] = f1.mul_add(w1[o], out1[o]);
                        out2[o] = f2.mul_add(w2[o], out2[o]);
                        out3[o] = f3.mul_add(w3[o], out3[o]);
                    }
                }
            }

            let mut out = [0.0f32; N_OUTPUTS];
            for o in 0..N_OUTPUTS {
                out[o] = (out0[o] + out1[o]) + (out2[o] + out3[o]);
            }

            let dst_i = &mut next[i];
            for o in 0..D {
                dst_i[o] += out[o];
            }
            let dst_b0 = &mut next[ib0];
            for o in 0..D {
                dst_b0[o] = wb0.mul_add(out[D + o], dst_b0[o]);
            }
            let dst_b1 = &mut next[ib1];
            for o in 0..D {
                dst_b1[o] = wb1.mul_add(out[D + o], dst_b1[o]);
            }
        }
        for cell in next.iter_mut() {
            for v in cell.iter_mut() {
                *v = if v.is_finite() {
                    v.clamp(-CLAMP, CLAMP)
                } else {
                    0.0
                };
            }
        }
    }
}

pub fn segment_losses_trials(
    layout: &FieldLayout,
    genome: &FieldGenome,
    bytes: &[u8],
    segment_bytes: usize,
    life_bytes: usize,
) -> Vec<f64> {
    let compiled = CompiledField::compile(genome);
    let mut field = vec![[0.0f32; D]; layout.n_cells];
    let mut next = vec![[0.0f32; D]; layout.n_cells];
    let mut losses = Vec::with_capacity(bytes.len().div_ceil(segment_bytes));
    let mut byte_pos = 0usize;
    let chunk_splits_life = life_bytes > 0 && life_bytes % segment_bytes != 0;

    for chunk in bytes.chunks(segment_bytes) {
        if byte_pos == 0 || (life_bytes > 0 && byte_pos % life_bytes == 0) {
            field.fill([0.0; D]);
        }
        let mut loss = 0.0f64;
        for &byte in chunk {
            if chunk_splits_life && byte_pos > 0 && byte_pos % life_bytes == 0 {
                field.fill([0.0; D]);
            }
            byte_pos += 1;
            for j in 0..8 {
                let bit = ((byte >> (7 - j)) & 1) as f32;
                let pred = field[0][CH_PRED];
                let p = (sigmoid(pred) as f64).clamp(1e-6, 1.0 - 1e-6);
                loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                // Bipolar sensory bit in {-1.0, +1.0}; 0.0 is exact neutral.
                field[0][CH_IN] = 2.0 * bit - 1.0;
                field[0][CH_ONE] = 1.0;
                for _ in 0..layout.steps_per_bit {
                    compiled.step(&field, &mut next);
                    std::mem::swap(&mut field, &mut next);
                }
            }
        }
        losses.push(loss);
    }
    losses
}

pub fn suffix_loss_after_prefix(
    layout: &FieldLayout,
    genome: &FieldGenome,
    bytes: &[u8],
    prefix_bytes: usize,
    mode: PrefixMode,
) -> f64 {
    let compiled = CompiledField::compile(genome);
    let mut field = vec![[0.0f32; D]; layout.n_cells];
    let mut next = vec![[0.0f32; D]; layout.n_cells];
    let mut loss = 0.0f64;
    for (byte_i, &byte) in bytes.iter().enumerate() {
        for j in 0..8 {
            let bit = ((byte >> (7 - j)) & 1) as f32;
            let pred = field[0][CH_PRED];
            let p = (sigmoid(pred) as f64).clamp(1e-6, 1.0 - 1e-6);
            if byte_i >= prefix_bytes {
                loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
            }
            let input = if byte_i < prefix_bytes {
                match mode {
                    PrefixMode::Informative => 2.0 * bit - 1.0,
                    PrefixMode::Neutral => 0.0,
                    PrefixMode::Opposite => 1.0 - 2.0 * bit,
                }
            } else {
                2.0 * bit - 1.0
            };
            field[0][CH_IN] = input;
            field[0][CH_ONE] = 1.0;
            for _ in 0..layout.steps_per_bit {
                compiled.step(&field, &mut next);
                std::mem::swap(&mut field, &mut next);
            }
        }
    }
    loss
}

pub struct EsConfig {
    pub pairs: usize,
    pub generations: usize,
    pub segment_bytes: usize,
    pub segments_per_life: usize,
    pub trials: usize,
    pub sigma: f32,
    pub lr: f32,
    pub seed: u64,
    pub life_relabel: bool,
    pub life_complement: bool,
    pub life_xor: bool,
}

pub struct EsStats {
    pub generation: usize,
    pub center_bpb: f64,
    pub mean_bpb: f64,
    pub best_bpb: f64,
    pub center: FieldGenome,
}

/// Pure black-box antithetic rank-shaped Evolutionary Strategies (zero backprop):
/// evaluates `pairs` antithetic perturbations `center ± sigma * eps` on the same
/// rotating multi-document window, rank-shapes fitnesses to `[-0.5, +0.5]`, and
/// steps `center` along the evolutionary search gradient.
pub fn evolve_es(
    layout: &FieldLayout,
    cfg: &EsConfig,
    data: &[u8],
    observer: &mut dyn FnMut(&EsStats),
) -> (FieldGenome, Vec<EsStats>) {
    use rayon::prelude::*;
    let life_bytes = cfg.segment_bytes * cfg.segments_per_life;
    let n_trials = cfg.trials.max(1);
    let window_bytes = life_bytes * n_trials;
    assert!(data.len() >= window_bytes);

    let mut center = FieldGenome::scaled_identity(0.85);
    let mut history = Vec::with_capacity(cfg.generations);
    let mut cursor = 0usize;

    for gen in 0..cfg.generations {
        let sampled_raw: Vec<u8>;
        let raw_window: &[u8] = if n_trials > 1 && data.len() >= window_bytes * 4 {
            let stride = data.len() / n_trials;
            let mut buf = Vec::with_capacity(window_bytes);
            for t in 0..n_trials {
                let start = (cursor + t * stride) % (data.len() - life_bytes);
                buf.extend_from_slice(&data[start..start + life_bytes]);
            }
            sampled_raw = buf;
            &sampled_raw
        } else {
            &data[cursor..cursor + window_bytes]
        };
        cursor += cfg.segment_bytes;
        if cursor + window_bytes > data.len() {
            cursor = 0;
        }

        let owned_window;
        let window: &[u8] = if cfg.life_relabel || cfg.life_xor || cfg.life_complement {
            let base = if cfg.life_relabel && cfg.life_xor {
                let xored = xor_masked_window(cfg.seed, gen, raw_window, life_bytes);
                let relab = relabeled_window(cfg.seed, gen, raw_window, life_bytes);
                let mut mixed = Vec::with_capacity(raw_window.len());
                for (t, (xc, rc)) in xored
                    .chunks(life_bytes.max(1))
                    .zip(relab.chunks(life_bytes.max(1)))
                    .enumerate()
                {
                    if t % 2 == 0 {
                        mixed.extend_from_slice(xc);
                    } else {
                        mixed.extend_from_slice(rc);
                    }
                }
                mixed
            } else if cfg.life_relabel {
                relabeled_window(cfg.seed, gen, raw_window, life_bytes)
            } else if cfg.life_xor {
                xor_masked_window(cfg.seed, gen, raw_window, life_bytes)
            } else {
                raw_window.to_vec()
            };
            owned_window = if cfg.life_complement {
                complement_paired_window(&base, life_bytes)
            } else {
                base
            };
            &owned_window
        } else {
            raw_window
        };

        let total_bytes = window.len() as f64;
        let center_bpb =
            segment_losses_trials(layout, &center, window, cfg.segment_bytes, life_bytes)
                .iter()
                .sum::<f64>()
                / total_bytes;

        let pair_results: Vec<(f64, f64)> = (0..cfg.pairs)
            .into_par_iter()
            .map(|p| {
                let key = (gen as u64) * (cfg.pairs as u64) + (p as u64);
                let gp = center.add_scaled_noise(
                    &mut stream_rng(cfg.seed ^ 0xF1E1_D000_0000_0001, key),
                    cfg.sigma,
                    1.0,
                );
                let gm = center.add_scaled_noise(
                    &mut stream_rng(cfg.seed ^ 0xF1E1_D000_0000_0001, key),
                    cfg.sigma,
                    -1.0,
                );
                let lp = segment_losses_trials(layout, &gp, window, cfg.segment_bytes, life_bytes)
                    .iter()
                    .sum::<f64>()
                    / total_bytes;
                let lm = segment_losses_trials(layout, &gm, window, cfg.segment_bytes, life_bytes)
                    .iter()
                    .sum::<f64>()
                    / total_bytes;
                (lp, lm)
            })
            .collect();

        // Centered rank-shaping across all `2 * pairs` candidates (scale-invariant,
        // immune to exploding 20 bpb outliers!).
        let m = 2 * cfg.pairs;
        let mut flat: Vec<(usize, f64)> = Vec::with_capacity(m);
        for (p, &(lp, lm)) in pair_results.iter().enumerate() {
            flat.push((2 * p, lp));
            flat.push((2 * p + 1, lm));
        }
        let mean_bpb = flat.iter().map(|&(_, v)| v).sum::<f64>() / m as f64;
        let best_bpb = flat
            .iter()
            .map(|&(_, v)| v)
            .fold(f64::INFINITY, f64::min)
            .min(center_bpb);
        // Sort ascending by bpb (rank 0 = best = +0.5, rank m-1 = worst = -0.5)
        flat.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut utilities = vec![0.0f32; m];
        let denom = (m - 1).max(1) as f32;
        for (rank, &(idx, _)) in flat.iter().enumerate() {
            utilities[idx] = 0.5 - (rank as f32) / denom;
        }

        // Accumulate antithetic step: sum_p (u_+ - u_-) * eps_p
        let mut grad = vec![0.0f32; N_PARAMS];
        for p in 0..cfg.pairs {
            let diff = utilities[2 * p] - utilities[2 * p + 1];
            if diff == 0.0 {
                continue;
            }
            let key = (gen as u64) * (cfg.pairs as u64) + (p as u64);
            let mut rng = stream_rng(cfg.seed ^ 0xF1E1_D000_0000_0001, key);
            for g_i in &mut grad {
                *g_i += diff * gauss(&mut rng);
            }
        }
        let step_scale = cfg.lr / (cfg.pairs as f32);
        // Backtracking stability guard: if a step crosses a spectral-radius cliff
        // (exploding > +0.5 bpb on the current window), halve the step rather
        // than jumping into 79-bpb saturation.
        let mut mult = 1.0f32;
        for _ in 0..4 {
            let mut cand = center.clone();
            for (w, g_i) in cand.params.iter_mut().zip(grad.iter()) {
                *w = (*w + mult * step_scale * *g_i).clamp(-20.0, 20.0);
            }
            let cand_bpb =
                segment_losses_trials(layout, &cand, window, cfg.segment_bytes, life_bytes)
                    .iter()
                    .sum::<f64>()
                    / total_bytes;
            if cand_bpb <= center_bpb + 0.5 {
                center = cand;
                break;
            }
            mult *= 0.25;
        }

        let st = EsStats {
            generation: gen,
            center_bpb,
            mean_bpb,
            best_bpb,
            center: center.clone(),
        };
        observer(&st);
        history.push(st);
    }

    (center, history)
}

pub struct PopConfig {
    pub pop_size: usize,
    pub islands: usize,
    pub generations: usize,
    pub segment_bytes: usize,
    pub segments_per_life: usize,
    pub trials: usize,
    pub select_frac: f64,
    pub select_rank_temp: f64,
    pub explore_frac: f64,
    pub crossover_p: f64,
    pub migrate_every: usize,
    pub seed: u64,
    pub life_relabel: bool,
    pub life_complement: bool,
    pub life_xor: bool,
}

pub struct PopStats {
    pub generation: usize,
    pub best_bpb: f64,
    pub mean_bpb: f64,
    pub median_bpb: f64,
    pub mean_mut_scale: f64,
    pub best: FieldGenome,
}

fn build_window(
    data: &[u8],
    cursor: &mut usize,
    segment_bytes: usize,
    life_bytes: usize,
    n_trials: usize,
    seed: u64,
    gen: usize,
    life_relabel: bool,
    life_xor: bool,
    life_complement: bool,
) -> Vec<u8> {
    let window_bytes = life_bytes * n_trials;
    let raw_window: Vec<u8> = if n_trials > 1 && data.len() >= window_bytes * 4 {
        let stride = data.len() / n_trials;
        let mut buf = Vec::with_capacity(window_bytes);
        for t in 0..n_trials {
            let start = (*cursor + t * stride) % (data.len() - life_bytes);
            buf.extend_from_slice(&data[start..start + life_bytes]);
        }
        buf
    } else {
        data[*cursor..*cursor + window_bytes].to_vec()
    };
    *cursor += segment_bytes;
    if *cursor + window_bytes > data.len() {
        *cursor = 0;
    }

    let base = if life_relabel && life_xor {
        let xored = xor_masked_window(seed, gen, &raw_window, life_bytes);
        let relab = relabeled_window(seed, gen, &raw_window, life_bytes);
        let mut mixed = Vec::with_capacity(raw_window.len());
        for (t, (xc, rc)) in xored
            .chunks(life_bytes.max(1))
            .zip(relab.chunks(life_bytes.max(1)))
            .enumerate()
        {
            if (t + gen) % 2 == 0 {
                mixed.extend_from_slice(xc);
            } else {
                mixed.extend_from_slice(rc);
            }
        }
        mixed
    } else if life_relabel {
        relabeled_window(seed, gen, &raw_window, life_bytes)
    } else if life_xor {
        xor_masked_window(seed, gen, &raw_window, life_bytes)
    } else {
        raw_window
    };

    if life_complement {
        complement_paired_window(&base, life_bytes)
    } else {
        base
    }
}

/// Pure multi-island biological population evolution on the bilinear field:
/// order-based rank selection (no elites), sparse heavy-tailed + dense drift
/// mutations, heritable mutation scale, channel-level recombination, and
/// periodic ring migration. Zero gradient estimation, zero Adam/momentum.
pub fn evolve_pop(
    layout: &FieldLayout,
    cfg: &PopConfig,
    data: &[u8],
    init_seed: Option<&FieldGenome>,
    observer: &mut dyn FnMut(&PopStats),
) -> (FieldGenome, Vec<PopStats>) {
    use rayon::prelude::*;
    let life_bytes = cfg.segment_bytes * cfg.segments_per_life;
    let n_trials = cfg.trials.max(1);
    let window_bytes = life_bytes * n_trials;
    assert!(cfg.pop_size >= 2, "pop_size must be >= 2");
    assert!(data.len() >= window_bytes);

    let n_islands = cfg.islands.max(1).min(cfg.pop_size / 2).max(1);
    let mut pop: Vec<FieldGenome> = (0..cfg.pop_size)
        .map(|i| {
            let mut rng = stream_rng(cfg.seed ^ 0xB10_F1E1_D000_0001, i as u64);
            if let Some(seed_g) = init_seed {
                if i % 8 == 0 {
                    seed_g.clone()
                } else {
                    seed_g.mutate_bio(&mut rng)
                }
            } else {
                FieldGenome::random_diverse(&mut rng)
            }
        })
        .collect();

    let mut history = Vec::with_capacity(cfg.generations);
    let mut cursor = 0usize;
    let mut best_ever = pop[0].clone();

    for gen in 0..cfg.generations {
        let window = build_window(
            data,
            &mut cursor,
            cfg.segment_bytes,
            life_bytes,
            n_trials,
            cfg.seed,
            gen,
            cfg.life_relabel,
            cfg.life_xor,
            cfg.life_complement,
        );
        let total_bytes = window.len() as f64;

        let scores: Vec<f64> = pop
            .par_iter()
            .map(|g| {
                segment_losses_trials(layout, g, &window, cfg.segment_bytes, life_bytes)
                    .iter()
                    .sum::<f64>()
                    / total_bytes
            })
            .collect();

        let mut global_order: Vec<usize> = (0..pop.len()).collect();
        global_order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));
        let best_idx = global_order[0];
        let best_bpb = scores[best_idx];
        let median_bpb = scores[global_order[pop.len() / 2]];
        let mean_bpb = scores.iter().sum::<f64>() / pop.len() as f64;
        let mean_mut_scale =
            pop.iter().map(|g| g.mut_scale as f64).sum::<f64>() / pop.len() as f64;
        best_ever = pop[best_idx].clone();

        let st = PopStats {
            generation: gen,
            best_bpb,
            mean_bpb,
            median_bpb,
            mean_mut_scale,
            best: best_ever.clone(),
        };
        observer(&st);
        history.push(st);

        // Reproduce per island: order-based rank selection + viable exploration reserve.
        let mut next_pop = Vec::with_capacity(pop.len());
        for isl in 0..n_islands {
            let lo = isl * pop.len() / n_islands;
            let hi = (isl + 1) * pop.len() / n_islands;
            let isl_len = hi - lo;
            let mut order: Vec<usize> = (lo..hi).collect();
            order.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]));

            let pool = ((isl_len as f64 * cfg.select_frac).round() as usize).clamp(1, isl_len);
            let denom = (cfg.select_rank_temp * pool as f64).max(1e-6);
            let mut cdf = Vec::with_capacity(pool);
            let mut acc = 0.0f64;
            for r in 0..pool {
                acc += (-(r as f64) / denom).exp();
                cdf.push(acc);
            }
            for v in &mut cdf {
                *v /= acc;
            }

            let pick_parent = |rng: &mut rand_chacha::ChaCha8Rng| -> usize {
                if rng.gen::<f64>() < cfg.explore_frac {
                    order[rng.gen_range(0..isl_len)]
                } else {
                    let u: f64 = rng.gen();
                    let r = cdf.partition_point(|&c| c < u).min(pool - 1);
                    order[r]
                }
            };

            for child_local in 0..isl_len {
                let child_id = lo + child_local;
                let key = (1u64 << 63) | ((gen as u64) << 32) | (child_id as u64);
                let mut rng = stream_rng(cfg.seed, key);
                let pa = pick_parent(&mut rng);
                let child = if isl_len > 1 && rng.gen::<f64>() < cfg.crossover_p {
                    let mut pb = pick_parent(&mut rng);
                    for _ in 0..4 {
                        if pb != pa {
                            break;
                        }
                        pb = pick_parent(&mut rng);
                    }
                    if pb == pa {
                        pb = order[(rng.gen_range(0..isl_len - 1) + 1) % isl_len];
                        if pb == pa {
                            pb = if pa == lo { lo + 1 } else { lo };
                        }
                    }
                    pop[pa]
                        .crossover_channels(&pop[pb], &mut rng)
                        .mutate_bio(&mut rng)
                } else {
                    pop[pa].mutate_bio(&mut rng)
                };
                next_pop.push(child);
            }
        }

        // Periodic ring migration between islands (1 migrant per island).
        if n_islands > 1 && cfg.migrate_every > 0 && (gen + 1) % cfg.migrate_every == 0 {
            let mut rng = stream_rng(cfg.seed ^ 0x4D49_4752, gen as u64);
            let mut migrants = Vec::with_capacity(n_islands);
            for isl in 0..n_islands {
                let lo = isl * next_pop.len() / n_islands;
                let hi = (isl + 1) * next_pop.len() / n_islands;
                migrants.push(next_pop[rng.gen_range(lo..hi)].clone());
            }
            for isl in 0..n_islands {
                let dst_isl = (isl + 1) % n_islands;
                let lo = dst_isl * next_pop.len() / n_islands;
                let hi = (dst_isl + 1) * next_pop.len() / n_islands;
                let dst = rng.gen_range(lo..hi);
                next_pop[dst] = migrants[isl].clone();
            }
        }

        pop = next_pop;
    }

    (best_ever, history)
}
