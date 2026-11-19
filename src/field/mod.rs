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
/// Natural bilinear field bound (`±5.0`): cuts quadratic `a ⊙ b` blowups by 10×
/// (25 vs 256) and prevents 23-bpb saturation explosions while `sigmoid(±5.0)`
/// still reaches `[0.0067, 0.9933]` (`0.077 bpb` floor).
pub const CLAMP: f32 = 5.0;
/// Spatial velocity scale so `s[CH_ADDR_*] ∈ [-5, 5]` can jump up to `±20` cells/step.
pub const POS_SCALE: f32 = 4.0;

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
    pub n_particles: usize,
    pub steps_per_bit: usize,
}

impl Default for FieldLayout {
    fn default() -> Self {
        Self {
            n_cells: 256,
            n_particles: 4,
            steps_per_bit: 2,
        }
    }
}

/// Maximum distinct particle-type rules per organism (fits comfortably in L1D cache).
/// Organisms start homogeneous with 1 rule and grow via neutral gene duplication.
pub const MAX_RULES: usize = 4;

/// Purely continuous genome encoding one or more shared bilinear field rules:
/// for each rule `r` and output channel `o in 0..16`:
///   `out[o] = rules[r][o*41] + sum_{k=0..40} rules[r][o*41 + 1 + k] * feat[k]`
/// where `feat = [s_i (0..8), a (8..16), b (16..24), a*b (24..32), s_i*a (32..40)]`.
///
/// Organisms start homogeneous (`rules.len() == 1`) and may evolve multicellular
/// specialization through neutral gene duplication (`duplicate_rule`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct FieldGenome {
    pub rules: Vec<Vec<f32>>,
    #[serde(default)]
    pub cell_rule: Vec<u8>,
}

impl FieldGenome {
    /// Neutral conservation-of-state genome: `s'_i = s_i`, `deposit = 0`.
    pub fn identity() -> Self {
        Self::scaled_identity(1.0)
    }

    /// Scaled identity genome: `s'_i = diag * s_i`, `deposit = 0`.
    /// Starting with `diag < 1.0` places initial perturbations inside the stable
    /// spectral disk while leaving evolution free to move any eigenvalue to `>= 1.0`.
    pub fn scaled_identity(diag: f32) -> Self {
        let mut params = vec![0.0f32; N_PARAMS];
        for o in 0..D {
            params[o * (1 + N_INPUTS) + 1 + o] = diag;
        }
        Self {
            rules: vec![params],
            cell_rule: Vec::new(),
        }
    }

    /// Random perturbation around neutral conservation-of-state (`W_s = I + eps`).
    pub fn random<R: Rng + ?Sized>(rng: &mut R, init_scale: f32) -> Self {
        let mut g = Self::identity();
        for p in &mut g.rules[0] {
            *p += gauss(rng) * init_scale;
        }
        g
    }

    /// Diverse initial organism: 1 homogeneous rule with random spectral diagonal
    /// in `[0.50, 0.98]` plus light sparse seed noise.
    pub fn random_diverse<R: Rng + ?Sized>(rng: &mut R) -> Self {
        let diag = rng.gen_range(0.50f32..0.98f32);
        let mut g = Self::scaled_identity(diag);
        let k = rng.gen_range(4..=16);
        for _ in 0..k {
            let idx = rng.gen_range(0..N_PARAMS);
            g.rules[0][idx] = (g.rules[0][idx] + gauss(rng) * 0.05).clamp(-20.0, 20.0);
        }
        g
    }

    pub fn n_rules(&self) -> usize {
        self.rules.len()
    }

    pub fn add_scaled_noise<R: Rng + ?Sized>(&self, rng: &mut R, sigma: f32, sign: f32) -> Self {
        let mut out = self.clone();
        let s = sigma * sign;
        for rule in &mut out.rules {
            for p in rule {
                *p += gauss(rng) * s;
            }
        }
        out
    }

    /// Neutral gene duplication: clones an existing rule and assigns a contiguous
    /// span of cells to the new copy. At the moment of duplication the organism's
    /// dynamics are 100% bit-for-bit identical (zero fitness cliff), enabling
    /// subsequent mutations to specialize cell types without pleiotropy.
    pub fn duplicate_rule<R: Rng + ?Sized>(&mut self, n_cells: usize, rng: &mut R) {
        if self.rules.len() >= MAX_RULES || n_cells < 2 {
            return;
        }
        if self.cell_rule.len() < n_cells {
            let nr = self.rules.len() as u8;
            let old_len = self.cell_rule.len();
            self.cell_rule.resize(n_cells, 0);
            for i in old_len..n_cells {
                self.cell_rule[i] = if old_len > 0 {
                    self.cell_rule[i % old_len] % nr
                } else {
                    0
                };
            }
        }
        let src = rng.gen_range(0..self.rules.len());
        let new_id = self.rules.len() as u8;
        let cloned = self.rules[src].clone();
        self.rules.push(cloned);
        // Reassign a random contiguous span of cells currently using `src` (or any
        // random span if `src` is sparse) to `new_id`, keeping duplication neutral
        // for cells that came from `src`.
        let src_cells: Vec<usize> = (0..n_cells)
            .filter(|&i| (self.cell_rule[i] as usize) % (new_id as usize) == src)
            .collect();
        if src_cells.len() >= 2 {
            let split = rng.gen_range(1..src_cells.len());
            if rng.gen::<bool>() {
                for &idx in &src_cells[..split] {
                    self.cell_rule[idx] = new_id;
                }
            } else {
                for &idx in &src_cells[split..] {
                    self.cell_rule[idx] = new_id;
                }
            }
        } else if let Some(&idx) = src_cells.first() {
            self.cell_rule[idx] = new_id;
        }
    }

    /// Inverse of gene duplication: deletes one rule when `rules.len() > 1` and
    /// remaps its cells to a surviving rule so genome complexity is reversible.
    pub fn delete_rule<R: Rng + ?Sized>(&mut self, rng: &mut R) {
        if self.rules.len() <= 1 {
            return;
        }
        let victim = rng.gen_range(0..self.rules.len());
        self.rules.remove(victim);
        let new_nr = self.rules.len();
        let fallback = rng.gen_range(0..new_nr) as u8;
        for r in &mut self.cell_rule {
            let ri = *r as usize;
            if ri == victim {
                *r = fallback;
            } else if ri > victim {
                *r = (ri - 1) as u8;
            }
            *r %= new_nr as u8;
        }
    }

    /// Biological mutation with fixed multi-scale step mixture (immune to mutator
    /// collapse) + rare structural gene duplication / deletion / cell reassignment:
    /// - Per-birth step scale drawn log-uniformly from `[0.001, 0.10]` so evolution
    ///   can always make both fine eigenvalue refinements and bold exploratory jumps.
    /// - 70% sparse heavy-tailed point bursts (`k = min(floor(u^-2), 16)`) on 1 rule.
    /// - 30% gentle L2-normalized whole-rule drift on 1 rule.
    pub fn mutate_bio<R: Rng + ?Sized>(&self, n_cells: usize, rng: &mut R) -> Self {
        let mut out = self.clone();

        // Structural evolution: neutral gene duplication / deletion / cell reassignment.
        let p_struct: f32 = rng.gen();
        if p_struct < 0.03 && out.rules.len() < MAX_RULES {
            out.duplicate_rule(n_cells, rng);
        } else if p_struct < 0.04 && out.rules.len() > 1 {
            out.delete_rule(rng);
        } else if p_struct < 0.09 && out.rules.len() > 1 && n_cells > 0 {
            if out.cell_rule.len() < n_cells {
                out.cell_rule.resize(n_cells, 0);
            }
            let c = rng.gen_range(0..n_cells);
            out.cell_rule[c] = rng.gen_range(0..out.rules.len()) as u8;
        }

        // Fixed log-uniform multi-scale step size in [0.001, 0.10] (no mutator collapse).
        let step_scale = (rng.gen_range((-6.907_755f32)..(-2.302_585f32))).exp();
        let r_idx = rng.gen_range(0..out.rules.len());
        let rule = &mut out.rules[r_idx];
        if rng.gen::<f32>() < 0.7 {
            let u = rng.gen::<f32>().clamp(1e-4, 1.0);
            let k = ((u * u).recip().floor() as usize).clamp(1, 16);
            for _ in 0..k {
                let idx = rng.gen_range(0..N_PARAMS);
                rule[idx] = (rule[idx] + gauss(rng) * step_scale).clamp(-20.0, 20.0);
            }
        } else {
            let scale = step_scale / (N_PARAMS as f32).sqrt();
            for p in rule.iter_mut() {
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
        let mut rules = Vec::with_capacity(self.rules.len());
        for (r_idx, my_rule) in self.rules.iter().enumerate() {
            let oth_rule = &other.rules[r_idx % other.rules.len()];
            let mut params = vec![0.0f32; N_PARAMS];
            for k in 0..D {
                let src = if rng.gen::<bool>() { my_rule } else { oth_rule };
                let lo_s = k * stride;
                params[lo_s..lo_s + stride].copy_from_slice(&src[lo_s..lo_s + stride]);
                let lo_d = (D + k) * stride;
                params[lo_d..lo_d + stride].copy_from_slice(&src[lo_d..lo_d + stride]);
            }
            rules.push(params);
        }
        Self {
            rules,
            cell_rule: self.cell_rule.clone(),
        }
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

/// One 64-byte-aligned bilinear rule `[41][16]` putting both `s_next[0..8]`
/// and `deposit[0..8]` into a single 16-wide AVX-512 `zmm` register (or two
/// 8-wide AVX2 `ymm` registers) per feature row for straight-line FMA.
#[repr(C, align(64))]
pub struct CompiledRule {
    w: [[f32; N_OUTPUTS]; 1 + N_INPUTS],
}

/// Compiled multi-rule bilinear self-routing field (`1..=MAX_RULES` cell types,
/// all fitting comfortably inside L1D cache).
pub struct CompiledField {
    rules: Vec<CompiledRule>,
    cell_rule: Vec<usize>,
}

impl CompiledField {
    pub fn compile(genome: &FieldGenome) -> Self {
        assert!(!genome.rules.is_empty(), "genome must have at least 1 rule");
        let stride = 1 + N_INPUTS;
        let rules: Vec<CompiledRule> = genome
            .rules
            .iter()
            .map(|params| {
                assert_eq!(params.len(), N_PARAMS);
                let mut w = [[0.0f32; N_OUTPUTS]; 1 + N_INPUTS];
                for o in 0..N_OUTPUTS {
                    for r in 0..stride {
                        w[r][o] = params[o * stride + r];
                    }
                }
                CompiledRule { w }
            })
            .collect();
        let nr = rules.len();
        let cell_rule: Vec<usize> = genome
            .cell_rule
            .iter()
            .map(|&r| (r as usize) % nr)
            .collect();
        Self { rules, cell_rule }
    }

    /// One parallel synchronous step of `n_particles` bilinear particles interacting
    /// with a persistent `n_cells` ring field.
    ///
    /// Untouched field cells conserve their state (`ds/dt = 0`, zero decay/explosion).
    /// Each particle `p` reads `a = field[pos_a[p]]`, `b = field[pos_b[p]]`, applies
    /// its 16-wide pure bilinear rule `[s'_p, deposit_p]`, updates `s_p <- s'_p`,
    /// moves `pos_a[p] += s'_p[CH_ADDR_A]`, `pos_b[p] += s'_p[CH_ADDR_B]` (wrapped
    /// modulo `n_cells`), and deposits `deposit_p` into `field[pos_b_old[p]]`.
    #[inline(always)]
    pub fn step_particles(
        &self,
        field: &mut [[f32; D]],
        particles: &mut [[f32; D]],
        pos_a: &mut [f32],
        pos_b: &mut [f32],
    ) {
        let n = field.len();
        let np = particles.len();
        debug_assert!(n > 0 && np > 0 && pos_a.len() == np && pos_b.len() == np);
        let is_pow2 = n.is_power_of_two();
        let mask = n.wrapping_sub(1);
        let n_f = n as f32;
        let single_rule = self.rules.len() == 1;
        let cr_len = self.cell_rule.len();

        // Snapshot deposits so all particles read the same synchronous field state.
        let mut deposits = [([0.0f32; D], 0usize, 0usize, 0.0f32, 0.0f32); 16];
        let mut extra_deposits: Vec<([f32; D], usize, usize, f32, f32)> = Vec::new();
        let use_stack = np <= deposits.len();

        for p in 0..np {
            let s = particles[p];
            let pa = pos_a[p];
            let pb = pos_b[p];
            let (ia0, ia1, wa0, wa1) = if is_pow2 {
                ring_taps_pow2(pa, mask)
            } else {
                ring_taps_any(pa, n)
            };
            let (ib0, ib1, wb0, wb1) = if is_pow2 {
                ring_taps_pow2(pb, mask)
            } else {
                ring_taps_any(pb, n)
            };
            let a = read_cell(field, ia0, ia1, wa0, wa1);
            let b = read_cell(field, ib0, ib1, wb0, wb1);

            let mut ab = [0.0f32; D];
            let mut sa = [0.0f32; D];
            for k in 0..D {
                ab[k] = a[k] * b[k];
                sa[k] = s[k] * a[k];
            }

            let rw = if single_rule || cr_len == 0 {
                &self.rules[0].w
            } else {
                &self.rules[self.cell_rule[p % cr_len]].w
            };

            let mut out0 = rw[0];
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
                    let w0 = &rw[base + k];
                    let w1 = &rw[base + k + 1];
                    let w2 = &rw[base + k + 2];
                    let w3 = &rw[base + k + 3];
                    for o in 0..N_OUTPUTS {
                        out0[o] = f0.mul_add(w0[o], out0[o]);
                        out1[o] = f1.mul_add(w1[o], out1[o]);
                        out2[o] = f2.mul_add(w2[o], out2[o]);
                        out3[o] = f3.mul_add(w3[o], out3[o]);
                    }
                }
            }

            let mut next_s = [0.0f32; D];
            let mut dep = [0.0f32; D];
            for o in 0..D {
                let v = (out0[o] + out1[o]) + (out2[o] + out3[o]);
                next_s[o] = if v.is_finite() {
                    v.clamp(-CLAMP, CLAMP)
                } else {
                    0.0
                };
                let dv = (out0[D + o] + out1[D + o]) + (out2[D + o] + out3[D + o]);
                dep[o] = if dv.is_finite() {
                    dv.clamp(-CLAMP, CLAMP)
                } else {
                    0.0
                };
            }
            particles[p] = next_s;
            pos_a[p] = (pa + POS_SCALE * next_s[CH_ADDR_A]).rem_euclid(n_f);
            pos_b[p] = (pb + POS_SCALE * next_s[CH_ADDR_B]).rem_euclid(n_f);

            if use_stack {
                deposits[p] = (dep, ib0, ib1, wb0, wb1);
            } else {
                extra_deposits.push((dep, ib0, ib1, wb0, wb1));
            }
        }

        // Apply deposits only to the addressed field cells; all other cells conserve state.
        let slice = if use_stack {
            &deposits[..np]
        } else {
            &extra_deposits[..]
        };
        for &(dep, ib0, ib1, wb0, wb1) in slice {
            let dst0 = &mut field[ib0];
            for o in 0..D {
                dst0[o] = wb0.mul_add(dep[o], dst0[o]).clamp(-CLAMP, CLAMP);
            }
            let dst1 = &mut field[ib1];
            for o in 0..D {
                dst1[o] = wb1.mul_add(dep[o], dst1[o]).clamp(-CLAMP, CLAMP);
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
    let np = layout.n_particles.max(1);
    let mut field = vec![[0.0f32; D]; layout.n_cells];
    let mut particles = vec![[0.0f32; D]; np];
    let mut pos_a = vec![0.0f32; np];
    let mut pos_b = vec![0.0f32; np];
    let mut losses = Vec::with_capacity(bytes.len().div_ceil(segment_bytes));
    let mut byte_pos = 0usize;
    let chunk_splits_life = life_bytes > 0 && life_bytes % segment_bytes != 0;

    for chunk in bytes.chunks(segment_bytes) {
        if byte_pos == 0 || (life_bytes > 0 && byte_pos % life_bytes == 0) {
            field.fill([0.0; D]);
            particles.fill([0.0; D]);
            pos_a.fill(0.0);
            pos_b.fill(0.0);
        }
        let mut loss = 0.0f64;
        for &byte in chunk {
            if chunk_splits_life && byte_pos > 0 && byte_pos % life_bytes == 0 {
                field.fill([0.0; D]);
                particles.fill([0.0; D]);
                pos_a.fill(0.0);
                pos_b.fill(0.0);
            }
            byte_pos += 1;
            for j in 0..8 {
                let bit = ((byte >> (7 - j)) & 1) as f32;
                let pred = particles[0][CH_PRED];
                let p = (sigmoid(pred) as f64).clamp(1e-6, 1.0 - 1e-6);
                loss -= if bit == 1.0 { p.log2() } else { (1.0 - p).log2() };
                // Bipolar sensory bit in {-1.0, +1.0}; 0.0 is exact neutral.
                particles[0][CH_IN] = 2.0 * bit - 1.0;
                particles[0][CH_ONE] = 1.0;
                for _ in 0..layout.steps_per_bit {
                    compiled.step_particles(&mut field, &mut particles, &mut pos_a, &mut pos_b);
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
    let np = layout.n_particles.max(1);
    let mut field = vec![[0.0f32; D]; layout.n_cells];
    let mut particles = vec![[0.0f32; D]; np];
    let mut pos_a = vec![0.0f32; np];
    let mut pos_b = vec![0.0f32; np];
    let mut loss = 0.0f64;
    for (byte_i, &byte) in bytes.iter().enumerate() {
        for j in 0..8 {
            let bit = ((byte >> (7 - j)) & 1) as f32;
            let pred = particles[0][CH_PRED];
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
            particles[0][CH_IN] = input;
            particles[0][CH_ONE] = 1.0;
            for _ in 0..layout.steps_per_bit {
                compiled.step_particles(&mut field, &mut particles, &mut pos_a, &mut pos_b);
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
            for (w, g_i) in cand.rules[0].iter_mut().zip(grad.iter()) {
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
    pub mean_rules: f64,
    pub best_rules: usize,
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
                    seed_g.mutate_bio(layout.n_particles.max(1), &mut rng)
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
        let mean_rules =
            pop.iter().map(|g| g.n_rules() as f64).sum::<f64>() / pop.len() as f64;
        best_ever = pop[best_idx].clone();
        let best_rules = best_ever.n_rules();

        let st = PopStats {
            generation: gen,
            best_bpb,
            mean_bpb,
            median_bpb,
            mean_rules,
            best_rules,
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
                        .mutate_bio(layout.n_particles.max(1), &mut rng)
                } else {
                    pop[pa].mutate_bio(layout.n_particles.max(1), &mut rng)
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
