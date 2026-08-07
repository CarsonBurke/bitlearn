//! Birth: free string from chemistry; residual entropy only if channels are cold.
//!
//! After replication:
//! - **Content** change = mean |Δ| on overlapping cells (length-agnostic fraction).
//! - **Length** change = |L'−Lp| / (n_max−n_min) (0 if same length).
//! If either is below its target, harness tops up **only that channel**.
//! Length top-up uses **local** steps (± words around parent L), not Uniform(n_min,n_max).

use rand::Rng;

use crate::chem::isa::encode_addr;
use crate::chem::Machine;
use crate::config::{
    encode_k, Config, INSN_STRIDE, IP_IDX, K_IN_IDX, K_OUT_IDX, LEN_IDX, MOTOR_BASE, SENSOR_IDX,
};
use crate::genome::seeds::{predict_entry, replicate_entry};

#[inline]
pub fn decode_length(cell: f32, n_min: usize, n_max: usize) -> usize {
    if n_max <= n_min {
        return n_min;
    }
    let c = cell.clamp(0.0, 1.0);
    let span = (n_max - n_min + 1) as f32;
    let mut l = n_min + (c * span).floor() as usize;
    if l > n_max {
        l = n_max;
    }
    l.max(n_min)
}

#[inline]
pub fn encode_length(len: usize, n_min: usize, n_max: usize) -> f32 {
    if n_max <= n_min {
        return 0.5;
    }
    let l = len.clamp(n_min, n_max);
    let span = (n_max - n_min + 1) as f32;
    ((l - n_min) as f32 + 0.5) / span
}

/// Length change ∈ [0,1]: |L'−Lp| / (n_max−n_min).
pub fn length_change_fraction(parent_len: usize, child_len: usize, n_min: usize, n_max: usize) -> f64 {
    let span = (n_max.saturating_sub(n_min)).max(1) as f64;
    (child_len as f64 - parent_len as f64).abs() / span
}

/// One pass: content (min-len mean |Δ|) + overall (max-len, missing=1).
#[derive(Debug, Clone, Copy)]
pub struct PairDistance {
    pub content: f64,
    pub overall: f64,
}

/// Fused parent↔child distance (replaces separate content/overall scans).
pub fn pair_distance(parent: &[f32], child: &[f32]) -> PairDistance {
    let n_min = parent.len().min(child.len());
    let n_max = parent.len().max(child.len());
    if n_max == 0 {
        return PairDistance {
            content: 0.0,
            overall: 0.0,
        };
    }
    let mut content_sum = 0.0f64;
    let mut overall_sum = 0.0f64;
    for i in 0..n_min {
        let d = (parent[i] as f64 - child[i] as f64).abs().min(1.0);
        content_sum += d;
        overall_sum += d;
    }
    overall_sum += (n_max - n_min) as f64; // missing cells count as 1
    let content = if n_min == 0 {
        if parent.len() != child.len() {
            1.0
        } else {
            0.0
        }
    } else {
        content_sum / n_min as f64
    };
    PairDistance {
        content,
        overall: overall_sum / n_max as f64,
    }
}

/// Content-only change ∈ [0,1]: mean |Δ| on shared indices (min length).
pub fn content_change_fraction(parent: &[f32], child: &[f32]) -> f64 {
    pair_distance(parent, child).content
}

/// Combined length-agnostic change (legacy / overall): max-len mean with missing=1.
pub fn change_fraction(parent: &[f32], child: &[f32]) -> f64 {
    pair_distance(parent, child).overall
}

pub fn finalize_zygote(child: &mut [f32], n_min: usize, n_max: usize) {
    use crate::config::{MOTOR_CELLS, SENSOR_BASE, SENSOR_CELLS};

    let n = child.len();
    if n == 0 {
        return;
    }
    // Clear full sensor patch (prediction will re-inject each step).
    let sens_end = (SENSOR_BASE + SENSOR_CELLS).min(n);
    for i in SENSOR_BASE..sens_end {
        child[i] = 0.0;
    }
    if n > IP_IDX {
        child[IP_IDX] = encode_addr(predict_entry(n), n);
    }
    // Clamp full motor patch.
    let mot_end = (MOTOR_BASE + MOTOR_CELLS).min(n);
    for i in MOTOR_BASE..mot_end {
        child[i] = child[i].clamp(0.0, 1.0);
    }
    if n > LEN_IDX {
        child[LEN_IDX] = encode_length(n, n_min, n_max);
    }
    // Keep K ports in range (do not force k=1 — program may have adapted).
    if n > K_IN_IDX {
        child[K_IN_IDX] = child[K_IN_IDX].clamp(0.0, 1.0);
    }
    if n > K_OUT_IDX {
        child[K_OUT_IDX] = child[K_OUT_IDX].clamp(0.0, 1.0);
    }
    let _ = (encode_k, SENSOR_IDX);
}

/// Local length step: ± a few instruction words around current L, clamped.
fn local_length_step<R: Rng + ?Sized>(
    rng: &mut R,
    child: &mut Vec<f32>,
    n_min: usize,
    n_max: usize,
    max_step_words: usize,
) {
    if n_max <= n_min {
        return;
    }
    let max_step = (max_step_words.max(1) * INSN_STRIDE) as i64;
    let delta_cells = rng.gen_range(-max_step..=max_step);
    if delta_cells == 0 {
        // force at least ±one word when we decided to step
        let sign = if rng.gen_bool(0.5) { 1i64 } else { -1 };
        let d = sign * INSN_STRIDE as i64;
        apply_length_delta(child, d, n_min, n_max, rng);
        return;
    }
    apply_length_delta(child, delta_cells, n_min, n_max, rng);
}

fn apply_length_delta<R: Rng + ?Sized>(
    child: &mut Vec<f32>,
    delta_cells: i64,
    n_min: usize,
    n_max: usize,
    rng: &mut R,
) {
    let cur = child.len() as i64;
    let new_l = (cur + delta_cells).clamp(n_min as i64, n_max as i64) as usize;
    if new_l == child.len() {
        return;
    }
    if new_l > child.len() {
        let old = child.len();
        child.resize(new_l, 0.5);
        for i in old..new_l {
            child[i] = rng.gen_range(0.0f32..1.0);
        }
    } else {
        child.truncate(new_l);
    }
}

/// Top up content and/or length residual. `before` is chemistry-only distance.
pub fn apply_residual_entropy<R: Rng + ?Sized>(
    rng: &mut R,
    child: &mut Vec<f32>,
    parent: &[f32],
    content_target: f64,
    length_target: f64,
    n_min: usize,
    n_max: usize,
    length_step_words: usize,
    before: PairDistance,
) -> BirthEntropy {
    let parent_len = parent.len();
    let content_before = before.content;
    let length_before = length_change_fraction(parent_len, child.len(), n_min, n_max);

    let content_needed = (content_target - content_before).max(0.0) > 1e-12;
    let length_needed = (length_target - length_before).max(0.0) > 1e-12;

    if length_needed {
        let mut tries = 0;
        while length_change_fraction(parent_len, child.len(), n_min, n_max) + 1e-12 < length_target
            && tries < 4
        {
            local_length_step(rng, child, n_min, n_max, length_step_words);
            tries += 1;
        }
    }

    // One remeasure after length channel (length can change body).
    let mid = pair_distance(parent, child);
    let content_residual = (content_target - mid.content).max(0.0);
    if content_residual > 1e-12 {
        let n = child.len().max(1);
        let cells = (content_residual * n as f64).ceil() as usize;
        for _ in 0..cells {
            if child.is_empty() {
                break;
            }
            let i = rng.gen_range(0..child.len());
            child[i] = rng.gen_range(0.0f32..1.0);
        }
    }

    let after = pair_distance(parent, child);
    BirthEntropy {
        change_before_topup: before.overall,
        change_after_topup: after.overall,
        content_before,
        content_after: after.content,
        length_before,
        length_after: length_change_fraction(parent_len, child.len(), n_min, n_max),
        residual_applied: content_needed || length_needed,
        content_residual_applied: content_needed,
        length_residual_applied: length_needed,
    }
}

fn run_replication_chemistry<R: Rng + ?Sized>(
    rng: &mut R,
    parent: &[f32],
    cfg: &Config,
) -> Vec<f32> {
    let n_max = cfg.n_max;
    let n_min = cfg.n_min;

    // Parent address space (not n_max pad). Single ownership into Machine.
    let parent_n = parent.len().clamp(n_min, n_max);
    let mut tape = parent[..parent_n.min(parent.len())].to_vec();
    if tape.len() < parent_n {
        tape.resize(parent_n, 0.5);
    }
    if tape.len() > LEN_IDX {
        tape[LEN_IDX] = encode_length(parent_n, n_min, n_max);
    }

    let rep_budget = cfg.replication_ops.saturating_mul(8).max(cfg.replication_ops);
    let mut m = Machine::from_owned(tape, rep_budget);
    let re = replicate_entry(parent_n);
    m.c[IP_IDX] = encode_addr(re, parent_n);

    for _ in 0..cfg.replication_ops {
        let bit = if rng.gen_bool(0.5) { 1u8 } else { 0u8 };
        m.inject_sensor(bit);
        m.run_ops(1);
    }

    for x in m.c.iter_mut() {
        if !x.is_finite() {
            *x = 0.5;
        }
        *x = x.clamp(0.0, 1.0);
    }

    let l = decode_length(m.c[LEN_IDX], n_min, n_max);
    if l == m.c.len() {
        m.c
    } else if l < m.c.len() {
        m.c.truncate(l);
        m.c
    } else {
        let mut child = m.c;
        let old = child.len();
        child.resize(l, 0.5);
        for i in old..l {
            child[i] = rng.gen_range(0.0f32..1.0);
        }
        child
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct BirthEntropy {
    /// Overall change (max-len) before top-up — filled in replicate_with_stats.
    pub change_before_topup: f64,
    pub change_after_topup: f64,
    pub content_before: f64,
    pub content_after: f64,
    pub length_before: f64,
    pub length_after: f64,
    pub residual_applied: bool,
    pub content_residual_applied: bool,
    pub length_residual_applied: bool,
}

pub fn replicate_with_stats<R: Rng + ?Sized>(
    rng: &mut R,
    parent: &[f32],
    cfg: &Config,
) -> (Vec<f32>, BirthEntropy) {
    let mut child = run_replication_chemistry(rng, parent, cfg);
    let before = pair_distance(parent, &child);
    let stats = apply_residual_entropy(
        rng,
        &mut child,
        parent,
        cfg.birth_entropy_target,
        cfg.birth_length_entropy_target,
        cfg.n_min,
        cfg.n_max,
        cfg.birth_length_step_words,
        before,
    );
    finalize_zygote(&mut child, cfg.n_min, cfg.n_max);
    (child, stats)
}

pub fn replicate<R: Rng + ?Sized>(rng: &mut R, parent: &[f32], cfg: &Config) -> Vec<f32> {
    replicate_with_stats(rng, parent, cfg).0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genome::seeds::seed_predictor_identity_replicator;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn length_roundtrip() {
        for l in [64usize, 100, 256] {
            assert_eq!(decode_length(encode_length(l, 64, 256), 64, 256), l);
        }
    }

    #[test]
    fn quiet_rep_tops_up_content_and_or_length() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let parent = seed_predictor_identity_replicator(512);
        let cfg = Config {
            n_init: 512,
            n_min: 512,
            n_max: 1024,
            replication_ops: 4,
            birth_entropy_target: 0.05,
            birth_length_entropy_target: 0.02,
            birth_length_step_words: 4,
            ..Config::default()
        };
        let (child, st) = replicate_with_stats(&mut rng, &parent, &cfg);
        assert!(child.len() >= 512 && child.len() <= 1024);
        // Chemistry almost quiet → residual should fire.
        assert!(st.residual_applied || st.content_before >= 0.05);
        assert!(st.content_after + 1e-6 >= 0.02 || st.length_after > 0.0);
    }

    #[test]
    fn local_length_stays_near_parent_band() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let mut child = vec![0.5f32; 512];
        let parent_len = 512;
        for _ in 0..20 {
            local_length_step(&mut rng, &mut child, 512, 8192, 4);
        }
        // After many ±4-word steps, shouldn't jump to 8192 in 20 steps
        assert!(child.len() < parent_len + 4 * 4 * INSN_STRIDE + 50);
        assert!(child.len() >= 512);
    }

    #[test]
    fn content_identical_zero() {
        let a = vec![0.5f32; 32];
        assert!(content_change_fraction(&a, &a).abs() < 1e-12);
    }
}
