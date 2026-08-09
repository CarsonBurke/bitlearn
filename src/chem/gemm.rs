//! Tile GEMM for Opcode::BlockMac — efficiency-aware budget cost.
//!
//! cost = max(1, ceil(k³ / η × waste)), η=64.
//! Optimal k=16 → 64 budget units (not raw 4096).
//! waste multiplies for unaligned / wrap / C∩A|B (integer milli-units for CUDA parity).

use super::isa::{clamp01, tile_index, BLOCK_K};
use crate::config::{GEMM_EFFICIENCY, K_TILE};

pub use crate::config::K_TILE as TILE;

#[inline]
fn tile_span() -> usize {
    K_TILE * K_TILE
}

#[inline]
pub fn tile_contiguous(base: usize, n: usize) -> bool {
    let span = tile_span();
    n >= span && base <= n - span
}

/// Every penalty in [`gemm_waste_milli`] at once — the worst waste any tile op
/// can be charged, at any `n`, for any bases.
///
/// Three misaligned bases (×3/2 each), three tiles running off the end (×2
/// each), and `C` overlapping `A` or `B` (×5/4): 33.75×.
#[inline]
pub fn gemm_waste_milli_max() -> u32 {
    let mut w: u32 = 1000;
    for _ in 0..3 {
        w = w.saturating_mul(3) / 2;
    }
    for _ in 0..3 {
        w = w.saturating_mul(2);
    }
    w.saturating_mul(5) / 4
}

/// Waste in milli-units (1000 = 1.0). Integer-only for CPU/CUDA parity.
pub fn gemm_waste_milli(n: usize, a_base: usize, b_base: usize, c_base: usize) -> u32 {
    let k = K_TILE;
    let mut w: u32 = 1000;
    for base in [a_base, b_base, c_base] {
        if base % k != 0 {
            w = w.saturating_mul(3) / 2;
        }
    }
    for base in [a_base, b_base, c_base] {
        if !tile_contiguous(base, n) {
            w = w.saturating_mul(2);
        }
    }
    let span = tile_span();
    let overlap = |x: usize, y: usize| x < y.saturating_add(span) && y < x.saturating_add(span);
    if overlap(c_base, a_base) || overlap(c_base, b_base) {
        w = w.saturating_mul(5) / 4;
    }
    w.max(1000)
}

pub fn gemm_waste(n: usize, a_base: usize, b_base: usize, c_base: usize) -> f64 {
    gemm_waste_milli(n, a_base, b_base, c_base) as f64 / 1000.0
}

#[inline]
pub fn block_mac_cost(n: usize, a_base: usize, b_base: usize, c_base: usize) -> usize {
    let k = K_TILE;
    let flops = (k * k * k) as u64;
    let eta = GEMM_EFFICIENCY as u64;
    let waste_m = gemm_waste_milli(n, a_base, b_base, c_base) as u64;
    let den = eta * 1000;
    (flops * waste_m).div_ceil(den).max(1) as usize
}

#[inline]
pub fn block_mac_cost_optimal() -> usize {
    let flops = (K_TILE * K_TILE * K_TILE) as u64;
    let eta = GEMM_EFFICIENCY as u64;
    flops.div_ceil(eta).max(1) as usize
}

/// Most budget units a single instruction can be charged, over all `n` and all
/// bases — 2160, i.e. 33.75× the optimal 64.
///
/// This is a floor on any op budget that must be able to *finish*. Because
/// [`crate::chem::Machine::run_ops`] refuses an unaffordable instruction with
/// the IP unchanged, a budget below this number has words it can never afford
/// from a full tank, and a driver holding one aborts at instruction 0 with
/// everything unspent — indistinguishable, in the readout, from a program that
/// ran to completion and did nothing. See `run_replication_chemistry`.
#[inline]
pub fn block_mac_cost_max() -> usize {
    let flops = (K_TILE * K_TILE * K_TILE) as u64;
    let eta = GEMM_EFFICIENCY as u64;
    let waste_m = gemm_waste_milli_max() as u64;
    let den = eta * 1000;
    (((flops * waste_m).div_ceil(den)).max(1)) as usize
}

pub fn read_tile(c: &[f32], base: usize) -> [f32; BLOCK_K * BLOCK_K] {
    let n = c.len().max(1);
    let mut t = [0.0f32; BLOCK_K * BLOCK_K];
    for i in 0..BLOCK_K {
        for j in 0..BLOCK_K {
            t[i * BLOCK_K + j] = clamp01(c[tile_index(base, i, j, n)]);
        }
    }
    t
}

/// `C_tile += (A'_tile @ B'_tile) / k` with cells centered as `x' = 2x − 1`.
///
/// ## Why centered and k-normalized
///
/// The previous form accumulated raw `[0,1]` products: `C += Σ_p A[i,p]·B[p,j]`.
/// With k=16 that increment averages `16·E[a]·E[b]`, which is `4.0` for a tape
/// sitting at the blank value 0.5 — every output cell clamps to `1.0`. The op
/// was not a GEMM, it was "fill tile with ones", and it could not represent any
/// function of its inputs: non-saturating required mean cell < 1/4.
///
/// Centering makes the product signed and `1/k` keeps a single fire inside
/// `[-1, 1]`, so:
/// - a blank/random tape (cells ≈ 0.5) gives `x' ≈ 0` → **no-op**, not a flood;
/// - structured tiles mix, cancel, and accumulate in both directions;
/// - repeated fires integrate rather than immediately saturate.
pub fn write_tile_mac(
    c: &mut [f32],
    c_base: usize,
    a: &[f32; BLOCK_K * BLOCK_K],
    b: &[f32; BLOCK_K * BLOCK_K],
) -> bool {
    let n = c.len().max(1);
    let inv_k = 1.0f32 / BLOCK_K as f32;
    // Snapshot C before writing, like the CUDA kernel, so a wrap-aliased tile
    // reads pre-op values on both backends (see tests/gpu_parity.rs).
    let c_tile = read_tile(c, c_base);
    let mut wrote_ip = false;
    for i in 0..BLOCK_K {
        for j in 0..BLOCK_K {
            let mut dot = 0.0f32;
            for p in 0..BLOCK_K {
                dot += (2.0 * a[i * BLOCK_K + p] - 1.0) * (2.0 * b[p * BLOCK_K + j] - 1.0);
            }
            let idx = tile_index(c_base, i, j, n);
            c[idx] = clamp01(c_tile[i * BLOCK_K + j] + dot * inv_k);
            if idx == crate::config::IP_IDX {
                wrote_ip = true;
            }
        }
    }
    wrote_ip
}

pub fn exec_block_mac(c: &mut [f32], a_base: usize, b_base: usize, c_base: usize) -> bool {
    let a = read_tile(c, a_base);
    let b = read_tile(c, b_base);
    write_tile_mac(c, c_base, &a, &b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optimal_is_64() {
        assert_eq!(block_mac_cost_optimal(), 64);
    }

    /// `block_mac_cost_max` is a real bound, not a guess — every op budget that
    /// has to be able to finish is sized against it.
    #[test]
    fn no_tile_op_costs_more_than_the_stated_maximum() {
        let max = block_mac_cost_max();
        assert_eq!(max, 2160, "the stated worst case moved");
        assert_eq!(max, 33 * block_mac_cost_optimal() + 48);

        let mut worst = 0usize;
        for n in [
            256usize,
            K_TILE * K_TILE,
            1023,
            1024,
            1708,
            4096,
            crate::config::ABSOLUTE_N_MAX,
        ] {
            // Sweep every residue class mod K_TILE plus both ends of the tape,
            // where the contiguity and overlap penalties live.
            let mut bases: Vec<usize> = (0..2 * K_TILE).collect();
            bases.extend([
                n.saturating_sub(1),
                n.saturating_sub(K_TILE * K_TILE),
                n.saturating_sub(K_TILE * K_TILE + 1),
                n / 2,
                n / 2 + 1,
            ]);
            for &a in &bases {
                for &b in &bases {
                    for &c in &bases {
                        let cost = block_mac_cost(n, a, b, c);
                        assert!(cost <= max, "n={n} a={a} b={b} c={c} cost {cost} > {max}");
                        worst = worst.max(cost);
                    }
                }
            }
        }
        assert_eq!(worst, max, "the bound is not tight — nothing reaches it");
    }

    /// The blank-tape pathology that burned `runs/full_cp5`'s whole budget:
    /// a uniform-0.5 tape must be a fixed point of BLOCK_MAC, not a flood to 1.
    #[test]
    fn blank_tape_tile_mac_is_a_noop() {
        let n = 4 * BLOCK_K * BLOCK_K;
        let mut c = vec![0.5f32; n];
        let a = read_tile(&c, 0);
        let b = read_tile(&c, BLOCK_K * BLOCK_K);
        write_tile_mac(&mut c, 2 * BLOCK_K * BLOCK_K, &a, &b);
        for (i, &v) in c.iter().enumerate() {
            assert!((v - 0.5).abs() < 1e-6, "cell {i} drifted to {v}");
        }
    }

    /// Centered MAC must move cells in *both* directions.
    #[test]
    fn tile_mac_is_signed() {
        let span = BLOCK_K * BLOCK_K;
        let n = 4 * span;
        let mut up = vec![0.5f32; n];
        // A = all 1 (a'=+1), B = all 1 (b'=+1) → dot = +k → +1 per cell.
        for i in 0..span {
            up[i] = 1.0;
            up[span + i] = 1.0;
        }
        let (a, b) = (read_tile(&up, 0), read_tile(&up, span));
        write_tile_mac(&mut up, 2 * span, &a, &b);
        assert!((up[2 * span] - 1.0).abs() < 1e-5, "got {}", up[2 * span]);

        let mut down = vec![0.5f32; n];
        // A = all 1 (+1), B = all 0 (−1) → dot = −k → −1 per cell.
        for i in 0..span {
            down[i] = 1.0;
            down[span + i] = 0.0;
        }
        let (a, b) = (read_tile(&down, 0), read_tile(&down, span));
        write_tile_mac(&mut down, 2 * span, &a, &b);
        assert!(
            (down[2 * span] - 0.0).abs() < 1e-5,
            "got {}",
            down[2 * span]
        );
    }

    /// One fire moves a cell by at most 1.0, so repeated fires integrate.
    #[test]
    fn single_fire_is_bounded_by_one() {
        let span = BLOCK_K * BLOCK_K;
        let n = 4 * span;
        let mut c = vec![0.0f32; n];
        for i in 0..span {
            c[i] = if i % 3 == 0 { 1.0 } else { 0.0 };
            c[span + i] = if i % 2 == 0 { 1.0 } else { 0.25 };
        }
        c[2 * span..3 * span].fill(0.5);
        let (a, b) = (read_tile(&c, 0), read_tile(&c, span));
        write_tile_mac(&mut c, 2 * span, &a, &b);
        for i in 0..span {
            let v = c[2 * span + i];
            assert!((0.0..=1.0).contains(&v), "cell {i} = {v}");
        }
    }

    #[test]
    fn waste_raises_cost() {
        let n = 2048;
        let good = block_mac_cost(n, 512, 768, 1024);
        let bad = block_mac_cost(n, 513, 770, 1030);
        assert_eq!(good, 64);
        assert!(bad > good);
    }
}
