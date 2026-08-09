//! Harness baselines (not organisms): constant, unigram, bit Markov on codepoint soft-bits.
//!
//! **Position-wise bit marginals** (`pos_bit_marginal_*`) are the free static
//! prior, and the attractor evolution falls into. It is **reported, never
//! ranked** — see `fitness::score`, which explains why subtracting a per-window
//! constant cannot change a within-generation ranking.
//!
//! [`categorical_bpb`] adds the two lines that sit *below* the whole system: a
//! categorical model over whole codepoints, which the bit-factorised head cannot
//! express at any price.

use super::bpb::bits_per_byte;
use crate::chem::binary_nll_bits;
use crate::config::CP_BITS;
use crate::data::CpSlice;

#[derive(Debug, Clone, Default)]
pub struct BaselineReport {
    pub constant_bpb: f64,
    /// Global P(bit=1) over flattened soft-bits (weak baseline).
    pub unigram_bpb: f64,
    pub markov1_bpb: f64,
    pub unigram_p1: f64,
    /// Position-wise static bit prior (21 lanes); free lunch for e-mode motors.
    pub pos_marginal_bpb: f64,
    /// Categorical unigram over **whole codepoints**, Laplace over the observed
    /// alphabet. See [`categorical_bpb`] — this is the head's ceiling, not an
    /// organism's.
    pub cat_unigram_bpb: f64,
    /// Order-1 categorical over whole codepoints, backing off to the uniform
    /// alphabet prior. The nearest thing to what a *real* compressor of this
    /// stream would do at order 1.
    pub cat_markov1_bpb: f64,
}

/// Baselines under the **same protocol as a windowed organism score**: fitted and
/// evaluated per window, then byte-weighted.
///
/// These are in-sample oracles (`pos_marginal` fits the very lanes it scores), so
/// fitting once over a whole 4-window val slice and comparing that against an
/// organism scored per window is a protocol mismatch — the same class of error
/// that made val a different machine from train. `gap_vs_unigram` and the
/// `baseline/*_val_bpb` scalars are read as "did the champion beat the free
/// prior", which is only meaningful if both sides saw the same windows.
pub fn report_windowed(stream: &CpSlice<'_>, window_bytes: usize, eps: f64) -> BaselineReport {
    let mut acc = BaselineReport::default();
    let mut total = 0usize;
    for w in stream.byte_windows(window_bytes) {
        let b = report(&w, eps);
        let n = w.n_bytes() as f64;
        acc.constant_bpb += b.constant_bpb * n;
        acc.unigram_bpb += b.unigram_bpb * n;
        acc.markov1_bpb += b.markov1_bpb * n;
        acc.unigram_p1 += b.unigram_p1 * n;
        acc.pos_marginal_bpb += b.pos_marginal_bpb * n;
        acc.cat_unigram_bpb += b.cat_unigram_bpb * n;
        acc.cat_markov1_bpb += b.cat_markov1_bpb * n;
        total += w.n_bytes();
    }
    if total == 0 {
        return report(stream, eps);
    }
    let n = total as f64;
    BaselineReport {
        constant_bpb: acc.constant_bpb / n,
        unigram_bpb: acc.unigram_bpb / n,
        markov1_bpb: acc.markov1_bpb / n,
        unigram_p1: acc.unigram_p1 / n,
        pos_marginal_bpb: acc.pos_marginal_bpb / n,
        cat_unigram_bpb: acc.cat_unigram_bpb / n,
        cat_markov1_bpb: acc.cat_markov1_bpb / n,
    }
}

/// Constant p=0.5 predictor on all soft-bits of the codepoint stream.
pub fn constant_bpb(stream: &CpSlice<'_>, eps: f64) -> f64 {
    report(stream, eps).constant_bpb
}

/// Empirical P(bit=1) on the soft-bit stream, used as iid predictor.
pub fn unigram_bpb(stream: &CpSlice<'_>, eps: f64) -> f64 {
    report(stream, eps).unigram_bpb
}

/// Order-1 Markov on soft-bits: p(x_t | x_{t-1}).
pub fn markov_bpb(stream: &CpSlice<'_>, eps: f64) -> f64 {
    report(stream, eps).markov1_bpb
}

/// Laplace-smoothed position-wise P(bit=1) for each of [`CP_BITS`] lanes, plus bpb.
///
/// For codepoint bit index `b`, `p[b] = (count_1[b] + 1) / (n_cp + 2)`.
/// Optimal static motor: always emit `p[b]` in lane `b`. This is the free lunch
/// that absolute BNLL pays for e-mode / ASCII high-bit-zero priors.
pub fn pos_bit_marginals(stream: &CpSlice<'_>, eps: f64) -> ([f64; CP_BITS], f64) {
    let n_bytes = stream.n_bytes();
    if stream.n_cp == 0 || n_bytes == 0 || stream.bits.len() < stream.n_cp * CP_BITS {
        return ([0.5; CP_BITS], f64::INFINITY);
    }
    let mut ones = [0u64; CP_BITS];
    for t in 0..stream.n_cp {
        let base = t * CP_BITS;
        for b in 0..CP_BITS {
            if stream.bits[base + b] != 0 {
                ones[b] += 1;
            }
        }
    }
    let n = stream.n_cp as f64;
    let mut p = [0.5f64; CP_BITS];
    for b in 0..CP_BITS {
        // Laplace (add-one) smoothing, then eps clamp for BNLL.
        p[b] = ((ones[b] as f64 + 1.0) / (n + 2.0)).clamp(eps, 1.0 - eps);
    }
    let mut nll = 0.0;
    for t in 0..stream.n_cp {
        let base = t * CP_BITS;
        for b in 0..CP_BITS {
            nll += binary_nll_bits(stream.bits[base + b], p[b]);
        }
    }
    (p, bits_per_byte(nll, n_bytes))
}

/// Bits-per-byte of the position-wise static bit prior on this stream.
#[inline]
pub fn pos_bit_marginal_bpb(stream: &CpSlice<'_>, eps: f64) -> f64 {
    pos_bit_marginals(stream, eps).1
}

/// Categorical unigram and order-1 bpb over whole codepoints.
///
/// **Neither is reachable by any organism under the shipped head, and that is
/// why they are logged.** Every other line in this module — and every organism —
/// is a product of independent Bernoullis over a codepoint's 21-bit expansion,
/// because that is the shape of the motor patch. Such a product cannot
/// represent a categorical distribution: it has no way to say "either `a`
/// (0x61) or `b` (0x62)" without also putting mass on 0x60 and 0x63. The bits of
/// a scalar value are an arbitrary positional code, not independent features,
/// and the mutual information between lanes is discarded by construction.
///
/// Measured on the tokenizer corpus (`bitlearn baseline`, in-sample per window
/// like every other baseline here):
///
/// | | `pos_marginal` | `cat_unigram` | `cat_markov1` |
/// |---|---|---|---|
/// | train | 5.8741 | **4.9378** | **3.8760** |
/// | val   | 5.7885 | **4.7230** | **3.7709** |
///
/// The gap is not an artifact of leaving the categorical model's own
/// description unpaid. Charged in full — the alphabet at 21 bits per symbol
/// plus one fitted magnitude per symbol, which is far more than a real coder
/// would spend on sorted ASCII — the unigram still clears the best organism this
/// substrate can express by 0.71 bpb at a 4096-byte window and 0.90 at 65536
/// (`examples/description_length.rs`, which charges both sides and averages 64
/// windows per row).
///
/// The consequence that matters: the **entire learnable prize inside this head
/// is ~0.11 bpb**, from the static marginal (5.867) to the best expressible
/// lag-1 organism (5.747), and it is near-flat in window size. That is a 2%
/// improvement costing ~90
/// correctly-addressed cells to assemble, so the degenerate constant emitter
/// sits within 2% of the frontier and there is almost nothing for selection to
/// climb. Changing this is a design-lock decision (`codepoint I/O`), not a bug
/// fix; until it is made, these two columns say how much of the problem the head
/// is hiding.
///
/// Caveats, so these are not over-read. Both are fitted in-sample on the window
/// they score, matching every other baseline here, but `cat_markov1` is the
/// optimistic one: with `V^2` possible bigrams on a `V ~ 82`-symbol alphabet and
/// only a few thousand codepoints, its held-out value is materially worse (not
/// measured here). Neither reserves escape mass for unseen symbols, so neither
/// is a valid code out of sample. Read `cat_unigram` as the solid line and
/// `cat_markov1` as an in-sample bound.
pub fn categorical_bpb(stream: &CpSlice<'_>, _eps: f64) -> (f64, f64) {
    use std::collections::HashMap;
    let (n, n_bytes) = (stream.n_cp, stream.n_bytes());
    if n == 0 || n_bytes == 0 {
        return (f64::INFINITY, f64::INFINITY);
    }
    let cps: Vec<u32> = (0..n).map(|i| stream.cp(i)).collect();
    let mut uni: HashMap<u32, f64> = HashMap::new();
    for &c in &cps {
        *uni.entry(c).or_insert(0.0) += 1.0;
    }
    let v = uni.len() as f64;
    // Laplace over the observed alphabet: the same add-one estimator the bit
    // baselines use, lifted from 2 symbols to `V`.
    let nll_u: f64 = uni
        .values()
        .map(|&c| c * -((c + 1.0) / (n as f64 + v)).log2())
        .sum();

    let mut bi: HashMap<(u32, u32), f64> = HashMap::new();
    let mut ctx: HashMap<u32, f64> = HashMap::new();
    for w in cps.windows(2) {
        *bi.entry((w[0], w[1])).or_insert(0.0) += 1.0;
        *ctx.entry(w[0]).or_insert(0.0) += 1.0;
    }
    // The first codepoint has no context, so it is charged at the uniform
    // alphabet prior rather than smuggled in free.
    let nll_m: f64 = v.log2()
        + bi.iter()
            .map(|(&(a, _), &c)| c * -((c + 1.0) / (ctx[&a] + v)).log2())
            .sum::<f64>();
    (bits_per_byte(nll_u, n_bytes), bits_per_byte(nll_m, n_bytes))
}

/// Single-pass baselines: ones count + Markov transition counts + NLL walks fused
/// where possible (two linear passes over bits total, not three separate full reports).
pub fn report(stream: &CpSlice<'_>, eps: f64) -> BaselineReport {
    let bits = stream.bits;
    let n_bytes = stream.n_bytes();
    let pos_marginal_bpb = pos_bit_marginal_bpb(stream, eps);
    let (cat_unigram_bpb, cat_markov1_bpb) = categorical_bpb(stream, eps);
    if bits.is_empty() || n_bytes == 0 {
        return BaselineReport {
            constant_bpb: f64::INFINITY,
            unigram_bpb: f64::INFINITY,
            markov1_bpb: f64::INFINITY,
            unigram_p1: 0.5,
            pos_marginal_bpb,
            cat_unigram_bpb,
            cat_markov1_bpb,
        };
    }

    // Pass 1: ones + Markov transition counts.
    let mut ones = 0usize;
    let mut cnt = [[0u64; 2]; 2];
    ones += (bits[0] != 0) as usize;
    for t in 0..bits.len().saturating_sub(1) {
        let a = bits[t] as usize;
        let b = bits[t + 1] as usize;
        cnt[a][b] += 1;
        ones += (bits[t + 1] != 0) as usize;
    }
    let p1 = (ones as f64 / bits.len() as f64).clamp(eps, 1.0 - eps);
    let p_const = 0.5_f64.clamp(eps, 1.0 - eps);

    let mut p_table = [[0.5f64; 2]; 2];
    for prev in 0..2 {
        let tot = cnt[prev][0] + cnt[prev][1];
        if tot > 0 {
            p_table[prev][1] = (cnt[prev][1] as f64 / tot as f64).clamp(eps, 1.0 - eps);
            p_table[prev][0] = 1.0 - p_table[prev][1];
        }
    }

    // Pass 2: all three NLLs in one walk.
    let mut nll_c = 0.0;
    let mut nll_u = 0.0;
    let mut nll_m = 0.0;
    nll_c += binary_nll_bits(bits[0], p_const);
    nll_u += binary_nll_bits(bits[0], p1);
    nll_m += binary_nll_bits(bits[0], p_const);
    for t in 0..bits.len() - 1 {
        let x = bits[t + 1];
        let prev = bits[t] as usize;
        nll_c += binary_nll_bits(x, p_const);
        nll_u += binary_nll_bits(x, p1);
        nll_m += binary_nll_bits(x, p_table[prev][1]);
    }

    BaselineReport {
        constant_bpb: bits_per_byte(nll_c, n_bytes),
        unigram_bpb: bits_per_byte(nll_u, n_bytes),
        markov1_bpb: bits_per_byte(nll_m, n_bytes),
        unigram_p1: p1,
        pos_marginal_bpb,
        cat_unigram_bpb,
        cat_markov1_bpb,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::CpStream;

    /// The design error, as an executable claim. A product of independent
    /// Bernoullis over a codepoint's bit expansion cannot reach the joint
    /// distribution, and the gap is the multi-information between bit lanes.
    /// If this ever stops holding, the head has been fixed and
    /// `fitness::score::description_rent` should be revisited — see its docs.
    #[test]
    fn the_bit_factorised_head_cannot_reach_the_categorical_line() {
        // Skewed, structured ASCII, long enough that the alphabet's smoothing
        // cost is amortised the way it is on a real train window.
        let words = ["the ", "quick ", "brown ", "fox ", "the ", "lazy ", "the "];
        let text: String = (0..800).map(|i| words[i % words.len()]).collect();
        let s = CpStream::from_str(&text);
        let sl = s.slice(0, s.n_cp());
        let r = report(&sl, 1e-6);

        assert!(
            r.cat_unigram_bpb < r.pos_marginal_bpb,
            "categorical unigram {} should beat the bit-factorised oracle {}",
            r.cat_unigram_bpb,
            r.pos_marginal_bpb
        );
        assert!(
            r.cat_markov1_bpb < r.cat_unigram_bpb,
            "order-1 {} should beat order-0 {}",
            r.cat_markov1_bpb,
            r.cat_unigram_bpb
        );
        // The bit-level `markov1` conditions each lane on the *previous lane of
        // the same codepoint*, not on the previous codepoint, so it is not a
        // sequence model at all and must not be read as one.
        assert!(
            r.cat_markov1_bpb < r.markov1_bpb,
            "cat {} vs bit {}",
            r.cat_markov1_bpb,
            r.markov1_bpb
        );
    }

    /// `cp` must invert the bit expansion exactly, or every categorical line
    /// above is measured on the wrong symbols.
    #[test]
    fn codepoints_round_trip_through_their_bit_plane() {
        let text = "abcABC \u{e9}\u{4e2d}\u{1f600}~\u{7f}";
        let s = CpStream::from_str(text);
        let sl = s.slice(0, s.n_cp());
        let got: String = (0..sl.n_cp)
            .map(|i| char::from_u32(sl.cp(i)).expect("valid scalar"))
            .collect();
        assert_eq!(got, text);
    }

    #[test]
    fn pos_marginal_beats_constant_on_ascii() {
        let s = CpStream::from_str("the eeeee space space hello world english text");
        let sl = s.slice(0, s.n_cp());
        let r = report(&sl, 1e-6);
        assert!(r.pos_marginal_bpb.is_finite());
        assert!(
            r.pos_marginal_bpb < r.constant_bpb - 1.0,
            "pos_marg={} const={}",
            r.pos_marginal_bpb,
            r.constant_bpb
        );
        // Position marginals should beat weak global bit-rate unigram on ASCII.
        assert!(
            r.pos_marginal_bpb < r.unigram_bpb,
            "pos_marg={} global_u={}",
            r.pos_marginal_bpb,
            r.unigram_bpb
        );
    }

    #[test]
    fn pos_marginal_all_zero_bits_near_zero_nll() {
        // All-zero codepoints (U+0000) → every lane p≈0 after Laplace still low NLL for x=0.
        let n = 32;
        let cps = vec![0u32; n];
        let bl = vec![1u8; n];
        let s = CpStream::from_cps(cps, bl);
        let sl = s.slice(0, s.n_cp());
        let bpb = pos_bit_marginal_bpb(&sl, 1e-6);
        assert!(bpb < 2.0, "bpb={bpb}");
    }
}
