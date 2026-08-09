//! Harness baselines (not organisms) on the raw bit stream.
//!
//! Two of these matter and the rest are scale marks.
//!
//! * [`byte_pos_marginals`] is the **do-nothing line**: a byte-aligned constant
//!   emitter, eight cells and no program. It is what a tape converges to when it
//!   computes nothing, so "did this organism find any structure" means "did it
//!   beat this". Reported, never ranked — see `fitness::score` for why
//!   subtracting a per-window constant cannot change a within-generation
//!   ranking.
//! * [`categorical_bpb`] gives order-0 and order-1 over **bytes**. Under the old
//!   codepoint-bit head these were unreachable at any price, because a product
//!   of independent Bernoullis over a symbol's bit expansion cannot be a
//!   categorical. On the raw bit stream they are **reachable**: emitting one bit
//!   at a time makes the product `p(b_0)·p(b_1|b_0)···` the chain rule, an
//!   identity, and the order-0 byte model is exactly the within-byte chain. They
//!   have gone from a ceiling the substrate could not touch to a rung on the
//!   ladder it climbs.
//!
//! Measured on the tokenizer corpus at a 65 536-byte window: constant 8.0000,
//! byte-aligned marginal 6.0846, order-0 bytes 5.0433, order-1 bytes 3.8795.

use super::bpb::bits_per_byte;
use crate::chem::binary_nll_bits;
use crate::data::BitSlice;

#[derive(Debug, Clone, Default)]
pub struct BaselineReport {
    /// Constant `p = 0.5` on every stream bit. Exactly 8.0 bpb by construction —
    /// the price of not predicting at all.
    pub constant_bpb: f64,
    /// Global `P(bit = 1)` over the stream, as an iid predictor. Weak: raw bits
    /// are near-balanced, so this barely improves on the constant.
    pub unigram_bpb: f64,
    /// `p(bit | previous bit)`. Also weak, and for the same reason — one bit of
    /// context says almost nothing about the next.
    pub markov1_bpb: f64,
    pub unigram_p1: f64,
    /// The do-nothing line: byte-aligned constant emitter. See
    /// [`byte_pos_marginals`].
    pub pos_marginal_bpb: f64,
    /// Order-0 over bytes — equivalently, the within-byte chain rule.
    pub cat_unigram_bpb: f64,
    /// Order-1 over bytes: the within-byte chain conditioned on the previous
    /// byte.
    pub cat_markov1_bpb: f64,
}

/// Baselines under the **same protocol as a windowed organism score**: fitted
/// and evaluated per window, then byte-weighted.
///
/// These are in-sample oracles, so fitting once over a whole multi-window val
/// slice and comparing that against an organism scored per window is a protocol
/// mismatch — the same class of error that once made val a different machine
/// from train.
pub fn report_windowed(w: &BitSlice<'_>, window_bytes: usize, eps: f64) -> BaselineReport {
    let mut acc = BaselineReport::default();
    let mut total = 0usize;
    for win in w.byte_windows(window_bytes) {
        let b = report(&win, eps);
        let n = win.n_bytes() as f64;
        acc.constant_bpb += b.constant_bpb * n;
        acc.unigram_bpb += b.unigram_bpb * n;
        acc.markov1_bpb += b.markov1_bpb * n;
        acc.unigram_p1 += b.unigram_p1 * n;
        acc.pos_marginal_bpb += b.pos_marginal_bpb * n;
        acc.cat_unigram_bpb += b.cat_unigram_bpb * n;
        acc.cat_markov1_bpb += b.cat_markov1_bpb * n;
        total += win.n_bytes();
    }
    if total == 0 {
        return report(w, eps);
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

/// The do-nothing line: `p[j] = P(stream bit at index ≡ j mod 8 is 1)`,
/// Laplace-smoothed.
///
/// This is what a tape with no program converges to — eight cells, no
/// computation, no context — and it is the number every organism has to beat.
/// **6.0846 bpb** on the tokenizer corpus at a 65 536-byte window.
///
/// Fixed at eight bits deliberately, even though an organism chooses its own
/// emission length. The reference line has to be one protocol or it is not a
/// line — and eight is where a constant emitter does *best*, so this is the
/// strongest do-nothing organism rather than a convenient weak one. An unaligned
/// constant emitter scores ~7.88 on the same window; see
/// `examples/bit_ladder.rs`, which checks a hand-built organism at `m = 8`
/// against this function and gets the same four decimals.
pub fn byte_pos_marginals(w: &BitSlice<'_>, eps: f64) -> ([f64; 8], f64) {
    let n_bits = w.n_bits();
    if n_bits == 0 {
        return ([0.5; 8], f64::INFINITY);
    }
    let mut ones = [0u64; 8];
    for i in 0..n_bits {
        ones[i & 7] += u64::from(w.bit(i));
    }
    let per = (n_bits / 8) as f64;
    let mut p = [0.5f64; 8];
    for (j, pj) in p.iter_mut().enumerate() {
        *pj = ((ones[j] as f64 + 1.0) / (per + 2.0)).clamp(eps, 1.0 - eps);
    }
    let mut nll = 0.0;
    for i in 0..n_bits {
        nll += binary_nll_bits(w.bit(i), p[i & 7]);
    }
    (p, bits_per_byte(nll, w.n_bytes()))
}

/// Bits-per-byte of the byte-aligned constant emitter — the do-nothing line.
pub fn byte_pos_marginal_bpb(w: &BitSlice<'_>, eps: f64) -> f64 {
    byte_pos_marginals(w, eps).1
}

/// Constant `p = 0.5` on every stream bit.
pub fn constant_bpb(w: &BitSlice<'_>, eps: f64) -> f64 {
    report(w, eps).constant_bpb
}

/// Global `P(bit = 1)` as an iid predictor.
pub fn unigram_bpb(w: &BitSlice<'_>, eps: f64) -> f64 {
    report(w, eps).unigram_bpb
}

/// `p(bit | previous bit)`.
pub fn markov_bpb(w: &BitSlice<'_>, eps: f64) -> f64 {
    report(w, eps).markov1_bpb
}

/// Order-0 and order-1 categorical over **bytes**, Laplace over the observed
/// alphabet.
///
/// Both are *reachable* on this substrate, which is the whole reason the I/O
/// contract was changed. Order-0 is the within-byte chain rule — emit one bit at
/// a time and let each bit's probability depend on the bits of the same byte
/// already revealed, which the sensor supplies for free because they are simply
/// the most recent stream bits. Order-1 additionally conditions on the previous
/// byte, which is eight more bits of the same sensor window.
///
/// Under codepoint-bit I/O neither was reachable at any price: the motor patch
/// committed all 21 bits of a symbol before any was revealed, so every organism
/// was a product of independent Bernoullis and the mutual information between
/// lanes was discarded by construction. That gap was 0.71–0.90 bpb against a
/// total expressible prize of 0.11 — six to eight times the whole ladder.
///
/// Caveat, so these are not over-read: both are fitted in-sample on the window
/// they score, matching every other baseline here, and neither reserves escape
/// mass for unseen symbols, so neither is a valid code out of sample.
/// `cat_markov1` is the optimistic one — 65 536 possible byte bigrams against a
/// few thousand samples.
pub fn categorical_bpb(w: &BitSlice<'_>, _eps: f64) -> (f64, f64) {
    let bytes = w.bytes;
    let n = bytes.len();
    if n == 0 {
        return (f64::INFINITY, f64::INFINITY);
    }
    let mut uni = [0f64; 256];
    for &b in bytes {
        uni[b as usize] += 1.0;
    }
    let v = uni.iter().filter(|&&c| c > 0.0).count() as f64;
    // Laplace over the observed alphabet: the same add-one estimator the bit
    // baselines use, lifted from 2 symbols to `V`.
    let nll_u: f64 = uni
        .iter()
        .filter(|&&c| c > 0.0)
        .map(|&c| c * -((c + 1.0) / (n as f64 + v)).log2())
        .sum();

    let mut bi = vec![0f64; 256 * 256];
    let mut ctx = [0f64; 256];
    for pair in bytes.windows(2) {
        bi[pair[0] as usize * 256 + pair[1] as usize] += 1.0;
        ctx[pair[0] as usize] += 1.0;
    }
    // The first byte has no context, so it is charged at the uniform alphabet
    // prior rather than smuggled in free.
    let mut nll_m = v.log2();
    for a in 0..256usize {
        if ctx[a] == 0.0 {
            continue;
        }
        for b in 0..256usize {
            let c = bi[a * 256 + b];
            if c > 0.0 {
                nll_m += c * -((c + 1.0) / (ctx[a] + v)).log2();
            }
        }
    }
    (bits_per_byte(nll_u, n), bits_per_byte(nll_m, n))
}

/// Single-pass bit baselines fused where possible, plus the two categorical
/// lines and the do-nothing line.
pub fn report(w: &BitSlice<'_>, eps: f64) -> BaselineReport {
    let n_bits = w.n_bits();
    let n_bytes = w.n_bytes();
    let pos_marginal_bpb = byte_pos_marginal_bpb(w, eps);
    let (cat_unigram_bpb, cat_markov1_bpb) = categorical_bpb(w, eps);
    if n_bits == 0 || n_bytes == 0 {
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

    // Pass 1: ones + order-1 transition counts.
    let mut ones = u64::from(w.bit(0));
    let mut cnt = [[0u64; 2]; 2];
    for t in 0..n_bits - 1 {
        let (a, b) = (w.bit(t) as usize, w.bit(t + 1) as usize);
        cnt[a][b] += 1;
        ones += b as u64;
    }
    let p1 = (ones as f64 / n_bits as f64).clamp(eps, 1.0 - eps);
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
    let (mut nll_c, mut nll_u, mut nll_m) = (0.0, 0.0, 0.0);
    nll_c += binary_nll_bits(w.bit(0), p_const);
    nll_u += binary_nll_bits(w.bit(0), p1);
    nll_m += binary_nll_bits(w.bit(0), p_const);
    for t in 0..n_bits - 1 {
        let x = w.bit(t + 1);
        let prev = w.bit(t) as usize;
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
    use crate::data::ByteStream;

    fn structured() -> ByteStream {
        let words = ["the ", "quick ", "brown ", "fox ", "the ", "lazy ", "the "];
        ByteStream::from_str(&(0..800).map(|i| words[i % words.len()]).collect::<String>())
    }

    /// Not predicting costs exactly 8 bits per byte, and the do-nothing organism
    /// beats it. These two pin the ends of the scale everything else is read on.
    #[test]
    fn the_constant_line_is_exactly_eight_and_the_do_nothing_organism_beats_it() {
        let s = structured();
        let r = report(&s.slice(0, s.n_cp()), 1e-9);
        assert!(
            (r.constant_bpb - 8.0).abs() < 1e-9,
            "constant {}",
            r.constant_bpb
        );
        assert!(r.pos_marginal_bpb < r.constant_bpb - 1.0);
    }

    /// The ladder the substrate exists to make climbable: the byte-aligned
    /// constant emitter is beaten by the within-byte chain rule, which is beaten
    /// by conditioning on the previous byte.
    ///
    /// Under codepoint-bit I/O the first of these gaps was unreachable at any
    /// price. If this ordering ever inverts, either the corpus has no byte
    /// structure or the categorical estimator is broken.
    #[test]
    fn the_chain_rule_rungs_are_ordered_and_all_beat_doing_nothing() {
        let s = structured();
        let r = report(&s.slice(0, s.n_cp()), 1e-9);
        assert!(
            r.cat_unigram_bpb < r.pos_marginal_bpb,
            "order-0 bytes {} should beat the do-nothing line {}",
            r.cat_unigram_bpb,
            r.pos_marginal_bpb
        );
        assert!(
            r.cat_markov1_bpb < r.cat_unigram_bpb,
            "order-1 {} should beat order-0 {}",
            r.cat_markov1_bpb,
            r.cat_unigram_bpb
        );
        // The bit-level `markov1` conditions on one raw bit of context, which is
        // nearly nothing — it must not be mistaken for a sequence model.
        assert!(r.cat_markov1_bpb < r.markov1_bpb);
        assert!(
            r.markov1_bpb > r.pos_marginal_bpb,
            "one bit of context is worth less than byte alignment"
        );
    }

    /// Windowed and whole-slice reports must agree closely on a homogeneous
    /// stream, or the protocol correction is doing something other than
    /// correcting the protocol.
    #[test]
    fn windowed_baselines_track_the_whole_slice_report() {
        let s = structured();
        let w = s.slice(0, s.n_cp());
        let whole = report(&w, 1e-9);
        let win = report_windowed(&w, 512, 1e-9);
        assert!((whole.constant_bpb - win.constant_bpb).abs() < 1e-9);
        // Refitting per window costs a little on the fitted lines, never much.
        assert!((whole.pos_marginal_bpb - win.pos_marginal_bpb).abs() < 0.05);
        assert!(win.cat_unigram_bpb > whole.cat_unigram_bpb - 1e-9);
    }

    #[test]
    fn an_empty_window_is_infinite_rather_than_a_panic() {
        let r = report(&BitSlice { bytes: &[] }, 1e-9);
        assert!(r.constant_bpb.is_infinite() && r.cat_unigram_bpb.is_infinite());
    }
}
