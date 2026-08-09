//! Crossover for open-ended (variable-length) genomes.

use rand::Rng;

/// Breed two parents. **Child length is `parent_a`'s** — `parent_b` contributes
/// content, never capacity.
///
/// It used to be `max(len_a, len_b)`, with `parent_b`'s tail appended whole.
/// That is a one-way length ratchet: pairing a 1024-cell parent with a
/// 16384-cell one produced a 16384-cell child every time, and length could only
/// ever go up through this operator. Worse, the appended tail is not
/// recombination — it is 15360 cells of an unrelated program grafted on wholesale,
/// paying the full rent of a doubling ladder (0.0672 score across the band) for
/// material the child's control flow has never reached.
///
/// `parent_a` is the parent that replicated; its length is what selection
/// actually measured. Length moves through [`super::length_step`] alone, which
/// is one bounded in-frame indel at a rare probability in either direction.
///
/// The shared prefix takes a two-point segment from `parent_b` **at the same
/// offsets**. That is the operation position-independent addressing makes
/// meaningful: an absolute operand in the segment names the same cell it named
/// in `parent_b`, and a relative one is measured from its own instruction word,
/// which lands at the same index. Under the old `floor(cell·n)` addressing a
/// transplanted segment was retargeted by the length difference and crossover
/// was noise.
pub fn crossover<R: Rng + ?Sized>(
    rng: &mut R,
    parent_a: &[f32],
    parent_b: &[f32],
    crossover_p: f64,
) -> Vec<f32> {
    if parent_a.is_empty() {
        return parent_b.to_vec();
    }
    if parent_b.is_empty() || !rng.gen_bool(crossover_p) {
        return parent_a.to_vec();
    }
    let mut child = parent_a.to_vec();
    let shared = parent_a.len().min(parent_b.len());
    // Two-point mix on the shared prefix.
    let mut i = rng.gen_range(0..shared);
    let mut j = rng.gen_range(0..shared);
    if i > j {
        std::mem::swap(&mut i, &mut j);
    }
    child[i..=j].copy_from_slice(&parent_b[i..=j]);
    child
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    /// Length is `parent_a`'s in both directions — no ratchet either way.
    #[test]
    fn crossover_keeps_the_replicating_parents_length() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let short = vec![0.0f32; 32];
        let long = vec![1.0f32; 48];
        for _ in 0..64 {
            assert_eq!(crossover(&mut rng, &short, &long, 1.0).len(), 32);
            assert_eq!(crossover(&mut rng, &long, &short, 1.0).len(), 48);
        }
    }

    /// Everything outside the transplanted segment is `parent_a`, and the
    /// segment sits at the offsets it occupied in `parent_b`.
    #[test]
    fn crossover_transplants_one_contiguous_segment_in_place() {
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let a = vec![0.0f32; 64];
        let b: Vec<f32> = (0..40).map(|i| (i + 1) as f32).collect();
        for _ in 0..64 {
            let c = crossover(&mut rng, &a, &b, 1.0);
            let seg: Vec<usize> = (0..c.len()).filter(|&i| c[i] != 0.0).collect();
            if seg.is_empty() {
                continue; // b[i] == 0.0 nowhere, so this means the segment is [0,0] of a zero
            }
            let (lo, hi) = (seg[0], seg[seg.len() - 1]);
            assert_eq!(seg, (lo..=hi).collect::<Vec<_>>(), "segment not contiguous");
            assert!(hi < b.len(), "segment ran past the shared prefix");
            for i in lo..=hi {
                assert_eq!(c[i], b[i], "cell {i} did not come from b at its own offset");
            }
        }
    }
}
