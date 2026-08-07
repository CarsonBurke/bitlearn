//! Crossover for open-ended (variable-length) genomes.

use rand::Rng;

/// Breed two parents. Child length = max(len_a, len_b) by default (keeps capacity).
/// Overlapping prefix uses two-point mix; tail comes from the longer parent.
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
    let n = parent_a.len().max(parent_b.len());
    let mut child = vec![0.5f32; n];
    let na = parent_a.len().min(n);
    let nb = parent_b.len().min(n);
    child[..na].copy_from_slice(&parent_a[..na]);
    // Two-point mix on the shared prefix
    let shared = na.min(nb).max(1);
    let mut i = rng.gen_range(0..shared);
    let mut j = rng.gen_range(0..shared);
    if i > j {
        std::mem::swap(&mut i, &mut j);
    }
    child[i..=j].copy_from_slice(&parent_b[i..=j]);
    // If B longer, keep B's tail
    if nb > na {
        child[na..nb].copy_from_slice(&parent_b[na..nb]);
    }
    child
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn crossover_variable_lengths() {
        let mut rng = ChaCha8Rng::seed_from_u64(3);
        let a = vec![0.0f32; 32];
        let b = vec![1.0f32; 48];
        let c = crossover(&mut rng, &a, &b, 1.0);
        assert_eq!(c.len(), 48);
    }
}
