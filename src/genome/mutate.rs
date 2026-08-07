//! Optional budgeted harness edits (ablation only; birth residual entropy is preferred).

use rand::Rng;

pub fn mutate_budgeted<R: Rng + ?Sized>(rng: &mut R, child: &mut [f32], edits: usize) {
    let n = child.len();
    if n == 0 || edits == 0 {
        return;
    }
    for _ in 0..edits {
        let i = rng.gen_range(0..n);
        child[i] = rng.gen_range(0.0f32..1.0);
    }
}

pub fn mutate<R: Rng + ?Sized>(rng: &mut R, child: &mut [f32], edits: usize) {
    mutate_budgeted(rng, child, edits);
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn mutate_stays_in_range() {
        let mut rng = ChaCha8Rng::seed_from_u64(2);
        let mut g = vec![0.5f32; 64];
        mutate(&mut rng, &mut g, 8);
        assert!(g.iter().all(|&x| (0.0..=1.0).contains(&x)));
    }
}
