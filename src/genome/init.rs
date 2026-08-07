//! Population initialization — seed organisms + random soup.

use rand::Rng;

use crate::genome::seeds;

/// Initialize `pop` genomes of length `n`.
///
/// See [`seeds::init_population`] for the mixture policy.
pub fn init_population<R: Rng + ?Sized>(
    rng: &mut R,
    pop: usize,
    n: usize,
    seed_frac: f64,
    mut_sites: usize,
) -> Vec<Vec<f32>> {
    seeds::init_population(rng, pop, n, seed_frac, mut_sites)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::SeedableRng;
    use rand_chacha::ChaCha8Rng;

    #[test]
    fn inits_correct_shape() {
        let mut rng = ChaCha8Rng::seed_from_u64(0);
        let pop = init_population(&mut rng, 32, 512, 0.5, 4);
        assert_eq!(pop.len(), 32);
        assert!(pop.iter().all(|g| g.len() == 512));
        assert!(pop
            .iter()
            .all(|g| g.iter().all(|&x| (0.0..=1.0).contains(&x))));
    }
}
