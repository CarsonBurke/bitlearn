//! Seeded RNG helpers.

use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

/// Deterministic RNG from a root seed and a stream id (individual / generation).
pub fn stream_rng(root: u64, stream: u64) -> ChaCha8Rng {
    let mut seed = [0u8; 32];
    seed[0..8].copy_from_slice(&root.to_le_bytes());
    seed[8..16].copy_from_slice(&stream.to_le_bytes());
    // Mix stream into remaining bytes for separation.
    let mix = root
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(stream.wrapping_mul(0xBF58_476D_1CE4_E5B9));
    seed[16..24].copy_from_slice(&mix.to_le_bytes());
    seed[24..32].copy_from_slice(&mix.rotate_left(17).to_le_bytes());
    ChaCha8Rng::from_seed(seed)
}
