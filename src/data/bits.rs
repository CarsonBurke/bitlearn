//! Legacy UTF-8 bytes ↔ MSB-first bit streams (byte-level; kept for tests).

/// Expand bytes to bits, MSB first. Each bit is 0 or 1 as `u8`.
pub fn bytes_to_bits(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len().saturating_mul(8));
    for &b in bytes {
        for shift in (0..8).rev() {
            out.push((b >> shift) & 1);
        }
    }
    out
}

/// Number of whole bytes represented by a bit count.
pub fn bits_to_bytes_len(n_bits: usize) -> usize {
    n_bits / 8
}

/// Debug helper: pack bits MSB-first back to bytes (length = n_bits/8).
pub fn pack_bits_msb(bits: &[u8]) -> Vec<u8> {
    let n = bits.len() / 8;
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut b = 0u8;
        for s in 0..8 {
            b = (b << 1) | (bits[i * 8 + s] & 1);
        }
        out.push(b);
    }
    out
}

pub fn pack_bits_to_bytes_roundtrip_check(bytes: &[u8]) -> bool {
    let bits = bytes_to_bits(bytes);
    pack_bits_msb(&bits) == bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msb_order() {
        // 0b10110001 → 1,0,1,1,0,0,0,1
        let bits = bytes_to_bits(&[0b1011_0001]);
        assert_eq!(bits, vec![1, 0, 1, 1, 0, 0, 0, 1]);
    }

    #[test]
    fn roundtrip() {
        let bytes = b"Hello, bitlearn!\n";
        assert!(pack_bits_to_bytes_roundtrip_check(bytes));
    }
}
