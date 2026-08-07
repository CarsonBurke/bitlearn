//! Unicode codepoint streams: UTF-8 → scalars with soft-bit packing.
//!
//! Each codepoint is represented as [`CP_BITS`] MSB-first bits of its scalar
//! value (0 ..= 0x10FFFF). Patches are codepoint-aligned; mid-character
//! splits never occur. Fitness bpb still normalizes NLL by UTF-8 **bytes**.

use crate::config::CP_BITS;

/// Owned codepoint stream with pre-expanded soft-bit packing.
#[derive(Debug, Clone)]
pub struct CpStream {
    /// Unicode scalar values.
    pub cps: Vec<u32>,
    /// UTF-8 byte length of each codepoint (1..=4).
    pub byte_lens: Vec<u8>,
    /// Flattened MSB-first bits: `cps.len() * CP_BITS`.
    pub bits: Vec<u8>,
    /// Cumulative UTF-8 bytes: `prefix_bytes[i] = sum(byte_lens[0..i])`.
    /// Length = n_cp + 1; prefix_bytes[n_cp] = total bytes.
    pub prefix_bytes: Vec<usize>,
}

/// Borrowed window into a [`CpStream`] for evaluation.
#[derive(Debug, Clone, Copy)]
pub struct CpSlice<'a> {
    pub bits: &'a [u8],
    pub byte_lens: &'a [u8],
    pub n_cp: usize,
}

impl CpStream {
    /// Decode UTF-8 bytes into a codepoint stream (lossy: bad bytes → U+FFFD).
    pub fn from_utf8_bytes(bytes: &[u8]) -> Self {
        let s = String::from_utf8_lossy(bytes);
        Self::from_str(&s)
    }

    pub fn from_str(s: &str) -> Self {
        let mut cps = Vec::with_capacity(s.len());
        let mut byte_lens = Vec::with_capacity(s.len());
        for ch in s.chars() {
            let cp = ch as u32;
            cps.push(cp);
            byte_lens.push(ch.len_utf8() as u8);
        }
        Self::from_cps(cps, byte_lens)
    }

    pub fn from_cps(cps: Vec<u32>, byte_lens: Vec<u8>) -> Self {
        assert_eq!(cps.len(), byte_lens.len());
        let n = cps.len();
        let mut bits = Vec::with_capacity(n.saturating_mul(CP_BITS));
        for &cp in &cps {
            pack_cp_bits(cp, &mut bits);
        }
        let mut prefix_bytes = Vec::with_capacity(n + 1);
        prefix_bytes.push(0);
        let mut acc = 0usize;
        for &bl in &byte_lens {
            acc += bl as usize;
            prefix_bytes.push(acc);
        }
        Self {
            cps,
            byte_lens,
            bits,
            prefix_bytes,
        }
    }

    pub fn n_cp(&self) -> usize {
        self.cps.len()
    }

    pub fn n_bytes(&self) -> usize {
        *self.prefix_bytes.last().unwrap_or(&0)
    }

    pub fn n_bits(&self) -> usize {
        self.bits.len()
    }

    /// Borrow codepoints `[start, start+len)`.
    pub fn slice(&self, start: usize, len: usize) -> CpSlice<'_> {
        let start = start.min(self.n_cp());
        let end = (start + len).min(self.n_cp());
        let n_cp = end - start;
        CpSlice {
            bits: &self.bits[start * CP_BITS..end * CP_BITS],
            byte_lens: &self.byte_lens[start..end],
            n_cp,
        }
    }

    /// Slice covering approximately `target_bytes` of UTF-8 starting at
    /// codepoint `start_cp` (clamped). Returns the slice and actual n_cp.
    pub fn slice_bytes_from(&self, start_cp: usize, target_bytes: usize) -> CpSlice<'_> {
        self.slice_bytes_in_range(start_cp, self.n_cp(), target_bytes)
    }

    /// Like [`slice_bytes_from`] but never extends past `end_cp_exclusive`.
    pub fn slice_bytes_in_range(
        &self,
        start_cp: usize,
        end_cp_exclusive: usize,
        target_bytes: usize,
    ) -> CpSlice<'_> {
        let end_lim = end_cp_exclusive.min(self.n_cp());
        let start_cp = start_cp.min(end_lim);
        if start_cp >= end_lim || target_bytes == 0 {
            return CpSlice {
                bits: &[],
                byte_lens: &[],
                n_cp: 0,
            };
        }
        let base = self.prefix_bytes[start_cp];
        let mut end = start_cp;
        while end < end_lim && self.prefix_bytes[end + 1] - base < target_bytes {
            end += 1;
        }
        if end < end_lim && self.prefix_bytes[end] - base < target_bytes {
            end += 1;
        }
        if end == start_cp && end < end_lim {
            end = start_cp + 1;
        }
        self.slice(start_cp, end - start_cp)
    }

    /// Max codepoint start so a window of at least `target_bytes` still fits in
    /// `[0, pool_n_cp)`. Binary-searches under variable UTF-8 widths.
    pub fn max_window_start(&self, pool_n_cp: usize, target_bytes: usize) -> usize {
        let pool_n_cp = pool_n_cp.min(self.n_cp());
        if pool_n_cp == 0 || target_bytes == 0 {
            return 0;
        }
        // Feasible if slice from start covers ≥ target_bytes (or hits pool end
        // with as much as possible — require full target when pool is large enough).
        let pool_bytes = self.prefix_bytes[pool_n_cp] - self.prefix_bytes[0];
        if pool_bytes < target_bytes {
            return 0;
        }
        let mut lo = 0usize;
        let mut hi = pool_n_cp; // exclusive upper: max feasible start is hi-1
        while lo + 1 < hi {
            let mid = (lo + hi) / 2;
            let w = self.slice_bytes_in_range(mid, pool_n_cp, target_bytes);
            if w.n_bytes() >= target_bytes {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        lo
    }

    /// Find val region with at least `val_bytes` UTF-8 bytes in the tail.
    /// Returns `(val_start_cp, val_start_cp)` where pool = `[0, val_start)`.
    ///
    /// Chooses the **largest** `val_start` such that tail bytes ≥ `val_bytes`
    /// (so pool is maximised while val still meets the size target).
    pub fn split_val_bytes(&self, val_bytes: usize) -> (usize, usize) {
        let total = self.n_bytes();
        if val_bytes == 0 || total <= val_bytes {
            // Degenerate: empty pool or whole stream is val.
            return (0, 0);
        }
        // Last index i with prefix[i] <= total - val_bytes ⇒ tail ≥ val_bytes.
        let max_pool_bytes = total - val_bytes;
        let mut val_start = 0;
        for i in 0..=self.n_cp() {
            if self.prefix_bytes[i] <= max_pool_bytes {
                val_start = i;
            } else {
                break;
            }
        }
        (val_start, val_start)
    }
}

impl<'a> CpSlice<'a> {
    pub fn is_empty(&self) -> bool {
        self.n_cp == 0
    }

    pub fn n_bits(&self) -> usize {
        self.n_cp * CP_BITS
    }

    pub fn n_bytes(&self) -> usize {
        self.byte_lens.iter().map(|&b| b as usize).sum()
    }

    /// Soft-bit plane for codepoint `i` (0..n_cp).
    #[inline]
    pub fn cp_bits(&self, i: usize) -> &'a [u8] {
        let off = i * CP_BITS;
        &self.bits[off..off + CP_BITS]
    }
}

/// Pack a Unicode scalar into `CP_BITS` MSB-first bits (appended to `out`).
#[inline]
pub fn pack_cp_bits(cp: u32, out: &mut Vec<u8>) {
    // Mask to 21 bits; values above 0x10FFFF shouldn't appear from char.
    let v = cp & 0x001F_FFFF;
    for shift in (0..CP_BITS).rev() {
        out.push(((v >> shift) & 1) as u8);
    }
}

/// Pack into a fixed array.
#[inline]
pub fn cp_to_bits_array(cp: u32) -> [u8; CP_BITS] {
    let v = cp & 0x001F_FFFF;
    let mut a = [0u8; CP_BITS];
    for (i, slot) in a.iter_mut().enumerate() {
        let shift = CP_BITS - 1 - i;
        *slot = ((v >> shift) & 1) as u8;
    }
    a
}

/// UTF-8 byte length of a scalar (1..=4); 3 for replacement if invalid.
#[inline]
pub fn utf8_len_of_cp(cp: u32) -> u8 {
    match cp {
        0x0000..=0x007F => 1,
        0x0080..=0x07FF => 2,
        0x0800..=0xFFFF => 3,
        0x10000..=0x10FFFF => 4,
        _ => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ascii_one_byte() {
        let s = CpStream::from_str("ab");
        assert_eq!(s.n_cp(), 2);
        assert_eq!(s.n_bytes(), 2);
        assert_eq!(s.byte_lens, vec![1, 1]);
        assert_eq!(s.bits.len(), 2 * CP_BITS);
        // 'a' = 0x61 → low 7 bits ...0110_0001
        let bits_a = s.cp_bits_owned(0);
        // Last 7 of 21 should be 1100001 for 'a'
        assert_eq!(&bits_a[CP_BITS - 7..], &[1, 1, 0, 0, 0, 0, 1]);
    }

    impl CpStream {
        fn cp_bits_owned(&self, i: usize) -> Vec<u8> {
            self.slice(i, 1).cp_bits(0).to_vec()
        }
    }

    #[test]
    fn emoji_four_bytes() {
        let s = CpStream::from_str("a😀");
        assert_eq!(s.n_cp(), 2);
        assert_eq!(s.byte_lens, vec![1, 4]);
        assert_eq!(s.n_bytes(), 5);
    }

    #[test]
    fn slice_bytes() {
        let s = CpStream::from_str("abcdefghij");
        let w = s.slice_bytes_from(2, 4); // "cdef" ≈ 4 bytes
        assert_eq!(w.n_cp, 4);
        assert_eq!(w.n_bytes(), 4);
    }

    #[test]
    fn pack_roundtrip_shape() {
        let a = cp_to_bits_array(0x1F600); // 😀
        assert_eq!(a.len(), CP_BITS);
        assert!(a.iter().any(|&b| b == 1));
    }
}
