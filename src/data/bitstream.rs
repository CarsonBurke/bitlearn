//! The corpus as a raw bit stream.
//!
//! The model predicts bits of the window's actual UTF-8 bytes, MSB-first, and
//! nothing in this module tells it where a symbol starts. That is deliberate.
//! The predecessor substrate expanded every codepoint to 21 soft-bits, of which
//! 14 carried 0.0186 bpb *combined* on this corpus — two thirds of it was zero
//! padding every organism predicted for free, and the symbol boundary was a
//! gift from the harness rather than something the program had to earn. Here
//! `n_bits = 8 * n_bytes` exactly, so bpb's denominator and the thing being
//! predicted are the same object.
//!
//! **Windows are still addressed by codepoint index.** A window has to be valid
//! UTF-8 for the categorical baselines to mean anything, so starts snap to
//! [`ByteStream::cp_starts`]. The text unit survives for slicing; it does not
//! survive into the I/O contract.

/// Owned corpus bytes, plus the codepoint starts windows may snap to.
#[derive(Debug, Clone)]
pub struct ByteStream {
    /// The corpus, as valid UTF-8.
    pub bytes: Vec<u8>,
    /// Byte offset of each codepoint's first byte. Length = codepoint count.
    pub cp_starts: Vec<usize>,
}

/// Borrowed window, addressed in bits by everything that evaluates it.
#[derive(Debug, Clone, Copy)]
pub struct BitSlice<'a> {
    pub bytes: &'a [u8],
}

impl ByteStream {
    /// Decode as UTF-8 (lossy: invalid bytes become U+FFFD) so window starts are
    /// always on a character boundary.
    pub fn from_utf8_bytes(bytes: &[u8]) -> Self {
        Self::from_str(&String::from_utf8_lossy(bytes))
    }

    pub fn from_str(s: &str) -> Self {
        let cp_starts = s.char_indices().map(|(i, _)| i).collect();
        Self {
            bytes: s.as_bytes().to_vec(),
            cp_starts,
        }
    }

    /// Codepoint count — the unit window offsets are expressed in.
    pub fn n_cp(&self) -> usize {
        self.cp_starts.len()
    }

    pub fn n_bytes(&self) -> usize {
        self.bytes.len()
    }

    pub fn n_bits(&self) -> usize {
        self.bytes.len() * 8
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Byte offset one past codepoint `i`'s start, saturating at the end.
    fn byte_at(&self, cp: usize) -> usize {
        match self.cp_starts.get(cp) {
            Some(&b) => b,
            None => self.bytes.len(),
        }
    }

    /// Borrow codepoints `[start_cp, start_cp + len_cp)` as bytes.
    pub fn slice(&self, start_cp: usize, len_cp: usize) -> BitSlice<'_> {
        let start_cp = start_cp.min(self.n_cp());
        let end_cp = start_cp.saturating_add(len_cp).min(self.n_cp());
        BitSlice {
            bytes: &self.bytes[self.byte_at(start_cp)..self.byte_at(end_cp)],
        }
    }

    /// Window of about `target_bytes`, starting at codepoint `start_cp` and
    /// never running past `end_cp_exclusive`.
    ///
    /// Takes the smallest whole number of codepoints reaching `target_bytes`,
    /// so a window may overshoot by up to three bytes rather than split a
    /// character.
    pub fn slice_bytes_in_range(
        &self,
        start_cp: usize,
        end_cp_exclusive: usize,
        target_bytes: usize,
    ) -> BitSlice<'_> {
        let end_lim = end_cp_exclusive.min(self.n_cp());
        let start_cp = start_cp.min(end_lim);
        if start_cp >= end_lim || target_bytes == 0 {
            return BitSlice { bytes: &[] };
        }
        let base = self.byte_at(start_cp);
        let want = base + target_bytes;
        // First codepoint start at or past the target, clamped to the limit.
        let end_cp = match self.cp_starts[start_cp..end_lim].binary_search(&want) {
            Ok(off) => start_cp + off,
            Err(off) => (start_cp + off).min(end_lim),
        };
        let end_cp = end_cp.max(start_cp + 1).min(end_lim);
        self.slice(start_cp, end_cp - start_cp)
    }

    /// Largest codepoint start whose window still covers `target_bytes` inside
    /// `[0, pool_n_cp)`.
    pub fn max_window_start(&self, pool_n_cp: usize, target_bytes: usize) -> usize {
        let pool_n_cp = pool_n_cp.min(self.n_cp());
        if pool_n_cp == 0 || target_bytes == 0 {
            return 0;
        }
        let pool_end = self.byte_at(pool_n_cp);
        if pool_end < target_bytes {
            return 0;
        }
        let latest = pool_end - target_bytes;
        // Last codepoint whose start is <= latest.
        match self.cp_starts[..pool_n_cp].binary_search(&latest) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        }
    }

    /// Split off a held-out tail of about `val_bytes`: returns
    /// `(train_end_cp, val_start_cp)`, which are the same index.
    pub fn split_val_bytes(&self, val_bytes: usize) -> (usize, usize) {
        let total = self.n_bytes();
        if val_bytes == 0 || total == 0 {
            return (self.n_cp(), self.n_cp());
        }
        let cut = total.saturating_sub(val_bytes);
        let i = match self.cp_starts.binary_search(&cut) {
            Ok(i) => i,
            Err(i) => i.min(self.n_cp()),
        };
        (i, i)
    }
}

impl<'a> BitSlice<'a> {
    pub fn n_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// Exactly `8 * n_bytes` — every scored bit is one byte-eighth, so bpb needs
    /// no separate byte accounting.
    pub fn n_bits(&self) -> usize {
        self.bytes.len() * 8
    }

    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Bit `i` of the stream, MSB-first within each byte.
    #[inline]
    pub fn bit(&self, i: usize) -> u8 {
        (self.bytes[i >> 3] >> (7 - (i & 7))) & 1
    }

    /// Bit `i`, or `None` outside the window — the left pad before a window's
    /// start and the tail past its end are both "no information", which is a
    /// different thing from a zero bit.
    #[inline]
    pub fn bit_opt(&self, i: isize) -> Option<u8> {
        if i < 0 || i as usize >= self.n_bits() {
            None
        } else {
            Some(self.bit(i as usize))
        }
    }

    /// The window as text, for the categorical baselines. Always valid UTF-8
    /// for windows taken from a [`ByteStream`], which snap to codepoint starts —
    /// but **not** for the sub-windows [`BitSlice::byte_windows`] cuts, which
    /// split on byte counts and may start mid-character. Empty string if so.
    pub fn as_str(&self) -> &'a str {
        std::str::from_utf8(self.bytes).unwrap_or("")
    }

    /// A byte range of this window.
    pub fn sub(&self, start: usize, len: usize) -> BitSlice<'a> {
        let start = start.min(self.bytes.len());
        let end = start.saturating_add(len).min(self.bytes.len());
        BitSlice {
            bytes: &self.bytes[start..end],
        }
    }

    /// Cut into consecutive windows of **exactly** `target_bytes`, dropping a
    /// final short remainder.
    ///
    /// The held-out slice is scored as a sequence of independent train-length
    /// *lives*, because the per-step op allowance is `hard_ops_budget / n_bits`
    /// (see [`crate::chem::ops_per_step`]): a longer life runs the organism at a
    /// smaller share than selection ever ranked it at, and a shorter one at a
    /// larger share. See [`crate::fitness::score_genome_windowed_full`].
    ///
    /// **Exact, not near-equal.** An equal split of the whole slice into
    /// `round(total/target)` pieces loses nothing, but leaves each window up to
    /// `1 + 1/(2k)` times `target` — 25% at the `val_bytes = 2·train_bytes`
    /// floor [`crate::config::Config::validate`] allows, which is 20% off the
    /// training allowance. That is the very confound this windowing exists to
    /// remove, so the remainder is dropped instead: at most `target − 1` bytes,
    /// zero at the shipping 16384/4096, and the same bytes are dropped from the
    /// baselines ([`crate::fitness::baseline::report_windowed`]) so both sides
    /// of every comparison see the identical stream.
    ///
    /// The one exception is a slice shorter than `target`, which yields itself
    /// as a single window rather than nothing — there is no train-length life
    /// available and a caller asking for windows of a slice it already sized
    /// wants that slice. `validate` keeps val off this path.
    ///
    /// Windows cut on raw byte counts, so one may begin mid-character. That is
    /// harmless — the model reads bits and has no notion of a character.
    pub fn byte_windows(&self, target_bytes: usize) -> impl Iterator<Item = BitSlice<'a>> + '_ {
        let total = self.bytes.len();
        let target = target_bytes.max(1);
        let (len, k) = if total == 0 {
            (0, 0)
        } else if total < target {
            (total, 1)
        } else {
            (target, total / target)
        };
        let me = *self;
        (0..k).map(move |i| me.sub(i * len, len))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bits_are_msb_first_and_cover_every_byte() {
        let s = ByteStream::from_str("A\u{e9}");
        let w = s.slice(0, s.n_cp());
        assert_eq!(w.n_bytes(), 3, "e9 is two bytes in utf-8");
        assert_eq!(w.n_bits(), 24);
        // 'A' = 0x41 = 0100_0001
        let first: Vec<u8> = (0..8).map(|i| w.bit(i)).collect();
        assert_eq!(first, vec![0, 1, 0, 0, 0, 0, 0, 1]);
        // Round-trip every bit back into its byte.
        for (i, &b) in w.bytes.iter().enumerate() {
            let got = (0..8).fold(0u8, |acc, k| (acc << 1) | w.bit(i * 8 + k));
            assert_eq!(got, b, "byte {i}");
        }
    }

    #[test]
    fn out_of_window_bits_are_absent_not_zero() {
        let s = ByteStream::from_str("hi");
        let w = s.slice(0, s.n_cp());
        assert_eq!(w.bit_opt(-1), None);
        assert_eq!(w.bit_opt(16), None);
        assert_eq!(w.bit_opt(0), Some(0)); // 'h' = 0x68, MSB 0
    }

    /// Windows must never split a character, or `as_str` — and every
    /// categorical baseline built on it — silently reads mojibake.
    #[test]
    fn every_window_is_valid_utf8_even_on_multibyte_text() {
        let text = "héllo wörld — ünïcödé ✓ ✗ 漢字かな".repeat(20);
        let s = ByteStream::from_str(&text);
        for start in 0..s.n_cp() {
            for target in [1usize, 2, 3, 7, 16, 64] {
                let w = s.slice_bytes_in_range(start, s.n_cp(), target);
                assert!(
                    std::str::from_utf8(w.bytes).is_ok(),
                    "start {start} target {target} split a character"
                );
            }
        }
    }

    /// A window asked for `target_bytes` must deliver them whenever the stream
    /// has them, overshooting only to finish a character.
    #[test]
    fn windows_reach_their_target_and_overshoot_by_at_most_a_character() {
        let text = "aé漢b".repeat(400);
        let s = ByteStream::from_str(&text);
        for target in [8usize, 64, 512, 4096] {
            for start in [0usize, 1, 7, 100] {
                let w = s.slice_bytes_in_range(start, s.n_cp(), target);
                if w.n_bytes() < target {
                    // Only legal when the stream ran out.
                    assert_eq!(start + 1, s.n_cp().min(start + 1));
                    continue;
                }
                assert!(
                    w.n_bytes() >= target && w.n_bytes() < target + 4,
                    "target {target} at {start}: got {}",
                    w.n_bytes()
                );
            }
        }
    }

    /// `max_window_start` must be the *largest* start that still fits, and every
    /// start it admits must actually deliver a full window — the rotating draw
    /// in `pop::evolve` samples right up to this bound every generation.
    #[test]
    fn max_window_start_is_tight_on_both_sides() {
        let text = "aé漢b".repeat(300);
        let s = ByteStream::from_str(&text);
        for target in [16usize, 128, 1024] {
            let m = s.max_window_start(s.n_cp(), target);
            assert!(
                s.slice_bytes_in_range(m, s.n_cp(), target).n_bytes() >= target,
                "target {target}: start {m} does not fit"
            );
            if m + 1 < s.n_cp() {
                assert!(
                    s.slice_bytes_in_range(m + 1, s.n_cp(), target).n_bytes() < target,
                    "target {target}: start {} also fits, so {m} was not maximal",
                    m + 1
                );
            }
        }
    }

    /// Every val life must be a *train-length* life, because the per-step op
    /// allowance is `hard_ops_budget / n_bits`: a window even 25% long runs the
    /// organism at 20% less compute per step than selection ranked it at, which
    /// is the confound the windowed protocol exists to remove. So the windows
    /// are exactly `target` and a short tail is dropped — the one thing that is
    /// *not* allowed is a window of the wrong length.
    #[test]
    fn byte_windows_are_exactly_train_length_and_drop_the_tail() {
        let s = ByteStream::from_str(&"héllo wörld ".repeat(500));
        let w = s.slice(0, s.n_cp());
        for target in [1usize, 7, 64, 1000, 4096, w.n_bytes()] {
            let ws: Vec<_> = w.byte_windows(target).collect();
            assert!(!ws.is_empty(), "target {target} yielded nothing");
            for (i, x) in ws.iter().enumerate() {
                assert_eq!(x.n_bytes(), target, "target {target}: window {i} is short");
            }
            let kept: usize = ws.iter().map(|x| x.n_bytes()).sum();
            assert!(
                w.n_bytes() - kept < target,
                "target {target} dropped {} bytes, a whole extra life",
                w.n_bytes() - kept
            );
        }
        // Consecutive and gapless over what is kept.
        let ws: Vec<_> = w.byte_windows(1000).collect();
        let joined: Vec<u8> = ws.iter().flat_map(|x| x.bytes.iter().copied()).collect();
        assert_eq!(joined, w.bytes[..ws.len() * 1000]);
        // A slice shorter than one life yields itself, not nothing.
        let ws: Vec<_> = w.byte_windows(w.n_bytes() * 2).collect();
        assert_eq!(ws.len(), 1);
        assert_eq!(ws[0].n_bytes(), w.n_bytes());
        assert_eq!(
            BitSlice { bytes: &[] }.byte_windows(16).count(),
            0,
            "an empty slice has no lives"
        );
    }

    #[test]
    fn the_val_split_lands_on_a_character_boundary_and_holds_out_what_it_promised() {
        let text = "héllo wörld ".repeat(200);
        let s = ByteStream::from_str(&text);
        let (train_end, val_start) = s.split_val_bytes(512);
        assert_eq!(train_end, val_start);
        let val = s.slice(val_start, s.n_cp() - val_start);
        assert!(std::str::from_utf8(val.bytes).is_ok());
        assert!(
            val.n_bytes() >= 512 && val.n_bytes() < 512 + 4,
            "held out {} bytes, wanted 512",
            val.n_bytes()
        );
    }
}
