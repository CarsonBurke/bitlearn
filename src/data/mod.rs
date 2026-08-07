//! Corpus loading, codepoint streams, and bit packing.

mod bits;
mod codepoints;
mod load;

pub use bits::{bits_to_bytes_len, bytes_to_bits, pack_bits_to_bytes_roundtrip_check};
pub use codepoints::{cp_to_bits_array, pack_cp_bits, utf8_len_of_cp, CpSlice, CpStream};
pub use load::{load_bytes_from_path, load_corpus, Corpus};
