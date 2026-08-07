//! Instruction decode — fixed, not evolved.

use crate::config::NUM_OPCODES;

/// Soft-bits per instruction word.
pub const INSN_STRIDE: usize = crate::config::INSN_STRIDE;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    Nop = 0,
    Copy = 1,
    Nand = 2,
    Avg = 3,
    Mul = 4,
    SatAdd = 5,
    Jmp = 6,
    Lut = 7,
}

impl Opcode {
    /// `v` must already be in `0..NUM_OPCODES` (caller clamps).
    #[inline]
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Nop,
            1 => Self::Copy,
            2 => Self::Nand,
            3 => Self::Avg,
            4 => Self::Mul,
            5 => Self::SatAdd,
            6 => Self::Jmp,
            _ => Self::Lut,
        }
    }
}

#[inline]
pub fn clamp01(x: f32) -> f32 {
    x.clamp(0.0, 1.0)
}

/// Decode opcode from a soft cell in [0,1].
#[inline]
pub fn decode_opcode(cell: f32) -> Opcode {
    let c = clamp01(cell);
    let code = ((c * NUM_OPCODES as f32).floor() as u8).min((NUM_OPCODES as u8) - 1);
    Opcode::from_u8(code)
}

/// Decode an address in `0..n` from a soft cell.
#[inline]
pub fn decode_addr(cell: f32, n: usize) -> usize {
    debug_assert!(n > 0);
    let c = clamp01(cell);
    let a = (c * n as f32).floor() as usize;
    a.min(n.saturating_sub(1))
}

/// Decode IP from soft cell.
#[inline]
pub fn decode_ip(cell: f32, n: usize) -> usize {
    decode_addr(cell, n)
}

/// Encode an address index into a soft cell representative (center of bin).
#[inline]
pub fn encode_addr(idx: usize, n: usize) -> f32 {
    if n <= 1 {
        return 0.0;
    }
    let i = idx.min(n - 1);
    (i as f32 + 0.5) / n as f32
}

/// Encode opcode into a soft cell (bin center).
#[inline]
pub fn encode_opcode(op: Opcode) -> f32 {
    let code = op as u8 as f32;
    (code + 0.5) / NUM_OPCODES as f32
}
