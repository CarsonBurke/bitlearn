//! Cheap chemistry census for the gen champion.
//!
//! 1. **Static** O(L/4): opcode bins at instruction-aligned bulk cells.
//! 2. **Dynamic** O(probe): execute capped budget on a short stream, count fires + cost.
//!
//! Both together answer "present vs used" without a full life eval.

use serde::{Deserialize, Serialize};

use super::gemm::{block_mac_cost_optimal, exec_block_mac, gemm_waste};
use super::isa::{
    clamp01, decode_addr, decode_bin, decode_ip, decode_opcode, insn_cost, Opcode, INSN_STRIDE,
    NULL_READ,
};
use super::Machine;
use crate::config::{BULK_START, IP_IDX, NUM_OPCODES};

/// Bin that the blank/random cell value 0.5 decodes to (`floor(0.5·16)`).
const BLANK_BIN: usize = NUM_OPCODES / 2;
use crate::data::CpSlice;

/// Named bins 0..7, `lerp` at 9, `halt` at 10, `block_mac` at 15; 8 and 11..14
/// are reserved (decode as NOP).
/// Bin 15 is deliberate — `floor(0.5·16) == 8`, so parking the tile op there made
/// blank tape execute it by default. See `chem/isa.rs`.
const OPCODE_NAMES: [&str; NUM_OPCODES] = [
    "nop",
    "copy",
    "nand",
    "avg",
    "mul",
    "satadd",
    "jmp",
    "lut",
    "blank8",
    "lerp",
    "halt",
    "nlerp",
    "rsvd12",
    "rsvd13",
    "rsvd14",
    "block_mac",
];

/// Tiny probe: enough to see fires, not a full life eval.
pub const CHEM_PROBE_BUDGET: usize = 8192;
pub const CHEM_PROBE_CPS: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChemProfile {
    pub genome_len: usize,
    /// Instruction-aligned bulk cells by opcode bin (static presence).
    pub static_counts: Vec<u64>,
    /// Ops that actually fired under the probe budget (dynamic use).
    pub dynamic_counts: Vec<u64>,
    /// Budget units spent per opcode under the probe.
    pub dynamic_cost: Vec<u64>,
    pub static_non_nop_frac: f64,
    /// Share of instruction-aligned cells sitting in bin 8 — where the blank
    /// value 0.5 decodes. High means unstructured tape, not evolved NOP.
    pub static_blank_frac: f64,
    pub dynamic_block_mac_cost_frac: f64,
    pub block_mac_optimal_fires: u64,
    pub block_mac_suboptimal_fires: u64,
    /// Instructions that fired, were charged, and provably changed no cell
    /// because the destination reference dangled.
    ///
    /// Necessary because `dyn_ops` alone cannot see this failure: a loop of
    /// dangling words burns the whole share and reports maximum activity. See
    /// [`crate::chem::Machine::null_ops`].
    pub null_ops: u64,
    pub opcode_names: Vec<String>,
}

impl ChemProfile {
    pub fn empty(n: usize) -> Self {
        let mut names: Vec<String> = OPCODE_NAMES.iter().map(|s| (*s).to_string()).collect();
        while names.len() < NUM_OPCODES {
            names.push(format!("rsvd{}", names.len()));
        }
        Self {
            genome_len: n,
            static_counts: vec![0; NUM_OPCODES],
            dynamic_counts: vec![0; NUM_OPCODES],
            dynamic_cost: vec![0; NUM_OPCODES],
            static_non_nop_frac: 0.0,
            static_blank_frac: 0.0,
            dynamic_block_mac_cost_frac: 0.0,
            block_mac_optimal_fires: 0,
            block_mac_suboptimal_fires: 0,
            null_ops: 0,
            opcode_names: names,
        }
    }

    /// Compact one-line summary for gen logs (present vs used).
    pub fn summary_line(&self) -> String {
        let dyn_total: u64 = self.dynamic_counts.iter().sum();
        let mut parts = Vec::new();
        for (i, &c) in self.dynamic_counts.iter().enumerate() {
            if c == 0 {
                continue;
            }
            let name = self.opcode_names.get(i).map(|s| s.as_str()).unwrap_or("?");
            parts.push(format!("{name}:{c}"));
        }
        let used = if parts.is_empty() {
            "none".to_string()
        } else {
            parts.join(" ")
        };
        format!(
            "static_non_nop={:.2} blank8={:.2} dyn_ops={} null_ops={} used=[{}] mac_opt/sub={}/{} mac_cost_frac={:.3}",
            self.static_non_nop_frac,
            self.static_blank_frac,
            dyn_total,
            self.null_ops,
            used,
            self.block_mac_optimal_fires,
            self.block_mac_suboptimal_fires,
            self.dynamic_block_mac_cost_frac,
        )
    }
}

pub fn profile_static(genome: &[f32]) -> Vec<u64> {
    let n = genome.len();
    let mut counts = vec![0u64; NUM_OPCODES];
    if n <= BULK_START {
        return counts;
    }
    let mut i = BULK_START;
    while i + INSN_STRIDE <= n {
        // Count by raw bin: `decode_opcode` folds bins 8 and 10..14 onto `Nop`,
        // which would merge ~1% genuine NOP with ~30% blank tape at bin 8.
        counts[decode_bin(genome[i])] += 1;
        i += INSN_STRIDE;
    }
    counts
}

/// Profile champion: static density + dynamic use under a tiny probe budget.
pub fn profile_dynamic(genome: &[f32], stream: &CpSlice<'_>) -> ChemProfile {
    let n = genome.len();
    let mut prof = ChemProfile::empty(n);
    prof.static_counts = profile_static(genome);
    let static_insns: u64 = prof.static_counts.iter().sum();
    // "non-NOP" is about *effect*, so every reserved bin counts as NOP even
    // though it is now tallied separately. Bin 8 gets its own fraction: it is
    // where blank/random 0.5 lands, so it measures how much of the tape is
    // unstructured rather than deliberately inert.
    let effective_nop: u64 = (0..NUM_OPCODES)
        .filter(|&b| Opcode::from_u8(b as u8) == Opcode::Nop)
        .map(|b| prof.static_counts[b])
        .sum();
    prof.static_non_nop_frac = if static_insns == 0 {
        0.0
    } else {
        1.0 - effective_nop as f64 / static_insns as f64
    };
    prof.static_blank_frac = if static_insns == 0 {
        0.0
    } else {
        prof.static_counts[BLANK_BIN] as f64 / static_insns as f64
    };

    if n < INSN_STRIDE || stream.n_cp == 0 {
        return prof;
    }

    let n_cp = stream.n_cp.min(CHEM_PROBE_CPS);
    let probe = CpSlice {
        bits: &stream.bits[..n_cp * crate::config::CP_BITS],
        byte_lens: &stream.byte_lens[..n_cp],
        n_cp,
    };

    let mut m = Machine::from_genome(genome, CHEM_PROBE_BUDGET);
    let opt = block_mac_cost_optimal();
    let mut pos = 0usize;
    while pos < probe.n_cp && m.ops_left > 0 {
        let k_in = m.k_in();
        let k_out = m.k_out();
        let remaining = probe.n_cp - pos;
        let steps = (remaining + k_out - 1) / k_out;
        m.inject_sensor_patch(&probe, pos, k_in);
        let share = super::ops_this_step(0, m.ops_left, steps.max(1));
        run_ops_counting(&mut m, share, &mut prof, opt);
        pos += k_out.min(remaining).max(1);
    }

    let total: u64 = prof.dynamic_cost.iter().sum();
    let mac = *prof
        .dynamic_cost
        .get(Opcode::BlockMac as usize)
        .unwrap_or(&0);
    prof.dynamic_block_mac_cost_frac = if total == 0 {
        0.0
    } else {
        mac as f64 / total as f64
    };
    prof
}

/// Same semantics as `Machine::run_ops` but tallies chemistry.
fn run_ops_counting(m: &mut Machine, ops: usize, prof: &mut ChemProfile, opt_cost: usize) {
    let n = m.n();
    if n < INSN_STRIDE || ops == 0 || m.ops_left == 0 {
        return;
    }
    let mut spent = 0usize;
    let mut hard_ip = decode_ip(m.c[IP_IDX], n);
    while spent < ops && m.ops_left > 0 {
        let ip = hard_ip;
        let opcode = decode_opcode(m.c[ip]);
        let d = decode_addr(m.c[(ip + 1) % n], ip, n);
        let a = decode_addr(m.c[(ip + 2) % n], ip, n);
        let b = decode_addr(m.c[(ip + 3) % n], ip, n);
        // The probe must charge what the machine charges, or it walks a
        // different program than the one being measured.
        let cost = insn_cost(opcode, n, d, a, b);
        if cost > m.ops_left || cost > ops - spent {
            break;
        }
        let bin = decode_bin(m.c[ip]);
        prof.dynamic_counts[bin] += 1;
        prof.dynamic_cost[bin] += cost as u64;
        if let (Opcode::BlockMac, Some(dd), Some(aa), Some(bb)) = (opcode, d, a, b) {
            if gemm_waste(n, aa, bb, dd) <= 1.0001 && cost <= opt_cost {
                prof.block_mac_optimal_fires += 1;
            } else {
                prof.block_mac_suboptimal_fires += 1;
            }
        }

        let ca = a.map_or(NULL_READ, |i| m.c[i]);
        let cb = b.map_or(NULL_READ, |i| m.c[i]);
        let mut wrote_ip = false;
        // Mirrors `Machine::store`: a dangling destination drops the write.
        let store = |m: &mut Machine, v: f32, prof: &mut ChemProfile| match d {
            Some(i) => {
                m.c[i] = v;
                i == IP_IDX
            }
            None => {
                prof.null_ops += 1;
                false
            }
        };
        match opcode {
            Opcode::Nop => {}
            Opcode::Copy => {
                wrote_ip = store(m, ca, prof);
            }
            Opcode::Nand => {
                wrote_ip = store(m, clamp01(1.0 - ca * cb), prof);
            }
            Opcode::Avg => {
                wrote_ip = store(m, clamp01(0.5 * (ca + cb)), prof);
            }
            Opcode::Mul => {
                wrote_ip = store(m, clamp01(ca * cb), prof);
            }
            Opcode::SatAdd => {
                wrote_ip = store(m, clamp01(ca + cb), prof);
            }
            Opcode::Jmp => {
                hard_ip = a.unwrap_or((ip + INSN_STRIDE) % n);
                m.c[IP_IDX] = super::isa::encode_ip(hard_ip);
                spent += cost;
                m.ops_left -= cost;
                m.ops_done += cost;
                continue;
            }
            Opcode::Lut => {
                wrote_ip = store(m, clamp01(ca + cb - 0.5), prof);
            }
            Opcode::Lerp => {
                let cd = d.map_or(NULL_READ, |i| m.c[i]);
                wrote_ip = store(m, clamp01(cd + (ca - cd) * cb), prof);
            }
            Opcode::NLerp => {
                let cd = d.map_or(NULL_READ, |i| m.c[i]);
                wrote_ip = store(m, clamp01(cd + ((1.0 - ca) - cd) * cb), prof);
            }
            Opcode::Halt => {
                // As `Machine::run_ops`, minus the `spent` bookkeeping: this
                // loop returns nothing, so the last increment would be dead.
                m.c[IP_IDX] = super::isa::encode_ip(a.unwrap_or((ip + INSN_STRIDE) % n));
                m.ops_left -= cost;
                m.ops_done += cost;
                break;
            }
            Opcode::BlockMac => match (d, a, b) {
                (Some(dd), Some(aa), Some(bb)) => {
                    wrote_ip = exec_block_mac(&mut m.c, aa, bb, dd);
                }
                _ => prof.null_ops += 1,
            },
        }
        if wrote_ip {
            // Computed jump: resolves in the operand frame of the writing
            // instruction, then canonicalised. Mirrors `Machine::run_ops`.
            hard_ip = decode_addr(m.c[IP_IDX], ip, n).unwrap_or((ip + INSN_STRIDE) % n);
            m.c[IP_IDX] = super::isa::encode_ip(hard_ip);
        } else {
            hard_ip = (ip + INSN_STRIDE) % n;
            m.c[IP_IDX] = super::isa::encode_ip(hard_ip);
        }
        spent += cost;
        m.ops_left -= cost;
        m.ops_done += cost;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chem::isa::{encode_addr_at, encode_opcode};
    use crate::config::{BULK_START, MOTOR_BASE};

    #[test]
    fn static_counts_planted_ops() {
        let n = 1024;
        let mut g = vec![0.0f32; n];
        // Plant COPY then BLOCK_MAC at bulk instruction slots.
        let i0 = BULK_START;
        g[i0] = encode_opcode(Opcode::Copy);
        g[i0 + 1] = encode_addr_at(MOTOR_BASE, i0);
        g[i0 + 2] = encode_addr_at(BULK_START, i0);
        g[i0 + 3] = encode_addr_at(BULK_START, i0);
        let i1 = BULK_START + INSN_STRIDE;
        g[i1] = encode_opcode(Opcode::BlockMac);
        g[i1 + 1] = encode_addr_at(512, i1);
        g[i1 + 2] = encode_addr_at(768, i1);
        g[i1 + 3] = encode_addr_at(256, i1);

        let counts = profile_static(&g);
        assert!(counts[Opcode::Copy as usize] >= 1);
        assert!(counts[Opcode::BlockMac as usize] >= 1);
        assert_eq!(counts.len(), NUM_OPCODES);
    }

    #[test]
    fn dynamic_probe_is_bounded() {
        let n = 512;
        let g = vec![0.0f32; n]; // all NOP
        let bits = vec![0u8; 32 * crate::config::CP_BITS];
        let bl = vec![1u8; 32];
        let stream = CpSlice {
            bits: &bits,
            byte_lens: &bl,
            n_cp: 32,
        };
        let p = profile_dynamic(&g, &stream);
        assert_eq!(p.genome_len, n);
        assert!(p.static_non_nop_frac < 0.01);
        let dyn_total: u64 = p.dynamic_counts.iter().sum();
        assert!(dyn_total <= CHEM_PROBE_BUDGET as u64);
        // serde round-trip
        let j = serde_json::to_string(&p).unwrap();
        let back: ChemProfile = serde_json::from_str(&j).unwrap();
        assert_eq!(back.static_counts, p.static_counts);
    }
}
