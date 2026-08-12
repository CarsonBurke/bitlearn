//! Cheap chemistry census for the gen champion.
//!
//! 1. **Static** O(L/4): opcode bins at instruction-aligned bulk cells.
//! 2. **Dynamic** O(probe): run the real interpreter over a short stream at the
//!    run's per-step share, and read the tallies off [`Machine`]'s census.
//!
//! Both together answer "present vs used" without a full life eval. The dynamic
//! half used to be a hand-duplicated interpreter driven at a probe-derived
//! share of 32 units — below `block_mac_cost_optimal()`, so it could not
//! observe a tile op fire *by construction*. It is now
//! [`Machine::with_census`] driven at the share the caller's run actually
//! grants.

use serde::{Deserialize, Serialize};

use super::isa::{decode_bin, Opcode, INSN_STRIDE};
use super::Machine;
use crate::config::{BULK_START, NUM_OPCODES};

/// Bin that the blank/random cell value 0.5 decodes to (`floor(0.5·16)`).
const BLANK_BIN: usize = NUM_OPCODES / 2;
use crate::data::BitSlice;

/// Named bins 0..7, `lerp` at 9, `halt` at 10, indexed memory at 12/13, and
/// `block_mac` at 15; 8 and 14 are reserved (decode as NOP).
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
    "indexed_load",
    "indexed_store",
    "rsvd14",
    "block_mac",
];

/// Probe window, in bytes: enough steps to see fires, not a full life eval.
pub const CHEM_PROBE_BYTES: usize = 32;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ChemProfile {
    pub genome_len: usize,
    /// Instruction-aligned bulk cells by opcode bin (static presence).
    pub static_counts: Vec<u64>,
    /// Ops that actually fired under the probe (dynamic use).
    pub dynamic_counts: Vec<u64>,
    /// Budget units spent per opcode under the probe — executions at full
    /// price, stalls at their 1-unit charge.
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
    /// Words the probe stalled over — priced above the per-step share, charged
    /// one unit, skipped. A high count means the program keeps reaching for
    /// tile ops it cannot afford at this share. See
    /// [`crate::chem::Machine::stalled_ops`].
    #[serde(default)]
    pub stalled_ops: u64,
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
            stalled_ops: 0,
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
            "static_non_nop={:.2} blank8={:.2} dyn_ops={} null_ops={} stalls={} used=[{}] mac_opt/sub={}/{} mac_cost_frac={:.3}",
            self.static_non_nop_frac,
            self.static_blank_frac,
            dyn_total,
            self.null_ops,
            self.stalled_ops,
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

/// Profile champion: static density + dynamic use over a short probe.
///
/// `share` is the per-step budget-unit allowance, and it must be the one the
/// caller's run actually grants ([`super::ops_per_step`] on the *training*
/// window) — the census exists to observe what the champion does under the
/// budget it evolved under. A share below `block_mac_cost_optimal()` cannot
/// witness a tile op fire at all, which is exactly the blindness the old
/// probe-derived share of 32 had.
///
/// The probe budget is `share` per step over [`CHEM_PROBE_BYTES`], so the
/// per-step offer — the thing stall/fire semantics key on — matches the run
/// exactly; only the window is shorter.
pub fn profile_dynamic(genome: &[f32], stream: &BitSlice<'_>, share: usize) -> ChemProfile {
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

    if n < INSN_STRIDE || stream.is_empty() || share == 0 {
        return prof;
    }

    let probe = stream.sub(0, CHEM_PROBE_BYTES);
    let n_bits = probe.n_bits();

    // At most one step per stream bit, so this tank never binds before the
    // window ends — the per-step offer is `share`, exactly as in eval.
    let budget = share.saturating_mul(n_bits);
    let mut m = Machine::from_genome(genome, budget).with_census();
    let mut pos = 0usize;
    while pos < n_bits && m.ops_left > 0 {
        let s_bits = m.sensor_bits();
        let m_bits = m.emit_bits();
        let remaining = n_bits - pos;
        m.inject_sensor_bits(&probe, pos, s_bits);
        m.run_ops(share.min(m.ops_left));
        pos += m_bits.min(remaining);
    }

    let census = m.census.take().expect("census was enabled above");
    prof.dynamic_counts = census.fires.to_vec();
    prof.dynamic_cost = census.cost.to_vec();
    prof.block_mac_optimal_fires = census.mac_optimal_fires;
    prof.block_mac_suboptimal_fires = census.mac_suboptimal_fires;
    prof.stalled_ops = census.stalls.iter().sum();
    prof.null_ops = m.null_ops as u64;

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

#[cfg(test)]
mod tests {
    use super::super::gemm::block_mac_cost_optimal;
    use super::*;
    use crate::chem::isa::{encode_addr_at, encode_opcode};
    use crate::config::{BULK_START, IP_IDX, MOTOR_BASE};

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
    fn dynamic_probe_is_bounded_by_the_share() {
        let n = 512;
        let g = vec![0.0f32; n]; // all NOP
        let bytes = [0u8; 32];
        let stream = BitSlice { bytes: &bytes };
        let share = 128;
        let p = profile_dynamic(&g, &stream, share);
        assert_eq!(p.genome_len, n);
        assert!(p.static_non_nop_frac < 0.01);
        let dyn_total: u64 = p.dynamic_cost.iter().sum();
        assert!(dyn_total <= (share * stream.n_bits()) as u64);
        // serde round-trip
        let j = serde_json::to_string(&p).unwrap();
        let back: ChemProfile = serde_json::from_str(&j).unwrap();
        assert_eq!(back.static_counts, p.static_counts);
        assert_eq!(back.stalled_ops, p.stalled_ops);
    }

    /// The regression the census rework exists for: at the shipping share of
    /// 128 an optimally placed tile op **fires and is seen firing**. The old
    /// probe derived a share of 32 from its own budget — below the optimal
    /// cost of 64 — so a MAC could never fire under it and the census reported
    /// every program as MAC-free.
    #[test]
    fn the_census_sees_a_tile_op_fire_at_the_real_share() {
        let n = 1024;
        let mut g = vec![encode_opcode(Opcode::Nop); n];
        g[IP_IDX] = crate::chem::isa::encode_ip(BULK_START);
        let i0 = BULK_START;
        g[i0] = encode_opcode(Opcode::BlockMac);
        g[i0 + 1] = encode_addr_at(256, i0);
        g[i0 + 2] = encode_addr_at(512, i0);
        g[i0 + 3] = encode_addr_at(768, i0);
        let bytes = [0u8; 32];
        let stream = BitSlice { bytes: &bytes };

        let seen = profile_dynamic(&g, &stream, 128);
        assert!(
            seen.dynamic_counts[Opcode::BlockMac as usize] >= 1,
            "a cost-{} fire is invisible at share 128: {}",
            block_mac_cost_optimal(),
            seen.summary_line()
        );
        assert!(seen.block_mac_optimal_fires >= 1);
        assert_eq!(seen.stalled_ops, 0);

        // And at a share below the optimal cost the same word reads as a
        // stall, not as silence.
        let starved = profile_dynamic(&g, &stream, block_mac_cost_optimal() - 1);
        assert_eq!(starved.dynamic_counts[Opcode::BlockMac as usize], 0);
        assert!(starved.stalled_ops >= 1);
    }
}
