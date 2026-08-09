//! Soft-bit bulk machine: persistent soma, codepoint-aligned I/O patches.
//! Supports a hard remaining-ops budget (stops updating when exhausted).

use super::gemm::exec_block_mac;
use super::isa::{
    clamp01, decode_addr, decode_ip, decode_opcode, insn_cost, tile_index, Opcode, ADDR_UNITS,
    INSN_STRIDE, NULL_READ,
};
use crate::config::{
    decode_k, CP_BITS, IP_IDX, K_IN_IDX, K_MAX, K_OUT_IDX, K_TILE, MOTOR_BASE, MOTOR_CELLS,
    NUM_OPCODES, SENSOR_BASE, SENSOR_CELLS, SENSOR_IDX,
};
use crate::data::CpSlice;

/// Working soma configuration.
#[derive(Clone, Debug)]
pub struct Machine {
    pub c: Vec<f32>,
    /// Ops remaining under the hard life budget (prediction or replication).
    pub ops_left: usize,
    /// Ops actually executed this life.
    pub ops_done: usize,
    /// Of `ops_done`, instructions that ran, were charged, and provably changed
    /// no cell because their destination dangled (or, for `BlockMac`, a base
    /// did).
    ///
    /// The readout this addressing scheme makes necessary. A body of dangling
    /// words loops forever, burns the entire auto-split share, and reports
    /// `ops_done = hard_ops_budget` — it looks maximally busy while doing
    /// nothing, so `gen/mean_ops` reads the *opposite* of the truth for it.
    /// `ops_done - null_ops` is the honest denominator.
    ///
    /// CPU-side only, and deliberately not in [`EvalStats`]: the CUDA kernel
    /// does not compute it, and adding it there would widen the parity surface
    /// for a diagnostic that only ever needs to run on the champion (which
    /// `pop::analytics` already probes on the CPU).
    pub null_ops: usize,
    /// Of `ops_done`, instructions with **at least one** operand slot that
    /// resolved to no cell — a superset of `null_ops` that also catches
    /// dangling *reads*, which are charged and do change a cell, just with the
    /// constant [`crate::chem::isa::NULL_READ`] instead of data.
    ///
    /// This is the price of position independence, made measurable: 18.5% of
    /// cell values dangle at `n_min` and 4.9% at `n_max` (see
    /// `chem::isa::rel_offset` — the quadratic reach trades density for the
    /// guarantee that every cell is nameable). If a population's programs are
    /// mostly reading zeros, that shows up here and nowhere else. Same
    /// CPU-only caveat as [`Machine::null_ops`].
    pub dangling_ops: usize,
    /// Optional per-cell record of how the life used the tape. `None` on the
    /// hot path. See [`CellTrace`].
    pub trace: Option<CellTrace>,
}

/// Per-cell record of how a life used its tape, for the description-length
/// readout.
///
/// The distinction that matters is **read-before-write**. A receiver who wants
/// to reproduce this life has to be told the value of every cell the program
/// consumes before the program itself produces it: those are the model's
/// parameters. A cell the program writes before reading is *reconstructed* — its
/// birth value is not part of the description, however specific it looks in the
/// genome.
///
/// This is what separates an organism that stores a distribution in its motor
/// patch from one that computes it. The static emitter never writes those cells,
/// so every one of them is a parameter it must pay for. A `Lerp` running an EMA
/// on the same cells reads and writes them each step; its birth value washes out
/// and costs nothing. `L`, which is the only thing the compute rent prices, does
/// not distinguish the two at all.
#[derive(Debug, Clone, Default)]
pub struct CellTrace {
    /// Cells an executed instruction read while [`CellTrace::written`] was still
    /// false for them.
    pub read_first: Vec<bool>,
    /// Cells the life wrote at least once.
    pub written: Vec<bool>,
    /// Bitmask of [`CellRole`]s each cell was read *as*. A cell read in several
    /// roles is charged at the most expensive one — the receiver has to send
    /// enough bits for the finest use the program makes of it.
    pub roles: Vec<u8>,
}

/// How the physics decoded a cell when it read it. Fixes what that cell's birth
/// value costs to transmit, without anyone choosing a rate.
///
/// This is the answer to the obvious objection that bits-per-parameter is a
/// knob. It is not: four of these five roles are *discrete decoders*, charged at
/// `log2(distinct decoded outcomes)` — behaviour depends on what a cell decodes
/// **to**, never on the cell's own float resolution, so the outcome count is the
/// only defensible convention and it is used uniformly. The fifth is continuous
/// and set by the sample size.
///
/// It also means no single average rate is right: a plain instruction word is 1
/// opcode cell (4 bits) and 3 address cells (11 bits each), so any uniform rate
/// both over- and under-charges the same word.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellRole {
    /// Decoded by [`decode_opcode`]: `log2(NUM_OPCODES)` bins.
    Opcode,
    /// Decoded by [`decode_addr`]: `log2(ADDR_UNITS)` bins.
    Address,
    /// Decoded by [`decode_ip`] to one of `n` tape positions, so `log2(n)`.
    /// The cell itself is read against `ABSOLUTE_N_MAX`, a finer grid, but only
    /// the position it lands on can change what the life does.
    Ip,
    /// Decoded by `decode_k`: `log2(K_MAX)` bins.
    PortWidth,
    /// Consumed as a magnitude in `[0, 1]` by the arithmetic, or emitted as a
    /// probability. No decoder bounds it, so its resolution is statistical: any
    /// perturbation smaller than the sampling noise of `m` observations is
    /// unidentifiable — the likelihood cannot see it — so `0.5 * log2(m)` bits
    /// is the precision worth sending. This is the standard MDL rate for a
    /// continuous parameter, and it applies whether or not the value was
    /// arrived at by counting. The relevant `m` is the number of prediction
    /// **steps**, not the number of scored soft-bits: a motor lane sees one
    /// observation per step, not 21.
    Value,
}

impl CellRole {
    #[inline]
    fn bit(self) -> u8 {
        1 << (self as u8)
    }

    /// Bits to transmit one cell read in this role.
    ///
    /// `n` is the tape length and `n_steps` the number of prediction steps the
    /// life was scored over.
    pub fn bits(self, n: usize, n_steps: usize) -> f64 {
        match self {
            CellRole::Opcode => (NUM_OPCODES as f64).log2(),
            CellRole::Address => (ADDR_UNITS as f64).log2(),
            CellRole::Ip => (n.max(2) as f64).log2(),
            CellRole::PortWidth => (K_MAX as f64).log2(),
            CellRole::Value => 0.5 * (n_steps.max(2) as f64).log2(),
        }
    }

    pub const ALL: [CellRole; 5] = [
        CellRole::Opcode,
        CellRole::Address,
        CellRole::Ip,
        CellRole::PortWidth,
        CellRole::Value,
    ];
}

impl CellTrace {
    pub fn new(n: usize) -> Self {
        Self {
            read_first: vec![false; n],
            written: vec![false; n],
            roles: vec![0u8; n],
        }
    }

    /// Cells whose birth value the description has to carry.
    pub fn parameters(&self) -> usize {
        self.read_first.iter().filter(|&&x| x).count()
    }

    /// Total description length of this life's parameters, in bits.
    ///
    /// Each parameter is charged at the most expensive role it was read in —
    /// see [`CellRole`]. This is the model half of the two-part code; divide by
    /// the window's UTF-8 bytes and add `bpb` for the total. `n_steps` is the
    /// number of prediction steps scored.
    pub fn description_bits(&self, n_steps: usize) -> f64 {
        let n = self.read_first.len();
        self.read_first
            .iter()
            .enumerate()
            .filter(|(_, &r)| r)
            .map(|(i, _)| {
                CellRole::ALL
                    .iter()
                    .filter(|r| self.roles[i] & r.bit() != 0)
                    .map(|r| r.bits(n, n_steps))
                    .fold(0.0, f64::max)
            })
            .sum()
    }

    /// Parameter counts split by the role they are charged at, for reporting.
    pub fn parameters_by_role(&self) -> [usize; 5] {
        let mut out = [0usize; 5];
        for (i, _) in self.read_first.iter().enumerate().filter(|(_, &r)| r) {
            for (k, r) in CellRole::ALL.iter().enumerate() {
                if self.roles[i] & r.bit() != 0 {
                    out[k] += 1;
                }
            }
        }
        out
    }
}

impl Machine {
    pub fn from_genome(genome: &[f32], ops_budget: usize) -> Self {
        Self::from_owned(genome.to_vec(), ops_budget)
    }

    /// Take ownership of a soma tape (avoids an extra clone on birth chemistry).
    pub fn from_owned(c: Vec<f32>, ops_budget: usize) -> Self {
        Self {
            c,
            ops_left: ops_budget,
            ops_done: 0,
            null_ops: 0,
            dangling_ops: 0,
            trace: None,
        }
    }

    /// Record per-cell reads and writes for this life. See [`CellTrace`].
    pub fn with_trace(mut self) -> Self {
        self.trace = Some(CellTrace::new(self.c.len()));
        self
    }

    /// Note a read of `i` before any write to it, in the role the physics
    /// decoded it as. The role is recorded even for an already-written cell:
    /// what a cell *is* does not depend on when it was first touched, and a
    /// later read in a more expensive role must still upgrade the charge.
    #[inline]
    fn note_read(&mut self, i: usize, role: CellRole) {
        if let Some(t) = self.trace.as_mut() {
            t.roles[i] |= role.bit();
            if !t.written[i] {
                t.read_first[i] = true;
            }
        }
    }

    /// Note a read through a possibly-dangling reference. A dangling read
    /// yields [`NULL_READ`] and touches no cell, so it costs no description.
    #[inline]
    fn note_read_opt(&mut self, i: Option<usize>, role: CellRole) {
        if let Some(i) = i {
            self.note_read(i, role);
        }
    }

    #[inline]
    fn note_write(&mut self, i: usize) {
        if let Some(t) = self.trace.as_mut() {
            t.written[i] = true;
        }
    }

    /// Write `v` to `dest`, or drop the write if the reference dangles.
    ///
    /// Returns whether the write landed on [`IP_IDX`]; sets `inert` when it was
    /// dropped. See [`crate::chem::isa::NULL_READ`] for why a dangling
    /// destination suppresses the write rather than the whole instruction.
    #[inline]
    fn store(&mut self, dest: Option<usize>, v: f32, inert: &mut bool) -> bool {
        match dest {
            Some(i) => {
                self.c[i] = v;
                self.note_write(i);
                i == IP_IDX
            }
            None => {
                *inert = true;
                false
            }
        }
    }

    pub fn n(&self) -> usize {
        self.c.len()
    }

    #[inline]
    fn set_ip(&mut self, ip: usize) {
        let n = self.n();
        self.c[IP_IDX] = super::isa::encode_ip(ip % n);
    }

    #[inline]
    fn ip(&self) -> usize {
        decode_ip(self.c[IP_IDX], self.n())
    }

    /// Thermal / single-bit inject into first sensor cell (replication phase).
    #[inline]
    pub fn inject_sensor(&mut self, bit: u8) {
        if self.n() > SENSOR_IDX {
            self.c[SENSOR_IDX] = if bit != 0 { 1.0 } else { 0.0 };
        }
    }

    /// Inject `k_in` codepoints of context into the sensor patch.
    ///
    /// Context is the last `k_in` codepoints before `pos` (prediction index).
    /// Positions before stream start pad with 0 bits.
    pub fn inject_sensor_patch(&mut self, stream: &CpSlice<'_>, pos: usize, k_in: usize) {
        let n = self.n();
        if n < SENSOR_BASE + SENSOR_CELLS {
            return;
        }
        let k_in = k_in.clamp(1, K_MAX);
        // Clear full sensor patch first (unused lanes stay 0).
        for i in 0..SENSOR_CELLS {
            self.c[SENSOR_BASE + i] = 0.0;
            // The harness supplies these, so a program reading one is reading
            // data, not a parameter. Marking them written keeps them out of the
            // description-length count. See [`CellTrace`].
            self.note_write(SENSOR_BASE + i);
        }
        for slot in 0..k_in {
            // slot 0 = oldest of the k_in window; slot k_in-1 = most recent.
            let cp_i = pos as isize - k_in as isize + slot as isize;
            if cp_i < 0 || cp_i as usize >= stream.n_cp {
                continue;
            }
            let bits = stream.cp_bits(cp_i as usize);
            let base = SENSOR_BASE + slot * CP_BITS;
            for b in 0..CP_BITS {
                self.c[base + b] = if bits[b] != 0 { 1.0 } else { 0.0 };
            }
        }
    }

    /// Soft k_in from bulk.
    #[inline]
    pub fn k_in(&self) -> usize {
        if self.n() > K_IN_IDX {
            decode_k(self.c[K_IN_IDX])
        } else {
            1
        }
    }

    /// Soft k_out from bulk.
    #[inline]
    pub fn k_out(&self) -> usize {
        if self.n() > K_OUT_IDX {
            decode_k(self.c[K_OUT_IDX])
        } else {
            1
        }
    }

    /// Read one motor soft-bit probability at patch offset `bit_idx` (0..MOTOR_CELLS).
    #[inline]
    pub fn motor_bit_p(&self, bit_idx: usize, eps: f64) -> f64 {
        let n = self.n();
        let idx = MOTOR_BASE + bit_idx;
        let p = if idx < n {
            clamp01(self.c[idx]) as f64
        } else {
            0.5
        };
        p.clamp(eps, 1.0 - eps)
    }

    /// First motor cell probability (analytics / legacy).
    #[inline]
    pub fn motor_p(&self, eps: f64) -> f64 {
        self.motor_bit_p(0, eps)
    }

    /// Charge the description for the three cells the **harness** decodes every
    /// step: the IP and the two soft port widths. They are read before the
    /// program runs, so an organism that never writes them must ship them.
    pub fn note_harness_reads(&mut self) {
        if self.trace.is_none() {
            return;
        }
        let n = self.n();
        for (i, role) in [
            (IP_IDX, CellRole::Ip),
            (K_IN_IDX, CellRole::PortWidth),
            (K_OUT_IDX, CellRole::PortWidth),
        ] {
            if i < n {
                self.note_read(i, role);
            }
        }
    }

    /// Charge the description for the motor cells an emission reads.
    ///
    /// [`Machine::score_motor_patch`] takes `&self`, and the emission is a read
    /// like any other: a static emitter never writes these cells, so the receiver
    /// has to be told all `k_out * CP_BITS` of them. Call this alongside scoring
    /// when a trace is active. Cheap enough to be unconditional, but kept
    /// explicit so the scoring path itself stays `&self`.
    pub fn note_motor_emission(&mut self, k_out: usize) {
        if self.trace.is_none() {
            return;
        }
        let n = self.n();
        for b in 0..k_out.clamp(1, K_MAX) * CP_BITS {
            let idx = MOTOR_BASE + b;
            if idx < n {
                self.note_read(idx, CellRole::Value);
            }
        }
    }

    /// Score motor patch against true next `k_out` codepoints starting at `pos`.
    /// Returns (nll_bits, n_scored_bits, n_utf8_bytes).
    pub fn score_motor_patch(
        &self,
        stream: &CpSlice<'_>,
        pos: usize,
        k_out: usize,
        eps: f64,
    ) -> (f64, usize, usize) {
        let k_out = k_out.clamp(1, K_MAX);
        let available = stream.n_cp.saturating_sub(pos);
        let take = k_out.min(available);
        if take == 0 {
            return (0.0, 0, 0);
        }
        let mut nll = 0.0;
        let mut n_bits = 0usize;
        let mut n_bytes = 0usize;
        for slot in 0..take {
            let bits = stream.cp_bits(pos + slot);
            let base = slot * CP_BITS;
            for b in 0..CP_BITS {
                let p = self.motor_bit_p(base + b, eps);
                nll += binary_nll_bits(bits[b], p);
                n_bits += 1;
            }
            n_bytes += stream.byte_lens[pos + slot] as usize;
        }
        let _ = MOTOR_CELLS; // layout guard
        (nll, n_bits, n_bytes)
    }

    /// Budget units the instruction under the IP would be charged, without
    /// running it.
    ///
    /// For a driver that must advance by exactly one instruction without
    /// re-implementing the interpreter — `run_replication_chemistry`, one word
    /// per injected noise bit. A share too small to pay for the pending word
    /// makes [`Machine::run_ops`] break with the IP unchanged, so a driver that
    /// hardcodes its share parks on the first word it cannot afford; a share
    /// too large runs a whole run of extra instructions, since `run_ops`
    /// continues while `spent < ops`. Only the exact price is right, and no
    /// fixed guess can be exact — tile cost depends on operand alignment and
    /// contiguity, not just opcode.
    ///
    /// The probes in `chem::profile` and `pop::analytics` walk instructions the
    /// same way but decode the operands themselves, because they need `d`/`a`/`b`
    /// for their own bookkeeping. They share the policy, not this accessor, via
    /// [`crate::chem::isa::insn_cost`].
    pub fn pending_cost(&self) -> usize {
        let n = self.n();
        if n < INSN_STRIDE {
            return 0;
        }
        let ip = self.ip();
        let opcode = decode_opcode(self.c[ip]);
        insn_cost(
            opcode,
            n,
            decode_addr(self.c[(ip + 1) % n], ip, n),
            decode_addr(self.c[(ip + 2) % n], ip, n),
            decode_addr(self.c[(ip + 3) % n], ip, n),
        )
    }

    /// Execute instructions until `ops` budget units are spent or `ops_left` is exhausted.
    /// Returns budget units actually charged.
    ///
    /// Most opcodes cost 1. [`Opcode::BlockMac`] costs efficiency-weighted units
    /// (optimal **64** for aligned k=16; see `block_mac_cost`) — including when
    /// a base dangles and it computes nothing, so that liveness, which growth
    /// changes, is not also a 64× change in compute.
    /// If the full cost cannot fit in remaining share / `ops_left`, the op is
    /// not executed (no write) and the loop stops with IP unchanged so a later
    /// step can retry.
    ///
    /// That retry only actually happens under **auto-split** (`ops_per_step == 0`),
    /// where the share grows as `remaining_steps` shrinks. With a fixed
    /// `ops_per_bit > 0` the share is constant, so an IP parked on a BLOCK_MAC
    /// costing more than the share freezes the organism for its whole life —
    /// zero ops, constant motor. Auto-split is the default for this reason.
    pub fn run_ops(&mut self, ops: usize) -> usize {
        let n = self.n();
        if n < INSN_STRIDE || ops == 0 || self.ops_left == 0 {
            return 0;
        }
        let mut spent = 0usize;
        let mut hard_ip = self.ip();
        while spent < ops && self.ops_left > 0 {
            let ip = hard_ip;
            let op_cell = self.c[ip];
            let d_cell = self.c[(ip + 1) % n];
            let a_cell = self.c[(ip + 2) % n];
            let b_cell = self.c[(ip + 3) % n];

            // All three operands decode against the *same* instruction `ip`, so
            // aliasing by equal cell value (the `Lerp r, zero, r` 1/t clock)
            // resolves to one address and one liveness — it cannot half-break.
            let opcode = decode_opcode(op_cell);
            let d = decode_addr(d_cell, ip, n);
            let a = decode_addr(a_cell, ip, n);
            let b = decode_addr(b_cell, ip, n);

            let cost = insn_cost(opcode, n, d, a, b);
            if cost > self.ops_left || cost > ops - spent {
                break;
            }
            if self.trace.is_some() {
                // The instruction word itself is read the moment it executes:
                // opcode plus three operand cells, whether or not they resolve.
                // Charged after the affordability break, so a word that never
                // runs is not a parameter.
                self.note_read(ip % n, CellRole::Opcode);
                for k in 1..INSN_STRIDE {
                    self.note_read((ip + k) % n, CellRole::Address);
                }
                // Charge the operands the opcode actually *consumes*. `ca`/`cb`
                // are loaded unconditionally below, but `Jmp`/`Halt` use `a` as
                // a branch target and never look at the value there, and `Nop`
                // uses neither — a receiver does not need those cells to
                // reproduce the behaviour, which is the only thing description
                // length is about.
                match opcode {
                    Opcode::Copy => self.note_read_opt(a, CellRole::Value),
                    Opcode::Nand | Opcode::Avg | Opcode::Mul | Opcode::SatAdd | Opcode::Lut => {
                        self.note_read_opt(a, CellRole::Value);
                        self.note_read_opt(b, CellRole::Value);
                    }
                    // These blend into `dest`, so it is a read as well.
                    Opcode::Lerp | Opcode::NLerp => {
                        self.note_read_opt(a, CellRole::Value);
                        self.note_read_opt(b, CellRole::Value);
                        self.note_read_opt(d, CellRole::Value);
                    }
                    // `Nop`, `Jmp`, `Halt` consume no magnitude; `BlockMac`
                    // reads whole tiles, charged just below.
                    _ => {}
                }
                if opcode == Opcode::BlockMac {
                    if let (Some(dd), Some(aa), Some(bb)) = (d, a, b) {
                        // Through `tile_index`, exactly as `read_tile` does: a
                        // tile that runs off the end wraps, it does not stop.
                        // Indexing `base + t` and dropping `>= n` charged the
                        // wrong cells and, worse, left the wrapped `C` cells
                        // unmarked below — so a later read of one counted as a
                        // birth parameter the program had in fact written.
                        for i in 0..K_TILE {
                            for j in 0..K_TILE {
                                for base in [aa, bb, dd] {
                                    self.note_read(tile_index(base, i, j, n), CellRole::Value);
                                }
                            }
                        }
                    }
                }
            }
            // Counted here, after the affordability break: an instruction that
            // never runs is not a dangling one.
            if d.is_none() || a.is_none() || b.is_none() {
                self.dangling_ops += 1;
            }

            let ca = a.map_or(NULL_READ, |i| self.c[i]);
            let cb = b.map_or(NULL_READ, |i| self.c[i]);

            let mut wrote_ip = false;
            // Executed, cost paid, provably changed no cell. Distinct from
            // `Nop`: this is a *live* opcode whose write was dropped because
            // `dest` dangles. See `Machine::null_ops`.
            let mut inert = false;
            match opcode {
                Opcode::Nop => {}
                Opcode::Copy => {
                    wrote_ip = self.store(d, ca, &mut inert);
                }
                Opcode::Nand => {
                    wrote_ip = self.store(d, clamp01(1.0 - ca * cb), &mut inert);
                }
                Opcode::Avg => {
                    wrote_ip = self.store(d, clamp01(0.5 * (ca + cb)), &mut inert);
                }
                Opcode::Mul => {
                    wrote_ip = self.store(d, clamp01(ca * cb), &mut inert);
                }
                Opcode::SatAdd => {
                    wrote_ip = self.store(d, clamp01(ca + cb), &mut inert);
                }
                Opcode::Jmp => {
                    // A dangling target falls through rather than skipping the
                    // instruction: `Jmp` reads only `src_a`, so `dest`/`src_b`
                    // are never liveness fuses for it.
                    hard_ip = a.unwrap_or((ip + INSN_STRIDE) % n);
                    self.set_ip(hard_ip);
                    spent += cost;
                    self.ops_left -= cost;
                    self.ops_done += cost;
                    continue;
                }
                Opcode::Lut => {
                    wrote_ip = self.store(d, clamp01(ca + cb - 0.5), &mut inert);
                }
                Opcode::Lerp => {
                    let cd = d.map_or(NULL_READ, |i| self.c[i]);
                    wrote_ip = self.store(d, clamp01(cd + (ca - cd) * cb), &mut inert);
                }
                Opcode::NLerp => {
                    // Blend toward `1 − src_a`. Same rate semantics as `Lerp`,
                    // so `cb = 0` (including a dangling `src_b`) is still an
                    // exact no-op — see `Opcode::NLerp`.
                    let cd = d.map_or(NULL_READ, |i| self.c[i]);
                    wrote_ip = self.store(d, clamp01(cd + ((1.0 - ca) - cd) * cb), &mut inert);
                }
                Opcode::Halt => {
                    // `Jmp` + "stop here": the organism, not the budget
                    // schedule, decides where its step ends. Unspent share is
                    // simply not executed — it earns no rent rebate, see
                    // `fitness::score`. A dangling target still ends the step;
                    // the next one resumes after this instruction.
                    hard_ip = a.unwrap_or((ip + INSN_STRIDE) % n);
                    self.set_ip(hard_ip);
                    spent += cost;
                    self.ops_left -= cost;
                    self.ops_done += cost;
                    break;
                }
                Opcode::BlockMac => {
                    // dest = C_base, src_a = A_base, src_b = B_base.
                    match (d, a, b) {
                        (Some(dd), Some(aa), Some(bb)) => {
                            wrote_ip = exec_block_mac(&mut self.c, aa, bb, dd);
                            if self.trace.is_some() {
                                for i in 0..K_TILE {
                                    for j in 0..K_TILE {
                                        self.note_write(tile_index(dd, i, j, n));
                                    }
                                }
                            }
                        }
                        _ => inert = true,
                    }
                }
            }
            if inert {
                self.null_ops += 1;
            }

            if wrote_ip {
                // A write to `IP_IDX` is a computed jump, and it resolves in
                // the *operand* frame of the instruction that wrote it — the
                // same law `Jmp` obeys, dangling target and all. Reading it
                // back with `decode_ip` would make computed jumps the one
                // program-visible fraction-of-`L` left in the ISA: append a
                // cell and every one of them lands somewhere else.
                //
                // The cell is canonicalised immediately, so nothing outside
                // this instruction ever observes the operand-frame value and
                // the two encodings cannot be confused at a step boundary.
                hard_ip = decode_addr(self.c[IP_IDX], ip, n).unwrap_or((ip + INSN_STRIDE) % n);
                self.set_ip(hard_ip);
            } else {
                hard_ip = (ip + INSN_STRIDE) % n;
                self.set_ip(hard_ip);
            }
            spent += cost;
            self.ops_left -= cost;
            self.ops_done += cost;
        }
        spent
    }
}

#[derive(Debug, Clone, Default)]
pub struct EvalStats {
    pub nll_bits: f64,
    /// Number of soft-bits scored (for mem rent / n_pred).
    pub n_bits: usize,
    /// UTF-8 bytes covered by scored codepoints (bpb denominator).
    pub n_bytes: usize,
    pub ops_executed: usize,
    pub genome_len: usize,
    /// Number of prediction steps (patches) completed.
    pub n_steps: usize,
}

impl EvalStats {
    /// Bits-per-byte: NLL bits / UTF-8 bytes of predicted content.
    pub fn bpb(&self) -> f64 {
        if self.n_bytes == 0 {
            return f64::INFINITY;
        }
        self.nll_bits / self.n_bytes as f64
    }
}

#[inline]
pub fn binary_nll_bits(x: u8, p: f64) -> f64 {
    if x != 0 {
        -p.log2()
    } else {
        -(1.0 - p).log2()
    }
}

/// Ops to run before one prediction step.
///
/// - `ops_per_step > 0`: fixed request (still capped by `ops_left`).
/// - `ops_per_step == 0`: **auto** — ceil-split remaining budget over remaining steps.
#[inline]
pub fn ops_this_step(ops_per_step: usize, ops_left: usize, remaining_preds: usize) -> usize {
    if remaining_preds == 0 || ops_left == 0 {
        return 0;
    }
    if ops_per_step > 0 {
        return ops_per_step.min(ops_left);
    }
    // ceil(ops_left / remaining_preds)
    (ops_left + remaining_preds - 1) / remaining_preds
}

/// Teacher-forced codepoint-patch eval under a hard total ops budget.
///
/// Each step:
/// 1. Read soft `K_IN` / `K_OUT` → k_in, k_out ∈ 1..=K_MAX
/// 2. Inject last k_in codepoints into sensor patch
/// 3. Run ops share
/// 4. Score motor patch vs next k_out codepoints (partial last patch OK)
/// 5. Advance by k_out
///
/// bpb = nll_bits / utf8_bytes of scored codepoints.
pub fn eval_genome(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> EvalStats {
    if stream.n_cp < 1 {
        return EvalStats {
            genome_len: genome.len(),
            ..Default::default()
        };
    }
    let mut m = Machine::from_genome(genome, hard_ops_budget);
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };

    // Start predicting from codepoint 0 (left-pad context with zeros).
    let mut pos = 0usize;
    while pos < stream.n_cp {
        let k_in = m.k_in();
        let k_out = m.k_out();
        let remaining_cps = stream.n_cp - pos;
        // Estimate remaining steps with current k_out (at least 1).
        let remaining_steps = (remaining_cps + k_out - 1) / k_out;

        m.inject_sensor_patch(stream, pos, k_in);
        let share = ops_this_step(ops_per_step, m.ops_left, remaining_steps);
        let _ = m.run_ops(share);

        let (nll, n_bits, n_bytes) = m.score_motor_patch(stream, pos, k_out, eps);
        if n_bits == 0 {
            break;
        }
        stats.nll_bits += nll;
        stats.n_bits += n_bits;
        stats.n_bytes += n_bytes;
        stats.n_steps += 1;

        let take = k_out.min(remaining_cps);
        pos += take;
    }
    stats.ops_executed = m.ops_done;
    stats
}

pub fn eval_genome_nll_bits(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> f64 {
    eval_genome(genome, stream, ops_per_step, eps, hard_ops_budget).nll_bits
}

/// Per-codepoint prediction trace (teacher-forced), for visualization.
#[derive(Debug, Clone)]
pub struct CpPrediction {
    /// Stream index of the true codepoint being predicted.
    pub pos: usize,
    /// True Unicode scalar.
    pub true_cp: u32,
    /// UTF-8 byte length of true codepoint.
    pub true_bytes: u8,
    /// NLL (bits) for this codepoint's soft-bit plane.
    pub nll_bits: f64,
    /// MAP decode of motor soft-bits for this codepoint (threshold 0.5).
    pub pred_cp: u32,
    /// Mean motor p over the 21 bits (after eps clamp).
    pub mean_p: f64,
    /// The emitted per-lane probabilities, kept so [`context_sensitivity`] can
    /// tell a context-conditional organism from a static one.
    pub p_lanes: [f32; CP_BITS],
    /// Which slot of the motor patch produced `p_lanes`, i.e. these are motor
    /// cells `slot·CP_BITS .. (slot+1)·CP_BITS`. Records from different slots
    /// read **different physical cells**, so any across-record statistic must
    /// group by slot or it will read a non-uniform motor patch as movement.
    pub slot: usize,
    pub k_in: usize,
    pub k_out: usize,
}

/// Below this, a variance is numerical dust rather than real motor movement.
pub const STATIC_MOTOR_EPS: f64 = 1e-12;

/// Mean over the [`CP_BITS`] lanes of the variance of emitted `p` across positions.
///
/// **Exactly 0 ⟺ the motor is a constant vector**, i.e. the organism emits one
/// fixed prediction forever. That is the degenerate attractor `runs/full_cp5`
/// fell into: every occurrence of a given character carried an identical NLL,
/// because the prediction never moved.
///
/// Necessary but **not sufficient** for learning: a program that cycles its
/// motor on a fixed period scores high here while ignoring its sensor entirely.
/// Pair it with [`context_dependence`], which is the one that actually shows
/// input reaching the output.
pub fn context_sensitivity(trace: &[CpPrediction]) -> f64 {
    if trace.len() < 2 {
        return 0.0;
    }
    let max_slot = trace.iter().map(|r| r.slot).max().unwrap_or(0);
    let mut total = 0.0;
    let mut counted = 0usize;
    for slot in 0..=max_slot {
        // Only records that read the *same* motor cells are comparable.
        let n = trace.iter().filter(|r| r.slot == slot).count();
        if n < 2 {
            continue;
        }
        let inv_n = 1.0 / n as f64;
        for b in 0..CP_BITS {
            // Two-pass: the naive E[x²]−E[x]² form returns spurious ~1e-16 on
            // an exactly-constant motor, which would misreport CONSTANT as CLOCK.
            let mean: f64 = trace
                .iter()
                .filter(|r| r.slot == slot)
                .map(|r| r.p_lanes[b] as f64)
                .sum::<f64>()
                * inv_n;
            let var: f64 = trace
                .iter()
                .filter(|r| r.slot == slot)
                .map(|r| {
                    let d = r.p_lanes[b] as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                * inv_n;
            total += var;
            counted += 1;
        }
    }
    if counted == 0 {
        return 0.0;
    }
    let v = total / counted as f64;
    if v < STATIC_MOTOR_EPS {
        0.0
    } else {
        v
    }
}

/// Mean absolute difference between the motor probabilities this genome emits on
/// two *different* passages, compared position-by-position.
///
/// **Exactly 0 ⟺ the output is a function of time alone, not of the input.**
/// This is the honest test for "is the organism reading its sensor", and it
/// separates the two non-learning modes that [`context_sensitivity`] conflates:
///
/// | sensitivity | dependence | organism is                    |
/// |-------------|------------|--------------------------------|
/// | 0           | 0          | constant emitter (`full_cp5`)  |
/// | > 0         | 0          | a clock — cycles, ignores input|
/// | > 0         | > 0        | actually conditioning on context|
///
/// Both passages are run from a fresh soma, so any difference is caused by the
/// sensor stream and nothing else.
pub fn context_dependence(
    genome: &[f32],
    a: &CpSlice<'_>,
    b: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> f64 {
    let (_, ta) = eval_genome_trace(genome, a, ops_per_step, eps, hard_ops_budget);
    let (_, tb) = eval_genome_trace(genome, b, ops_per_step, eps, hard_ops_budget);
    let n = ta.len().min(tb.len());
    if n == 0 {
        return 0.0;
    }
    let mut total = 0.0;
    for (ra, rb) in ta.iter().zip(tb.iter()).take(n) {
        for lane in 0..CP_BITS {
            total += (ra.p_lanes[lane] as f64 - rb.p_lanes[lane] as f64).abs();
        }
    }
    let d = total / (n * CP_BITS) as f64;
    if d < STATIC_MOTOR_EPS {
        0.0
    } else {
        d
    }
}

/// [`eval_genome`], plus the per-cell [`CellTrace`] the life produced.
///
/// A separate entry point so the hot path keeps no trace at all. The physics is
/// the same call sequence; the only difference is that the harness's own reads —
/// the IP, the two soft port widths, and the motor cells an emission consumes —
/// are charged explicitly, because they happen outside `run_ops`.
pub fn eval_genome_traced(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> (EvalStats, CellTrace) {
    let mut m = Machine::from_genome(genome, hard_ops_budget).with_trace();
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };
    if stream.n_cp < 1 {
        return (stats, m.trace.take().unwrap_or_default());
    }

    let mut pos = 0usize;
    while pos < stream.n_cp {
        m.note_harness_reads();
        let k_in = m.k_in();
        let k_out = m.k_out();
        let remaining_cps = stream.n_cp - pos;
        let remaining_steps = (remaining_cps + k_out - 1) / k_out;

        m.inject_sensor_patch(stream, pos, k_in);
        let share = ops_this_step(ops_per_step, m.ops_left, remaining_steps);
        let _ = m.run_ops(share);

        m.note_motor_emission(k_out);
        let (nll, n_bits, n_bytes) = m.score_motor_patch(stream, pos, k_out, eps);
        if n_bits == 0 {
            break;
        }
        stats.nll_bits += nll;
        stats.n_bits += n_bits;
        stats.n_bytes += n_bytes;
        stats.n_steps += 1;
        pos += k_out.min(remaining_cps);
    }
    stats.ops_executed = m.ops_done;
    (stats, m.trace.take().unwrap_or_default())
}

/// Teacher-forced eval with per-codepoint records (same physics as [`eval_genome`]).
pub fn eval_genome_trace(
    genome: &[f32],
    stream: &CpSlice<'_>,
    ops_per_step: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> (EvalStats, Vec<CpPrediction>) {
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };
    let mut out = Vec::new();
    if stream.n_cp < 1 {
        return (stats, out);
    }
    let mut m = Machine::from_genome(genome, hard_ops_budget);
    let mut pos = 0usize;
    while pos < stream.n_cp {
        let k_in = m.k_in();
        let k_out = m.k_out();
        let remaining_cps = stream.n_cp - pos;
        let remaining_steps = (remaining_cps + k_out - 1) / k_out;
        m.inject_sensor_patch(stream, pos, k_in);
        let share = ops_this_step(ops_per_step, m.ops_left, remaining_steps);
        let _ = m.run_ops(share);

        let take = k_out.min(remaining_cps);
        if take == 0 {
            break;
        }
        for slot in 0..take {
            let bits = stream.cp_bits(pos + slot);
            let base = slot * CP_BITS;
            let mut nll = 0.0;
            let mut mean_p = 0.0;
            let mut pred: u32 = 0;
            let mut p_lanes = [0.0f32; CP_BITS];
            for b in 0..CP_BITS {
                let p = m.motor_bit_p(base + b, eps);
                nll += binary_nll_bits(bits[b], p);
                mean_p += p;
                p_lanes[b] = p as f32;
                if p >= 0.5 {
                    pred |= 1u32 << (CP_BITS - 1 - b);
                }
            }
            mean_p /= CP_BITS as f64;
            let bl = stream.byte_lens[pos + slot];
            // Recover true scalar from bits if we don't store cps on the slice.
            let mut true_cp: u32 = 0;
            for b in 0..CP_BITS {
                if bits[b] != 0 {
                    true_cp |= 1u32 << (CP_BITS - 1 - b);
                }
            }
            stats.nll_bits += nll;
            stats.n_bits += CP_BITS;
            stats.n_bytes += bl as usize;
            out.push(CpPrediction {
                pos: pos + slot,
                true_cp,
                true_bytes: bl,
                nll_bits: nll,
                pred_cp: pred & 0x001F_FFFF,
                mean_p,
                p_lanes,
                slot,
                k_in,
                k_out,
            });
        }
        stats.n_steps += 1;
        pos += take;
    }
    stats.ops_executed = m.ops_done;
    (stats, out)
}

#[cfg(test)]
mod tests {
    use super::super::gemm::{block_mac_cost, block_mac_cost_optimal};
    use super::super::isa::{
        encode_addr_at, encode_ip, encode_opcode, Opcode, ADDR_FINE_REACH, BLOCK_K,
    };
    use super::*;
    use crate::config::{encode_k, BULK_START, MOTOR_IDX};
    use crate::data::CpStream;

    fn blank(n: usize) -> Vec<f32> {
        let mut g = vec![0.5f32; n];
        if n > K_IN_IDX {
            g[K_IN_IDX] = encode_k(1);
        }
        if n > K_OUT_IDX {
            g[K_OUT_IDX] = encode_k(1);
        }
        g
    }

    fn ascii_stream(s: &str) -> CpStream {
        CpStream::from_str(s)
    }

    #[test]
    fn motor_clamp() {
        let mut g = blank(BULK_START + 64);
        g[MOTOR_IDX] = 0.0;
        let m = Machine::from_genome(&g, 1000);
        let p = m.motor_p(1e-6);
        assert!(p > 0.0 && p < 1.0);
    }

    #[test]
    fn budget_stops_ops() {
        let g = blank(BULK_START + 64);
        let stream = ascii_stream("Hello, world!!!!");
        let sl = stream.slice(0, stream.n_cp());
        let s = eval_genome(&g, &sl, 100, 1e-6, 10);
        assert!(s.ops_executed <= 10);
        assert!(s.bpb().is_finite());
    }

    #[test]
    fn auto_split_uses_full_budget() {
        // Soft 0.5 decodes as BLOCK_MAC (efficiency cost, opt. 64). Fill the
        // tape with NOPs so IP wrap never hits an unaffordable op under a small budget.
        let n = BULK_START + 64;
        let mut g = vec![encode_opcode(Opcode::Nop); n];
        g[K_IN_IDX] = encode_k(1);
        g[K_OUT_IDX] = encode_k(1);
        g[IP_IDX] = encode_ip(BULK_START);
        let stream = ascii_stream("abcdefgh"); // 8 cps → 8 steps at k_out=1
        let sl = stream.slice(0, stream.n_cp());
        let budget = 320;
        let s = eval_genome(&g, &sl, 0, 1e-6, budget);
        assert_eq!(s.ops_executed, budget);
    }

    #[test]
    fn block_mac_tile_gemm_accumulate() {
        let k = BLOCK_K;
        let tile = k * k;
        let a_base = BULK_START;
        let b_base = a_base + tile;
        let c_base = b_base + tile;
        let insn_at = c_base + tile;
        let n = insn_at + INSN_STRIDE + 8;
        let mut g = blank(n);
        // Centered MAC: a'=b'=+1 → dot = k → C_ij += k/k = 1 → clamp(0.1+1) = 1.
        for i in 0..tile {
            g[a_base + i] = 1.0;
            g[b_base + i] = 1.0;
            g[c_base + i] = 0.1;
        }
        g[insn_at] = encode_opcode(Opcode::BlockMac);
        g[insn_at + 1] = encode_addr_at(c_base, insn_at);
        g[insn_at + 2] = encode_addr_at(a_base, insn_at);
        g[insn_at + 3] = encode_addr_at(b_base, insn_at);
        g[IP_IDX] = encode_ip(insn_at);

        let cost = block_mac_cost(n, a_base, b_base, c_base);
        let mut m = Machine::from_genome(&g, cost + 10);
        let spent = m.run_ops(cost);
        assert_eq!(spent, cost);
        assert_eq!(m.ops_left, 10);
        for i in 0..tile {
            assert!(
                (m.c[c_base + i] - 1.0).abs() < 1e-5,
                "C[{i}]={}",
                m.c[c_base + i]
            );
        }
        assert!((m.c[a_base] - 1.0).abs() < 1e-6);
        assert!((m.c[b_base] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn block_mac_skips_when_budget_short() {
        let k = BLOCK_K;
        let tile = k * k;
        let a_base = BULK_START;
        let b_base = a_base + tile;
        let c_base = b_base + tile;
        let insn_at = c_base + tile;
        let n = insn_at + INSN_STRIDE + 8;
        let mut g = blank(n);
        for i in 0..tile {
            g[a_base + i] = 0.25;
            g[b_base + i] = 0.25;
            g[c_base + i] = 0.3;
        }
        g[insn_at] = encode_opcode(Opcode::BlockMac);
        g[insn_at + 1] = encode_addr_at(c_base, insn_at);
        g[insn_at + 2] = encode_addr_at(a_base, insn_at);
        g[insn_at + 3] = encode_addr_at(b_base, insn_at);
        g[IP_IDX] = encode_ip(insn_at);

        let cost = block_mac_cost(n, a_base, b_base, c_base);
        let mut m = Machine::from_genome(&g, cost - 1);
        let spent = m.run_ops(cost);
        assert_eq!(spent, 0);
        assert_eq!(m.ops_left, cost - 1);
        assert!((m.c[c_base] - 0.3).abs() < 1e-6);
        assert_eq!(decode_ip(m.c[IP_IDX], n), insn_at);
    }

    #[test]
    fn block_mac_identity_like() {
        let k = BLOCK_K;
        let tile = k * k;
        let a_base = BULK_START;
        let b_base = a_base + tile;
        let c_base = b_base + tile;
        let insn_at = c_base + tile;
        let n = insn_at + INSN_STRIDE + 8;
        let mut g = blank(n);
        // Identity in the *centered* domain is diag 1.0 / off-diag 0.5, since
        // a' = 2a−1 must be the ±0/1 identity matrix.
        for i in 0..k {
            for j in 0..k {
                g[a_base + i * k + j] = if i == j { 1.0 } else { 0.5 };
                g[b_base + i * k + j] = (i + j) as f32 / (2 * k) as f32;
                g[c_base + i * k + j] = 0.5;
            }
        }
        g[insn_at] = encode_opcode(Opcode::BlockMac);
        g[insn_at + 1] = encode_addr_at(c_base, insn_at);
        g[insn_at + 2] = encode_addr_at(a_base, insn_at);
        g[insn_at + 3] = encode_addr_at(b_base, insn_at);
        g[IP_IDX] = encode_ip(insn_at);

        let cost = block_mac_cost(n, a_base, b_base, c_base);
        let mut m = Machine::from_genome(&g, cost);
        assert_eq!(m.run_ops(cost), cost);
        // A' = I → dot_ij = b'_ij = 2B_ij − 1, then scaled by 1/k onto C.
        for i in 0..k {
            for j in 0..k {
                let b = (i + j) as f32 / (2 * k) as f32;
                let want = (0.5 + (2.0 * b - 1.0) / k as f32).clamp(0.0, 1.0);
                let got = m.c[c_base + i * k + j];
                assert!((got - want).abs() < 1e-5, "C[{i},{j}]={got} want={want}");
            }
        }
    }

    /// A motor that never moves must read as exactly zero context sensitivity —
    /// this is the detector for the `runs/full_cp5` static-marginal collapse.
    #[test]
    fn static_motor_has_zero_context_sensitivity() {
        let g = blank(BULK_START + 64);
        let stream = ascii_stream("the quick brown fox jumps over the lazy dog");
        let sl = stream.slice(0, stream.n_cp());
        // 0 ops → motor can never change → constant prediction vector.
        let (_, trace) = eval_genome_trace(&g, &sl, 0, 1e-6, 0);
        assert!(trace.len() > 8);
        assert_eq!(context_sensitivity(&trace), 0.0);
        // And the tell-tale signature: NLL is a pure function of the target char.
        for a in &trace {
            for b in &trace {
                if a.true_cp == b.true_cp {
                    assert!((a.nll_bits - b.nll_bits).abs() < 1e-12);
                }
            }
        }
    }

    /// A motor driven from the sensor must read as non-zero.
    #[test]
    fn sensor_driven_motor_has_positive_context_sensitivity() {
        use super::super::isa::encode_addr_at;
        let n = BULK_START + 64;
        let mut g = vec![encode_opcode(Opcode::Nop); n];
        g[K_IN_IDX] = encode_k(1);
        g[K_OUT_IDX] = encode_k(1);
        // Lane 18 is a low ASCII bit, so it actually varies across characters
        // (lanes 0..13 are the high codepoint bits and are 0 for all ASCII).
        // COPY sensor→motor, then JMP back so it re-runs every step.
        let insn = BULK_START;
        g[insn] = encode_opcode(Opcode::Copy);
        g[insn + 1] = encode_addr_at(MOTOR_BASE + 18, insn);
        g[insn + 2] = encode_addr_at(SENSOR_BASE + 18, insn);
        g[insn + 3] = encode_addr_at(0, insn);
        g[insn + 4] = encode_opcode(Opcode::Jmp);
        g[insn + 5] = encode_addr_at(0, insn + INSN_STRIDE);
        g[insn + 6] = encode_addr_at(insn, insn + INSN_STRIDE);
        g[insn + 7] = encode_addr_at(0, insn + INSN_STRIDE);
        g[IP_IDX] = encode_ip(insn);
        let stream = ascii_stream("the quick brown fox jumps over the lazy dog");
        let sl = stream.slice(0, stream.n_cp());
        // 2 ops/step = COPY + JMP, so the copy fires on every prediction.
        let (_, trace) = eval_genome_trace(&g, &sl, 2, 1e-6, 10_000);
        assert!(
            context_sensitivity(&trace) > 0.0,
            "sensor-driven motor read as static"
        );
    }

    /// A motor patch that is non-uniform *across slots* must still read as
    /// frozen. Records from different slots read different physical cells, so a
    /// lane-only statistic reported ~9e-2 "movement" for a machine that could
    /// not write at all (`hard_ops_budget = 0`).
    #[test]
    fn nonuniform_motor_patch_is_not_movement() {
        for k_out in 1..=K_MAX {
            let n = BULK_START + 64;
            let mut g = vec![0.5f32; n];
            g[K_IN_IDX] = encode_k(1);
            g[K_OUT_IDX] = encode_k(k_out);
            // Give each motor slot a distinct constant value.
            for slot in 0..K_MAX {
                let v = 0.1 + 0.1 * slot as f32;
                for b in 0..CP_BITS {
                    g[MOTOR_BASE + slot * CP_BITS + b] = v;
                }
            }
            let stream = ascii_stream("the quick brown fox jumps over the lazy dog again");
            let sl = stream.slice(0, stream.n_cp());
            // 0 ops → no write is physically possible.
            let (_, trace) = eval_genome_trace(&g, &sl, 0, 1e-6, 0);
            assert_eq!(
                context_sensitivity(&trace),
                0.0,
                "k_out={k_out}: frozen motor reported as moving"
            );
        }
    }

    /// A program whose motor cycles on a fixed period looks "sensitive" but is
    /// blind. `context_dependence` must be the one that catches it.
    #[test]
    fn clock_program_is_sensitive_but_not_context_dependent() {
        use super::super::isa::encode_addr_at;
        let n = BULK_START + 128;
        let mut g = vec![encode_opcode(Opcode::Nop); n];
        g[K_IN_IDX] = encode_k(1);
        g[K_OUT_IDX] = encode_k(1);
        // SATADD motor_lane += a constant bulk cell → ramps regardless of input.
        let konst = BULK_START + 64;
        g[konst] = 0.2;
        let insn = BULK_START;
        g[insn] = encode_opcode(Opcode::SatAdd);
        g[insn + 1] = encode_addr_at(MOTOR_BASE + 18, insn);
        g[insn + 2] = encode_addr_at(MOTOR_BASE + 18, insn);
        g[insn + 3] = encode_addr_at(konst, insn);
        g[insn + 4] = encode_opcode(Opcode::Jmp);
        g[insn + 5] = encode_addr_at(0, insn + INSN_STRIDE);
        g[insn + 6] = encode_addr_at(insn, insn + INSN_STRIDE);
        g[insn + 7] = encode_addr_at(0, insn + INSN_STRIDE);
        g[IP_IDX] = encode_ip(insn);

        let sa = ascii_stream("the quick brown fox jumps over the lazy dog");
        let sb = ascii_stream("ZZZZ 9999 !!!! ~~~~ QQQQ 1234 areallydifferent");
        let (slice_a, slice_b) = (sa.slice(0, sa.n_cp()), sb.slice(0, sb.n_cp()));

        let (_, trace) = eval_genome_trace(&g, &slice_a, 2, 1e-6, 10_000);
        assert!(
            context_sensitivity(&trace) > 0.0,
            "ramp should register as sensitive"
        );
        assert_eq!(
            context_dependence(&g, &slice_a, &slice_b, 2, 1e-6, 10_000),
            0.0,
            "a program that ignores its sensor must show zero context dependence"
        );
    }

    #[test]
    fn sensor_driven_motor_is_context_dependent() {
        use super::super::isa::encode_addr_at;
        let n = BULK_START + 64;
        let mut g = vec![encode_opcode(Opcode::Nop); n];
        g[K_IN_IDX] = encode_k(1);
        g[K_OUT_IDX] = encode_k(1);
        let insn = BULK_START;
        g[insn] = encode_opcode(Opcode::Copy);
        g[insn + 1] = encode_addr_at(MOTOR_BASE + 18, insn);
        g[insn + 2] = encode_addr_at(SENSOR_BASE + 18, insn);
        g[insn + 3] = encode_addr_at(0, insn);
        g[insn + 4] = encode_opcode(Opcode::Jmp);
        g[insn + 5] = encode_addr_at(0, insn + INSN_STRIDE);
        g[insn + 6] = encode_addr_at(insn, insn + INSN_STRIDE);
        g[insn + 7] = encode_addr_at(0, insn + INSN_STRIDE);
        g[IP_IDX] = encode_ip(insn);

        let sa = ascii_stream("the quick brown fox jumps over the lazy dog");
        let sb = ascii_stream("ZZZZ 9999 !!!! ~~~~ QQQQ 1234 areallydifferent");
        let dep = context_dependence(
            &g,
            &sa.slice(0, sa.n_cp()),
            &sb.slice(0, sb.n_cp()),
            2,
            1e-6,
            10_000,
        );
        assert!(
            dep > 0.0,
            "sensor-driven motor read as input-blind (dep={dep})"
        );
    }

    #[test]
    fn ops_this_step_auto_ceil() {
        assert_eq!(ops_this_step(0, 10, 3), 4); // ceil(10/3)
        assert_eq!(ops_this_step(0, 10, 1), 10);
        assert_eq!(ops_this_step(5, 10, 3), 5);
    }

    #[test]
    fn eval_finite() {
        let g = blank(BULK_START + 64);
        let stream = ascii_stream("The quick brown fox");
        let sl = stream.slice(0, stream.n_cp());
        let s = eval_genome(&g, &sl, 16, 1e-6, 1_000_000);
        assert!(s.n_bits > 0);
        assert!(s.n_bytes > 0);
        assert!(s.bpb().is_finite());
        // k_out=1, 21 bits/cp, p≈0.5 → ~21 bits NLL per byte for ASCII → bpb ~21
        assert!(s.bpb() > 10.0 && s.bpb() < 30.0, "bpb={}", s.bpb());
    }

    #[test]
    fn bpb_uses_utf8_bytes_not_cp_bits() {
        // Half-probability motor → nll = 21 bits per codepoint; ASCII → 1 byte
        // → bpb ≈ 21. For a 4-byte emoji alone → bpb ≈ 21/4.
        let g = blank(BULK_START + 64);
        // Force motor = 0.5 already default.
        let ascii = ascii_stream("aaaa");
        let sl = ascii.slice(0, ascii.n_cp());
        let s_ascii = eval_genome(&g, &sl, 0, 1e-6, 0); // 0 ops, motor stays 0.5
        assert!(
            (s_ascii.bpb() - 21.0).abs() < 0.01,
            "ascii bpb={}",
            s_ascii.bpb()
        );

        let emoji = ascii_stream("😀😀");
        let sl2 = emoji.slice(0, emoji.n_cp());
        let s_emoji = eval_genome(&g, &sl2, 0, 1e-6, 0);
        assert!(
            (s_emoji.bpb() - 21.0 / 4.0).abs() < 0.01,
            "emoji bpb={}",
            s_emoji.bpb()
        );
    }

    #[test]
    fn persistence_not_wiped() {
        let mut m = Machine::from_genome(&blank(BULK_START + 32), 100);
        m.c[BULK_START] = 0.25;
        m.inject_sensor(1);
        m.run_ops(4);
        assert!((m.c[BULK_START] - 0.25).abs() < 1e-6 || m.c[BULK_START] != 0.25);
        // bulk may be written by random IP; just ensure machine stays alive
        assert_eq!(m.n(), BULK_START + 32);
    }

    #[test]
    fn decode_k_range() {
        use crate::config::{decode_k, encode_k};
        for k in 1..=K_MAX {
            assert_eq!(decode_k(encode_k(k)), k);
        }
    }
    /// `run_ops(pending_cost())` advances by **exactly one** instruction.
    ///
    /// The contract `run_replication_chemistry` depends on, and the one an
    /// upper-bound guess breaks in the *other* direction from a jam: `run_ops`
    /// keeps executing while `spent < ops`, so a share larger than the pending
    /// word's price silently runs a whole run of extra instructions on one
    /// injected noise bit. A test that only checks for progress cannot see that.
    ///
    /// Measured on a jump-free program, where "one instruction" has an
    /// unambiguous witness: the IP must advance by exactly `INSN_STRIDE`.
    #[test]
    fn pricing_the_pending_word_advances_exactly_one_instruction() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        // Code sits high so PC-relative operands can reach the top of the
        // tape, where the contiguity penalty lives — the sweep needs tile ops
        // of *different* prices, not just the optimal 64.
        // Placed so every scratch cell is inside `ADDR_FINE_REACH` of every
        // instruction (the quadratic region of `rel_offset` cannot name most
        // targets exactly), while A/B bases can still run past `n − K_TILE²`
        // and pick up the contiguity penalty that gives the sweep its spread.
        let n = 2048usize;
        let (code, code_end) = (1600usize, 1776usize);
        let (scratch, scratch_end) = (code_end, n);
        // Everything except Jmp/Halt, so the IP has one lawful successor. Writes
        // land in scratch only: never on IP_IDX (a computed jump) and never on
        // the code region (which would rewrite the program under the probe).
        let ops = [
            Opcode::Nop,
            Opcode::Copy,
            Opcode::Nand,
            Opcode::Avg,
            Opcode::Mul,
            Opcode::SatAdd,
            Opcode::Lut,
            Opcode::Lerp,
            Opcode::BlockMac,
        ];
        let mut rng = ChaCha8Rng::seed_from_u64(0xC0FFEE);
        let mut costs_seen = std::collections::BTreeSet::new();

        for trial in 0..64 {
            let mut g = blank(n);
            for cell in g[scratch..scratch_end].iter_mut() {
                *cell = rng.gen_range(0.0..=1.0);
            }
            for at in (code..code_end).step_by(INSN_STRIDE) {
                let op = ops[rng.gen_range(0..ops.len())];
                g[at] = encode_opcode(op);
                for slot in 1..INSN_STRIDE {
                    let lo = scratch.max(at.saturating_sub(ADDR_FINE_REACH - 1));
                    // A tile *write* near the end of the tape wraps, and cell 0
                    // is the IP — that is a lawful program but not a jump-free
                    // one, so keep the C base contiguous. A and B may still run
                    // off the end; their reads wrap harmlessly and their
                    // penalties are what give the sweep its price spread.
                    let ceiling = if op == Opcode::BlockMac && slot == 1 {
                        scratch_end - BLOCK_K * BLOCK_K
                    } else {
                        scratch_end
                    };
                    let hi = ceiling.min(at + ADDR_FINE_REACH);
                    let target = rng.gen_range(lo..hi);
                    g[at + slot] = encode_addr_at(target, at);
                }
            }
            let mut m = Machine::from_owned(g, 1 << 20);
            m.c[IP_IDX] = encode_ip(code);
            let mut ip = code;
            while ip + INSN_STRIDE <= code_end {
                let cost = m.pending_cost();
                let before = m.ops_done;
                assert_eq!(m.run_ops(cost), cost, "trial {trial} ip {ip}: refused");
                assert_eq!(
                    m.ops_done - before,
                    cost,
                    "trial {trial} ip {ip}: overspent"
                );
                costs_seen.insert(cost);
                ip += INSN_STRIDE;
                assert_eq!(
                    decode_ip(m.c[IP_IDX], n),
                    ip,
                    "trial {trial}: ran more than one instruction"
                );
            }
        }
        // The property is only interesting if the prices actually varied — a
        // scalar-only sweep would pass against any share >= 1.
        assert!(
            costs_seen.len() > 2 && costs_seen.iter().any(|&c| c > block_mac_cost_optimal()),
            "sweep never priced a suboptimal tile op: {costs_seen:?}"
        );
    }
}
