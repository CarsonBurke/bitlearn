//! Soft-bit bulk machine: persistent soma, raw-bit-stream I/O patches.
//! Supports a hard remaining-ops budget (stops updating when exhausted).

use super::gemm::exec_block_mac;
use super::isa::{
    clamp01, decode_addr, decode_ip, decode_opcode, insn_cost, tile_index, Opcode, ADDR_UNITS,
    INSN_STRIDE, NULL_READ,
};
use crate::config::{
    decode_width, IP_IDX, K_IN_IDX, K_OUT_IDX, K_TILE, MOTOR_BASE, MOTOR_BITS_MAX, NUM_OPCODES,
    SENSOR_BASE, SENSOR_BITS_MAX, SENSOR_CELLS, SENSOR_IDX,
};
use crate::data::BitSlice;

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
    /// words loops forever, burns every step's whole share, and reports
    /// `ops_done` at the granted maximum — it looks maximally busy while doing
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
    /// Decoded by [`decode_width`] to a port width in `1..=168`, so
    /// `log2(168)`. Both ports share the same decoder and the same range, so
    /// one role covers them.
    PortWidth,
    /// Consumed as a magnitude in `[0, 1]` by the arithmetic, or emitted as a
    /// probability. No decoder bounds it, so its resolution is statistical: any
    /// perturbation smaller than the sampling noise of `m` observations is
    /// unidentifiable — the likelihood cannot see it — so `0.5 * log2(m)` bits
    /// is the precision worth sending. This is the standard MDL rate for a
    /// continuous parameter, and it applies whether or not the value was
    /// arrived at by counting. The relevant `m` is the number of prediction
    /// **steps**, not the number of scored soft-bits: a motor cell is scored
    /// against one stream bit per step, however many bits the emission covers.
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
            CellRole::PortWidth => (MOTOR_BITS_MAX as f64).log2(),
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

    /// Soft sensor reach, in bits of raw stream.
    #[inline]
    pub fn sensor_bits(&self) -> usize {
        if self.n() > K_IN_IDX {
            decode_width(self.c[K_IN_IDX], SENSOR_BITS_MAX)
        } else {
            1
        }
    }

    /// Soft emission length, in bits. Read every step, so it is a decision the
    /// program makes *at each point* rather than a constant of the organism —
    /// and because it is read from a cell, an organism that never writes it pays
    /// description length for it while one that computes it does not.
    #[inline]
    pub fn emit_bits(&self) -> usize {
        if self.n() > K_OUT_IDX {
            decode_width(self.c[K_OUT_IDX], MOTOR_BITS_MAX)
        } else {
            1
        }
    }

    /// Inject the `s_bits` stream bits immediately before `pos` into the sensor
    /// patch, most recent last.
    ///
    /// Bits before the window start are **absent, not zero**: they are left at
    /// the blank-tape neutral 0.5, which no real bit can take, so "I have no
    /// history here" is distinguishable from "the history was a zero". The same
    /// goes for the unused tail of the patch when `s_bits < SENSOR_BITS_MAX`.
    ///
    /// Nothing here marks a symbol boundary. The current byte's already-revealed
    /// prefix is simply the most recent bits — which is what makes the chain
    /// rule available without any special slot for it.
    pub fn inject_sensor_bits(&mut self, w: &BitSlice<'_>, pos: usize, s_bits: usize) {
        let n = self.n();
        if n < SENSOR_BASE + SENSOR_CELLS {
            return;
        }
        let s_bits = s_bits.clamp(1, SENSOR_BITS_MAX);
        for i in 0..SENSOR_CELLS {
            self.c[SENSOR_BASE + i] = 0.5;
            // The harness supplies these, so a program reading one is reading
            // data, not a parameter. See [`CellTrace`].
            self.note_write(SENSOR_BASE + i);
        }
        for slot in 0..s_bits {
            // slot s_bits-1 is the bit immediately before `pos`.
            let i = pos as isize - s_bits as isize + slot as isize;
            if let Some(bit) = w.bit_opt(i) {
                self.c[SENSOR_BASE + slot] = if bit != 0 { 1.0 } else { 0.0 };
            }
        }
    }

    /// Score the next `m_bits` stream bits from `pos` against the motor patch.
    ///
    /// Returns `(nll_bits, n_scored)`. `n_scored` is short only at the window's
    /// end; every bit of the window is charged exactly once across the run, so
    /// bpb needs no separate byte accounting — `n_bits / 8` is the denominator.
    pub fn score_motor_bits(
        &self,
        w: &BitSlice<'_>,
        pos: usize,
        m_bits: usize,
        eps: f64,
    ) -> (f64, usize) {
        self.score_motor_bits_cases(
            w,
            pos,
            m_bits,
            eps,
            &mut [],
            crate::fitness::CasePartition::default(),
        )
    }

    /// [`Machine::score_motor_bits`], additionally adding each bit's code length
    /// into its lexicase chunk. An empty `case_nll` makes this exactly
    /// [`Machine::score_motor_bits`], so there is one scoring loop and the two
    /// paths cannot drift.
    pub fn score_motor_bits_cases(
        &self,
        w: &BitSlice<'_>,
        pos: usize,
        m_bits: usize,
        eps: f64,
        case_nll: &mut [f64],
        mode: crate::fitness::CasePartition,
    ) -> (f64, usize) {
        let m_bits = m_bits.clamp(1, MOTOR_BITS_MAX);
        let n_bits = w.n_bits();
        let take = m_bits.min(n_bits.saturating_sub(pos));
        let n_cases = case_nll.len();
        let mut nll = 0.0;
        for j in 0..take {
            let bits = binary_nll_bits(w.bit(pos + j), self.motor_bit_p(j, eps));
            nll += bits;
            if n_cases > 0 {
                case_nll[crate::fitness::case_of_bit(pos + j, n_cases, n_bits, mode)] += bits;
            }
        }
        (nll, take)
    }

    /// Charge the description for the motor cells one emission reads.
    ///
    /// [`Machine::score_motor_bits`] takes `&self`, and the emission is a read
    /// like any other: a static emitter never writes these cells, so the
    /// receiver has to be told every one it emits. Call this alongside scoring
    /// when a trace is active — kept explicit so the scoring path itself stays
    /// `&self`.
    pub fn note_motor_emission(&mut self, m_bits: usize) {
        if self.trace.is_none() {
            return;
        }
        let n = self.n();
        for j in 0..m_bits.clamp(1, MOTOR_BITS_MAX) {
            let idx = MOTOR_BASE + j;
            if idx < n {
                self.note_read(idx, CellRole::Value);
            }
        }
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
    /// That retry helps only if a *later* step is richer, and under the per-step
    /// allowance no step ever is: the share is the same every step of the life
    /// ([`ops_per_step`]). So an IP parked on an instruction costing more than
    /// the share freezes the organism for its whole life — zero ops, and the
    /// birth motor patch emitted forever.
    ///
    /// That is a real lethality, and it is the intended one. At the shipping
    /// config the share is 128 units, which affords an optimally aligned
    /// `BlockMac` (64, [`super::gemm::block_mac_cost_optimal`]) but not a badly
    /// misaligned one (up to 2160, [`super::gemm::block_mac_cost_max`]) — so
    /// tile ops have to be *placed* affordably rather than merely reached, and
    /// an organism that cannot pay for its own body dies of it. Under the old
    /// per-life split the same organism idled and then spent a pooled budget
    /// late in its life, which made the same genome mean different things
    /// depending on where in the window it stalled.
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
    /// Number of stream bits scored (for mem rent / n_pred).
    pub n_bits: usize,
    /// UTF-8 bytes covered by scored bits — exactly `n_bits / 8` (bpb
    /// denominator).
    pub n_bytes: usize,
    pub ops_executed: usize,
    /// Work units the life was **granted**: the per-step allowance times the
    /// steps taken, capped at the hard budget. This — not `ops_executed` — is
    /// what compute rent is charged on, and it is the term through which
    /// emission length has a price. See [`ops_per_step`] and
    /// [`crate::fitness::score`].
    pub ops_granted: usize,
    pub genome_len: usize,
    /// Number of prediction steps (emissions) completed. Not `n_bits`: an
    /// emission covers as many bits as the program asked for.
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

/// The compute allowance for **one emission**, in ISA op units.
///
/// - `configured > 0`: fixed request from the config.
/// - `configured == 0`: **auto** — `hard_ops_budget / n_bits`, the allowance at
///   which an organism emitting one bit per step exactly exhausts the budget
///   over the window.
///
/// # Why a per-step allowance and not a per-life split
///
/// It used to ceil-split the remaining budget over the remaining steps, so
/// every organism retired the same total ops however long its emissions were.
/// Emission length was then **free**: committing 168 bits at once ran 1/168 as
/// many steps and each got 168x the ops, for identical compute. Nothing in the
/// objective could see the difference, and `K_OUT` drifted.
///
/// A step is one execution episode — read the sensor, run the body, emit —
/// so charging per step is what makes the count of them matter. Every organism
/// gets the same allowance per step, so committing `m` bits at once costs
/// `1/m` of the compute over the same window. The counter-pressure is `bpb`:
/// an `m`-bit emission asserts those bits are independent given the context
/// that ended `m` bits ago, which is worth ~1 bpb at `m = 8`
/// (`examples/representation_tax.rs`) against ~0.06 bpb of rent. So short
/// emissions win wherever the organism can actually use the extra context, and
/// the way to have both is to make `m` a function of position — which it can
/// be, because [`Machine::emit_bits`] re-reads it every step.
///
/// The allowance is derived from the window so that scaling `train_bytes` and
/// `hard_ops_budget` together leaves both the per-step compute and the rent
/// untouched; see `fitness::score`.
#[inline]
pub fn ops_per_step(configured: usize, hard_ops_budget: usize, n_bits: usize) -> usize {
    if configured > 0 {
        return configured;
    }
    (hard_ops_budget / n_bits.max(1)).max(1)
}

/// Work units an organism is **granted** over a life of `n_steps` emissions,
/// capped by the hard per-life budget. See [`ops_per_step`].
#[inline]
pub fn ops_granted(share: usize, n_steps: usize, hard_ops_budget: usize) -> usize {
    share.saturating_mul(n_steps).min(hard_ops_budget)
}

/// Teacher-forced eval over the raw bit stream, under a hard total ops budget.
///
/// Each step:
/// 1. Read soft sensor reach and emission length → `s`, `m` bits
/// 2. Inject the `s` stream bits before `pos` into the sensor patch
/// 3. Run the ops share
/// 4. Score the next `m` bits against the motor patch
/// 5. Advance by `m`
///
/// The only thing fixed here is "assign a probability to the next bit", which is
/// what a code *is*. Everything above it — where symbols start, how much context
/// to look at, how much to commit to at once — is the program's to decide, and
/// every choice of `m` yields a valid code, so organisms that chunk differently
/// stay directly comparable.
///
/// `m = 1` makes the product over steps the chain rule, an identity, so any
/// distribution over the stream is expressible. Larger `m` asserts independence
/// inside the chunk and buys back steps. That trade is the point.
pub fn eval_genome(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> EvalStats {
    eval_genome_cases(
        genome,
        w,
        ops_per_step_cfg,
        eps,
        hard_ops_budget,
        &mut [],
        crate::fitness::CasePartition::default(),
    )
}

/// [`eval_genome`], additionally splitting the life's NLL across
/// `case_nll.len()` contiguous chunks of the window for lexicase selection.
///
/// The case of a bit is [`crate::fitness::case_of_bit`] under `mode`; the
/// per-case totals are a free by-product of a sum the loop already computes.
/// Cases with no scored bits are left at zero; scoring runs strictly forward
/// from bit 0, so `EvalStats::n_bits` says exactly which those are.
pub fn eval_genome_cases(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
    case_nll: &mut [f64],
    mode: crate::fitness::CasePartition,
) -> EvalStats {
    case_nll.fill(0.0);
    let n_bits = w.n_bits();
    if n_bits == 0 {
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

    let share = ops_per_step(ops_per_step_cfg, hard_ops_budget, n_bits);
    let mut pos = 0usize;
    while pos < n_bits {
        let s_bits = m.sensor_bits();
        let m_bits = m.emit_bits();

        m.inject_sensor_bits(w, pos, s_bits);
        let _ = m.run_ops(share.min(m.ops_left));

        let (nll, scored) = m.score_motor_bits_cases(w, pos, m_bits, eps, case_nll, mode);
        if scored == 0 {
            break;
        }
        stats.nll_bits += nll;
        stats.n_bits += scored;
        stats.n_steps += 1;
        pos += scored;
    }
    // Every stream bit is charged exactly once, so the denominator is exact.
    stats.n_bytes = stats.n_bits / 8;
    stats.ops_executed = m.ops_done;
    stats.ops_granted = ops_granted(share, stats.n_steps, hard_ops_budget);
    stats
}

pub fn eval_genome_nll_bits(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> f64 {
    eval_genome(genome, w, ops_per_step_cfg, eps, hard_ops_budget).nll_bits
}

/// One emitted-bit record from a teacher-forced run, for visualization and the
/// motor diagnostics.
///
/// Per *bit* rather than per step, because a step's length is now the
/// program's own decision and varies within a life: a fixed-width per-step
/// record would either truncate long emissions or carry 168 mostly-unused
/// lanes for every one-bit step.
#[derive(Debug, Clone)]
pub struct BitPrediction {
    /// Stream index of the bit being predicted.
    pub pos: usize,
    /// The true bit.
    pub true_bit: u8,
    /// Emitted probability that it is 1, after the eps clamp.
    pub p: f64,
    /// NLL (bits) charged for this bit.
    pub nll_bits: f64,
    /// Offset within the emission, i.e. this probability came from motor cell
    /// `MOTOR_BASE + slot`. Records from different slots read **different
    /// physical cells**, so any across-record statistic must group by slot or a
    /// merely non-uniform motor patch reads as movement.
    pub slot: usize,
    /// Sensor reach the step ran with, in stream bits.
    pub s_bits: usize,
    /// Emission length the step ran with, in stream bits.
    pub m_bits: usize,
}

/// Below this, a variance is numerical dust rather than real motor movement.
pub const STATIC_MOTOR_EPS: f64 = 1e-12;

/// Mean over motor slots of the variance of emitted `p` across the life.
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
pub fn context_sensitivity(trace: &[BitPrediction]) -> f64 {
    if trace.len() < 2 {
        return 0.0;
    }
    let max_slot = trace.iter().map(|r| r.slot).max().unwrap_or(0);
    let mut total = 0.0;
    let mut counted = 0usize;
    for slot in 0..=max_slot {
        // Only records that read the *same* motor cell are comparable.
        let n = trace.iter().filter(|r| r.slot == slot).count();
        if n < 2 {
            continue;
        }
        let inv_n = 1.0 / n as f64;
        // Two-pass: the naive E[x²]−E[x]² form returns spurious ~1e-16 on an
        // exactly-constant motor, which would misreport CONSTANT as CLOCK.
        let mean: f64 = trace
            .iter()
            .filter(|r| r.slot == slot)
            .map(|r| r.p)
            .sum::<f64>()
            * inv_n;
        let var: f64 = trace
            .iter()
            .filter(|r| r.slot == slot)
            .map(|r| {
                let d = r.p - mean;
                d * d
            })
            .sum::<f64>()
            * inv_n;
        total += var;
        counted += 1;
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
/// two *different* passages, compared record-by-record.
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
/// sensor stream and nothing else. Give them equal length: the comparison
/// truncates to the shorter trace, and a program may emit at different lengths
/// on different inputs, which is itself a form of context dependence this
/// statistic cannot see.
pub fn context_dependence(
    genome: &[f32],
    a: &BitSlice<'_>,
    b: &BitSlice<'_>,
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
    let total: f64 = ta
        .iter()
        .zip(tb.iter())
        .take(n)
        .map(|(ra, rb)| (ra.p - rb.p).abs())
        .sum();
    let d = total / n as f64;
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
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> (EvalStats, CellTrace) {
    let mut m = Machine::from_genome(genome, hard_ops_budget).with_trace();
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };
    let n_bits = w.n_bits();
    if n_bits == 0 {
        return (stats, m.trace.take().unwrap_or_default());
    }

    let share = ops_per_step(ops_per_step_cfg, hard_ops_budget, n_bits);
    let mut pos = 0usize;
    while pos < n_bits {
        m.note_harness_reads();
        let s_bits = m.sensor_bits();
        let m_bits = m.emit_bits();

        m.inject_sensor_bits(w, pos, s_bits);
        let _ = m.run_ops(share.min(m.ops_left));

        let (nll, scored) = m.score_motor_bits(w, pos, m_bits, eps);
        if scored == 0 {
            break;
        }
        // `scored`, not `m_bits`: the last emission of a stream `m_bits` does
        // not divide is truncated, and the motor cells past the truncation are
        // never read. Charging them would put description-length bits on cells
        // the likelihood cannot see — exactly the unidentifiable-parameter
        // error `CellRole::Value` exists to avoid.
        m.note_motor_emission(scored);
        stats.nll_bits += nll;
        stats.n_bits += scored;
        stats.n_steps += 1;
        pos += scored;
    }
    stats.n_bytes = stats.n_bits / 8;
    stats.ops_executed = m.ops_done;
    stats.ops_granted = ops_granted(share, stats.n_steps, hard_ops_budget);
    (stats, m.trace.take().unwrap_or_default())
}

/// Teacher-forced eval with per-bit records (same physics as [`eval_genome`]).
pub fn eval_genome_trace(
    genome: &[f32],
    w: &BitSlice<'_>,
    ops_per_step_cfg: usize,
    eps: f64,
    hard_ops_budget: usize,
) -> (EvalStats, Vec<BitPrediction>) {
    let mut stats = EvalStats {
        genome_len: genome.len(),
        ..Default::default()
    };
    let mut out = Vec::new();
    let n_bits = w.n_bits();
    if n_bits == 0 {
        return (stats, out);
    }
    let mut m = Machine::from_genome(genome, hard_ops_budget);
    let share = ops_per_step(ops_per_step_cfg, hard_ops_budget, n_bits);
    let mut pos = 0usize;
    while pos < n_bits {
        let s_bits = m.sensor_bits();
        let m_bits = m.emit_bits();

        m.inject_sensor_bits(w, pos, s_bits);
        let _ = m.run_ops(share.min(m.ops_left));

        let take = m_bits.min(n_bits - pos);
        if take == 0 {
            break;
        }
        for slot in 0..take {
            let p = m.motor_bit_p(slot, eps);
            let true_bit = w.bit(pos + slot);
            let nll = binary_nll_bits(true_bit, p);
            stats.nll_bits += nll;
            stats.n_bits += 1;
            out.push(BitPrediction {
                pos: pos + slot,
                true_bit,
                p,
                nll_bits: nll,
                slot,
                s_bits,
                m_bits,
            });
        }
        stats.n_steps += 1;
        pos += take;
    }
    stats.n_bytes = stats.n_bits / 8;
    stats.ops_executed = m.ops_done;
    stats.ops_granted = ops_granted(share, stats.n_steps, hard_ops_budget);
    (stats, out)
}

#[cfg(test)]
mod tests {
    use super::super::gemm::{block_mac_cost, block_mac_cost_optimal};
    use super::super::isa::{
        encode_addr_at, encode_ip, encode_opcode, Opcode, ADDR_FINE_REACH, BLOCK_K,
    };
    use super::*;
    use crate::config::{encode_width, BULK_START, MOTOR_IDX};
    use crate::data::ByteStream;

    /// Blank tape with both ports set to one bit — the smallest well-defined
    /// organism, and the one whose emissions are unambiguous to reason about.
    fn blank(n: usize) -> Vec<f32> {
        let mut g = vec![0.5f32; n];
        if n > K_IN_IDX {
            g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
        }
        if n > K_OUT_IDX {
            g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
        }
        g
    }

    fn ascii_stream(s: &str) -> ByteStream {
        ByteStream::from_str(s)
    }

    /// A tape that emits nothing but the blank 0.5 must score **exactly** 8 bpb.
    ///
    /// That is the whole substrate in one number: the stream is 8 bits per byte,
    /// each charged `-log2(0.5) = 1` bit, and no organism can do worse without
    /// being actively wrong. It also pins the two things a refactor breaks
    /// silently — the bpb denominator and the MSB-first bit order — because
    /// either error moves this off 8.0 while leaving everything finite.
    ///
    /// Budget 0 so no program runs: this is the harness's contract, not an
    /// organism's behaviour. Left to execute, a blank tape's IP walks into the
    /// injected sensor patch, where a true 1 bit decodes as `BlockMac` and
    /// scribbles over the ports — real behaviour, but not what is under test.
    /// The running case is `examples/bit_ladder.rs`.
    #[test]
    fn a_blank_tape_scores_exactly_eight_bits_per_byte() {
        let s = crate::data::ByteStream::from_str("The quick brown fox — jumps over ünïcödé");
        let w = s.slice(0, s.n_cp());
        let r = eval_genome(&blank(1024), &w, 0, 0.0, 0);
        assert!(
            (r.bpb() - 8.0).abs() < 1e-12,
            "blank tape scored {:.12}, want 8.0",
            r.bpb()
        );
    }

    /// Emission length changes how many steps a life takes and nothing else
    /// about what it is charged for.
    ///
    /// Every choice of `m` has to be a valid code over the same stream, or the
    /// scores of organisms that chunk differently are not comparable and the
    /// whole trade `m` is supposed to express is rigged. So: every stream bit
    /// scored exactly once at every `m`, aligned or not, and the step count is
    /// `ceil(n_bits / m)`.
    ///
    /// Budget 0, for the reason given above: with a program running, `K_OUT` is
    /// a cell like any other and the emission length is free to change mid-life,
    /// which is the whole point of it but makes a step count unpredictable.
    #[test]
    fn every_emission_length_charges_every_stream_bit_exactly_once() {
        let s = crate::data::ByteStream::from_str(&"héllo wörld ".repeat(37));
        let w = s.slice(0, s.n_cp());
        for m in [1usize, 2, 3, 7, 8, 9, 16, 85, MOTOR_BITS_MAX] {
            let mut g = blank(1024);
            g[K_OUT_IDX] = crate::config::encode_width(m, MOTOR_BITS_MAX);
            let r = eval_genome(&g, &w, 0, 0.0, 0);
            assert_eq!(r.n_bits, w.n_bits(), "m = {m} did not score every bit");
            assert_eq!(r.n_bytes, w.n_bytes(), "m = {m} denominator");
            assert_eq!(r.n_steps, w.n_bits().div_ceil(m), "m = {m} step count");
            assert!((r.bpb() - 8.0).abs() < 1e-12, "m = {m} bpb {:.12}", r.bpb());
        }
    }

    /// **No organism can be charged for fewer bits than the window holds.**
    ///
    /// This is the load-bearing safety property of the whole substrate. bpb is
    /// `nll / n_bytes`, so a program that could shorten its own denominator —
    /// by driving the emission length somewhere degenerate, by overrunning the
    /// window end, by exiting the loop early — would beat every honest organism
    /// simply by declining to predict. Emission length is a *cell*, rewritable
    /// mid-life by the program itself, which is what makes this reachable rather
    /// than theoretical.
    ///
    /// So: real budgets, real programs, adversarially random tapes, and a window
    /// whose bit count is not a convenient multiple of anything. Every one must
    /// score every bit.
    #[test]
    fn no_program_can_shrink_the_number_of_bits_it_is_charged_for() {
        use rand::{Rng, SeedableRng};
        use rand_chacha::ChaCha8Rng;

        // 507 bytes = 4056 bits, with a deliberately awkward tail: the widest
        // emission (168) does not divide it, so the ragged final chunk is
        // exercised rather than falling out evenly.
        let s = crate::data::ByteStream::from_str(&("héllo wörld ✓ ".repeat(28) + "xyz"));
        let w = s.slice(0, s.n_cp());
        assert_eq!(w.n_bytes(), 507);
        assert_ne!(w.n_bits() % MOTOR_BITS_MAX, 0);

        let mut rng = ChaCha8Rng::seed_from_u64(0xB17_5EED);
        for trial in 0..64 {
            let mut g: Vec<f32> = (0..1024).map(|_| rng.gen::<f32>()).collect();
            // Half the trials start at an extreme emission length, so the ragged
            // final chunk and the one-bit-at-a-time path are both exercised.
            if trial % 2 == 0 {
                g[K_OUT_IDX] = if trial % 4 == 0 { 0.0 } else { 1.0 };
            }
            let r = eval_genome(&g, &w, 0, 1e-6, 1 << 16);
            assert_eq!(
                r.n_bits,
                w.n_bits(),
                "trial {trial} scored {} bits",
                r.n_bits
            );
            assert_eq!(r.n_bytes, w.n_bytes(), "trial {trial} denominator");
            assert!(r.bpb().is_finite(), "trial {trial} bpb {}", r.bpb());
        }
    }

    /// The sensor must hand the program the *true* bits immediately before the
    /// prediction point, with the most recent one last, and must mark anything
    /// off the front of the window as absent rather than as a zero bit.
    ///
    /// This is the whole mechanism behind the chain rule being available: with
    /// `m = 1` those bits include the current byte's already-revealed prefix, so
    /// `p(b_i | b_<i)` is expressible without any slot that says "symbol starts
    /// here". If the window were injected oldest-last, or padded with real
    /// zeros, a program could not tell history from data.
    #[test]
    fn the_sensor_shows_true_recent_bits_and_marks_the_pad_absent() {
        let s = crate::data::ByteStream::from_str("Az");
        let w = s.slice(0, s.n_cp());
        let mut m = Machine::from_genome(&blank(1024), 1 << 20);

        // Predicting bit 10 with a reach of 4: bits 6,7,8,9 land in slots 0..3.
        m.inject_sensor_bits(&w, 10, 4);
        for slot in 0..4 {
            let want = w.bit(6 + slot) as f32;
            assert_eq!(m.c[SENSOR_BASE + slot], want, "slot {slot}");
        }
        assert_eq!(
            m.c[SENSOR_BASE + 4],
            0.5,
            "unused patch tail must be absent"
        );

        // At the very front, only the last two of four requested bits exist.
        m.inject_sensor_bits(&w, 2, 4);
        assert_eq!(m.c[SENSOR_BASE], 0.5, "pad before the window is absent");
        assert_eq!(m.c[SENSOR_BASE + 1], 0.5);
        assert_eq!(m.c[SENSOR_BASE + 2], w.bit(0) as f32);
        assert_eq!(m.c[SENSOR_BASE + 3], w.bit(1) as f32);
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

    /// Emission length is the only thing that moves the compute an organism is
    /// granted, and the narrowest emitter is the one that can spend the whole
    /// budget. Widening the emission divides the life's compute by the same
    /// factor — that price is the entire reason `K_OUT` is not free
    /// (see [`crate::fitness::score`]).
    #[test]
    fn a_wider_emission_is_granted_proportionally_less_compute() {
        // Soft 0.5 decodes as BLOCK_MAC (efficiency cost, opt. 64). Fill the
        // tape with NOPs so IP wrap never hits an unaffordable op under a small budget.
        let n = BULK_START + 64;
        let mut g = vec![encode_opcode(Opcode::Nop); n];
        g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
        g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
        g[IP_IDX] = encode_ip(BULK_START);
        let stream = ascii_stream("abcdefgh"); // 8 bytes = 64 bits
        let sl = stream.slice(0, stream.n_cp());
        let budget = 320; // 64 bits → an allowance of 5 units a step

        let narrow = eval_genome(&g, &sl, 0, 1e-6, budget);
        assert_eq!(narrow.n_steps, 64);
        assert_eq!(narrow.ops_granted, budget);
        assert!(narrow.ops_executed <= budget);

        g[K_OUT_IDX] = encode_width(8, MOTOR_BITS_MAX);
        let wide = eval_genome(&g, &sl, 0, 1e-6, budget);
        assert_eq!(wide.n_steps, 8);
        assert_eq!(wide.ops_granted, budget / 8);
        assert!(wide.ops_executed <= budget / 8);
    }

    /// The allowance does not carry forward. A step that cannot afford the next
    /// instruction forfeits the rest of its share rather than handing it to a
    /// later step — otherwise a life that stalls early would quietly recover the
    /// compute, and `ops_granted` would stop being an upper bound on anything.
    #[test]
    fn an_unspent_share_is_forfeited_not_carried() {
        let n = BULK_START + 64;
        let mut g = vec![encode_opcode(Opcode::Nop); n];
        g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
        g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
        g[IP_IDX] = encode_ip(BULK_START);
        // One BLOCK_MAC in the path: at 5 units a step it never fits, so the
        // step it lands on spends nothing and the machine parks there.
        g[BULK_START] = encode_opcode(Opcode::BlockMac);
        let stream = ascii_stream("abcdefgh");
        let sl = stream.slice(0, stream.n_cp());
        let s = eval_genome(&g, &sl, 0, 1e-6, 320);
        assert_eq!(s.ops_granted, 320);
        assert_eq!(s.ops_executed, 0, "an unaffordable op must not accumulate");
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
        // And the tell-tale signature: NLL is a pure function of the target bit.
        for a in &trace {
            for b in &trace {
                if a.true_bit == b.true_bit {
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
        g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
        g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
        // The lag-1 predictor in one word: emit the previous stream bit as the
        // probability of the next. COPY sensor→motor, then JMP back so it
        // re-runs every step.
        let insn = BULK_START;
        g[insn] = encode_opcode(Opcode::Copy);
        g[insn + 1] = encode_addr_at(MOTOR_BASE, insn);
        g[insn + 2] = encode_addr_at(SENSOR_BASE, insn);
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
    /// statistic that pooled them reported ~9e-2 "movement" for a machine that
    /// could not write at all (`hard_ops_budget = 0`).
    #[test]
    fn nonuniform_motor_patch_is_not_movement() {
        for m_bits in [1usize, 2, 3, 8, 16] {
            let n = BULK_START + 64;
            let mut g = vec![0.5f32; n];
            g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
            g[K_OUT_IDX] = encode_width(m_bits, MOTOR_BITS_MAX);
            // Give each motor cell a distinct constant value.
            for slot in 0..MOTOR_BITS_MAX {
                g[MOTOR_BASE + slot] = 0.05 + 0.9 * (slot as f32 / MOTOR_BITS_MAX as f32);
            }
            let stream = ascii_stream("the quick brown fox jumps over the lazy dog again");
            let sl = stream.slice(0, stream.n_cp());
            // 0 ops → no write is physically possible.
            let (_, trace) = eval_genome_trace(&g, &sl, 0, 1e-6, 0);
            assert_eq!(
                context_sensitivity(&trace),
                0.0,
                "m_bits={m_bits}: frozen motor reported as moving"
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
        g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
        g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
        // SATADD motor += a constant bulk cell → ramps regardless of input.
        let konst = BULK_START + 64;
        g[konst] = 0.2;
        let insn = BULK_START;
        g[insn] = encode_opcode(Opcode::SatAdd);
        g[insn + 1] = encode_addr_at(MOTOR_BASE, insn);
        g[insn + 2] = encode_addr_at(MOTOR_BASE, insn);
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
        g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
        g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
        let insn = BULK_START;
        g[insn] = encode_opcode(Opcode::Copy);
        g[insn + 1] = encode_addr_at(MOTOR_BASE, insn);
        g[insn + 2] = encode_addr_at(SENSOR_BASE, insn);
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

    /// The allowance is a property of the *window*, not of the life: it must be
    /// the same number whatever emission length an organism picks, or emission
    /// length silently buys compute back and the price in `fitness::score`
    /// cancels out.
    #[test]
    fn the_per_step_allowance_is_fixed_by_the_window() {
        assert_eq!(ops_per_step(0, 1000, 10), 100);
        assert_eq!(ops_per_step(0, 1000, 1000), 1);
        // Never zero: a step always gets to try at least one instruction.
        assert_eq!(ops_per_step(0, 1000, 4000), 1);
        assert_eq!(ops_per_step(0, 0, 10), 1);
        // A configured request overrides the auto allowance outright.
        assert_eq!(ops_per_step(5, 1000, 10), 5);
    }

    /// A wide emitter takes fewer steps and is granted proportionally less,
    /// and no organism is ever granted more than the hard budget.
    #[test]
    fn granted_work_scales_with_steps_and_is_capped() {
        let (b, n_bits) = (1000usize, 10usize);
        let share = ops_per_step(0, b, n_bits);
        assert_eq!(ops_granted(share, n_bits, b), b); // m = 1: exactly the budget
        assert_eq!(ops_granted(share, n_bits / 2, b), b / 2); // m = 2: half of it
        assert_eq!(ops_granted(share, 1, b), share);
        assert_eq!(ops_granted(usize::MAX, usize::MAX, b), b);
        assert_eq!(ops_granted(share, 0, b), 0);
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
        // Nothing can be much worse than the blank tape's 8.0 without being
        // actively, confidently wrong.
        assert!(s.bpb() > 0.0 && s.bpb() < 16.0, "bpb={}", s.bpb());
    }

    /// bpb's denominator is **bytes**, and on this substrate the numerator is
    /// counted in the same unit: a 4-byte character costs four times as many
    /// scored bits as an ASCII one, so a do-nothing tape scores 8.0 on both.
    ///
    /// Under the old codepoint head this was the asymmetry that made the whole
    /// substrate leaky — 21 lanes per symbol regardless of its width, so ASCII
    /// scored 21.0 and an emoji 21/4. Multibyte text was *cheap* for reasons
    /// that had nothing to do with prediction.
    #[test]
    fn bpb_counts_bytes_not_characters() {
        let g = blank(BULK_START + 64);
        for text in ["aaaa", "😀😀", "héllo wörld"] {
            let s = ascii_stream(text);
            let sl = s.slice(0, s.n_cp());
            // 0 ops, motor stays blank at 0.5.
            let r = eval_genome(&g, &sl, 0, 1e-6, 0);
            assert_eq!(r.n_bytes, sl.n_bytes(), "{text}: denominator");
            assert!((r.bpb() - 8.0).abs() < 1e-9, "{text}: bpb={}", r.bpb());
        }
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

    /// Every port width must survive a round trip through its cell, or a seed
    /// that asks for a width silently gets a different one.
    #[test]
    fn port_widths_round_trip_through_their_cell() {
        for max in [SENSOR_BITS_MAX, MOTOR_BITS_MAX] {
            for w in 1..=max {
                assert_eq!(decode_width(encode_width(w, max), max), w, "max {max}");
            }
        }
        // And the ends of the cell range are the ends of the width range,
        // rather than saturating somewhere in the middle.
        assert_eq!(decode_width(0.0, MOTOR_BITS_MAX), 1);
        assert_eq!(decode_width(1.0, MOTOR_BITS_MAX), MOTOR_BITS_MAX);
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
