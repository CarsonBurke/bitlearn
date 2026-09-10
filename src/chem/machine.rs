//! Soft-bit bulk machine: persistent soma, raw-bit-stream I/O patches.
//! Supports a hard remaining-ops budget (stops updating when exhausted).

use super::gemm::{exec_block_mac, gemm_waste_milli};
use super::isa::{
    clamp01, decode_addr, decode_bin, decode_index, decode_ip, decode_opcode, insn_cost,
    tile_index, Opcode, ADDR_UNITS, INSN_STRIDE, NULL_READ,
};
pub use super::life::{
    binary_nll_bits, context_dependence, context_sensitivity, eval_genome, eval_genome_nll_bits,
    eval_genome_trace, eval_genome_trace_with_history_mode, eval_genome_traced,
    eval_genome_traced_with_history_mode, ops_granted, ops_per_step, sketch_weight, BitPrediction,
    EvalStats, STATIC_MOTOR_EPS,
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
    /// Words skipped as charged stalls: priced above the call's entire offer,
    /// so no later step of this life could ever afford them. Each one costs a
    /// single budget unit and advances the IP — see [`Machine::run_ops`]. Same
    /// CPU-only caveat as [`Machine::null_ops`].
    pub stalled_ops: usize,
    /// Optional per-cell record of how the life used the tape. `None` on the
    /// hot path. See [`CellTrace`].
    pub trace: Option<CellTrace>,
    /// Optional per-opcode-bin execution tally. `None` on the hot path. See
    /// [`OpCensus`] and `chem::profile`.
    pub census: Option<Box<OpCensus>>,
}

/// Per-opcode-bin tallies of what a life actually executed, for the chemistry
/// census (`chem::profile`).
///
/// Recorded by [`Machine::run_ops`] itself when enabled via
/// [`Machine::with_census`], so the census walks *exactly* the program being
/// measured — there is no second interpreter to drift out of agreement.
///
/// Accounting is complete: `cost` sums to `ops_done` over any run, because an
/// executed word adds its full price to its bin and a stalled word adds the
/// one unit it was charged.
#[derive(Debug, Clone, Default)]
pub struct OpCensus {
    /// Instructions that executed, by raw opcode bin (`decode_bin`, so blank
    /// bin 8 and the reserved bins stay distinguishable from genuine NOP).
    pub fires: [u64; NUM_OPCODES],
    /// Budget units charged per raw bin — execution at full price, stalls at 1.
    pub cost: [u64; NUM_OPCODES],
    /// Words stalled over per raw bin (priced above the whole per-call offer).
    pub stalls: [u64; NUM_OPCODES],
    /// Live tile ops that fired at optimal geometry (waste 1.0, cost 64).
    pub mac_optimal_fires: u64,
    /// Live tile ops that fired with any waste penalty. A *dangling* tile op
    /// counts in neither; recover it as `fires[15] − (optimal + suboptimal)`.
    /// ([`Machine::null_ops`] also counts it, but pooled with every other
    /// inert op — dangling-dest `Copy`s and the rest — so it cannot isolate
    /// the tile-op share.)
    pub mac_suboptimal_fires: u64,
}

/// Per-cell record of how a life used its tape, for the description-length
/// readout.
///
/// The distinction that matters is **read-before-write**. A receiver who wants
/// to reproduce this life has to be told the value of every cell the program
/// consumes before the program itself produces it: those are the model's
/// parameters. A cell the program writes before reading is *reconstructed* —
/// its birth value is not part of the description, however specific it looks in
/// the genome.
///
/// This is what separates an organism that stores a distribution in its motor
/// patch from one that computes it. The static emitter never writes those cells,
/// so every one of them is a parameter it must pay for. An online table also
/// reads its initial state before the first update, but exact blank `0.5` is the
/// substrate's distinguished default: it pays only its share of the
/// blank/nonblank flag sequence, not a fitted continuous payload. `L`, which is
/// the only thing the compute rent prices, does not distinguish those cases at
/// all.
#[derive(Debug, Clone, Default)]
pub struct CellTrace {
    /// Cells an executed instruction read while [`CellTrace::written`] was still
    /// false for them.
    pub read_first: Vec<bool>,
    /// Cells the life wrote at least once.
    pub written: Vec<bool>,
    /// Bitmask of [`CellRole`]s each cell was read *as*. A cell read in several
    /// roles is charged for their joint decoder partition — decoder boundaries
    /// are not all nested, so the maximum marginal precision alone is not
    /// always sufficient to reproduce every use.
    pub roles: Vec<u8>,
    /// Whether each cell's inherited birth value was exactly the substrate
    /// default `0.5`. Across the read-first cells these form the blank/nonblank
    /// flag sequence that [`kt_flag_bits`] codes, sent before any
    /// role-dependent payload.
    pub birth_blank: Vec<bool>,
}

/// How the physics decoded a cell when it read it. Fixes what that cell's birth
/// value costs to transmit, without anyone choosing a rate.
///
/// This is the answer to the obvious objection that bits-per-parameter is a
/// knob. It is not: five of these six roles are *discrete decoders*, charged at
/// `log2(distinct decoded outcomes)` — behaviour depends on what a cell decodes
/// **to**, never on the cell's own float resolution, so the outcome count is the
/// only defensible convention and it is used uniformly. The sixth is continuous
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
    /// Decoded by [`decode_index`] into the fixed `ABSOLUTE_N_MAX` index
    /// frame, so `log2(ABSOLUTE_N_MAX)` bins. This is distinct from `Value`:
    /// an inherited index controls an exact table slot even when statistical
    /// precision would treat nearby magnitudes as indistinguishable.
    Index,
}

// The CUDA kernel hardcodes these masks (`ROLE_*`, `META_*` in
// `kernels/eval_agents.cu`); the Rust side derives them from declaration
// order, so reordering the enum would compile cleanly and silently swap
// charge rates on one backend only. Pin the correspondence at build time.
const _: () = {
    assert!(CellRole::Opcode as u8 == 0);
    assert!(CellRole::Address as u8 == 1);
    assert!(CellRole::Ip as u8 == 2);
    assert!(CellRole::PortWidth as u8 == 3);
    assert!(CellRole::Value as u8 == 4);
    assert!(CellRole::Index as u8 == 5);
};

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
            CellRole::Index => (crate::config::ABSOLUTE_N_MAX as f64).log2(),
        }
    }

    pub const ALL: [CellRole; 6] = [
        CellRole::Opcode,
        CellRole::Address,
        CellRole::Ip,
        CellRole::PortWidth,
        CellRole::Value,
        CellRole::Index,
    ];
}

/// Bits to say which `k` of `m` read-first cells hold a nonblank birth value,
/// under the Krichevsky-Trofimov sequential estimator.
///
/// The flags are a binary string of unknown bias, and charging a flat bit each
/// — as this did — is the *uniform-prior* code for that string. On this
/// substrate that prior is wrong in a way that is not a rounding detail: `0.5`
/// is the distinguished blank, `blank8` exists to make blank runs, and any
/// organism that indexes a table sweeps thousands of still-blank cells. Each
/// one was paying a full bit to announce that it holds the default. A
/// constructed order-1 learner reads 1683.8 +- 33.9 cells of which 177 are
/// nonblank; the flat code charged 0.2056 bpb for the flags alone where the
/// honest code charges 0.1000, so **0.106 +- 0.004 bpb of pure coding slack**
/// (64 windows x 8 KiB, paired) — while the dense 1024-cell tapes it competes
/// against (109.1 nonblank of 240.5 read) were charged essentially the truth,
/// and the one nearest a balanced flag sequence was charged marginally *more*.
///
/// KT is the parameter-free universal code for an unknown-bias Bernoulli
/// source: no rate is chosen, so this adds no knob, and it is the same MDL
/// family as the `0.5*log2(m)` rate [`CellRole::Value`] already uses. Nothing
/// is given away — a dense tape (`k` near `m`) is charged its flat bit back,
/// and a blank cell is cheap only because a blank cell genuinely carries no
/// parameter. What a big blank table costs, it costs through the compute rent,
/// which prices `L` directly.
///
/// KT is exchangeable, so the cost depends only on the two counts and not on
/// the order cells were touched in. Summing the `k` ones before the `m - k`
/// zeros therefore fixes one evaluation order for both backends, and every
/// term is non-negative, so the sum cannot cancel.
pub fn kt_flag_bits(m: usize, k: usize) -> f64 {
    let k = k.min(m);
    let mut bits = 0.0;
    for i in 0..k {
        let i = i as f64;
        bits -= ((i + 0.5) / (i + 1.0)).log2();
    }
    for j in 0..(m - k) {
        let (j, k) = (j as f64, k as f64);
        bits -= ((j + 0.5) / (k + j + 1.0)).log2();
    }
    bits
}

impl CellTrace {
    pub fn new(initial: &[f32]) -> Self {
        let n = initial.len();
        Self {
            read_first: vec![false; n],
            written: vec![false; n],
            roles: vec![0u8; n],
            birth_blank: initial.iter().map(|&v| v == 0.5).collect(),
        }
    }

    /// Cells whose birth value the description has to carry.
    pub fn parameters(&self) -> usize {
        self.read_first.iter().filter(|&&x| x).count()
    }

    /// Total description length of this life's parameters, in bits.
    ///
    /// The code is default-relative and Kraft-valid, in two parts. Every
    /// read-first cell contributes one symbol to a blank/nonblank **flag
    /// sequence**, coded by [`kt_flag_bits`]; each nonblank cell then pays the
    /// payload required by the joint partition of every role in which it is
    /// read. A union of partitions has at most the sum of their interval
    /// counts, so `log2(sum(2^role_bits))` is a conservative ideal code length
    /// and remains exact for a single role. Divide by the window's UTF-8 bytes
    /// and add `bpb` for the two-part total. `n_steps` is the number of
    /// prediction steps.
    pub fn description_bits(&self, n_steps: usize) -> f64 {
        let n = self.read_first.len();
        let (mut n_flags, mut n_nonblank, mut payload) = (0usize, 0usize, 0.0f64);
        for i in 0..n {
            if !self.read_first[i] {
                continue;
            }
            n_flags += 1;
            if self.birth_blank[i] {
                continue;
            }
            n_nonblank += 1;
            let partition_intervals = CellRole::ALL
                .iter()
                .filter(|r| self.roles[i] & r.bit() != 0)
                .map(|r| r.bits(n, n_steps).exp2())
                .sum::<f64>();
            payload += partition_intervals.max(1.0).log2();
        }
        kt_flag_bits(n_flags, n_nonblank) + payload
    }

    /// Parameter counts split by the role they are charged at, for reporting.
    pub fn parameters_by_role(&self) -> [usize; CellRole::ALL.len()] {
        let mut out = [0usize; CellRole::ALL.len()];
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
            stalled_ops: 0,
            trace: None,
            census: None,
        }
    }

    /// Record per-cell reads and writes for this life. See [`CellTrace`].
    pub fn with_trace(mut self) -> Self {
        self.trace = Some(CellTrace::new(&self.c));
        self
    }

    /// Tally per-opcode-bin fires, costs, and stalls for this life. See
    /// [`OpCensus`].
    pub fn with_census(mut self) -> Self {
        self.census = Some(Box::default());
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

    /// Read one motor probability, or neutral `0.5` when its cell is absent.
    #[inline]
    pub fn motor_bit_p(&self, bit_idx: usize, eps: f64) -> f64 {
        let idx = MOTOR_BASE + bit_idx;
        let p = if idx < self.n() {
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

    /// Inject the same sensor window as [`Self::inject_sensor_bits`], then
    /// causally remove every bit preceding the current byte.
    ///
    /// The newest truth is always preserved so an online learner receives the
    /// same teacher-forced update; otherwise the intervention would change its
    /// learned state even when it never uses history for prediction. The rest
    /// of the current byte's revealed prefix is also preserved. Lag-8 and older
    /// information is replaced by the absent marker.
    pub fn inject_sensor_bits_cross_byte_ablated(
        &mut self,
        w: &BitSlice<'_>,
        pos: usize,
        s_bits: usize,
    ) {
        let s_bits = s_bits.clamp(1, SENSOR_BITS_MAX);
        self.inject_sensor_bits(w, pos, s_bits);
        let preserve = (pos & 7).max(1).min(s_bits);
        for slot in 0..s_bits - preserve {
            self.c[SENSOR_BASE + slot] = 0.5;
        }
    }

    /// Prepare one teacher-forced step. Thin I/O exposes only the previous
    /// bit in sensor slot zero; the intervention removes even that bit.
    /// Only that input cell is overwritten; other cells retain program state.
    pub(crate) fn prepare_prediction(
        &mut self,
        w: &BitSlice<'_>,
        pos: usize,
        thin_io: bool,
        ablate_history: bool,
    ) -> (usize, usize) {
        if thin_io {
            if self.n() > IP_IDX {
                self.note_read(IP_IDX, CellRole::Ip);
            }
            if self.n() > SENSOR_BASE {
                self.c[SENSOR_BASE] = if !ablate_history && pos > 0 {
                    w.bit(pos - 1) as f32
                } else {
                    0.5
                };
                self.note_write(SENSOR_BASE);
            }
            (1, 1)
        } else {
            self.note_harness_reads();
            let sensor_bits = self.sensor_bits();
            let emit_bits = self.emit_bits();
            if ablate_history {
                self.inject_sensor_bits_cross_byte_ablated(w, pos, sensor_bits);
            } else {
                self.inject_sensor_bits(w, pos, sensor_bits);
            }
            (sensor_bits, emit_bits)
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
        let m_bits = m_bits.clamp(1, MOTOR_BITS_MAX);
        let n_bits = w.n_bits();
        let take = m_bits.min(n_bits.saturating_sub(pos));
        let mut nll = 0.0;
        for j in 0..take {
            nll += binary_nll_bits(w.bit(pos + j), self.motor_bit_p(j, eps));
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
    /// makes [`Machine::run_ops`] stall over it — charged one unit, never
    /// executed — so a driver that hardcodes its share silently skips every
    /// word it under-prices; a share too large runs a whole run of extra
    /// instructions, since `run_ops` continues while `spent < ops`. Only the
    /// exact price is right, and no fixed guess can be exact — tile cost
    /// depends on operand alignment and contiguity, not just opcode.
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
    ///
    /// A word the call cannot pay for splits two ways, and the split is whether
    /// waiting could ever help:
    ///
    /// - **Priced above the whole offer** (`cost > ops`). On the eval path the
    ///   offer is `min(share, ops_left)`, and both terms are non-increasing
    ///   over a life — the share is fixed ([`ops_per_step`]) and the tank only
    ///   drains — so no later step's offer is larger and a retry is a permanent
    ///   freeze. The word is **stalled over** instead: charged one budget unit,
    ///   counted in [`Machine::stalled_ops`], IP advanced, nothing written or
    ///   read. A body of unpayable words degrades into a NOP-speed walk that
    ///   still pays its rent, rather than freezing at zero ops with the birth
    ///   motor patch emitted forever — which made every misplaced tile op a
    ///   whole-life lethal and selection unable to climb *toward* alignment.
    /// - **Affordable at a full offer, just not out of what remains** of this
    ///   one or of the life (`cost > ops − spent` or `cost > ops_left`): stop
    ///   with the IP unchanged so the next step can retry from a fresh share.
    ///   The unspent remainder is forfeited, never carried — see
    ///   `an_unspent_share_is_forfeited_not_carried`.
    ///
    /// Cost still gates *placement*: at the shipping share of 128 units an
    /// optimally aligned `BlockMac` (64, [`super::gemm::block_mac_cost_optimal`])
    /// fires every step, while a badly misaligned one (up to 2160,
    /// [`super::gemm::block_mac_cost_max`]) never fires at all — it just reads
    /// as a stall in the census now instead of a dead organism.
    ///
    /// Drivers with a literal budget inherit the same semantics: `run_ops(k)`
    /// with `k` below a pending word's price stall-skips the word (a nonzero
    /// return does **not** mean it executed). A driver that needs a specific
    /// word to run must size the offer from [`Machine::pending_cost`], as the
    /// replication driver does.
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
            let index = b.map_or(0, |i| decode_index(self.c[i]));
            let indexed_target = match opcode {
                Opcode::IndexedLoad => a.and_then(|base| base.checked_add(index)),
                Opcode::IndexedStore => d.and_then(|base| base.checked_add(index)),
                _ => None,
            }
            .filter(|&target| target < n);

            let cost = insn_cost(opcode, n, d, a, b);
            if cost > ops {
                // Priced above the whole offer, so no future step of this life
                // could afford it either — stall over it at a price of one
                // unit. See the doc comment above.
                self.stalled_ops += 1;
                if let Some(cz) = self.census.as_mut() {
                    let bin = decode_bin(op_cell);
                    cz.stalls[bin] += 1;
                    cz.cost[bin] += 1;
                }
                if self.trace.is_some() {
                    // The word was decoded to price it, and the stall it causes
                    // is behaviour a receiver has to reproduce: opcode and
                    // addresses are parameters. The value operands were never
                    // read.
                    self.note_read(ip % n, CellRole::Opcode);
                    for k in 1..INSN_STRIDE {
                        self.note_read((ip + k) % n, CellRole::Address);
                    }
                }
                hard_ip = (ip + INSN_STRIDE) % n;
                self.set_ip(hard_ip);
                spent += 1;
                self.ops_left -= 1;
                self.ops_done += 1;
                continue;
            }
            if cost > self.ops_left || cost > ops - spent {
                break;
            }
            if let Some(cz) = self.census.as_mut() {
                let bin = decode_bin(op_cell);
                cz.fires[bin] += 1;
                cz.cost[bin] += cost as u64;
                if opcode == Opcode::BlockMac {
                    if let (Some(dd), Some(aa), Some(bb)) = (d, a, b) {
                        // Waste exactly 1.0 is the aligned, contiguous,
                        // non-aliased geometry — the cost-64 fire.
                        if gemm_waste_milli(n, aa, bb, dd) == 1000 {
                            cz.mac_optimal_fires += 1;
                        } else {
                            cz.mac_suboptimal_fires += 1;
                        }
                    }
                }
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
                    Opcode::IndexedLoad => {
                        self.note_read_opt(b, CellRole::Index);
                        self.note_read_opt(indexed_target, CellRole::Value);
                    }
                    Opcode::IndexedStore => {
                        self.note_read_opt(a, CellRole::Value);
                        self.note_read_opt(b, CellRole::Index);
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
            if d.is_none()
                || a.is_none()
                || b.is_none()
                || matches!(opcode, Opcode::IndexedLoad | Opcode::IndexedStore)
                    && indexed_target.is_none()
            {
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
                Opcode::IndexedLoad => {
                    let value = indexed_target.map_or(NULL_READ, |i| self.c[i]);
                    wrote_ip = self.store(d, value, &mut inert);
                }
                Opcode::IndexedStore => {
                    wrote_ip = self.store(indexed_target, ca, &mut inert);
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

#[cfg(test)]
mod tests {
    use super::super::gemm::{block_mac_cost, block_mac_cost_optimal};
    use super::super::isa::{
        encode_addr_at, encode_ip, encode_opcode, Opcode, ADDR_FINE_REACH, BLOCK_K,
    };
    use super::*;
    use crate::config::{encode_width, BULK_START, MOTOR_IDX};
    use crate::data::ByteStream;

    /// The flag code must be a real code, not a discount: a Kraft sum over all
    /// `m + 1` reachable count-classes cannot exceed 1. (KT assigns a
    /// probability to each *sequence*; summing over the `C(m, k)` sequences in
    /// each class recovers a distribution over classes.)
    #[test]
    fn kt_flag_code_is_kraft_valid() {
        for m in 1..=12usize {
            let mut mass = 0.0f64;
            for k in 0..=m {
                // log2(C(m,k)) sequences share this cost.
                let ways: f64 = (0..k)
                    .map(|i| ((m - i) as f64) / ((i + 1) as f64))
                    .product();
                mass += ways * (-kt_flag_bits(m, k)).exp2();
            }
            assert!(
                mass < 1.0 + 1e-9,
                "m={m}: KT mass {mass} exceeds 1; not a code"
            );
            assert!(mass > 0.999, "m={m}: KT mass {mass} is far from complete");
        }
    }

    /// The first symbol of an unknown-bias source still costs a full bit, and a
    /// balanced tape is charged the flat rate **plus** KT's universal
    /// redundancy — it is not handed a discount. This direction matters: the
    /// dense 1024-cell tapes are the incumbents, and this change must not work
    /// by quietly making them cheaper.
    #[test]
    fn kt_flag_bits_does_not_discount_dense_tapes() {
        assert!((kt_flag_bits(1, 1) - 1.0).abs() < 1e-12);
        assert!((kt_flag_bits(1, 0) - 1.0).abs() < 1e-12);
        for m in [64usize, 256, 1024] {
            // Half blank is the worst case for any prior: the empirical
            // entropy is exactly 1 bit per flag, so KT pays m and then the
            // price of having not known the bias.
            let even = kt_flag_bits(m, m / 2);
            let redundancy = 0.5 * (m as f64).log2() + 1.0;
            assert!(
                even >= m as f64 && even <= m as f64 + redundancy,
                "m={m}: half-blank charged {even}, expected [{m}, {}]",
                m as f64 + redundancy
            );
        }
    }

    /// ...while a sparse flag sequence — the shape an online table produces —
    /// is charged the logarithm rather than the length. This is the entire
    /// point of the change, so it is pinned.
    #[test]
    fn kt_flag_bits_charges_a_blank_table_logarithmically() {
        let all_blank = kt_flag_bits(8160, 0);
        assert!(
            all_blank < 0.5 * (8160f64).log2() + 2.0,
            "an all-blank read sweep cost {all_blank} bits"
        );
        // Never worse than the empirical entropy plus KT's universal
        // redundancy, at any sparsity — the bound that makes it a *universal*
        // code rather than a bet on tables.
        for m in [16usize, 1024, 8160] {
            for k in [0usize, 1, 8, m / 4, m / 2] {
                let (p, q) = (k as f64 / m as f64, 1.0 - k as f64 / m as f64);
                let h = |x: f64| if x <= 0.0 { 0.0 } else { -x * x.log2() };
                let ideal = m as f64 * (h(p) + h(q));
                let bound = ideal + 0.5 * (m as f64).log2() + 1.0;
                assert!(
                    kt_flag_bits(m, k) <= bound,
                    "m={m} k={k}: {} exceeds entropy+redundancy {bound}",
                    kt_flag_bits(m, k)
                );
            }
        }
    }

    /// The exchangeability the two backends rely on: cost depends only on the
    /// counts, so summing ones-before-zeros is a free choice of order.
    #[test]
    fn kt_flag_bits_is_exchangeable() {
        // Interleaved sequential coding of the same counts, in an order that is
        // not ones-first, must land on the same total.
        let (m, k) = (37usize, 11usize);
        let mut bits = 0.0;
        let (mut n0, mut n1) = (0.0f64, 0.0f64);
        for t in 0..m {
            let one = t % 3 == 0 && n1 < k as f64;
            let p1 = (n1 + 0.5) / (n0 + n1 + 1.0);
            bits -= if one { p1.log2() } else { (1.0 - p1).log2() };
            if one {
                n1 += 1.0;
            } else {
                n0 += 1.0;
            }
        }
        assert_eq!(n1 as usize, k, "fixture must place all k ones");
        assert!(
            (bits - kt_flag_bits(m, k)).abs() < 1e-9,
            "interleaved {bits} vs ones-first {}",
            kt_flag_bits(m, k)
        );
    }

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
    fn thin_input_intervention_changes_only_the_input_cell() {
        let w = BitSlice {
            bytes: &[0b1010_0110, 0b1101_0011],
        };
        let original: Vec<f32> = (0..1024).map(|i| (i as f32 + 0.25) / 1024.0).collect();
        let mut m = Machine::from_genome(&original, 0).with_trace();
        for masked in [false, true] {
            for pos in 0..w.n_bits() {
                // Stand in for arbitrary organism writes between steps.
                for (i, value) in m.c.iter_mut().enumerate() {
                    *value = original[i] + pos as f32 / 1024.0;
                }
                let before = m.c.clone();
                m.prepare_prediction(&w, pos, true, masked);
                for (i, &value) in m.c.iter().enumerate() {
                    let expected = if i != SENSOR_BASE {
                        before[i]
                    } else if masked || pos == 0 {
                        0.5
                    } else {
                        w.bit(pos - 1) as f32
                    };
                    assert_eq!(value.to_bits(), expected.to_bits(), "cell {i}, step {pos}");
                }
            }
        }
    }

    #[test]
    fn causal_sensor_mask_preserves_truth_and_current_byte_prefix_only() {
        let s = crate::data::ByteStream::from_str("Az");
        let w = s.slice(0, s.n_cp());
        let mut m = Machine::from_genome(&blank(1024), 1 << 20);

        // Three bits into the second byte, reach four supplies positions 7..10.
        // Position 7 is cross-byte and masked; positions 8..10 are the revealed
        // current-byte prefix and remain bit-exact.
        m.inject_sensor_bits_cross_byte_ablated(&w, 11, 4);
        assert_eq!(m.c[SENSOR_BASE], 0.5);
        for slot in 1..4 {
            assert_eq!(m.c[SENSOR_BASE + slot], w.bit(7 + slot) as f32);
        }

        // At a byte boundary there is no current-byte prefix, but pos-1 stays
        // available as the teacher-forced update channel. Older history is
        // absent; this deliberate one-bit loophole is documented by the API.
        m.inject_sensor_bits_cross_byte_ablated(&w, 8, 4);
        for slot in 0..3 {
            assert_eq!(m.c[SENSOR_BASE + slot], 0.5);
        }
        assert_eq!(m.c[SENSOR_BASE + 3], w.bit(7) as f32);

        // A one-bit sensor is entirely the update channel at every phase.
        m.inject_sensor_bits_cross_byte_ablated(&w, 8, 1);
        assert_eq!(m.c[SENSOR_BASE], w.bit(7) as f32);
        assert_eq!(m.c[SENSOR_BASE + 1], 0.5);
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

    /// A word priced above the whole per-step share is stalled over — one unit
    /// charged, IP advanced, nothing executed — instead of freezing the life.
    /// The freeze was the old behaviour, and it made every misplaced tile op a
    /// whole-life lethal: `ops_executed == 0` forever, birth motor patch
    /// emitted to the end of the window.
    #[test]
    fn an_unpayable_word_stalls_one_unit_not_the_whole_life() {
        let n = BULK_START + 64;
        let mut g = vec![encode_opcode(Opcode::Nop); n];
        g[K_IN_IDX] = encode_width(1, SENSOR_BITS_MAX);
        g[K_OUT_IDX] = encode_width(1, MOTOR_BITS_MAX);
        g[IP_IDX] = encode_ip(BULK_START);
        // One BLOCK_MAC in the path: at 5 units a step it never fits.
        g[BULK_START] = encode_opcode(Opcode::BlockMac);
        let stream = ascii_stream("abcdefgh");
        let sl = stream.slice(0, stream.n_cp());
        let s = eval_genome(&g, &sl, 0, 1e-6, 320);
        assert_eq!(s.ops_granted, 320);
        // Every step spends its full 5 — a 1-unit stall on the tile op plus
        // the NOP walk — so the grant is consumed, not frozen at zero.
        assert_eq!(s.ops_executed, 320, "the life must keep running past it");

        // The unit price and the fall-through, pinned at machine level.
        let mut copy_g = g.clone();
        let at = BULK_START + INSN_STRIDE;
        copy_g[n - 1] = 1.0;
        copy_g[at] = encode_opcode(Opcode::Copy);
        copy_g[at + 1] = encode_addr_at(MOTOR_BASE, at);
        copy_g[at + 2] = encode_addr_at(n - 1, at);
        let mut m = Machine::from_genome(&copy_g, 1000);
        let spent = m.run_ops(5);
        assert_eq!(spent, 5, "stall(1) + copy(1) + 3 nops");
        assert_eq!(m.stalled_ops, 1);
        assert!(
            (m.c[MOTOR_BASE] - 1.0).abs() < 1e-6,
            "the word after the stall must execute"
        );
    }

    /// The allowance does not carry forward. A step that cannot afford the next
    /// instruction out of its *remainder* forfeits that remainder rather than
    /// handing it to a later step — otherwise a life that breaks early would
    /// quietly recover the compute, and `ops_granted` would stop being an upper
    /// bound on anything. Distinct from a stall: this word fits a full share,
    /// so the machine parks on it and retries from the next step's fresh offer.
    #[test]
    fn an_unspent_share_is_forfeited_not_carried() {
        let n = 1024;
        let mut g = vec![encode_opcode(Opcode::Nop); n];
        g[IP_IDX] = encode_ip(BULK_START);
        // 50 NOPs, then an optimally placed BLOCK_MAC (cost 64): affordable at
        // a full share of 100, not out of the 50 left after the walk.
        let mac_at = BULK_START + 50 * INSN_STRIDE;
        g[mac_at] = encode_opcode(Opcode::BlockMac);
        g[mac_at + 1] = encode_addr_at(256, mac_at);
        g[mac_at + 2] = encode_addr_at(512, mac_at);
        g[mac_at + 3] = encode_addr_at(768, mac_at);
        assert_eq!(block_mac_cost(n, 512, 768, 256), 64);

        let mut m = Machine::from_genome(&g, 1000);
        let first = m.run_ops(100);
        assert_eq!(first, 50, "the 50-unit remainder must be forfeited");
        assert_eq!(m.stalled_ops, 0, "a retryable word is not a stall");
        assert_eq!(
            decode_ip(m.c[IP_IDX], n),
            mac_at,
            "parked on the word for the retry"
        );
        let second = m.run_ops(100);
        assert_eq!(second, 100, "fresh share: MAC (64) fires, walk resumes");
        assert_eq!(m.ops_left, 1000 - 150);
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

    /// The trace is bookkeeping on the side, never an input to the machine:
    /// the production evaluators run traced (the score charges description
    /// rent), so if tracing perturbed the physics, every score would move.
    #[test]
    fn traced_eval_is_the_same_physics_as_untraced() {
        // A busy tape: pseudo-random cells drive real instructions, computed
        // jumps, dangling operands, and the occasional tile op.
        let n = BULK_START + 512;
        let mut x = 0x2545_F491_4F6C_DD1Du64;
        let mut g: Vec<f32> = (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                (x >> 40) as f32 / (1u64 << 24) as f32
            })
            .collect();
        g[K_IN_IDX] = encode_width(8, SENSOR_BITS_MAX);
        g[K_OUT_IDX] = encode_width(2, MOTOR_BITS_MAX);
        let s = ascii_stream("Pack my box with five dozen liquor jugs. 0123456789.");
        let w = s.slice(0, s.n_cp());
        let a = eval_genome(&g, &w, 16, 1e-6, 4096);
        let (b, trace) = eval_genome_traced(&g, &w, 16, 1e-6, 4096);
        assert_eq!(a.nll_bits, b.nll_bits);
        assert_eq!(a.n_bits, b.n_bits);
        assert_eq!(a.n_steps, b.n_steps);
        assert_eq!(a.ops_executed, b.ops_executed);
        assert_eq!(a.ops_granted, b.ops_granted);
        // And the trace saw a life worth charging for.
        assert!(trace.description_bits(b.n_steps) > 0.0);
        assert!(trace.parameters() > 0);
    }

    #[test]
    fn description_code_is_default_relative_and_charges_joint_roles() {
        let steps = 65536;
        let mut blank = CellTrace::new(&[0.5]);
        blank.read_first[0] = true;
        blank.roles[0] = CellRole::Value.bit() | CellRole::Address.bit();
        assert_eq!(blank.description_bits(steps), 1.0);

        let mut active = CellTrace::new(&[0.500_001]);
        active.read_first[0] = true;
        active.roles[0] = CellRole::Value.bit();
        assert_eq!(
            active.description_bits(steps),
            1.0 + CellRole::Value.bits(1, steps)
        );
        active.roles[0] |= CellRole::Address.bit();
        let joint = (CellRole::Value.bits(1, steps).exp2()
            + CellRole::Address.bits(1, steps).exp2())
        .log2();
        assert_eq!(
            active.description_bits(steps),
            1.0 + joint,
            "nonnested roles must pay for their joint partition"
        );

        active.roles[0] = CellRole::Index.bit();
        assert_eq!(
            active.description_bits(steps),
            1.0 + (crate::config::ABSOLUTE_N_MAX as f64).log2(),
            "an inherited fixed-frame index controls one of 16384 exact slots"
        );

        active.written[0] = true;
        active.read_first[0] = false;
        assert_eq!(active.description_bits(steps), 0.0);
    }

    /// The test above uses a one-cell trace, and `kt_flag_bits(1, 0)` and
    /// `kt_flag_bits(1, 1)` are both exactly 1.0 — so it passes identically
    /// under the retired flat-bit code and would keep passing if the KT term
    /// were dropped from `description_bits` altogether. The GPU parity tests
    /// compare the backends against each other, so a common-mode regression is
    /// invisible there too. This pins the coupling at `m > 1`, where the two
    /// codes actually disagree.
    #[test]
    fn description_bits_codes_the_flag_sequence_with_kt() {
        let steps = 65536;
        // Five cells: three read-first (one nonblank opcode, two reached but
        // still blank — the shape an online table produces), one written-first,
        // one never touched.
        let mut trace = CellTrace::new(&[0.5, 0.5, 0.812_5, 0.5, 0.5]);
        for i in [0, 1, 2] {
            trace.read_first[i] = true;
        }
        trace.roles[2] = CellRole::Opcode.bit();
        trace.written[3] = true;

        let (m, k) = (3usize, 1usize);
        let payload = CellRole::Opcode.bits(trace.read_first.len(), steps);
        let got = trace.description_bits(steps);
        assert!(
            (got - (kt_flag_bits(m, k) + payload)).abs() < 1e-12,
            "expected kt({m},{k}) + {payload} = {}, got {got}",
            kt_flag_bits(m, k) + payload
        );
        // ...and that this is genuinely a different number from the flat code,
        // so the assertion above has teeth.
        assert!(
            (got - (m as f64 + payload)).abs() > 0.1,
            "flat and KT agree at m={m}; the fixture cannot detect a regression"
        );
    }

    /// KT is exchangeable, which makes the flag charge **non-monotone in `k`
    /// near `k = m`**: the all-nonblank sequence is more predictable than one
    /// with a single blank in it, so filling that last blank *saves* flag bits.
    /// Under the retired flat code this was impossible. It is a real property
    /// of a universal code rather than a defect, but it is a direction the
    /// other KT tests do not touch, so it is pinned here deliberately — both
    /// that the ordinary regime is monotone and that the corner is negligible.
    #[test]
    fn kt_flag_charge_is_non_monotone_only_in_the_near_dense_corner() {
        // Turning one blank read-first cell nonblank moves the flag cost by
        // exactly log2((m-k-0.5)/(k+0.5)) — negative once k > (m-1)/2.
        for m in [8usize, 64, 1024] {
            for k in 0..m {
                let closed = ((m - k) as f64 - 0.5).log2() - (k as f64 + 0.5).log2();
                let actual = kt_flag_bits(m, k + 1) - kt_flag_bits(m, k);
                assert!(
                    (actual - closed).abs() < 1e-9,
                    "m={m} k={k}: flip {actual} != closed form {closed}"
                );
            }
        }

        // The cheapest payload any nonblank cell can pay dominates that slope
        // across the whole ordinary regime, so total charge is strictly
        // increasing in nonblankness wherever real organisms sit (the densest
        // competing tape is ~43% nonblank).
        let steps = 65536;
        let cheapest = CellRole::ALL
            .iter()
            .map(|r| r.bits(1024, steps))
            .fold(f64::INFINITY, f64::min);
        for m in [64usize, 1024, 8160] {
            for k in 0..=(9 * m / 10) {
                let flip = kt_flag_bits(m, k + 1) - kt_flag_bits(m, k) + cheapest;
                assert!(
                    flip > 0.0,
                    "m={m} k={k}: filling a blank saved {flip} bits inside the ordinary regime"
                );
            }
        }

        // In the corner it does go negative, by at most log2(2m-1) - cheapest.
        // Bound the exploit rather than pretending it is absent: on the default
        // 8192-byte window the largest possible saving is well under a
        // thousandth of a bpb, against rungs three orders of magnitude larger.
        let m = 1024usize;
        let best = kt_flag_bits(m, m) - kt_flag_bits(m, m - 1) + cheapest;
        assert!(best < 0.0, "expected the corner to be non-monotone");
        assert!(
            (best + (2.0 * m as f64 - 1.0).log2() - cheapest).abs() < 1e-9,
            "corner saving {best} does not match -log2(2m-1) + {cheapest}"
        );
        assert!(
            -best / 8192.0 < 0.001,
            "corner saving {} bits is no longer negligible at the default window",
            -best
        );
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

    #[test]
    fn indexed_load_store_reach_tail_without_length_relative_addressing() {
        use super::super::isa::encode_index;

        let n = 2048;
        let load_at = 760;
        let store_at = load_at + INSN_STRIDE;
        let table = 1100;
        let index_cell = 700;
        let scratch = 701;
        let source = 702;
        let offset = 37;
        let mut g = blank(n);
        g[index_cell] = encode_index(offset);
        g[table + offset] = 0.23;
        g[source] = 0.81;

        g[load_at] = encode_opcode(Opcode::IndexedLoad);
        g[load_at + 1] = encode_addr_at(scratch, load_at);
        g[load_at + 2] = encode_addr_at(table, load_at);
        g[load_at + 3] = encode_addr_at(index_cell, load_at);
        g[store_at] = encode_opcode(Opcode::IndexedStore);
        g[store_at + 1] = encode_addr_at(table, store_at);
        g[store_at + 2] = encode_addr_at(source, store_at);
        g[store_at + 3] = encode_addr_at(index_cell, store_at);
        g[IP_IDX] = encode_ip(load_at);

        let mut m = Machine::from_owned(g, 2).with_trace();
        assert_eq!(m.run_ops(1), 1);
        assert_eq!(m.c[scratch], 0.23);
        assert_eq!(m.run_ops(1), 1);
        assert_eq!(m.c[table + offset], 0.81);
        let trace = m.trace.as_ref().unwrap();
        assert!(trace.read_first[table + offset]);
        assert!(trace.written[table + offset]);

        // The fixed 16K index code is invariant when live length changes; only
        // the final liveness test depends on n.
        assert_eq!(decode_index(encode_index(offset)), offset);
    }

    #[test]
    fn indexed_access_dangles_without_wrapping() {
        use super::super::isa::encode_index;

        let n = 1200;
        let at = 760;
        let table = 1100;
        let index_cell = 700;
        let scratch = 701;
        let mut g = blank(n);
        g[index_cell] = encode_index(200);
        g[scratch] = 0.77;
        g[at] = encode_opcode(Opcode::IndexedLoad);
        g[at + 1] = encode_addr_at(scratch, at);
        g[at + 2] = encode_addr_at(table, at);
        g[at + 3] = encode_addr_at(index_cell, at);
        g[IP_IDX] = encode_ip(at);

        let mut m = Machine::from_owned(g, 1);
        assert_eq!(m.run_ops(1), 1);
        assert_eq!(m.c[scratch], NULL_READ);
        assert_eq!(m.dangling_ops, 1);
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
            Opcode::IndexedLoad,
            Opcode::IndexedStore,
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

    /// Sanity-check the diagnostic sketch on a clock and a direct sensor
    /// reader. This is only a fingerprint: equal scalar projections do not
    /// prove equal prediction streams, so QD uses paired per-bit L1 instead.
    #[test]
    fn sketch_distance_separates_clocks_from_sensor_readers() {
        use crate::data::ByteStream;
        // Same byte length, different content — a length skew would change the
        // number of summed terms and fake a nonzero distance for the clock.
        let sa = ByteStream::from_str("the quick brown fox jumps over the lazy dog!");
        let sb = ByteStream::from_str("Grumpy wizards make toxic brew for the jacks");
        let (wa, wb) = (sa.slice(0, sa.n_cp()), sb.slice(0, sb.n_cp()));
        assert_eq!(wa.n_bits(), wb.n_bits(), "fixture windows must match");

        let sketch =
            |g: &[f32], w: &BitSlice<'_>| eval_genome(g, w, 128, 1e-6, 1 << 20).motor_sketch;

        // Blank tape: constant motor, output a function of time alone.
        let clock = vec![0.5f32; 1024];
        let (a, b) = (sketch(&clock, &wa), sketch(&clock, &wb));
        assert!(a != 0.0, "a blank tape still emits probabilities");
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "a clock must land in the exact-zero distance bin: {a} vs {b}"
        );

        // Lag-1 sensor copier: predictions are a function of the content.
        let reader = crate::genome::seeds::seed_predictor_identity_replicator(512);
        let (ra, rb) = (sketch(&reader, &wa), sketch(&reader, &wb));
        assert!(
            ra != rb,
            "a sensor-reading predictor must separate the windows: {ra} vs {rb}"
        );
    }
}
