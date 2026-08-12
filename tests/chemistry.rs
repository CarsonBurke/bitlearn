//! Chemistry / ISA unit tests over the raw bit stream.

use bitlearn::chem::isa::{
    decode_addr, decode_ip, decode_opcode, encode_addr, encode_addr_at, encode_ip, encode_opcode,
    rel_index, Opcode, ADDR_ABS_WINDOW, ADDR_FINE_REACH, ADDR_MAX_REACH, ADDR_UNITS,
};
use bitlearn::chem::{eval_genome, Machine};
use bitlearn::config::{
    encode_width, BULK_START, IP_IDX, K_IN_IDX, K_OUT_IDX, K_TILE, MOTOR_BASE, MOTOR_BITS_MAX,
    NUM_OPCODES, SENSOR_BASE, SENSOR_BITS_MAX,
};
use bitlearn::data::ByteStream;
use bitlearn::fitness::byte_pos_marginals;

/// Bit positions within a byte — the lanes these tests wire.
///
/// Every organism here runs at an eight-bit sensor reach and an eight-bit
/// emission, so sensor cell `b` holds bit `b` of the previous byte and motor
/// cell `b` emits bit `b` of the next. Lag-1 structure is then a straight wire
/// from one to the other, which is what makes these tests readable.
const LANES: usize = 8;

/// Set both soft ports to one byte in, one byte out.
fn byte_ports(g: &mut [f32]) {
    g[K_IN_IDX] = encode_width(LANES, SENSOR_BITS_MAX);
    g[K_OUT_IDX] = encode_width(LANES, MOTOR_BITS_MAX);
}

#[test]
fn opcode_roundtrip() {
    // Named scalar opcodes 0..7, LERP at 9, HALT at 10, NLERP at 11,
    // indexed memory at 12/13, BLOCK_MAC at 15; reserved 8 and 14 → Nop.
    for code in (0..=7u8).chain([9u8, 10, 11, 12, 13]) {
        let op = Opcode::from_u8(code);
        let cell = encode_opcode(op);
        assert_eq!(decode_opcode(cell), op);
    }
    for code in [8u8, 14] {
        assert_eq!(Opcode::from_u8(code), Opcode::Nop);
        // Bin center of reserved slot still decodes as Nop.
        let cell = (code as f32 + 0.5) / NUM_OPCODES as f32;
        assert_eq!(decode_opcode(cell), Opcode::Nop);
    }
    assert_eq!(NUM_OPCODES, 16);
    assert_eq!(
        decode_opcode(encode_opcode(Opcode::BlockMac)),
        Opcode::BlockMac
    );
}

/// The blank/random cell value must not decode to the 64-unit tile op.
/// `runs/full_cp5` champions burned their entire 4.19M budget this way.
#[test]
fn blank_cell_decodes_to_nop_not_block_mac() {
    assert_eq!(decode_opcode(0.5), Opcode::Nop);
    for cell in [0.5f32, 0.500_01, 0.499_99, 0.51, 0.53] {
        assert_ne!(decode_opcode(cell), Opcode::BlockMac, "cell={cell}");
    }
}

/// `encode_addr` / `decode_addr` must round-trip through both branches, and the
/// encoding must not depend on `n` — the whole point of the scheme.
#[test]
fn addr_roundtrip() {
    let n = 2048;
    for ip in [BULK_START, 700, 1023, 1024, 1500, n - 8] {
        for target in 0..n {
            let Some(cell) = encode_addr(target, ip) else {
                // Unreachable only outside the window, and only at a distance
                // the quadratic region of `rel_offset` skips over.
                assert!(target >= ADDR_ABS_WINDOW);
                let d = target.abs_diff(ip);
                assert!(d >= ADDR_FINE_REACH, "ip={ip} target={target}");
                assert!(rel_index(d).is_none() || d > ADDR_MAX_REACH);
                continue;
            };
            assert_eq!(
                decode_addr(cell, ip, n),
                Some(target),
                "ip={ip} target={target}"
            );
            // Same cell, same ip, a longer tape: identical resolution.
            assert_eq!(decode_addr(cell, ip, n + 777), Some(target));
        }
    }
}

/// Appending cells must not retarget a single reference that resolves, and
/// truncation must not either.
///
/// This is the property the whole addressing change exists for. Under the old
/// `floor(cell·n)` every one of these would move. Swept **exhaustively** over
/// every `(ip, cell-value)` pair — 2,097,152 of them at `n = 1024` — because a
/// stride would sample exactly the arithmetic that cannot fail (a fixed offset)
/// and skip the boundaries where an off-by-one would live.
#[test]
fn growth_never_retargets_a_live_reference() {
    // A 16-cell append, and a whole-bulk one. Growth through `length_step` is
    // now a tandem insert, which *does* move downstream cells — deliberately,
    // see `genome::replicate::length_step`. What is pinned here is the property
    // of the addressing itself: extending the tape at the end never retargets.
    for (n, grown) in [
        (1024usize, 1040usize),
        (1024, BULK_START + 2 * (1024 - BULK_START)),
    ] {
        let (mut live, mut activated) = (0usize, 0usize);
        for ip in 0..n {
            for u in 0..ADDR_UNITS {
                let cell = (u as f32 + 0.5) / ADDR_UNITS as f32;
                match (decode_addr(cell, ip, n), decode_addr(cell, ip, grown)) {
                    (Some(before), Some(after)) => {
                        assert_eq!(before, after, "retargeted: ip={ip} u={u}");
                        live += 1;
                    }
                    // Growth may bring a dangling reference into range; it must
                    // never take a live one out.
                    (None, Some(_)) => activated += 1,
                    (None, None) => {}
                    (Some(a), None) => panic!("growth killed a live reference: ip={ip} -> {a}"),
                }
            }
        }
        assert_eq!(
            live + activated + (n * ADDR_UNITS - live - activated),
            n * ADDR_UNITS
        );
        assert_eq!(live, 1_709_142, "n={n}: live-pair count moved");
        assert!(activated > 0, "expected growth to activate dangling refs");
        // The number the docs quote, recomputed rather than trusted.
        let frac = activated as f64 / (n * ADDR_UNITS) as f64;
        if grown == 1040 {
            assert!((frac - 0.003_06).abs() < 1e-4, "activation frac {frac}");
        } else {
            assert!((frac - 0.043_67).abs() < 1e-4, "activation frac {frac}");
        }
    }

    // Truncation is the mirror image: nothing that still resolves has moved.
    // References may go live→dangling — that is what a shorter tape means — but
    // never live→*elsewhere*, which is the failure that made growth lethal.
    let (n, shrunk) = (2048usize, BULK_START + (2048 - BULK_START).div_ceil(2));
    let (mut kept, mut killed) = (0usize, 0usize);
    for ip in 0..shrunk {
        for u in 0..ADDR_UNITS {
            let cell = (u as f32 + 0.5) / ADDR_UNITS as f32;
            match (decode_addr(cell, ip, n), decode_addr(cell, ip, shrunk)) {
                (Some(before), Some(after)) => {
                    assert_eq!(before, after, "shrink retargeted: ip={ip} u={u}");
                    kept += 1;
                }
                (Some(_), None) => killed += 1,
                (None, Some(a)) => panic!("shrink activated a reference: ip={ip} -> {a}"),
                (None, None) => {}
            }
        }
    }
    assert!(
        kept > 1_000_000 && killed > 0,
        "kept={kept} killed={killed}"
    );
}

/// The honest density number: not every cell value resolves, and the docs must
/// not claim otherwise.
///
/// The old closed form `0.5 + 0.5·(1 − reach/(2n))` assumed a *linear* relative
/// map. Under `rel_offset` the far quarter of the relative slots reaches out to
/// `ADDR_MAX_REACH`, and a far offset lands off-tape more often than a near one,
/// so the live fraction is **lower at every length** than it used to be. It
/// still rises with `n`. What the quadratic map buys is coverage, not density —
/// see `every_cell_is_nameable_from_anywhere`.
#[test]
fn live_address_fraction_rises_with_length() {
    let frac = |n: usize| {
        let (mut live, mut total) = (0usize, 0usize);
        for ip in 0..n {
            for u in 0..ADDR_UNITS {
                let cell = (u as f32 + 0.5) / ADDR_UNITS as f32;
                total += 1;
                if decode_addr(cell, ip, n).is_some() {
                    live += 1;
                }
            }
        }
        live as f64 / total as f64
    };
    let (a, b, c) = (frac(1024), frac(2048), frac(4096));
    assert!(
        a < b && b < c,
        "live fraction must rise with n: {a} {b} {c}"
    );
    // Measured, so a silent change to `rel_offset` has to come here and say so.
    assert!((a - 0.8150).abs() < 2e-3, "n=1024: {a}");
    assert!((c - 0.8934).abs() < 2e-3, "n=4096: {c}");
}

/// The property the quadratic relative map exists to provide: at any length,
/// from any instruction, every cell of the tape has a nameable **neighbor**
/// within the coarsest rung spacing — the far map is quadratic (`384 + j²`),
/// so its rungs are up to 255 cells apart and exact far addressing is not
/// promised (see `ADDR_MAX_REACH` in `chem::isa`).
///
/// The *span* is what the old linear ±512 reach could not provide — at `n_max`
/// a head-resident program could form addresses for 1024 of 16384 cells, so an
/// appended duplicate was outside its entire address space by construction.
#[test]
fn every_cell_has_a_nameable_neighbor_within_the_coarsest_rung() {
    let n = bitlearn::config::ABSOLUTE_N_MAX;
    for ip in [0usize, 340, 1024, 8192, n - 1] {
        for target in [0usize, 1, 1023, 1024, 5000, n / 2, n - 1] {
            // Not necessarily *exactly* — the far map is coarse — but the
            // nearest representable target must be close, and reachable.
            let best = (0..ADDR_UNITS)
                .filter_map(|u| decode_addr((u as f32 + 0.5) / ADDR_UNITS as f32, ip, n))
                .map(|a| a.abs_diff(target))
                .min()
                .expect("no address resolves at all");
            assert!(
                best <= 256,
                "ip={ip} target={target}: nearest nameable cell is {best} away"
            );
        }
    }
}

#[test]
fn copy_sensor_to_motor_predicts_repeat() {
    // Plant COPY of each of first LANES sensor→motor cells, then JMP.
    let n = BULK_START + (LANES + 2) * 4;
    let mut g = vec![0.5f32; n];
    g[IP_IDX] = encode_ip(BULK_START);
    byte_ports(&mut g);
    for b in 0..LANES {
        let at = BULK_START + b * 4;
        g[at] = encode_opcode(Opcode::Copy);
        g[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
        g[at + 2] = encode_addr_at(SENSOR_BASE + b, at);
        g[at + 3] = encode_addr_at(0, at);
    }
    let jmp_at = BULK_START + LANES * 4;
    g[jmp_at] = encode_opcode(Opcode::Jmp);
    g[jmp_at + 1] = encode_addr_at(0, jmp_at);
    g[jmp_at + 2] = encode_addr_at(BULK_START, jmp_at);
    g[jmp_at + 3] = encode_addr_at(0, jmp_at);

    // Stream of identical codepoints: lag-1 copy is perfect after first step.
    let stream = ByteStream::from_str("aaaaaaaa");
    let sl = stream.slice(0, stream.n_cp());
    let stats = eval_genome(&g, &sl, 64, 1e-6, 1_000_000);
    // First prediction has empty/wrong context → some NLL; rest near-perfect.
    assert!(stats.bpb() < 8.0, "bpb={}", stats.bpb());
    assert!(stats.n_bytes > 0);
}

#[test]
fn run_ops_charges_budget() {
    let n = BULK_START + 32;
    // 0.5 bulk → BLOCK_MAC under 16 bins (expensive); plant NOPs for unit costs.
    let mut g = vec![encode_opcode(Opcode::Nop); n];
    g[IP_IDX] = encode_ip(BULK_START);
    let mut m = Machine::from_genome(&g, 10);
    let exec = m.run_ops(10);
    assert_eq!(exec, 10);
    assert_eq!(m.ops_left, 0);
}

#[test]
fn block_mac_charges_efficiency_cost() {
    use bitlearn::chem::block_mac_cost;
    let k = K_TILE;
    let tile = k * k;
    // Align bases → near-optimal cost (64 if contiguous).
    let a_base = ((BULK_START + k - 1) / k) * k;
    let b_base = a_base + tile;
    let c_base = b_base + tile;
    let insn_at = c_base + tile;
    let n = insn_at + 8;
    let mut g = vec![0.0f32; n];
    byte_ports(&mut g);
    for i in 0..k {
        for j in 0..k {
            // Centered-domain identity: a' = 2a−1 = I.
            g[a_base + i * k + j] = if i == j { 1.0 } else { 0.5 };
            g[b_base + i * k + j] = 0.25;
            g[c_base + i * k + j] = 0.5;
        }
    }
    g[insn_at] = encode_opcode(Opcode::BlockMac);
    g[insn_at + 1] = encode_addr_at(c_base, insn_at);
    g[insn_at + 2] = encode_addr_at(a_base, insn_at);
    g[insn_at + 3] = encode_addr_at(b_base, insn_at);
    g[IP_IDX] = encode_ip(insn_at);

    let cost = block_mac_cost(n, a_base, b_base, c_base);
    assert!(cost >= 64, "cost={cost}");
    let mut m = Machine::from_genome(&g, cost + 5);
    assert_eq!(m.run_ops(cost), cost);
    assert_eq!(m.ops_left, 5);
    // A'=I → dot = b' = 2(0.25)−1 = −0.5, scaled by 1/k onto C=0.5.
    let want = 0.5 + (2.0 * 0.25 - 1.0) / k as f32;
    for j in 0..k {
        assert!(
            (m.c[c_base + j] - want).abs() < 1e-5,
            "C[{j}]={} want={want}",
            m.c[c_base + j]
        );
    }
}

/// `Lerp d,a,b` writes `d + (a − d)·b`. With a hard context bit in `src_a` and
/// a probability in `dest`, the two emitted values differ by **exactly** the
/// weight cell — that identity is the whole reason the opcode exists, because
/// it makes the conditional gap a single continuously mutable cell rather than
/// a constant baked into the opcode.
#[test]
fn lerp_conditional_gap_equals_its_weight_cell() {
    let n = BULK_START + 16;
    let m = 0.638f32; // lane-14 marginal on the corpus
    for w in [0.0f32, 0.01, 0.085, 0.15, 0.34, 0.5, 1.0] {
        let emit = |s: f32| {
            let mut g = vec![0.5f32; n];
            g[IP_IDX] = encode_ip(BULK_START);
            let (dest, src_a, src_b) = (BULK_START + 8, BULK_START + 9, BULK_START + 10);
            g[BULK_START] = encode_opcode(Opcode::Lerp);
            g[BULK_START + 1] = encode_addr_at(dest, BULK_START);
            g[BULK_START + 2] = encode_addr_at(src_a, BULK_START);
            g[BULK_START + 3] = encode_addr_at(src_b, BULK_START);
            g[dest] = m;
            g[src_a] = s;
            g[src_b] = w;
            let mut mach = Machine::from_genome(&g, 4);
            mach.run_ops(1);
            mach.c[dest]
        };
        let (p0, p1) = (emit(0.0), emit(1.0));
        assert!(
            (p1 - p0 - w).abs() < 1e-5,
            "w={w}: gap={} want {w}",
            p1 - p0
        );
        // Both branches stay strictly interior — no certainty claim, which is
        // what makes `Copy` (gap 1) and `Mul` (anchored at 0) unusable here.
        if w < 1.0 {
            assert!(p0 > 0.0 && p1 < 1.0, "w={w}: p0={p0} p1={p1}");
        }
    }
}

/// `Lerp` must strictly generalise the opcodes it sits between: `w = 0` is an
/// exact no-op (so a fresh one is neutral, not lethal), `w = ½` reproduces
/// `Avg`, `w = 1` reproduces `Copy`. An all-0.5 tape is a fixed point, the same
/// invariant that forced `BlockMac` out of bin 8.
#[test]
fn lerp_interpolates_nop_avg_and_copy() {
    let n = BULK_START + 16;
    let (dest, src_a, src_b) = (BULK_START + 8, BULK_START + 9, BULK_START + 10);
    let run = |d: f32, a: f32, w: f32| {
        let mut g = vec![0.5f32; n];
        g[IP_IDX] = encode_ip(BULK_START);
        g[BULK_START] = encode_opcode(Opcode::Lerp);
        g[BULK_START + 1] = encode_addr_at(dest, BULK_START);
        g[BULK_START + 2] = encode_addr_at(src_a, BULK_START);
        g[BULK_START + 3] = encode_addr_at(src_b, BULK_START);
        g[dest] = d;
        g[src_a] = a;
        g[src_b] = w;
        let mut m = Machine::from_genome(&g, 4);
        m.run_ops(1);
        m.c[dest]
    };
    for (d, a) in [(0.2f32, 0.9f32), (0.958, 0.0), (0.5, 0.5), (0.0, 1.0)] {
        assert!((run(d, a, 0.0) - d).abs() < 1e-6, "w=0 must be a no-op");
        assert!(
            (run(d, a, 0.5) - 0.5 * (a + d)).abs() < 1e-6,
            "w=1/2 must be Avg"
        );
        assert!((run(d, a, 1.0) - a).abs() < 1e-6, "w=1 must be Copy");
    }
}

/// What `Lerp` actually buys, tested honestly.
///
/// The claim is **not** that the ISA could not express a conditional emitter —
/// two pre-existing instructions already can (`Mul scratch,s,w` then
/// `SatAdd motor,scratch,base` emits `{base, base+w}`, the same family). The
/// claim is about *mutational distance* and about the two shapes an online
/// learner needs:
///
///   * a **multiplexer** — select one of two stored estimates on a context bit.
///     `Lerp d,B,s` with `d = A` does it in one instruction; the cheapest
///     pre-existing equivalent is four (`Nand`, `Mul`, `Mul`, `SatAdd`) plus
///     three scratch cells.
///   * a **rate-controlled update** — `Lerp A,truth,rate` is an EMA step.
///
/// Both are verified below. The competing single instructions are each given
/// their own best constant (not a shared one), so the comparison is not rigged
/// by the harness — and every one of them still loses, because their emitted
/// pair is either anchored at a certainty or has a gap fixed at ½.
///
/// The fixture is **synthetic**, with a constructed conditional gap of 0.2.
/// Real-corpus gaps and the resulting optimum are measured by
/// `examples/context_landscape.rs`, not here.
#[test]
fn lerp_is_a_one_instruction_multiplexer_and_ema() {
    let n = BULK_START + 32;
    let (dest, src_a, src_b) = (BULK_START + 16, BULK_START + 17, BULK_START + 18);
    let run = |op: Opcode, d: f32, a: f32, b: f32| {
        let mut g = vec![0.5f32; n];
        g[IP_IDX] = encode_ip(BULK_START);
        g[BULK_START] = encode_opcode(op);
        g[BULK_START + 1] = encode_addr_at(dest, BULK_START);
        g[BULK_START + 2] = encode_addr_at(src_a, BULK_START);
        g[BULK_START + 3] = encode_addr_at(src_b, BULK_START);
        g[dest] = d;
        g[src_a] = a;
        g[src_b] = b;
        let mut m = Machine::from_genome(&g, 4);
        m.run_ops(1);
        m.c[dest]
    };
    // Multiplexer: a hard selector picks `dest` or `src_a` exactly.
    for (a, b) in [(0.2f32, 0.9f32), (0.958, 0.0), (0.0, 1.0)] {
        assert!(
            (run(Opcode::Lerp, a, b, 0.0) - a).abs() < 1e-6,
            "s=0 must select dest"
        );
        assert!(
            (run(Opcode::Lerp, a, b, 1.0) - b).abs() < 1e-6,
            "s=1 must select src_a"
        );
    }
    // No pre-existing opcode is a multiplexer: each collapses one branch.
    for op in [
        Opcode::Copy,
        Opcode::Avg,
        Opcode::Mul,
        Opcode::SatAdd,
        Opcode::Nand,
        Opcode::Lut,
    ] {
        let (a, b) = (0.2f32, 0.9f32);
        let selects =
            (run(op, a, b, 0.0) - a).abs() < 1e-6 && (run(op, a, b, 1.0) - b).abs() < 1e-6;
        assert!(!selects, "{op:?} unexpectedly acts as a multiplexer");
    }
    // EMA: repeated application converges to the observed value, at a rate the
    // weight cell sets. This is the update half of an online learner.
    let mut v = 0.5f32;
    for _ in 0..200 {
        v = run(Opcode::Lerp, v, 1.0, 0.05);
    }
    assert!(
        v > 0.99,
        "EMA should converge toward the observed bit, got {v}"
    );
}

/// `NLerp` is `Lerp` toward the complement, and inherits its neutrality.
///
/// The reason this is a second opcode rather than a signed rate on `Lerp` is
/// that `rate = 0` must stay an exact no-op: a freshly mutated blend has an
/// operand cell holding blank `0.5`, which decodes to `ip − ADDR_REL_REACH` cells and
/// dangles for any low `ip`, reading `NULL_READ = 0.0`. Under a signed rate that
/// same dangling operand would mean full anti-blend. Both halves are asserted
/// here, including the dangling path, because that is the property the choice of
/// encoding was made to protect.
#[test]
fn nlerp_blends_toward_the_complement_and_is_neutral_at_rate_zero() {
    let n = BULK_START + 32;
    let (dest, src_a, src_b) = (BULK_START + 16, BULK_START + 17, BULK_START + 18);
    let run = |op: Opcode, d: f32, a: f32, b: Option<f32>| {
        let mut g = vec![0.5f32; n];
        g[IP_IDX] = encode_ip(BULK_START);
        g[BULK_START] = encode_opcode(op);
        g[BULK_START + 1] = encode_addr_at(dest, BULK_START);
        g[BULK_START + 2] = encode_addr_at(src_a, BULK_START);
        // `None` leaves the rate slot at the blank-tape value, i.e. dangling.
        g[BULK_START + 3] = match b {
            Some(_) => encode_addr_at(src_b, BULK_START),
            None => 0.5,
        };
        g[dest] = d;
        g[src_a] = a;
        if let Some(bv) = b {
            g[src_b] = bv;
        }
        let mut m = Machine::from_genome(&g, 4);
        m.run_ops(1);
        m.c[dest]
    };
    // Selector: rate 1 lands on the complement of src_a, rate 0 holds dest.
    for (d, a) in [(0.2f32, 0.9f32), (0.958, 0.0), (0.0, 1.0)] {
        assert!(
            (run(Opcode::NLerp, d, a, Some(0.0)) - d).abs() < 1e-6,
            "rate 0 must hold dest"
        );
        assert!(
            (run(Opcode::NLerp, d, a, Some(1.0)) - (1.0 - a)).abs() < 1e-6,
            "rate 1 must select the complement of src_a"
        );
    }
    // The sign is genuinely opposite: from the same dest, the two opcodes move
    // in opposite directions whenever src_a is not exactly 0.5.
    for (d, a, w) in [(0.5f32, 1.0f32, 0.25f32), (0.3, 0.0, 0.5), (0.8, 1.0, 0.1)] {
        let up = run(Opcode::Lerp, d, a, Some(w)) - d;
        let down = run(Opcode::NLerp, d, a, Some(w)) - d;
        assert!(
            up * down < 0.0,
            "Lerp and NLerp must move dest in opposite directions \
             (d={d}, a={a}, w={w}): {up} vs {down}"
        );
    }
    // A dangling rate operand — what a freshly mutated blend actually has — is
    // an exact no-op for both. This is what a signed rate would have destroyed.
    for op in [Opcode::Lerp, Opcode::NLerp] {
        let d = 0.371f32;
        assert_eq!(
            run(op, d, 1.0, None),
            d,
            "{op:?} with a dangling rate must not touch dest"
        );
    }
    // Two bins apart, so one operand-cell change converts either into the other.
    assert_eq!(Opcode::NLerp as u8 - Opcode::Lerp as u8, 2);
}

/// The zero crossing: a small conditioning step pays, and every single
/// pre-existing scalar opcode overshoots it *even with its own best constant*.
///
/// Synthetic fixture — two characters, repeat probability 0.6, so the optimal
/// conditional gap is exactly 0.2. The program is `Copy motor,const` (the
/// motor refresh champions already perform) followed by one mixer, which is the
/// single-instruction step actually on offer to a mutation.
#[test]
fn one_extra_instruction_pays_only_for_lerp() {
    let mut state = 0x2545_f491_4f6c_dd1du64;
    let mut cur = 'a';
    let text: String = (0..4096)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            if (state >> 33) % 100 >= 60 {
                cur = if cur == 'a' { 'b' } else { 'a' };
            }
            cur
        })
        .collect();
    let stream = ByteStream::from_str(&text);
    let sl = stream.slice(0, stream.n_cp());
    let (marg, marg_bpb) = byte_pos_marginals(&sl, 1e-6);

    let build = |op: Option<Opcode>, w: f32| {
        let prog = BULK_START;
        let jmp_at = prog + LANES * 8;
        let const_base = jmp_at + 4;
        let w_at = const_base + LANES;
        let n = w_at + 1;
        let mut g = vec![0.5f32; n];
        g[IP_IDX] = encode_ip(prog);
        byte_ports(&mut g);
        g[w_at] = w;
        for b in 0..LANES {
            g[const_base + b] = marg[b] as f32;
            let at = prog + b * 8;
            g[at] = encode_opcode(Opcode::Copy);
            g[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
            g[at + 2] = encode_addr_at(const_base + b, at);
            g[at + 3] = encode_addr_at(0, at);
            g[at + 4] = op.map_or(encode_opcode(Opcode::Nop), encode_opcode);
            g[at + 5] = encode_addr_at(MOTOR_BASE + b, at + 4);
            g[at + 6] = encode_addr_at(SENSOR_BASE + b, at + 4);
            g[at + 7] = encode_addr_at(w_at, at + 4);
        }
        g[jmp_at] = encode_opcode(Opcode::Jmp);
        g[jmp_at + 1] = encode_addr_at(0, jmp_at);
        g[jmp_at + 2] = encode_addr_at(prog, jmp_at);
        g[jmp_at + 3] = encode_addr_at(0, jmp_at);
        g
    };
    let bpb = |g: &[f32]| eval_genome(g, &sl, 0, 1e-6, 4_194_304).bpb();
    // Each opcode gets the best constant it can have, chosen over a fine grid.
    let best_for = |op: Opcode| {
        (0..=40)
            .map(|i| bpb(&build(Some(op), i as f32 / 40.0)))
            .fold(f64::INFINITY, f64::min)
    };

    let refresh_only = bpb(&build(None, 0.0));
    assert!(
        (refresh_only - marg_bpb).abs() < 0.05,
        "refresh-only {refresh_only} should sit on the prior {marg_bpb}"
    );
    let lerp = best_for(Opcode::Lerp);
    assert!(
        lerp < refresh_only,
        "lerp {lerp} must beat the prior {refresh_only}"
    );
    for op in [
        Opcode::Avg,
        Opcode::Copy,
        Opcode::Mul,
        Opcode::SatAdd,
        Opcode::Nand,
        Opcode::Lut,
    ] {
        let b = best_for(op);
        assert!(
            b > refresh_only,
            "{op:?} at its own best constant: {b} vs {refresh_only}"
        );
    }
    // The optimum must be *interior* — a hill a mutation can climb from zero,
    // not a value it has to land on, and not the edge of the grid.
    let ramp: Vec<f64> = (0..=10)
        .map(|i| bpb(&build(Some(Opcode::Lerp), i as f32 / 20.0)))
        .collect();
    let argmin = (0..ramp.len())
        .min_by(|&a, &b| ramp[a].total_cmp(&ramp[b]))
        .unwrap();
    assert!(
        argmin > 0 && argmin < ramp.len() - 1,
        "optimum must be interior to the sweep, got index {argmin} of {ramp:?}"
    );
    for i in 0..argmin {
        assert!(
            ramp[i + 1] < ramp[i],
            "ramp must descend into the optimum: {ramp:?}"
        );
    }
}

/// `Halt` must end the *share*, not the life, and resume where `src_a` points.
#[test]
fn halt_ends_the_share_and_resumes_at_src_a() {
    let n = BULK_START + 64;
    let entry = BULK_START;
    let mut g = vec![0.5f32; n]; // bin 8 → NOP
    g[IP_IDX] = encode_ip(entry);
    let mut at = entry;
    let mut emit = |g: &mut Vec<f32>, op, d, a, b| {
        g[at] = encode_opcode(op);
        g[at + 1] = encode_addr_at(d, at);
        g[at + 2] = encode_addr_at(a, at);
        g[at + 3] = encode_addr_at(b, at);
        at += 4;
    };
    emit(&mut g, Opcode::Nop, 0, 0, 0);
    emit(&mut g, Opcode::Nop, 0, 0, 0);
    emit(&mut g, Opcode::Halt, 0, entry, 0);

    let mut m = Machine::from_genome(&g, 10_000);
    // A share far larger than the body: without HALT this would spin forever.
    assert_eq!(m.run_ops(9_999), 3, "HALT did not stop the share");
    assert_eq!(
        decode_ip(m.c[IP_IDX], n),
        entry,
        "HALT did not resume at src_a"
    );
    assert_eq!(m.ops_left, 10_000 - 3);
    // ...and the *next* share runs again: HALT ends a step, not a life.
    assert_eq!(m.run_ops(9_999), 3);
    assert_eq!(m.ops_done, 6);
}

/// The whole reason `Halt` exists: without it, a program's meaning is a
/// function of `--hard-ops-budget`, because the body silently repeats
/// `share / length` times per step. Same genome, two budgets 1000× apart.
///
/// The two variants differ in **exactly one cell** — the tail opcode — which is
/// the mutational distance claim in `Opcode::Halt`.
///
/// The tight budget has to be one the body can still *afford*: the allowance is
/// `hard_ops_budget / n_bits` per step (`chem::ops_per_step`), and below the body's
/// own cost the program is starved rather than repeated, which is a different
/// claim from this one. 200 stream bits × 2 units of body = 400.
#[test]
fn halt_makes_semantics_independent_of_the_budget() {
    let n = BULK_START + 64;
    let entry = BULK_START;
    let konst = BULK_START + 32;
    let build = |tail: Opcode| {
        let mut g = vec![0.5f32; n];
        g[IP_IDX] = encode_ip(entry);
        byte_ports(&mut g);
        g[konst] = 0.05;
        // motor[3] += 0.05. Lane 3 is inside the eight-bit emission, so it is
        // actually scored — a lane past the emission length would leave both
        // variants emitting the same thing and the control below vacuous.
        g[entry] = encode_opcode(Opcode::SatAdd);
        g[entry + 1] = encode_addr_at(MOTOR_BASE + 3, entry);
        g[entry + 2] = encode_addr_at(MOTOR_BASE + 3, entry);
        g[entry + 3] = encode_addr_at(konst, entry);
        g[entry + 4] = encode_opcode(tail);
        g[entry + 5] = encode_addr_at(0, entry + 4);
        g[entry + 6] = encode_addr_at(entry, entry + 4);
        g[entry + 7] = encode_addr_at(0, entry + 4);
        g
    };
    let (halting, looping) = (build(Opcode::Halt), build(Opcode::Jmp));
    let differing = (0..n).filter(|&i| halting[i] != looping[i]).count();
    assert_eq!(differing, 1, "HALT must be one cell from the tail JMP");

    let stream = ByteStream::from_str("the quick brown fox jumps");
    let sl = stream.slice(0, stream.n_cp());
    let bpb = |g: &[f32], budget| eval_genome(g, &sl, 0, 1e-6, budget).bpb();

    assert_eq!(sl.n_bits(), 200);
    let (tight, loose) = (bpb(&halting, 400), bpb(&halting, 4_000_000));
    assert!(
        (tight - loose).abs() < 1e-12,
        "HALT semantics still move with the budget: {tight} vs {loose}"
    );
    // The control: with the tail JMP the identical program is a different one.
    let (jt, jl) = (bpb(&looping, 400), bpb(&looping, 4_000_000));
    assert!(
        (jt - jl).abs() > 0.1,
        "control failed — the loop was already budget-invariant ({jt} vs {jl})"
    );
    // And it costs what it says: 2 units per step, not the whole share.
    let s = eval_genome(&halting, &sl, 0, 1e-6, 4_000_000);
    assert_eq!(s.ops_executed, 2 * s.n_steps);
}

/// An organism that halts immediately must be *inert*, not dead: scoring
/// continues off whatever its genome left in the motor patch. This is the
/// cheapest degenerate strategy `Halt` opens up, so it must at least be
/// measurable — and `fitness::score` must not pay for it.
#[test]
fn halting_at_entry_emits_the_genomes_own_motor_cells() {
    let n = BULK_START + 64;
    let entry = BULK_START;
    let mut g = vec![0.5f32; n];
    g[IP_IDX] = encode_ip(entry);
    byte_ports(&mut g);
    g[entry] = encode_opcode(Opcode::Halt);
    g[entry + 1] = encode_addr_at(0, entry);
    g[entry + 2] = encode_addr_at(entry, entry);
    g[entry + 3] = encode_addr_at(0, entry);

    let text = "the quick brown fox jumps over the lazy dog";
    let stream = ByteStream::from_str(text);
    let sl = stream.slice(0, stream.n_cp());
    // Store the in-sample bit marginal in the motor patch by hand.
    let (marg, marg_bpb) = byte_pos_marginals(&sl, 1e-6);
    for b in 0..LANES {
        g[MOTOR_BASE + b] = marg[b] as f32;
    }
    let s = eval_genome(&g, &sl, 0, 1e-6, 4_000_000);
    assert_eq!(s.ops_executed, s.n_steps, "one HALT per step, nothing else");
    assert!(
        (s.bpb() - marg_bpb).abs() < 1e-3,
        "stored-marginal emitter: {} vs oracle {marg_bpb}",
        s.bpb()
    );
}

/// The decisive test for the whole addressing change: **appending cells to a
/// working program must not change what it predicts, at all.**
///
/// The old scheme failed this catastrophically — every address was
/// `floor(cell·L)`, so one extra cell rescaled the entire program at once. On
/// the `full_cp6` champion, growing 512 → 528 cost +34.7 bpb with no content
/// mutation whatsoever, which is why the length channel could never ratchet and
/// populations collapsed onto constant emitters.
///
/// The organism here is a real one, not a stub: a per-lane conditional emitter
/// (constant refresh, `Lerp` on the previous codepoint's bit, `Halt` tail) with
/// its constants and weight held in data cells the code names by address. Every
/// operand class the ISA has is exercised — port, sensor, motor, and bulk data.
///
/// Padding is blank tape (0.5 → bin 8 → `Nop`) appended at the end, with `IP`
/// restamped exactly as `genome::replicate::finalize_zygote` does at birth.
#[test]
fn appending_cells_does_not_change_what_a_program_predicts() {
    let text = "the quick brown fox jumps over the lazy dog, and again and again";
    let stream = ByteStream::from_str(text);
    let sl = stream.slice(0, stream.n_cp());
    let (marg, _) = byte_pos_marginals(&sl, 1e-6);

    // Run the *same* program twice: once low enough that every operand encodes
    // absolutely, and once above `ADDR_ABS_WINDOW` where its own state can only
    // be named PC-relatively. Only the second exercises the branch that carries
    // a displacement, and the original version of this test had no such case —
    // it was checking that `n` does not appear in a formula that never used it.
    for prog in [BULK_START, 1200usize] {
        let jmp_at = prog + LANES * 8;
        let const_base = jmp_at + 4;
        let w_at = const_base + LANES;
        let n = w_at + 1;

        let mut g = vec![0.5f32; n];
        g[IP_IDX] = encode_ip(prog);
        byte_ports(&mut g);
        g[w_at] = 0.15;
        for b in 0..LANES {
            g[const_base + b] = marg[b] as f32;
            let at = prog + b * 8;
            g[at] = encode_opcode(Opcode::Copy);
            g[at + 1] = encode_addr_at(MOTOR_BASE + b, at);
            g[at + 2] = encode_addr_at(const_base + b, at);
            g[at + 3] = encode_addr_at(0, at);
            g[at + 4] = encode_opcode(Opcode::Lerp);
            g[at + 5] = encode_addr_at(MOTOR_BASE + b, at + 4);
            g[at + 6] = encode_addr_at(SENSOR_BASE + b, at + 4);
            g[at + 7] = encode_addr_at(w_at, at + 4);
        }
        g[jmp_at] = encode_opcode(Opcode::Halt);
        g[jmp_at + 1] = encode_addr_at(0, jmp_at);
        g[jmp_at + 2] = encode_addr_at(prog, jmp_at);
        g[jmp_at + 3] = encode_addr_at(0, jmp_at);

        // The fixture has to be the branch it claims to be.
        let relative = |cell: f32| {
            (cell.clamp(0.0, 1.0) * ADDR_UNITS as f32).floor() as usize >= ADDR_ABS_WINDOW
        };
        let rel_ops = (0..LANES)
            .filter(|&b| relative(g[prog + b * 8 + 2]) && relative(g[prog + b * 8 + 7]))
            .count();
        if prog >= ADDR_ABS_WINDOW {
            assert_eq!(
                rel_ops, LANES,
                "high fixture is not using the relative branch"
            );
            assert!(
                relative(g[jmp_at + 2]),
                "high fixture's loop-back is not relative"
            );
        } else {
            assert_eq!(rel_ops, 0, "low fixture should be entirely absolute");
        }

        let base = eval_genome(&g, &sl, 0, 1e-6, 4_194_304);
        // Sanity: the fixture must actually be doing something, or invariance is
        // the trivial invariance of a program that never runs.
        assert!(base.ops_executed == (2 * LANES + 1) * base.n_steps);
        assert!(base.bpb().is_finite() && base.bpb() > 0.0);

        for pad in [1usize, 4, 16, 512, 1024, 4096] {
            let mut grown = g.clone();
            grown.resize(n + pad, 0.5);
            grown[IP_IDX] = encode_ip(prog);
            let s = eval_genome(&grown, &sl, 0, 1e-6, 4_194_304);
            assert_eq!(
                s.ops_executed, base.ops_executed,
                "prog={prog} +{pad} cells changed the instruction trace"
            );
            assert!(
                (s.bpb() - base.bpb()).abs() < 1e-12,
                "prog={prog} +{pad} cells moved bpb: {} vs {}",
                s.bpb(),
                base.bpb()
            );
        }
    }
}

/// The other half of the growth story, stated as a measurement rather than
/// assumed away: growth **does** change what a dangling operand means.
///
/// `decode_addr` never moves a reference that resolves, but liveness is a
/// function of `n`, so a reference that pointed past the end starts pointing at
/// a cell. That is not a bug to be suppressed — suppressing it would need
/// data-dependent conditional *execution* — but it is the semantic cost of the
/// operator, and it should be visible in a test rather than a surprise in a run.
#[test]
fn growth_activates_a_dangling_operand_and_the_trace_shows_it() {
    let at = BULK_START;
    let src = 900usize; // absolute, so the same cell at every length
    let short = 700usize; // ...but past the end here
    let build = |len: usize| {
        let mut g = vec![0.5f32; len];
        g[IP_IDX] = encode_ip(at);
        byte_ports(&mut g);
        g[at] = encode_opcode(Opcode::Copy);
        g[at + 1] = encode_addr_at(MOTOR_BASE, at);
        g[at + 2] = encode_addr_at(src, at);
        g[at + 3] = encode_addr_at(0, at);
        if len > src {
            g[src] = 0.875;
        }
        g
    };

    // Short tape: the read dangles, so it yields NULL_READ and the write lands.
    let g = build(short);
    assert_eq!(decode_addr(g[at + 2], at, short), None);
    let mut m = Machine::from_genome(&g, 4);
    assert_eq!(
        m.run_ops(1),
        1,
        "a dangling read is still executed and charged"
    );
    assert_eq!(m.c[MOTOR_BASE], 0.0, "dangling read must yield NULL_READ");
    assert_eq!(
        m.null_ops, 0,
        "the destination is live, so the write is not dropped"
    );
    assert_eq!(m.dangling_ops, 1);

    // Grown: the same cell value now names a cell, and the program means
    // something else. Same word, same `ip`, same encoding — only `n` moved.
    let g = build(1024);
    assert_eq!(decode_addr(g[at + 2], at, 1024), Some(src));
    let mut m = Machine::from_genome(&g, 4);
    assert_eq!(m.run_ops(1), 1);
    assert_eq!(m.c[MOTOR_BASE], 0.875);
    assert_eq!(m.dangling_ops, 0);
}

/// The same invariance for the seeds the population actually starts from,
/// which is what makes a growth mutation survivable in generation 1.
#[test]
fn appending_cells_does_not_change_what_a_seed_predicts() {
    use bitlearn::genome::seeds::{
        seed_predictor_identity_replicator, seed_predictor_mutating_replicator,
    };
    let stream = ByteStream::from_str("the quick brown fox jumps over the lazy dog");
    let sl = stream.slice(0, stream.n_cp());
    let n = 1024usize;
    for g in [
        seed_predictor_mutating_replicator(n, 6),
        seed_predictor_identity_replicator(n),
    ] {
        let base = eval_genome(&g, &sl, 0, 1e-6, 1_000_000).bpb();
        for pad in [1usize, 16, 512, 4096] {
            let mut grown = g.clone();
            grown.resize(n + pad, 0.5);
            grown[IP_IDX] = encode_ip(bitlearn::genome::seeds::predict_entry(n + pad));
            let got = eval_genome(&grown, &sl, 0, 1e-6, 1_000_000).bpb();
            assert!((got - base).abs() < 1e-12, "+{pad}: {got} vs {base}");
        }
    }
}

/// A write to `IP_IDX` is a computed jump, and it must obey the *operand* frame
/// — the same law `Jmp` obeys — so that it too survives growth. Decoding it as
/// `floor(cell·n)` would leave one fraction-of-`L` quantity in the ISA, and it
/// is the one attached to control flow.
#[test]
fn a_computed_jump_is_position_independent() {
    let n = 2048usize;
    // `Copy IP, src` at `entry`, landing on a `Halt` that self-targets so the
    // parked IP reports where the jump went. Both operand branches are
    // exercised: a target inside the absolute window, and one above it that
    // only the relative branch can name.
    let jump = |len: usize, entry: usize, cell: f32| {
        let src = entry + 40;
        let mut g = vec![0.5f32; len];
        g[IP_IDX] = encode_ip(entry);
        byte_ports(&mut g);
        // The jump target lives in a data cell, decoded in `entry`'s frame.
        g[src] = cell;
        g[entry] = encode_opcode(Opcode::Copy);
        g[entry + 1] = encode_addr_at(IP_IDX, entry);
        g[entry + 2] = encode_addr_at(src, entry);
        g[entry + 3] = encode_addr_at(0, entry);
        g
    };
    let park = |g: &mut Vec<f32>, at: usize| {
        g[at] = encode_opcode(Opcode::Halt);
        g[at + 1] = encode_addr_at(0, at);
        g[at + 2] = encode_addr_at(at, at);
        g[at + 3] = encode_addr_at(0, at);
    };

    for (entry, target) in [(BULK_START, BULK_START + 24), (1400usize, 1424usize)] {
        // Assert the case is the branch we think it is.
        if target < ADDR_ABS_WINDOW {
            assert!(entry == BULK_START);
        } else {
            assert!(target.abs_diff(entry) < ADDR_FINE_REACH);
        }
        for pad in [0usize, 1, 16, 512, 4096] {
            let len = n + pad;
            let mut g = jump(len, entry, encode_addr_at(target, entry));
            park(&mut g, target);
            let mut m = Machine::from_genome(&g, 100);
            assert_eq!(
                m.run_ops(100),
                2,
                "entry={entry} pad={pad}: did not land on Halt"
            );
            assert_eq!(
                decode_ip(m.c[IP_IDX], len),
                target,
                "entry={entry} pad={pad}"
            );
        }
    }

    // A computed jump whose target **dangles** falls through to `ip + 4`. The
    // instruction still runs and is still charged — see `NULL_READ`. `u = 1024`
    // is offset −512, which from `BULK_START` is a negative address at every
    // length, so this case cannot silently become live as the tape grows.
    let dangler = (ADDR_ABS_WINDOW as f32 + 0.5) / ADDR_UNITS as f32;
    assert_eq!(decode_addr(dangler, BULK_START, 1 << 20), None);
    for pad in [0usize, 1, 16, 512, 4096] {
        let len = n + pad;
        let mut g = jump(len, BULK_START, dangler);
        park(&mut g, BULK_START + 4);
        let mut m = Machine::from_genome(&g, 100);
        assert_eq!(
            m.run_ops(100),
            2,
            "pad={pad}: dangling jump did not fall through"
        );
        assert_eq!(decode_ip(m.c[IP_IDX], len), BULK_START + 4, "pad={pad}");
    }
}

/// Cell `IP_IDX` is program-**readable**, so how it is encoded is part of the
/// ISA's position independence rather than an implementation detail. Framed as
/// `floor(cell·n)`, `Copy IP, IP` at `ip = 340` jumped to 681 on a 1024-cell
/// tape and 680 on a 1025-cell one — appending one cell moved control flow —
/// and `Copy motor, IP` made an emitted probability a function of `L`. Framed
/// against `ABSOLUTE_N_MAX`, both are constant.
#[test]
fn the_ip_cell_reads_the_same_at_every_length() {
    use bitlearn::config::ABSOLUTE_N_MAX;

    // The stored value does not move with `n`, and decode is its exact inverse
    // for every position a legal tape can hold.
    for idx in [0usize, 1, BULK_START, 1023, 1024, 4095, ABSOLUTE_N_MAX - 1] {
        let cell = encode_ip(idx);
        for n in [1024usize, 1025, 2048, 4096, ABSOLUTE_N_MAX] {
            if idx < n {
                assert_eq!(decode_ip(cell, n), idx, "idx={idx} n={n}");
            }
        }
    }

    // `Copy IP, IP` — the defect's own witness. The target is whatever the
    // entry encoding decodes to as an *operand*; all that matters is that it is
    // the same address at every length.
    let entry = BULK_START;
    let mut seen = None;
    for len in [1024usize, 1025, 1040, 2048, 4096, ABSOLUTE_N_MAX] {
        let mut g = vec![0.5f32; len];
        g[IP_IDX] = encode_ip(entry);
        byte_ports(&mut g);
        g[entry] = encode_opcode(Opcode::Copy);
        g[entry + 1] = encode_addr_at(IP_IDX, entry);
        g[entry + 2] = encode_addr_at(IP_IDX, entry);
        g[entry + 3] = encode_addr_at(0, entry);
        let mut m = Machine::from_genome(&g, 1);
        assert_eq!(m.run_ops(1), 1);
        let landed = decode_ip(m.c[IP_IDX], len);
        assert_eq!(*seen.get_or_insert(landed), landed, "len={len}");
    }
}

/// A tile op whose bases dangle computes nothing, but it is still charged the
/// **optimal 64** rather than 1.
///
/// Charging 1 made compute cost a function of liveness, and liveness is exactly
/// what growth changes: a loop of dangling tile ops ran 64 iterations per
/// budget unit, and the moment duplication brought its bases into range the
/// same loop ran 64× fewer times per step. Cost is a property of the
/// instruction — the same rule that makes a dangling *read* cost 1, not 0.
#[test]
fn a_dangling_tile_op_costs_the_same_as_a_live_one() {
    use bitlearn::chem::block_mac_cost_optimal;

    let at = BULK_START;
    // 16-aligned, non-overlapping, contiguous once the tape is long enough:
    // the live cost is then exactly the optimal 64, so any difference in charge
    // is the liveness cliff and nothing else.
    let (c_base, a_base, b_base) = (256usize, 512, 768);
    let build = |len: usize| {
        let mut g = vec![0.5f32; len];
        g[IP_IDX] = encode_ip(at);
        g[at] = encode_opcode(Opcode::BlockMac);
        g[at + 1] = encode_addr_at(c_base, at);
        g[at + 2] = encode_addr_at(a_base, at);
        g[at + 3] = encode_addr_at(b_base, at);
        g
    };
    let opt = block_mac_cost_optimal();
    assert_eq!(opt, 64);

    // Short tape: `b_base` is past the end, so the op is inert.
    let short = build(600);
    assert_eq!(decode_addr(short[at + 3], at, 600), None);
    let mut m = Machine::from_genome(&short, 1000);
    assert_eq!(m.run_ops(opt), opt, "dangling tile op was not charged");
    assert_eq!(m.null_ops, 1, "dangling tile op must count as inert");
    // …and below that price it is stalled over — one unit charged, never
    // executed — exactly like a live one.
    let mut m = Machine::from_genome(&short, 1000);
    m.run_ops(opt - 1);
    assert_eq!(m.stalled_ops, 1, "an unpayable dangling tile op must stall");
    assert_eq!(
        m.null_ops, 0,
        "a stalled word never ran, so it is not inert"
    );

    // Grow the tape until every base resolves: the charge is unchanged.
    let long = build(1024);
    assert_eq!(decode_addr(long[at + 3], at, 1024), Some(b_base));
    let mut m = Machine::from_genome(&long, 1000);
    assert_eq!(
        m.run_ops(opt),
        opt,
        "growth changed what the same word costs"
    );
    assert_eq!(m.null_ops, 0);
    // …and the stall behaviour below the price is unchanged by growth too.
    let mut m = Machine::from_genome(&long, 1000);
    m.run_ops(opt - 1);
    assert_eq!(m.stalled_ops, 1, "growth changed the stall behaviour");
}
