// bitlearn soft-bit VM batch eval — raw UTF-8 bit stream.
// One CUDA thread = one agent.
//
// Memory layout (cell-major for coalesced same-index loads across a warp):
//   genomes / c_workspace: index = cell * pop + agent
//
// Port layout (must match src/config.rs):
//   C[0]=IP, C[1]=LEN, C[2]=K_IN (sensor reach, bits), C[3]=K_OUT (emission
//   length, bits), sensor / motor patches, then free bulk.
//
// ISA: NUM_OPCODES=16 soft bins; 0..7 scalar ops, 8..14 reserved NOP, 15=BLOCK_MAC.
// BLOCK_MAC: C_tile += (A'_tile @ B'_tile)/k, k=16, centered cells x' = 2x-1.
// Cost = ceil(k^3 / η * waste), η=64 (bf16/TC-class efficiency assumption);
// waste>=1 for unaligned/wrap/overlap (matches src/chem/gemm.rs).
// Optimal aligned tile → 64 budget units, not raw 4096.

#ifndef BITLEARN_MAX_CASES
#error "define BITLEARN_MAX_CASES (build.rs passes -DBITLEARN_MAX_CASES)"
#endif

#include <stdint.h>
#include <math.h>

enum {
    OP_NOP = 0, OP_COPY = 1, OP_NAND = 2, OP_AVG = 3,
    OP_MUL = 4, OP_SATADD = 5, OP_JMP = 6, OP_LUT = 7,
    OP_LERP = 9,
    OP_HALT = 10,
    // Blend toward the complement of src_a. Bin 11, was reserved-NOP.
    // Rate semantics identical to OP_LERP, so cb==0 (incl. dangling src_b)
    // is an exact no-op. (chem/isa.rs::Opcode::NLerp)
    OP_NLERP = 11,
    // Bin 15, not 8: floor(0.5*16)==8, so a blank/random tape would otherwise
    // decode to the 64-unit tile op. Bins 8, 12..14 are reserved → NOP. (chem/isa.rs)
    OP_BLOCK_MAC = 15,
    NUM_OPCODES = 16,
    K_TILE = 16,
    GEMM_EFFICIENCY = 64,  // optimal cost = k^3 / 64 = 64
    // Operand addressing (chem/isa.rs): power-of-two cell quantization, a low
    // absolute window covering the ports, IP-relative beyond it.
    ADDR_UNITS = 2048,
    ADDR_ABS_WINDOW = 1024,
    // Index half-width of the relative region, NOT the reach in cells.
    ADDR_REL_REACH = 512,
    // |t| < ADDR_FINE_REACH means exactly t cells; beyond it the map is
    // quadratic so the reach spans the whole tape at any length while local
    // edits keep one-cell resolution. (chem/isa.rs::rel_offset)
    ADDR_FINE_REACH = 384,
    // IP frame (chem/isa.rs::decode_ip): a constant, NOT n.
    ABSOLUTE_N_MAX = 16384,
    // Per-thread lexicase accumulator bound. Defined by `build.rs`, which pushes
    // the same number into Rust as `config::MAX_LEXICASE_CASES` — the two must
    // agree or `n_cases` past the bound is an out-of-bounds local write here with
    // no host-visible symptom. No default on purpose: divergence must not be
    // reachable by compiling this file another way.
    MAX_CASES = BITLEARN_MAX_CASES
};

// Value a dangling source operand reads as: no signal, not a certainty.
#define NULL_READ 0.0f

enum {
    IP_IDX = 0,
    LEN_IDX = 1,
    K_IN_IDX = 2,
    K_OUT_IDX = 3,
    SENSOR_BASE = 4,
    SENSOR_CELLS = 168,
    MOTOR_BASE = SENSOR_BASE + SENSOR_CELLS,
    MOTOR_CELLS = 168,
    BULK_START = MOTOR_BASE + MOTOR_CELLS,
    // Raw-bit I/O: the sensor reach and the emission length are counted in
    // stream bits, and each is bounded by its patch.
    SENSOR_BITS_MAX = SENSOR_CELLS,
    MOTOR_BITS_MAX = MOTOR_CELLS
};

__device__ __forceinline__ float clamp01f(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

__device__ __forceinline__ int decode_opcode(float cell) {
    float c = clamp01f(cell);
    int code = (int)floorf(c * (float)NUM_OPCODES);
    if (code > NUM_OPCODES - 1) code = NUM_OPCODES - 1;
    if (code < 0) code = 0;
    // Reserved bins 8..14 act as NOP (handled in switch default).
    return code;
}

__device__ __forceinline__ int tile_contiguous(int base, int n) {
    int span = K_TILE * K_TILE;
    return n >= span && base <= n - span;
}

// Integer waste milli-units (1000=1.0) — must match src/chem/gemm.rs exactly.
__device__ __forceinline__ int block_mac_cost(int n, int a_base, int b_base, int c_base) {
    int k = K_TILE;
    int flops = k * k * k; // 4096
    int eta = GEMM_EFFICIENCY; // 64
    int waste_m = 1000;
    int bases[3] = {a_base, b_base, c_base};
    // Two passes, alignment then contiguity — the same order as the Rust, not
    // interleaved per base. `waste_m * 3 / 2` truncates, so the order the
    // multipliers are applied in is part of the result. (Both orders happen to
    // agree on all 64 predicate combinations, but agreeing by arithmetic
    // accident is not the same as matching, and the next multiplier added here
    // would not be so lucky.)
    for (int i = 0; i < 3; ++i) {
        if (bases[i] % k != 0) waste_m = waste_m * 3 / 2;
    }
    for (int i = 0; i < 3; ++i) {
        if (!tile_contiguous(bases[i], n)) waste_m = waste_m * 2;
    }
    int span = k * k;
    if ((c_base < a_base + span && a_base < c_base + span) ||
        (c_base < b_base + span && b_base < c_base + span))
        waste_m = waste_m * 5 / 4;
    if (waste_m < 1000) waste_m = 1000;
    // ceil(flops * waste_m / (eta * 1000))
    int den = eta * 1000;
    int cost = (flops * waste_m + den - 1) / den;
    return cost < 1 ? 1 : cost;
}

// Operand address decode — must match src/chem/isa.rs::decode_addr exactly.
//
//   u = floor(c * 2048)                      (clamped to 2047)
//   u <  1024  -> absolute:  addr = u
//   u >= 1024  -> relative:  addr = ip + (u - 1024) - 512
//   returns -1 ("dangling") when addr falls outside [0, n)
//
// 2048 is a power of two so floorf(c * 2048.0f) is exact in f32 and this agrees
// with the Rust interpreters bit-for-bit; there is deliberately no division.
// `n` enters ONLY in the liveness test, which is what makes appending cells
// leave every reference that resolves exactly where it was.
__device__ __forceinline__ int decode_addr(float cell, int ip, int n) {
    float c = clamp01f(cell);
    int u = (int)floorf(c * (float)ADDR_UNITS);
    if (u > ADDR_UNITS - 1) u = ADDR_UNITS - 1;
    if (u < 0) u = 0;
    int a;
    if (u < ADDR_ABS_WINDOW) {
        a = u;
    } else {
        int t = (u - ADDR_ABS_WINDOW) - ADDR_REL_REACH;
        int k = (t < 0) ? -t : t;
        int mag;
        if (k < ADDR_FINE_REACH) {
            mag = k;
        } else {
            int dd = k - ADDR_FINE_REACH;
            mag = ADDR_FINE_REACH + dd * dd;
        }
        a = ip + ((t < 0) ? -mag : mag);
    }
    return (a >= 0 && a < n) ? a : -1;
}

// IP frame. Framed against ABSOLUTE_N_MAX, **not** n — cell 0 is readable by
// the program (`Copy motor, IP` reads it; `Lerp IP, x, y` writes it), so a
// length-relative frame made both emitted probabilities and computed jumps move
// when the tape grew. 16384 is a power of two, so this is exact in f32 and
// agrees with src/chem/isa.rs bit-for-bit. `n` enters only as the final clamp.
//
// A program *writing* cell 0 is a computed jump and goes through decode_addr in
// the writing instruction's operand frame instead — see chem/isa.rs.
__device__ __forceinline__ int decode_ip(float cell, int n) {
    float c = clamp01f(cell);
    int a = (int)floorf(c * (float)ABSOLUTE_N_MAX);
    if (a > ABSOLUTE_N_MAX - 1) a = ABSOLUTE_N_MAX - 1;
    if (a < 0) a = 0;
    int nm1 = n - 1;
    return a < nm1 ? a : nm1;
}

__device__ __forceinline__ float encode_ip(int idx) {
    int i = idx;
    if (i < 0) i = 0;
    if (i > ABSOLUTE_N_MAX - 1) i = ABSOLUTE_N_MAX - 1;
    return ((float)i + 0.5f) / (float)ABSOLUTE_N_MAX;
}

/// Soft cell -> width in 1..=max. Must match `config::decode_width` exactly.
__device__ __forceinline__ int decode_width(float cell, int max_w) {
    float c = clamp01f(cell);
    int bin = (int)floorf(c * (float)max_w);
    if (bin > max_w - 1) bin = max_w - 1;
    if (bin < 0) bin = 0;
    return bin + 1;
}

/// Lexicase case of stream bit `p`. Must match `fitness::score::case_of_bit`.
/// mode 0 = contiguous chunks, mode 1 = bit lanes.
__device__ __forceinline__ int case_of_bit(int p, int n_cases, int n_bits, int mode) {
    if (n_cases <= 0 || n_bits <= 0) return 0;
    if (mode == 1) return p % n_cases;
    int c = (int)(((long long)p * n_cases) / n_bits);
    return c < n_cases ? c : n_cases - 1;
}

__device__ __forceinline__ double binary_nll_bits(uint8_t x, double p) {
    if (x != 0) return -log2(p);
    return -log2(1.0 - p);
}

/// Per-step compute allowance. Must match `chem::ops_per_step` exactly.
/// Fixed for the whole life: it depends on the window, never on how many steps
/// the organism's emission length implies, which is what gives emission length
/// a price (see `fitness::score`).
__device__ __forceinline__ int ops_per_step(int B, int hard_budget, int n_bits) {
    if (B > 0) return B;
    int d = n_bits > 1 ? n_bits : 1;
    int s = hard_budget / d;
    return s > 1 ? s : 1;
}

/// Work units granted over `n_steps` emissions. Matches `chem::ops_granted`.
__device__ __forceinline__ uint32_t ops_granted(int share, int n_steps, int hard_budget) {
    long long g = (long long)share * (long long)n_steps;
    if (g > (long long)hard_budget) g = (long long)hard_budget;
    if (g < 0) g = 0;
    return (uint32_t)g;
}

// Cell-major: C[cell * pop + agent]
#define CAT(base, cell, agent, pop) ((base)[(size_t)(cell) * (size_t)(pop) + (size_t)(agent)])

__device__ __forceinline__ int tile_index(int base, int i, int j, int n) {
    int idx = base + i * K_TILE + j;
    // Positive modulo for wrap (bases are already in 0..n-1).
    int r = idx % n;
    if (r < 0) r += n;
    return r;
}

// C_tile += (A'_tile @ B'_tile) / k, centered cells x' = 2x-1; clamp01 write.
// Must match chem/gemm.rs::write_tile_mac exactly (see tests/gpu_parity.rs).
// Returns 1 if any written cell was IP_IDX.
__device__ int exec_block_mac(float* C, int agent, int pop, int n,
                              int c_base, int a_base, int b_base) {
    float a_tile[K_TILE * K_TILE];
    float b_tile[K_TILE * K_TILE];
    float c_tile[K_TILE * K_TILE];
    for (int i = 0; i < K_TILE; ++i) {
        for (int j = 0; j < K_TILE; ++j) {
            int t = i * K_TILE + j;
            a_tile[t] = clamp01f(CAT(C, tile_index(a_base, i, j, n), agent, pop));
            b_tile[t] = clamp01f(CAT(C, tile_index(b_base, i, j, n), agent, pop));
            c_tile[t] = clamp01f(CAT(C, tile_index(c_base, i, j, n), agent, pop));
        }
    }
    const float inv_k = 1.0f / (float)K_TILE;
    int wrote_ip = 0;
    for (int i = 0; i < K_TILE; ++i) {
        for (int j = 0; j < K_TILE; ++j) {
            float dot = 0.0f;
            for (int p = 0; p < K_TILE; ++p) {
                dot += (2.0f * a_tile[i * K_TILE + p] - 1.0f)
                     * (2.0f * b_tile[p * K_TILE + j] - 1.0f);
            }
            int idx = tile_index(c_base, i, j, n);
            CAT(C, idx, agent, pop) = clamp01f(c_tile[i * K_TILE + j] + dot * inv_k);
            if (idx == IP_IDX) wrote_ip = 1;
        }
    }
    return wrote_ip;
}

// Hard-IP shadow: only re-decode soft IP when a write targets IP_IDX.
// `ops` is a budget-unit share. BLOCK_MAC cost is geometry-weighted (gemm.rs).
// If unaffordable: stop without write / without advancing IP.
__device__ int run_ops(float* C, int agent, int pop, int n, int ops, int* ops_left) {
    if (n < 4 || ops <= 0 || *ops_left <= 0) return 0;
    int spent = 0;
    int hard_ip = decode_ip(CAT(C, IP_IDX, agent, pop), n);
    while (spent < ops && *ops_left > 0) {
        int ip = hard_ip;
        float op_cell = CAT(C, ip, agent, pop);
        float d_cell  = CAT(C, (ip + 1) % n, agent, pop);
        float a_cell  = CAT(C, (ip + 2) % n, agent, pop);
        float b_cell  = CAT(C, (ip + 3) % n, agent, pop);
        // All three operands decode against the same instruction `ip`, so
        // aliasing by equal cell value resolves to one address and one liveness.
        int opcode = decode_opcode(op_cell);
        int d = decode_addr(d_cell, ip, n);
        int a = decode_addr(a_cell, ip, n);
        int b = decode_addr(b_cell, ip, n);
        int mac_ok = (d >= 0 && a >= 0 && b >= 0);
        // A tile op with any base dangling computes nothing but is still
        // charged the optimal 64 — cost is a property of the instruction, not
        // of its data. Charging 1 put a 64x compute cliff exactly where growth
        // acts. See Machine::run_ops in src/chem/machine.rs.
        int cost = 1;
        if (opcode == OP_BLOCK_MAC) {
            // ceil(k^3 / eta), the same expression as block_mac_cost_optimal() in
            // src/chem/gemm.rs. Written as a ceiling and not 4096/64 so that a
            // change to GEMM_EFFICIENCY cannot silently split CPU/GPU parity.
            cost = mac_ok ? block_mac_cost(n, a, b, d)
                          : ((K_TILE * K_TILE * K_TILE + GEMM_EFFICIENCY - 1) / GEMM_EFFICIENCY);
        }
        if (cost > *ops_left || cost > ops - spent) {
            break;
        }

        float ca = (a >= 0) ? CAT(C, a, agent, pop) : NULL_READ;
        float cb = (b >= 0) ? CAT(C, b, agent, pop) : NULL_READ;

        if (opcode == OP_JMP || opcode == OP_HALT) {
            // JMP/HALT read only src_a, so dest/src_b are never liveness fuses
            // for them; a dangling target falls through to the next word.
            hard_ip = (a >= 0) ? a : (ip + 4) % n;
            CAT(C, IP_IDX, agent, pop) = encode_ip(hard_ip);
            spent += cost;
            *ops_left -= cost;
            // HALT is JMP + end-of-step: the organism picks where its share
            // stops, so its semantics do not depend on the budget schedule.
            if (opcode == OP_HALT) break;
            continue;
        }

        int wrote_ip = 0;
        // A dangling destination drops the write; the instruction still runs
        // and is still charged. See NULL_READ in chem/isa.rs for why this is
        // not a skip.
        #define STORE(v) do { if (d >= 0) { CAT(C, d, agent, pop) = (v); wrote_ip = (d == IP_IDX); } } while (0)
        switch (opcode) {
            case OP_NOP: break;
            case OP_COPY:
                STORE(ca);
                break;
            case OP_NAND:
                STORE(clamp01f(1.0f - ca * cb));
                break;
            case OP_AVG:
                STORE(clamp01f(0.5f * (ca + cb)));
                break;
            case OP_MUL:
                STORE(clamp01f(ca * cb));
                break;
            case OP_SATADD:
                STORE(clamp01f(ca + cb));
                break;
            case OP_LUT:
                STORE(clamp01f(ca + cb - 0.5f));
                break;
            case OP_NLERP: {
                // dest += ((1 − src_a) − dest)·src_b. See Opcode::NLerp.
                float cd = (d >= 0) ? CAT(C, d, agent, pop) : NULL_READ;
                STORE(clamp01f(cd + ((1.0f - ca) - cd) * cb));
                break;
            }
            case OP_LERP: {
                // dest += (src_a − dest)·src_b. See Opcode::Lerp in chem/isa.rs.
                float cd = (d >= 0) ? CAT(C, d, agent, pop) : NULL_READ;
                STORE(clamp01f(cd + (ca - cd) * cb));
                break;
            }
            case OP_BLOCK_MAC:
                if (mac_ok) wrote_ip = exec_block_mac(C, agent, pop, n, d, a, b);
                break;
            default:
                // Reserved 8, 11..14: NOP
                break;
        }
        #undef STORE
        if (wrote_ip) {
            // Computed jump: resolves in the operand frame of the writing
            // instruction (dangling -> fall through), then canonicalised.
            // Mirrors Machine::run_ops; decode_ip here would make computed
            // jumps fraction-of-L and break growth invariance.
            int t = decode_addr(CAT(C, IP_IDX, agent, pop), ip, n);
            hard_ip = (t >= 0) ? t : ((ip + 4) % n);
        } else {
            hard_ip = (ip + 4) % n;
        }
        CAT(C, IP_IDX, agent, pop) = encode_ip(hard_ip);
        spent += cost;
        *ops_left -= cost;
    }
    return spent;
}

/// The `s_bits` stream bits immediately before `pos`, most recent last.
///
/// Bits off the front of the window stay at the blank-tape neutral 0.5, which no
/// real bit can take, so "no history" is distinguishable from "a zero bit". Same
/// for the unused tail of the patch. Mirrors `Machine::inject_sensor_bits`.
__device__ void inject_sensor_bits(
    float* C, int agent, int pop, int n,
    const uint8_t* bits, int n_bits,
    int pos, int s_bits
) {
    if (n < MOTOR_BASE) return;
    if (s_bits < 1) s_bits = 1;
    if (s_bits > SENSOR_BITS_MAX) s_bits = SENSOR_BITS_MAX;
    for (int i = 0; i < SENSOR_CELLS; ++i)
        CAT(C, SENSOR_BASE + i, agent, pop) = 0.5f;
    for (int slot = 0; slot < s_bits; ++slot) {
        int i = pos - s_bits + slot;
        if (i < 0 || i >= n_bits) continue;
        CAT(C, SENSOR_BASE + slot, agent, pop) = (bits[i] != 0) ? 1.0f : 0.0f;
    }
}

/// genomes / c_workspace: cell-major [n_max * pop]
/// lengths: [pop]
extern "C" __global__
void eval_agents(
    const float* __restrict__ genomes,
    const uint32_t* __restrict__ lengths,
    float* __restrict__ c_workspace,
    const uint8_t* __restrict__ bits,
    double* __restrict__ nll_out,
    double* __restrict__ bpb_out,
    uint32_t* __restrict__ ops_out,
    uint32_t* __restrict__ granted_out,
    uint32_t* __restrict__ nbits_out,
    // Per-lexicase-case NLL, case-major [n_cases * pop]. `n_cases == 0` disables.
    double* __restrict__ case_out,
    int n_cases,
    // 0 = contiguous chunks, 1 = bit lanes (p % n_cases). Must match
    // fitness::score::CasePartition.
    int case_mode,
    int pop,
    int n_max,
    int n_bits,
    int B,
    int hard_budget,
    double eps
) {
    int agent = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (agent >= pop) return;

    // Cases with no scored bits must read as zero, not as whatever the buffer
    // held last generation; the host uses n_scored_bits, not this value, to
    // tell which those are.
    //
    // Accumulated per thread and written once. The lane partition is not
    // monotone in position, so there is no running-scalar form that covers both
    // modes; one indexed array keeps the two backends provably identical (same
    // additions, same order) at the price of MAX_CASES doubles of local memory.
    double case_nll[MAX_CASES];
    for (int c = 0; c < n_cases; ++c) case_nll[c] = 0.0;

    int L = (int)lengths[agent];
    if (L < BULK_START) L = BULK_START;
    if (L > n_max) L = n_max;

    if (n_bits < 1) {
        for (int c = 0; c < n_cases; ++c) case_out[(size_t)c * pop + agent] = 0.0;
        if (nll_out) nll_out[agent] = INFINITY;
        if (bpb_out) bpb_out[agent] = INFINITY;
        ops_out[agent] = 0;
        if (granted_out) granted_out[agent] = 0;
        if (nbits_out) nbits_out[agent] = 0;
        return;
    }

    // Copy only true length — pad cells are never read (ops use n=L).
    for (int i = 0; i < L; ++i)
        CAT(c_workspace, i, agent, pop) = CAT(genomes, i, agent, pop);

    int ops_left = hard_budget;
    int ops_done = 0;
    double nll = 0.0;
    int n_scored_bits = 0;

    int share = ops_per_step(B, hard_budget, n_bits);
    int n_steps = 0;
    int pos = 0;
    while (pos < n_bits) {
        int s_bits = decode_width(CAT(c_workspace, K_IN_IDX, agent, pop), SENSOR_BITS_MAX);
        int m_bits = decode_width(CAT(c_workspace, K_OUT_IDX, agent, pop), MOTOR_BITS_MAX);
        int remaining = n_bits - pos;

        inject_sensor_bits(c_workspace, agent, pop, L, bits, n_bits, pos, s_bits);
        int this_step = share < ops_left ? share : ops_left;
        ops_done += run_ops(c_workspace, agent, pop, L, this_step, &ops_left);

        int take = m_bits < remaining ? m_bits : remaining;
        if (take <= 0) break;

        for (int j = 0; j < take; ++j) {
            double p = (double)clamp01f(CAT(c_workspace, MOTOR_BASE + j, agent, pop));
            if (p < eps) p = eps;
            if (p > 1.0 - eps) p = 1.0 - eps;
            double b = binary_nll_bits(bits[pos + j], p);
            nll += b;
            if (n_cases > 0) case_nll[case_of_bit(pos + j, n_cases, n_bits, case_mode)] += b;
            n_scored_bits += 1;
        }
        n_steps += 1;
        pos += take;
    }
    for (int c = 0; c < n_cases; ++c) case_out[(size_t)c * pop + agent] = case_nll[c];

    // Every stream bit is charged exactly once, so the denominator is exact.
    int n_scored_bytes = n_scored_bits / 8;
    if (nll_out) nll_out[agent] = nll;
    if (bpb_out) {
        if (n_scored_bytes > 0)
            bpb_out[agent] = nll / (double)n_scored_bytes;
        else
            bpb_out[agent] = INFINITY;
    }
    ops_out[agent] = (uint32_t)ops_done;
    if (granted_out) granted_out[agent] = ops_granted(share, n_steps, hard_budget);
    if (nbits_out) nbits_out[agent] = (uint32_t)n_scored_bits;
}
