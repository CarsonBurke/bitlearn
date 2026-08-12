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
// ISA: NUM_OPCODES=16 soft bins; 0..7 scalar ops, 8 and 14 reserved NOP,
// 9..13 scalar/control/indexed ops, 15=BLOCK_MAC.
// BLOCK_MAC: C_tile += (A'_tile @ B'_tile)/k, k=16, centered cells x' = 2x-1.
// Cost = ceil(k^3 / η * waste), η=64 (bf16/TC-class efficiency assumption);
// waste>=1 for unaligned/wrap/overlap (matches src/chem/gemm.rs).
// Optimal aligned tile → 64 budget units, not raw 4096.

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
    // Fixed-frame indexed memory. Bases use ordinary operand addressing; the
    // index value decodes against ABSOLUTE_N_MAX and the final sum never wraps.
    OP_INDEXED_LOAD = 12,
    OP_INDEXED_STORE = 13,
    // Bin 15, not 8: floor(0.5*16)==8, so a blank/random tape would otherwise
    // decode to the 64-unit tile op. Bins 8 and 14 are reserved → NOP.
    // (chem/isa.rs)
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
    ABSOLUTE_N_MAX = 16384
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

enum {
    // CellRole bitmask — must match chem::CellRole::bit() (declaration order
    // Opcode, Address, Ip, PortWidth, Value, Index → bits 0..5).
    ROLE_OPCODE = 1,
    ROLE_ADDRESS = 2,
    ROLE_IP = 4,
    ROLE_PORT_WIDTH = 8,
    ROLE_VALUE = 16,
    ROLE_INDEX = 32,
    // Trace state, packed above the role bits (device-side layout only; the
    // host never sees this buffer — description bits reduce on device).
    META_WRITTEN = 64,
    META_READ_FIRST = 128
};

// Mirrors Machine::note_read: the role is recorded on every read — a later
// read in a costlier role must still upgrade the charge — but only a read
// before any write makes the cell a parameter.
__device__ __forceinline__ void note_read(uint8_t* M, int agent, int pop, int i, int role);
__device__ __forceinline__ void note_write(uint8_t* M, int agent, int pop, int i);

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
    // Circular overlap — tile footprints wrap past `n` (see tile_index), so
    // the test is on forward distance mod n. Must match gemm_waste_milli in
    // src/chem/gemm.rs exactly.
    int dca = (c_base % n + n - a_base % n) % n;
    int dcb = (c_base % n + n - b_base % n) % n;
    if (dca < span || n - dca < span || dcb < span || n - dcb < span)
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

/// Program-visible non-negative index in the fixed 16K frame. Live genome
/// length participates only in IndexedLoad/Store's final target check.
__device__ __forceinline__ int decode_index(float cell) {
    float c = clamp01f(cell);
    int i = (int)floorf(c * (float)ABSOLUTE_N_MAX);
    if (i > ABSOLUTE_N_MAX - 1) i = ABSOLUTE_N_MAX - 1;
    if (i < 0) i = 0;
    return i;
}

__device__ __forceinline__ double binary_nll_bits(uint8_t x, double p) {
    if (x != 0) return -log2(p);
    return -log2(1.0 - p);
}

/// Deterministic pseudo-random weight for stream position `t`, in [0, 1).
/// murmur3 32-bit finalizer scaled by 2^-32 — pure integer ops plus one exact
/// u32→f64 conversion, so it matches `chem::sketch_weight` bit for bit.
__device__ __forceinline__ double sketch_weight(uint32_t t) {
    uint32_t x = t;
    x ^= x >> 16;
    x *= 0x85EBCA6Bu;
    x ^= x >> 13;
    x *= 0xC2B2AE35u;
    x ^= x >> 16;
    return (double)x * (1.0 / 4294967296.0);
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

// Per-step virtual sensor overlay. The harness logically replaces the whole
// 168-cell patch before every instruction runs, but materialising that state
// costs 168 coalesced workspace stores per prediction step. Keep the injected
// view implicit instead: a read computes its corpus/absent value, while a
// program write stores into the ordinary workspace and marks that slot dirty
// for the remainder of this step. Six words cover ceil(168/32) slots and are
// deliberately local to one agent so nvcc can scalarise them into registers.
struct SensorPatch {
    const uint8_t* bits;
    int n_bits;
    int pos;
    int s_bits;
    int ablate_cross_byte_history;
    // Named scalars rather than an indexed array: nvcc can keep these in
    // registers even though the sensor slot is dynamic. An array here spills
    // the entire overlay state to thread-local memory.
    uint32_t dirty0;
    uint32_t dirty1;
    uint32_t dirty2;
    uint32_t dirty3;
    uint32_t dirty4;
    uint32_t dirty5;
};

__device__ __forceinline__ int sensor_slot(int cell) {
    int slot = cell - SENSOR_BASE;
    return (slot >= 0 && slot < SENSOR_CELLS) ? slot : -1;
}

__device__ __forceinline__ int sensor_is_dirty(const SensorPatch* S, int slot) {
    uint32_t word;
    switch (slot >> 5) {
        case 0: word = S->dirty0; break;
        case 1: word = S->dirty1; break;
        case 2: word = S->dirty2; break;
        case 3: word = S->dirty3; break;
        case 4: word = S->dirty4; break;
        default: word = S->dirty5; break;
    }
    return (word & (1u << (slot & 31))) != 0;
}

__device__ __forceinline__ void sensor_mark_dirty(SensorPatch* S, int slot) {
    uint32_t bit = 1u << (slot & 31);
    switch (slot >> 5) {
        case 0: S->dirty0 |= bit; break;
        case 1: S->dirty1 |= bit; break;
        case 2: S->dirty2 |= bit; break;
        case 3: S->dirty3 |= bit; break;
        case 4: S->dirty4 |= bit; break;
        default: S->dirty5 |= bit; break;
    }
}

/// Read one machine cell through the current step's virtual sensor overlay.
/// This is the only value-load primitive used by the interpreter, including
/// instruction fetch and BlockMac tiles: code is allowed to execute in the
/// sensor patch, and a tile is allowed to overlap it.
__device__ __forceinline__ float load_cell(
    const float* C, int agent, int pop, int cell, const SensorPatch* S
) {
    int slot = sensor_slot(cell);
    if (slot < 0 || sensor_is_dirty(S, slot))
        return CAT(C, cell, agent, pop);

    // Unused slots and history before the start of the stream carry the absent
    // marker. This mirrors Machine::inject_sensor_bits exactly.
    if (slot >= S->s_bits) return 0.5f;
    int stream_i = S->pos - S->s_bits + slot;
    if (stream_i < 0 || stream_i >= S->n_bits) return 0.5f;

    // Causal ablation preserves the newest truth and the revealed prefix of
    // the current byte, replacing lag-8-and-older history with the same absent
    // marker as the eager implementation.
    int phase = S->pos & 7;
    int preserve = phase > 0 ? phase : 1;
    if (S->ablate_cross_byte_history && stream_i < S->pos - preserve)
        return 0.5f;
    return S->bits[stream_i] != 0 ? 1.0f : 0.0f;
}

/// Store one machine cell, making a sensor write override the injected view
/// until the next step resets the six dirty words.
__device__ __forceinline__ void store_cell(
    float* C, int agent, int pop, int cell, float value, SensorPatch* S
) {
    CAT(C, cell, agent, pop) = value;
    int slot = sensor_slot(cell);
    if (slot >= 0) sensor_mark_dirty(S, slot);
}

__device__ __forceinline__ int tile_index(int base, int i, int j, int n) {
    int idx = base + i * K_TILE + j;
    // Positive modulo for wrap (bases are already in 0..n-1).
    int r = idx % n;
    if (r < 0) r += n;
    return r;
}

__device__ __forceinline__ void note_read(uint8_t* M, int agent, int pop, int i, int role) {
    uint8_t m = CAT(M, i, agent, pop);
    m |= (uint8_t)role;
    if (!(m & META_WRITTEN)) m |= META_READ_FIRST;
    CAT(M, i, agent, pop) = m;
}

__device__ __forceinline__ void note_write(uint8_t* M, int agent, int pop, int i) {
    CAT(M, i, agent, pop) |= (uint8_t)META_WRITTEN;
}

// C_tile += (A'_tile @ B'_tile) / k, centered cells x' = 2x-1; clamp01 write.
// Must match chem/gemm.rs::write_tile_mac exactly (see tests/gpu_parity.rs).
// Returns 1 if any written cell was IP_IDX.
__device__ int exec_block_mac(float* C, int agent, int pop, int n,
                              int c_base, int a_base, int b_base,
                              SensorPatch* S) {
    float a_tile[K_TILE * K_TILE];
    float b_tile[K_TILE * K_TILE];
    float c_tile[K_TILE * K_TILE];
    for (int i = 0; i < K_TILE; ++i) {
        for (int j = 0; j < K_TILE; ++j) {
            int t = i * K_TILE + j;
            a_tile[t] = clamp01f(load_cell(
                C, agent, pop, tile_index(a_base, i, j, n), S));
            b_tile[t] = clamp01f(load_cell(
                C, agent, pop, tile_index(b_base, i, j, n), S));
            c_tile[t] = clamp01f(load_cell(
                C, agent, pop, tile_index(c_base, i, j, n), S));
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
            store_cell(
                C, agent, pop, idx,
                clamp01f(c_tile[i * K_TILE + j] + dot * inv_k), S);
            if (idx == IP_IDX) wrote_ip = 1;
        }
    }
    return wrote_ip;
}

// Hard-IP shadow: only re-decode soft IP when a write targets IP_IDX.
// `ops` is a budget-unit share. BLOCK_MAC cost is geometry-weighted (gemm.rs).
// A word priced above the whole offer is stalled over (charged 1 unit, IP
// advanced, nothing written); one affordable at a full offer but not out of
// the remainder stops the loop with the IP unchanged for a retry next step.
// Must match Machine::run_ops in src/chem/machine.rs exactly.
__device__ int run_ops(float* C, uint8_t* M, int agent, int pop, int n, int ops,
                       int* ops_left, SensorPatch* S) {
    if (n < 4 || ops <= 0 || *ops_left <= 0) return 0;
    int spent = 0;
    int hard_ip = decode_ip(load_cell(C, agent, pop, IP_IDX, S), n);
    while (spent < ops && *ops_left > 0) {
        int ip = hard_ip;
        float op_cell = load_cell(C, agent, pop, ip, S);
        float d_cell  = load_cell(C, agent, pop, (ip + 1) % n, S);
        float a_cell  = load_cell(C, agent, pop, (ip + 2) % n, S);
        float b_cell  = load_cell(C, agent, pop, (ip + 3) % n, S);
        // All three operands decode against the same instruction `ip`, so
        // aliasing by equal cell value resolves to one address and one liveness.
        int opcode = decode_opcode(op_cell);
        int d = decode_addr(d_cell, ip, n);
        int a = decode_addr(a_cell, ip, n);
        int b = decode_addr(b_cell, ip, n);
        int index = (b >= 0)
            ? decode_index(load_cell(C, agent, pop, b, S))
            : 0;
        int indexed_target = -1;
        int indexed_base = opcode == OP_INDEXED_LOAD ? a
                         : opcode == OP_INDEXED_STORE ? d
                         : -1;
        if (indexed_base >= 0 && index <= n - 1 - indexed_base)
            indexed_target = indexed_base + index;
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
        if (cost > ops) {
            // Priced above the whole offer, so no future step of this life
            // could afford it either — stall over it at a price of one unit.
            // The word was decoded to price it, and the stall it causes is
            // behaviour a receiver has to reproduce: opcode and addresses are
            // parameters. The value operands were never read. (machine.rs)
            note_read(M, agent, pop, ip % n, ROLE_OPCODE);
            for (int k = 1; k < 4; ++k)
                note_read(M, agent, pop, (ip + k) % n, ROLE_ADDRESS);
            hard_ip = (ip + 4) % n;
            store_cell(C, agent, pop, IP_IDX, encode_ip(hard_ip), S);
            spent += 1;
            *ops_left -= 1;
            continue;
        }
        if (cost > *ops_left || cost > ops - spent) {
            break;
        }

        // The instruction word is read the moment it executes: opcode plus
        // three operand cells, whether or not they resolve. Charged after the
        // affordability break, so a word that never runs is not a parameter.
        note_read(M, agent, pop, ip % n, ROLE_OPCODE);
        for (int k = 1; k < 4; ++k)
            note_read(M, agent, pop, (ip + k) % n, ROLE_ADDRESS);
        // Charge the operands the opcode actually *consumes* — JMP/HALT use
        // `a` as a branch target and never look at the value there, and NOP
        // uses neither. Mirrors the match in Machine::run_ops.
        switch (opcode) {
            case OP_COPY:
                if (a >= 0) note_read(M, agent, pop, a, ROLE_VALUE);
                break;
            case OP_NAND: case OP_AVG: case OP_MUL: case OP_SATADD: case OP_LUT:
                if (a >= 0) note_read(M, agent, pop, a, ROLE_VALUE);
                if (b >= 0) note_read(M, agent, pop, b, ROLE_VALUE);
                break;
            // These blend into dest, so it is a read as well.
            case OP_LERP: case OP_NLERP:
                if (a >= 0) note_read(M, agent, pop, a, ROLE_VALUE);
                if (b >= 0) note_read(M, agent, pop, b, ROLE_VALUE);
                if (d >= 0) note_read(M, agent, pop, d, ROLE_VALUE);
                break;
            case OP_INDEXED_LOAD:
                if (b >= 0) note_read(M, agent, pop, b, ROLE_INDEX);
                if (indexed_target >= 0)
                    note_read(M, agent, pop, indexed_target, ROLE_VALUE);
                break;
            case OP_INDEXED_STORE:
                if (a >= 0) note_read(M, agent, pop, a, ROLE_VALUE);
                if (b >= 0) note_read(M, agent, pop, b, ROLE_INDEX);
                break;
            case OP_BLOCK_MAC:
                // Whole tiles, through tile_index exactly as read_tile wraps.
                if (mac_ok) {
                    for (int ti = 0; ti < K_TILE; ++ti)
                        for (int tj = 0; tj < K_TILE; ++tj) {
                            note_read(M, agent, pop, tile_index(a, ti, tj, n), ROLE_VALUE);
                            note_read(M, agent, pop, tile_index(b, ti, tj, n), ROLE_VALUE);
                            note_read(M, agent, pop, tile_index(d, ti, tj, n), ROLE_VALUE);
                        }
                }
                break;
            default:
                // NOP, JMP, HALT, reserved: no magnitude consumed.
                break;
        }

        float ca = (a >= 0) ? load_cell(C, agent, pop, a, S) : NULL_READ;
        float cb = (b >= 0) ? load_cell(C, agent, pop, b, S) : NULL_READ;

        if (opcode == OP_JMP || opcode == OP_HALT) {
            // JMP/HALT read only src_a, so dest/src_b are never liveness fuses
            // for them; a dangling target falls through to the next word.
            hard_ip = (a >= 0) ? a : (ip + 4) % n;
            store_cell(C, agent, pop, IP_IDX, encode_ip(hard_ip), S);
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
        #define STORE(v) do { if (d >= 0) { store_cell(C, agent, pop, d, (v), S); note_write(M, agent, pop, d); wrote_ip = (d == IP_IDX); } } while (0)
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
                float cd = (d >= 0) ? load_cell(C, agent, pop, d, S) : NULL_READ;
                STORE(clamp01f(cd + ((1.0f - ca) - cd) * cb));
                break;
            }
            case OP_LERP: {
                // dest += (src_a − dest)·src_b. See Opcode::Lerp in chem/isa.rs.
                float cd = (d >= 0) ? load_cell(C, agent, pop, d, S) : NULL_READ;
                STORE(clamp01f(cd + (ca - cd) * cb));
                break;
            }
            case OP_INDEXED_LOAD: {
                float value = indexed_target >= 0
                    ? load_cell(C, agent, pop, indexed_target, S)
                    : NULL_READ;
                STORE(value);
                break;
            }
            case OP_INDEXED_STORE:
                if (indexed_target >= 0) {
                    store_cell(C, agent, pop, indexed_target, ca, S);
                    note_write(M, agent, pop, indexed_target);
                    wrote_ip = indexed_target == IP_IDX;
                }
                break;
            case OP_BLOCK_MAC:
                if (mac_ok) {
                    wrote_ip = exec_block_mac(C, agent, pop, n, d, a, b, S);
                    for (int ti = 0; ti < K_TILE; ++ti)
                        for (int tj = 0; tj < K_TILE; ++tj)
                            note_write(M, agent, pop, tile_index(d, ti, tj, n));
                }
                break;
            default:
                // Reserved bins 8 and 14: NOP.
                break;
        }
        #undef STORE
        if (wrote_ip) {
            // Computed jump: resolves in the operand frame of the writing
            // instruction (dangling -> fall through), then canonicalised.
            // Mirrors Machine::run_ops; decode_ip here would make computed
            // jumps fraction-of-L and break growth invariance.
            int t = decode_addr(load_cell(C, agent, pop, IP_IDX, S), ip, n);
            hard_ip = (t >= 0) ? t : ((ip + 4) % n);
        } else {
            hard_ip = (ip + 4) % n;
        }
        store_cell(C, agent, pop, IP_IDX, encode_ip(hard_ip), S);
        spent += cost;
        *ops_left -= cost;
    }
    return spent;
}

/// genomes / c_workspace: cell-major [n_max * pop]
/// lengths: [pop]
/// result_out: seven cell-major f64 planes (bpb, ops, granted, scored bits,
/// description bits, steps, motor sketch)
extern "C" __global__
void eval_agents(
    const float* __restrict__ genomes,
    const uint32_t* __restrict__ lengths,
    float* __restrict__ c_workspace,
    uint8_t* __restrict__ meta,
    const uint8_t* __restrict__ bits,
    double* __restrict__ result_out,
    double* __restrict__ causal_ref,
    double* __restrict__ causal_l1_out,
    int pop,
    int n_max,
    int n_bits,
    int B,
    int hard_budget,
    int ablate_cross_byte_history,
    int causal_mode,
    double eps
) {
    int agent = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (agent >= pop) return;

    int L = (int)lengths[agent];
    if (L < BULK_START) L = BULK_START;
    if (L > n_max) L = n_max;

    if (n_bits < 1) {
        result_out[agent] = INFINITY;
        for (int plane = 1; plane < 7; ++plane)
            result_out[(size_t)plane * (size_t)pop + (size_t)agent] = 0.0;
        if (causal_l1_out && causal_mode == 2) causal_l1_out[agent] = 0.0;
        return;
    }

    // Copy only true length — pad cells are never read (ops use n=L).
    // The trace meta persists across launches, so it is re-zeroed per life.
    for (int i = 0; i < L; ++i) {
        CAT(c_workspace, i, agent, pop) = CAT(genomes, i, agent, pop);
        // The eager harness overwrites every sensor slot before the first
        // possible program read. Mark that once per life; the written bit is
        // persistent trace state, while sensor values themselves are virtual.
        CAT(meta, i, agent, pop) =
            (i >= SENSOR_BASE && i < SENSOR_BASE + SENSOR_CELLS)
                ? (uint8_t)META_WRITTEN
                : (uint8_t)0;
    }

    int ops_left = hard_budget;
    int ops_done = 0;
    double nll = 0.0;
    double sketch = 0.0;
    double causal_l1 = 0.0;
    int n_scored_bits = 0;

    int share = ops_per_step(B, hard_budget, n_bits);
    int n_steps = 0;
    int pos = 0;
    while (pos < n_bits) {
        // The harness decodes these before the program runs, so an organism
        // that never writes them must ship them. Mirrors note_harness_reads.
        note_read(meta, agent, pop, IP_IDX, ROLE_IP);
        note_read(meta, agent, pop, K_IN_IDX, ROLE_PORT_WIDTH);
        note_read(meta, agent, pop, K_OUT_IDX, ROLE_PORT_WIDTH);
        int s_bits = decode_width(CAT(c_workspace, K_IN_IDX, agent, pop), SENSOR_BITS_MAX);
        int m_bits = decode_width(CAT(c_workspace, K_OUT_IDX, agent, pop), MOTOR_BITS_MAX);
        int remaining = n_bits - pos;

        SensorPatch sensors;
        sensors.bits = bits;
        sensors.n_bits = n_bits;
        sensors.pos = pos;
        sensors.s_bits = s_bits;
        sensors.ablate_cross_byte_history = ablate_cross_byte_history;
        sensors.dirty0 = 0;
        sensors.dirty1 = 0;
        sensors.dirty2 = 0;
        sensors.dirty3 = 0;
        sensors.dirty4 = 0;
        sensors.dirty5 = 0;
        int this_step = share < ops_left ? share : ops_left;
        ops_done += run_ops(
            c_workspace, meta, agent, pop, L, this_step, &ops_left, &sensors);

        int take = m_bits < remaining ? m_bits : remaining;
        if (take <= 0) break;

        for (int j = 0; j < take; ++j) {
            double p = (double)clamp01f(CAT(c_workspace, MOTOR_BASE + j, agent, pop));
            if (p < eps) p = eps;
            if (p > 1.0 - eps) p = 1.0 - eps;
            nll += binary_nll_bits(bits[pos + j], p);
            // Ascending-position accumulation into its own register, exactly
            // the order eval_genome adds in. Explicit round-to-nearest
            // intrinsics because nvcc contracts `a += b * c` into an FMA by
            // default, which rounds once where the Rust side rounds twice —
            // the parity tests assert this sum **bit-exact**, not merely close.
            sketch = __dadd_rn(sketch, __dmul_rn(sketch_weight((uint32_t)(pos + j)), p));
            size_t causal_i = (size_t)(pos + j) * (size_t)pop + (size_t)agent;
            if (causal_mode == 1) {
                causal_ref[causal_i] = p;
            } else if (causal_mode == 2) {
                causal_l1 += fabs(p - (double)causal_ref[causal_i]);
            }
            n_scored_bits += 1;
        }
        // `take`, not `m_bits`: motor cells past a truncated final emission
        // are never read by the likelihood. Mirrors note_motor_emission.
        for (int j = 0; j < take; ++j)
            note_read(meta, agent, pop, MOTOR_BASE + j, ROLE_VALUE);
        n_steps += 1;
        pos += take;
    }

    // Model half of the two-part code: every cell read before it was written
    // pays a one-bit blank/nonblank flag. Exact inherited 0.5 needs no payload;
    // a nonblank cell additionally pays for the joint partition of every role
    // it was read in: log2(sum(2^role_rate)). Must match CellTrace exactly.
    // NUM_OPCODES and ADDR_UNITS are powers of two, so those log2s are exact
    // and cannot split parity; the rest agree to libm rounding, which the
    // parity tests bound.
    double r_opcode = log2((double)NUM_OPCODES);
    double r_address = log2((double)ADDR_UNITS);
    double r_ip = log2((double)(L < 2 ? 2 : L));
    double r_port = log2((double)MOTOR_BITS_MAX);
    double r_value = 0.5 * log2((double)(n_steps < 2 ? 2 : n_steps));
    double r_index = log2((double)ABSOLUTE_N_MAX);
    double desc = 0.0;
    for (int i = 0; i < L; ++i) {
        uint8_t m = CAT(meta, i, agent, pop);
        if (!(m & META_READ_FIRST)) continue;
        desc += 1.0;
        if (CAT(genomes, i, agent, pop) == 0.5f) continue;
        double intervals = 0.0;
        if (m & ROLE_OPCODE)     intervals += exp2(r_opcode);
        if (m & ROLE_ADDRESS)    intervals += exp2(r_address);
        if (m & ROLE_IP)         intervals += exp2(r_ip);
        if (m & ROLE_PORT_WIDTH) intervals += exp2(r_port);
        if (m & ROLE_VALUE)      intervals += exp2(r_value);
        if (m & ROLE_INDEX)      intervals += exp2(r_index);
        desc += log2(fmax(intervals, 1.0));
    }
    // Every stream bit is charged exactly once, so the denominator is exact.
    int n_scored_bytes = n_scored_bits / 8;
    result_out[agent] = n_scored_bytes > 0
        ? nll / (double)n_scored_bytes
        : INFINITY;
    result_out[(size_t)pop + (size_t)agent] = (double)ops_done;
    result_out[2ull * (size_t)pop + (size_t)agent] =
        (double)ops_granted(share, n_steps, hard_budget);
    result_out[3ull * (size_t)pop + (size_t)agent] = (double)n_scored_bits;
    result_out[4ull * (size_t)pop + (size_t)agent] = desc;
    result_out[5ull * (size_t)pop + (size_t)agent] = (double)n_steps;
    result_out[6ull * (size_t)pop + (size_t)agent] = sketch;
    if (causal_l1_out && causal_mode == 2) {
        causal_l1_out[agent] = n_scored_bits > 0
            ? causal_l1 / (double)n_scored_bits
            : 0.0;
    }
}
