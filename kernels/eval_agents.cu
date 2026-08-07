// bitlearn soft-bit VM batch eval — codepoint-aligned patches.
// One CUDA thread = one agent.
//
// Memory layout (cell-major for coalesced same-index loads across a warp):
//   genomes / c_workspace: index = cell * pop + agent
//
// Port layout (must match src/config.rs):
//   C[0]=IP, C[1]=LEN, C[2]=K_IN, C[3]=K_OUT
//   sensor / motor patches, then free bulk.

#include <stdint.h>
#include <math.h>

enum {
    OP_NOP = 0, OP_COPY = 1, OP_NAND = 2, OP_AVG = 3,
    OP_MUL = 4, OP_SATADD = 5, OP_JMP = 6, OP_LUT = 7
};

enum {
    CP_BITS = 21,
    K_MAX = 8,
    IP_IDX = 0,
    LEN_IDX = 1,
    K_IN_IDX = 2,
    K_OUT_IDX = 3,
    SENSOR_BASE = 4,
    SENSOR_CELLS = K_MAX * CP_BITS,
    MOTOR_BASE = SENSOR_BASE + SENSOR_CELLS,
    MOTOR_CELLS = K_MAX * CP_BITS,
    BULK_START = MOTOR_BASE + MOTOR_CELLS
};

__device__ __forceinline__ float clamp01f(float x) {
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

__device__ __forceinline__ int decode_opcode(float cell) {
    float c = clamp01f(cell);
    int code = (int)floorf(c * 8.0f);
    if (code > 7) code = 7;
    if (code < 0) code = 0;
    return code;
}

__device__ __forceinline__ int decode_addr(float cell, int n) {
    float c = clamp01f(cell);
    int a = (int)floorf(c * (float)n);
    int nm1 = n - 1;
    return a < nm1 ? a : nm1;
}

__device__ __forceinline__ float encode_addr(int idx, int n) {
    if (n <= 1) return 0.0f;
    int i = idx;
    if (i < 0) i = 0;
    if (i > n - 1) i = n - 1;
    return ((float)i + 0.5f) / (float)n;
}

__device__ __forceinline__ int decode_k(float cell) {
    float c = clamp01f(cell);
    int bin = (int)floorf(c * (float)K_MAX);
    if (bin > K_MAX - 1) bin = K_MAX - 1;
    if (bin < 0) bin = 0;
    return bin + 1;
}

__device__ __forceinline__ double binary_nll_bits(uint8_t x, double p) {
    if (x != 0) return -log2(p);
    return -log2(1.0 - p);
}

__device__ __forceinline__ int ops_this_step(int B, int ops_left, int remaining_preds) {
    if (remaining_preds <= 0 || ops_left <= 0) return 0;
    if (B > 0) return B < ops_left ? B : ops_left;
    return (ops_left + remaining_preds - 1) / remaining_preds;
}

// Cell-major: C[cell * pop + agent]
#define CAT(base, cell, agent, pop) ((base)[(size_t)(cell) * (size_t)(pop) + (size_t)(agent)])

// Hard-IP shadow: only re-decode soft IP when a write targets IP_IDX.
__device__ int run_ops(float* C, int agent, int pop, int n, int ops, int* ops_left) {
    if (n < 4 || ops <= 0 || *ops_left <= 0) return 0;
    int limit = ops < *ops_left ? ops : *ops_left;
    int executed = 0;
    int hard_ip = decode_addr(CAT(C, IP_IDX, agent, pop), n);
    for (int k = 0; k < limit; ++k) {
        int ip = hard_ip;
        float op_cell = CAT(C, ip, agent, pop);
        float d_cell  = CAT(C, (ip + 1) % n, agent, pop);
        float a_cell  = CAT(C, (ip + 2) % n, agent, pop);
        float b_cell  = CAT(C, (ip + 3) % n, agent, pop);
        int opcode = decode_opcode(op_cell);
        int d = decode_addr(d_cell, n);
        int a = decode_addr(a_cell, n);
        int b = decode_addr(b_cell, n);
        float ca = CAT(C, a, agent, pop);
        float cb = CAT(C, b, agent, pop);

        if (opcode == OP_JMP) {
            hard_ip = a % n;
            CAT(C, IP_IDX, agent, pop) = encode_addr(hard_ip, n);
            executed += 1;
            continue;
        }
        switch (opcode) {
            case OP_NOP: break;
            case OP_COPY: CAT(C, d, agent, pop) = ca; break;
            case OP_NAND: CAT(C, d, agent, pop) = clamp01f(1.0f - ca * cb); break;
            case OP_AVG: CAT(C, d, agent, pop) = clamp01f(0.5f * (ca + cb)); break;
            case OP_MUL: CAT(C, d, agent, pop) = clamp01f(ca * cb); break;
            case OP_SATADD: CAT(C, d, agent, pop) = clamp01f(ca + cb); break;
            case OP_LUT: CAT(C, d, agent, pop) = clamp01f(ca + cb - 0.5f); break;
            default: break;
        }
        if (d == IP_IDX) {
            // Program wrote soft IP as data; re-sync hard shadow.
            hard_ip = decode_addr(CAT(C, IP_IDX, agent, pop), n);
        } else {
            hard_ip = (ip + 4) % n;
            CAT(C, IP_IDX, agent, pop) = encode_addr(hard_ip, n);
        }
        executed += 1;
    }
    *ops_left -= executed;
    return executed;
}

__device__ void inject_sensor_patch(
    float* C, int agent, int pop, int n,
    const uint8_t* bits, int n_cp,
    int pos, int k_in
) {
    if (n < MOTOR_BASE) return;
    if (k_in < 1) k_in = 1;
    if (k_in > K_MAX) k_in = K_MAX;
    // Clear only used lanes + zero remaining patch so unused stay 0.
    for (int i = 0; i < SENSOR_CELLS; ++i)
        CAT(C, SENSOR_BASE + i, agent, pop) = 0.0f;
    for (int slot = 0; slot < k_in; ++slot) {
        int cp_i = pos - k_in + slot;
        if (cp_i < 0 || cp_i >= n_cp) continue;
        int base = SENSOR_BASE + slot * CP_BITS;
        int bit_off = cp_i * CP_BITS;
        for (int b = 0; b < CP_BITS; ++b) {
            CAT(C, base + b, agent, pop) = (bits[bit_off + b] != 0) ? 1.0f : 0.0f;
        }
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
    const uint8_t* __restrict__ byte_lens,
    double* __restrict__ nll_out,
    double* __restrict__ bpb_out,
    uint32_t* __restrict__ ops_out,
    uint32_t* __restrict__ nbits_out,
    int pop,
    int n_max,
    int n_cp,
    int B,
    int hard_budget,
    double eps
) {
    int agent = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (agent >= pop) return;

    int L = (int)lengths[agent];
    if (L < BULK_START) L = BULK_START;
    if (L > n_max) L = n_max;

    if (n_cp < 1) {
        if (nll_out) nll_out[agent] = INFINITY;
        if (bpb_out) bpb_out[agent] = INFINITY;
        ops_out[agent] = 0;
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
    int n_scored_bytes = 0;

    int pos = 0;
    while (pos < n_cp) {
        int k_in = decode_k(CAT(c_workspace, K_IN_IDX, agent, pop));
        int k_out = decode_k(CAT(c_workspace, K_OUT_IDX, agent, pop));
        int remaining_cps = n_cp - pos;
        int remaining_steps = (remaining_cps + k_out - 1) / k_out;
        if (remaining_steps < 1) remaining_steps = 1;

        inject_sensor_patch(c_workspace, agent, pop, L, bits, n_cp, pos, k_in);
        int share = ops_this_step(B, ops_left, remaining_steps);
        ops_done += run_ops(c_workspace, agent, pop, L, share, &ops_left);

        int take = k_out < remaining_cps ? k_out : remaining_cps;
        if (take <= 0) break;

        for (int slot = 0; slot < take; ++slot) {
            int bit_off = (pos + slot) * CP_BITS;
            int motor_base = MOTOR_BASE + slot * CP_BITS;
            for (int b = 0; b < CP_BITS; ++b) {
                double p = (double)clamp01f(CAT(c_workspace, motor_base + b, agent, pop));
                if (p < eps) p = eps;
                if (p > 1.0 - eps) p = 1.0 - eps;
                nll += binary_nll_bits(bits[bit_off + b], p);
                n_scored_bits += 1;
            }
            n_scored_bytes += (int)byte_lens[pos + slot];
        }
        pos += take;
    }

    if (nll_out) nll_out[agent] = nll;
    if (bpb_out) {
        if (n_scored_bytes > 0)
            bpb_out[agent] = nll / (double)n_scored_bytes;
        else
            bpb_out[agent] = INFINITY;
    }
    ops_out[agent] = (uint32_t)ops_done;
    if (nbits_out) nbits_out[agent] = (uint32_t)n_scored_bits;
}
