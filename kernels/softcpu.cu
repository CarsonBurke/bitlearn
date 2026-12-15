#include <math.h>
#include <stddef.h>
#include <stdint.h>

// Soft universal computer lives, mirroring src/softcpu/mod.rs:
// - 2-tap ring addressing on [0, M) and relative program ring [0, L)
// - under hard_pc: log-odds prediction p = sigm(regs[1]), one-hot decoded
//   routing (or softmax when soft_ops=1), pure Store overwrite + pure Accum
//   atomic-add with post-update readback, symmetric ring wrap [-M, M) on r >= 4.
struct SoftConfig {
    uint64_t instr_stride, genome_stride;
    uint64_t total_bytes, segment_bytes;
    uint32_t regs, ram, prog_capacity, microsteps;
    uint32_t n_segments, population;
    uint32_t hard_pc, soft_ops;
    uint32_t fetch_restart, life_bytes;
};
static_assert(sizeof(SoftConfig) == 72, "softcpu config ABI");

#define MAX_REGS 32
#define MAX_RAM 128
#define MAX_PROG 256
#define N_OPS 18

__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ __forceinline__ void ring_lerp(float a, uint32_t len, uint32_t& i0, uint32_t& i1, float& w0, float& w1) {
    const float m = float(len);
    const float ac = isfinite(a) ? fminf(fmaxf(a, -1.0e6f), 1.0e6f) : 0.0f;
    float wrapped = ac - m * floorf(ac / m);
    if (wrapped >= m || wrapped < 0.0f) wrapped = 0.0f;
    const float base = floorf(wrapped);
    i0 = uint32_t(base) % len;
    i1 = (i0 + 1) % len;
    w1 = wrapped - base;
    w0 = 1.0f - w1;
}

__device__ __forceinline__ float wrap_reg(float val, uint32_t ram_len) {
    const float m = float(ram_len);
    const float two_m = 2.0f * m;
    const float v = isfinite(val) ? fminf(fmaxf(val, -1.0e6f), 1.0e6f) : 0.0f;
    float w = v - two_m * floorf((v + m) / two_m);
    if (w >= m || w < -m) w = 0.0f;
    return w;
}

__device__ void addr_weights(float a, uint32_t len, float* out) {
    for (uint32_t i = 0; i < len; ++i) out[i] = 0.0f;
    if (len == 0) return;
    uint32_t i0, i1;
    float w0, w1;
    ring_lerp(a, len, i0, i1, w0, w1);
    out[i0] += w0;
    out[i1] += w1;
}

__device__ __forceinline__ uint32_t next_pc_hard(uint32_t pc, uint32_t L, float jump_offset, float g) {
    const uint32_t fall = (pc + 1) % L;
    uint32_t j0, j1;
    float jw0, jw1;
    ring_lerp(float(pc) + jump_offset, L, j0, j1, jw0, jw1);
    uint32_t c0 = fall, c1 = j0, c2 = j1;
    if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
    if (c1 > c2) { uint32_t t = c1; c1 = c2; c2 = t; }
    if (c0 > c1) { uint32_t t = c0; c0 = c1; c1 = t; }
    const uint32_t cands[3] = {c0, c1, c2};
    uint32_t best = c0;
    float best_v = -1.0f;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const uint32_t t = cands[k];
        const float jw = (t == j0 ? jw0 : 0.0f) + (t == j1 ? jw1 : 0.0f);
        const float v = (t == fall ? 1.0f - g : 0.0f) + g * jw;
        if (v >= best_v) {
            best_v = v;
            best = t;
        }
    }
    return best;
}

__device__ __forceinline__ uint32_t onehot_idx(const float* v, uint32_t n) {
    uint32_t idx = n;
    for (uint32_t i = 0; i < n; ++i) if (v[i] > 0.5f) idx = i;
    return idx;
}

// Discrete-fetch life, exactly the CPU hard-PC `microstep`: decoded
// one-hot routing read back as indices, the executed opcode alone is
// evaluated, RAM lives in this genome's slice of global scratch (so the
// layout is not capped by per-thread local arrays) and only the two ring
// cells an address names are touched.
__device__ void hard_life(const float* prog, const float* tail, uint32_t L,
                          const uint8_t* bytes, double* losses, float* ramv,
                          const SoftConfig& c) {
    float regs[MAX_REGS];
    for (uint32_t i = 0; i < c.regs; ++i) regs[i] = tail[i];
    for (uint32_t i = 0; i < c.ram; ++i) ramv[i] = tail[c.regs + i];
    uint32_t pc = 0;
    uint32_t seg = 0;
    double seg_loss = 0.0;
    for (uint64_t byte_i = 0; byte_i < c.total_bytes; ++byte_i) {
        const uint32_t want_seg = uint32_t(byte_i / c.segment_bytes);
        if (want_seg != seg) { losses[seg] = seg_loss; seg_loss = 0.0; seg = want_seg; }
        if (byte_i > 0 && c.life_bytes > 0 && byte_i % c.life_bytes == 0) {
            for (uint32_t i = 0; i < c.regs; ++i) regs[i] = tail[i];
            for (uint32_t i = 0; i < c.ram; ++i) ramv[i] = tail[c.regs + i];
            pc = 0;
        }
        const uint8_t byte = bytes[byte_i];
        for (uint32_t j = 0; j < 8; ++j) {
            const float bit = float((byte >> (7 - j)) & 1);
            double p = double(sigm(regs[1]));
            p = p < 1e-6 ? 1e-6 : (p > 1.0 - 1e-6 ? 1.0 - 1e-6 : p);
            seg_loss -= bit == 1.0f ? log2(p) : log2(1.0 - p);
            regs[0] = bit; regs[2] = bit - float(p); regs[3] = 1.0f;
            if (c.fetch_restart) pc = 0;
            for (uint32_t ms = 0; ms < c.microsteps; ++ms) {
                const float* ins = prog + uint64_t(pc) * c.instr_stride;
                const float* aw = ins + N_OPS;
                const float* bw = aw + c.regs;
                const float* dst = bw + c.regs;
                const float* scalars = dst + c.regs + 1;
                const float imm = scalars[0], imm_mix = scalars[1];
                float a_val = 0.0f;
                if (c.soft_ops) {
                    float b_reg = 0.0f;
                    for (uint32_t i = 0; i < c.regs; ++i) {
                        a_val += aw[i] * regs[i];
                        b_reg += bw[i] * regs[i];
                    }
                    const float b_val = b_reg * (1.0f - imm_mix) + imm * imm_mix;
                    const float w_load = ins[10], w_store = ins[11], w_accum = ins[12];
                    float load_val = 0.0f;
                    if (w_load > 1e-4f || w_store > 1e-4f || w_accum > 1e-4f) {
                        uint32_t i0, i1;
                        float w0, w1;
                        ring_lerp(a_val, c.ram, i0, i1, w0, w1);
                        if (w_store > 1e-4f || w_accum > 1e-4f) {
                            const float r0 = ramv[i0];
                            const float r1 = ramv[i1];
                            ramv[i0] = fminf(fmaxf(r0 + w0 * (w_store * (b_val - r0) + w_accum * b_val), -1.0e4f), 1.0e4f);
                            ramv[i1] = fminf(fmaxf(r1 + w1 * (w_store * (b_val - r1) + w_accum * b_val), -1.0e4f), 1.0e4f);
                        }
                        load_val = w0 * ramv[i0] + w1 * ramv[i1];
                    }
                    const float results[N_OPS] = {
                        a_val * (1.0f - imm_mix) + b_reg * imm_mix,
                        a_val + b_val, a_val - b_val, a_val * b_val,
                        a_val / (b_val + (b_val >= 0.0f ? 0.1f : -0.1f)),
                        -a_val, fabsf(a_val), fminf(a_val, b_val), fmaxf(a_val, b_val),
                        sigm((a_val - b_val) * 4.0f), load_val, load_val, load_val,
                        a_val, a_val, 0.0f, 0.0f, 0.0f};
                    float value = 0.0f;
                    for (uint32_t i = 0; i < N_OPS; ++i) value += ins[i] * results[i];
                    value = fminf(fmaxf(value, -1.0e4f), 1.0e4f);
                    for (uint32_t i = 0; i < c.regs; ++i) {
                        if (i == 1 || i >= 4) {
                            const float w = fminf(dst[i], 1.0f);
                            const float next = fminf(fmaxf(regs[i] + w * (value - regs[i]), -1.0e4f), 1.0e4f);
                            regs[i] = i >= 4 ? wrap_reg(next, c.ram) : next;
                        }
                    }
                } else {
                    const uint32_t op = onehot_idx(ins, N_OPS);
                    const uint32_t ai = onehot_idx(aw, c.regs);
                    const uint32_t bi = onehot_idx(bw, c.regs);
                    const uint32_t di = onehot_idx(dst, c.regs + 1);
                    a_val = regs[ai];
                    const float b_reg = regs[bi];
                    const float b_val = b_reg * (1.0f - imm_mix) + imm * imm_mix;
                    float value = 0.0f;
                    switch (op) {
                        case 0: value = a_val * (1.0f - imm_mix) + b_reg * imm_mix; break;
                        case 1: value = a_val + b_val; break;
                        case 2: value = a_val - b_val; break;
                        case 3: value = a_val * b_val; break;
                        case 4: value = a_val / (b_val + (b_val >= 0.0f ? 0.1f : -0.1f)); break;
                        case 5: value = -a_val; break;
                        case 6: value = fabsf(a_val); break;
                        case 7: value = fminf(a_val, b_val); break;
                        case 8: value = fmaxf(a_val, b_val); break;
                        case 9: value = sigm((a_val - b_val) * 4.0f); break;
                        case 10: case 11: case 12: {
                            uint32_t i0, i1;
                            float w0, w1;
                            ring_lerp(a_val, c.ram, i0, i1, w0, w1);
                            if (op == 11) {
                                ramv[i0] = fminf(fmaxf(ramv[i0] + w0 * (b_val - ramv[i0]), -1.0e4f), 1.0e4f);
                                ramv[i1] = fminf(fmaxf(ramv[i1] + w1 * (b_val - ramv[i1]), -1.0e4f), 1.0e4f);
                            } else if (op == 12) {
                                ramv[i0] = fminf(fmaxf(ramv[i0] + w0 * b_val, -1.0e4f), 1.0e4f);
                                ramv[i1] = fminf(fmaxf(ramv[i1] + w1 * b_val, -1.0e4f), 1.0e4f);
                            }
                            value = w0 * ramv[i0] + w1 * ramv[i1];
                            break;
                        }
                        case 13: case 14: value = a_val; break;
                        case 15: value = 0.0f; break;
                        default: value = 0.0f;
                    }
                    value = fminf(fmaxf(value, -1.0e4f), 1.0e4f);
                    if (di < c.regs) regs[di] = di >= 4 ? wrap_reg(value, c.ram) : value;
                }
                const float g = fminf(fmaxf(sigm(scalars[2] + scalars[3] * a_val), 0.0f), 1.0f);
                pc = next_pc_hard(pc, L, scalars[4], g);
            }
        }
    }
    losses[seg] = seg_loss;
}

extern "C" __global__ void softcpu_lives(const float* programs,
                                         const uint8_t* bytes, double* losses,
                                         float* ram_scratch, SoftConfig c) {
    const uint32_t g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= c.population) return;
    const float* prog = programs + uint64_t(g) * c.genome_stride;
    const float* tail = prog + uint64_t(c.prog_capacity) * c.instr_stride;
    const uint32_t L = uint32_t(tail[c.regs + c.ram] + 0.5f);
    if (c.hard_pc) {
        double* row = losses + uint64_t(g) * c.n_segments;
        hard_life(prog, tail, L, bytes, row, ram_scratch + uint64_t(g) * c.ram, c);
        return;
    }
    float regs[MAX_REGS], ramv[MAX_RAM], pc[MAX_PROG];
    float new_regs[MAX_REGS], new_ram[MAX_RAM], new_pc[MAX_PROG];
    float fallv[MAX_PROG], target[MAX_PROG], buf[MAX_PROG];
    for (uint32_t i = 0; i < c.regs; ++i) regs[i] = tail[i];
    for (uint32_t i = 0; i < c.ram; ++i) ramv[i] = tail[c.regs + i];
    for (uint32_t i = 0; i < L; ++i) pc[i] = i == 0 ? 1.0f : 0.0f;

    uint32_t seg = 0;
    double seg_loss = 0.0;
    for (uint64_t byte_i = 0; byte_i < c.total_bytes; ++byte_i) {
        const uint32_t want_seg = uint32_t(byte_i / c.segment_bytes);
        if (want_seg != seg) {
            losses[uint64_t(g) * c.n_segments + seg] = seg_loss;
            seg_loss = 0.0;
            seg = want_seg;
        }
        if (byte_i > 0 && c.life_bytes > 0 && byte_i % c.life_bytes == 0) {
            for (uint32_t i = 0; i < c.regs; ++i) regs[i] = tail[i];
            for (uint32_t i = 0; i < c.ram; ++i) ramv[i] = tail[c.regs + i];
            for (uint32_t i = 0; i < L; ++i) pc[i] = i == 0 ? 1.0f : 0.0f;
        }
        const uint8_t byte = bytes[byte_i];
        for (uint32_t j = 0; j < 8; ++j) {
            const float bit = float((byte >> (7 - j)) & 1);
            double p = double(regs[1]);
            p = p < 1e-6 ? 1e-6 : (p > 1.0 - 1e-6 ? 1.0 - 1e-6 : p);
            seg_loss -= bit == 1.0f ? log2(p) : log2(1.0 - p);
            regs[0] = bit;
            regs[2] = bit - float(p);
            regs[3] = 1.0f;
            if (c.fetch_restart) for (uint32_t i = 0; i < L; ++i) pc[i] = i == 0 ? 1.0f : 0.0f;
            for (uint32_t ms = 0; ms < c.microsteps; ++ms) {
                for (uint32_t i = 0; i < c.regs; ++i) new_regs[i] = regs[i];
                for (uint32_t i = 0; i < c.ram; ++i) new_ram[i] = ramv[i];
                for (uint32_t i = 0; i < L; ++i) { fallv[i] = 0.0f; target[i] = 0.0f; }
                float gate = 0.0f;
                for (uint32_t slot = 0; slot < L; ++slot) {
                    const float w_pc = pc[slot];
                    if (w_pc < 1e-9f) continue;
                    fallv[(slot + 1) % L] += w_pc;
                    const float* ins = prog + uint64_t(slot) * c.instr_stride;
                    const float* aw = ins + N_OPS;
                    const float* bw = aw + c.regs;
                    const float* dst = bw + c.regs;
                    const float* scalars = dst + c.regs + 1;
                    const float imm = scalars[0], imm_mix = scalars[1];
                    float a_val = 0.0f, b_reg = 0.0f;
                    for (uint32_t i = 0; i < c.regs; ++i) { a_val += aw[i] * regs[i]; b_reg += bw[i] * regs[i]; }
                    const float b_val = b_reg * (1.0f - imm_mix) + imm * imm_mix;
                    gate += w_pc * sigm(scalars[2] + scalars[3] * a_val);
                    addr_weights(float(slot) + scalars[4], L, buf);
                    for (uint32_t i = 0; i < L; ++i) target[i] += w_pc * buf[i];
                    const float w_load = ins[10], w_store = ins[11], w_accum = ins[12];
                    float load_val = 0.0f;
                    if (w_load > 1e-4f || w_store > 1e-4f || w_accum > 1e-4f) {
                        addr_weights(a_val, c.ram, buf);
                        if (w_store > 1e-4f || w_accum > 1e-4f) {
                            const float s_store = w_pc * w_store;
                            const float s_accum = w_pc * w_accum;
                            for (uint32_t i = 0; i < c.ram; ++i)
                                new_ram[i] = fminf(fmaxf(new_ram[i] + buf[i] * (s_store * (b_val - ramv[i]) + s_accum * b_val), -1.0e4f), 1.0e4f);
                        }
                        for (uint32_t i = 0; i < c.ram; ++i) load_val += buf[i] * new_ram[i];
                    }
                    const float results[N_OPS] = {
                        a_val * (1.0f - imm_mix) + b_reg * imm_mix,
                        a_val + b_val, a_val - b_val, a_val * b_val,
                        a_val / (b_val + (b_val >= 0.0f ? 1e-3f : -1e-3f)),
                        -a_val, fabsf(a_val), fminf(a_val, b_val), fmaxf(a_val, b_val),
                        sigm((a_val - b_val) * 4.0f), load_val, load_val, load_val,
                        a_val, a_val, 0.0f, 0.0f, 0.0f};
                    float value = 0.0f;
                    for (uint32_t i = 0; i < N_OPS; ++i) value += ins[i] * results[i];
                    value = fminf(fmaxf(value, -1.0e4f), 1.0e4f);
                    for (uint32_t i = 0; i < c.regs; ++i) {
                        const float w = fminf(w_pc * dst[i], 1.0f);
                        new_regs[i] += w * (value - regs[i]);
                    }
                }
                const float gg = fminf(fmaxf(gate, 0.0f), 1.0f);
                float norm = 0.0f;
                for (uint32_t i = 0; i < L; ++i) { new_pc[i] = (1.0f - gg) * fallv[i] + gg * target[i]; norm += new_pc[i]; }
                if (norm > 0.0f) { for (uint32_t i = 0; i < L; ++i) new_pc[i] /= norm; }
                else { for (uint32_t i = 0; i < L; ++i) new_pc[i] = i == 0 ? 1.0f : 0.0f; }
                for (uint32_t i = 0; i < c.regs; ++i) regs[i] = new_regs[i];
                for (uint32_t i = 0; i < c.ram; ++i) ramv[i] = new_ram[i];
                for (uint32_t i = 0; i < L; ++i) pc[i] = new_pc[i];
            }
        }
    }
    losses[uint64_t(g) * c.n_segments + seg] = seg_loss;
}
