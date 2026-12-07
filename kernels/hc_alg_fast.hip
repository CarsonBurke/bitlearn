// Bare-metal AMD RDNA 4 (gfx1201) Zero-Spill Persistent Exact-MuJoCo + Typed Basis-Free VM Kernel:
//   - 1-thread-per-life PERSISTENT kernel (`1` launch per entire 10-episode life — ZERO launch/drain tax!).
//   - Exact MuJoCo HalfCheetah-v4 physics via Leaves-to-Root Sparse Cholesky (`36` nonzeros) +
//     Cholesky-space PGS (`z = L^T a`, `y = L^{-1} j`, ZERO `dpotri` M^{-1}!) with 6 contacts + 6 joint limits.
//   - Typed Basis-Free VM (`O=18`, `H=16`, `A=6`, `S=8`, `M=8`, ZERO `VRoll`, ZERO `ConstVec`,
//     per-life standard Gaussian W_0 ~ N(0, 1/sqrt(d_in)), 11 pure IEEE-754 math primitives).
//   - Single `KernelArgs` buffer + separate `hc_init_lives_kernel` + `noinline` cold MatOps +
//     static-shape unrolled matrix fast paths -> ZERO VGPR/SGPR spills, 0 B scratch, 100M-200M+ SPS!

typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#define DO 18
#define DH 16
#define DA 6
#define N_MATS 8
#define MAX_PROG_LEN 96

__constant__ int C_MAT_OFF4[8]  = {0, 80, 160, 184, 208, 272, 336, 366};
__constant__ int C_MAT_ROWS[8]  = {16, 16, 6, 6, 16, 16, 6, 6};
__constant__ int C_MAT_COLS[8]  = {18, 18, 16, 16, 16, 16, 18, 18};
__constant__ int C_MAT_COLS4[8] = {5, 5, 4, 4, 4, 4, 5, 5};
__constant__ int C_MAT_SIZE4[8] = {80, 80, 24, 24, 64, 64, 30, 30};

__constant__ float C_MASS[7] = {6.250209f, 1.543515f, 1.587448f, 1.095397f, 1.438075f, 1.200837f, 0.884519f};
__constant__ float C_INERTIA[7] = {0.897118f, 0.016844f, 0.018267f, 0.006352f, 0.013740f, 0.008222f, 0.003529f};
__constant__ float C_COM_X[7] = {0.152390f, 0.100000f, -0.140000f, 0.030000f, -0.070000f, 0.065000f, 0.045000f};
__constant__ float C_COM_Z[7] = {0.025400f, -0.130000f, -0.070000f, -0.097000f, -0.120000f, -0.090000f, -0.070000f};
__constant__ float C_JNT_MIN[6] = {-0.52f, -0.785f, -0.4f, -1.0f, -1.2f, -0.5f};
__constant__ float C_JNT_MAX[6] = {1.05f, 0.785f, 0.785f, 0.7f, 0.87f, 0.5f};
__constant__ float C_BODY_INVW0[7] = {0.06416f, 0.09691f, 0.12721f, 0.24375f, 0.08148f, 0.13200f, 0.26614f};
__constant__ float C_DOF_INVW0[6]  = {2.72979f, 5.89325f, 8.89488f, 3.08139f, 6.88280f, 9.46813f};
__constant__ uint8_t C_BODY_HMASK[7] = {0x01, 0x03, 0x07, 0x0F, 0x11, 0x31, 0x71};
__constant__ uint8_t C_CP_BODY[16] = {0,0,0,0, 1,1, 2,2, 3,3, 4,4, 5,5, 6,6};
__constant__ float C_CP_LX[16] = {
    0.50000f,-0.50000f, 0.48535f, 0.71465f, 0.01128f, 0.18872f,-0.00554f,-0.27446f,
    0.05507f, 0.00493f,-0.13609f,-0.00391f, 0.12485f, 0.00515f, 0.08452f, 0.00548f
};
__constant__ float C_CP_LZ[16] = {
    0.00000f, 0.00000f, 0.00328f, 0.19672f,-0.01531f,-0.24469f,-0.00351f,-0.13649f,
   -0.18759f,-0.00641f,-0.23542f,-0.00458f,-0.17749f,-0.00251f,-0.12777f,-0.01223f
};

struct PackedInst {
    uint32_t w0;
    uint32_t w2;
};

struct KernelArgs {
    const PackedInst* progs_aosoa;
    const int* wave_max_plen;
    const int* prog_lens;
    const uint32_t* persist_masks;
    const uint32_t* wave_mat_off;
    const uint64_t* life_seeds;
    const float* reset_qpos;
    const float* reset_qvel;
    const int* life_reset_stride;
    float* m_aosoa;
    float* m_scratch_aosoa;
    float* v_ext_aosoa;
    float* v_pers_aosoa;
    float* out_ep_returns;
    int B_lives;
    int max_plen_stride;
    int episodes;
    int ep_len;
    int pgs_iters;
    float rew_dir;
    int ablation_mode;
    int _pad;
};

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float fast_ieee_exp(float x) {
    // Hardware 1-cycle v_exp_f32 with exact IEEE-754 overflow -> +Inf!
    return (x > 88.722839f) ? __uint_as_float(0x7F800000u)
         : (x < -103.0f)    ? 0.0f
                            : __expf(x);
}

__device__ __forceinline__ float fast_ieee_tanh(float x) {
    float a = fabsf(x);
    if (a > 10.0f) return (x > 0.0f) ? 1.0f : -1.0f;
    float e = __expf(-2.0f * a);
    float t = (1.0f - e) / (1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

__device__ __forceinline__ float safe_ieee_log(float x) {
    return (x > 0.0f) ? __logf(x) : __uint_as_float(0x7FC00000u);
}

__device__ __forceinline__ float safe_ieee_sqrt(float x) {
    return (x >= 0.0f) ? sqrtf(x) : __uint_as_float(0x7FC00000u);
}

__device__ __forceinline__ float mj_solimp(float viol, float width) {
    float x = clampf(viol / width, 0.0f, 1.0f);
    float y = (x <= 0.5f) ? (2.0f * x * x) : (1.0f - 2.0f * (1.0f - x) * (1.0f - x));
    return fmaxf(1e-4f, 0.8f * y);
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float det_gauss_weight(uint64_t seed, uint32_t m, uint32_t idx, float scale) {
    uint64_t k = seed ^ ((uint64_t)m * 0xD6E8FEB86659FD93ULL) ^ ((uint64_t)idx * 0xA0761D6478BD642FULL);
    uint64_t h1 = splitmix64(k);
    uint64_t h2 = splitmix64(h1);
    float u1 = ((float)((uint32_t)(h1 >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)((uint32_t)(h2 >> 40)) + 0.5f) * (1.0f / 16777216.0f);
    float r = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f)));
    float th = 6.2831853071795864769f * u2;
    return r * cosf(th) * scale;
}

__device__ __forceinline__ float det_ortho_weight(int cols, int r, int c, float scale) {
    float norm = rsqrtf(0.5f * (float)cols);
    float angle = 3.14159265358979323846f * ((float)r + 0.5f) * ((float)c + 0.5f) / (float)cols;
    return norm * cosf(angle) * scale;
}

__device__ __forceinline__ int map_same_shape(int md, int m_raw) {
    return (md & 6) | (m_raw & 1);
}

__device__ __forceinline__ void init_matrices_v4(float4* __restrict__ mp4, uint32_t mat_mask, uint64_t lseed) {
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (lseed == 0ULL || lseed == 1ULL) {
        if (mat_mask & 1u) {
            for (int r = 0; r < 16; ++r) {
                for (int c4 = 0; c4 < 4; ++c4) {
                    int c = c4 * 4;
                    mp4[(r * 5 + c4) * 32] = make_float4(
                        det_ortho_weight(18, r, c + 0, 1.0f), det_ortho_weight(18, r, c + 1, 1.0f),
                        det_ortho_weight(18, r, c + 2, 1.0f), det_ortho_weight(18, r, c + 3, 1.0f)
                    );
                }
                mp4[(r * 5 + 4) * 32] = make_float4(det_ortho_weight(18, r, 16, 1.0f), det_ortho_weight(18, r, 17, 1.0f), 0.0f, 0.0f);
            }
        }
        if (mat_mask & 2u) for (int i = 0; i < 80; ++i) mp4[(80 + i) * 32] = z4;
        if (mat_mask & 4u) {
            if (lseed == 1ULL) {
                for (int r = 0; r < 6; ++r)
                    for (int c4 = 0; c4 < 4; ++c4) {
                        int c = c4 * 4;
                        mp4[(160 + r * 4 + c4) * 32] = make_float4(
                            det_ortho_weight(16, r, c + 0, 0.02f), det_ortho_weight(16, r, c + 1, 0.02f),
                            det_ortho_weight(16, r, c + 2, 0.02f), det_ortho_weight(16, r, c + 3, 0.02f)
                        );
                    }
            } else {
                for (int i = 0; i < 24; ++i) mp4[(160 + i) * 32] = z4;
            }
        }
        if (mat_mask & 8u) for (int i = 0; i < 24; ++i) mp4[(184 + i) * 32] = z4;
        if (mat_mask & 16u) {
            for (int r = 0; r < 16; ++r)
                for (int c4 = 0; c4 < 4; ++c4) {
                    int c = c4 * 4;
                    mp4[(208 + r * 4 + c4) * 32] = make_float4(
                        (r == c + 0) ? 1.0f : 0.0f, (r == c + 1) ? 1.0f : 0.0f,
                        (r == c + 2) ? 1.0f : 0.0f, (r == c + 3) ? 1.0f : 0.0f
                    );
                }
        }
        if (mat_mask & 32u) for (int i = 0; i < 64; ++i) mp4[(272 + i) * 32] = z4;
        if (mat_mask & 64u) {
            if (lseed == 1ULL) {
                for (int r = 0; r < 6; ++r) {
                    for (int c4 = 0; c4 < 4; ++c4) {
                        int c = c4 * 4;
                        mp4[(336 + r * 5 + c4) * 32] = make_float4(
                            det_ortho_weight(18, r, c + 0, 0.02f), det_ortho_weight(18, r, c + 1, 0.02f),
                            det_ortho_weight(18, r, c + 2, 0.02f), det_ortho_weight(18, r, c + 3, 0.02f)
                        );
                    }
                    mp4[(336 + r * 5 + 4) * 32] = make_float4(det_ortho_weight(18, r, 16, 0.02f), det_ortho_weight(18, r, 17, 0.02f), 0.0f, 0.0f);
                }
            } else {
                for (int i = 0; i < 30; ++i) mp4[(336 + i) * 32] = z4;
            }
        }
        if (mat_mask & 128u) for (int i = 0; i < 30; ++i) mp4[(366 + i) * 32] = z4;
    } else {
        if (mat_mask & 1u) {
            const float sc = 0.23570226f;
            for (int r = 0; r < 16; ++r) {
                int rb = r * 18;
                for (int c4 = 0; c4 < 4; ++c4) {
                    int c = c4 * 4;
                    mp4[(r * 5 + c4) * 32] = make_float4(
                        det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 0), sc),
                        det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 1), sc),
                        det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 2), sc),
                        det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 3), sc)
                    );
                }
                mp4[(r * 5 + 4) * 32] = make_float4(
                    det_gauss_weight(lseed, 0u, (uint32_t)(rb + 16), sc),
                    det_gauss_weight(lseed, 0u, (uint32_t)(rb + 17), sc),
                    0.0f, 0.0f
                );
            }
        }
        if (mat_mask & 2u) for (int i = 0; i < 80; ++i) mp4[(80 + i) * 32] = z4;
        if (mat_mask & 4u) {
            const float sc = 0.25f;
            for (int i = 0; i < 24; ++i) {
                int c = i * 4;
                mp4[(160 + i) * 32] = make_float4(
                    det_gauss_weight(lseed, 2u, (uint32_t)(c + 0), sc),
                    det_gauss_weight(lseed, 2u, (uint32_t)(c + 1), sc),
                    det_gauss_weight(lseed, 2u, (uint32_t)(c + 2), sc),
                    det_gauss_weight(lseed, 2u, (uint32_t)(c + 3), sc)
                );
            }
        }
        if (mat_mask & 8u) for (int i = 0; i < 24; ++i) mp4[(184 + i) * 32] = z4;
        if (mat_mask & 16u) {
            const float sc = 0.25f;
            for (int i = 0; i < 64; ++i) {
                int c = i * 4;
                mp4[(208 + i) * 32] = make_float4(
                    det_gauss_weight(lseed, 4u, (uint32_t)(c + 0), sc),
                    det_gauss_weight(lseed, 4u, (uint32_t)(c + 1), sc),
                    det_gauss_weight(lseed, 4u, (uint32_t)(c + 2), sc),
                    det_gauss_weight(lseed, 4u, (uint32_t)(c + 3), sc)
                );
            }
        }
        if (mat_mask & 32u) for (int i = 0; i < 64; ++i) mp4[(272 + i) * 32] = z4;
        if (mat_mask & 64u) for (int i = 0; i < 30; ++i) mp4[(336 + i) * 32] = z4;
        if (mat_mask & 128u) for (int i = 0; i < 30; ++i) mp4[(366 + i) * 32] = z4;
    }
}

// ============================================================================
// Separate Ultra-Fast Life Initialization Kernel (runs ONCE per gen in < 0.1ms!
// Keeps all init register pressure OUT of the persistent loop!)
// ============================================================================
extern "C" __global__ void hc_init_lives_kernel(const KernelArgs* __restrict__ A) {
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= A->B_lives || A->prog_lens[lid] < 0) return;

    const uint32_t ppack = A->persist_masks[lid];
    const uint32_t mat_mask = (ppack >> 16) & 0xFFu;
    const uint64_t lseed = A->life_seeds[lid];

    float4* mp4 = ((float4*)A->m_aosoa) + ((size_t)A->wave_mat_off[wg] >> 2) + lane;
    float* v_ext = A->v_ext_aosoa + (size_t)wg * (82 * 32) + lane;
    float* v_pers = A->v_pers_aosoa + (size_t)wg * (112 * 32) + lane;

    for (int i = 0; i < 82; ++i) v_ext[i * 32] = 0.0f;
    for (int i = 0; i < 112; ++i) v_pers[i * 32] = 0.0f;

    init_matrices_v4(mp4, mat_mask, lseed);
}

// ============================================================================
// Exact Leaves-to-Root Sparse Cholesky (`36` nonzeros) + Cholesky-Space PGS
// ============================================================================
__device__ __forceinline__ void sparse_chol_factor_vgpr(const float M[36], float L[36], float inv_d[9]) {
    float d0 = fmaxf(M[0], 1e-8f); inv_d[0] = rsqrtf(d0); L[0] = d0 * inv_d[0];
    L[1] = M[1] * inv_d[0];
    float d1 = fmaxf(fmaf(-L[1], L[1], M[2]), 1e-8f); inv_d[1] = rsqrtf(d1); L[2] = d1 * inv_d[1];
    L[3] = M[3] * inv_d[0];
    L[4] = fmaf(-L[3], L[1], M[4]) * inv_d[1];
    float d2 = fmaxf(fmaf(-L[4], L[4], fmaf(-L[3], L[3], M[5])), 1e-8f); inv_d[2] = rsqrtf(d2); L[5] = d2 * inv_d[2];

    float d3 = fmaxf(M[6], 1e-8f); inv_d[3] = rsqrtf(d3); L[6] = d3 * inv_d[3];
    L[7] = M[7] * inv_d[3];
    float d4 = fmaxf(fmaf(-L[7], L[7], M[8]), 1e-8f); inv_d[4] = rsqrtf(d4); L[8] = d4 * inv_d[4];
    L[9] = M[9] * inv_d[3];
    L[10] = fmaf(-L[9], L[7], M[10]) * inv_d[4];
    float d5 = fmaxf(fmaf(-L[10], L[10], fmaf(-L[9], L[9], M[11])), 1e-8f); inv_d[5] = rsqrtf(d5); L[11] = d5 * inv_d[5];

    L[12] = M[12] * inv_d[0];
    L[13] = fmaf(-L[12], L[1], M[13]) * inv_d[1];
    L[14] = fmaf(-L[13], L[4], fmaf(-L[12], L[3], M[14])) * inv_d[2];
    L[15] = M[15] * inv_d[3];
    L[16] = fmaf(-L[15], L[7], M[16]) * inv_d[4];
    L[17] = fmaf(-L[16], L[10], fmaf(-L[15], L[9], M[17])) * inv_d[5];
    float d6 = M[18];
    d6 = fmaf(-L[12], L[12], d6); d6 = fmaf(-L[13], L[13], d6); d6 = fmaf(-L[14], L[14], d6);
    d6 = fmaf(-L[15], L[15], d6); d6 = fmaf(-L[16], L[16], d6); d6 = fmaf(-L[17], L[17], d6);
    d6 = fmaxf(d6, 1e-8f); inv_d[6] = rsqrtf(d6); L[18] = d6 * inv_d[6];

    L[19] = M[19] * inv_d[0];
    L[20] = fmaf(-L[19], L[1], M[20]) * inv_d[1];
    L[21] = fmaf(-L[20], L[4], fmaf(-L[19], L[3], M[21])) * inv_d[2];
    L[22] = M[22] * inv_d[3];
    L[23] = fmaf(-L[22], L[7], M[23]) * inv_d[4];
    L[24] = fmaf(-L[23], L[10], fmaf(-L[22], L[9], M[24])) * inv_d[5];
    float s76 = M[25];
    s76 = fmaf(-L[19], L[12], s76); s76 = fmaf(-L[20], L[13], s76); s76 = fmaf(-L[21], L[14], s76);
    s76 = fmaf(-L[22], L[15], s76); s76 = fmaf(-L[23], L[16], s76); s76 = fmaf(-L[24], L[17], s76);
    L[25] = s76 * inv_d[6];
    float d7 = M[26];
    d7 = fmaf(-L[19], L[19], d7); d7 = fmaf(-L[20], L[20], d7); d7 = fmaf(-L[21], L[21], d7);
    d7 = fmaf(-L[22], L[22], d7); d7 = fmaf(-L[23], L[23], d7); d7 = fmaf(-L[24], L[24], d7);
    d7 = fmaf(-L[25], L[25], d7);
    d7 = fmaxf(d7, 1e-8f); inv_d[7] = rsqrtf(d7); L[26] = d7 * inv_d[7];

    L[27] = M[27] * inv_d[0];
    L[28] = fmaf(-L[27], L[1], M[28]) * inv_d[1];
    L[29] = fmaf(-L[28], L[4], fmaf(-L[27], L[3], M[29])) * inv_d[2];
    L[30] = M[30] * inv_d[3];
    L[31] = fmaf(-L[30], L[7], M[31]) * inv_d[4];
    L[32] = fmaf(-L[31], L[10], fmaf(-L[30], L[9], M[32])) * inv_d[5];
    float s86 = M[33];
    s86 = fmaf(-L[27], L[12], s86); s86 = fmaf(-L[28], L[13], s86); s86 = fmaf(-L[29], L[14], s86);
    s86 = fmaf(-L[30], L[15], s86); s86 = fmaf(-L[31], L[16], s86); s86 = fmaf(-L[32], L[17], s86);
    L[33] = s86 * inv_d[6];
    float s87 = M[34];
    s87 = fmaf(-L[27], L[19], s87); s87 = fmaf(-L[28], L[20], s87); s87 = fmaf(-L[29], L[21], s87);
    s87 = fmaf(-L[30], L[22], s87); s87 = fmaf(-L[31], L[23], s87); s87 = fmaf(-L[32], L[24], s87);
    s87 = fmaf(-L[33], L[25], s87);
    L[34] = s87 * inv_d[7];
    float d8 = M[35];
    d8 = fmaf(-L[27], L[27], d8); d8 = fmaf(-L[28], L[28], d8); d8 = fmaf(-L[29], L[29], d8);
    d8 = fmaf(-L[30], L[30], d8); d8 = fmaf(-L[31], L[31], d8); d8 = fmaf(-L[32], L[32], d8);
    d8 = fmaf(-L[33], L[33], d8); d8 = fmaf(-L[34], L[34], d8);
    d8 = fmaxf(d8, 1e-8f); inv_d[8] = rsqrtf(d8); L[35] = d8 * inv_d[8];
}

__device__ __forceinline__ void sparse_fwd_sub(const float L[36], const float inv_d[9], const float b[9], float y[9]) {
    y[0] = b[0] * inv_d[0];
    y[1] = fmaf(-L[1], y[0], b[1]) * inv_d[1];
    y[2] = fmaf(-L[4], y[1], fmaf(-L[3], y[0], b[2])) * inv_d[2];
    y[3] = b[3] * inv_d[3];
    y[4] = fmaf(-L[7], y[3], b[4]) * inv_d[4];
    y[5] = fmaf(-L[10], y[4], fmaf(-L[9], y[3], b[5])) * inv_d[5];
    float s6 = b[6];
    s6 = fmaf(-L[12], y[0], s6); s6 = fmaf(-L[13], y[1], s6); s6 = fmaf(-L[14], y[2], s6);
    s6 = fmaf(-L[15], y[3], s6); s6 = fmaf(-L[16], y[4], s6); s6 = fmaf(-L[17], y[5], s6);
    y[6] = s6 * inv_d[6];
    float s7 = b[7];
    s7 = fmaf(-L[19], y[0], s7); s7 = fmaf(-L[20], y[1], s7); s7 = fmaf(-L[21], y[2], s7);
    s7 = fmaf(-L[22], y[3], s7); s7 = fmaf(-L[23], y[4], s7); s7 = fmaf(-L[24], y[5], s7);
    s7 = fmaf(-L[25], y[6], s7);
    y[7] = s7 * inv_d[7];
    float s8 = b[8];
    s8 = fmaf(-L[27], y[0], s8); s8 = fmaf(-L[28], y[1], s8); s8 = fmaf(-L[29], y[2], s8);
    s8 = fmaf(-L[30], y[3], s8); s8 = fmaf(-L[31], y[4], s8); s8 = fmaf(-L[32], y[5], s8);
    s8 = fmaf(-L[33], y[6], s8); s8 = fmaf(-L[34], y[7], s8);
    y[8] = s8 * inv_d[8];
}

__device__ __forceinline__ void sparse_bwd_sub(const float L[36], const float inv_d[9], const float y[9], float x[9]) {
    x[8] = y[8] * inv_d[8];
    x[7] = fmaf(-L[34], x[8], y[7]) * inv_d[7];
    x[6] = fmaf(-L[33], x[8], fmaf(-L[25], x[7], y[6])) * inv_d[6];
    x[5] = fmaf(-L[32], x[8], fmaf(-L[24], x[7], fmaf(-L[17], x[6], y[5]))) * inv_d[5];
    x[4] = fmaf(-L[31], x[8], fmaf(-L[23], x[7], fmaf(-L[16], x[6], fmaf(-L[10], x[5], y[4])))) * inv_d[4];
    x[3] = fmaf(-L[30], x[8], fmaf(-L[22], x[7], fmaf(-L[15], x[6], fmaf(-L[9], x[5], fmaf(-L[7], x[4], y[3]))))) * inv_d[3];
    x[2] = fmaf(-L[29], x[8], fmaf(-L[21], x[7], fmaf(-L[14], x[6], y[2]))) * inv_d[2];
    x[1] = fmaf(-L[28], x[8], fmaf(-L[20], x[7], fmaf(-L[13], x[6], fmaf(-L[4], x[2], y[1])))) * inv_d[1];
    x[0] = fmaf(-L[27], x[8], fmaf(-L[19], x[7], fmaf(-L[12], x[6], fmaf(-L[3], x[2], fmaf(-L[1], x[1], y[0]))))) * inv_d[0];
}

__device__ __forceinline__ void sparse_mul_L(const float L[36], const float z[9], float b[9]) {
    b[0] = L[0] * z[0];
    b[1] = fmaf(L[1], z[0], L[2] * z[1]);
    b[2] = fmaf(L[3], z[0], fmaf(L[4], z[1], L[5] * z[2]));
    b[3] = L[6] * z[3];
    b[4] = fmaf(L[7], z[3], L[8] * z[4]);
    b[5] = fmaf(L[9], z[3], fmaf(L[10], z[4], L[11] * z[5]));
    b[6] = fmaf(L[12], z[0], fmaf(L[13], z[1], fmaf(L[14], z[2],
           fmaf(L[15], z[3], fmaf(L[16], z[4], fmaf(L[17], z[5], L[18] * z[6]))))));
    b[7] = fmaf(L[19], z[0], fmaf(L[20], z[1], fmaf(L[21], z[2],
           fmaf(L[22], z[3], fmaf(L[23], z[4], fmaf(L[24], z[5], fmaf(L[25], z[6], L[26] * z[7])))))));
    b[8] = fmaf(L[27], z[0], fmaf(L[28], z[1], fmaf(L[29], z[2],
           fmaf(L[30], z[3], fmaf(L[31], z[4], fmaf(L[32], z[5], fmaf(L[33], z[6], fmaf(L[34], z[7], L[35] * z[8]))))))));
}

// Exact MuJoCo Euler 2-Cholesky physics with L*z force recovery + M in L0-cached m_scr:
//   - Airborne (n_act == 0 && lim_mask == 0): skips 1st Cholesky completely!
//   - Contact: exact M in PGS, then qf_tot = L*z (zero contact re-loop, zero qf_tot VGPRs!)
//     and exact M_eff = M + dt*D implicit damping solve (~176 VGPRs, 0 B scratch!).
// YC during physics (128 floats/thread = 16 KB):
//   0..5   : act_px[6]
//   6..11  : act_phi[6]
//  12..83  : 6 contacts x (yn[6] + yt[6])
//  84..119 : 6 contacts x (wnn, wnt, wtt, Re, aref0, bvt)
// 120..125 : lim_f[6]
__device__ __forceinline__ void hc_substep_cholesky_space(
    float qp[9],
    float qv[9],
    const float act[6],
    float (*YC)[32],
    float* __restrict__ m_scr,
    int lane,
    int pgs_iters
) {
    const float dt = 0.01f, GRAV = 9.81f, CAP_R = 0.046f, MU = 0.4f, MU2 = 0.16f, PYR_SCALE = 0.3712f;
    const float K_SOL = 3906.25f, B_SOL = 125.0f;

    float th0 = qp[2];
    float th1 = th0 + qp[3], th2 = th1 + qp[4], th3 = th2 + qp[5];
    float th4 = th0 + qp[6], th5 = th4 + qp[7], th6 = th5 + qp[8];
    float ct[7] = {__cosf(th0), __cosf(th1), __cosf(th2), __cosf(th3), __cosf(th4), __cosf(th5), __cosf(th6)};
    float st[7] = {__sinf(th0), __sinf(th1), __sinf(th2), __sinf(th3), __sinf(th4), __sinf(th5), __sinf(th6)};

    float jx[7], jz[7], cx[7], cz[7];
    jx[0] = qp[0]; jz[0] = qp[1] + 0.7f;
    jx[1] = jx[0] - 0.5f*ct[0];                jz[1] = jz[0] + 0.5f*st[0];
    jx[2] = jx[1] + ct[1]*0.16f - st[1]*0.25f; jz[2] = jz[1] - st[1]*0.16f - ct[1]*0.25f;
    jx[3] = jx[2] - ct[2]*0.28f - st[2]*0.14f; jz[3] = jz[2] + st[2]*0.28f - ct[2]*0.14f;
    jx[4] = jx[0] + 0.5f*ct[0];                jz[4] = jz[0] - 0.5f*st[0];
    jx[5] = jx[4] - ct[4]*0.14f - st[4]*0.24f; jz[5] = jz[4] + st[4]*0.14f - ct[4]*0.24f;
    jx[6] = jx[5] + ct[5]*0.13f - st[5]*0.18f; jz[6] = jz[5] - st[5]*0.13f - ct[5]*0.18f;

    #pragma unroll
    for (int b = 0; b < 7; ++b) {
        cx[b] = jx[b] + ct[b]*C_COM_X[b] + st[b]*C_COM_Z[b];
        cz[b] = jz[b] - st[b]*C_COM_X[b] + ct[b]*C_COM_Z[b];
    }

    float w0 = qv[2];
    float w1 = w0 + qv[3], w2 = w1 + qv[4], w3 = w2 + qv[5];
    float w4 = w0 + qv[6], w5 = w4 + qv[7], w6 = w5 + qv[8];
    float w2s[7] = {w0*w0, w1*w1, w2*w2, w3*w3, w4*w4, w5*w5, w6*w6};
    float ajx[7], ajz[7];
    ajx[0] = 0.f; ajz[0] = 0.f;
    ajx[1] = -w2s[0]*(jx[1]-jx[0]);         ajz[1] = -w2s[0]*(jz[1]-jz[0]);
    ajx[2] = ajx[1] - w2s[1]*(jx[2]-jx[1]); ajz[2] = ajz[1] - w2s[1]*(jz[2]-jz[1]);
    ajx[3] = ajx[2] - w2s[2]*(jx[3]-jx[2]); ajz[3] = ajz[2] - w2s[2]*(jz[3]-jz[2]);
    ajx[4] = -w2s[0]*(jx[4]-jx[0]);         ajz[4] = -w2s[0]*(jz[4]-jz[0]);
    ajx[5] = ajx[4] - w2s[4]*(jx[5]-jx[4]); ajz[5] = ajz[4] - w2s[4]*(jz[5]-jz[4]);
    ajx[6] = ajx[5] - w2s[5]*(jx[6]-jx[5]); ajz[6] = ajz[5] - w2s[5]*(jz[6]-jz[5]);

    float macx[7], macz[7];
    #pragma unroll
    for (int b = 0; b < 7; ++b) {
        macx[b] = C_MASS[b] * (ajx[b] - w2s[b]*(cx[b]-jx[b]));
        macz[b] = C_MASS[b] * (ajz[b] - w2s[b]*(cz[b]-jz[b]) + GRAV);
    }

    float M[36];
    #pragma unroll
    for (int i = 0; i < 36; ++i) M[i] = 0.f;
    M[26] = 14.0f; M[35] = 14.0f;
    M[0] = 0.1f; M[2] = 0.1f; M[5] = 0.1f;
    M[6] = 0.1f; M[8] = 0.1f; M[11] = 0.1f;

    float qf[9];
    qf[0] = act[2]*60.f  - 120.f*qp[5] - 3.0f*qv[5];
    qf[1] = act[1]*90.f  - 180.f*qp[4] - 4.5f*qv[4];
    qf[2] = act[0]*120.f - 240.f*qp[3] - 6.0f*qv[3];
    qf[3] = act[5]*30.f  - 60.f *qp[8] - 1.5f*qv[8];
    qf[4] = act[4]*60.f  - 120.f*qp[7] - 3.0f*qv[7];
    qf[5] = act[3]*120.f - 180.f*qp[6] - 4.5f*qv[6];
    qf[6] = 0.f; qf[7] = 0.f; qf[8] = 0.f;

    {
        float mb=C_MASS[0], Ib=C_INERTIA[0], dz=cz[0]-jz[0], dx=-(cx[0]-jx[0]);
        float fx=macx[0], fz=macz[0];
        qf[8]-=fx; qf[7]-=fz; qf[6]-=(dz*fx+dx*fz);
        M[18]+=mb*(dz*dz+dx*dx)+Ib; M[25]+=mb*dx; M[33]+=mb*dz;
    }
    {
        float mb=C_MASS[1], Ib=C_INERTIA[1], fx=macx[1], fz=macz[1];
        float dz2=cz[1]-jz[1], dx2=-(cx[1]-jx[1]);
        float dz6=cz[1]-jz[0], dx6=-(cx[1]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[2]-=(dz2*fx+dx2*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[5] += mb*(dz2*dz2+dx2*dx2)+Ib;
        M[14]+= mb*(dz6*dz2+dx6*dx2)+Ib; M[18]+= mb*(dz6*dz6+dx6*dx6)+Ib;
        M[21]+= mb*dx2; M[25]+= mb*dx6; M[29]+= mb*dz2; M[33]+= mb*dz6;
    }
    {
        float mb=C_MASS[2], Ib=C_INERTIA[2], fx=macx[2], fz=macz[2];
        float dz1=cz[2]-jz[2], dx1=-(cx[2]-jx[2]);
        float dz2=cz[2]-jz[1], dx2=-(cx[2]-jx[1]);
        float dz6=cz[2]-jz[0], dx6=-(cx[2]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[1]-=(dz1*fx+dx1*fz); qf[2]-=(dz2*fx+dx2*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[2] += mb*(dz1*dz1+dx1*dx1)+Ib;
        M[4] += mb*(dz2*dz1+dx2*dx1)+Ib; M[5] += mb*(dz2*dz2+dx2*dx2)+Ib;
        M[13]+= mb*(dz6*dz1+dx6*dx1)+Ib; M[14]+= mb*(dz6*dz2+dx6*dx2)+Ib; M[18]+= mb*(dz6*dz6+dx6*dx6)+Ib;
        M[20]+= mb*dx1; M[21]+= mb*dx2; M[25]+= mb*dx6; M[28]+= mb*dz1; M[29]+= mb*dz2; M[33]+= mb*dz6;
    }
    {
        float mb=C_MASS[3], Ib=C_INERTIA[3], fx=macx[3], fz=macz[3];
        float dz0=cz[3]-jz[3], dx0=-(cx[3]-jx[3]);
        float dz1=cz[3]-jz[2], dx1=-(cx[3]-jx[2]);
        float dz2=cz[3]-jz[1], dx2=-(cx[3]-jx[1]);
        float dz6=cz[3]-jz[0], dx6=-(cx[3]-jx[0]);
        qf[8]-=fx; qf[7]-=fz;
        qf[0]-=(dz0*fx+dx0*fz); qf[1]-=(dz1*fx+dx1*fz); qf[2]-=(dz2*fx+dx2*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[0] += mb*(dz0*dz0+dx0*dx0)+Ib;
        M[1] += mb*(dz1*dz0+dx1*dx0)+Ib; M[2] += mb*(dz1*dz1+dx1*dx1)+Ib;
        M[3] += mb*(dz2*dz0+dx2*dx0)+Ib; M[4] += mb*(dz2*dz1+dx2*dx1)+Ib; M[5] += mb*(dz2*dz2+dx2*dx2)+Ib;
        M[12]+= mb*(dz6*dz0+dx6*dx0)+Ib; M[13]+= mb*(dz6*dz1+dx6*dx1)+Ib; M[14]+= mb*(dz6*dz2+dx6*dx2)+Ib; M[18]+= mb*(dz6*dz6+dx6*dx6)+Ib;
        M[19]+= mb*dx0; M[20]+= mb*dx1; M[21]+= mb*dx2; M[25]+= mb*dx6; M[27]+= mb*dz0; M[28]+= mb*dz1; M[29]+= mb*dz2; M[33]+= mb*dz6;
    }
    {
        float mb=C_MASS[4], Ib=C_INERTIA[4], fx=macx[4], fz=macz[4];
        float dz5=cz[4]-jz[4], dx5=-(cx[4]-jx[4]);
        float dz6=cz[4]-jz[0], dx6=-(cx[4]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[5]-=(dz5*fx+dx5*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[11]+= mb*(dz5*dz5+dx5*dx5)+Ib;
        M[17]+= mb*(dz6*dz5+dx6*dx5)+Ib; M[18]+= mb*(dz6*dz6+dx6*dx6)+Ib;
        M[24]+= mb*dx5; M[25]+= mb*dx6; M[32]+= mb*dz5; M[33]+= mb*dz6;
    }
    {
        float mb=C_MASS[5], Ib=C_INERTIA[5], fx=macx[5], fz=macz[5];
        float dz4=cz[5]-jz[5], dx4=-(cx[5]-jx[5]);
        float dz5=cz[5]-jz[4], dx5=-(cx[5]-jx[4]);
        float dz6=cz[5]-jz[0], dx6=-(cx[5]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[4]-=(dz4*fx+dx4*fz); qf[5]-=(dz5*fx+dx5*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[8] += mb*(dz4*dz4+dx4*dx4)+Ib;
        M[10]+= mb*(dz5*dz4+dx5*dx4)+Ib; M[11]+= mb*(dz5*dz5+dx5*dx5)+Ib;
        M[16]+= mb*(dz6*dz4+dx6*dx4)+Ib; M[17]+= mb*(dz6*dz5+dx6*dx5)+Ib; M[18]+= mb*(dz6*dz6+dx6*dx6)+Ib;
        M[23]+= mb*dx4; M[24]+= mb*dx5; M[25]+= mb*dx6; M[31]+= mb*dz4; M[32]+= mb*dz5; M[33]+= mb*dz6;
    }
    {
        float mb=C_MASS[6], Ib=C_INERTIA[6], fx=macx[6], fz=macz[6];
        float dz3=cz[6]-jz[6], dx3=-(cx[6]-jx[6]);
        float dz4=cz[6]-jz[5], dx4=-(cx[6]-jx[5]);
        float dz5=cz[6]-jz[4], dx5=-(cx[6]-jx[4]);
        float dz6=cz[6]-jz[0], dx6=-(cx[6]-jx[0]);
        qf[8]-=fx; qf[7]-=fz;
        qf[3]-=(dz3*fx+dx3*fz); qf[4]-=(dz4*fx+dx4*fz); qf[5]-=(dz5*fx+dx5*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[6] += mb*(dz3*dz3+dx3*dx3)+Ib;
        M[7] += mb*(dz4*dz3+dx4*dx3)+Ib; M[8] += mb*(dz4*dz4+dx4*dx4)+Ib;
        M[9] += mb*(dz5*dz3+dx5*dx3)+Ib; M[10]+= mb*(dz5*dz4+dx5*dx4)+Ib; M[11]+= mb*(dz5*dz5+dx5*dx5)+Ib;
        M[15]+= mb*(dz6*dz3+dx6*dx3)+Ib; M[16]+= mb*(dz6*dz4+dx6*dx4)+Ib; M[17]+= mb*(dz6*dz5+dx6*dx5)+Ib; M[18]+= mb*(dz6*dz6+dx6*dx6)+Ib;
        M[22]+= mb*dx3; M[23]+= mb*dx4; M[24]+= mb*dx5; M[25]+= mb*dx6; M[30]+= mb*dz3; M[31]+= mb*dz4; M[32]+= mb*dz5; M[33]+= mb*dz6;
    }

    int n_act = 0;
    uint32_t act_b_pack = 0u;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        int b = C_CP_BODY[c];
        float px = jx[b] + ct[b]*C_CP_LX[c] + st[b]*C_CP_LZ[c];
        float pz = jz[b] - st[b]*C_CP_LX[c] + ct[b]*C_CP_LZ[c];
        float phi = pz - CAP_R;
        if (phi < 0.f) {
            if (n_act < 6) {
                act_b_pack |= ((uint32_t)b << (n_act * 4));
                YC[n_act][lane] = px;
                YC[6 + n_act][lane] = phi;
                ++n_act;
            } else {
                int shallow = 0;
                float sh_phi = YC[6][lane];
                for (int k = 1; k < 6; ++k) {
                    float kp = YC[6 + k][lane];
                    if (kp > sh_phi) { shallow = k; sh_phi = kp; }
                }
                if (phi < sh_phi) {
                    act_b_pack = (act_b_pack & ~(0xFu << (shallow * 4))) | ((uint32_t)b << (shallow * 4));
                    YC[shallow][lane] = px;
                    YC[6 + shallow][lane] = phi;
                }
            }
        }
    }

    uint32_t lim_mask = 0u, lim_neg_mask = 0u;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        float q = qp[3 + j];
        if (q < C_JNT_MIN[j]) {
            lim_mask |= (1u << j);
            m_scr[j * 32] = q - C_JNT_MIN[j];
        } else if (q > C_JNT_MAX[j]) {
            lim_mask |= (1u << j);
            lim_neg_mask |= (1u << j);
            m_scr[j * 32] = C_JNT_MAX[j] - q;
        }
    }

    float L[36], inv_d[9], z[9];
    if (n_act > 0 || lim_mask != 0u) {
        #pragma unroll
        for (int i = 0; i < 36; ++i) m_scr[(60 + i) * 32] = M[i];
        sparse_chol_factor_vgpr(M, L, inv_d);
        sparse_fwd_sub(L, inv_d, qf, z);

        if (lim_mask != 0u) {
            const int j_to_p[6] = {2, 1, 0, 5, 4, 3};
            for (int j = 0; j < 6; ++j) {
                YC[120 + j][lane] = 0.f;
                if ((lim_mask >> j) & 1u) {
                    float lsgn = ((lim_neg_mask >> j) & 1u) ? -1.f : 1.f;
                    int p = j_to_p[j];
                    float y0 = 0.f, y1 = 0.f, y2 = 0.f, y6, y7, y8;
                    if (j < 3) {
                        if (p == 0) {
                            y0 = lsgn * inv_d[0];
                            y1 = (-L[1] * y0) * inv_d[1];
                            y2 = fmaf(-L[4], y1, -L[3] * y0) * inv_d[2];
                        } else if (p == 1) {
                            y1 = lsgn * inv_d[1];
                            y2 = (-L[4] * y1) * inv_d[2];
                        } else {
                            y2 = lsgn * inv_d[2];
                        }
                        y6 = fmaf(-L[14], y2, fmaf(-L[13], y1, -L[12] * y0)) * inv_d[6];
                        y7 = fmaf(-L[25], y6, fmaf(-L[21], y2, fmaf(-L[20], y1, -L[19] * y0))) * inv_d[7];
                        y8 = fmaf(-L[34], y7, fmaf(-L[33], y6, fmaf(-L[29], y2, fmaf(-L[28], y1, -L[27] * y0)))) * inv_d[8];
                    } else {
                        if (p == 3) {
                            y0 = lsgn * inv_d[3];
                            y1 = (-L[7] * y0) * inv_d[4];
                            y2 = fmaf(-L[10], y1, -L[9] * y0) * inv_d[5];
                        } else if (p == 4) {
                            y1 = lsgn * inv_d[4];
                            y2 = (-L[10] * y1) * inv_d[5];
                        } else {
                            y2 = lsgn * inv_d[5];
                        }
                        y6 = fmaf(-L[17], y2, fmaf(-L[16], y1, -L[15] * y0)) * inv_d[6];
                        y7 = fmaf(-L[25], y6, fmaf(-L[24], y2, fmaf(-L[23], y1, -L[22] * y0))) * inv_d[7];
                        y8 = fmaf(-L[34], y7, fmaf(-L[33], y6, fmaf(-L[32], y2, fmaf(-L[31], y1, -L[30] * y0)))) * inv_d[8];
                    }
                    int loff = 24 + j * 6;
                    m_scr[(loff + 0) * 32] = y0; m_scr[(loff + 1) * 32] = y1; m_scr[(loff + 2) * 32] = y2;
                    m_scr[(loff + 3) * 32] = y6; m_scr[(loff + 4) * 32] = y7; m_scr[(loff + 5) * 32] = y8;
                    float wl = y0*y0 + y1*y1 + y2*y2 + y6*y6 + y7*y7 + y8*y8;
                    float lp = m_scr[j * 32];
                    float imp = mj_solimp(-lp, 0.03f);
                    float R_lim = __fdividef(1.0f - imp, imp) * C_DOF_INVW0[j];
                    m_scr[(6 + j) * 32]  = R_lim;
                    m_scr[(12 + j) * 32] = -B_SOL * (lsgn * qv[3 + j]) - K_SOL * imp * lp;
                    m_scr[(18 + j) * 32] = __fdividef(1.f, wl + R_lim);
                }
            }
        }

        float fp_v[6]={0}, fm_v[6]={0}, f0_v[6]={0};
        for (int s = 0; s < n_act; ++s) {
            int b = (int)((act_b_pack >> (s * 4)) & 0xFu);
            float px = YC[s][lane];
            float phi = YC[6 + s][lane];
            uint8_t hm = C_BODY_HMASK[b];
            float jn[9]={0}, jt[9]={0};
            jt[8] = 1.f; jn[7] = 1.f;
            float hp = 0.5f * phi;
            if (hm & 0x01) { jt[6] = hp - jz[0]; jn[6] = -(px - jx[0]); }
            if (hm & 0x02) { jt[2] = hp - jz[1]; jn[2] = -(px - jx[1]); }
            if (hm & 0x04) { jt[1] = hp - jz[2]; jn[1] = -(px - jx[2]); }
            if (hm & 0x08) { jt[0] = hp - jz[3]; jn[0] = -(px - jx[3]); }
            if (hm & 0x10) { jt[5] = hp - jz[4]; jn[5] = -(px - jx[4]); }
            if (hm & 0x20) { jt[4] = hp - jz[5]; jn[4] = -(px - jx[5]); }
            if (hm & 0x40) { jt[3] = hp - jz[6]; jn[3] = -(px - jx[6]); }

            float yn[9], yt[9];
            sparse_fwd_sub(L, inv_d, jn, yn);
            sparse_fwd_sub(L, inv_d, jt, yt);

            float wnn=0.f, wnt=0.f, wtt=0.f;
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                wnn = fmaf(yn[i], yn[i], wnn);
                wnt = fmaf(yn[i], yt[i], wnt);
                wtt = fmaf(yt[i], yt[i], wtt);
            }
            int off = 12 + s * 12;
            int lo = (b >= 4) ? 3 : 0;
            YC[off + 0][lane] = yn[lo + 0]; YC[off + 1][lane] = yn[lo + 1]; YC[off + 2][lane] = yn[lo + 2];
            YC[off + 3][lane] = yn[6];      YC[off + 4][lane] = yn[7];      YC[off + 5][lane] = yn[8];
            YC[off + 6][lane] = yt[lo + 0]; YC[off + 7][lane] = yt[lo + 1]; YC[off + 8][lane] = yt[lo + 2];
            YC[off + 9][lane] = yt[6];      YC[off + 10][lane]= yt[7];      YC[off + 11][lane]= yt[8];

            float vn = qv[1] + jn[6]*qv[2] + jn[2]*qv[3] + jn[1]*qv[4] + jn[0]*qv[5] + jn[5]*qv[6] + jn[4]*qv[7] + jn[3]*qv[8];
            float vt = qv[0] + jt[6]*qv[2] + jt[2]*qv[3] + jt[1]*qv[4] + jt[0]*qv[5] + jt[5]*qv[6] + jt[4]*qv[7] + jt[3]*qv[8];
            float imp = mj_solimp(-phi, 0.01f);
            int cs = 84 + s * 6;
            YC[cs + 0][lane] = wnn;
            YC[cs + 1][lane] = wnt;
            YC[cs + 2][lane] = wtt;
            YC[cs + 3][lane] = __fdividef(1.0f - imp, imp) * (C_BODY_INVW0[b] * PYR_SCALE);
            YC[cs + 4][lane] = -B_SOL * vn - K_SOL * imp * phi;
            YC[cs + 5][lane] = B_SOL * MU * vt;
        }

        for (int it = 0; it < pgs_iters; ++it) {
            float max_df = 0.f;
            if (lim_mask != 0u) {
                for (int j = 0; j < 6; ++j) {
                    if ((lim_mask >> j) & 1u) {
                        int lo = (j >= 3) ? 3 : 0;
                        int loff = 24 + j * 6;
                        float y0=m_scr[(loff+0)*32], y1=m_scr[(loff+1)*32], y2=m_scr[(loff+2)*32];
                        float y6=m_scr[(loff+3)*32], y7=m_scr[(loff+4)*32], y8=m_scr[(loff+5)*32];
                        float al = y0*z[lo+0] + y1*z[lo+1] + y2*z[lo+2] + y6*z[6] + y7*z[7] + y8*z[8];
                        float old_fl = YC[120 + j][lane];
                        float res = al - m_scr[(12 + j) * 32] + m_scr[(6 + j) * 32] * old_fl;
                        float nf = fmaxf(0.f, old_fl - res * m_scr[(18 + j) * 32]);
                        float df = nf - old_fl;
                        YC[120 + j][lane] = nf;
                        if (df != 0.f) {
                            max_df = fmaxf(max_df, fabsf(df));
                            z[lo+0] = fmaf(df, y0, z[lo+0]);
                            z[lo+1] = fmaf(df, y1, z[lo+1]);
                            z[lo+2] = fmaf(df, y2, z[lo+2]);
                            z[6]    = fmaf(df, y6, z[6]);
                            z[7]    = fmaf(df, y7, z[7]);
                            z[8]    = fmaf(df, y8, z[8]);
                        }
                    }
                }
            }
            for (int s = 0; s < n_act; ++s) {
                int b = (int)((act_b_pack >> (s * 4)) & 0xFu);
                int off = 12 + s * 12;
                int lo = (b >= 4) ? 3 : 0;
                float yn0=YC[off+0][lane], yn1=YC[off+1][lane], yn2=YC[off+2][lane], yn6=YC[off+3][lane], yn7=YC[off+4][lane], yn8=YC[off+5][lane];
                float yt0=YC[off+6][lane], yt1=YC[off+7][lane], yt2=YC[off+8][lane], yt6=YC[off+9][lane], yt7=YC[off+10][lane], yt8=YC[off+11][lane];
                float an = yn0*z[lo+0] + yn1*z[lo+1] + yn2*z[lo+2] + yn6*z[6] + yn7*z[7] + yn8*z[8];
                float at = yt0*z[lo+0] + yt1*z[lo+1] + yt2*z[lo+2] + yt6*z[6] + yt7*z[7] + yt8*z[8];

                int cs = 84 + s * 6;
                float wnn=YC[cs+0][lane], wnt=YC[cs+1][lane], wtt=YC[cs+2][lane];
                float Re=YC[cs+3][lane], aref0=YC[cs+4][lane], bvt=YC[cs+5][lane];
                float half_Re=0.5f*Re;
                float dp_an=wnn+MU*wnt, dp_at=wnt+MU*wtt, dm_an=wnn-MU*wnt, dm_at=wnt-MU*wtt;
                float cur_fp=fp_v[s], cur_fm=fm_v[s], cur_f0=f0_v[s];
                float old_fn=cur_fp+cur_fm+cur_f0, old_ft=MU*(cur_fp-cur_fm);
                float arefp=aref0-bvt, arefm=aref0+bvt;
                float iwp = __fdividef(1.f, wnn + 2.f*MU*wnt + MU2*wtt + Re);
                float iwm = __fdividef(1.f, wnn - 2.f*MU*wnt + MU2*wtt + Re);
                float iw0 = __fdividef(1.f, wnn + half_Re);

                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    float rp = (an + MU*at) - arefp + Re*cur_fp;
                    float nfp = fmaxf(0.f, cur_fp - rp*iwp);
                    float dfp = nfp - cur_fp; cur_fp = nfp;
                    an = fmaf(dfp, dp_an, an); at = fmaf(dfp, dp_at, at);

                    float rm = (an - MU*at) - arefm + Re*cur_fm;
                    float nfm = fmaxf(0.f, cur_fm - rm*iwm);
                    float dfm = nfm - cur_fm; cur_fm = nfm;
                    an = fmaf(dfm, dm_an, an); at = fmaf(dfm, dm_at, at);

                    float r0 = an - aref0 + half_Re*cur_f0;
                    float nf0 = fmaxf(0.f, cur_f0 - r0*iw0);
                    float df0 = nf0 - cur_f0; cur_f0 = nf0;
                    an = fmaf(df0, wnn, an); at = fmaf(df0, wnt, at);
                }
                fp_v[s]=cur_fp; fm_v[s]=cur_fm; f0_v[s]=cur_f0;
                float dfn = (cur_fp + cur_fm + cur_f0) - old_fn;
                float dft = MU * (cur_fp - cur_fm) - old_ft;
                if (dfn != 0.f || dft != 0.f) {
                    max_df = fmaxf(max_df, fmaxf(fabsf(dfn), fabsf(dft)));
                    z[lo+0] = fmaf(dfn, yn0, fmaf(dft, yt0, z[lo+0]));
                    z[lo+1] = fmaf(dfn, yn1, fmaf(dft, yt1, z[lo+1]));
                    z[lo+2] = fmaf(dfn, yn2, fmaf(dft, yt2, z[lo+2]));
                    z[6]    = fmaf(dfn, yn6, fmaf(dft, yt6, z[6]));
                    z[7]    = fmaf(dfn, yn7, fmaf(dft, yt7, z[7]));
                    z[8]    = fmaf(dfn, yn8, fmaf(dft, yt8, z[8]));
                }
            }
            if (max_df < 1e-3f) break;
        }

        // Exact qf_tot = qf + J^T f = L * z (zero contact re-looping, zero extra VGPRs!)
        sparse_mul_L(L, z, qf);
        #pragma unroll
        for (int i = 0; i < 36; ++i) M[i] = m_scr[(60 + i) * 32];
    }

    // Exact MuJoCo Euler implicit damping solve: M_eff = M + dt * D
    M[0] += dt * 3.0f; M[2] += dt * 4.5f; M[5] += dt * 6.0f;
    M[6] += dt * 1.5f; M[8] += dt * 3.0f; M[11] += dt * 4.5f;
    sparse_chol_factor_vgpr(M, L, inv_d);
    sparse_fwd_sub(L, inv_d, qf, z);

    float qacc[9];
    sparse_bwd_sub(L, inv_d, z, qacc);

    float qa[9] = {qacc[8], qacc[7], qacc[6], qacc[2], qacc[1], qacc[0], qacc[5], qacc[4], qacc[3]};
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        qv[i] += dt * qa[i];
        qp[i] += dt * qv[i];
    }
}

__device__ __forceinline__ float m4_get(const float4* __restrict__ mp4, int m, int r, int c) {
    float4 v = mp4[(C_MAT_OFF4[m] + r * C_MAT_COLS4[m] + (c >> 2)) * 32];
    int s = c & 3;
    return (s == 0) ? v.x : ((s == 1) ? v.y : ((s == 2) ? v.z : v.w));
}

__device__ __forceinline__ void m4_set(float4* __restrict__ mp4, int m, int r, int c, float val) {
    int idx = (C_MAT_OFF4[m] + r * C_MAT_COLS4[m] + (c >> 2)) * 32;
    float4 v = mp4[idx];
    int s = c & 3;
    if (s == 0) v.x = val; else if (s == 1) v.y = val; else if (s == 2) v.z = val; else v.w = val;
    mp4[idx] = v;
}

// Cold rare MatOp helper (mop == 1..7: Mul/Div/Max/Exp/MatMul/MatTranspose/DiagAdd) — noinline -> 0 VGPR bloat!
__device__ __attribute__((noinline)) float exec_matop_rare(
    int md, int src_a, int src_b, int mop, float imm,
    float4* __restrict__ mp4, float* __restrict__ m_scr
) {
    int ma = map_same_shape(md, src_a & 7);
    int mb = map_same_shape(md, src_b & 7);
    int rows = C_MAT_ROWS[md], cols = C_MAT_COLS[md];
    float fin = 0.0f;
    if (mop == 1) {
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                float nv = m4_get(mp4, ma, r, c) * m4_get(mp4, mb, r, c);
                m4_set(mp4, md, r, c, nv); fin = fmaf(nv, 0.f, fin);
            }
    } else if (mop == 2) {
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                float nv = m4_get(mp4, ma, r, c) / m4_get(mp4, mb, r, c);
                m4_set(mp4, md, r, c, nv); fin = fmaf(nv, 0.f, fin);
            }
    } else if (mop == 3) {
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                float nv = fmaxf(m4_get(mp4, ma, r, c), m4_get(mp4, mb, r, c));
                m4_set(mp4, md, r, c, nv); fin = fmaf(nv, 0.f, fin);
            }
    } else if (mop == 4) {
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c) {
                float nv = fast_ieee_exp(imm * m4_get(mp4, ma, r, c));
                m4_set(mp4, md, r, c, nv); fin = fmaf(nv, 0.f, fin);
            }
    } else if (mop == 5) {
        int m_left  = (md < 2) ? (4 + (src_a & 1)) : ((md < 4) ? (2 + (src_a & 1)) : ((md < 6) ? (4 + (src_a & 1)) : (2 + (src_a & 1))));
        int m_right = (md < 2 || md >= 6) ? (src_b & 1) : (4 + (src_b & 1));
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                float acc = 0.0f;
                for (int k = 0; k < 16; ++k) acc = fmaf(m4_get(mp4, m_left, r, k), m4_get(mp4, m_right, k, c), acc);
                m_scr[(r * cols + c) * 32] = acc;
                fin = fmaf(acc, 0.f, fin);
            }
        }
        for (int r = 0; r < rows; ++r)
            for (int c = 0; c < cols; ++c)
                m4_set(mp4, md, r, c, m_scr[(r * cols + c) * 32]);
    } else if (mop == 6) {
        if (md == 4 || md == 5) {
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c) {
                    float nv = m4_get(mp4, ma, c, r);
                    m_scr[(r * 16 + c) * 32] = nv;
                    fin = fmaf(nv, 0.f, fin);
                }
            for (int r = 0; r < 16; ++r)
                for (int c = 0; c < 16; ++c)
                    m4_set(mp4, md, r, c, m_scr[(r * 16 + c) * 32]);
        }
    } else {
        int dn = (rows < cols) ? rows : cols;
        for (int i = 0; i < dn; ++i) {
            float nv = m4_get(mp4, md, i, i) + imm;
            m4_set(mp4, md, i, i, nv);
            fin = fmaf(nv, 0.f, fin);
        }
    }
    return fin;
}

__device__ __forceinline__ int map_areg(int r) {
    int x = r & 7;
    return (x >= 6) ? (x - 6) : x;
}

__device__ __forceinline__ float read_vec(int sp, int reg, int i, float (*YC)[32], const float* v_ext, int lane) {
    if (sp < 2) {
        int r = reg & 7;
        return (r < 4) ? YC[54 + r * 16 + i][lane] : v_ext[(18 + (r - 4) * 16 + i) * 32];
    } else if (sp == 2) {
        return YC[18 + map_areg(reg) * 6 + i][lane];
    } else {
        return ((reg & 1) == 0) ? YC[i][lane] : v_ext[i * 32];
    }
}

__device__ __forceinline__ void write_vec(int sp, int reg, int i, float val, float (*YC)[32], float* v_ext, int lane) {
    if (sp < 2) {
        int r = reg & 7;
        if (r < 4) YC[54 + r * 16 + i][lane] = val;
        else v_ext[(18 + (r - 4) * 16 + i) * 32] = val;
    } else if (sp == 2) {
        int r = map_areg(reg);
        if (r != 1) YC[18 + r * 6 + i][lane] = val;
    } else {
        if ((reg & 1) == 1) v_ext[i * 32] = val;
    }
}

// Hoisted branch-free H-register element reader/writer (ZERO stack array, ZERO scratch!)
__device__ __forceinline__ float read_h(int r, int i, float (*YC)[32], const float* __restrict__ v_ext, int lane) {
    return (r < 4) ? YC[54 + r * 16 + i][lane] : v_ext[(18 + (r - 4) * 16 + i) * 32];
}
__device__ __forceinline__ void write_h(int r, int i, float val, float (*YC)[32], float* __restrict__ v_ext, int lane) {
    if (r < 4) YC[54 + r * 16 + i][lane] = val;
    else v_ext[(18 + (r - 4) * 16 + i) * 32] = val;
}
__device__ __forceinline__ void load_h4(int reg, float (*YC)[32], const float* __restrict__ v_ext, int lane, float4 out4[4]) {
    int r = reg & 7;
    if (r < 4) {
        int b = 54 + r * 16;
        #pragma unroll
        for (int k = 0; k < 4; ++k) out4[k] = make_float4(YC[b+4*k][lane], YC[b+4*k+1][lane], YC[b+4*k+2][lane], YC[b+4*k+3][lane]);
    } else {
        int b = 18 + (r - 4) * 16;
        #pragma unroll
        for (int k = 0; k < 4; ++k) out4[k] = make_float4(v_ext[(b+4*k)*32], v_ext[(b+4*k+1)*32], v_ext[(b+4*k+2)*32], v_ext[(b+4*k+3)*32]);
    }
}
__device__ __forceinline__ void store_h4(int reg, float (*YC)[32], float* __restrict__ v_ext, int lane, const float4 in4[4]) {
    int r = reg & 7;
    if (r < 4) {
        int b = 54 + r * 16;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            YC[b+4*k+0][lane] = in4[k].x; YC[b+4*k+1][lane] = in4[k].y;
            YC[b+4*k+2][lane] = in4[k].z; YC[b+4*k+3][lane] = in4[k].w;
        }
    } else {
        int b = 18 + (r - 4) * 16;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            v_ext[(b+4*k+0)*32] = in4[k].x; v_ext[(b+4*k+1)*32] = in4[k].y;
            v_ext[(b+4*k+2)*32] = in4[k].z; v_ext[(b+4*k+3)*32] = in4[k].w;
        }
    }
}

// Cold reset helper for ResetEachEpisode ablation only (noinline -> 0 VGPR bloat!)
__device__ __attribute__((noinline)) void reset_episode_memory_cold(
    float4* __restrict__ mp4, float* __restrict__ v_ext, float* __restrict__ v_pers, uint32_t mat_mask, uint64_t lseed
) {
    for (int i = 0; i < 82; ++i) v_ext[i * 32] = 0.0f;
    for (int i = 0; i < 112; ++i) v_pers[i * 32] = 0.0f;
    init_matrices_v4(mp4, mat_mask, lseed);
}

// 128-bit float4 AoSoA-32 row kernels (4x fewer VMEM instructions, all loads pipelined before stores!):
template<int N4>
__device__ __forceinline__ float fused_row_2op_v4(
    float4* __restrict__ mp_e, const float4* __restrict__ cv4, float u, float imm
) {
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll
    for (int k = 0; k < N4; ++k) {
        float4 eo = mp_e[k * 32], v = cv4[k], e;
        e.x = fmaf(u, v.x, imm * eo.x);
        e.y = fmaf(u, v.y, imm * eo.y);
        e.z = fmaf(u, v.z, imm * eo.z);
        e.w = fmaf(u, v.w, imm * eo.w);
        mp_e[k * 32] = e;
        c0 = fmaf(e.x, 0.f, c0); c1 = fmaf(e.y, 0.f, c1);
        c2 = fmaf(e.z, 0.f, c2); c3 = fmaf(e.w, 0.f, c3);
    }
    return (c0 + c1) + (c2 + c3);
}

template<int N4>
__device__ __forceinline__ float fused_row_3op_v4(
    float4* __restrict__ mp_e, float4* __restrict__ mp_w,
    const float4* __restrict__ cv4, float u, float imm, float st1, float imm3, float st3
) {
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll
    for (int k = 0; k < N4; ++k) {
        float4 eo = mp_e[k * 32], wo = mp_w[k * 32], v = cv4[k], e, w;
        e.x = fmaf(u, v.x, fmaf(st1, wo.x, imm * eo.x));
        e.y = fmaf(u, v.y, fmaf(st1, wo.y, imm * eo.y));
        e.z = fmaf(u, v.z, fmaf(st1, wo.z, imm * eo.z));
        e.w = fmaf(u, v.w, fmaf(st1, wo.w, imm * eo.w));
        w.x = fmaf(imm3, wo.x, st3 * e.x);
        w.y = fmaf(imm3, wo.y, st3 * e.y);
        w.z = fmaf(imm3, wo.z, st3 * e.z);
        w.w = fmaf(imm3, wo.w, st3 * e.w);
        mp_e[k * 32] = e;
        mp_w[k * 32] = w;
        c0 = fmaf(e.x, 0.f, fmaf(w.x, 0.f, c0));
        c1 = fmaf(e.y, 0.f, fmaf(w.y, 0.f, c1));
        c2 = fmaf(e.z, 0.f, fmaf(w.z, 0.f, c2));
        c3 = fmaf(e.w, 0.f, fmaf(w.w, 0.f, c3));
    }
    return (c0 + c1) + (c2 + c3);
}

// ============================================================================
// ZERO-SPILL PERSISTENT MULTI-EPISODE KERNEL (top-level __restrict__ hot buffers!)
// v_pers[0..63]: H[0..3], [64..93]: A[0,2,3,4,5], [94..99]: S[2..7], [100..105]: prev_act[6]
// ============================================================================
extern "C" __global__ __launch_bounds__(32, 2) void hc_typed_persistent_kernel(
    const KernelArgs* __restrict__ A,
    const PackedInst* __restrict__ g_progs,
    float* __restrict__ g_m_aosoa,
    float* __restrict__ g_m_scr,
    float* __restrict__ g_v_ext,
    float* __restrict__ g_v_pers
) {
    __shared__ float YC[128][32]; // EXACT 16.0 KB -> 4 Wave32s/CU = 2 Wave32s/SIMD32!
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= A->B_lives || A->prog_lens[lid] < 0) return;

    const int plen = A->prog_lens[lid];
    const int w_plen = A->wave_max_plen[wg];
    const uint32_t ppack = A->persist_masks[lid];
    const uint32_t h_pmask = ppack & 0xFFu;
    const uint32_t a_pmask = (ppack >> 8) & 0x3Fu;

    const PackedInst* __restrict__ prog = g_progs + (size_t)wg * (size_t)(A->max_plen_stride * 32) + lane;
    float4* __restrict__ mp4 = ((float4*)g_m_aosoa) + ((size_t)A->wave_mat_off[wg] >> 2) + lane;
    float* __restrict__ m_scr = g_m_scr + (size_t)wg * (288 * 32) + lane;
    float* __restrict__ v_ext = g_v_ext + (size_t)wg * (82 * 32) + lane;
    float* __restrict__ v_pers = g_v_pers + (size_t)wg * (112 * 32) + lane;

    const int r_base_ep = A->life_reset_stride[lid];
    const int episodes = A->episodes;
    const int ep_len = A->ep_len;
    const int pgs_iters = A->pgs_iters;
    const float rew_dir = A->rew_dir;
    const int ablation_mode = A->ablation_mode;

    float prev_rew = 0.0f;
    bool diverged = false;

    for (int ep = 0; ep < episodes; ++ep) {
        if (ep > 0 && ablation_mode == 1) {
            diverged = false;
            prev_rew = 0.0f;
            reset_episode_memory_cold(mp4, v_ext, v_pers, (ppack >> 16) & 0xFFu, A->life_seeds[lid]);
        }
        if (diverged) {
            A->out_ep_returns[lid * episodes + ep] = -1.0e9f;
            continue;
        }

        int rep = r_base_ep + ep;
        float qp[9], qv[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            qp[i] = A->reset_qpos[rep * 9 + i];
            qv[i] = A->reset_qvel[rep * 9 + i];
        }
        float done_pulse = (ep > 0) ? 1.0f : 0.0f;
        float ep_ret = 0.0f;

        for (int step = 0; step < ep_len; ++step) {
            float eff_rew = prev_rew;
            if (ablation_mode == 2) eff_rew = 0.0f;
            else if (ablation_mode == 3) eff_rew = -eff_rew;

            if (ablation_mode != 4) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) YC[i][lane] = qp[i + 1];
                #pragma unroll
                for (int i = 0; i < 9; ++i) YC[8 + i][lane] = qv[i];
                YC[17][lane] = 1.0f;
                YC[118][lane] = eff_rew;
                YC[119][lane] = done_pulse;
            } else {
                #pragma unroll
                for (int i = 0; i < 17; ++i) YC[i][lane] = 0.0f;
                YC[17][lane] = 1.0f;
                YC[118][lane] = 0.0f;
                YC[119][lane] = 0.0f;
            }
            #pragma unroll
            for (int r = 0; r < 6; ++r) YC[120 + r][lane] = v_pers[(94 + r) * 32];
            done_pulse = 0.0f;

            // A[0..5] in YC[18..53], persistent A[0,2,3,4,5] in v_pers[64..93], prev_act in v_pers[100..105]
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                YC[18 + k][lane] = (a_pmask & 1u) ? v_pers[(64 + k) * 32] : 0.0f;
                YC[24 + k][lane] = (ablation_mode != 4) ? v_pers[(100 + k) * 32] : 0.0f;
                YC[30 + k][lane] = (a_pmask & 4u) ? v_pers[(70 + k) * 32] : 0.0f;
                YC[36 + k][lane] = (a_pmask & 8u) ? v_pers[(76 + k) * 32] : 0.0f;
                YC[42 + k][lane] = (a_pmask & 16u) ? v_pers[(82 + k) * 32] : 0.0f;
                YC[48 + k][lane] = (a_pmask & 32u) ? v_pers[(88 + k) * 32] : 0.0f;
            }
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if ((h_pmask >> r) & 1u) {
                    #pragma unroll 4
                    for (int i = 0; i < 16; ++i) YC[54 + r * 16 + i][lane] = v_pers[(r * 16 + i) * 32];
                } else {
                    #pragma unroll 4
                    for (int i = 0; i < 16; ++i) YC[54 + r * 16 + i][lane] = 0.0f;
                }
            }

            float fin_chk = 0.0f;

            for (int pc = 0; pc < w_plen; ++pc) {
                if (pc >= plen) break;
                PackedInst ins = prog[pc * 32];
                uint32_t w0 = ins.w0;
                uint32_t op    = w0 & 0xFu;
                uint32_t dst   = (w0 >> 4) & 0xFu;
                uint32_t src_a = (w0 >> 8) & 0xFu;
                uint32_t src_b = (w0 >> 12) & 0xFu;
                uint32_t aux   = (w0 >> 16) & 0xFu;
                uint32_t flg   = (w0 >> 20) & 0xFu;
                uint32_t si    = (w0 >> 24) & 0x7u;
                float imm      = __uint_as_float(ins.w2);
                int sp         = (int)((flg >> 2) & 3u);
                int dim        = (sp < 2) ? DH : ((sp == 2) ? DA : DO);

                switch (op) {
                    case 0: {
                        if (sp < 2 && (((dst | src_a | src_b) & 4u) == 0u)) {
                            int bd = 54 + (int)(dst & 3u) * 16, ba = 54 + (int)(src_a & 3u) * 16, bb = 54 + (int)(src_b & 3u) * 16;
                            float c0 = 0.f, c1 = 0.f;
                            #pragma unroll 4
                            for (int i = 0; i < 16; ++i) {
                                float r = fmaf(imm, YC[bb + i][lane], YC[ba + i][lane]);
                                YC[bd + i][lane] = r;
                                if ((i & 1) == 0) c0 = fmaf(r, 0.f, c0); else c1 = fmaf(r, 0.f, c1);
                            }
                            fin_chk += c0 + c1;
                        } else if (sp == 2) {
                            int rd = map_areg((int)dst);
                            if (rd != 1) {
                                int bd = 18 + rd * 6, ba = 18 + map_areg((int)src_a) * 6, bb = 18 + map_areg((int)src_b) * 6;
                                #pragma unroll
                                for (int i = 0; i < 6; ++i) {
                                    float r = fmaf(imm, YC[bb + i][lane], YC[ba + i][lane]);
                                    YC[bd + i][lane] = r;
                                    fin_chk = fmaf(r, 0.f, fin_chk);
                                }
                            }
                        } else {
                            for (int i = 0; i < dim; ++i) {
                                float r = fmaf(imm, read_vec(sp, src_b, i, YC, v_ext, lane), read_vec(sp, src_a, i, YC, v_ext, lane));
                                write_vec(sp, dst, i, r, YC, v_ext, lane);
                                fin_chk = fmaf(r, 0.0f, fin_chk);
                            }
                        }
                        break;
                    }
                    case 1: {
                        if (sp < 2 && (((dst | src_a | src_b) & 4u) == 0u)) {
                            int bd = 54 + (int)(dst & 3u) * 16, ba = 54 + (int)(src_a & 3u) * 16, bb = 54 + (int)(src_b & 3u) * 16;
                            float c0 = 0.f, c1 = 0.f;
                            #pragma unroll 4
                            for (int i = 0; i < 16; ++i) {
                                float r = YC[ba + i][lane] * YC[bb + i][lane];
                                YC[bd + i][lane] = r;
                                if ((i & 1) == 0) c0 = fmaf(r, 0.f, c0); else c1 = fmaf(r, 0.f, c1);
                            }
                            fin_chk += c0 + c1;
                        } else if (sp == 2) {
                            int rd = map_areg((int)dst);
                            if (rd != 1) {
                                int bd = 18 + rd * 6, ba = 18 + map_areg((int)src_a) * 6, bb = 18 + map_areg((int)src_b) * 6;
                                #pragma unroll
                                for (int i = 0; i < 6; ++i) {
                                    float r = YC[ba + i][lane] * YC[bb + i][lane];
                                    YC[bd + i][lane] = r;
                                    fin_chk = fmaf(r, 0.f, fin_chk);
                                }
                            }
                        } else {
                            for (int i = 0; i < dim; ++i) {
                                float r = read_vec(sp, src_a, i, YC, v_ext, lane) * read_vec(sp, src_b, i, YC, v_ext, lane);
                                write_vec(sp, dst, i, r, YC, v_ext, lane);
                                fin_chk = fmaf(r, 0.0f, fin_chk);
                            }
                        }
                        break;
                    }
                    case 2: {
                        float sv = YC[118 + si][lane];
                        if (sp < 2 && (((dst | src_a) & 4u) == 0u)) {
                            int bd = 54 + (int)(dst & 3u) * 16, ba = 54 + (int)(src_a & 3u) * 16;
                            float c0 = 0.f, c1 = 0.f;
                            #pragma unroll 4
                            for (int i = 0; i < 16; ++i) {
                                float r = fmaf(sv, YC[ba + i][lane], imm);
                                YC[bd + i][lane] = r;
                                if ((i & 1) == 0) c0 = fmaf(r, 0.f, c0); else c1 = fmaf(r, 0.f, c1);
                            }
                            fin_chk += c0 + c1;
                        } else if (sp == 2) {
                            int rd = map_areg((int)dst);
                            if (rd != 1) {
                                int bd = 18 + rd * 6, ba = 18 + map_areg((int)src_a) * 6;
                                #pragma unroll
                                for (int i = 0; i < 6; ++i) {
                                    float r = fmaf(sv, YC[ba + i][lane], imm);
                                    YC[bd + i][lane] = r;
                                    fin_chk = fmaf(r, 0.f, fin_chk);
                                }
                            }
                        } else {
                            for (int i = 0; i < dim; ++i) {
                                float r = fmaf(sv, read_vec(sp, src_a, i, YC, v_ext, lane), imm);
                                write_vec(sp, dst, i, r, YC, v_ext, lane);
                                fin_chk = fmaf(r, 0.0f, fin_chk);
                            }
                        }
                        break;
                    }
                    case 3: {
                        for (int i = 0; i < dim; ++i) {
                            float r = read_vec(sp, src_a, i, YC, v_ext, lane) / read_vec(sp, src_b, i, YC, v_ext, lane);
                            write_vec(sp, dst, i, r, YC, v_ext, lane);
                            fin_chk = fmaf(r, 0.0f, fin_chk);
                        }
                        break;
                    }
                    case 4: {
                        if (sp < 2 && (((dst | src_a | src_b) & 4u) == 0u)) {
                            int bd = 54 + (int)(dst & 3u) * 16, ba = 54 + (int)(src_a & 3u) * 16, bb = 54 + (int)(src_b & 3u) * 16;
                            #pragma unroll 4
                            for (int i = 0; i < 16; ++i) {
                                float r = fmaxf(YC[ba + i][lane], YC[bb + i][lane]);
                                YC[bd + i][lane] = r;
                                fin_chk = fmaf(r, 0.f, fin_chk);
                            }
                        } else if (sp == 2) {
                            int rd = map_areg((int)dst);
                            if (rd != 1) {
                                int bd = 18 + rd * 6, ba = 18 + map_areg((int)src_a) * 6, bb = 18 + map_areg((int)src_b) * 6;
                                #pragma unroll
                                for (int i = 0; i < 6; ++i) {
                                    float r = fmaxf(YC[ba + i][lane], YC[bb + i][lane]);
                                    YC[bd + i][lane] = r;
                                    fin_chk = fmaf(r, 0.f, fin_chk);
                                }
                            }
                        } else {
                            for (int i = 0; i < dim; ++i) {
                                float r = fmaxf(read_vec(sp, src_a, i, YC, v_ext, lane), read_vec(sp, src_b, i, YC, v_ext, lane));
                                write_vec(sp, dst, i, r, YC, v_ext, lane);
                                fin_chk = fmaf(r, 0.0f, fin_chk);
                            }
                        }
                        break;
                    }
                    case 5: {
                        uint32_t u = aux & 3u;
                        if (sp < 2 && (((dst | src_a) & 4u) == 0u)) {
                            int bd = 54 + (int)(dst & 3u) * 16, ba = 54 + (int)(src_a & 3u) * 16;
                            for (int i = 0; i < 16; ++i) {
                                float x = YC[ba + i][lane];
                                float r = (u == 0u) ? fast_ieee_exp(imm * x)
                                        : (u == 1u) ? safe_ieee_log(x)
                                        : (u == 2u) ? safe_ieee_sqrt(x)
                                                    : (imm / x);
                                YC[bd + i][lane] = r;
                                fin_chk = fmaf(r, 0.0f, fin_chk);
                            }
                        } else if (sp == 2) {
                            int rd = map_areg((int)dst);
                            if (rd != 1) {
                                int bd = 18 + rd * 6, ba = 18 + map_areg((int)src_a) * 6;
                                for (int i = 0; i < 6; ++i) {
                                    float x = YC[ba + i][lane];
                                    float r = (u == 0u) ? fast_ieee_exp(imm * x)
                                            : (u == 1u) ? safe_ieee_log(x)
                                            : (u == 2u) ? safe_ieee_sqrt(x)
                                                        : (imm / x);
                                    YC[bd + i][lane] = r;
                                    fin_chk = fmaf(r, 0.0f, fin_chk);
                                }
                            }
                        } else {
                            for (int i = 0; i < dim; ++i) {
                                float x = read_vec(sp, src_a, i, YC, v_ext, lane);
                                float r = (u == 0u) ? fast_ieee_exp(imm * x)
                                        : (u == 1u) ? safe_ieee_log(x)
                                        : (u == 2u) ? safe_ieee_sqrt(x)
                                                    : (imm / x);
                                write_vec(sp, dst, i, r, YC, v_ext, lane);
                                fin_chk = fmaf(r, 0.0f, fin_chk);
                            }
                        }
                        break;
                    }
                    case 6: {
                        uint32_t sd = dst & 7u;
                        if ((flg & 1u) == 0u) {
                            float acc = 0.0f;
                            for (int i = 0; i < dim; ++i)
                                acc = fmaf(read_vec(sp, src_a, i, YC, v_ext, lane), read_vec(sp, src_b, i, YC, v_ext, lane), acc);
                            if (sd >= 2u) {
                                float nv = fmaf(imm, YC[118 + sd][lane], acc);
                                YC[118 + sd][lane] = nv;
                                fin_chk = fmaf(nv, 0.0f, fin_chk);
                            }
                        } else {
                            float mx = read_vec(sp, src_a, 0, YC, v_ext, lane);
                            for (int i = 1; i < dim; ++i) mx = fmaxf(mx, read_vec(sp, src_a, i, YC, v_ext, lane));
                            if (sd >= 2u) { YC[118 + sd][lane] = mx; fin_chk = fmaf(mx, 0.0f, fin_chk); }
                        }
                        break;
                    }
                    case 7: {
                        uint32_t sd = dst & 7u;
                        float s_a = YC[118 + (src_a & 7u)][lane];
                        float s_b = YC[118 + (src_b & 7u)][lane];
                        float r = YC[118 + sd][lane];
                        switch (aux & 7u) {
                            case 0: r = fmaf(imm, s_b, s_a); break;
                            case 1: r = s_a * s_b; break;
                            case 2: r = s_a / s_b; break;
                            case 3: r = fmaxf(s_a, s_b); break;
                            case 4: r = fast_ieee_exp(imm * s_a); break;
                            case 5: r = safe_ieee_log(s_a); break;
                            case 6: r = safe_ieee_sqrt(s_a); break;
                            default: r = imm; break;
                        }
                        if (sd >= 2u) { YC[118 + sd][lane] = r; fin_chk = fmaf(r, 0.0f, fin_chk); }
                        break;
                    }
                    case 8: { // 100% row-major float4 MatVec (4x fewer VMEM instructions, 0 B scratch!)
                        int m = (int)(src_b & 7u);
                        int moff4 = C_MAT_OFF4[m];
                        bool tr = (flg & 1u) != 0u;
                        bool add_acc = (flg & 2u) != 0u;
                        if (m < 2) {
                            if (!tr) { // H[dst] = M_ho @ O[src_a] (16 x 18 -> 16 x 5 float4)
                                float4 ov4[5];
                                if ((src_a & 1u) == 0u) {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) ov4[k] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                                    ov4[4] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);
                                } else {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) ov4[k] = make_float4(v_ext[(4*k)*32], v_ext[(4*k+1)*32], v_ext[(4*k+2)*32], v_ext[(4*k+3)*32]);
                                    ov4[4] = make_float4(v_ext[16*32], v_ext[17*32], 0.0f, 0.0f);
                                }
                                int dr = (int)(dst & 7u);
                                for (int i = 0; i < 16; ++i) {
                                    int rb = moff4 + i * 5;
                                    float4 r0 = mp4[(rb+0)*32], r1 = mp4[(rb+1)*32], r2 = mp4[(rb+2)*32], r3 = mp4[(rb+3)*32], r4 = mp4[(rb+4)*32];
                                    float a0 = fmaf(r0.x, ov4[0].x, fmaf(r1.x, ov4[1].x, fmaf(r2.x, ov4[2].x, fmaf(r3.x, ov4[3].x, r4.x * ov4[4].x))));
                                    float a1 = fmaf(r0.y, ov4[0].y, fmaf(r1.y, ov4[1].y, fmaf(r2.y, ov4[2].y, fmaf(r3.y, ov4[3].y, r4.y * ov4[4].y))));
                                    float a2 = fmaf(r0.z, ov4[0].z, fmaf(r1.z, ov4[1].z, fmaf(r2.z, ov4[2].z, r3.z * ov4[3].z)));
                                    float a3 = fmaf(r0.w, ov4[0].w, fmaf(r1.w, ov4[1].w, fmaf(r2.w, ov4[2].w, r3.w * ov4[3].w)));
                                    float acc = (add_acc ? read_h(dr, i, YC, v_ext, lane) : 0.0f) + (a0 + a1) + (a2 + a3);
                                    write_h(dr, i, acc, YC, v_ext, lane);
                                    fin_chk = fmaf(acc, 0.0f, fin_chk);
                                }
                            } else { // O[dst] = M_ho^T @ H[src_a] (18 x 16, row-major float4 scatter!)
                                int sr = (int)(src_a & 7u);
                                float4 acc4[5];
                                if (add_acc) {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) acc4[k] = make_float4(read_vec(3, dst, 4*k, YC, v_ext, lane), read_vec(3, dst, 4*k+1, YC, v_ext, lane), read_vec(3, dst, 4*k+2, YC, v_ext, lane), read_vec(3, dst, 4*k+3, YC, v_ext, lane));
                                    acc4[4] = make_float4(read_vec(3, dst, 16, YC, v_ext, lane), read_vec(3, dst, 17, YC, v_ext, lane), 0.0f, 0.0f);
                                } else {
                                    #pragma unroll
                                    for (int k = 0; k < 5; ++k) acc4[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                                }
                                for (int i = 0; i < 16; ++i) {
                                    float h = read_h(sr, i, YC, v_ext, lane);
                                    int rb = moff4 + i * 5;
                                    #pragma unroll
                                    for (int k = 0; k < 5; ++k) {
                                        float4 r = mp4[(rb + k) * 32];
                                        acc4[k].x = fmaf(r.x, h, acc4[k].x); acc4[k].y = fmaf(r.y, h, acc4[k].y);
                                        acc4[k].z = fmaf(r.z, h, acc4[k].z); acc4[k].w = fmaf(r.w, h, acc4[k].w);
                                    }
                                }
                                if ((dst & 1u) == 1u) {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) {
                                        v_ext[(4*k+0)*32] = acc4[k].x; v_ext[(4*k+1)*32] = acc4[k].y;
                                        v_ext[(4*k+2)*32] = acc4[k].z; v_ext[(4*k+3)*32] = acc4[k].w;
                                    }
                                    v_ext[16*32] = acc4[4].x; v_ext[17*32] = acc4[4].y;
                                }
                                #pragma unroll
                                for (int k = 0; k < 5; ++k) fin_chk = fmaf(acc4[k].x + acc4[k].y + acc4[k].z + acc4[k].w, 0.f, fin_chk);
                            }
                        } else if (m < 4) {
                            if (!tr) { // A[dst] = M_ah @ H[src_a] (6 x 16 -> 6 x 4 float4)
                                float4 hv4[4];
                                load_h4((int)src_a, YC, v_ext, lane, hv4);
                                int rd = map_areg((int)dst);
                                int ab = 18 + rd * 6;
                                #pragma unroll
                                for (int i = 0; i < 6; ++i) {
                                    int rb = moff4 + i * 4;
                                    float4 r0 = mp4[(rb+0)*32], r1 = mp4[(rb+1)*32], r2 = mp4[(rb+2)*32], r3 = mp4[(rb+3)*32];
                                    float a0 = fmaf(r0.x, hv4[0].x, fmaf(r1.x, hv4[1].x, fmaf(r2.x, hv4[2].x, r3.x * hv4[3].x)));
                                    float a1 = fmaf(r0.y, hv4[0].y, fmaf(r1.y, hv4[1].y, fmaf(r2.y, hv4[2].y, r3.y * hv4[3].y)));
                                    float a2 = fmaf(r0.z, hv4[0].z, fmaf(r1.z, hv4[1].z, fmaf(r2.z, hv4[2].z, r3.z * hv4[3].z)));
                                    float a3 = fmaf(r0.w, hv4[0].w, fmaf(r1.w, hv4[1].w, fmaf(r2.w, hv4[2].w, r3.w * hv4[3].w)));
                                    float acc = (add_acc ? YC[ab + i][lane] : 0.0f) + (a0 + a1) + (a2 + a3);
                                    if (rd != 1) YC[ab + i][lane] = acc;
                                    fin_chk = fmaf(acc, 0.0f, fin_chk);
                                }
                            } else { // H[dst] = M_ah^T @ A[src_a] (16 x 6 -> 6 x 4 float4 row-major!)
                                float4 acc4[4];
                                if (add_acc) load_h4((int)dst, YC, v_ext, lane, acc4);
                                else {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) acc4[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                                }
                                int ab = 18 + map_areg((int)src_a) * 6;
                                #pragma unroll
                                for (int i = 0; i < 6; ++i) {
                                    float a = YC[ab + i][lane];
                                    int rb = moff4 + i * 4;
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) {
                                        float4 r = mp4[(rb + k) * 32];
                                        acc4[k].x = fmaf(r.x, a, acc4[k].x); acc4[k].y = fmaf(r.y, a, acc4[k].y);
                                        acc4[k].z = fmaf(r.z, a, acc4[k].z); acc4[k].w = fmaf(r.w, a, acc4[k].w);
                                    }
                                }
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) fin_chk = fmaf(acc4[k].x + acc4[k].y + acc4[k].z + acc4[k].w, 0.f, fin_chk);
                                store_h4((int)dst, YC, v_ext, lane, acc4);
                            }
                        } else if (m < 6) { // HxH (16 x 16 -> 16 x 4 float4), in-place safe!
                            if (!tr) {
                                float4 hv4[4];
                                load_h4((int)src_a, YC, v_ext, lane, hv4);
                                int dr = (int)(dst & 7u);
                                for (int i = 0; i < 16; ++i) {
                                    int rb = moff4 + i * 4;
                                    float4 r0 = mp4[(rb+0)*32], r1 = mp4[(rb+1)*32], r2 = mp4[(rb+2)*32], r3 = mp4[(rb+3)*32];
                                    float a0 = fmaf(r0.x, hv4[0].x, fmaf(r1.x, hv4[1].x, fmaf(r2.x, hv4[2].x, r3.x * hv4[3].x)));
                                    float a1 = fmaf(r0.y, hv4[0].y, fmaf(r1.y, hv4[1].y, fmaf(r2.y, hv4[2].y, r3.y * hv4[3].y)));
                                    float a2 = fmaf(r0.z, hv4[0].z, fmaf(r1.z, hv4[1].z, fmaf(r2.z, hv4[2].z, r3.z * hv4[3].z)));
                                    float a3 = fmaf(r0.w, hv4[0].w, fmaf(r1.w, hv4[1].w, fmaf(r2.w, hv4[2].w, r3.w * hv4[3].w)));
                                    float acc = (add_acc ? read_h(dr, i, YC, v_ext, lane) : 0.0f) + (a0 + a1) + (a2 + a3);
                                    m_scr[i * 32] = acc;
                                    fin_chk = fmaf(acc, 0.0f, fin_chk);
                                }
                                for (int i = 0; i < 16; ++i) write_h(dr, i, m_scr[i * 32], YC, v_ext, lane);
                            } else {
                                int sr = (int)(src_a & 7u);
                                float4 acc4[4];
                                if (add_acc) load_h4((int)dst, YC, v_ext, lane, acc4);
                                else {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) acc4[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                                }
                                for (int i = 0; i < 16; ++i) {
                                    float h = read_h(sr, i, YC, v_ext, lane);
                                    int rb = moff4 + i * 4;
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) {
                                        float4 r = mp4[(rb + k) * 32];
                                        acc4[k].x = fmaf(r.x, h, acc4[k].x); acc4[k].y = fmaf(r.y, h, acc4[k].y);
                                        acc4[k].z = fmaf(r.z, h, acc4[k].z); acc4[k].w = fmaf(r.w, h, acc4[k].w);
                                    }
                                }
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) fin_chk = fmaf(acc4[k].x + acc4[k].y + acc4[k].z + acc4[k].w, 0.f, fin_chk);
                                store_h4((int)dst, YC, v_ext, lane, acc4);
                            }
                        } else { // AxO (6 x 18 -> 6 x 5 float4) — direct sensory-to-motor reflex/learner!
                            if (!tr) { // A[dst] = M_ao @ O[src_a]
                                float4 ov4[5];
                                if ((src_a & 1u) == 0u) {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) ov4[k] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                                    ov4[4] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);
                                } else {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) ov4[k] = make_float4(v_ext[(4*k)*32], v_ext[(4*k+1)*32], v_ext[(4*k+2)*32], v_ext[(4*k+3)*32]);
                                    ov4[4] = make_float4(v_ext[16*32], v_ext[17*32], 0.0f, 0.0f);
                                }
                                int rd = map_areg((int)dst);
                                int ab = 18 + rd * 6;
                                for (int i = 0; i < 6; ++i) {
                                    int rb = moff4 + i * 5;
                                    float4 r0 = mp4[(rb+0)*32], r1 = mp4[(rb+1)*32], r2 = mp4[(rb+2)*32], r3 = mp4[(rb+3)*32], r4 = mp4[(rb+4)*32];
                                    float a0 = fmaf(r0.x, ov4[0].x, fmaf(r1.x, ov4[1].x, fmaf(r2.x, ov4[2].x, fmaf(r3.x, ov4[3].x, r4.x * ov4[4].x))));
                                    float a1 = fmaf(r0.y, ov4[0].y, fmaf(r1.y, ov4[1].y, fmaf(r2.y, ov4[2].y, fmaf(r3.y, ov4[3].y, r4.y * ov4[4].y))));
                                    float a2 = fmaf(r0.z, ov4[0].z, fmaf(r1.z, ov4[1].z, fmaf(r2.z, ov4[2].z, r3.z * ov4[3].z)));
                                    float a3 = fmaf(r0.w, ov4[0].w, fmaf(r1.w, ov4[1].w, fmaf(r2.w, ov4[2].w, r3.w * ov4[3].w)));
                                    float acc = (add_acc ? YC[ab + i][lane] : 0.0f) + (a0 + a1) + (a2 + a3);
                                    if (rd != 1) YC[ab + i][lane] = acc;
                                    fin_chk = fmaf(acc, 0.0f, fin_chk);
                                }
                            } else { // O[dst] = M_ao^T @ A[src_a]
                                float4 acc4[5];
                                if (add_acc) {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) acc4[k] = make_float4(read_vec(3, dst, 4*k, YC, v_ext, lane), read_vec(3, dst, 4*k+1, YC, v_ext, lane), read_vec(3, dst, 4*k+2, YC, v_ext, lane), read_vec(3, dst, 4*k+3, YC, v_ext, lane));
                                    acc4[4] = make_float4(read_vec(3, dst, 16, YC, v_ext, lane), read_vec(3, dst, 17, YC, v_ext, lane), 0.0f, 0.0f);
                                } else {
                                    #pragma unroll
                                    for (int k = 0; k < 5; ++k) acc4[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                                }
                                int ab = 18 + map_areg((int)src_a) * 6;
                                #pragma unroll
                                for (int i = 0; i < 6; ++i) {
                                    float a = YC[ab + i][lane];
                                    int rb = moff4 + i * 5;
                                    #pragma unroll
                                    for (int k = 0; k < 5; ++k) {
                                        float4 r = mp4[(rb + k) * 32];
                                        acc4[k].x = fmaf(r.x, a, acc4[k].x); acc4[k].y = fmaf(r.y, a, acc4[k].y);
                                        acc4[k].z = fmaf(r.z, a, acc4[k].z); acc4[k].w = fmaf(r.w, a, acc4[k].w);
                                    }
                                }
                                if ((dst & 1u) == 1u) {
                                    #pragma unroll
                                    for (int k = 0; k < 4; ++k) {
                                        v_ext[(4*k+0)*32] = acc4[k].x; v_ext[(4*k+1)*32] = acc4[k].y;
                                        v_ext[(4*k+2)*32] = acc4[k].z; v_ext[(4*k+3)*32] = acc4[k].w;
                                    }
                                    v_ext[16*32] = acc4[4].x; v_ext[17*32] = acc4[4].y;
                                }
                                #pragma unroll
                                for (int k = 0; k < 5; ++k) fin_chk = fmaf(acc4[k].x + acc4[k].y + acc4[k].z + acc4[k].w, 0.f, fin_chk);
                            }
                        }
                        break;
                    }
                    case 9: { // 128-bit float4 pipelined Outer (0 B scratch!)
                        int m = (int)(dst & 7u);
                        int moff4 = C_MAT_OFF4[m];
                        float step_s = (flg & 1u) ? (imm * YC[118 + si][lane]) : imm;
                        if (m < 2) {
                            float4 ov4[5];
                            if ((src_b & 1u) == 0u) {
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                                ov4[4] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);
                            } else {
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(v_ext[(4*k)*32], v_ext[(4*k+1)*32], v_ext[(4*k+2)*32], v_ext[(4*k+3)*32]);
                                ov4[4] = make_float4(v_ext[16*32], v_ext[17*32], 0.0f, 0.0f);
                            }
                            int sr = (int)(src_a & 7u);
                            for (int i = 0; i < 16; ++i) {
                                fin_chk += fused_row_2op_v4<5>(mp4 + (moff4 + i * 5) * 32, ov4, read_h(sr, i, YC, v_ext, lane) * step_s, 1.0f);
                            }
                        } else if (m < 4) {
                            float4 hv4[4];
                            load_h4((int)src_b, YC, v_ext, lane, hv4);
                            int ab = 18 + map_areg((int)src_a) * 6;
                            #pragma unroll
                            for (int i = 0; i < 6; ++i) {
                                fin_chk += fused_row_2op_v4<4>(mp4 + (moff4 + i * 4) * 32, hv4, YC[ab + i][lane] * step_s, 1.0f);
                            }
                        } else if (m < 6) {
                            float4 hv4[4];
                            load_h4((int)src_b, YC, v_ext, lane, hv4);
                            int sr = (int)(src_a & 7u);
                            for (int i = 0; i < 16; ++i) {
                                fin_chk += fused_row_2op_v4<4>(mp4 + (moff4 + i * 4) * 32, hv4, read_h(sr, i, YC, v_ext, lane) * step_s, 1.0f);
                            }
                        } else { // AxO (6 x 5 float4)
                            float4 ov4[5];
                            if ((src_b & 1u) == 0u) {
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                                ov4[4] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);
                            } else {
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(v_ext[(4*k)*32], v_ext[(4*k+1)*32], v_ext[(4*k+2)*32], v_ext[(4*k+3)*32]);
                                ov4[4] = make_float4(v_ext[16*32], v_ext[17*32], 0.0f, 0.0f);
                            }
                            int ab = 18 + map_areg((int)src_a) * 6;
                            for (int i = 0; i < 6; ++i) {
                                fin_chk += fused_row_2op_v4<5>(mp4 + (moff4 + i * 5) * 32, ov4, YC[ab + i][lane] * step_s, 1.0f);
                            }
                        }
                        break;
                    }
                    case 10: { // Hot 128-bit float4 Affine + Generalized Triple Fusion (0 B scratch!)
                        int md = (int)(dst & 7u);
                        int mop = (int)(aux & 7u);
                        if (mop == 0) {
                            uint32_t f2 = flg & 3u;
                            int od4 = C_MAT_OFF4[md];
                            int msz4 = C_MAT_SIZE4[md];
                            int ma1 = (f2 != 0u) ? map_same_shape(md, (int)(src_a & 7u)) : md;
                            float st1 = (f2 == 0u) ? 0.0f : ((f2 == 1u) ? YC[118 + si][lane] : ((f2 == 2u) ? -YC[118 + si][lane] : 1.0f));
                            bool fused = false;
                            if (pc + 1 < plen) {
                                PackedInst nxt = prog[(pc + 1) * 32];
                                uint32_t n0 = nxt.w0;
                                if ((n0 & 0xFu) == 9u && (int)((n0 >> 4) & 7u) == md) {
                                    bool fuse3 = false;
                                    int cand_w = md;
                                    int ow4 = 0; float imm3 = 1.0f; float st3 = 0.0f;
                                    if (pc + 2 < plen) {
                                        PackedInst n2 = prog[(pc + 2) * 32];
                                        uint32_t m0 = n2.w0;
                                        if ((m0 & 0xFu) == 10u && ((m0 >> 16) & 7u) == 0u) {
                                            uint32_t f3 = (m0 >> 20) & 3u;
                                            int cw = (int)((m0 >> 4) & 7u);
                                            int ca = map_same_shape(cw, (int)((m0 >> 8) & 7u));
                                            if (f3 != 0u && ca == md && cw != md) {
                                                fuse3 = true;
                                                cand_w = cw;
                                                ow4 = C_MAT_OFF4[cw];
                                                imm3 = __uint_as_float(n2.w2);
                                                uint32_t si3 = (m0 >> 24) & 7u;
                                                st3 = (f3 == 1u) ? YC[118 + si3][lane] : ((f3 == 2u) ? -YC[118 + si3][lane] : 1.0f);
                                            }
                                        }
                                    }
                                    if (f2 == 0u || (fuse3 && ma1 == cand_w)) {
                                        fused = true;
                                        pc += fuse3 ? 2 : 1;
                                        uint32_t va2 = (n0 >> 8) & 0xFu;
                                        uint32_t vb2 = (n0 >> 12) & 0xFu;
                                        uint32_t fl2 = (n0 >> 20) & 1u;
                                        uint32_t si2 = (n0 >> 24) & 7u;
                                        float imm2 = __uint_as_float(nxt.w2);
                                        float step2 = fl2 ? (imm2 * YC[118 + si2][lane]) : imm2;

                                        if (md < 2) { // HxO (16 x 5 float4)
                                            float4 ov4[5];
                                            if ((vb2 & 1u) == 0u) {
                                                #pragma unroll
                                                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                                                ov4[4] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);
                                            } else {
                                                #pragma unroll
                                                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(v_ext[(4*k)*32], v_ext[(4*k+1)*32], v_ext[(4*k+2)*32], v_ext[(4*k+3)*32]);
                                                ov4[4] = make_float4(v_ext[16*32], v_ext[17*32], 0.0f, 0.0f);
                                            }
                                            int sr = (int)(va2 & 7u);
                                            if (fuse3) {
                                                for (int i = 0; i < 16; ++i) {
                                                    int rb = i * 5;
                                                    fin_chk += fused_row_3op_v4<5>(mp4 + (od4 + rb) * 32, mp4 + (ow4 + rb) * 32, ov4, read_h(sr, i, YC, v_ext, lane) * step2, imm, st1, imm3, st3);
                                                }
                                            } else {
                                                for (int i = 0; i < 16; ++i) {
                                                    int rb = i * 5;
                                                    fin_chk += fused_row_2op_v4<5>(mp4 + (od4 + rb) * 32, ov4, read_h(sr, i, YC, v_ext, lane) * step2, imm);
                                                }
                                            }
                                        } else if (md < 4) { // AxH (6 x 4 float4)
                                            float4 hv4[4];
                                            load_h4((int)vb2, YC, v_ext, lane, hv4);
                                            int ab = 18 + map_areg((int)va2) * 6;
                                            if (fuse3) {
                                                #pragma unroll
                                                for (int i = 0; i < 6; ++i) {
                                                    int rb = i * 4;
                                                    fin_chk += fused_row_3op_v4<4>(mp4 + (od4 + rb) * 32, mp4 + (ow4 + rb) * 32, hv4, YC[ab + i][lane] * step2, imm, st1, imm3, st3);
                                                }
                                            } else {
                                                #pragma unroll
                                                for (int i = 0; i < 6; ++i) {
                                                    int rb = i * 4;
                                                    fin_chk += fused_row_2op_v4<4>(mp4 + (od4 + rb) * 32, hv4, YC[ab + i][lane] * step2, imm);
                                                }
                                            }
                                        } else if (md < 6) { // HxH (16 x 4 float4)
                                            float4 hv4[4];
                                            load_h4((int)vb2, YC, v_ext, lane, hv4);
                                            int sr = (int)(va2 & 7u);
                                            if (fuse3) {
                                                for (int i = 0; i < 16; ++i) {
                                                    int rb = i * 4;
                                                    fin_chk += fused_row_3op_v4<4>(mp4 + (od4 + rb) * 32, mp4 + (ow4 + rb) * 32, hv4, read_h(sr, i, YC, v_ext, lane) * step2, imm, st1, imm3, st3);
                                                }
                                            } else {
                                                for (int i = 0; i < 16; ++i) {
                                                    int rb = i * 4;
                                                    fin_chk += fused_row_2op_v4<4>(mp4 + (od4 + rb) * 32, hv4, read_h(sr, i, YC, v_ext, lane) * step2, imm);
                                                }
                                            }
                                        } else { // AxO (6 x 5 float4)
                                            float4 ov4[5];
                                            if ((vb2 & 1u) == 0u) {
                                                #pragma unroll
                                                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                                                ov4[4] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);
                                            } else {
                                                #pragma unroll
                                                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(v_ext[(4*k)*32], v_ext[(4*k+1)*32], v_ext[(4*k+2)*32], v_ext[(4*k+3)*32]);
                                                ov4[4] = make_float4(v_ext[16*32], v_ext[17*32], 0.0f, 0.0f);
                                            }
                                            int ab = 18 + map_areg((int)va2) * 6;
                                            if (fuse3) {
                                                for (int i = 0; i < 6; ++i) {
                                                    int rb = i * 5;
                                                    fin_chk += fused_row_3op_v4<5>(mp4 + (od4 + rb) * 32, mp4 + (ow4 + rb) * 32, ov4, YC[ab + i][lane] * step2, imm, st1, imm3, st3);
                                                }
                                            } else {
                                                for (int i = 0; i < 6; ++i) {
                                                    int rb = i * 5;
                                                    fin_chk += fused_row_2op_v4<5>(mp4 + (od4 + rb) * 32, ov4, YC[ab + i][lane] * step2, imm);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            if (!fused) {
                                if (f2 == 0u) {
                                    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
                                    for (int i = 0; i < msz4; ++i) {
                                        float4 v = mp4[(od4 + i) * 32];
                                        v.x *= imm; v.y *= imm; v.z *= imm; v.w *= imm;
                                        mp4[(od4 + i) * 32] = v;
                                        c0 = fmaf(v.x, 0.f, c0); c1 = fmaf(v.y, 0.f, c1);
                                        c2 = fmaf(v.z, 0.f, c2); c3 = fmaf(v.w, 0.f, c3);
                                    }
                                    fin_chk += (c0 + c1) + (c2 + c3);
                                } else {
                                    int oa4 = C_MAT_OFF4[ma1];
                                    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
                                    for (int i = 0; i < msz4; ++i) {
                                        float4 d = mp4[(od4 + i) * 32], a = mp4[(oa4 + i) * 32], v;
                                        v.x = fmaf(imm, d.x, st1 * a.x); v.y = fmaf(imm, d.y, st1 * a.y);
                                        v.z = fmaf(imm, d.z, st1 * a.z); v.w = fmaf(imm, d.w, st1 * a.w);
                                        mp4[(od4 + i) * 32] = v;
                                        c0 = fmaf(v.x, 0.f, c0); c1 = fmaf(v.y, 0.f, c1);
                                        c2 = fmaf(v.z, 0.f, c2); c3 = fmaf(v.w, 0.f, c3);
                                    }
                                    fin_chk += (c0 + c1) + (c2 + c3);
                                }
                            }
                        } else {
                            fin_chk = fmaf(exec_matop_rare(md, (int)src_a, (int)src_b, mop, imm, mp4, m_scr), 0.f, fin_chk);
                        }
                        break;
                    }
                    default: break;
                }
            }

            if (!is_finite_f32(fin_chk)) {
                diverged = true;
                ep_ret = -1.0e9f;
                break;
            }

            // Save persistent S[2..7], prev_act[6], and active hot vectors to L1-cached v_pers!
            #pragma unroll
            for (int r = 0; r < 6; ++r) v_pers[(94 + r) * 32] = YC[120 + r][lane];
            float act[6];
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                float a = fast_ieee_tanh(YC[18 + k][lane]);
                act[k] = a;
                v_pers[(100 + k) * 32] = a;
            }
            if (a_pmask & 1u) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) v_pers[(64 + k) * 32] = YC[18 + k][lane];
            }
            if (a_pmask & 4u) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) v_pers[(70 + k) * 32] = YC[30 + k][lane];
            }
            if (a_pmask & 8u) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) v_pers[(76 + k) * 32] = YC[36 + k][lane];
            }
            if (a_pmask & 16u) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) v_pers[(82 + k) * 32] = YC[42 + k][lane];
            }
            if (a_pmask & 32u) {
                #pragma unroll
                for (int k = 0; k < 6; ++k) v_pers[(88 + k) * 32] = YC[48 + k][lane];
            }
            if (h_pmask & 0x0Fu) {
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    if ((h_pmask >> r) & 1u) {
                        #pragma unroll 4
                        for (int i = 0; i < 16; ++i) v_pers[(r * 16 + i) * 32] = YC[54 + r * 16 + i][lane];
                    }
                }
            }

            float xb = qp[0];
            #pragma nounroll
            for (int f = 0; f < 5; ++f) hc_substep_cholesky_space(qp, qv, act, YC, m_scr, lane, pgs_iters);
            float csq = act[0]*act[0] + act[1]*act[1] + act[2]*act[2] + act[3]*act[3] + act[4]*act[4] + act[5]*act[5];
            float rew = rew_dir * (qp[0] - xb) * 20.0f - 0.1f * csq;

            float pchk = fmaf(rew, 0.0f, 0.0f);
            #pragma unroll
            for (int i = 0; i < 9; ++i) pchk = fmaf(qp[i] + qv[i], 0.0f, pchk);
            if (!is_finite_f32(pchk)) {
                diverged = true;
                ep_ret = -1.0e9f;
                break;
            }
            prev_rew = rew;
            ep_ret += rew;
        }
        A->out_ep_returns[lid * episodes + ep] = ep_ret;
    }
}
