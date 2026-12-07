// Bare-metal AMD RDNA 4 (gfx1201) Zero-Divergence Continuous Basis-Free SoftCircuit v2 +
// Exact MuJoCo HalfCheetah-v4 Persistent Megakernel!
//   - 100% 128-bit float4 AoSoA-32 for ALL matrices (mp4), parameters (th4), and persistent state (st4)!
//   - 2-row software-pipelined MLP in Stage 4 plasticity + fused 1-pass W_hh in Stage 1.
//   - 0% SIMT opcode divergence, 0 VGPR spills, 0 B scratch.
//   - Log-timescale synaptic retention gw = 1 - 0.05 * sigmoid(b7 - 4) (20 steps .. 60,000 steps!).
//   - Standard RL output-head init W_ah ~ N(0, 0.025) (zero Ep1 sabotage, keeps W_ho alive!).
//   - Dimensionless O(1) plasticity scales + scalar-modulated exploration annealing tanh(s[3])*a1.

typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#define DO 18
#define DH 16
#define DA 6
#define N_PARAMS 256
#define N_PARAMS4 64

// float4 offsets for 8 matrices: W_ho(80), E_ho(80), W_ah(24), E_ah(24), W_hh(64), E_hh(64), W_ao(30), E_ao(30) = 396 float4s
#define OFF4_WHO 0
#define OFF4_EHO 80
#define OFF4_WAH 160
#define OFF4_EAH 184
#define OFF4_WHH 208
#define OFF4_EHH 272
#define OFF4_WAO 336
#define OFF4_EAO 366
#define MAT_TOTAL4 396

// state_aosoa float4 layout (56 float4s = 224 floats per lane):
//   st4[0..4]   : o_prev[18] (padded to 20)
//   st4[5..8]   : h0[16]
//   st4[9..12]  : h1[16]
//   st4[13..16] : h2[16]
//   st4[17..20] : h3[16]
//   st4[21..26] : a_prev[6], a0[6], a1[6], a2[6] (24 floats = 6 float4s)
//   st4[27..28] : s[0..5] (6 floats padded to 8 = 2 float4s)
//   st4[29..31] : spare
//   float p_scr[96] starts at float offset 128*32 (= st4[32..55])!
#define STATE_STRIDE4 56
#define STATE_STRIDE 224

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

struct SoftKernelArgs {
    const float* theta_aosoa;     // [n_waves * N_PARAMS4 * 4 * 32] (float4 AoSoA-32!)
    const uint64_t* life_seeds;   // [B_lives]
    const float* reset_qpos;      // [k_lives * episodes * 9]
    const float* reset_qvel;      // [k_lives * episodes * 9]
    const int* life_reset_stride; // [B_lives]
    float* m_aosoa;               // [n_waves * MAT_TOTAL4 * 4 * 32] (float4 AoSoA-32!)
    float* state_aosoa;           // [n_waves * STATE_STRIDE4 * 4 * 32] (float4 AoSoA-32 + p_scr)
    float* out_ep_returns;        // [B_lives * episodes]
    int B_lives;
    int episodes;
    int ep_len;
    int pgs_iters;
    int ablation_mode;            // 0=Normal, 1=ResetEachEp, 2=ZeroRew, 3=NegRew, 4=ZeroObs
    int _pad;
};

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float a = fabsf(x);
    if (a > 10.0f) return (x > 0.0f) ? 1.0f : -1.0f;
    float e = __expf(-2.0f * a);
    float t = (1.0f - e) / (1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

__device__ __forceinline__ float log_retention_gw(float b7) {
    float arg = clampf(4.0f - b7, -12.0f, 12.0f);
    return 1.0f - 0.05f * __fdividef(1.0f, 1.0f + __expf(arg));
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

// ============================================================================
// Exact Life Init (__noinline__ so persistent kernel stays compact in I-cache!)
// ============================================================================
__device__ __noinline__ void soft_init_matrices(float4* __restrict__ mp4, uint64_t lseed) {
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float sc_ho = 0.23570226f; // 1/sqrt(18): rich random hidden features
    const float sc_ah = 0.025f;      // 0.1/sqrt(16): small RL output head (zero Ep1 sabotage!)
    for (int r = 0; r < 16; ++r) {
        int rb = r * 18;
        for (int c4 = 0; c4 < 4; ++c4) {
            int c = c4 * 4;
            mp4[(OFF4_WHO + r * 5 + c4) * 32] = make_float4(
                det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 0), sc_ho),
                det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 1), sc_ho),
                det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 2), sc_ho),
                det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 3), sc_ho)
            );
        }
        mp4[(OFF4_WHO + r * 5 + 4) * 32] = make_float4(
            det_gauss_weight(lseed, 0u, (uint32_t)(rb + 16), sc_ho),
            det_gauss_weight(lseed, 0u, (uint32_t)(rb + 17), sc_ho),
            0.0f, 0.0f
        );
    }
    for (int i = 0; i < 80; ++i) mp4[(OFF4_EHO + i) * 32] = z4;
    for (int i = 0; i < 24; ++i) {
        int c = i * 4;
        mp4[(OFF4_WAH + i) * 32] = make_float4(
            det_gauss_weight(lseed, 2u, (uint32_t)(c + 0), sc_ah),
            det_gauss_weight(lseed, 2u, (uint32_t)(c + 1), sc_ah),
            det_gauss_weight(lseed, 2u, (uint32_t)(c + 2), sc_ah),
            det_gauss_weight(lseed, 2u, (uint32_t)(c + 3), sc_ah)
        );
    }
    for (int i = 0; i < 24; ++i) mp4[(OFF4_EAH + i) * 32] = z4;
    for (int r = 0; r < 16; ++r) {
        for (int c4 = 0; c4 < 4; ++c4) {
            int c = c4 * 4;
            mp4[(OFF4_WHH + r * 4 + c4) * 32] = make_float4(
                (r == c + 0) ? 1.0f : 0.0f, (r == c + 1) ? 1.0f : 0.0f,
                (r == c + 2) ? 1.0f : 0.0f, (r == c + 3) ? 1.0f : 0.0f
            );
        }
    }
    for (int i = 0; i < 64; ++i) mp4[(OFF4_EHH + i) * 32] = z4;
    for (int i = 0; i < 30; ++i) mp4[(OFF4_WAO + i) * 32] = z4;
    for (int i = 0; i < 30; ++i) mp4[(OFF4_EAO + i) * 32] = z4;
}

extern "C" __global__ void hc_soft_init_kernel(const SoftKernelArgs* __restrict__ A) {
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= A->B_lives) return;

    float4* mp4 = ((float4*)A->m_aosoa) + (size_t)wg * (size_t)(MAT_TOTAL4 * 32) + lane;
    float4* st4 = ((float4*)A->state_aosoa) + (size_t)wg * (size_t)(STATE_STRIDE4 * 32) + lane;
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < 32; ++i) st4[i * 32] = z4;
    soft_init_matrices(mp4, A->life_seeds[lid]);
}

// ============================================================================
// Exact MuJoCo Euler 2-Cholesky L*z Physics (zero scratch, 6 contacts + 6 limits)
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

__device__ __forceinline__ void hc_substep_cholesky_space(
    float qp[9],
    float qv[9],
    const float act[6],
    float (*YC)[32],
    float* __restrict__ p_scr,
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
            p_scr[j * 32] = q - C_JNT_MIN[j];
        } else if (q > C_JNT_MAX[j]) {
            lim_mask |= (1u << j);
            lim_neg_mask |= (1u << j);
            p_scr[j * 32] = C_JNT_MAX[j] - q;
        }
    }

    float L[36], inv_d[9], z[9];
    if (n_act > 0 || lim_mask != 0u) {
        #pragma unroll
        for (int i = 0; i < 36; ++i) p_scr[(60 + i) * 32] = M[i];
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
                        if (p == 0) { y0 = lsgn*inv_d[0]; y1 = (-L[1]*y0)*inv_d[1]; y2 = fmaf(-L[4],y1,-L[3]*y0)*inv_d[2]; }
                        else if (p == 1) { y1 = lsgn*inv_d[1]; y2 = (-L[4]*y1)*inv_d[2]; }
                        else { y2 = lsgn*inv_d[2]; }
                        y6 = fmaf(-L[14],y2,fmaf(-L[13],y1,-L[12]*y0))*inv_d[6];
                        y7 = fmaf(-L[25],y6,fmaf(-L[21],y2,fmaf(-L[20],y1,-L[19]*y0)))*inv_d[7];
                        y8 = fmaf(-L[34],y7,fmaf(-L[33],y6,fmaf(-L[29],y2,fmaf(-L[28],y1,-L[27]*y0))))*inv_d[8];
                    } else {
                        if (p == 3) { y0 = lsgn*inv_d[3]; y1 = (-L[7]*y0)*inv_d[4]; y2 = fmaf(-L[10],y1,-L[9]*y0)*inv_d[5]; }
                        else if (p == 4) { y1 = lsgn*inv_d[4]; y2 = (-L[10]*y1)*inv_d[5]; }
                        else { y2 = lsgn*inv_d[5]; }
                        y6 = fmaf(-L[17],y2,fmaf(-L[16],y1,-L[15]*y0))*inv_d[6];
                        y7 = fmaf(-L[25],y6,fmaf(-L[24],y2,fmaf(-L[23],y1,-L[22]*y0)))*inv_d[7];
                        y8 = fmaf(-L[34],y7,fmaf(-L[33],y6,fmaf(-L[32],y2,fmaf(-L[31],y1,-L[30]*y0))))*inv_d[8];
                    }
                    int loff = 24 + j * 6;
                    p_scr[(loff+0)*32]=y0; p_scr[(loff+1)*32]=y1; p_scr[(loff+2)*32]=y2;
                    p_scr[(loff+3)*32]=y6; p_scr[(loff+4)*32]=y7; p_scr[(loff+5)*32]=y8;
                    float wl = y0*y0 + y1*y1 + y2*y2 + y6*y6 + y7*y7 + y8*y8;
                    float lp = p_scr[j * 32];
                    float imp = mj_solimp(-lp, 0.03f);
                    float R_lim = __fdividef(1.0f - imp, imp) * C_DOF_INVW0[j];
                    p_scr[(6 + j) * 32]  = R_lim;
                    p_scr[(12 + j) * 32] = -B_SOL * (lsgn * qv[3 + j]) - K_SOL * imp * lp;
                    p_scr[(18 + j) * 32] = __fdividef(1.f, wl + R_lim);
                }
            }
        }

        float fp_v[6]={0}, fm_v[6]={0}, f0_v[6]={0};
        for (int s = 0; s < n_act; ++s) {
            int b = (int)((act_b_pack >> (s * 4)) & 0xFu);
            float px = YC[s][lane], phi = YC[6 + s][lane];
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
                wnn = fmaf(yn[i], yn[i], wnn); wnt = fmaf(yn[i], yt[i], wnt); wtt = fmaf(yt[i], yt[i], wtt);
            }
            int off = 12 + s * 12;
            int lo = (b >= 4) ? 3 : 0;
            YC[off+0][lane]=yn[lo+0]; YC[off+1][lane]=yn[lo+1]; YC[off+2][lane]=yn[lo+2];
            YC[off+3][lane]=yn[6];    YC[off+4][lane]=yn[7];    YC[off+5][lane]=yn[8];
            YC[off+6][lane]=yt[lo+0]; YC[off+7][lane]=yt[lo+1]; YC[off+8][lane]=yt[lo+2];
            YC[off+9][lane]=yt[6];    YC[off+10][lane]=yt[7];   YC[off+11][lane]=yt[8];

            float vn = qv[1] + jn[6]*qv[2] + jn[2]*qv[3] + jn[1]*qv[4] + jn[0]*qv[5] + jn[5]*qv[6] + jn[4]*qv[7] + jn[3]*qv[8];
            float vt = qv[0] + jt[6]*qv[2] + jt[2]*qv[3] + jt[1]*qv[4] + jt[0]*qv[5] + jt[5]*qv[6] + jt[4]*qv[7] + jt[3]*qv[8];
            float imp = mj_solimp(-phi, 0.01f);
            int cs = 84 + s * 6;
            YC[cs+0][lane]=wnn; YC[cs+1][lane]=wnt; YC[cs+2][lane]=wtt;
            YC[cs+3][lane]=__fdividef(1.0f - imp, imp) * (C_BODY_INVW0[b] * PYR_SCALE);
            YC[cs+4][lane]=-B_SOL * vn - K_SOL * imp * phi;
            YC[cs+5][lane]=B_SOL * MU * vt;
        }

        for (int it = 0; it < pgs_iters; ++it) {
            float max_df = 0.f;
            if (lim_mask != 0u) {
                for (int j = 0; j < 6; ++j) {
                    if ((lim_mask >> j) & 1u) {
                        int lo = (j >= 3) ? 3 : 0;
                        int loff = 24 + j * 6;
                        float y0=p_scr[(loff+0)*32], y1=p_scr[(loff+1)*32], y2=p_scr[(loff+2)*32];
                        float y6=p_scr[(loff+3)*32], y7=p_scr[(loff+4)*32], y8=p_scr[(loff+5)*32];
                        float al = y0*z[lo+0] + y1*z[lo+1] + y2*z[lo+2] + y6*z[6] + y7*z[7] + y8*z[8];
                        float old_fl = YC[120 + j][lane];
                        float res = al - p_scr[(12 + j) * 32] + p_scr[(6 + j) * 32] * old_fl;
                        float nf = fmaxf(0.f, old_fl - res * p_scr[(18 + j) * 32]);
                        float df = nf - old_fl;
                        YC[120 + j][lane] = nf;
                        if (df != 0.f) {
                            max_df = fmaxf(max_df, fabsf(df));
                            z[lo+0]=fmaf(df,y0,z[lo+0]); z[lo+1]=fmaf(df,y1,z[lo+1]); z[lo+2]=fmaf(df,y2,z[lo+2]);
                            z[6]=fmaf(df,y6,z[6]); z[7]=fmaf(df,y7,z[7]); z[8]=fmaf(df,y8,z[8]);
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
        sparse_mul_L(L, z, qf);
        #pragma unroll
        for (int i = 0; i < 36; ++i) M[i] = p_scr[(60 + i) * 32];
    }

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

// ============================================================================
// 2-Row Pipelined float4 (E, W) Plasticity (2x Memory-Level Parallelism!)
// ============================================================================
template<int N4>
__device__ __forceinline__ float soft_update_2rows_v4(
    float4* __restrict__ mp_w0, float4* __restrict__ mp_e0,
    float4* __restrict__ mp_w1, float4* __restrict__ mp_e1,
    const float4* __restrict__ v4,
    float u0, float u1, float ge, float bew, float eta_e, float gw, float eta_we, float eta_w
) {
    float ue0 = u0 * eta_e, uw0 = u0 * eta_w;
    float ue1 = u1 * eta_e, uw1 = u1 * eta_w;
    float c0 = 0.f, c1 = 0.f, c2 = 0.f, c3 = 0.f;
    #pragma unroll
    for (int k = 0; k < N4; ++k) {
        float4 wo0 = mp_w0[k * 32], eo0 = mp_e0[k * 32];
        float4 wo1 = mp_w1[k * 32], eo1 = mp_e1[k * 32];
        float4 vv = v4[k];
        float4 en0, wn0, en1, wn1;
        en0.x = fmaf(ue0, vv.x, fmaf(bew, wo0.x, ge * eo0.x));
        en0.y = fmaf(ue0, vv.y, fmaf(bew, wo0.y, ge * eo0.y));
        en0.z = fmaf(ue0, vv.z, fmaf(bew, wo0.z, ge * eo0.z));
        en0.w = fmaf(ue0, vv.w, fmaf(bew, wo0.w, ge * eo0.w));
        wn0.x = fmaf(uw0, vv.x, fmaf(eta_we, en0.x, gw * wo0.x));
        wn0.y = fmaf(uw0, vv.y, fmaf(eta_we, en0.y, gw * wo0.y));
        wn0.z = fmaf(uw0, vv.z, fmaf(eta_we, en0.z, gw * wo0.z));
        wn0.w = fmaf(uw0, vv.w, fmaf(eta_we, en0.w, gw * wo0.w));
        mp_e0[k * 32] = en0;
        mp_w0[k * 32] = wn0;

        en1.x = fmaf(ue1, vv.x, fmaf(bew, wo1.x, ge * eo1.x));
        en1.y = fmaf(ue1, vv.y, fmaf(bew, wo1.y, ge * eo1.y));
        en1.z = fmaf(ue1, vv.z, fmaf(bew, wo1.z, ge * eo1.z));
        en1.w = fmaf(ue1, vv.w, fmaf(bew, wo1.w, ge * eo1.w));
        wn1.x = fmaf(uw1, vv.x, fmaf(eta_we, en1.x, gw * wo1.x));
        wn1.y = fmaf(uw1, vv.y, fmaf(eta_we, en1.y, gw * wo1.y));
        wn1.z = fmaf(uw1, vv.z, fmaf(eta_we, en1.z, gw * wo1.z));
        wn1.w = fmaf(uw1, vv.w, fmaf(eta_we, en1.w, gw * wo1.w));
        mp_e1[k * 32] = en1;
        mp_w1[k * 32] = wn1;

        c0 += wn0.x + en0.x + wn1.x + en1.x;
        c1 += wn0.y + en0.y + wn1.y + en1.y;
        c2 += wn0.z + en0.z + wn1.z + en1.z;
        c3 += wn0.w + en0.w + wn1.w + en1.w;
    }
    return (c0 + c1) + (c2 + c3);
}

// Helper to read param k from float4 AoSoA-32 th4 (zero overhead when constant k!)
__device__ __forceinline__ float get_th(const float4* __restrict__ th4, int k) {
    float4 v = th4[(k >> 2) * 32];
    int m = k & 3;
    return (m == 0) ? v.x : ((m == 1) ? v.y : ((m == 2) ? v.z : v.w));
}

// ============================================================================
// Persistent Zero-Divergence SoftCircuit v2 + Exact MuJoCo Kernel
// ============================================================================
extern "C" __global__ __launch_bounds__(32, 2) void hc_soft_persistent_kernel(
    const SoftKernelArgs* __restrict__ A,
    const float* __restrict__ g_theta,
    float* __restrict__ g_m_aosoa,
    float* __restrict__ g_state
) {
    __shared__ float YC[128][32];
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= A->B_lives) return;

    const float4* __restrict__ th4 = ((const float4*)g_theta) + (size_t)wg * (size_t)(N_PARAMS4 * 32) + lane;
    float4* __restrict__ mp4 = ((float4*)g_m_aosoa) + (size_t)wg * (size_t)(MAT_TOTAL4 * 32) + lane;
    float4* __restrict__ st4 = ((float4*)g_state) + (size_t)wg * (size_t)(STATE_STRIDE4 * 32) + lane;
    float* __restrict__ p_scr = g_state + (size_t)wg * (size_t)(STATE_STRIDE * 32) + (128 * 32) + lane;

    const int r_base_ep = A->life_reset_stride[lid];
    const int episodes = A->episodes;
    const int ep_len = A->ep_len;
    const int pgs_iters = A->pgs_iters;
    const int ablation_mode = A->ablation_mode;

    // Pre-read wave-uniform active flags (128-bit coalesced!)
    float4 t0_init = th4[0 * 32];
    float4 t4_init = th4[4 * 32];
    float4 t43_init = th4[43 * 32];
    float4 t44_init = th4[44 * 32];
    const bool use_ho_fwd = __any(fabsf(t0_init.x) > 1e-7f || fabsf(t0_init.y) > 1e-7f);
    const bool use_hh_fwd = __any(fabsf(t0_init.z) > 1e-7f || fabsf(t0_init.w) > 1e-7f);
    const bool use_ah_fwd = __any(fabsf(t4_init.x) > 1e-7f || fabsf(t4_init.y) > 1e-7f);
    const bool use_ao_fwd = __any(fabsf(t4_init.z) > 1e-7f || fabsf(t4_init.w) > 1e-7f);
    const bool use_ah_tr  = __any(fabsf(t43_init.w) > 1e-7f || fabsf(t44_init.x) > 1e-7f);
    const bool use_hh_tr  = __any(fabsf(t44_init.y) > 1e-7f);

    auto mat_upd_active = [&](int base) -> bool {
        float mag = 0.0f;
        #pragma unroll
        for (int k = 7; k < 15; ++k) mag += fabsf(get_th(th4, base + k));
        return __any(mag > 1e-7f);
    };
    const bool upd_ho = mat_upd_active(196);
    const bool upd_ah = mat_upd_active(211);
    const bool upd_hh = mat_upd_active(226);
    const bool upd_ao = mat_upd_active(241);

    float prev_rew = 0.0f;
    bool diverged = false;

    for (int ep = 0; ep < episodes; ++ep) {
        if (ep > 0 && ablation_mode == 1) {
            diverged = false;
            prev_rew = 0.0f;
            const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (int i = 0; i < 32; ++i) st4[i * 32] = z4;
            soft_init_matrices(mp4, A->life_seeds[lid]);
        }
        if (diverged) {
            A->out_ep_returns[lid * episodes + ep] = -1.0e9f;
            continue;
        }
        int roff = (r_base_ep + ep) * 9;
        float qp[9], qv[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            qp[i] = A->reset_qpos[roff + i];
            qv[i] = A->reset_qvel[roff + i];
        }
        // Zero a_prev[0..5] (st4[21].xyzw and st4[22].xy) at episode boundary
        st4[21 * 32] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 s22 = st4[22 * 32]; s22.x = 0.0f; s22.y = 0.0f; st4[22 * 32] = s22;
        prev_rew = 0.0f;
        float done_pulse = (ep > 0) ? 1.0f : 0.0f;
        float ep_ret = 0.0f;

        for (int step = 0; step < ep_len; ++step) {
            float eff_rew = prev_rew;
            if (ablation_mode == 2) eff_rew = 0.0f;
            else if (ablation_mode == 3) eff_rew = -eff_rew;

            // Current obs o[0..17] -> YC[0..17] (ablation_mode==4 ONLY zeroes sensory obs[0..16]!)
            if (ablation_mode != 4) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) YC[i][lane] = qp[i + 1];
                #pragma unroll
                for (int i = 0; i < 9; ++i) YC[8 + i][lane] = qv[i];
                YC[17][lane] = 1.0f;
            } else {
                #pragma unroll
                for (int i = 0; i < 17; ++i) YC[i][lane] = 0.0f;
                YC[17][lane] = 1.0f;
            }

            // 128-bit float4 load of persistent h0..h3 (16 float4s -> YC[18..81]) and a_prev..a2 (6 float4s -> YC[82..105])!
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                float4 v = st4[(5 + k) * 32];
                YC[18 + 4*k + 0][lane] = v.x; YC[18 + 4*k + 1][lane] = v.y;
                YC[18 + 4*k + 2][lane] = v.z; YC[18 + 4*k + 3][lane] = v.w;
            }
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                float4 v = st4[(21 + k) * 32];
                YC[82 + 4*k + 0][lane] = v.x; YC[82 + 4*k + 1][lane] = v.y;
                YC[82 + 4*k + 2][lane] = v.z; YC[82 + 4*k + 3][lane] = v.w;
            }

            float fin_chk = 0.0f;

            // ---------------- STAGE 1: Forward H & A ----------------
            asm volatile("" : "+v"(th4));
            if (use_hh_fwd) {
                float4 h0v4[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) h0v4[k] = make_float4(YC[18+4*k][lane], YC[18+4*k+1][lane], YC[18+4*k+2][lane], YC[18+4*k+3][lane]);
                float4 hht4[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) hht4[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                #pragma nounroll
                for (int i = 0; i < 16; ++i) {
                    float h1i = YC[34 + i][lane];
                    int rb = OFF4_WHH + i * 4;
                    float4 r0 = mp4[(rb+0)*32], r1 = mp4[(rb+1)*32], r2 = mp4[(rb+2)*32], r3 = mp4[(rb+3)*32];
                    float d_whh = (fmaf(r0.x,h0v4[0].x,fmaf(r1.x,h0v4[1].x,fmaf(r2.x,h0v4[2].x,r3.x*h0v4[3].x)))
                                 + fmaf(r0.y,h0v4[0].y,fmaf(r1.y,h0v4[1].y,fmaf(r2.y,h0v4[2].y,r3.y*h0v4[3].y))))
                                + (fmaf(r0.z,h0v4[0].z,fmaf(r1.z,h0v4[1].z,fmaf(r2.z,h0v4[2].z,r3.z*h0v4[3].z)))
                                 + fmaf(r0.w,h0v4[0].w,fmaf(r1.w,h0v4[1].w,fmaf(r2.w,h0v4[2].w,r3.w*h0v4[3].w))));
                    p_scr[i * 32] = d_whh;
                    hht4[0].x = fmaf(r0.x, h1i, hht4[0].x); hht4[0].y = fmaf(r0.y, h1i, hht4[0].y);
                    hht4[0].z = fmaf(r0.z, h1i, hht4[0].z); hht4[0].w = fmaf(r0.w, h1i, hht4[0].w);
                    hht4[1].x = fmaf(r1.x, h1i, hht4[1].x); hht4[1].y = fmaf(r1.y, h1i, hht4[1].y);
                    hht4[1].z = fmaf(r1.z, h1i, hht4[1].z); hht4[1].w = fmaf(r1.w, h1i, hht4[1].w);
                    hht4[2].x = fmaf(r2.x, h1i, hht4[2].x); hht4[2].y = fmaf(r2.y, h1i, hht4[2].y);
                    hht4[2].z = fmaf(r2.z, h1i, hht4[2].z); hht4[2].w = fmaf(r2.w, h1i, hht4[2].w);
                    hht4[3].x = fmaf(r3.x, h1i, hht4[3].x); hht4[3].y = fmaf(r3.y, h1i, hht4[3].y);
                    hht4[3].z = fmaf(r3.z, h1i, hht4[3].z); hht4[3].w = fmaf(r3.w, h1i, hht4[3].w);
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    YC[106 + 4*k + 0][lane] = hht4[k].x; YC[106 + 4*k + 1][lane] = hht4[k].y;
                    YC[106 + 4*k + 2][lane] = hht4[k].z; YC[106 + 4*k + 3][lane] = hht4[k].w;
                }
            }

            float dot_h0_h2 = 0.0f, dot_h0_h0 = 0.0f;
            {
                float4 t0 = th4[0*32], t1 = th4[1*32], t2 = th4[2*32], t3 = th4[3*32];
                float4 ov4[5];
                #pragma unroll
                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                ov4[4] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);

                const bool use_eho_step = use_ho_fwd && __any(fabsf(t0.y) > 1e-7f);
                #pragma nounroll
                for (int i = 0; i < 16; ++i) {
                    float acc = t2.x + t1.x*YC[18+i][lane] + t1.y*YC[34+i][lane] + t1.z*YC[50+i][lane] + t1.w*YC[66+i][lane];
                    if (use_ho_fwd) {
                        int rb = OFF4_WHO + i * 5;
                        float4 r0 = mp4[(rb+0)*32], r1 = mp4[(rb+1)*32], r2 = mp4[(rb+2)*32], r3 = mp4[(rb+3)*32], r4 = mp4[(rb+4)*32];
                        float d_who = (fmaf(r0.x,ov4[0].x,fmaf(r1.x,ov4[1].x,fmaf(r2.x,ov4[2].x,fmaf(r3.x,ov4[3].x,r4.x*ov4[4].x))))
                                     + fmaf(r0.y,ov4[0].y,fmaf(r1.y,ov4[1].y,fmaf(r2.y,ov4[2].y,fmaf(r3.y,ov4[3].y,r4.y*ov4[4].y)))))
                                    + (fmaf(r0.z,ov4[0].z,fmaf(r1.z,ov4[1].z,fmaf(r2.z,ov4[2].z,r3.z*ov4[3].z)))
                                     + fmaf(r0.w,ov4[0].w,fmaf(r1.w,ov4[1].w,fmaf(r2.w,ov4[2].w,r3.w*ov4[3].w))));
                        acc = fmaf(t0.x, d_who, acc);
                        if (use_eho_step) {
                            int re = OFF4_EHO + i * 5;
                            float4 e0 = mp4[(re+0)*32], e1 = mp4[(re+1)*32], e2 = mp4[(re+2)*32], e3 = mp4[(re+3)*32], e4 = mp4[(re+4)*32];
                            float d_eho = (fmaf(e0.x,ov4[0].x,fmaf(e1.x,ov4[1].x,fmaf(e2.x,ov4[2].x,fmaf(e3.x,ov4[3].x,e4.x*ov4[4].x))))
                                         + fmaf(e0.y,ov4[0].y,fmaf(e1.y,ov4[1].y,fmaf(e2.y,ov4[2].y,fmaf(e3.y,ov4[3].y,e4.y*ov4[4].y)))))
                                        + (fmaf(e0.z,ov4[0].z,fmaf(e1.z,ov4[1].z,fmaf(e2.z,ov4[2].z,e3.z*ov4[3].z)))
                                         + fmaf(e0.w,ov4[0].w,fmaf(e1.w,ov4[1].w,fmaf(e2.w,ov4[2].w,e3.w*ov4[3].w))));
                            acc = fmaf(t0.y, d_eho, acc);
                        }
                    }
                    if (use_hh_fwd) {
                        acc = fmaf(t0.z, p_scr[i * 32], fmaf(t0.w, YC[106 + i][lane], acc));
                    }
                    float sq = (acc * acc) * __fdividef(1.0f, 1.0f + acc * acc);
                    float h_nl = fmaf(t2.y, acc, fmaf(t2.z, fast_tanh(acc), fmaf(t2.w, sq, t3.x * (YC[18+i][lane] * YC[34+i][lane]))));
                    float h0_n = fmaf(t3.y, YC[18+i][lane], h_nl);
                    YC[106 + i][lane] = h0_n;
                    dot_h0_h2 = fmaf(h0_n, YC[50+i][lane], dot_h0_h2);
                    dot_h0_h0 = fmaf(h0_n, h0_n, dot_h0_h0);
                    fin_chk += h0_n;
                }
            }

            // Motor readout A[0..5] -> a0_next in p_scr[16..21], act in p_scr[28..33]
            asm volatile("" : "+v"(th4));
            {
                float4 t4 = th4[4*32], t5 = th4[5*32], t6 = th4[6*32];
                float4 s_old0 = st4[27*32]; // s[0..3]
                float s3_mod = fast_tanh(s_old0.w);
                float4 h0n4[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) h0n4[k] = make_float4(YC[106+4*k][lane], YC[106+4*k+1][lane], YC[106+4*k+2][lane], YC[106+4*k+3][lane]);
                float4 ov4[5];
                #pragma unroll
                for (int k = 0; k < 4; ++k) ov4[k] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                ov4[4] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);

                const bool use_eah_step = use_ah_fwd && __any(fabsf(t4.y) > 1e-7f);
                const bool use_eao_step = use_ao_fwd && __any(fabsf(t4.w) > 1e-7f);
                #pragma nounroll
                for (int i = 0; i < 6; ++i) {
                    float ap = YC[82+i][lane], ca1 = YC[94+i][lane], ca2 = YC[100+i][lane];
                    float acc = t5.w + t5.x*ap + t5.y*ca1 + t5.z*ca2;
                    if (use_ah_fwd) {
                        int rb = OFF4_WAH + i * 4;
                        float4 r0 = mp4[(rb+0)*32], r1 = mp4[(rb+1)*32], r2 = mp4[(rb+2)*32], r3 = mp4[(rb+3)*32];
                        float d_wah = (fmaf(r0.x,h0n4[0].x,fmaf(r1.x,h0n4[1].x,fmaf(r2.x,h0n4[2].x,r3.x*h0n4[3].x)))
                                     + fmaf(r0.y,h0n4[0].y,fmaf(r1.y,h0n4[1].y,fmaf(r2.y,h0n4[2].y,r3.y*h0n4[3].y))))
                                    + (fmaf(r0.z,h0n4[0].z,fmaf(r1.z,h0n4[1].z,fmaf(r2.z,h0n4[2].z,r3.z*h0n4[3].z)))
                                     + fmaf(r0.w,h0n4[0].w,fmaf(r1.w,h0n4[1].w,fmaf(r2.w,h0n4[2].w,r3.w*h0n4[3].w))));
                        acc = fmaf(t4.x, d_wah, acc);
                        if (use_eah_step) {
                            int re = OFF4_EAH + i * 4;
                            float4 e0 = mp4[(re+0)*32], e1 = mp4[(re+1)*32], e2 = mp4[(re+2)*32], e3 = mp4[(re+3)*32];
                            float d_eah = (fmaf(e0.x,h0n4[0].x,fmaf(e1.x,h0n4[1].x,fmaf(e2.x,h0n4[2].x,e3.x*h0n4[3].x)))
                                         + fmaf(e0.y,h0n4[0].y,fmaf(e1.y,h0n4[1].y,fmaf(e2.y,h0n4[2].y,e3.y*h0n4[3].y))))
                                        + (fmaf(e0.z,h0n4[0].z,fmaf(e1.z,h0n4[1].z,fmaf(e2.z,h0n4[2].z,e3.z*h0n4[3].z)))
                                         + fmaf(e0.w,h0n4[0].w,fmaf(e1.w,h0n4[1].w,fmaf(e2.w,h0n4[2].w,e3.w*h0n4[3].w))));
                            acc = fmaf(t4.y, d_eah, acc);
                        }
                    }
                    if (use_ao_fwd) {
                        int rb = OFF4_WAO + i * 5;
                        float4 r0 = mp4[(rb+0)*32], r1 = mp4[(rb+1)*32], r2 = mp4[(rb+2)*32], r3 = mp4[(rb+3)*32], r4 = mp4[(rb+4)*32];
                        float d_wao = (fmaf(r0.x,ov4[0].x,fmaf(r1.x,ov4[1].x,fmaf(r2.x,ov4[2].x,fmaf(r3.x,ov4[3].x,r4.x*ov4[4].x))))
                                     + fmaf(r0.y,ov4[0].y,fmaf(r1.y,ov4[1].y,fmaf(r2.y,ov4[2].y,fmaf(r3.y,ov4[3].y,r4.y*ov4[4].y)))))
                                    + (fmaf(r0.z,ov4[0].z,fmaf(r1.z,ov4[1].z,fmaf(r2.z,ov4[2].z,r3.z*ov4[3].z)))
                                     + fmaf(r0.w,ov4[0].w,fmaf(r1.w,ov4[1].w,fmaf(r2.w,ov4[2].w,r3.w*ov4[3].w))));
                        acc = fmaf(t4.z, d_wao, acc);
                        if (use_eao_step) {
                            int re = OFF4_EAO + i * 5;
                            float4 e0 = mp4[(re+0)*32], e1 = mp4[(re+1)*32], e2 = mp4[(re+2)*32], e3 = mp4[(re+3)*32], e4 = mp4[(re+4)*32];
                            float d_eao = (fmaf(e0.x,ov4[0].x,fmaf(e1.x,ov4[1].x,fmaf(e2.x,ov4[2].x,fmaf(e3.x,ov4[3].x,e4.x*ov4[4].x))))
                                         + fmaf(e0.y,ov4[0].y,fmaf(e1.y,ov4[1].y,fmaf(e2.y,ov4[2].y,fmaf(e3.y,ov4[3].y,e4.y*ov4[4].y)))))
                                        + (fmaf(e0.z,ov4[0].z,fmaf(e1.z,ov4[1].z,fmaf(e2.z,ov4[2].z,e3.z*ov4[3].z)))
                                         + fmaf(e0.w,ov4[0].w,fmaf(e1.w,ov4[1].w,fmaf(e2.w,ov4[2].w,e3.w*ov4[3].w))));
                            acc = fmaf(t4.w, d_eao, acc);
                        }
                    }
                    float an = fmaf(t6.x, ap*ca2, fmaf(t6.y, ap*ap, fmaf(t6.z, s3_mod * ca1, acc)));
                    p_scr[(16 + i) * 32] = an;
                    p_scr[(28 + i) * 32] = fast_tanh(an);
                    fin_chk += an;
                }
            }

            // ---------------- STAGE 2: Basis-Free Scalar Dynamical Block (100% float4 loads!) ----------------
            asm volatile("" : "+v"(th4));
            float m0, m1, m2;
            {
                float dot_oo = 0.0f;
                #pragma unroll
                for (int i = 0; i < 18; ++i) dot_oo = fmaf(YC[i][lane], YC[i][lane], dot_oo);
                float dot_aa = 0.0f;
                #pragma unroll
                for (int i = 0; i < 6; ++i) dot_aa = fmaf(YC[82+i][lane], YC[94+i][lane], dot_aa);

                float4 so0 = st4[27*32], so1 = st4[28*32];
                float4 sx0 = make_float4(eff_rew, done_pulse, dot_h0_h2, dot_h0_h0 * (1.0f / 16.0f));
                float4 sx1 = make_float4(dot_oo * (1.0f / 18.0f), dot_aa * (1.0f / 6.0f), so0.x, so0.y);
                float4 sx2 = make_float4(so0.z, so0.w, so1.x, so1.y);

                float4 b1_0 = th4[26*32], b1_1 = th4[27*32]; // 104..107, 108..111 (b1[0..5], dec[0..1])
                float b1v[6] = {b1_0.x, b1_0.y, b1_0.z, b1_0.w, b1_1.x, b1_1.y};
                float sz[6];
                #pragma unroll
                for (int j = 0; j < 6; ++j) {
                    int w4 = 8 + j * 3; // 32 + j*12 -> float4 index 8 + j*3!
                    float4 r0 = th4[(w4+0)*32], r1 = th4[(w4+1)*32], r2 = th4[(w4+2)*32];
                    float acc = b1v[j]
                        + fmaf(r0.x, sx0.x, fmaf(r0.y, sx0.y, fmaf(r0.z, sx0.z, r0.w * sx0.w)))
                        + fmaf(r1.x, sx1.x, fmaf(r1.y, sx1.y, fmaf(r1.z, sx1.z, r1.w * sx1.w)))
                        + fmaf(r2.x, sx2.x, fmaf(r2.y, sx2.y, fmaf(r2.z, sx2.z, r2.w * sx2.w)));
                    sz[j] = fast_tanh(acc);
                }

                float4 d_s = th4[28*32]; // 112..115 = dec[2..5]
                float dec[6] = {b1_1.z, b1_1.w, d_s.x, d_s.y, d_s.z, d_s.w};
                float4 rs0 = th4[38*32], rs1 = th4[39*32]; // 152..155, 156..159 (r_skip[0..5], inv_nh, inv_no)
                float rsk[6] = {rs0.x, rs0.y, rs0.z, rs0.w, rs1.x, rs1.y};
                float s_old[6] = {so0.x, so0.y, so0.z, so0.w, so1.x, so1.y};
                float sn[6];
                // W2[6][6] lives at 116..151 (float4s 29..37 = 9 float4s -> 3 float4s per 2 rows!)
                #pragma unroll
                for (int p = 0; p < 3; ++p) {
                    int w4 = 29 + p * 3;
                    float4 c0 = th4[(w4+0)*32], c1 = th4[(w4+1)*32], c2 = th4[(w4+2)*32];
                    int i0 = 2*p, i1 = 2*p + 1;
                    float a0 = fmaf(fast_tanh(dec[i0]), s_old[i0], rsk[i0] * eff_rew);
                    a0 = fmaf(c0.x, sz[0], fmaf(c0.y, sz[1], fmaf(c0.z, sz[2], fmaf(c0.w, sz[3], fmaf(c1.x, sz[4], fmaf(c1.y, sz[5], a0))))));
                    float a1 = fmaf(fast_tanh(dec[i1]), s_old[i1], rsk[i1] * eff_rew);
                    a1 = fmaf(c1.z, sz[0], fmaf(c1.w, sz[1], fmaf(c2.x, sz[2], fmaf(c2.y, sz[3], fmaf(c2.z, sz[4], fmaf(c2.w, sz[5], a1))))));
                    sn[i0] = a0; sn[i1] = a1;
                    fin_chk += a0 + a1;
                }
                st4[27*32] = make_float4(sn[0], sn[1], sn[2], sn[3]);
                st4[28*32] = make_float4(sn[4], sn[5], 0.0f, 0.0f);

                float inv_nh = __fdividef(1.0f, 1.0f + (rs1.z*rs1.z) * sx0.w);
                float inv_no = __fdividef(1.0f, 1.0f + (rs1.w*rs1.w) * sx1.x);
                float4 mo0 = th4[40*32], mo1 = th4[41*32], mo2 = th4[48*32]; // 160..163, 164..167, 192..195
                m0 = 0.02f * (mo0.x*sz[0] + mo0.y*sz[1] + mo0.z*sn[0]) * inv_nh;
                m1 = 0.02f * (mo0.w*sz[2] + mo1.x*sz[3] + mo1.y*sn[1]) * inv_nh;
                m2 = 0.02f * (mo1.z*sz[4] + mo1.w*sz[5] + mo2.z*sn[2] + mo2.w*eff_rew) * inv_no;
            }

            // ---------------- STAGE 3: Feedback da, dh & Persistent h0..h3 (float4 stores!) ----------------
            asm volatile("" : "+v"(th4));
            {
                float4 t42 = th4[42*32], t43 = th4[43*32]; // 168..171, 172..175
                #pragma nounroll
                for (int i = 0; i < 6; ++i) {
                    float ap = YC[82+i][lane];
                    float db = t42.x*ap + t42.y*p_scr[(16+i)*32] + t42.z*YC[94+i][lane] + t42.w*YC[100+i][lane] + t43.x;
                    p_scr[(22 + i) * 32] = db * fmaf(t43.z, ap * ap, t43.y);
                }

                float4 t44 = th4[44*32]; // 176..179
                float4 dh4[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) dh4[k] = make_float4(0.f, 0.f, 0.f, 0.f);
                if (use_ah_tr) {
                    float t_tr = t43.w, t_etr = t44.x;
                    const bool use_etr_step = __any(fabsf(t_etr) > 1e-7f);
                    #pragma nounroll
                    for (int i = 0; i < 6; ++i) {
                        float d = p_scr[(22 + i) * 32];
                        int rb = OFF4_WAH + i * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float4 r = mp4[(rb + k) * 32];
                            dh4[k].x = fmaf(t_tr*r.x, d, dh4[k].x); dh4[k].y = fmaf(t_tr*r.y, d, dh4[k].y);
                            dh4[k].z = fmaf(t_tr*r.z, d, dh4[k].z); dh4[k].w = fmaf(t_tr*r.w, d, dh4[k].w);
                        }
                        if (use_etr_step) {
                            int re = OFF4_EAH + i * 4;
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                float4 e = mp4[(re + k) * 32];
                                dh4[k].x = fmaf(t_etr*e.x, d, dh4[k].x); dh4[k].y = fmaf(t_etr*e.y, d, dh4[k].y);
                                dh4[k].z = fmaf(t_etr*e.z, d, dh4[k].z); dh4[k].w = fmaf(t_etr*e.w, d, dh4[k].w);
                            }
                        }
                    }
                }
                if (use_hh_tr) {
                    float t_hht = t44.y;
                    #pragma nounroll
                    for (int i = 0; i < 16; ++i) {
                        float h3i = YC[66 + i][lane];
                        int rb = OFF4_WHH + i * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float4 r = mp4[(rb + k) * 32];
                            dh4[k].x = fmaf(t_hht*r.x, h3i, dh4[k].x); dh4[k].y = fmaf(t_hht*r.y, h3i, dh4[k].y);
                            dh4[k].z = fmaf(t_hht*r.z, h3i, dh4[k].z); dh4[k].w = fmaf(t_hht*r.w, h3i, dh4[k].w);
                        }
                    }
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    p_scr[(4*k+0)*32] = dh4[k].x; p_scr[(4*k+1)*32] = dh4[k].y;
                    p_scr[(4*k+2)*32] = dh4[k].z; p_scr[(4*k+3)*32] = dh4[k].w;
                }

                float4 t3 = th4[3*32]; // 12..15 (h1: 14=z, 15=w)
                float4 t45 = th4[45*32], t46 = th4[46*32], t47 = th4[47*32], t48 = th4[48*32]; // 180..195
                float h2_scale = t46.y + t46.z * m0;
                float g_h1 = fast_tanh(t3.z);
                float g_h2 = fast_tanh(t46.x);
                float g_h3 = fast_tanh(t47.z);
                #pragma nounroll
                for (int k = 0; k < 4; ++k) {
                    float4 vh0, vh1, vh2, vh3;
                    float* ph0 = &vh0.x; float* ph1 = &vh1.x; float* ph2 = &vh2.x; float* ph3 = &vh3.x;
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        int i = 4 * k + m;
                        float h0n = YC[106+i][lane], oh1 = YC[34+i][lane], oh2 = YC[50+i][lane], oh3 = YC[66+i][lane];
                        float dhb = p_scr[i * 32] + t44.z*h0n + t44.w*oh1 + t45.x*oh2 + t45.y*oh3;
                        float dhi = dhb * fmaf(t45.w, oh1 * oh1, t45.z);
                        p_scr[i * 32] = dhi;
                        float h2n = fmaf(g_h2, oh2, h2_scale * (t46.w*h0n + t47.x*oh1 + t47.y*dhi));
                        float h3n = fmaf(g_h3, oh3, t47.w*h0n + t48.x*dhi + t48.y*(m0*oh1));
                        float h1n = fmaf(g_h1, oh1, t3.w*h0n);
                        ph0[m] = h0n; ph1[m] = h1n; ph2[m] = h2n; ph3[m] = h3n;
                        YC[50 + i][lane] = h2n;
                        YC[66 + i][lane] = h3n;
                        fin_chk += h2n + h3n;
                    }
                    st4[(5 + k) * 32]  = vh0;
                    st4[(9 + k) * 32]  = vh1;
                    st4[(13 + k) * 32] = vh2;
                    st4[(17 + k) * 32] = vh3;
                }
            }

            // ---------------- STAGE 4: 2-Row Pipelined float4 Bilinear Plasticity ----------------
            asm volatile("" : "+v"(th4));
            if (upd_ho) {
                const int B = 196;
                float b0=get_th(th4,B+0), b1=get_th(th4,B+1), b2=get_th(th4,B+2);
                float b3=get_th(th4,B+3), b4=get_th(th4,B+4);
                float ge = fast_tanh(get_th(th4,B+6));
                float gw = log_retention_gw(get_th(th4,B+7));
                float bew = 0.05f * get_th(th4,B+8);
                float eta_e = get_th(th4,B+9) + get_th(th4,B+10)*m1 + get_th(th4,B+11)*m2;
                float eta_we = get_th(th4,B+12)*m1 + get_th(th4,B+13)*m2;
                float eta_w = get_th(th4,B+14)*m1;
                float4 vv4[5];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 op = st4[k * 32];
                    vv4[k] = make_float4(
                        fmaf(b3, YC[4*k+0][lane], b4*op.x), fmaf(b3, YC[4*k+1][lane], b4*op.y),
                        fmaf(b3, YC[4*k+2][lane], b4*op.z), fmaf(b3, YC[4*k+3][lane], b4*op.w)
                    );
                }
                float4 op4 = st4[4 * 32];
                vv4[4] = make_float4(fmaf(b3, YC[16][lane], b4*op4.x), fmaf(b3, YC[17][lane], b4*op4.y), 0.0f, 0.0f);
                #pragma nounroll
                for (int i = 0; i < 16; i += 2) {
                    float u0 = b0*p_scr[i*32] + b1*YC[106+i][lane] + b2*YC[66+i][lane];
                    float u1 = b0*p_scr[(i+1)*32] + b1*YC[106+i+1][lane] + b2*YC[66+i+1][lane];
                    int rb0 = i * 5, rb1 = (i + 1) * 5;
                    fin_chk += soft_update_2rows_v4<5>(
                        mp4 + (OFF4_WHO + rb0)*32, mp4 + (OFF4_EHO + rb0)*32,
                        mp4 + (OFF4_WHO + rb1)*32, mp4 + (OFF4_EHO + rb1)*32,
                        vv4, u0, u1, ge, bew, eta_e, gw, eta_we, eta_w
                    );
                }
            }
            if (upd_ah) {
                const int B = 211;
                float b0=get_th(th4,B+0), b1=get_th(th4,B+1), b2=get_th(th4,B+2);
                float b3=get_th(th4,B+3), b4=get_th(th4,B+4), b5=get_th(th4,B+5);
                float ge = fast_tanh(get_th(th4,B+6));
                float gw = log_retention_gw(get_th(th4,B+7));
                float bew = 0.05f * get_th(th4,B+8);
                float eta_e = get_th(th4,B+9) + get_th(th4,B+10)*m1 + get_th(th4,B+11)*m2;
                float eta_we = get_th(th4,B+12)*m1 + get_th(th4,B+13)*m2;
                float eta_w = get_th(th4,B+14)*m1;
                float4 vv4[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    vv4[k] = make_float4(
                        b3*YC[106+4*k+0][lane] + b4*YC[34+4*k+0][lane] + b5*YC[50+4*k+0][lane],
                        b3*YC[106+4*k+1][lane] + b4*YC[34+4*k+1][lane] + b5*YC[50+4*k+1][lane],
                        b3*YC[106+4*k+2][lane] + b4*YC[34+4*k+2][lane] + b5*YC[50+4*k+2][lane],
                        b3*YC[106+4*k+3][lane] + b4*YC[34+4*k+3][lane] + b5*YC[50+4*k+3][lane]
                    );
                }
                #pragma nounroll
                for (int i = 0; i < 6; i += 2) {
                    float u0 = b0*p_scr[(22+i)*32] + b1*YC[82+i][lane] + b2*p_scr[(16+i)*32];
                    float u1 = b0*p_scr[(22+i+1)*32] + b1*YC[82+i+1][lane] + b2*p_scr[(16+i+1)*32];
                    int rb0 = i * 4, rb1 = (i + 1) * 4;
                    fin_chk += soft_update_2rows_v4<4>(
                        mp4 + (OFF4_WAH + rb0)*32, mp4 + (OFF4_EAH + rb0)*32,
                        mp4 + (OFF4_WAH + rb1)*32, mp4 + (OFF4_EAH + rb1)*32,
                        vv4, u0, u1, ge, bew, eta_e, gw, eta_we, eta_w
                    );
                }
            }
            if (upd_hh) {
                const int B = 226;
                float b0=get_th(th4,B+0), b1=get_th(th4,B+1), b2=get_th(th4,B+2);
                float b3=get_th(th4,B+3), b4=get_th(th4,B+4), b5=get_th(th4,B+5);
                float ge = fast_tanh(get_th(th4,B+6));
                float gw = log_retention_gw(get_th(th4,B+7));
                float bew = 0.05f * get_th(th4,B+8);
                float eta_e = get_th(th4,B+9) + get_th(th4,B+10)*m1 + get_th(th4,B+11)*m2;
                float eta_we = get_th(th4,B+12)*m1 + get_th(th4,B+13)*m2;
                float eta_w = get_th(th4,B+14)*m1;
                float4 vv4[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    vv4[k] = make_float4(
                        b3*YC[106+4*k+0][lane] + b4*YC[34+4*k+0][lane] + b5*YC[50+4*k+0][lane],
                        b3*YC[106+4*k+1][lane] + b4*YC[34+4*k+1][lane] + b5*YC[50+4*k+1][lane],
                        b3*YC[106+4*k+2][lane] + b4*YC[34+4*k+2][lane] + b5*YC[50+4*k+2][lane],
                        b3*YC[106+4*k+3][lane] + b4*YC[34+4*k+3][lane] + b5*YC[50+4*k+3][lane]
                    );
                }
                #pragma nounroll
                for (int i = 0; i < 16; i += 2) {
                    float u0 = b0*p_scr[i*32] + b1*YC[106+i][lane] + b2*YC[66+i][lane];
                    float u1 = b0*p_scr[(i+1)*32] + b1*YC[106+i+1][lane] + b2*YC[66+i+1][lane];
                    int rb0 = i * 4, rb1 = (i + 1) * 4;
                    fin_chk += soft_update_2rows_v4<4>(
                        mp4 + (OFF4_WHH + rb0)*32, mp4 + (OFF4_EHH + rb0)*32,
                        mp4 + (OFF4_WHH + rb1)*32, mp4 + (OFF4_EHH + rb1)*32,
                        vv4, u0, u1, ge, bew, eta_e, gw, eta_we, eta_w
                    );
                }
            }
            if (upd_ao) {
                const int B = 241;
                float b0=get_th(th4,B+0), b1=get_th(th4,B+1), b2=get_th(th4,B+2);
                float b3=get_th(th4,B+3), b4=get_th(th4,B+4);
                float ge = fast_tanh(get_th(th4,B+6));
                float gw = log_retention_gw(get_th(th4,B+7));
                float bew = 0.05f * get_th(th4,B+8);
                float eta_e = get_th(th4,B+9) + get_th(th4,B+10)*m1 + get_th(th4,B+11)*m2;
                float eta_we = get_th(th4,B+12)*m1 + get_th(th4,B+13)*m2;
                float eta_w = get_th(th4,B+14)*m1;
                float4 vv4[5];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 op = st4[k * 32];
                    vv4[k] = make_float4(
                        fmaf(b3, YC[4*k+0][lane], b4*op.x), fmaf(b3, YC[4*k+1][lane], b4*op.y),
                        fmaf(b3, YC[4*k+2][lane], b4*op.z), fmaf(b3, YC[4*k+3][lane], b4*op.w)
                    );
                }
                float4 op4 = st4[4 * 32];
                vv4[4] = make_float4(fmaf(b3, YC[16][lane], b4*op4.x), fmaf(b3, YC[17][lane], b4*op4.y), 0.0f, 0.0f);
                #pragma nounroll
                for (int i = 0; i < 6; i += 2) {
                    float u0 = b0*p_scr[(22+i)*32] + b1*YC[82+i][lane] + b2*p_scr[(16+i)*32];
                    float u1 = b0*p_scr[(22+i+1)*32] + b1*YC[82+i+1][lane] + b2*p_scr[(16+i+1)*32];
                    int rb0 = i * 5, rb1 = (i + 1) * 5;
                    fin_chk += soft_update_2rows_v4<5>(
                        mp4 + (OFF4_WAO + rb0)*32, mp4 + (OFF4_EAO + rb0)*32,
                        mp4 + (OFF4_WAO + rb1)*32, mp4 + (OFF4_EAO + rb1)*32,
                        vv4, u0, u1, ge, bew, eta_e, gw, eta_we, eta_w
                    );
                }
            }

            if (!is_finite_f32(fin_chk)) {
                diverged = true;
                ep_ret = -1.0e9f;
                break;
            }

            // 128-bit float4 store of persistent o_prev[18] & a_prev, a0, a1, a2!
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                st4[k * 32] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
            }
            st4[4 * 32] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);

            float4 t6 = th4[6*32], t7 = th4[7*32]; // 24..27, 28..31
            float g_a1 = fast_tanh(t6.w);
            float g_a2 = fast_tanh(t7.z);
            float act[6], a0v[6], a1v[6], a2v[6];
            #pragma unroll
            for (int i = 0; i < 6; ++i) {
                float ap = YC[82+i][lane], ca1 = YC[94+i][lane], ca2 = YC[100+i][lane];
                float a0n = p_scr[(16 + i) * 32];
                float ac = p_scr[(28 + i) * 32];
                act[i] = ac;
                a0v[i] = a0n;
                a1v[i] = fmaf(g_a1, ca1, fmaf(t7.x, ap, t7.y * a0n));
                a2v[i] = fmaf(g_a2, ca2, t7.w * ap);
            }
            st4[21*32] = make_float4(act[0], act[1], act[2], act[3]);
            st4[22*32] = make_float4(act[4], act[5], a0v[0], a0v[1]);
            st4[23*32] = make_float4(a0v[2], a0v[3], a0v[4], a0v[5]);
            st4[24*32] = make_float4(a1v[0], a1v[1], a1v[2], a1v[3]);
            st4[25*32] = make_float4(a1v[4], a1v[5], a2v[0], a2v[1]);
            st4[26*32] = make_float4(a2v[2], a2v[3], a2v[4], a2v[5]);
            done_pulse = 0.0f;

            // ---------------- Exact 5-Substep MuJoCo HalfCheetah-v4 Physics ----------------
            float x_before = qp[0];
            for (int sub = 0; sub < 5; ++sub) {
                hc_substep_cholesky_space(qp, qv, act, YC, p_scr, lane, pgs_iters);
            }
            float x_after = qp[0];
            float ctrl_cost = 0.0f;
            #pragma unroll
            for (int i = 0; i < 6; ++i) ctrl_cost = fmaf(act[i], act[i], ctrl_cost);
            float rew = (x_after - x_before) * 20.0f - 0.1f * ctrl_cost;
            if (!is_finite_f32(rew)) {
                diverged = true;
                ep_ret = -1.0e9f;
                break;
            }
            ep_ret += rew;
            prev_rew = rew;
        }
        A->out_ep_returns[lid * episodes + ep] = ep_ret;
    }
}
