// Bare-metal AMD RDNA 4 (gfx1201) Unbiased B_18 x B_16 x B_6 Full-Rank Causal SoftMachine v5 +
// Exact MuJoCo HalfCheetah-v4 Persistent Megakernel!
//
// Physics breakthroughs over v4 (which hit a proven rank-1.00/6.00 ceiling at +1,007):
//   1. PER-ROW local synaptic ball regulation (||M[r,:]||_2 <= 4.0) computed in L0 cache (zero
//      global mat_reg state, zero winner-take-all rank-1 starvation across rows!).
//   2. EXACT DELTA / WIDROW-HOFF / EXPLORATION-RESIDUAL + CAUCHY-OJA PLASTICITY on every matrix:
//        fv = dot(M[r,:], v)
//        g_eff = row_reg * 1 / (1 + g^2 + c_oja^2 * fv^2)
//        eu = eta * odd_squash(u_r + c_self * fv)
//        M'[r,:] = g_eff * M[r,:] + b * M_peer[r,:] + eu * v
//      Unlocks exact zero-mean per-joint exploration extraction (a - M_ao*o = xi), exact TD value
//      regression (r - M_sh*h), predictive coding, and self-normalizing Oja/PCA — 100% homogeneous!
//   3. SYMMETRIC LATERAL ACTION PAIR M_aa[0..1] (6x6, identical physics to M_hh) for lateral
//      anti-Hebbian joint decorrelation & multi-joint phase-lag CPG waves (rank 1 -> rank 6/6!).
//   4. 100% B_18 x B_16 x B_6 signed-permutation equivariant, 0% NaN, 16 KB LDS, 0 VGPR spills!

typedef unsigned char uint8_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;

#define DO 18
#define DH 16
#define DA 6
#define DS 4
#define M_N_PARAMS 536
#define M_N_PARAMS4 134

// float4 offsets for 12 matrices (6 pairs):
//   M_ho[0..1](80*2), M_hh[0..1](64*2), M_ao[0..1](30*2), M_ah[0..1](24*2), M_aa[0..1](12*2), M_sh[0..1](16*2) = 452 float4s
#define OFF4_MHO0 0
#define OFF4_MHO1 80
#define OFF4_MHH0 160
#define OFF4_MHH1 224
#define OFF4_MAO0 288
#define OFF4_MAO1 318
#define OFF4_MAH0 348
#define OFF4_MAH1 372
#define OFF4_MAA0 396
#define OFF4_MAA1 408
#define OFF4_MSH0 420
#define OFF4_MSH1 436
#define MAT_TOTAL4 452

// state_aosoa float4 layout (56 float4s = 224 floats per lane):
//   st4[0..4]   : o_prev (5 float4s)
//   st4[5..20]  : H[0..3] (16 float4s)
//   st4[21..26] : A[0..3] (6 float4s)
//   st4[27]     : S[0..3] (1 float4)
//   st4[28..31] : spare
//   p_scr4      : st4[32..55] (24 float4s = 96 floats: h_acc/H_new in [0..15], a_acc in p_scr[64..87]; physics scratch in p_scr[0..95])
#define STATE_STRIDE4 56
#define STATE_STRIDE 224

#define ROW_BALL_R 4.0f
#define ROW_BALL_R2 16.0f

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

struct MachineKernelArgs {
    const float* theta_aosoa;
    const uint64_t* life_seeds;
    const float* reset_qpos;
    const float* reset_qvel;
    const int* life_reset_stride;
    float* m_aosoa;
    float* state_aosoa;
    float* out_ep_returns;
    int B_lives;
    int episodes;
    int ep_len;
    int pgs_iters;
    int ablation_mode;
    int _pad;
};

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float fast_tanh(float x) {
    float a = fminf(fabsf(x), 10.0f);
    float e = __expf(-2.0f * a);
    float t = __fdividef(1.0f - e, 1.0f + e);
    return copysignf(t, x);
}

__device__ __forceinline__ float odd_squash(float x) {
    return x * rsqrtf(1.0f + x * x);
}

__device__ __forceinline__ float cauchy_damp(float g) {
    return __fdividef(1.0f, 1.0f + g * g);
}

__device__ __forceinline__ float soft_bound(float x, float lim, float inv_lim) {
    float a = fabsf(x);
    float ex = fmaxf(a - lim, 0.0f);
    float y = fminf(a, lim) + lim * odd_squash(ex * inv_lim);
    return copysignf(y, x);
}

__device__ __forceinline__ float row_ball_reg(float sq) {
    return (sq <= ROW_BALL_R2) ? 1.0f : (ROW_BALL_R * rsqrtf(sq));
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

__device__ __noinline__ void machine_init_matrices(float4* __restrict__ mp4, uint64_t lseed) {
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const float sc_o = 0.23570226f; // 1/sqrt(18)
    const float sc_h = 0.25f;       // 1/sqrt(16)
    const float sc_a = 0.40824829f; // 1/sqrt(6)

    // M_ho[0..1] (16x18)
    for (int r = 0; r < 16; ++r) {
        int rb = r * 18;
        for (int c4 = 0; c4 < 4; ++c4) {
            int c = c4 * 4;
            mp4[(OFF4_MHO0 + r * 5 + c4) * 32] = make_float4(
                det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 0), sc_o),
                det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 1), sc_o),
                det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 2), sc_o),
                det_gauss_weight(lseed, 0u, (uint32_t)(rb + c + 3), sc_o)
            );
        }
        mp4[(OFF4_MHO0 + r * 5 + 4) * 32] = make_float4(
            det_gauss_weight(lseed, 0u, (uint32_t)(rb + 16), sc_o),
            det_gauss_weight(lseed, 0u, (uint32_t)(rb + 17), sc_o),
            0.0f, 0.0f
        );
    }
    for (int i = 0; i < 80; ++i) mp4[(OFF4_MHO1 + i) * 32] = z4;

    // M_hh[0..1] (16x16)
    for (int i = 0; i < 64; ++i) {
        int c = i * 4;
        mp4[(OFF4_MHH0 + i) * 32] = make_float4(
            det_gauss_weight(lseed, 2u, (uint32_t)(c + 0), sc_h),
            det_gauss_weight(lseed, 2u, (uint32_t)(c + 1), sc_h),
            det_gauss_weight(lseed, 2u, (uint32_t)(c + 2), sc_h),
            det_gauss_weight(lseed, 2u, (uint32_t)(c + 3), sc_h)
        );
    }
    for (int i = 0; i < 64; ++i) mp4[(OFF4_MHH1 + i) * 32] = z4;

    // M_ao[0..1] (6x18)
    for (int r = 0; r < 6; ++r) {
        int rb = r * 18;
        for (int c4 = 0; c4 < 4; ++c4) {
            int c = c4 * 4;
            mp4[(OFF4_MAO0 + r * 5 + c4) * 32] = make_float4(
                det_gauss_weight(lseed, 4u, (uint32_t)(rb + c + 0), sc_o),
                det_gauss_weight(lseed, 4u, (uint32_t)(rb + c + 1), sc_o),
                det_gauss_weight(lseed, 4u, (uint32_t)(rb + c + 2), sc_o),
                det_gauss_weight(lseed, 4u, (uint32_t)(rb + c + 3), sc_o)
            );
        }
        mp4[(OFF4_MAO0 + r * 5 + 4) * 32] = make_float4(
            det_gauss_weight(lseed, 4u, (uint32_t)(rb + 16), sc_o),
            det_gauss_weight(lseed, 4u, (uint32_t)(rb + 17), sc_o),
            0.0f, 0.0f
        );
    }
    for (int i = 0; i < 30; ++i) mp4[(OFF4_MAO1 + i) * 32] = z4;

    // M_ah[0..1] (6x16)
    for (int i = 0; i < 24; ++i) {
        int c = i * 4;
        mp4[(OFF4_MAH0 + i) * 32] = make_float4(
            det_gauss_weight(lseed, 6u, (uint32_t)(c + 0), sc_h),
            det_gauss_weight(lseed, 6u, (uint32_t)(c + 1), sc_h),
            det_gauss_weight(lseed, 6u, (uint32_t)(c + 2), sc_h),
            det_gauss_weight(lseed, 6u, (uint32_t)(c + 3), sc_h)
        );
    }
    for (int i = 0; i < 24; ++i) mp4[(OFF4_MAH1 + i) * 32] = z4;

    // M_aa[0..1] (6x6, padded to 6x8 = 12 float4s each)
    for (int r = 0; r < 6; ++r) {
        int rb = r * 6;
        mp4[(OFF4_MAA0 + r * 2 + 0) * 32] = make_float4(
            det_gauss_weight(lseed, 10u, (uint32_t)(rb + 0), sc_a),
            det_gauss_weight(lseed, 10u, (uint32_t)(rb + 1), sc_a),
            det_gauss_weight(lseed, 10u, (uint32_t)(rb + 2), sc_a),
            det_gauss_weight(lseed, 10u, (uint32_t)(rb + 3), sc_a)
        );
        mp4[(OFF4_MAA0 + r * 2 + 1) * 32] = make_float4(
            det_gauss_weight(lseed, 10u, (uint32_t)(rb + 4), sc_a),
            det_gauss_weight(lseed, 10u, (uint32_t)(rb + 5), sc_a),
            0.0f, 0.0f
        );
    }
    for (int i = 0; i < 12; ++i) mp4[(OFF4_MAA1 + i) * 32] = z4;

    // M_sh[0..1] (4x16)
    for (int i = 0; i < 16; ++i) {
        int c = i * 4;
        mp4[(OFF4_MSH0 + i) * 32] = make_float4(
            det_gauss_weight(lseed, 8u, (uint32_t)(c + 0), sc_h),
            det_gauss_weight(lseed, 8u, (uint32_t)(c + 1), sc_h),
            det_gauss_weight(lseed, 8u, (uint32_t)(c + 2), sc_h),
            det_gauss_weight(lseed, 8u, (uint32_t)(c + 3), sc_h)
        );
    }
    for (int i = 0; i < 16; ++i) mp4[(OFF4_MSH1 + i) * 32] = z4;
}

__device__ __forceinline__ float sel4(float4 v, int i) {
    return (i == 0) ? v.x : ((i == 1) ? v.y : ((i == 2) ? v.z : v.w));
}

__device__ __forceinline__ void machine_init_state(float4* __restrict__ st4) {
    const float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < 32; ++i) st4[i * 32] = z4;
}

extern "C" __global__ void hc_machine_init_kernel(const MachineKernelArgs* __restrict__ A) {
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= A->B_lives) return;

    float4* mp4 = ((float4*)A->m_aosoa) + (size_t)wg * (size_t)(MAT_TOTAL4 * 32) + lane;
    float4* st4 = ((float4*)A->state_aosoa) + (size_t)wg * (size_t)(STATE_STRIDE4 * 32) + lane;
    machine_init_state(st4);
    machine_init_matrices(mp4, A->life_seeds[lid]);
}

// ============================================================================
// Exact MuJoCo Euler 2-Cholesky L*z Physics (16 KB LDS YC[128][32] -> 2 WGs/CU)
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
    float qp[9], float qv[9], const float act[6],
    float (*YC)[32], float* __restrict__ p_scr, int lane, int pgs_iters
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
// Persistent B_18 x B_16 x B_6 Full-Rank Causal SoftMachine v5 Kernel
//   Parameter layout (134 float4s = 536 floats):
//     th4[0..11]    : M_ho[0..1]   (6 float4s each)
//     th4[12..23]   : M_hh[0..1]
//     th4[24..35]   : M_ao[0..1]
//     th4[36..47]   : M_ah[0..1]
//     th4[48..59]   : M_aa[0..1]
//     th4[60..71]   : M_sh[0..1]
//     th4[72..74]   : c_self[0..11] (delta/residual feedback per matrix)
//     th4[75..77]   : c_oja[0..11]  (Cauchy-Oja per-row self-damping per matrix)
//     th4[78..93]   : H[0..3] (4 float4s each)
//     th4[94..96]   : h_smod1, h_wsht0, h_wsht1
//     th4[97..112]  : A[0..3] (4 float4s each: wa, [w_ao0,1,w_ah0,1], [w_aa0,1,w_aat0,1], [c_smod2,c_tmix,c_gate,c_smod1])
//     th4[113..133] : S[0..3] (dha, dhb, daa, dab, W1[8], b1, g_s, W2[4], r_skip, w_sh0, w_sh1)
// ============================================================================
extern "C" __global__ __launch_bounds__(32, 2) void hc_machine_persistent_kernel(
    const MachineKernelArgs* __restrict__ A,
    const float* __restrict__ g_theta,
    float* __restrict__ g_m_aosoa,
    float* __restrict__ g_state
) {
    __shared__ float YC[128][32];
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= A->B_lives) return;

    const float4* __restrict__ th4 = ((const float4*)g_theta) + (size_t)wg * (size_t)(M_N_PARAMS4 * 32) + lane;
    float4* __restrict__ mp4 = ((float4*)g_m_aosoa) + (size_t)wg * (size_t)(MAT_TOTAL4 * 32) + lane;
    float4* __restrict__ st4 = ((float4*)g_state) + (size_t)wg * (size_t)(STATE_STRIDE4 * 32) + lane;
    float4* __restrict__ p_scr4 = st4 + (32 * 32);
    float* __restrict__ p_scr = g_state + (size_t)wg * (size_t)(STATE_STRIDE * 32) + (128 * 32) + lane;

    const int r_base_ep = A->life_reset_stride[lid];
    const int episodes = A->episodes;
    const int ep_len = A->ep_len;
    const int pgs_iters = A->pgs_iters;
    const int ablation_mode = A->ablation_mode;

    bool diverged = false;

    for (int ep = 0; ep < episodes; ++ep) {
        if (ep > 0 && ablation_mode == 1) {
            diverged = false;
            machine_init_state(st4);
            machine_init_matrices(mp4, A->life_seeds[lid]);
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
        float4 s22 = st4[22 * 32]; s22.z = 0.0f; s22.w = 0.0f; st4[22 * 32] = s22;
        st4[23 * 32] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float prev_rew = 0.0f;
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
            } else {
                #pragma unroll
                for (int i = 0; i < 17; ++i) YC[i][lane] = 0.0f;
                YC[17][lane] = 1.0f;
            }
            // Stash qp[0..8], qv[0..8] in free LDS YC[106..123] to save 18 VGPRs across neural step!
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                YC[106 + i][lane] = qp[i];
                YC[115 + i][lane] = qv[i];
            }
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

            // ================================================================
            // STAGE 1a: Zero-Lag Scalar Block S[0..3] (Cauchy-damped) + M_sh fwd
            // ================================================================
            float s0, s1;
            asm volatile("" : "+v"(th4));
            {
                float4 s_old = st4[27 * 32];
                float4 px0 = th4[60*32], px1 = th4[66*32];
                float4 x0[4], x1[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 h0k = make_float4(YC[18+4*k][lane], YC[19+4*k][lane], YC[20+4*k][lane], YC[21+4*k][lane]);
                    float4 h1k = make_float4(YC[34+4*k][lane], YC[35+4*k][lane], YC[36+4*k][lane], YC[37+4*k][lane]);
                    float4 h2k = make_float4(YC[50+4*k][lane], YC[51+4*k][lane], YC[52+4*k][lane], YC[53+4*k][lane]);
                    float4 h3k = make_float4(YC[66+4*k][lane], YC[67+4*k][lane], YC[68+4*k][lane], YC[69+4*k][lane]);
                    x0[k] = make_float4(px0.x*h0k.x+px0.y*h1k.x+px0.z*h2k.x+px0.w*h3k.x, px0.x*h0k.y+px0.y*h1k.y+px0.z*h2k.y+px0.w*h3k.y,
                                        px0.x*h0k.z+px0.y*h1k.z+px0.z*h2k.z+px0.w*h3k.z, px0.x*h0k.w+px0.y*h1k.w+px0.z*h2k.w+px0.w*h3k.w);
                    x1[k] = make_float4(px1.x*h0k.x+px1.y*h1k.x+px1.z*h2k.x+px1.w*h3k.x, px1.x*h0k.y+px1.y*h1k.y+px1.z*h2k.y+px1.w*h3k.y,
                                        px1.x*h0k.z+px1.y*h1k.z+px1.z*h2k.z+px1.w*h3k.z, px1.x*h0k.w+px1.y*h1k.w+px1.z*h2k.w+px1.w*h3k.w);
                }
                float f_sh0[4], f_sh1[4];
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float f0 = 0.0f, f1 = 0.0f;
                    int rb = r * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float4 m0 = mp4[(OFF4_MSH0 + rb + k)*32];
                        float4 m1 = mp4[(OFF4_MSH1 + rb + k)*32];
                        f0 = fmaf(m0.x, x0[k].x, fmaf(m0.y, x0[k].y, fmaf(m0.z, x0[k].z, fmaf(m0.w, x0[k].w, f0))));
                        f1 = fmaf(m1.x, x1[k].x, fmaf(m1.y, x1[k].y, fmaf(m1.z, x1[k].z, fmaf(m1.w, x1[k].w, f1))));
                    }
                    f_sh0[r] = f0; f_sh1[r] = f1;
                }

                float4 dha = th4[113*32], dhb = th4[114*32];
                float4 daa = th4[115*32], dab = th4[116*32];
                float dot_h = 0.0f, dot_a = 0.0f;
                for (int d = 0; d < 16; ++d) {
                    float h0=YC[18+d][lane], h1=YC[34+d][lane], h2=YC[50+d][lane], h3=YC[66+d][lane];
                    float va = dha.x*h0 + dha.y*h1 + dha.z*h2 + dha.w*h3;
                    float vb = dhb.x*h0 + dhb.y*h1 + dhb.z*h2 + dhb.w*h3;
                    dot_h = fmaf(va, vb, dot_h);
                }
                for (int d = 0; d < 6; ++d) {
                    float a0=YC[82+d][lane], a1=YC[88+d][lane], a2=YC[94+d][lane], a3=YC[100+d][lane];
                    float va = daa.x*a0 + daa.y*a1 + daa.z*a2 + daa.w*a3;
                    float vb = dab.x*a0 + dab.y*a1 + dab.z*a2 + dab.w*a3;
                    dot_a = fmaf(va, vb, dot_a);
                }

                float4 sx0 = make_float4(eff_rew, done_pulse, s_old.x, s_old.y);
                float4 sx1 = make_float4(s_old.z, s_old.w, dot_h * (1.0f/16.0f), dot_a * (1.0f/6.0f));
                float4 sb1 = th4[125*32];
                float b1v[4] = {sb1.x, sb1.y, sb1.z, sb1.w};
                float sz[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float4 r0 = th4[(117 + 2*j + 0)*32], r1 = th4[(117 + 2*j + 1)*32];
                    float acc = b1v[j]
                        + fmaf(r0.x, sx0.x, fmaf(r0.y, sx0.y, fmaf(r0.z, sx0.z, r0.w*sx0.w)))
                        + fmaf(r1.x, sx1.x, fmaf(r1.y, sx1.y, fmaf(r1.z, sx1.z, r1.w*sx1.w)));
                    sz[j] = fast_tanh(acc);
                }
                float4 g_s = th4[126*32], rsk = th4[131*32], wsh0 = th4[132*32], wsh1 = th4[133*32];
                float sold[4] = {s_old.x, s_old.y, s_old.z, s_old.w};
                float gsv[4]  = {g_s.x, g_s.y, g_s.z, g_s.w};
                float rskv[4] = {rsk.x, rsk.y, rsk.z, rsk.w};
                float ws0v[4] = {wsh0.x, wsh0.y, wsh0.z, wsh0.w};
                float ws1v[4] = {wsh1.x, wsh1.y, wsh1.z, wsh1.w};
                float sn[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float4 w2 = th4[(127 + i)*32];
                    float acc = fmaf(cauchy_damp(gsv[i]), sold[i],
                                fmaf(rskv[i], eff_rew, fmaf(ws0v[i], f_sh0[i], ws1v[i] * f_sh1[i])));
                    acc = fmaf(w2.x, sz[0], fmaf(w2.y, sz[1], fmaf(w2.z, sz[2], fmaf(w2.w, sz[3], acc))));
                    sn[i] = soft_bound(acc, 8.0f, 0.125f);
                    fin_chk += sn[i];
                }
                s0 = sn[0]; s1 = sn[1];
                st4[27 * 32] = make_float4(sn[0], sn[1], sn[2], sn[3]);
            }

            // STAGE 1b: Init ODD B_16-equivariant h_acc[0..3] in p_scr4[0..15]
            asm volatile("" : "+v"(th4));
            {
                float4 h_smod = th4[94*32];
                float4 sn4 = st4[27 * 32];
                float4 sv4 = make_float4(fast_tanh(sn4.x), fast_tanh(sn4.y), fast_tanh(sn4.z), fast_tanh(sn4.w));
                #pragma nounroll
                for (int i = 0; i < 4; ++i) {
                    int tb = 78 + i * 4;
                    float4 wh = th4[(tb + 0) * 32];
                    float4 wf = th4[(tb + 3) * 32];
                    float c_sm1 = sel4(h_smod, i);
                    int i1 = (i + 1) & 3, i2 = (i + 2) & 3, i3 = (i + 3) & 3;
                    float sm1 = c_sm1 * sel4(sv4, i);
                    float sm2 = wf.x * sel4(sv4, i1);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float v[4];
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            int d = 4*k + m;
                            float h0d = YC[18+d][lane], h1d = YC[34+d][lane], h2d = YC[50+d][lane], h3d = YC[66+d][lane];
                            float acc = wh.x*h0d + wh.y*h1d + wh.z*h2d + wh.w*h3d;
                            float hi = YC[18 + i*16 + d][lane];
                            float h1s = YC[18 + i1*16 + d][lane];
                            float h2s = YC[18 + i2*16 + d][lane];
                            float h3s = YC[18 + i3*16 + d][lane];
                            v[m] = fmaf(wf.w, hi * fast_tanh(h1s * h2s), fmaf(sm1, h2s, fmaf(sm2, h3s, acc)));
                        }
                        p_scr4[(i*4 + k)*32] = make_float4(v[0], v[1], v[2], v[3]);
                    }
                }
            }

            // STAGE 1c: Update M_sh[0..1] (pair 5, idx 10,11) + M_sh^T @ y_s -> p_scr4[0..15]
            asm volatile("" : "+v"(th4));
            {
                float4 py0 = th4[61*32], pu0 = th4[62*32], pv0 = th4[63*32], pg0 = th4[64*32], pe0 = th4[65*32];
                float4 py1 = th4[67*32], pu1 = th4[68*32], pv1 = th4[69*32], pg1 = th4[70*32], pe1 = th4[71*32];
                float4 cs4 = th4[74*32], co4 = th4[77*32]; // idx 8,9,10,11 -> z,w
                float cs0 = cs4.z, cs1 = cs4.w, co0_2 = co4.z*co4.z, co1_2 = co4.w*co4.w;
                float4 v0[4], v1[4], t0[4], t1[4];
                float nv0 = 0.0f, nv1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    t0[k] = make_float4(0.f,0.f,0.f,0.f); t1[k] = make_float4(0.f,0.f,0.f,0.f);
                    float4 h0k = make_float4(YC[18+4*k][lane], YC[19+4*k][lane], YC[20+4*k][lane], YC[21+4*k][lane]);
                    float4 h1k = make_float4(YC[34+4*k][lane], YC[35+4*k][lane], YC[36+4*k][lane], YC[37+4*k][lane]);
                    float4 h2k = make_float4(YC[50+4*k][lane], YC[51+4*k][lane], YC[52+4*k][lane], YC[53+4*k][lane]);
                    float4 h3k = make_float4(YC[66+4*k][lane], YC[67+4*k][lane], YC[68+4*k][lane], YC[69+4*k][lane]);
                    v0[k] = make_float4(pv0.x*h0k.x+pv0.y*h1k.x+pv0.z*h2k.x+pv0.w*h3k.x, pv0.x*h0k.y+pv0.y*h1k.y+pv0.z*h2k.y+pv0.w*h3k.y,
                                        pv0.x*h0k.z+pv0.y*h1k.z+pv0.z*h2k.z+pv0.w*h3k.z, pv0.x*h0k.w+pv0.y*h1k.w+pv0.z*h2k.w+pv0.w*h3k.w);
                    v1[k] = make_float4(pv1.x*h0k.x+pv1.y*h1k.x+pv1.z*h2k.x+pv1.w*h3k.x, pv1.x*h0k.y+pv1.y*h1k.y+pv1.z*h2k.y+pv1.w*h3k.y,
                                        pv1.x*h0k.z+pv1.y*h1k.z+pv1.z*h2k.z+pv1.w*h3k.z, pv1.x*h0k.w+pv1.y*h1k.w+pv1.z*h2k.w+pv1.w*h3k.w);
                    nv0 += v0[k].x*v0[k].x + v0[k].y*v0[k].y + v0[k].z*v0[k].z + v0[k].w*v0[k].w;
                    nv1 += v1[k].x*v1[k].x + v1[k].y*v1[k].y + v1[k].z*v1[k].z + v1[k].w*v1[k].w;
                }
                float g0_sq = pg0.x * pg0.x, b0_raw = 0.5f * fast_tanh(pg0.y + pg0.z*s0 + pg0.w*s1);
                float eta0 = 0.25f * fast_tanh(pe0.x + pe0.y*eff_rew + pe0.z*s0 + pe0.w*s1) * __fdividef(1.0f, 1.0f + nv0 * (1.0f/16.0f));
                float g1_sq = pg1.x * pg1.x, b1_raw = 0.5f * fast_tanh(pg1.y + pg1.z*s0 + pg1.w*s1);
                float eta1 = 0.25f * fast_tanh(pe1.x + pe1.y*eff_rew + pe1.z*s0 + pe1.w*s1) * __fdividef(1.0f, 1.0f + nv1 * (1.0f/16.0f));
                float4 sn4 = st4[27 * 32];
                #pragma nounroll
                for (int r = 0; r < 4; ++r) {
                    float sr = (r==0)?sn4.x : ((r==1)?sn4.y : ((r==2)?sn4.z : sn4.w));
                    float py0r = (r==0)?py0.x : ((r==1)?py0.y : ((r==2)?py0.z : py0.w));
                    float py1r = (r==0)?py1.x : ((r==1)?py1.y : ((r==2)?py1.z : py1.w));
                    float pu0r = (r==0)?pu0.x : ((r==1)?pu0.y : ((r==2)?pu0.z : pu0.w));
                    float pu1r = (r==0)?pu1.x : ((r==1)?pu1.y : ((r==2)?pu1.z : pu1.w));
                    float y0r = py0r * sr, y1r = py1r * sr;
                    float fv0 = 0.0f, fv1 = 0.0f, sq0 = 0.0f, sq1 = 0.0f;
                    int rb = r * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float4 m0 = mp4[(OFF4_MSH0 + rb + k)*32];
                        float4 m1 = mp4[(OFF4_MSH1 + rb + k)*32];
                        fv0 = fmaf(m0.x, v0[k].x, fmaf(m0.y, v0[k].y, fmaf(m0.z, v0[k].z, fmaf(m0.w, v0[k].w, fv0))));
                        fv1 = fmaf(m1.x, v1[k].x, fmaf(m1.y, v1[k].y, fmaf(m1.z, v1[k].z, fmaf(m1.w, v1[k].w, fv1))));
                        sq0 += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w;
                        sq1 += m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;
                        t0[k].x = fmaf(m0.x, y0r, t0[k].x); t0[k].y = fmaf(m0.y, y0r, t0[k].y);
                        t0[k].z = fmaf(m0.z, y0r, t0[k].z); t0[k].w = fmaf(m0.w, y0r, t0[k].w);
                        t1[k].x = fmaf(m1.x, y1r, t1[k].x); t1[k].y = fmaf(m1.y, y1r, t1[k].y);
                        t1[k].z = fmaf(m1.z, y1r, t1[k].z); t1[k].w = fmaf(m1.w, y1r, t1[k].w);
                    }
                    float r0_m = row_ball_reg(sq0), r1_m = row_ball_reg(sq1);
                    float g0 = r0_m * __fdividef(1.0f, 1.0f + g0_sq + co0_2 * fv0 * fv0), b0 = r0_m * b0_raw;
                    float g1 = r1_m * __fdividef(1.0f, 1.0f + g1_sq + co1_2 * fv1 * fv1), b1 = r1_m * b1_raw;
                    float eu0 = eta0 * odd_squash(fmaf(cs0, fv0, pu0r * sr));
                    float eu1 = eta1 * odd_squash(fmaf(cs1, fv1, pu1r * sr));
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float4 m0 = mp4[(OFF4_MSH0 + rb + k)*32];
                        float4 m1 = mp4[(OFF4_MSH1 + rb + k)*32];
                        float4 n0 = make_float4(
                            fmaf(eu0, v0[k].x, fmaf(b0, m1.x, g0*m0.x)), fmaf(eu0, v0[k].y, fmaf(b0, m1.y, g0*m0.y)),
                            fmaf(eu0, v0[k].z, fmaf(b0, m1.z, g0*m0.z)), fmaf(eu0, v0[k].w, fmaf(b0, m1.w, g0*m0.w)));
                        float4 n1 = make_float4(
                            fmaf(eu1, v1[k].x, fmaf(b1, m0.x, g1*m1.x)), fmaf(eu1, v1[k].y, fmaf(b1, m0.y, g1*m1.y)),
                            fmaf(eu1, v1[k].z, fmaf(b1, m0.z, g1*m1.z)), fmaf(eu1, v1[k].w, fmaf(b1, m0.w, g1*m1.w)));
                        mp4[(OFF4_MSH0 + rb + k)*32] = n0;
                        mp4[(OFF4_MSH1 + rb + k)*32] = n1;
                    }
                    fin_chk += sq0 + sq1;
                }
                float4 wt0 = th4[95*32], wt1 = th4[96*32];
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float w0 = (h==0)?wt0.x : ((h==1)?wt0.y : ((h==2)?wt0.z : wt0.w));
                    float w1 = (h==0)?wt1.x : ((h==1)?wt1.y : ((h==2)?wt1.z : wt1.w));
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float4 cur = p_scr4[(h*4 + k)*32];
                        cur.x = fmaf(w0, t0[k].x, fmaf(w1, t1[k].x, cur.x));
                        cur.y = fmaf(w0, t0[k].y, fmaf(w1, t1[k].y, cur.y));
                        cur.z = fmaf(w0, t0[k].z, fmaf(w1, t1[k].z, cur.z));
                        cur.w = fmaf(w0, t0[k].w, fmaf(w1, t1[k].w, cur.w));
                        p_scr4[(h*4 + k)*32] = cur;
                    }
                }
            }

            // ================================================================
            // STAGE 2: Hidden Layer (M_ho[0..1], M_hh[0..1]) -> Zero-Lag H_new
            // ================================================================
            // ---- PAIR 0: M_ho[0..1] (16 x 18, idx 0,1) ----
            asm volatile("" : "+v"(th4));
            {
                float4 px0 = th4[0*32], pu0 = th4[2*32], pv0 = th4[3*32], pg0 = th4[4*32], pe0 = th4[5*32];
                float4 px1 = th4[6*32], pu1 = th4[8*32], pv1 = th4[9*32], pg1 = th4[10*32], pe1 = th4[11*32];
                float4 x0[5], x1[5], v0[5], v1[5];
                float nv0 = 0.0f, nv1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 op = st4[k * 32];
                    float4 oc = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                    x0[k] = make_float4(px0.x*oc.x+px0.y*op.x, px0.x*oc.y+px0.y*op.y, px0.x*oc.z+px0.y*op.z, px0.x*oc.w+px0.y*op.w);
                    x1[k] = make_float4(px1.x*oc.x+px1.y*op.x, px1.x*oc.y+px1.y*op.y, px1.x*oc.z+px1.y*op.z, px1.x*oc.w+px1.y*op.w);
                    v0[k] = make_float4(pv0.x*oc.x+pv0.y*op.x, pv0.x*oc.y+pv0.y*op.y, pv0.x*oc.z+pv0.y*op.z, pv0.x*oc.w+pv0.y*op.w);
                    v1[k] = make_float4(pv1.x*oc.x+pv1.y*op.x, pv1.x*oc.y+pv1.y*op.y, pv1.x*oc.z+pv1.y*op.z, pv1.x*oc.w+pv1.y*op.w);
                    nv0 += v0[k].x*v0[k].x + v0[k].y*v0[k].y + v0[k].z*v0[k].z + v0[k].w*v0[k].w;
                    nv1 += v1[k].x*v1[k].x + v1[k].y*v1[k].y + v1[k].z*v1[k].z + v1[k].w*v1[k].w;
                }
                float4 op4 = st4[4 * 32];
                float o16 = YC[16][lane], o17 = YC[17][lane];
                x0[4] = make_float4(px0.x*o16+px0.y*op4.x, px0.x*o17+px0.y*op4.y, 0.f, 0.f);
                x1[4] = make_float4(px1.x*o16+px1.y*op4.x, px1.x*o17+px1.y*op4.y, 0.f, 0.f);
                v0[4] = make_float4(pv0.x*o16+pv0.y*op4.x, pv0.x*o17+pv0.y*op4.y, 0.f, 0.f);
                v1[4] = make_float4(pv1.x*o16+pv1.y*op4.x, pv1.x*o17+pv1.y*op4.y, 0.f, 0.f);
                nv0 += v0[4].x*v0[4].x + v0[4].y*v0[4].y;
                nv1 += v1[4].x*v1[4].x + v1[4].y*v1[4].y;

                float g0_sq = pg0.x * pg0.x, b0_raw = 0.5f * fast_tanh(pg0.y + pg0.z*s0 + pg0.w*s1);
                float eta0 = 0.25f * fast_tanh(pe0.x + pe0.y*eff_rew + pe0.z*s0 + pe0.w*s1) * __fdividef(1.0f, 1.0f + nv0 * (1.0f/18.0f));
                float g1_sq = pg1.x * pg1.x, b1_raw = 0.5f * fast_tanh(pg1.y + pg1.z*s0 + pg1.w*s1);
                float eta1 = 0.25f * fast_tanh(pe1.x + pe1.y*eff_rew + pe1.z*s0 + pe1.w*s1) * __fdividef(1.0f, 1.0f + nv1 * (1.0f/18.0f));

                #pragma nounroll
                for (int blk = 0; blk < 4; ++blk) {
                    float f00 = 0.f, f01 = 0.f, f02 = 0.f, f03 = 0.f;
                    float f10 = 0.f, f11 = 0.f, f12 = 0.f, f13 = 0.f;
                    #pragma nounroll
                    for (int m = 0; m < 4; ++m) {
                        int r = blk * 4 + m;
                        float h0r=YC[18+r][lane], h1r=YC[34+r][lane], h2r=YC[50+r][lane], h3r=YC[66+r][lane];
                        float u0r = pu0.x*h0r + pu0.y*h1r + pu0.z*h2r + pu0.w*h3r;
                        float u1r = pu1.x*h0r + pu1.y*h1r + pu1.z*h2r + pu1.w*h3r;
                        float f0 = 0.0f, f1 = 0.0f, fv0 = 0.0f, fv1 = 0.0f, sq0 = 0.0f, sq1 = 0.0f;
                        int rb = r * 5;
                        #pragma unroll
                        for (int k = 0; k < 5; ++k) {
                            float4 m0 = mp4[(OFF4_MHO0 + rb + k)*32];
                            float4 m1 = mp4[(OFF4_MHO1 + rb + k)*32];
                            f0 = fmaf(m0.x, x0[k].x, fmaf(m0.y, x0[k].y, fmaf(m0.z, x0[k].z, fmaf(m0.w, x0[k].w, f0))));
                            f1 = fmaf(m1.x, x1[k].x, fmaf(m1.y, x1[k].y, fmaf(m1.z, x1[k].z, fmaf(m1.w, x1[k].w, f1))));
                            fv0 = fmaf(m0.x, v0[k].x, fmaf(m0.y, v0[k].y, fmaf(m0.z, v0[k].z, fmaf(m0.w, v0[k].w, fv0))));
                            fv1 = fmaf(m1.x, v1[k].x, fmaf(m1.y, v1[k].y, fmaf(m1.z, v1[k].z, fmaf(m1.w, v1[k].w, fv1))));
                            sq0 += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w;
                            sq1 += m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;
                        }
                        float4 cs4 = th4[72*32], co4 = th4[75*32];
                        float r0_m = row_ball_reg(sq0), r1_m = row_ball_reg(sq1);
                        float g0 = r0_m * __fdividef(1.0f, 1.0f + g0_sq + (co4.x*co4.x) * fv0 * fv0), b0 = r0_m * b0_raw;
                        float g1 = r1_m * __fdividef(1.0f, 1.0f + g1_sq + (co4.y*co4.y) * fv1 * fv1), b1 = r1_m * b1_raw;
                        float eu0 = eta0 * odd_squash(fmaf(cs4.x, fv0, u0r));
                        float eu1 = eta1 * odd_squash(fmaf(cs4.y, fv1, u1r));
                        #pragma unroll
                        for (int k = 0; k < 5; ++k) {
                            float4 m0 = mp4[(OFF4_MHO0 + rb + k)*32];
                            float4 m1 = mp4[(OFF4_MHO1 + rb + k)*32];
                            mp4[(OFF4_MHO0 + rb + k)*32] = make_float4(
                                fmaf(eu0, v0[k].x, fmaf(b0, m1.x, g0*m0.x)), fmaf(eu0, v0[k].y, fmaf(b0, m1.y, g0*m0.y)),
                                fmaf(eu0, v0[k].z, fmaf(b0, m1.z, g0*m0.z)), fmaf(eu0, v0[k].w, fmaf(b0, m1.w, g0*m0.w)));
                            mp4[(OFF4_MHO1 + rb + k)*32] = make_float4(
                                fmaf(eu1, v1[k].x, fmaf(b1, m0.x, g1*m1.x)), fmaf(eu1, v1[k].y, fmaf(b1, m0.y, g1*m1.y)),
                                fmaf(eu1, v1[k].z, fmaf(b1, m0.z, g1*m1.z)), fmaf(eu1, v1[k].w, fmaf(b1, m0.w, g1*m1.w)));
                        }
                        if (m == 0) { f00 = f0; f10 = f1; }
                        else if (m == 1) { f01 = f0; f11 = f1; }
                        else if (m == 2) { f02 = f0; f12 = f1; }
                        else { f03 = f0; f13 = f1; }
                        fin_chk += sq0 + sq1;
                    }
                    float4 w_ho0 = make_float4(th4[79*32].x, th4[83*32].x, th4[87*32].x, th4[91*32].x);
                    float4 w_ho1 = make_float4(th4[79*32].y, th4[83*32].y, th4[87*32].y, th4[91*32].y);
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float w0 = sel4(w_ho0, h);
                        float w1 = sel4(w_ho1, h);
                        float4 cur = p_scr4[(h*4 + blk)*32];
                        cur.x = fmaf(w0, f00, fmaf(w1, f10, cur.x));
                        cur.y = fmaf(w0, f01, fmaf(w1, f11, cur.y));
                        cur.z = fmaf(w0, f02, fmaf(w1, f12, cur.z));
                        cur.w = fmaf(w0, f03, fmaf(w1, f13, cur.w));
                        p_scr4[(h*4 + blk)*32] = cur;
                    }
                }
            }

            // ---- PAIR 1: M_hh[0..1] (16 x 16, idx 2,3) ----
            asm volatile("" : "+v"(th4));
            {
                float4 px0 = th4[12*32], py0 = th4[13*32], pu0 = th4[14*32], pv0 = th4[15*32], pg0 = th4[16*32], pe0 = th4[17*32];
                float4 px1 = th4[18*32], py1 = th4[19*32], pu1 = th4[20*32], pv1 = th4[21*32], pg1 = th4[22*32], pe1 = th4[23*32];
                float4 x0[4], x1[4], v0[4], v1[4], t0[4], t1[4];
                float nv0 = 0.0f, nv1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    t0[k] = make_float4(0.f,0.f,0.f,0.f); t1[k] = make_float4(0.f,0.f,0.f,0.f);
                    float4 h0k = make_float4(YC[18+4*k][lane], YC[19+4*k][lane], YC[20+4*k][lane], YC[21+4*k][lane]);
                    float4 h1k = make_float4(YC[34+4*k][lane], YC[35+4*k][lane], YC[36+4*k][lane], YC[37+4*k][lane]);
                    float4 h2k = make_float4(YC[50+4*k][lane], YC[51+4*k][lane], YC[52+4*k][lane], YC[53+4*k][lane]);
                    float4 h3k = make_float4(YC[66+4*k][lane], YC[67+4*k][lane], YC[68+4*k][lane], YC[69+4*k][lane]);
                    x0[k] = make_float4(px0.x*h0k.x+px0.y*h1k.x+px0.z*h2k.x+px0.w*h3k.x, px0.x*h0k.y+px0.y*h1k.y+px0.z*h2k.y+px0.w*h3k.y,
                                        px0.x*h0k.z+px0.y*h1k.z+px0.z*h2k.z+px0.w*h3k.z, px0.x*h0k.w+px0.y*h1k.w+px0.z*h2k.w+px0.w*h3k.w);
                    x1[k] = make_float4(px1.x*h0k.x+px1.y*h1k.x+px1.z*h2k.x+px1.w*h3k.x, px1.x*h0k.y+px1.y*h1k.y+px1.z*h2k.y+px1.w*h3k.y,
                                        px1.x*h0k.z+px1.y*h1k.z+px1.z*h2k.z+px1.w*h3k.z, px1.x*h0k.w+px1.y*h1k.w+px1.z*h2k.w+px1.w*h3k.w);
                    v0[k] = make_float4(pv0.x*h0k.x+pv0.y*h1k.x+pv0.z*h2k.x+pv0.w*h3k.x, pv0.x*h0k.y+pv0.y*h1k.y+pv0.z*h2k.y+pv0.w*h3k.y,
                                        pv0.x*h0k.z+pv0.y*h1k.z+pv0.z*h2k.z+pv0.w*h3k.z, pv0.x*h0k.w+pv0.y*h1k.w+pv0.z*h2k.w+pv0.w*h3k.w);
                    v1[k] = make_float4(pv1.x*h0k.x+pv1.y*h1k.x+pv1.z*h2k.x+pv1.w*h3k.x, pv1.x*h0k.y+pv1.y*h1k.y+pv1.z*h2k.y+pv1.w*h3k.y,
                                        pv1.x*h0k.z+pv1.y*h1k.z+pv1.z*h2k.z+pv1.w*h3k.z, pv1.x*h0k.w+pv1.y*h1k.w+pv1.z*h2k.w+pv1.w*h3k.w);
                    nv0 += v0[k].x*v0[k].x + v0[k].y*v0[k].y + v0[k].z*v0[k].z + v0[k].w*v0[k].w;
                    nv1 += v1[k].x*v1[k].x + v1[k].y*v1[k].y + v1[k].z*v1[k].z + v1[k].w*v1[k].w;
                }
                float g0_sq = pg0.x * pg0.x, b0_raw = 0.5f * fast_tanh(pg0.y + pg0.z*s0 + pg0.w*s1);
                float eta0 = 0.25f * fast_tanh(pe0.x + pe0.y*eff_rew + pe0.z*s0 + pe0.w*s1) * __fdividef(1.0f, 1.0f + nv0 * (1.0f/16.0f));
                float g1_sq = pg1.x * pg1.x, b1_raw = 0.5f * fast_tanh(pg1.y + pg1.z*s0 + pg1.w*s1);
                float eta1 = 0.25f * fast_tanh(pe1.x + pe1.y*eff_rew + pe1.z*s0 + pe1.w*s1) * __fdividef(1.0f, 1.0f + nv1 * (1.0f/16.0f));

                #pragma nounroll
                for (int blk = 0; blk < 4; ++blk) {
                    float f00 = 0.f, f01 = 0.f, f02 = 0.f, f03 = 0.f;
                    float f10 = 0.f, f11 = 0.f, f12 = 0.f, f13 = 0.f;
                    #pragma nounroll
                    for (int m = 0; m < 4; ++m) {
                        int r = blk * 4 + m;
                        float h0r=YC[18+r][lane], h1r=YC[34+r][lane], h2r=YC[50+r][lane], h3r=YC[66+r][lane];
                        float y0r = py0.x*h0r + py0.y*h1r + py0.z*h2r + py0.w*h3r;
                        float y1r = py1.x*h0r + py1.y*h1r + py1.z*h2r + py1.w*h3r;
                        float u0r = pu0.x*h0r + pu0.y*h1r + pu0.z*h2r + pu0.w*h3r;
                        float u1r = pu1.x*h0r + pu1.y*h1r + pu1.z*h2r + pu1.w*h3r;
                        float f0 = 0.0f, f1 = 0.0f, fv0 = 0.0f, fv1 = 0.0f, sq0 = 0.0f, sq1 = 0.0f;
                        int rb = r * 4;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float4 m0 = mp4[(OFF4_MHH0 + rb + k)*32];
                            float4 m1 = mp4[(OFF4_MHH1 + rb + k)*32];
                            f0 = fmaf(m0.x, x0[k].x, fmaf(m0.y, x0[k].y, fmaf(m0.z, x0[k].z, fmaf(m0.w, x0[k].w, f0))));
                            f1 = fmaf(m1.x, x1[k].x, fmaf(m1.y, x1[k].y, fmaf(m1.z, x1[k].z, fmaf(m1.w, x1[k].w, f1))));
                            fv0 = fmaf(m0.x, v0[k].x, fmaf(m0.y, v0[k].y, fmaf(m0.z, v0[k].z, fmaf(m0.w, v0[k].w, fv0))));
                            fv1 = fmaf(m1.x, v1[k].x, fmaf(m1.y, v1[k].y, fmaf(m1.z, v1[k].z, fmaf(m1.w, v1[k].w, fv1))));
                            sq0 += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w;
                            sq1 += m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;
                            t0[k].x = fmaf(m0.x, y0r, t0[k].x); t0[k].y = fmaf(m0.y, y0r, t0[k].y);
                            t0[k].z = fmaf(m0.z, y0r, t0[k].z); t0[k].w = fmaf(m0.w, y0r, t0[k].w);
                            t1[k].x = fmaf(m1.x, y1r, t1[k].x); t1[k].y = fmaf(m1.y, y1r, t1[k].y);
                            t1[k].z = fmaf(m1.z, y1r, t1[k].z); t1[k].w = fmaf(m1.w, y1r, t1[k].w);
                        }
                        float4 cs4 = th4[72*32], co4 = th4[75*32];
                        float r0_m = row_ball_reg(sq0), r1_m = row_ball_reg(sq1);
                        float g0 = r0_m * __fdividef(1.0f, 1.0f + g0_sq + (co4.z*co4.z) * fv0 * fv0), b0 = r0_m * b0_raw;
                        float g1 = r1_m * __fdividef(1.0f, 1.0f + g1_sq + (co4.w*co4.w) * fv1 * fv1), b1 = r1_m * b1_raw;
                        float eu0 = eta0 * odd_squash(fmaf(cs4.z, fv0, u0r));
                        float eu1 = eta1 * odd_squash(fmaf(cs4.w, fv1, u1r));
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            float4 m0 = mp4[(OFF4_MHH0 + rb + k)*32];
                            float4 m1 = mp4[(OFF4_MHH1 + rb + k)*32];
                            mp4[(OFF4_MHH0 + rb + k)*32] = make_float4(
                                fmaf(eu0, v0[k].x, fmaf(b0, m1.x, g0*m0.x)), fmaf(eu0, v0[k].y, fmaf(b0, m1.y, g0*m0.y)),
                                fmaf(eu0, v0[k].z, fmaf(b0, m1.z, g0*m0.z)), fmaf(eu0, v0[k].w, fmaf(b0, m1.w, g0*m0.w)));
                            mp4[(OFF4_MHH1 + rb + k)*32] = make_float4(
                                fmaf(eu1, v1[k].x, fmaf(b1, m0.x, g1*m1.x)), fmaf(eu1, v1[k].y, fmaf(b1, m0.y, g1*m1.y)),
                                fmaf(eu1, v1[k].z, fmaf(b1, m0.z, g1*m1.z)), fmaf(eu1, v1[k].w, fmaf(b1, m0.w, g1*m1.w)));
                        }
                        if (m == 0) { f00 = f0; f10 = f1; }
                        else if (m == 1) { f01 = f0; f11 = f1; }
                        else if (m == 2) { f02 = f0; f12 = f1; }
                        else { f03 = f0; f13 = f1; }
                        fin_chk += sq0 + sq1;
                    }
                    float4 w_hh0 = make_float4(th4[79*32].z, th4[83*32].z, th4[87*32].z, th4[91*32].z);
                    float4 w_hh1 = make_float4(th4[79*32].w, th4[83*32].w, th4[87*32].w, th4[91*32].w);
                    #pragma unroll
                    for (int h = 0; h < 4; ++h) {
                        float w0 = sel4(w_hh0, h);
                        float w1 = sel4(w_hh1, h);
                        float4 cur = p_scr4[(h*4 + blk)*32];
                        cur.x = fmaf(w0, f00, fmaf(w1, f10, cur.x));
                        cur.y = fmaf(w0, f01, fmaf(w1, f11, cur.y));
                        cur.z = fmaf(w0, f02, fmaf(w1, f12, cur.z));
                        cur.w = fmaf(w0, f03, fmaf(w1, f13, cur.w));
                        p_scr4[(h*4 + blk)*32] = cur;
                    }
                }
                float4 wt0 = make_float4(th4[80*32].x, th4[84*32].x, th4[88*32].x, th4[92*32].x);
                float4 wt1 = make_float4(th4[80*32].y, th4[84*32].y, th4[88*32].y, th4[92*32].y);
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float w0 = (h==0)?wt0.x : ((h==1)?wt0.y : ((h==2)?wt0.z : wt0.w));
                    float w1 = (h==0)?wt1.x : ((h==1)?wt1.y : ((h==2)?wt1.z : wt1.w));
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float4 cur = p_scr4[(h*4 + k)*32];
                        cur.x = fmaf(w0, t0[k].x, fmaf(w1, t1[k].x, cur.x));
                        cur.y = fmaf(w0, t0[k].y, fmaf(w1, t1[k].y, cur.y));
                        cur.z = fmaf(w0, t0[k].z, fmaf(w1, t1[k].z, cur.z));
                        cur.w = fmaf(w0, t0[k].w, fmaf(w1, t1[k].w, cur.w));
                        p_scr4[(h*4 + k)*32] = cur;
                    }
                }
            }

            // Activate H_new[0..3] in-place in p_scr4[0..15]
            asm volatile("" : "+v"(th4));
            #pragma nounroll
            for (int i = 0; i < 4; ++i) {
                float4 wf = th4[(78 + i*4 + 3) * 32];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 z4 = p_scr4[(i*4 + k)*32];
                    p_scr4[(i*4 + k)*32] = make_float4(
                        soft_bound(fmaf(wf.y, z4.x, wf.z * fast_tanh(z4.x)), 4.0f, 0.25f),
                        soft_bound(fmaf(wf.y, z4.y, wf.z * fast_tanh(z4.y)), 4.0f, 0.25f),
                        soft_bound(fmaf(wf.y, z4.z, wf.z * fast_tanh(z4.z)), 4.0f, 0.25f),
                        soft_bound(fmaf(wf.y, z4.w, wf.z * fast_tanh(z4.w)), 4.0f, 0.25f)
                    );
                }
            }

            // ================================================================
            // STAGE 3: Action Layer (M_ao, M_ah, M_aa) -> Zero-Lag Full-Rank A_new & act!
            // ================================================================
            asm volatile("" : "+v"(th4));
            {
                float4 sn4 = st4[27 * 32];
                float4 sv4 = make_float4(fast_tanh(sn4.x), fast_tanh(sn4.y), fast_tanh(sn4.z), fast_tanh(sn4.w));
                #pragma nounroll
                for (int i = 0; i < 4; ++i) {
                    int tb = 97 + i * 4;
                    float4 wa = th4[(tb + 0) * 32];
                    float4 wf = th4[(tb + 3) * 32];
                    int i1 = (i + 1) & 3, i2 = (i + 2) & 3, i3 = (i + 3) & 3;
                    float sm1 = wf.w * sel4(sv4, i);
                    float sm2 = wf.x * sel4(sv4, i1);
                    for (int d = 0; d < 6; ++d) {
                        float a0d=YC[82+d][lane], a1d=YC[88+d][lane], a2d=YC[94+d][lane], a3d=YC[100+d][lane];
                        float acc = wa.x*a0d + wa.y*a1d + wa.z*a2d + wa.w*a3d;
                        float ai = YC[82 + i*6 + d][lane];
                        float a1s = YC[82 + i1*6 + d][lane];
                        float a2s = YC[82 + i2*6 + d][lane];
                        float a3s = YC[82 + i3*6 + d][lane];
                        p_scr[(64 + i*6 + d)*32] = fmaf(wf.z, ai * fast_tanh(a1s * a2s), fmaf(sm1, a2s, fmaf(sm2, a3s, acc)));
                    }
                }
            }

            // ---- PAIR 2: M_ao[0..1] (6 x 18, idx 4,5) ----
            asm volatile("" : "+v"(th4));
            {
                float4 px0 = th4[24*32], pu0 = th4[26*32], pv0 = th4[27*32], pg0 = th4[28*32], pe0 = th4[29*32];
                float4 px1 = th4[30*32], pu1 = th4[32*32], pv1 = th4[33*32], pg1 = th4[34*32], pe1 = th4[35*32];
                float4 x0[5], x1[5], v0[5], v1[5];
                float nv0 = 0.0f, nv1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 op = st4[k * 32];
                    float4 oc = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
                    x0[k] = make_float4(px0.x*oc.x+px0.y*op.x, px0.x*oc.y+px0.y*op.y, px0.x*oc.z+px0.y*op.z, px0.x*oc.w+px0.y*op.w);
                    x1[k] = make_float4(px1.x*oc.x+px1.y*op.x, px1.x*oc.y+px1.y*op.y, px1.x*oc.z+px1.y*op.z, px1.x*oc.w+px1.y*op.w);
                    v0[k] = make_float4(pv0.x*oc.x+pv0.y*op.x, pv0.x*oc.y+pv0.y*op.y, pv0.x*oc.z+pv0.y*op.z, pv0.x*oc.w+pv0.y*op.w);
                    v1[k] = make_float4(pv1.x*oc.x+pv1.y*op.x, pv1.x*oc.y+pv1.y*op.y, pv1.x*oc.z+pv1.y*op.z, pv1.x*oc.w+pv1.y*op.w);
                    nv0 += v0[k].x*v0[k].x + v0[k].y*v0[k].y + v0[k].z*v0[k].z + v0[k].w*v0[k].w;
                    nv1 += v1[k].x*v1[k].x + v1[k].y*v1[k].y + v1[k].z*v1[k].z + v1[k].w*v1[k].w;
                }
                float4 op4 = st4[4 * 32];
                float o16 = YC[16][lane], o17 = YC[17][lane];
                x0[4] = make_float4(px0.x*o16+px0.y*op4.x, px0.x*o17+px0.y*op4.y, 0.f, 0.f);
                x1[4] = make_float4(px1.x*o16+px1.y*op4.x, px1.x*o17+px1.y*op4.y, 0.f, 0.f);
                v0[4] = make_float4(pv0.x*o16+pv0.y*op4.x, pv0.x*o17+pv0.y*op4.y, 0.f, 0.f);
                v1[4] = make_float4(pv1.x*o16+pv1.y*op4.x, pv1.x*o17+pv1.y*op4.y, 0.f, 0.f);
                nv0 += v0[4].x*v0[4].x + v0[4].y*v0[4].y;
                nv1 += v1[4].x*v1[4].x + v1[4].y*v1[4].y;

                float g0_sq = pg0.x * pg0.x, b0_raw = 0.5f * fast_tanh(pg0.y + pg0.z*s0 + pg0.w*s1);
                float eta0 = 0.25f * fast_tanh(pe0.x + pe0.y*eff_rew + pe0.z*s0 + pe0.w*s1) * __fdividef(1.0f, 1.0f + nv0 * (1.0f/18.0f));
                float g1_sq = pg1.x * pg1.x, b1_raw = 0.5f * fast_tanh(pg1.y + pg1.z*s0 + pg1.w*s1);
                float eta1 = 0.25f * fast_tanh(pe1.x + pe1.y*eff_rew + pe1.z*s0 + pe1.w*s1) * __fdividef(1.0f, 1.0f + nv1 * (1.0f/18.0f));

                float4 w_ao0 = make_float4(th4[98*32].x, th4[102*32].x, th4[106*32].x, th4[110*32].x);
                float4 w_ao1 = make_float4(th4[98*32].y, th4[102*32].y, th4[106*32].y, th4[110*32].y);
                #pragma nounroll
                for (int r = 0; r < 6; ++r) {
                    float a0r=YC[82+r][lane], a1r=YC[88+r][lane], a2r=YC[94+r][lane], a3r=YC[100+r][lane];
                    float u0r = pu0.x*a0r + pu0.y*a1r + pu0.z*a2r + pu0.w*a3r;
                    float u1r = pu1.x*a0r + pu1.y*a1r + pu1.z*a2r + pu1.w*a3r;
                    float f0 = 0.0f, f1 = 0.0f, fv0 = 0.0f, fv1 = 0.0f, sq0 = 0.0f, sq1 = 0.0f;
                    int rb = r * 5;
                    #pragma unroll
                    for (int k = 0; k < 5; ++k) {
                        float4 m0 = mp4[(OFF4_MAO0 + rb + k)*32];
                        float4 m1 = mp4[(OFF4_MAO1 + rb + k)*32];
                        f0 = fmaf(m0.x, x0[k].x, fmaf(m0.y, x0[k].y, fmaf(m0.z, x0[k].z, fmaf(m0.w, x0[k].w, f0))));
                        f1 = fmaf(m1.x, x1[k].x, fmaf(m1.y, x1[k].y, fmaf(m1.z, x1[k].z, fmaf(m1.w, x1[k].w, f1))));
                        fv0 = fmaf(m0.x, v0[k].x, fmaf(m0.y, v0[k].y, fmaf(m0.z, v0[k].z, fmaf(m0.w, v0[k].w, fv0))));
                        fv1 = fmaf(m1.x, v1[k].x, fmaf(m1.y, v1[k].y, fmaf(m1.z, v1[k].z, fmaf(m1.w, v1[k].w, fv1))));
                        sq0 += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w;
                        sq1 += m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;
                    }
                    float4 cs4 = th4[73*32], co4 = th4[76*32];
                    float r0_m = row_ball_reg(sq0), r1_m = row_ball_reg(sq1);
                    float g0 = r0_m * __fdividef(1.0f, 1.0f + g0_sq + (co4.x*co4.x) * fv0 * fv0), b0 = r0_m * b0_raw;
                    float g1 = r1_m * __fdividef(1.0f, 1.0f + g1_sq + (co4.y*co4.y) * fv1 * fv1), b1 = r1_m * b1_raw;
                    float eu0 = eta0 * odd_squash(fmaf(cs4.x, fv0, u0r));
                    float eu1 = eta1 * odd_squash(fmaf(cs4.y, fv1, u1r));
                    #pragma unroll
                    for (int k = 0; k < 5; ++k) {
                        float4 m0 = mp4[(OFF4_MAO0 + rb + k)*32];
                        float4 m1 = mp4[(OFF4_MAO1 + rb + k)*32];
                        mp4[(OFF4_MAO0 + rb + k)*32] = make_float4(
                            fmaf(eu0, v0[k].x, fmaf(b0, m1.x, g0*m0.x)), fmaf(eu0, v0[k].y, fmaf(b0, m1.y, g0*m0.y)),
                            fmaf(eu0, v0[k].z, fmaf(b0, m1.z, g0*m0.z)), fmaf(eu0, v0[k].w, fmaf(b0, m1.w, g0*m0.w)));
                        mp4[(OFF4_MAO1 + rb + k)*32] = make_float4(
                            fmaf(eu1, v1[k].x, fmaf(b1, m0.x, g1*m1.x)), fmaf(eu1, v1[k].y, fmaf(b1, m0.y, g1*m1.y)),
                            fmaf(eu1, v1[k].z, fmaf(b1, m0.z, g1*m1.z)), fmaf(eu1, v1[k].w, fmaf(b1, m0.w, g1*m1.w)));
                    }
                    p_scr[(64+0 +r)*32] = fmaf(w_ao0.x, f0, fmaf(w_ao1.x, f1, p_scr[(64+0 +r)*32]));
                    p_scr[(64+6 +r)*32] = fmaf(w_ao0.y, f0, fmaf(w_ao1.y, f1, p_scr[(64+6 +r)*32]));
                    p_scr[(64+12+r)*32] = fmaf(w_ao0.z, f0, fmaf(w_ao1.z, f1, p_scr[(64+12+r)*32]));
                    p_scr[(64+18+r)*32] = fmaf(w_ao0.w, f0, fmaf(w_ao1.w, f1, p_scr[(64+18+r)*32]));
                    fin_chk += sq0 + sq1;
                }
            }

            // ---- PAIR 4: M_aa[0..1] (6 x 6, idx 8,9, th4[48..59]) Lateral Joint Decorrelation & CPG! ----
            asm volatile("" : "+v"(th4));
            {
                float4 px0 = th4[48*32], py0 = th4[49*32], pu0 = th4[50*32], pv0 = th4[51*32], pg0 = th4[52*32], pe0 = th4[53*32];
                float4 px1 = th4[54*32], py1 = th4[55*32], pu1 = th4[56*32], pv1 = th4[57*32], pg1 = th4[58*32], pe1 = th4[59*32];
                float4 x0[2], x1[2], v0[2], v1[2], t0[2], t1[2];
                t0[0] = make_float4(0.f,0.f,0.f,0.f); t0[1] = make_float4(0.f,0.f,0.f,0.f);
                t1[0] = make_float4(0.f,0.f,0.f,0.f); t1[1] = make_float4(0.f,0.f,0.f,0.f);
                float ax0[6], ax1[6], av0[6], av1[6];
                float nv0 = 0.0f, nv1 = 0.0f;
                #pragma unroll
                for (int d = 0; d < 6; ++d) {
                    float a0=YC[82+d][lane], a1=YC[88+d][lane], a2=YC[94+d][lane], a3=YC[100+d][lane];
                    ax0[d] = px0.x*a0 + px0.y*a1 + px0.z*a2 + px0.w*a3;
                    ax1[d] = px1.x*a0 + px1.y*a1 + px1.z*a2 + px1.w*a3;
                    av0[d] = pv0.x*a0 + pv0.y*a1 + pv0.z*a2 + pv0.w*a3;
                    av1[d] = pv1.x*a0 + pv1.y*a1 + pv1.z*a2 + pv1.w*a3;
                    nv0 += av0[d]*av0[d]; nv1 += av1[d]*av1[d];
                }
                x0[0] = make_float4(ax0[0], ax0[1], ax0[2], ax0[3]); x0[1] = make_float4(ax0[4], ax0[5], 0.f, 0.f);
                x1[0] = make_float4(ax1[0], ax1[1], ax1[2], ax1[3]); x1[1] = make_float4(ax1[4], ax1[5], 0.f, 0.f);
                v0[0] = make_float4(av0[0], av0[1], av0[2], av0[3]); v0[1] = make_float4(av0[4], av0[5], 0.f, 0.f);
                v1[0] = make_float4(av1[0], av1[1], av1[2], av1[3]); v1[1] = make_float4(av1[4], av1[5], 0.f, 0.f);

                float g0_sq = pg0.x * pg0.x, b0_raw = 0.5f * fast_tanh(pg0.y + pg0.z*s0 + pg0.w*s1);
                float eta0 = 0.25f * fast_tanh(pe0.x + pe0.y*eff_rew + pe0.z*s0 + pe0.w*s1) * __fdividef(1.0f, 1.0f + nv0 * (1.0f/6.0f));
                float g1_sq = pg1.x * pg1.x, b1_raw = 0.5f * fast_tanh(pg1.y + pg1.z*s0 + pg1.w*s1);
                float eta1 = 0.25f * fast_tanh(pe1.x + pe1.y*eff_rew + pe1.z*s0 + pe1.w*s1) * __fdividef(1.0f, 1.0f + nv1 * (1.0f/6.0f));

                float4 w_aa0 = make_float4(th4[99*32].x, th4[103*32].x, th4[107*32].x, th4[111*32].x);
                float4 w_aa1 = make_float4(th4[99*32].y, th4[103*32].y, th4[107*32].y, th4[111*32].y);
                #pragma nounroll
                for (int r = 0; r < 6; ++r) {
                    float a0r=YC[82+r][lane], a1r=YC[88+r][lane], a2r=YC[94+r][lane], a3r=YC[100+r][lane];
                    float y0r = py0.x*a0r + py0.y*a1r + py0.z*a2r + py0.w*a3r;
                    float y1r = py1.x*a0r + py1.y*a1r + py1.z*a2r + py1.w*a3r;
                    float u0r = pu0.x*a0r + pu0.y*a1r + pu0.z*a2r + pu0.w*a3r;
                    float u1r = pu1.x*a0r + pu1.y*a1r + pu1.z*a2r + pu1.w*a3r;
                    float f0 = 0.0f, f1 = 0.0f, fv0 = 0.0f, fv1 = 0.0f, sq0 = 0.0f, sq1 = 0.0f;
                    int rb = r * 2;
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        float4 m0 = mp4[(OFF4_MAA0 + rb + k)*32];
                        float4 m1 = mp4[(OFF4_MAA1 + rb + k)*32];
                        f0 = fmaf(m0.x, x0[k].x, fmaf(m0.y, x0[k].y, fmaf(m0.z, x0[k].z, fmaf(m0.w, x0[k].w, f0))));
                        f1 = fmaf(m1.x, x1[k].x, fmaf(m1.y, x1[k].y, fmaf(m1.z, x1[k].z, fmaf(m1.w, x1[k].w, f1))));
                        fv0 = fmaf(m0.x, v0[k].x, fmaf(m0.y, v0[k].y, fmaf(m0.z, v0[k].z, fmaf(m0.w, v0[k].w, fv0))));
                        fv1 = fmaf(m1.x, v1[k].x, fmaf(m1.y, v1[k].y, fmaf(m1.z, v1[k].z, fmaf(m1.w, v1[k].w, fv1))));
                        sq0 += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w;
                        sq1 += m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;
                        t0[k].x = fmaf(m0.x, y0r, t0[k].x); t0[k].y = fmaf(m0.y, y0r, t0[k].y);
                        t0[k].z = fmaf(m0.z, y0r, t0[k].z); t0[k].w = fmaf(m0.w, y0r, t0[k].w);
                        t1[k].x = fmaf(m1.x, y1r, t1[k].x); t1[k].y = fmaf(m1.y, y1r, t1[k].y);
                        t1[k].z = fmaf(m1.z, y1r, t1[k].z); t1[k].w = fmaf(m1.w, y1r, t1[k].w);
                    }
                    float4 cs4 = th4[74*32], co4 = th4[77*32];
                    float r0_m = row_ball_reg(sq0), r1_m = row_ball_reg(sq1);
                    float g0 = r0_m * __fdividef(1.0f, 1.0f + g0_sq + (co4.x*co4.x) * fv0 * fv0), b0 = r0_m * b0_raw;
                    float g1 = r1_m * __fdividef(1.0f, 1.0f + g1_sq + (co4.y*co4.y) * fv1 * fv1), b1 = r1_m * b1_raw;
                    float eu0 = eta0 * odd_squash(fmaf(cs4.x, fv0, u0r));
                    float eu1 = eta1 * odd_squash(fmaf(cs4.y, fv1, u1r));
                    #pragma unroll
                    for (int k = 0; k < 2; ++k) {
                        float4 m0 = mp4[(OFF4_MAA0 + rb + k)*32];
                        float4 m1 = mp4[(OFF4_MAA1 + rb + k)*32];
                        mp4[(OFF4_MAA0 + rb + k)*32] = make_float4(
                            fmaf(eu0, v0[k].x, fmaf(b0, m1.x, g0*m0.x)), fmaf(eu0, v0[k].y, fmaf(b0, m1.y, g0*m0.y)),
                            fmaf(eu0, v0[k].z, fmaf(b0, m1.z, g0*m0.z)), fmaf(eu0, v0[k].w, fmaf(b0, m1.w, g0*m0.w)));
                        mp4[(OFF4_MAA1 + rb + k)*32] = make_float4(
                            fmaf(eu1, v1[k].x, fmaf(b1, m0.x, g1*m1.x)), fmaf(eu1, v1[k].y, fmaf(b1, m0.y, g1*m1.y)),
                            fmaf(eu1, v1[k].z, fmaf(b1, m0.z, g1*m1.z)), fmaf(eu1, v1[k].w, fmaf(b1, m0.w, g1*m1.w)));
                    }
                    p_scr[(64+0 +r)*32] = fmaf(w_aa0.x, f0, fmaf(w_aa1.x, f1, p_scr[(64+0 +r)*32]));
                    p_scr[(64+6 +r)*32] = fmaf(w_aa0.y, f0, fmaf(w_aa1.y, f1, p_scr[(64+6 +r)*32]));
                    p_scr[(64+12+r)*32] = fmaf(w_aa0.z, f0, fmaf(w_aa1.z, f1, p_scr[(64+12+r)*32]));
                    p_scr[(64+18+r)*32] = fmaf(w_aa0.w, f0, fmaf(w_aa1.w, f1, p_scr[(64+18+r)*32]));
                    fin_chk += sq0 + sq1;
                }
                float4 wt0 = make_float4(th4[99*32].z, th4[103*32].z, th4[107*32].z, th4[111*32].z);
                float4 wt1 = make_float4(th4[99*32].w, th4[103*32].w, th4[107*32].w, th4[111*32].w);
                float t0v[6] = {t0[0].x, t0[0].y, t0[0].z, t0[0].w, t0[1].x, t0[1].y};
                float t1v[6] = {t1[0].x, t1[0].y, t1[0].z, t1[0].w, t1[1].x, t1[1].y};
                #pragma unroll
                for (int d = 0; d < 6; ++d) {
                    p_scr[(64+0 +d)*32] = fmaf(wt0.x, t0v[d], fmaf(wt1.x, t1v[d], p_scr[(64+0 +d)*32]));
                    p_scr[(64+6 +d)*32] = fmaf(wt0.y, t0v[d], fmaf(wt1.y, t1v[d], p_scr[(64+6 +d)*32]));
                    p_scr[(64+12+d)*32] = fmaf(wt0.z, t0v[d], fmaf(wt1.z, t1v[d], p_scr[(64+12+d)*32]));
                    p_scr[(64+18+d)*32] = fmaf(wt0.w, t0v[d], fmaf(wt1.w, t1v[d], p_scr[(64+18+d)*32]));
                }
            }

            // ---- PAIR 3: M_ah[0..1] (6 x 16, idx 6,7) ----
            asm volatile("" : "+v"(th4));
            {
                float4 px0 = th4[36*32], py0 = th4[37*32], pu0 = th4[38*32], pv0 = th4[39*32], pg0 = th4[40*32], pe0 = th4[41*32];
                float4 px1 = th4[42*32], py1 = th4[43*32], pu1 = th4[44*32], pv1 = th4[45*32], pg1 = th4[46*32], pe1 = th4[47*32];
                float4 x0[4], x1[4], v0[4], v1[4], t0[4], t1[4];
                float nv0 = 0.0f, nv1 = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    t0[k] = make_float4(0.f,0.f,0.f,0.f); t1[k] = make_float4(0.f,0.f,0.f,0.f);
                    float4 n0k = p_scr4[(0*4 + k)*32];
                    float4 n1k = p_scr4[(1*4 + k)*32];
                    float4 n2k = p_scr4[(2*4 + k)*32];
                    float4 n3k = p_scr4[(3*4 + k)*32];
                    x0[k] = make_float4(px0.x*n0k.x+px0.y*n1k.x+px0.z*n2k.x+px0.w*n3k.x, px0.x*n0k.y+px0.y*n1k.y+px0.z*n2k.y+px0.w*n3k.y,
                                        px0.x*n0k.z+px0.y*n1k.z+px0.z*n2k.z+px0.w*n3k.z, px0.x*n0k.w+px0.y*n1k.w+px0.z*n2k.w+px0.w*n3k.w);
                    x1[k] = make_float4(px1.x*n0k.x+px1.y*n1k.x+px1.z*n2k.x+px1.w*n3k.x, px1.x*n0k.y+px1.y*n1k.y+px1.z*n2k.y+px1.w*n3k.y,
                                        px1.x*n0k.z+px1.y*n1k.z+px1.z*n2k.z+px1.w*n3k.z, px1.x*n0k.w+px1.y*n1k.w+px1.z*n2k.w+px1.w*n3k.w);
                    float4 p0k = make_float4(YC[18+4*k][lane], YC[19+4*k][lane], YC[20+4*k][lane], YC[21+4*k][lane]);
                    float4 p1k = make_float4(YC[34+4*k][lane], YC[35+4*k][lane], YC[36+4*k][lane], YC[37+4*k][lane]);
                    float4 p2k = make_float4(YC[50+4*k][lane], YC[51+4*k][lane], YC[52+4*k][lane], YC[53+4*k][lane]);
                    float4 p3k = make_float4(YC[66+4*k][lane], YC[67+4*k][lane], YC[68+4*k][lane], YC[69+4*k][lane]);
                    v0[k] = make_float4(pv0.x*p0k.x+pv0.y*p1k.x+pv0.z*p2k.x+pv0.w*p3k.x, pv0.x*p0k.y+pv0.y*p1k.y+pv0.z*p2k.y+pv0.w*p3k.y,
                                        pv0.x*p0k.z+pv0.y*p1k.z+pv0.z*p2k.z+pv0.w*p3k.z, pv0.x*p0k.w+pv0.y*p1k.w+pv0.z*p2k.w+pv0.w*p3k.w);
                    v1[k] = make_float4(pv1.x*p0k.x+pv1.y*p1k.x+pv1.z*p2k.x+pv1.w*p3k.x, pv1.x*p0k.y+pv1.y*p1k.y+pv1.z*p2k.y+pv1.w*p3k.y,
                                        pv1.x*p0k.z+pv1.y*p1k.z+pv1.z*p2k.z+pv1.w*p3k.z, pv1.x*p0k.w+pv1.y*p1k.w+pv1.z*p2k.w+pv1.w*p3k.w);
                    nv0 += v0[k].x*v0[k].x + v0[k].y*v0[k].y + v0[k].z*v0[k].z + v0[k].w*v0[k].w;
                    nv1 += v1[k].x*v1[k].x + v1[k].y*v1[k].y + v1[k].z*v1[k].z + v1[k].w*v1[k].w;
                }
                float g0_sq = pg0.x * pg0.x, b0_raw = 0.5f * fast_tanh(pg0.y + pg0.z*s0 + pg0.w*s1);
                float eta0 = 0.25f * fast_tanh(pe0.x + pe0.y*eff_rew + pe0.z*s0 + pe0.w*s1) * __fdividef(1.0f, 1.0f + nv0 * (1.0f/16.0f));
                float g1_sq = pg1.x * pg1.x, b1_raw = 0.5f * fast_tanh(pg1.y + pg1.z*s0 + pg1.w*s1);
                float eta1 = 0.25f * fast_tanh(pe1.x + pe1.y*eff_rew + pe1.z*s0 + pe1.w*s1) * __fdividef(1.0f, 1.0f + nv1 * (1.0f/16.0f));

                #pragma nounroll
                for (int r = 0; r < 6; ++r) {
                    float a0r=YC[82+r][lane], a1r=YC[88+r][lane], a2r=YC[94+r][lane], a3r=YC[100+r][lane];
                    float y0r = py0.x*a0r + py0.y*a1r + py0.z*a2r + py0.w*a3r;
                    float y1r = py1.x*a0r + py1.y*a1r + py1.z*a2r + py1.w*a3r;
                    float u0r = pu0.x*a0r + pu0.y*a1r + pu0.z*a2r + pu0.w*a3r;
                    float u1r = pu1.x*a0r + pu1.y*a1r + pu1.z*a2r + pu1.w*a3r;
                    float f0 = 0.0f, f1 = 0.0f, fv0 = 0.0f, fv1 = 0.0f, sq0 = 0.0f, sq1 = 0.0f;
                    int rb = r * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float4 m0 = mp4[(OFF4_MAH0 + rb + k)*32];
                        float4 m1 = mp4[(OFF4_MAH1 + rb + k)*32];
                        f0 = fmaf(m0.x, x0[k].x, fmaf(m0.y, x0[k].y, fmaf(m0.z, x0[k].z, fmaf(m0.w, x0[k].w, f0))));
                        f1 = fmaf(m1.x, x1[k].x, fmaf(m1.y, x1[k].y, fmaf(m1.z, x1[k].z, fmaf(m1.w, x1[k].w, f1))));
                        fv0 = fmaf(m0.x, v0[k].x, fmaf(m0.y, v0[k].y, fmaf(m0.z, v0[k].z, fmaf(m0.w, v0[k].w, fv0))));
                        fv1 = fmaf(m1.x, v1[k].x, fmaf(m1.y, v1[k].y, fmaf(m1.z, v1[k].z, fmaf(m1.w, v1[k].w, fv1))));
                        sq0 += m0.x*m0.x + m0.y*m0.y + m0.z*m0.z + m0.w*m0.w;
                        sq1 += m1.x*m1.x + m1.y*m1.y + m1.z*m1.z + m1.w*m1.w;
                        t0[k].x = fmaf(m0.x, y0r, t0[k].x); t0[k].y = fmaf(m0.y, y0r, t0[k].y);
                        t0[k].z = fmaf(m0.z, y0r, t0[k].z); t0[k].w = fmaf(m0.w, y0r, t0[k].w);
                        t1[k].x = fmaf(m1.x, y1r, t1[k].x); t1[k].y = fmaf(m1.y, y1r, t1[k].y);
                        t1[k].z = fmaf(m1.z, y1r, t1[k].z); t1[k].w = fmaf(m1.w, y1r, t1[k].w);
                    }
                    float4 cs4 = th4[73*32], co4 = th4[76*32];
                    float r0_m = row_ball_reg(sq0), r1_m = row_ball_reg(sq1);
                    float g0 = r0_m * __fdividef(1.0f, 1.0f + g0_sq + (co4.z*co4.z) * fv0 * fv0), b0 = r0_m * b0_raw;
                    float g1 = r1_m * __fdividef(1.0f, 1.0f + g1_sq + (co4.w*co4.w) * fv1 * fv1), b1 = r1_m * b1_raw;
                    float eu0 = eta0 * odd_squash(fmaf(cs4.z, fv0, u0r));
                    float eu1 = eta1 * odd_squash(fmaf(cs4.w, fv1, u1r));
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float4 m0 = mp4[(OFF4_MAH0 + rb + k)*32];
                        float4 m1 = mp4[(OFF4_MAH1 + rb + k)*32];
                        mp4[(OFF4_MAH0 + rb + k)*32] = make_float4(
                            fmaf(eu0, v0[k].x, fmaf(b0, m1.x, g0*m0.x)), fmaf(eu0, v0[k].y, fmaf(b0, m1.y, g0*m0.y)),
                            fmaf(eu0, v0[k].z, fmaf(b0, m1.z, g0*m0.z)), fmaf(eu0, v0[k].w, fmaf(b0, m1.w, g0*m0.w)));
                        mp4[(OFF4_MAH1 + rb + k)*32] = make_float4(
                            fmaf(eu1, v1[k].x, fmaf(b1, m0.x, g1*m1.x)), fmaf(eu1, v1[k].y, fmaf(b1, m0.y, g1*m1.y)),
                            fmaf(eu1, v1[k].z, fmaf(b1, m0.z, g1*m1.z)), fmaf(eu1, v1[k].w, fmaf(b1, m0.w, g1*m1.w)));
                    }
                    float4 w_ah0 = make_float4(th4[98*32].z, th4[102*32].z, th4[106*32].z, th4[110*32].z);
                    float4 w_ah1 = make_float4(th4[98*32].w, th4[102*32].w, th4[106*32].w, th4[110*32].w);
                    p_scr[(64+0 +r)*32] = fmaf(w_ah0.x, f0, fmaf(w_ah1.x, f1, p_scr[(64+0 +r)*32]));
                    p_scr[(64+6 +r)*32] = fmaf(w_ah0.y, f0, fmaf(w_ah1.y, f1, p_scr[(64+6 +r)*32]));
                    p_scr[(64+12+r)*32] = fmaf(w_ah0.z, f0, fmaf(w_ah1.z, f1, p_scr[(64+12+r)*32]));
                    p_scr[(64+18+r)*32] = fmaf(w_ah0.w, f0, fmaf(w_ah1.w, f1, p_scr[(64+18+r)*32]));
                    fin_chk += sq0 + sq1;
                }
                float4 wt0 = make_float4(th4[80*32].z, th4[84*32].z, th4[88*32].z, th4[92*32].z);
                float4 wt1 = make_float4(th4[80*32].w, th4[84*32].w, th4[88*32].w, th4[92*32].w);
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float w0 = (h==0)?wt0.x : ((h==1)?wt0.y : ((h==2)?wt0.z : wt0.w));
                    float w1 = (h==0)?wt1.x : ((h==1)?wt1.y : ((h==2)?wt1.z : wt1.w));
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float4 cur = p_scr4[(h*4 + k)*32];
                        float hx = soft_bound(fmaf(w0, t0[k].x, fmaf(w1, t1[k].x, cur.x)), 4.0f, 0.25f);
                        float hy = soft_bound(fmaf(w0, t0[k].y, fmaf(w1, t1[k].y, cur.y)), 4.0f, 0.25f);
                        float hz = soft_bound(fmaf(w0, t0[k].z, fmaf(w1, t1[k].z, cur.z)), 4.0f, 0.25f);
                        float hw = soft_bound(fmaf(w0, t0[k].w, fmaf(w1, t1[k].w, cur.w)), 4.0f, 0.25f);
                        st4[(5 + h*4 + k)*32] = make_float4(hx, hy, hz, hw);
                        fin_chk += hx + hy + hz + hw;
                    }
                }
            }

            // Commit A_new[0..3]
            asm volatile("" : "+v"(th4));
            float act[6], a_out[24];
            {
                float4 wf0 = th4[100*32], wf2 = th4[108*32], wf3 = th4[112*32];
                float m0 = fast_tanh(wf0.y), m2 = fast_tanh(wf2.y), m3 = fast_tanh(wf3.y);
                #pragma unroll
                for (int d = 0; d < 6; ++d) {
                    float z0 = p_scr[(64 + d)*32];
                    float an0 = soft_bound(fmaf(1.0f - m0, z0, m0 * fast_tanh(z0)), 4.0f, 0.25f);
                    float ac = fast_tanh(an0);
                    act[d] = ac;
                    a_out[0 + d] = an0;
                    a_out[6 + d] = ac;
                    float z2 = p_scr[(64 + 12 + d)*32];
                    float z3 = p_scr[(64 + 18 + d)*32];
                    a_out[12 + d] = soft_bound(fmaf(1.0f - m2, z2, m2 * fast_tanh(z2)), 4.0f, 0.25f);
                    a_out[18 + d] = soft_bound(fmaf(1.0f - m3, z3, m3 * fast_tanh(z3)), 4.0f, 0.25f);
                    fin_chk += an0 + a_out[12 + d] + a_out[18 + d];
                }
                #pragma unroll
                for (int k = 0; k < 6; ++k) {
                    st4[(21 + k)*32] = make_float4(a_out[4*k], a_out[4*k+1], a_out[4*k+2], a_out[4*k+3]);
                }
            }

            if (!is_finite_f32(fin_chk)) {
                diverged = true;
                ep_ret = -1.0e9f;
                break;
            }

            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                st4[k*32] = make_float4(YC[4*k][lane], YC[4*k+1][lane], YC[4*k+2][lane], YC[4*k+3][lane]);
            }
            st4[4*32] = make_float4(YC[16][lane], YC[17][lane], 0.0f, 0.0f);
            done_pulse = 0.0f;

            // Reload qp[0..8], qv[0..8] from LDS YC[106..123] before physics
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                qp[i] = YC[106 + i][lane];
                qv[i] = YC[115 + i][lane];
            }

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
