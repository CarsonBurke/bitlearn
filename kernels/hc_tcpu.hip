// Bare-metal AMD RDNA 4 (gfx1201) L3-Resident Full-SIMD Soft-Wired Residual B_24 Register Machine
// (`TensorCPU v6` / `W32-L3`) + CleanRL Online Welford Obs Norm + ART-v3 Exact MuJoCo Physics.
//
// Hardware-optimal RDNA 4 architecture:
//   - 1 wave32 = 32 unseen M_0 lives (1 lane/life -> 100% SIMD utilization on ART-v3 physics!).
//   - Dispatched in chunks of <= 256 waves (8,192 lives):
//       * M[0..3] (K=4) + Welford stats (297 uint4s/life = 4,752 B/life) = 37.125 MiB for 256 waves,
//         fitting 100% inside the 64 MiB L3 Infinity Cache (0 GDDR6 DRAM thrashing across 8,000 steps!).
//   - V[0..3] (`RV[4][12] = 48 VGPRs`), S[0..3] (`4 VGPRs`), I (`RI[12]`) live 100% in VGPRs;
//     Z_t (`PL[24..35][lane]`) lives inside the existing PL[53][32] = 6,784 B LDS -> 0 VGPR spills!
//   - 100% continuous, zero-bias B_24-equivariant ISA (every opcode is bit-exact identity at w == 0).

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

#define TCPU_W 24
#define TCPU_K 4
#define TCPU_NV 4
#define TCPU_NS 4
#define TCPU_MU4 72
#define TCPU_WELFORD_BASE (TCPU_K * TCPU_MU4)        // 288
#define TCPU_L3_U4_PER_LIFE (TCPU_WELFORD_BASE + 9)  // 4*72 (M0..M3) + 9 (Welford om[17], ov[17]) = 297 (4,752 B/life)
#define TCPU_MAX_OPS 48
#define TCPU_OP_U32 16
#define TCPU_INIT_SCALE 0.20412415f                  // 1 / sqrt(24)
#define TCPU_RMS_COUNT_INIT 1e-4f
#define TCPU_REW_COUNT_INIT 1.0f
#define TCPU_RMS_EPS 1e-8f
#define TCPU_RMS_CLIP 10.0f

__constant__ float C_MASS[7] = {6.250209f, 1.543515f, 1.587448f, 1.095397f, 1.438075f, 1.200837f, 0.884519f};
__constant__ float C_INERTIA[7] = {0.897118f, 0.016844f, 0.018267f, 0.006352f, 0.013740f, 0.008222f, 0.003529f};
__constant__ float C_COM_X[7] = {0.152390f, 0.100000f, -0.140000f, 0.030000f, -0.070000f, 0.065000f, 0.045000f};
__constant__ float C_COM_Z[7] = {0.025400f, -0.130000f, -0.070000f, -0.097000f, -0.120000f, -0.090000f, -0.070000f};
__constant__ float C_JNT_MIN[6] = {-0.52f, -0.785f, -0.4f, -1.0f, -1.2f, -0.5f};
__constant__ float C_JNT_MAX[6] = {1.05f, 0.785f, 0.785f, 0.7f, 0.87f, 0.5f};
__constant__ float C_BODY_INVW0[7] = {0.06416f, 0.09691f, 0.12721f, 0.24375f, 0.08148f, 0.13200f, 0.26614f};
__constant__ float C_DOF_INVW0[6]  = {2.72979f, 5.89325f, 8.89488f, 3.08139f, 6.88280f, 9.46813f};
__constant__ uint8_t C_BODY_HMASK[7] = {0x01, 0x03, 0x07, 0x0F, 0x11, 0x31, 0x71};
__constant__ uint8_t C_CP2_BODY[16] = {3,3, 6,6, 2,2, 5,5, 1,1, 4,4, 0,0,0,0};
__constant__ float C_CP2_LX[16] = {
    0.05507f, 0.00493f, 0.08452f, 0.00548f, -0.00554f,-0.27446f, 0.12485f, 0.00515f,
    0.01128f, 0.18872f,-0.13609f,-0.00391f,  0.50000f,-0.50000f, 0.48535f, 0.71465f
};
__constant__ float C_CP2_LZ[16] = {
   -0.18759f,-0.00641f,-0.12777f,-0.01223f, -0.00351f,-0.13649f,-0.17749f,-0.00251f,
   -0.01531f,-0.24469f,-0.23542f,-0.00458f,  0.00000f, 0.00000f, 0.00328f, 0.19672f
};

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ bool is_finite_f32(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float cauchy_damp(float g) {
    return __fdividef(1.0f, 1.0f + g * g);
}

__device__ __forceinline__ uint32_t pack_f16x2(float a, float b) {
    f16x2 v = {(_Float16)a, (_Float16)b};
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ f16x2 unpack_f16x2(uint32_t u) {
    return *reinterpret_cast<const f16x2*>(&u);
}

__device__ __forceinline__ uint32_t f16x2_to_u32(f16x2 v) {
    return *reinterpret_cast<const uint32_t*>(&v);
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

__device__ __forceinline__ void tcpu_fill_step_z(
    uint32_t (*PL)[32], int lane, uint64_t lseed, uint64_t step_idx
) {
    uint64_t h = lseed ^ 0x5A5A1234ABCD9876ULL ^ (step_idx * 0xD6E8FEB86659FD93ULL);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        h = splitmix64(h);
        float u1 = ((float)((uint32_t)(h >> 40)) + 0.5f) * (1.0f / 16777216.0f);
        float u2 = ((float)((uint32_t)((h >> 16) & 0xFFFFFFULL)) + 0.5f) * (1.0f / 16777216.0f);
        float r = sqrtf(-2.0f * __logf(fmaxf(u1, 1e-7f)));
        float th = 6.2831853071795864769f * u2;
        PL[24 + i][lane] = pack_f16x2(r * __cosf(th), r * __sinf(th));
    }
}

// ============================================================================
// ART-v3: Exact MuJoCo Euler 2-Cholesky L*z Physics (1,344 B LDS for 8 lives/wave)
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

__device__ __forceinline__ void hc_substep_art3(
    float qp[9], float qv[9], const float act[6],
    uint32_t (*LP)[32], int lane, int pgs_iters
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

    // Do capsule detection NOW so ct[7] and st[7] (14 VGPRs) die before M[36] is born!
    int n_act = 0;
    uint32_t act_b_pack = 0u;
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        int b = C_CP2_BODY[c];
        float pz = jz[b] - st[b]*C_CP2_LX[c] + ct[b]*C_CP2_LZ[c];
        float phi = pz - CAP_R;
        if (phi < 0.f && n_act < 4) {
            float px_rel = (jx[b] - jx[0]) + ct[b]*C_CP2_LX[c] + st[b]*C_CP2_LZ[c];
            act_b_pack |= ((uint32_t)b << (n_act * 4));
            LP[33 + n_act][lane] = __float_as_uint(px_rel);
            LP[37 + n_act][lane] = __float_as_uint(phi);
            ++n_act;
        }
    }

    float M[36];
    #pragma unroll
    for (int i = 0; i < 36; ++i) M[i] = 0.f;
    M[26] = 14.0f; M[35] = 14.0f;
    M[0] = 0.1f; M[2] = 0.1f; M[5] = 0.1f;
    M[6] = 0.1f; M[8] = 0.1f; M[11] = 0.1f;

    float qf[9];
    qf[0] = clampf(act[2], -1.f, 1.f)*60.f  - 120.f*qp[5] - 3.0f*qv[5];
    qf[1] = clampf(act[1], -1.f, 1.f)*90.f  - 180.f*qp[4] - 4.5f*qv[4];
    qf[2] = clampf(act[0], -1.f, 1.f)*120.f - 240.f*qp[3] - 6.0f*qv[3];
    qf[3] = clampf(act[5], -1.f, 1.f)*30.f  - 60.f *qp[8] - 1.5f*qv[8];
    qf[4] = clampf(act[4], -1.f, 1.f)*60.f  - 120.f*qp[7] - 3.0f*qv[7];
    qf[5] = clampf(act[3], -1.f, 1.f)*120.f - 180.f*qp[6] - 4.5f*qv[6];
    qf[6] = 0.f; qf[7] = 0.f; qf[8] = 0.f;

    // Stream ajx/ajz/macx/macz along the two legs with 2 scalars instead of 35 array VGPRs
    float w0 = qv[2], w02 = w0 * w0;
    { float mb=C_MASS[0], Ib=C_INERTIA[0], dz=cz[0]-jz[0], dx=-(cx[0]-jx[0]);
      float fx = mb * (-w02 * (cx[0] - jx[0]));
      float fz = mb * (-w02 * (cz[0] - jz[0]) + GRAV);
      qf[8]-=fx; qf[7]-=fz; qf[6]-=(dz*fx+dx*fz);
      M[18]+=mb*(dz*dz+dx*dx)+Ib; M[25]+=mb*dx; M[33]+=mb*dz; }
    { // Back leg: 1 -> 2 -> 3
      float ax = -w02*(jx[1]-jx[0]), az = -w02*(jz[1]-jz[0]);
      float w1 = w0 + qv[3], w12 = w1 * w1;
      { float mb=C_MASS[1], Ib=C_INERTIA[1], fx=mb*(ax-w12*(cx[1]-jx[1])), fz=mb*(az-w12*(cz[1]-jz[1])+GRAV);
        float dz2=cz[1]-jz[1], dx2=-(cx[1]-jx[1]), dz6=cz[1]-jz[0], dx6=-(cx[1]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[2]-=(dz2*fx+dx2*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[5]+=mb*(dz2*dz2+dx2*dx2)+Ib; M[14]+=mb*(dz6*dz2+dx6*dx2)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
        M[21]+=mb*dx2; M[25]+=mb*dx6; M[29]+=mb*dz2; M[33]+=mb*dz6; }
      ax -= w12*(jx[2]-jx[1]); az -= w12*(jz[2]-jz[1]);
      float w2 = w1 + qv[4], w22 = w2 * w2;
      { float mb=C_MASS[2], Ib=C_INERTIA[2], fx=mb*(ax-w22*(cx[2]-jx[2])), fz=mb*(az-w22*(cz[2]-jz[2])+GRAV);
        float dz1=cz[2]-jz[2], dx1=-(cx[2]-jx[2]), dz2=cz[2]-jz[1], dx2=-(cx[2]-jx[1]), dz6=cz[2]-jz[0], dx6=-(cx[2]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[1]-=(dz1*fx+dx1*fz); qf[2]-=(dz2*fx+dx2*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[2]+=mb*(dz1*dz1+dx1*dx1)+Ib; M[4]+=mb*(dz2*dz1+dx2*dx1)+Ib; M[5]+=mb*(dz2*dz2+dx2*dx2)+Ib;
        M[13]+=mb*(dz6*dz1+dx6*dx1)+Ib; M[14]+=mb*(dz6*dz2+dx6*dx2)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
        M[20]+=mb*dx1; M[21]+=mb*dx2; M[25]+=mb*dx6; M[28]+=mb*dz1; M[29]+=mb*dz2; M[33]+=mb*dz6; }
      ax -= w22*(jx[3]-jx[2]); az -= w22*(jz[3]-jz[2]);
      float w3 = w2 + qv[5], w32 = w3 * w3;
      { float mb=C_MASS[3], Ib=C_INERTIA[3], fx=mb*(ax-w32*(cx[3]-jx[3])), fz=mb*(az-w32*(cz[3]-jz[3])+GRAV);
        float dz0=cz[3]-jz[3], dx0=-(cx[3]-jx[3]), dz1=cz[3]-jz[2], dx1=-(cx[3]-jx[2]), dz2=cz[3]-jz[1], dx2=-(cx[3]-jx[1]), dz6=cz[3]-jz[0], dx6=-(cx[3]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[0]-=(dz0*fx+dx0*fz); qf[1]-=(dz1*fx+dx1*fz); qf[2]-=(dz2*fx+dx2*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[0]+=mb*(dz0*dz0+dx0*dx0)+Ib; M[1]+=mb*(dz1*dz0+dx1*dx0)+Ib; M[2]+=mb*(dz1*dz1+dx1*dx1)+Ib;
        M[3]+=mb*(dz2*dz0+dx2*dx0)+Ib; M[4]+=mb*(dz2*dz1+dx2*dx1)+Ib; M[5]+=mb*(dz2*dz2+dx2*dx2)+Ib;
        M[12]+=mb*(dz6*dz0+dx6*dx0)+Ib; M[13]+=mb*(dz6*dz1+dx6*dx1)+Ib; M[14]+=mb*(dz6*dz2+dx6*dx2)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
        M[19]+=mb*dx0; M[20]+=mb*dx1; M[21]+=mb*dx2; M[25]+=mb*dx6; M[27]+=mb*dz0; M[28]+=mb*dz1; M[29]+=mb*dz2; M[33]+=mb*dz6; }
    }
    { // Front leg: 4 -> 5 -> 6
      float ax = -w02*(jx[4]-jx[0]), az = -w02*(jz[4]-jz[0]);
      float w4 = w0 + qv[6], w42 = w4 * w4;
      { float mb=C_MASS[4], Ib=C_INERTIA[4], fx=mb*(ax-w42*(cx[4]-jx[4])), fz=mb*(az-w42*(cz[4]-jz[4])+GRAV);
        float dz5=cz[4]-jz[4], dx5=-(cx[4]-jx[4]), dz6=cz[4]-jz[0], dx6=-(cx[4]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[5]-=(dz5*fx+dx5*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[11]+=mb*(dz5*dz5+dx5*dx5)+Ib; M[17]+=mb*(dz6*dz5+dx6*dx5)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
        M[24]+=mb*dx5; M[25]+=mb*dx6; M[32]+=mb*dz5; M[33]+=mb*dz6; }
      ax -= w42*(jx[5]-jx[4]); az -= w42*(jz[5]-jz[4]);
      float w5 = w4 + qv[7], w52 = w5 * w5;
      { float mb=C_MASS[5], Ib=C_INERTIA[5], fx=mb*(ax-w52*(cx[5]-jx[5])), fz=mb*(az-w52*(cz[5]-jz[5])+GRAV);
        float dz4=cz[5]-jz[5], dx4=-(cx[5]-jx[5]), dz5=cz[5]-jz[4], dx5=-(cx[5]-jx[4]), dz6=cz[5]-jz[0], dx6=-(cx[5]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[4]-=(dz4*fx+dx4*fz); qf[5]-=(dz5*fx+dx5*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[8]+=mb*(dz4*dz4+dx4*dx4)+Ib; M[10]+=mb*(dz5*dz4+dx5*dx4)+Ib; M[11]+=mb*(dz5*dz5+dx5*dx5)+Ib;
        M[16]+=mb*(dz6*dz4+dx6*dx4)+Ib; M[17]+=mb*(dz6*dz5+dx6*dx5)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
        M[23]+=mb*dx4; M[24]+=mb*dx5; M[25]+=mb*dx6; M[31]+=mb*dz4; M[32]+=mb*dz5; M[33]+=mb*dz6; }
      ax -= w52*(jx[6]-jx[5]); az -= w52*(jz[6]-jz[5]);
      float w6 = w5 + qv[8], w62 = w6 * w6;
      { float mb=C_MASS[6], Ib=C_INERTIA[6], fx=mb*(ax-w62*(cx[6]-jx[6])), fz=mb*(az-w62*(cz[6]-jz[6])+GRAV);
        float dz3=cz[6]-jz[6], dx3=-(cx[6]-jx[6]), dz4=cz[6]-jz[5], dx4=-(cx[6]-jx[5]), dz5=cz[6]-jz[4], dx5=-(cx[6]-jx[4]), dz6=cz[6]-jz[0], dx6=-(cx[6]-jx[0]);
        qf[8]-=fx; qf[7]-=fz; qf[3]-=(dz3*fx+dx3*fz); qf[4]-=(dz4*fx+dx4*fz); qf[5]-=(dz5*fx+dx5*fz); qf[6]-=(dz6*fx+dx6*fz);
        M[6]+=mb*(dz3*dz3+dx3*dx3)+Ib; M[7]+=mb*(dz4*dz3+dx4*dx3)+Ib; M[8]+=mb*(dz4*dz4+dx4*dx4)+Ib;
        M[9]+=mb*(dz5*dz3+dx5*dx3)+Ib; M[10]+=mb*(dz5*dz4+dx5*dx4)+Ib; M[11]+=mb*(dz5*dz5+dx5*dx5)+Ib;
        M[15]+=mb*(dz6*dz3+dx6*dx3)+Ib; M[16]+=mb*(dz6*dz4+dx6*dx4)+Ib; M[17]+=mb*(dz6*dz5+dx6*dx5)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
        M[22]+=mb*dx3; M[23]+=mb*dx4; M[24]+=mb*dx5; M[25]+=mb*dx6; M[30]+=mb*dz3; M[31]+=mb*dz4; M[32]+=mb*dz5; M[33]+=mb*dz6; }
    }

    uint32_t lim_mask = 0u, lim_neg_mask = 0u;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        float q = qp[3 + j];
        if (q < C_JNT_MIN[j]) lim_mask |= (1u << j);
        else if (q > C_JNT_MAX[j]) { lim_mask |= (1u << j); lim_neg_mask |= (1u << j); }
    }

    float inv_d[9], z[9];
    if (n_act > 0 || lim_mask != 0u) {
        sparse_chol_factor_vgpr(M, M, inv_d);
        sparse_fwd_sub(M, inv_d, qf, z);

        #pragma nounroll
        for (int s = 0; s < n_act; ++s) {
            int b = (int)((act_b_pack >> (s * 4)) & 0xFu);
            float px = jx[0] + __uint_as_float(LP[33 + s][lane]);
            float phi = __uint_as_float(LP[37 + s][lane]);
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
            sparse_fwd_sub(M, inv_d, jn, yn);
            sparse_fwd_sub(M, inv_d, jt, yt);

            float wnn=0.f, wnt=0.f, wtt=0.f;
            #pragma unroll
            for (int i = 0; i < 9; ++i) {
                wnn = fmaf(yn[i], yn[i], wnn); wnt = fmaf(yn[i], yt[i], wnt); wtt = fmaf(yt[i], yt[i], wtt);
            }
            bool hi_leg = (b >= 4);
            uint32_t py0 = pack_f16x2(hi_leg ? yn[3] : yn[0], hi_leg ? yn[4] : yn[1]);
            uint32_t py1 = pack_f16x2(hi_leg ? yn[5] : yn[2], yn[6]);
            uint32_t py2 = pack_f16x2(yn[7], yn[8]);
            uint32_t py3 = pack_f16x2(hi_leg ? yt[3] : yt[0], hi_leg ? yt[4] : yt[1]);
            uint32_t py4 = pack_f16x2(hi_leg ? yt[5] : yt[2], yt[6]);
            uint32_t py5 = pack_f16x2(yt[7], yt[8]);

            float vn = qv[1] + jn[6]*qv[2] + jn[2]*qv[3] + jn[1]*qv[4] + jn[0]*qv[5] + jn[5]*qv[6] + jn[4]*qv[7] + jn[3]*qv[8];
            float vt = qv[0] + jt[6]*qv[2] + jt[2]*qv[3] + jt[1]*qv[4] + jt[0]*qv[5] + jt[5]*qv[6] + jt[4]*qv[7] + jt[3]*qv[8];
            float imp = mj_solimp(-phi, 0.01f);
            float Re = __fdividef(1.0f - imp, imp) * (C_BODY_INVW0[b] * PYR_SCALE);
            float bvt = B_SOL * MU * vt;
            uint32_t pk0 = pack_f16x2(wnn, wnt);
            uint32_t pk1 = pack_f16x2(wtt, Re);
            uint32_t pk2 = pack_f16x2(bvt, __fdividef(1.f, wnn + 2.f*MU*wnt + MU2*wtt + Re));
            uint32_t pk3 = pack_f16x2(__fdividef(1.f, wnn - 2.f*MU*wnt + MU2*wtt + Re), __fdividef(1.f, wnn + 0.5f*Re));
            float aref0 = -B_SOL * vn - K_SOL * imp * phi;

            if (s == 0) {
                LP[42][lane]=py0; LP[43][lane]=py1; LP[44][lane]=py2;
                LP[45][lane]=py3; LP[46][lane]=py4; LP[47][lane]=py5;
                LP[48][lane]=pk0; LP[49][lane]=pk1; LP[50][lane]=pk2; LP[51][lane]=pk3;
                LP[52][lane]=__float_as_uint(aref0);
            } else {
                int k = s - 1;
                LP[k*6 + 0][lane]=py0; LP[k*6 + 1][lane]=py1; LP[k*6 + 2][lane]=py2;
                LP[k*6 + 3][lane]=py3; LP[k*6 + 4][lane]=py4; LP[k*6 + 5][lane]=py5;
                LP[18 + k*4 + 0][lane]=pk0; LP[18 + k*4 + 1][lane]=pk1;
                LP[18 + k*4 + 2][lane]=pk2; LP[18 + k*4 + 3][lane]=pk3;
                LP[30 + k][lane] = __float_as_uint(aref0);
            }
        }

        int n_lim = 0;
        uint32_t lim_hi_mask = 0u;
        uint32_t l0_y0=0, l0_y1=0, l0_y2=0, l0_r=0;
        float l0_rhs = 0.f, l1_rhs = 0.f, l2_rhs = 0.f;
        if (lim_mask != 0u) {
            uint32_t m = lim_mask;
            #pragma nounroll
            while (m != 0u && n_lim < 3) {
                int j = __ffs(m) - 1;
                m &= (m - 1u);
                float qj = (j<3)?((j==0)?qp[3]:((j==1)?qp[4]:qp[5])):((j==3)?qp[6]:((j==4)?qp[7]:qp[8]));
                float vj = (j<3)?((j==0)?qv[3]:((j==1)?qv[4]:qv[5])):((j==3)?qv[6]:((j==4)?qv[7]:qv[8]));
                float lsgn = ((lim_neg_mask >> j) & 1u) ? -1.f : 1.f;
                float lp = ((lim_neg_mask >> j) & 1u) ? (C_JNT_MAX[j] - qj) : (qj - C_JNT_MIN[j]);
                float y0 = 0.f, y1 = 0.f, y2 = 0.f, y6, y7, y8;
                if (j == 2) { y0 = lsgn*inv_d[0]; y1 = (-M[1]*y0)*inv_d[1]; y2 = fmaf(-M[4],y1,-M[3]*y0)*inv_d[2]; }
                else if (j == 1) { y1 = lsgn*inv_d[1]; y2 = (-M[4]*y1)*inv_d[2]; }
                else if (j == 0) { y2 = lsgn*inv_d[2]; }
                else if (j == 5) { y0 = lsgn*inv_d[3]; y1 = (-M[7]*y0)*inv_d[4]; y2 = fmaf(-M[10],y1,-M[9]*y0)*inv_d[5]; }
                else if (j == 4) { y1 = lsgn*inv_d[4]; y2 = (-M[10]*y1)*inv_d[5]; }
                else { y2 = lsgn*inv_d[5]; }
                if (j < 3) {
                    y6 = fmaf(-M[14],y2,fmaf(-M[13],y1,-M[12]*y0))*inv_d[6];
                    y7 = fmaf(-M[25],y6,fmaf(-M[21],y2,fmaf(-M[20],y1,-M[19]*y0)))*inv_d[7];
                    y8 = fmaf(-M[34],y7,fmaf(-M[33],y6,fmaf(-M[29],y2,fmaf(-M[28],y1,-M[27]*y0))))*inv_d[8];
                } else {
                    lim_hi_mask |= (1u << n_lim);
                    y6 = fmaf(-M[17],y2,fmaf(-M[16],y1,-M[15]*y0))*inv_d[6];
                    y7 = fmaf(-M[25],y6,fmaf(-M[24],y2,fmaf(-M[23],y1,-M[22]*y0)))*inv_d[7];
                    y8 = fmaf(-M[34],y7,fmaf(-M[33],y6,fmaf(-M[32],y2,fmaf(-M[31],y1,-M[30]*y0))))*inv_d[8];
                }
                float wl = y0*y0 + y1*y1 + y2*y2 + y6*y6 + y7*y7 + y8*y8;
                float imp = mj_solimp(-lp, 0.03f);
                float R_lim = __fdividef(1.0f - imp, imp) * C_DOF_INVW0[j];
                float rhs = -B_SOL * (lsgn * vj) - K_SOL * imp * lp;
                float inv_w = __fdividef(1.f, wl + R_lim);
                uint32_t py0 = pack_f16x2(y0, y1), py1 = pack_f16x2(y2, y6), py2 = pack_f16x2(y7, y8);
                uint32_t pr = pack_f16x2(R_lim, inv_w);
                if (n_lim == 0) { l0_y0=py0; l0_y1=py1; l0_y2=py2; l0_r=pr; l0_rhs=rhs; }
                else {
                    int k = n_lim - 1;
                    LP[33 + k*3 + 0][lane]=py0; LP[33 + k*3 + 1][lane]=py1; LP[33 + k*3 + 2][lane]=py2;
                    LP[39 + k][lane]=pr;
                    if (k == 0) l1_rhs = rhs; else l2_rhs = rhs;
                }
                ++n_lim;
            }
            if (n_lim > 1) LP[41][lane] = pack_f16x2(l1_rhs, l2_rhs);
        }

        float fp0=0.f, fm0=0.f, f00=0.f, fp1=0.f, fm1=0.f, f01=0.f;
        float fp2=0.f, fm2=0.f, f02=0.f, fp3=0.f, fm3=0.f, f03=0.f;
        float fl0=0.f, fl1=0.f, fl2=0.f;

        #pragma nounroll
        for (int it = 0; it < pgs_iters; ++it) {
            float max_df = 0.f;
            #pragma nounroll
            for (int l = 0; l < n_lim; ++l) {
                uint32_t u0, u1, u2, ur;
                float rhs;
                if (l == 0) { u0=l0_y0; u1=l0_y1; u2=l0_y2; ur=l0_r; rhs=l0_rhs; }
                else {
                    int k = l - 1;
                    u0=LP[33+k*3+0][lane]; u1=LP[33+k*3+1][lane]; u2=LP[33+k*3+2][lane]; ur=LP[39+k][lane];
                    f16x2 rh2 = unpack_f16x2(LP[41][lane]);
                    rhs = (k == 0) ? (float)rh2.x : (float)rh2.y;
                }
                f16x2 p0=unpack_f16x2(u0), p1=unpack_f16x2(u1), p2=unpack_f16x2(u2), pr=unpack_f16x2(ur);
                float y0=(float)p0.x, y1=(float)p0.y, y2=(float)p1.x, y6=(float)p1.y, y7=(float)p2.x, y8=(float)p2.y;
                float Rl=(float)pr.x, iwl=(float)pr.y;
                bool hi = ((lim_hi_mask >> l) & 1u) != 0u;
                float za = hi ? z[3] : z[0], zb = hi ? z[4] : z[1], zc = hi ? z[5] : z[2];
                float al = fmaf(y0, za, fmaf(y1, zb, fmaf(y2, zc, fmaf(y6, z[6], fmaf(y7, z[7], y8*z[8])))));
                float cur_fl = (l==0)?fl0:((l==1)?fl1:fl2);
                float res = al - rhs + Rl * cur_fl;
                float nf = fmaxf(0.f, cur_fl - res * iwl);
                float df = nf - cur_fl;
                if (l==0) fl0=nf; else if (l==1) fl1=nf; else fl2=nf;
                max_df = fmaxf(max_df, fabsf(df));
                if (hi) { z[3]=fmaf(df,y0,z[3]); z[4]=fmaf(df,y1,z[4]); z[5]=fmaf(df,y2,z[5]); }
                else    { z[0]=fmaf(df,y0,z[0]); z[1]=fmaf(df,y1,z[1]); z[2]=fmaf(df,y2,z[2]); }
                z[6]=fmaf(df,y6,z[6]); z[7]=fmaf(df,y7,z[7]); z[8]=fmaf(df,y8,z[8]);
            }
            #pragma nounroll
            for (int s = 0; s < n_act; ++s) {
                int b = (int)((act_b_pack >> (s * 4)) & 0xFu);
                bool hi = (b >= 4);
                uint32_t u0,u1,u2,u3,u4,u5, k0,k1,k2,k3;
                float aref0;
                if (s == 0) {
                    u0=LP[42][lane]; u1=LP[43][lane]; u2=LP[44][lane];
                    u3=LP[45][lane]; u4=LP[46][lane]; u5=LP[47][lane];
                    k0=LP[48][lane]; k1=LP[49][lane]; k2=LP[50][lane]; k3=LP[51][lane];
                    aref0 = __uint_as_float(LP[52][lane]);
                } else {
                    int k = s - 1;
                    u0=LP[k*6+0][lane]; u1=LP[k*6+1][lane]; u2=LP[k*6+2][lane];
                    u3=LP[k*6+3][lane]; u4=LP[k*6+4][lane]; u5=LP[k*6+5][lane];
                    k0=LP[18+k*4+0][lane]; k1=LP[18+k*4+1][lane]; k2=LP[18+k*4+2][lane]; k3=LP[18+k*4+3][lane];
                    aref0 = __uint_as_float(LP[30 + k][lane]);
                }
                f16x2 q0=unpack_f16x2(u0), q1=unpack_f16x2(u1), q2=unpack_f16x2(u2);
                f16x2 q3=unpack_f16x2(u3), q4=unpack_f16x2(u4), q5=unpack_f16x2(u5);
                float yn0=(float)q0.x, yn1=(float)q0.y, yn2=(float)q1.x, yn6=(float)q1.y, yn7=(float)q2.x, yn8=(float)q2.y;
                float yt0=(float)q3.x, yt1=(float)q3.y, yt2=(float)q4.x, yt6=(float)q4.y, yt7=(float)q5.x, yt8=(float)q5.y;
                float za = hi ? z[3] : z[0], zb = hi ? z[4] : z[1], zc = hi ? z[5] : z[2];
                float an = fmaf(yn0, za, fmaf(yn1, zb, fmaf(yn2, zc, fmaf(yn6, z[6], fmaf(yn7, z[7], yn8*z[8])))));
                float at = fmaf(yt0, za, fmaf(yt1, zb, fmaf(yt2, zc, fmaf(yt6, z[6], fmaf(yt7, z[7], yt8*z[8])))));
                f16x2 c0=unpack_f16x2(k0), c1=unpack_f16x2(k1), c2=unpack_f16x2(k2), c3=unpack_f16x2(k3);
                float wnn=(float)c0.x, wnt=(float)c0.y, wtt=(float)c1.x, Re=(float)c1.y;
                float bvt=(float)c2.x, iwp=(float)c2.y, iwm=(float)c3.x, iw0=(float)c3.y;
                float half_Re = 0.5f * Re;
                float dp_an=wnn+MU*wnt, dp_at=wnt+MU*wtt, dm_an=wnn-MU*wnt, dm_at=wnt-MU*wtt;
                float cur_fp = (s==0)?fp0:((s==1)?fp1:((s==2)?fp2:fp3));
                float cur_fm = (s==0)?fm0:((s==1)?fm1:((s==2)?fm2:fm3));
                float cur_f0 = (s==0)?f00:((s==1)?f01:((s==2)?f02:f03));
                float old_fn=cur_fp+cur_fm+cur_f0, old_ft=MU*(cur_fp-cur_fm);
                float arefp=aref0-bvt, arefm=aref0+bvt;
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
                if (s==0) { fp0=cur_fp; fm0=cur_fm; f00=cur_f0; }
                else if (s==1) { fp1=cur_fp; fm1=cur_fm; f01=cur_f0; }
                else if (s==2) { fp2=cur_fp; fm2=cur_fm; f02=cur_f0; }
                else { fp3=cur_fp; fm3=cur_fm; f03=cur_f0; }
                float dfn = (cur_fp + cur_fm + cur_f0) - old_fn;
                float dft = MU * (cur_fp - cur_fm) - old_ft;
                max_df = fmaxf(max_df, fmaxf(fabsf(dfn), fabsf(dft)));
                if (hi) {
                    z[3]=fmaf(dfn,yn0,fmaf(dft,yt0,z[3])); z[4]=fmaf(dfn,yn1,fmaf(dft,yt1,z[4])); z[5]=fmaf(dfn,yn2,fmaf(dft,yt2,z[5]));
                } else {
                    z[0]=fmaf(dfn,yn0,fmaf(dft,yt0,z[0])); z[1]=fmaf(dfn,yn1,fmaf(dft,yt1,z[1])); z[2]=fmaf(dfn,yn2,fmaf(dft,yt2,z[2]));
                }
                z[6]=fmaf(dfn,yn6,fmaf(dft,yt6,z[6])); z[7]=fmaf(dfn,yn7,fmaf(dft,yt7,z[7])); z[8]=fmaf(dfn,yn8,fmaf(dft,yt8,z[8]));
            }
            if (max_df < 0.05f) break;
        }
        sparse_mul_L(M, z, qf);
        // Reconstruct M = L * L^T IN-PLACE in reverse order 35 -> 0 (every M[i] only reads M[j <= i]!)
        M[35]=fmaf(M[27],M[27],fmaf(M[28],M[28],fmaf(M[29],M[29],fmaf(M[30],M[30],fmaf(M[31],M[31],fmaf(M[32],M[32],fmaf(M[33],M[33],fmaf(M[34],M[34],M[35]*M[35]))))))));
        M[34]=fmaf(M[27],M[19],fmaf(M[28],M[20],fmaf(M[29],M[21],fmaf(M[30],M[22],fmaf(M[31],M[23],fmaf(M[32],M[24],fmaf(M[33],M[25],M[34]*M[26])))))));
        M[33]=fmaf(M[27],M[12],fmaf(M[28],M[13],fmaf(M[29],M[14],fmaf(M[30],M[15],fmaf(M[31],M[16],fmaf(M[32],M[17],M[33]*M[18]))))));
        M[32]=fmaf(M[30],M[9],fmaf(M[31],M[10],M[32]*M[11])); M[31]=fmaf(M[30],M[7],M[31]*M[8]); M[30]=M[30]*M[6];
        M[29]=fmaf(M[27],M[3],fmaf(M[28],M[4],M[29]*M[5])); M[28]=fmaf(M[27],M[1],M[28]*M[2]); M[27]=M[27]*M[0];
        M[26]=fmaf(M[19],M[19],fmaf(M[20],M[20],fmaf(M[21],M[21],fmaf(M[22],M[22],fmaf(M[23],M[23],fmaf(M[24],M[24],fmaf(M[25],M[25],M[26]*M[26])))))));
        M[25]=fmaf(M[19],M[12],fmaf(M[20],M[13],fmaf(M[21],M[14],fmaf(M[22],M[15],fmaf(M[23],M[16],fmaf(M[24],M[17],M[25]*M[18]))))));
        M[24]=fmaf(M[22],M[9],fmaf(M[23],M[10],M[24]*M[11])); M[23]=fmaf(M[22],M[7],M[23]*M[8]); M[22]=M[22]*M[6];
        M[21]=fmaf(M[19],M[3],fmaf(M[20],M[4],M[21]*M[5])); M[20]=fmaf(M[19],M[1],M[20]*M[2]); M[19]=M[19]*M[0];
        M[18]=fmaf(M[12],M[12],fmaf(M[13],M[13],fmaf(M[14],M[14],fmaf(M[15],M[15],fmaf(M[16],M[16],fmaf(M[17],M[17],M[18]*M[18]))))));
        M[17]=fmaf(M[15],M[9],fmaf(M[16],M[10],M[17]*M[11])); M[16]=fmaf(M[15],M[7],M[16]*M[8]); M[15]=M[15]*M[6];
        M[14]=fmaf(M[12],M[3],fmaf(M[13],M[4],M[14]*M[5])); M[13]=fmaf(M[12],M[1],M[13]*M[2]); M[12]=M[12]*M[0];
        M[11]=fmaf(M[9],M[9],fmaf(M[10],M[10],M[11]*M[11])); M[10]=fmaf(M[9],M[7],M[10]*M[8]); M[9]=M[9]*M[6];
        M[8]=fmaf(M[7],M[7],M[8]*M[8]); M[7]=M[7]*M[6]; M[6]=M[6]*M[6];
        M[5]=fmaf(M[3],M[3],fmaf(M[4],M[4],M[5]*M[5])); M[4]=fmaf(M[3],M[1],M[4]*M[2]); M[3]=M[3]*M[0];
        M[2]=fmaf(M[1],M[1],M[2]*M[2]); M[1]=M[1]*M[0]; M[0]=M[0]*M[0];
    }

    M[0] += dt * 3.0f; M[2] += dt * 4.5f; M[5] += dt * 6.0f;
    M[6] += dt * 1.5f; M[8] += dt * 3.0f; M[11] += dt * 4.5f;
    sparse_chol_factor_vgpr(M, M, inv_d);
    sparse_fwd_sub(M, inv_d, qf, z);

    float qacc[9];
    sparse_bwd_sub(M, inv_d, z, qacc);

    float qa[9] = {qacc[8], qacc[7], qacc[6], qacc[2], qacc[1], qacc[0], qacc[5], qacc[4], qacc[3]};
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        qv[i] += dt * qa[i];
        qp[i] += dt * qv[i];
    }
}

// ============================================================================
// CleanRL Online Welford + 100% On-Chip Zero-DRAM TensorCPU v4 (`HYB-6W`) Helpers
// ============================================================================
__device__ __forceinline__ float tcpu_welford_obs_elem(
    float x, float& mean, float& var, float count, float total
) {
    float delta = x - mean;
    float m_new = mean + delta / total;
    float v_new = fmaxf((var * count + delta * delta * count / total) / total, 0.0f);
    mean = m_new;
    var = v_new;
    return clampf((x - m_new) * rsqrtf(v_new + TCPU_RMS_EPS), -TCPU_RMS_CLIP, TCPU_RMS_CLIP);
}

__device__ __forceinline__ float tcpu_dot_s7(const float S[4], float rew_norm, float done_p, const uint32_t u[4]) {
    f16x2 a0 = unpack_f16x2(u[0]), a1 = unpack_f16x2(u[1]);
    f16x2 a2 = unpack_f16x2(u[2]), a3 = unpack_f16x2(u[3]);
    return (float)a0.x * S[0] + (float)a0.y * S[1] + (float)a1.x * S[2] + (float)a1.y * S[3]
         + (float)a2.x * rew_norm + (float)a2.y * done_p + (float)a3.x;
}

__device__ __forceinline__ void tcpu_mix_v6_reg12(
    const uint32_t RV[4][12], const uint32_t RI[12], uint32_t (*PL)[32], int lane,
    const uint32_t u[3], f16x2 out[12]
) {
    f16x2 c01 = unpack_f16x2(u[0]), c23 = unpack_f16x2(u[1]), c45 = unpack_f16x2(u[2]);
    f16x2 k0 = {c01.x, c01.x}, k1 = {c01.y, c01.y};
    f16x2 k2 = {c23.x, c23.x}, k3 = {c23.y, c23.y};
    f16x2 k4 = {c45.x, c45.x}, k5 = {c45.y, c45.y};
    bool has_z = ((float)c45.y != 0.0f);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        f16x2 acc = k0 * unpack_f16x2(RV[0][i]);
        acc += k1 * unpack_f16x2(RV[1][i]);
        acc += k2 * unpack_f16x2(RV[2][i]);
        acc += k3 * unpack_f16x2(RV[3][i]);
        acc += k4 * unpack_f16x2(RI[i]);
        if (has_z) acc += k5 * unpack_f16x2(PL[24 + i][lane]);
        out[i] = acc;
    }
}

__device__ __forceinline__ void tcpu_scatter_v4_reg12(
    uint32_t RV[4][12], const f16x2 tmp[12], const float w[4]
) {
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        if (w[d] == 0.0f) continue;
        f16x2 wd = {(_Float16)w[d], (_Float16)w[d]};
        #pragma unroll
        for (int i = 0; i < 12; ++i) {
            RV[d][i] = f16x2_to_u32(unpack_f16x2(RV[d][i]) + wd * tmp[i]);
        }
    }
}

__device__ __forceinline__ void tcpu_init_w32_l3(
    uint4* __restrict__ wp, uint32_t RV[4][12], float S[4],
    float& obs_count, float& rew_msq, float& rew_count,
    uint64_t lseed, bool zero_ram
) {
    #pragma nounroll
    for (int k = 0; k < TCPU_K; ++k) {
        int mbase = k * TCPU_MU4;
        #pragma nounroll
        for (int i = 0; i < TCPU_MU4; ++i) {
            if (zero_ram) {
                wp[(mbase + i) * 32] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                uint32_t e0 = (uint32_t)(i * 8);
                wp[(mbase + i) * 32] = make_uint4(
                    pack_f16x2(det_gauss_weight(lseed, (uint32_t)k, e0 + 0, TCPU_INIT_SCALE),
                               det_gauss_weight(lseed, (uint32_t)k, e0 + 1, TCPU_INIT_SCALE)),
                    pack_f16x2(det_gauss_weight(lseed, (uint32_t)k, e0 + 2, TCPU_INIT_SCALE),
                               det_gauss_weight(lseed, (uint32_t)k, e0 + 3, TCPU_INIT_SCALE)),
                    pack_f16x2(det_gauss_weight(lseed, (uint32_t)k, e0 + 4, TCPU_INIT_SCALE),
                               det_gauss_weight(lseed, (uint32_t)k, e0 + 5, TCPU_INIT_SCALE)),
                    pack_f16x2(det_gauss_weight(lseed, (uint32_t)k, e0 + 6, TCPU_INIT_SCALE),
                               det_gauss_weight(lseed, (uint32_t)k, e0 + 7, TCPU_INIT_SCALE))
                );
            }
        }
    }
    // Welford obs mean=0, var=1 packed as (m0, v0, m1, v1) in wp[TCPU_WELFORD_BASE..+8]
    const uint32_t f1 = 0x3F800000u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        wp[(TCPU_WELFORD_BASE + i) * 32] = make_uint4(0u, f1, 0u, f1);
    }
    wp[(TCPU_WELFORD_BASE + 8) * 32] = make_uint4(0u, f1, 0u, 0u);

    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        #pragma unroll
        for (int i = 0; i < 12; ++i) RV[d][i] = 0u;
        S[d] = 0.0f;
    }
    obs_count = TCPU_RMS_COUNT_INIT;
    rew_msq = 1.0f;
    rew_count = TCPU_REW_COUNT_INIT;
}

__device__ __forceinline__ uint32_t tcpu_welford_obs_pair(
    uint4* __restrict__ wp_slot, float x0, float x1, float count, float total
) {
    uint4 u = *wp_slot;
    float m0 = __uint_as_float(u.x), v0 = __uint_as_float(u.y);
    float m1 = __uint_as_float(u.z), v1 = __uint_as_float(u.w);
    float n0 = tcpu_welford_obs_elem(x0, m0, v0, count, total);
    float n1 = tcpu_welford_obs_elem(x1, m1, v1, count, total);
    *wp_slot = make_uint4(__float_as_uint(m0), __float_as_uint(v0), __float_as_uint(m1), __float_as_uint(v1));
    return pack_f16x2(n0, n1);
}

// ============================================================================
// Templated Full-SIMD L3-Resident TensorCPU v4 (`W32-L3`) Megakernel
// 1 wave32 = 32 unseen M_0 lives (1 lane/life -> 100% SIMD physics!)
// <= 512 waves/chunk -> 38.25 MiB M+Welford fits 100% inside 64 MiB L3 Infinity Cache!
// ============================================================================
template<bool FAST_EVOLVE>
__device__ __forceinline__ void hc_tcpu_body(
    const uint32_t* __restrict__ g_prog, // [n_orgs, TCPU_MAX_OPS * TCPU_OP_U32 + 4]
    const int* __restrict__ g_nops,      // [n_orgs]
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint4* __restrict__ g_mem_l3,        // [chunk_waves][153][32] wave-coalesced in L3!
    float* __restrict__ out_ep_returns,
    int chunk_wave_offset,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters, int mode
) {
    __shared__ uint32_t PL[53][32]; // 6,784 B LDS -> 9 waves/CU LDS limit (never LDS-bound!)
    const int lane = threadIdx.x;
    const int wg   = blockIdx.x;
    const int global_wave = chunk_wave_offset + wg;
    const int lid  = global_wave * 32 + lane;
    const bool active = (lid < B_lives);
    const int safe_lid = active ? lid : 0;

    // In FAST_EVOLVE (lives_per_org % 32 == 0), all 32 lanes share ONE org_id -> pure uniform SGPR!
    const int org_id = FAST_EVOLVE ? ((global_wave * 32) / lives_per_org) : (safe_lid / lives_per_org);
    const uint32_t* __restrict__ prog_hdr = g_prog + (size_t)org_id * (size_t)(TCPU_MAX_OPS * TCPU_OP_U32 + 4);
    const uint32_t* __restrict__ prog = prog_hdr + 4;
    const int n_ops = g_nops[org_id];
    const uint64_t lseed = life_seeds[safe_lid];
    const int base_reset = life_reset_stride[safe_lid];
    uint4* __restrict__ wp = g_mem_l3 + (size_t)wg * (size_t)(TCPU_L3_U4_PER_LIFE * 32) + lane;
    const f16x2 z2 = {(_Float16)0.f, (_Float16)0.f};

    // 100% VGPR-Resident Vector + Scalar State (ZERO DRAM for V/S ops!)
    uint32_t RV[4][12]; // 48 VGPRs: V[0..3]
    float S[4];         //  4 VGPRs: S[0..3]
    float obs_count, rew_msq, rew_count;

    tcpu_init_w32_l3(wp, RV, S, obs_count, rew_msq, rew_count, lseed, (!FAST_EVOLVE && mode == 3));

    // Pre-scan once per life whether any instruction references the Z_t excitation port (p[5] or q[5])
    bool uses_z = false;
    #pragma nounroll
    for (int pc = 0; pc < n_ops; ++pc) {
        const uint32_t* ins = prog + pc * TCPU_OP_U32;
        int op = (int)(ins[0] & 0xFFu);
        if (op == 3 || op == 6 || op == 8) {
            if (((ins[3] >> 16) & 0x7FFFu) != 0u) uses_z = true;
        } else if (op == 4 || op == 7 || op == 9) {
            if ((((ins[3] >> 16) & 0x7FFFu) != 0u) || (((ins[7] >> 16) & 0x7FFFu) != 0u)) uses_z = true;
        }
    }

    float prev_rew = 0.0f;
    bool diverged = false;

    for (int ep = 0; ep < episodes; ++ep) {
        if (!FAST_EVOLVE && mode == 7 && ep > 0) {
            tcpu_init_w32_l3(wp, RV, S, obs_count, rew_msq, rew_count, lseed, false);
            prev_rew = 0.0f;
            diverged = false;
        }
        const int ridx = base_reset + ep;
        float qp[9], qv[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            qp[i] = reset_qpos[ridx * 9 + i];
            qv[i] = reset_qvel[ridx * 9 + i];
        }

        const bool write_ram = FAST_EVOLVE ? true : ((mode != 1) && (mode != 3) && !(mode == 2 && ep >= 1));
        const bool zero_obs  = FAST_EVOLVE ? false : (mode == 6);
        float ep_ret = 0.0f;

        for (int step = 0; step < ep_len; ++step) {
            if (diverged) break;

            // 1) CleanRL per-life Welford obs norm (stats in L1/L3 wp[288..296], 0 extra VGPRs!)
            uint32_t RI[12];
            if (zero_obs) {
                #pragma unroll
                for (int i = 0; i < 11; ++i) RI[i] = 0u;
                RI[11] = pack_f16x2(0.0f, 1.0f);
            } else {
                float total = obs_count + 1.0f;
                RI[0] = tcpu_welford_obs_pair(wp + (TCPU_WELFORD_BASE + 0) * 32, qp[1], qp[2], obs_count, total);
                RI[1] = tcpu_welford_obs_pair(wp + (TCPU_WELFORD_BASE + 1) * 32, qp[3], qp[4], obs_count, total);
                RI[2] = tcpu_welford_obs_pair(wp + (TCPU_WELFORD_BASE + 2) * 32, qp[5], qp[6], obs_count, total);
                RI[3] = tcpu_welford_obs_pair(wp + (TCPU_WELFORD_BASE + 3) * 32, qp[7], qp[8], obs_count, total);
                RI[4] = tcpu_welford_obs_pair(wp + (TCPU_WELFORD_BASE + 4) * 32, qv[0], qv[1], obs_count, total);
                RI[5] = tcpu_welford_obs_pair(wp + (TCPU_WELFORD_BASE + 5) * 32, qv[2], qv[3], obs_count, total);
                RI[6] = tcpu_welford_obs_pair(wp + (TCPU_WELFORD_BASE + 6) * 32, qv[4], qv[5], obs_count, total);
                RI[7] = tcpu_welford_obs_pair(wp + (TCPU_WELFORD_BASE + 7) * 32, qv[6], qv[7], obs_count, total);
                {
                    uint4 u = wp[(TCPU_WELFORD_BASE + 8) * 32];
                    float m16 = __uint_as_float(u.x), v16 = __uint_as_float(u.y);
                    float n16 = tcpu_welford_obs_elem(qv[8], m16, v16, obs_count, total);
                    wp[(TCPU_WELFORD_BASE + 8) * 32] = make_uint4(__float_as_uint(m16), __float_as_uint(v16), 0u, 0u);
                    RI[8] = pack_f16x2(n16, 0.0f);
                }
                RI[9]  = 0u;
                RI[10] = 0u;
                RI[11] = pack_f16x2(0.0f, 1.0f);
                obs_count = total;
            }

            // 1b) Deterministic O(24)-symmetric N(0, 1) synaptic excitation port Z_t in PL[24..35] (0 extra VGPRs!)
            if (uses_z) {
                uint64_t step_idx = (!FAST_EVOLVE && mode == 7)
                    ? (uint64_t)step
                    : ((uint64_t)ep * (uint64_t)ep_len + (uint64_t)step);
                tcpu_fill_step_z(PL, lane, lseed, step_idx);
            }

            // 2) O(1) per-step running RMS reward norm
            const bool has_rew = (step > 0) || (ep > 0 && (FAST_EVOLVE || mode != 7));
            float rew_norm = 0.0f;
            if (has_rew) {
                float eff_rew = FAST_EVOLVE ? prev_rew : ((mode == 4) ? 0.0f : ((mode == 5) ? -prev_rew : prev_rew));
                float rtot = rew_count + 1.0f;
                rew_msq = fmaxf((rew_msq * rew_count + eff_rew * eff_rew) / rtot, 0.0f);
                rew_count = rtot;
                rew_norm = clampf(eff_rew * rsqrtf(rew_msq + TCPU_RMS_EPS), -TCPU_RMS_CLIP, TCPU_RMS_CLIP);
            }
            const float done_p = (ep > 0 && step == 0) ? 1.0f : 0.0f;

            // 3) Execute Soft-Wired TensorCPU v6 Program (V/S 100% VGPR, Z in LDS, M[0..3] 100% L3 Infinity Cache!)
            #pragma nounroll
            for (int pc = 0; pc < n_ops; ++pc) {
                const uint32_t* ins = prog + pc * TCPU_OP_U32;
                uint32_t hdr = ins[0];
                int op    = (int)(hdr & 0xFFu);
                int m_idx = (int)((hdr >> 8) & 0xFFu);
                int m_src = (int)((hdr >> 16) & 0xFFu);
                f16x2 w01 = unpack_f16x2(ins[13]), w23 = unpack_f16x2(ins[14]);
                float W[4] = {(float)w01.x, (float)w01.y, (float)w23.x, (float)w23.y};

                if (op == 1) { // S_BILIN
                    float pv = tcpu_dot_s7(S, rew_norm, done_p, ins + 1);
                    float qv_s = tcpu_dot_s7(S, rew_norm, done_p, ins + 5);
                    float pq = pv * qv_s;
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) S[d] += W[d] * pq;
                } else if (op == 2) { // S_DAMP
                    float gv = tcpu_dot_s7(S, rew_norm, done_p, ins + 9);
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) S[d] *= cauchy_damp(W[d] * gv);
                } else if (op == 3) { // V_LIN (100% VGPR!)
                    float gv = tcpu_dot_s7(S, rew_norm, done_p, ins + 9);
                    f16x2 x[12];
                    tcpu_mix_v6_reg12(RV, RI, PL, lane, ins + 1, x);
                    float ws[4] = {W[0]*gv, W[1]*gv, W[2]*gv, W[3]*gv};
                    tcpu_scatter_v4_reg12(RV, x, ws);
                } else if (op == 4) { // V_NL: complete bounded B_24 rational gate x * (g0 + g1*y^2)/(1 + y^2)
                    f16x2 x[12], y[12], tmp[12];
                    tcpu_mix_v6_reg12(RV, RI, PL, lane, ins + 1, x);
                    tcpu_mix_v6_reg12(RV, RI, PL, lane, ins + 5, y);
                    f16x2 g01 = unpack_f16x2(ins[9]);
                    f16x2 k0 = {g01.x, g01.x}, k1 = {g01.y, g01.y};
                    const f16x2 one2 = {(_Float16)1.f, (_Float16)1.f};
                    #pragma unroll
                    for (int i = 0; i < 12; ++i) {
                        f16x2 y2 = y[i] * y[i];
                        tmp[i] = x[i] * ((k0 + k1 * y2) / (one2 + y2));
                    }
                    tcpu_scatter_v4_reg12(RV, tmp, W);
                } else if (op == 5) { // V_DAMP (100% VGPR!)
                    float gv = tcpu_dot_s7(S, rew_norm, done_p, ins + 9);
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        if (W[d] == 0.0f) continue;
                        float dg = cauchy_damp(W[d] * gv);
                        f16x2 dg2 = {(_Float16)dg, (_Float16)dg};
                        #pragma unroll
                        for (int i = 0; i < 12; ++i) RV[d][i] = f16x2_to_u32(dg2 * unpack_f16x2(RV[d][i]));
                    }
                } else if (op == 6) { // V_NORM (100% VGPR!)
                    f16x2 x[12];
                    tcpu_mix_v6_reg12(RV, RI, PL, lane, ins + 1, x);
                    f16x2 acc = z2;
                    #pragma unroll
                    for (int i = 0; i < 12; ++i) acc += x[i] * x[i];
                    float inv_n = rsqrtf(fmaxf(((float)acc.x + (float)acc.y) * (1.f / 24.f), 0.f) + 0.01f);
                    f16x2 in2 = {(_Float16)inv_n, (_Float16)inv_n};
                    #pragma unroll
                    for (int i = 0; i < 12; ++i) x[i] = in2 * x[i];
                    tcpu_scatter_v4_reg12(RV, x, W);
                } else if (op == 7) { // V_DOT (100% VGPR!)
                    f16x2 x[12], y[12];
                    tcpu_mix_v6_reg12(RV, RI, PL, lane, ins + 1, x);
                    tcpu_mix_v6_reg12(RV, RI, PL, lane, ins + 5, y);
                    f16x2 acc = z2;
                    #pragma unroll
                    for (int i = 0; i < 12; ++i) acc += x[i] * y[i];
                    float dt_v = ((float)acc.x + (float)acc.y) * (1.f / 24.f);
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) S[d] += W[d] * dt_v;
                } else if (op == 8) { // M_READ: 1-pass L3 read for q[0]*(M*x) + q[1]*(M^T*x), 0 scratch!
                    f16x2 ab = unpack_f16x2(ins[5]);
                    float qa = (float)ab.x, qb = (float)ab.y;
                    bool do_f = (qa != 0.0f);
                    bool do_t = (qb != 0.0f);
                    if ((do_f || do_t) && (W[0] != 0.0f || W[1] != 0.0f || W[2] != 0.0f || W[3] != 0.0f)) {
                        f16x2 x[12], yt[12];
                        tcpu_mix_v6_reg12(RV, RI, PL, lane, ins + 1, x);
                        #pragma unroll
                        for (int i = 0; i < 12; ++i) {
                            if (do_t) PL[i][lane] = f16x2_to_u32(x[i]);
                            yt[i] = z2;
                        }
                        const int mbase = m_idx * TCPU_MU4;
                        #pragma nounroll
                        for (int rr = 0; rr < 12; ++rr) {
                            f16x2 xr = do_t ? unpack_f16x2(PL[rr][lane]) : z2;
                            f16x2 s0 = {(_Float16)(qb * (float)xr.x), (_Float16)(qb * (float)xr.x)};
                            f16x2 s1 = {(_Float16)(qb * (float)xr.y), (_Float16)(qb * (float)xr.y)};
                            // Row 2*rr
                            int b0 = mbase + (2 * rr) * 3;
                            uint4 u0 = wp[(b0 + 0) * 32], u1 = wp[(b0 + 1) * 32], u2 = wp[(b0 + 2) * 32];
                            f16x2 r0[12] = {
                                unpack_f16x2(u0.x), unpack_f16x2(u0.y), unpack_f16x2(u0.z), unpack_f16x2(u0.w),
                                unpack_f16x2(u1.x), unpack_f16x2(u1.y), unpack_f16x2(u1.z), unpack_f16x2(u1.w),
                                unpack_f16x2(u2.x), unpack_f16x2(u2.y), unpack_f16x2(u2.z), unpack_f16x2(u2.w)
                            };
                            f16x2 d0 = z2;
                            if (do_f) {
                                #pragma unroll
                                for (int c = 0; c < 12; ++c) d0 += r0[c] * x[c];
                            }
                            if (do_t) {
                                #pragma unroll
                                for (int c = 0; c < 12; ++c) yt[c] += s0 * r0[c];
                            }
                            // Row 2*rr + 1
                            int b1 = mbase + (2 * rr + 1) * 3;
                            uint4 v0 = wp[(b1 + 0) * 32], v1 = wp[(b1 + 1) * 32], v2 = wp[(b1 + 2) * 32];
                            f16x2 r1[12] = {
                                unpack_f16x2(v0.x), unpack_f16x2(v0.y), unpack_f16x2(v0.z), unpack_f16x2(v0.w),
                                unpack_f16x2(v1.x), unpack_f16x2(v1.y), unpack_f16x2(v1.z), unpack_f16x2(v1.w),
                                unpack_f16x2(v2.x), unpack_f16x2(v2.y), unpack_f16x2(v2.z), unpack_f16x2(v2.w)
                            };
                            f16x2 d1 = z2;
                            if (do_f) {
                                #pragma unroll
                                for (int c = 0; c < 12; ++c) d1 += r1[c] * x[c];
                                PL[12 + rr][lane] = pack_f16x2(qa * ((float)d0.x + (float)d0.y),
                                                               qa * ((float)d1.x + (float)d1.y));
                            }
                            if (do_t) {
                                #pragma unroll
                                for (int c = 0; c < 12; ++c) yt[c] += s1 * r1[c];
                            }
                        }
                        if (do_f) {
                            #pragma unroll
                            for (int c = 0; c < 12; ++c) yt[c] += unpack_f16x2(PL[12 + c][lane]);
                        }
                        tcpu_scatter_v4_reg12(RV, yt, W);
                    }
                } else if (op == 9) { // M_WRITE: 1-pass L3 read-modify-write + adaptive denominator 1/(1+(a_s*M_src)^2)!
                    if (write_ram && (W[0] != 0.0f || W[1] != 0.0f || W[2] != 0.0f || W[3] != 0.0f)) {
                        float gv = tcpu_dot_s7(S, rew_norm, done_p, ins + 9);
                        float dg = cauchy_damp(0.05f * W[1]) * cauchy_damp(0.05f * W[2] * gv);
                        f16x2 dg2 = {(_Float16)dg, (_Float16)dg};
                        float sc_out = 0.05f * W[0] * gv;
                        float sc_mix = 0.05f * W[3] * gv;
                        f16x2 sm2 = {(_Float16)sc_mix, (_Float16)sc_mix};
                        f16x2 qs = unpack_f16x2(ins[8]);
                        f16x2 as2 = {qs.x, qs.x};
                        const f16x2 one2 = {(_Float16)1.f, (_Float16)1.f};
                        bool do_out = (W[0] != 0.0f);
                        bool do_mix = (W[3] != 0.0f);
                        bool do_adapt = ((float)qs.x != 0.0f) && (do_out || do_mix);
                        bool need_src = do_mix || do_adapt;
                        bool same_mat = (m_src == m_idx);
                        f16x2 lv[12];
                        if (do_out) {
                            f16x2 lu[12];
                            tcpu_mix_v6_reg12(RV, RI, PL, lane, ins + 1, lu);
                            tcpu_mix_v6_reg12(RV, RI, PL, lane, ins + 5, lv);
                            #pragma unroll
                            for (int i = 0; i < 12; ++i) PL[i][lane] = f16x2_to_u32(lu[i]);
                        }
                        const int mb = m_idx * TCPU_MU4;
                        const int ob = m_src * TCPU_MU4;
                        #pragma nounroll
                        for (int rr = 0; rr < 12; ++rr) {
                            f16x2 u2 = do_out ? unpack_f16x2(PL[rr][lane]) : z2;
                            f16x2 sr_arr[2] = {
                                {(_Float16)(sc_out * (float)u2.x), (_Float16)(sc_out * (float)u2.x)},
                                {(_Float16)(sc_out * (float)u2.y), (_Float16)(sc_out * (float)u2.y)}
                            };
                            #pragma unroll
                            for (int subr = 0; subr < 2; ++subr) {
                                int r = 2 * rr + subr;
                                int b = mb + r * 3;
                                int o = ob + r * 3;
                                f16x2 sr = sr_arr[subr];
                                uint4 d0 = wp[(b + 0) * 32], d1 = wp[(b + 1) * 32], d2 = wp[(b + 2) * 32];
                                uint4 o0 = !need_src ? make_uint4(0,0,0,0) : (same_mat ? d0 : wp[(o + 0) * 32]);
                                uint4 o1 = !need_src ? make_uint4(0,0,0,0) : (same_mat ? d1 : wp[(o + 1) * 32]);
                                uint4 o2 = !need_src ? make_uint4(0,0,0,0) : (same_mat ? d2 : wp[(o + 2) * 32]);
                                #define UPD_LANE(dst_u, src_o, lv_e) do { \
                                    f16x2 upd = z2; \
                                    if (do_out) upd += sr * (lv_e); \
                                    if (do_mix) upd += sm2 * unpack_f16x2(src_o); \
                                    if (do_adapt) { \
                                        f16x2 am = as2 * unpack_f16x2(src_o); \
                                        upd = upd / (one2 + am * am); \
                                    } \
                                    (dst_u) = f16x2_to_u32(dg2 * unpack_f16x2(dst_u) + upd); \
                                } while (0)
                                UPD_LANE(d0.x, o0.x, lv[0]);  UPD_LANE(d0.y, o0.y, lv[1]);
                                UPD_LANE(d0.z, o0.z, lv[2]);  UPD_LANE(d0.w, o0.w, lv[3]);
                                UPD_LANE(d1.x, o1.x, lv[4]);  UPD_LANE(d1.y, o1.y, lv[5]);
                                UPD_LANE(d1.z, o1.z, lv[6]);  UPD_LANE(d1.w, o1.w, lv[7]);
                                UPD_LANE(d2.x, o2.x, lv[8]);  UPD_LANE(d2.y, o2.y, lv[9]);
                                UPD_LANE(d2.z, o2.z, lv[10]); UPD_LANE(d2.w, o2.w, lv[11]);
                                #undef UPD_LANE
                                wp[(b + 0) * 32] = d0;
                                wp[(b + 1) * 32] = d1;
                                wp[(b + 2) * 32] = d2;
                            }
                        }
                    }
                }
            }

            // 4) Read act[0..5] from RV[0][8..11] (wires 17..22) + HalfCheetah-v4 ClipAction [-1, 1] (ZERO smoothing!)
            f16x2 a8 = unpack_f16x2(RV[0][8]), a9 = unpack_f16x2(RV[0][9]);
            f16x2 a10 = unpack_f16x2(RV[0][10]), a11 = unpack_f16x2(RV[0][11]);
            float raw0 = (float)a8.y,  raw1 = (float)a9.x,  raw2 = (float)a9.y;
            float raw3 = (float)a10.x, raw4 = (float)a10.y, raw5 = (float)a11.x;
            if (!is_finite_f32(raw0 + raw1 + raw2 + raw3 + raw4 + raw5 + S[0] + S[1] + S[2] + S[3])) {
                diverged = true;
                ep_ret = -1.0e6f;
                break;
            }
            float act[6] = {
                clampf(raw0, -1.0f, 1.0f), clampf(raw1, -1.0f, 1.0f), clampf(raw2, -1.0f, 1.0f),
                clampf(raw3, -1.0f, 1.0f), clampf(raw4, -1.0f, 1.0f), clampf(raw5, -1.0f, 1.0f)
            };

            // Apply evolvable persistence damping to S & V in VGPRs
            {
                f16x2 vd01 = unpack_f16x2(prog_hdr[0]), vd23 = unpack_f16x2(prog_hdr[1]);
                f16x2 sd01 = unpack_f16x2(prog_hdr[2]), sd23 = unpack_f16x2(prog_hdr[3]);
                float vk_arr[4] = {
                    cauchy_damp((float)vd01.x), cauchy_damp((float)vd01.y),
                    cauchy_damp((float)vd23.x), cauchy_damp((float)vd23.y)
                };
                S[0] *= cauchy_damp((float)sd01.x); S[1] *= cauchy_damp((float)sd01.y);
                S[2] *= cauchy_damp((float)sd23.x); S[3] *= cauchy_damp((float)sd23.y);
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    if (vk_arr[d] != 1.0f) {
                        f16x2 vk = {(_Float16)vk_arr[d], (_Float16)vk_arr[d]};
                        #pragma unroll
                        for (int i = 0; i < 12; ++i) RV[d][i] = f16x2_to_u32(vk * unpack_f16x2(RV[d][i]));
                    }
                }
            }

            // 5) ART-v3 Exact MuJoCo 5-Substep Physics (ALL 32 LANES = 100% SIMD UTILIZATION!)
            float x_before = qp[0];
            #pragma nounroll
            for (int sub = 0; sub < 5; ++sub) {
                hc_substep_art3(qp, qv, act, PL, lane, pgs_iters);
            }
            float x_after = qp[0];
            float ctrl_cost = 0.1f * (act[0]*act[0] + act[1]*act[1] + act[2]*act[2]
                                    + act[3]*act[3] + act[4]*act[4] + act[5]*act[5]);
            float rew = (x_after - x_before) * 20.0f - ctrl_cost;
            if (!is_finite_f32(rew) || fabsf(qp[1]) > 50.0f || fabsf(qv[0]) > 200.0f) {
                diverged = true;
                ep_ret = -1.0e6f;
            } else {
                ep_ret += rew;
                prev_rew = rew;
            }
        }
        if (active) {
            out_ep_returns[(size_t)lid * (size_t)episodes + (size_t)ep] = diverged ? -1.0e6f : ep_ret;
        }
    }
}

extern "C" __global__ __launch_bounds__(32, 4) void hc_tcpu_evolve_kernel(
    const uint32_t* __restrict__ g_prog,
    const int* __restrict__ g_nops,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint4* __restrict__ g_mem_l3,
    float* __restrict__ out_ep_returns,
    int chunk_wave_offset,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters
) {
    hc_tcpu_body<true>(g_prog, g_nops, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
                       g_mem_l3, out_ep_returns, chunk_wave_offset, B_lives, lives_per_org, episodes, ep_len, pgs_iters, 0);
}

extern "C" __global__ __launch_bounds__(32, 4) void hc_tcpu_ablation_kernel(
    const uint32_t* __restrict__ g_prog,
    const int* __restrict__ g_nops,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint4* __restrict__ g_mem_l3,
    float* __restrict__ out_ep_returns,
    int chunk_wave_offset,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters, int ablation_mode
) {
    hc_tcpu_body<false>(g_prog, g_nops, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
                        g_mem_l3, out_ep_returns, chunk_wave_offset, B_lives, lives_per_org, episodes, ep_len, pgs_iters, ablation_mode);
}
