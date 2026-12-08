// Bare-metal AMD RDNA 4 (gfx1201) L3-Resident Full-SIMD Soft-Wired Unified-Gate B_24 Register Machine
// (`TensorCPU v8` / `W32-L3`) + Online Welford Obs + Fixed-Tau EMA Rew + ART-v4 Exact MuJoCo Physics.
//
// Principled v8 hardware architecture:
//   - Unified write rule across V, S, and M: `r <- sat(exp(-(l*gv)^2)*r + sum beta_i*term_i)`
//   - DSP saturating arithmetic (`±4096.0`) + unified `-1e5` divergence penalty (identical CPU/GPU)
//   - FP32 V[0..7] (`RV[0..1]` in 48 VGPRs, `V[2..7]` in L1/L2 `wp[9..44]`) & FP32 S[0..7]
//   - FP16 M[0..3] (`wp[45..332]`) with deterministic hash-seeded unbiased stochastic rounding
//   - Both raw `REW` and fixed-timescale (`tau=200`) EMA-centered `REW_C` scalar ports
//   - Z_t (`PL[24..47][lane]`) in full FP32 inside existing `PL[53][32]` LDS -> 0 extra LDS!

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

#define TCPU_W 24
#define TCPU_K 4
#define TCPU_NV 8
#define TCPU_NS 8
#define TCPU_VU4 6                                   // 24 FP32 floats = 6 uint4s = 96 B/register
#define TCPU_MU4 72                                  // 24x24 FP16 = 72 uint4s = 1,152 B/matrix
#define TCPU_WELFORD_BASE 0                          // Welford om[17], ov[17] at wp[0..8] (9 uint4s)
#define TCPU_VHI_BASE 9                              // FP32 V[1..7] at wp[9..50] (42 uint4s = 672 B/life, L1/L2)
#define TCPU_M_BASE 51                               // Compact live FP16 matrices M[0..k_live-1] at wp[51 + slot*72]
#define TCPU_L3_U4_PER_LIFE (TCPU_M_BASE + TCPU_K * TCPU_MU4) // 339 uint4s = 5,424 B/life max
#define TCPU_MAX_OPS 80
#define TCPU_OP_U32 29
#define TCPU_PROG_HDR_U32 1
#define TCPU_INIT_SCALE 0.20412415f                  // 1 / sqrt(24)
#define TCPU_RMS_COUNT_INIT 1e-4f
#define TCPU_RMS_EPS 1e-8f
#define TCPU_RMS_CLIP 10.0f
#define TCPU_REW_EMA_TAU 100.0f
#define TCPU_F32_MAX 3.402823466e38f
#define TCPU_F16_MAX 65504.0f
#define TCPU_DIV_PENALTY -1.0e5f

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

__device__ __forceinline__ float sat_f32(float x) {
    return (x == x) ? fminf(fmaxf(x, -TCPU_F32_MAX), TCPU_F32_MAX) : 0.0f;
}

__device__ __forceinline__ float sat_f16_range(float x) {
    return (x == x) ? fminf(fmaxf(x, -TCPU_F16_MAX), TCPU_F16_MAX) : 0.0f;
}

__device__ __forceinline__ void soft_assign_weights(float a, float& lam, float& alpha) {
    float neg_a2 = -(a * a);
    if (!is_finite_f32(neg_a2)) {
        lam = 0.0f;
        alpha = 1.0f;
    } else {
        lam = expf(neg_a2);
        alpha = -expm1f(neg_a2);
    }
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

__device__ __forceinline__ _Float16 sr_f32_to_f16(float x, uint32_t r13) {
    float xs = sat_f16_range(x);
    uint32_t u = __float_as_uint(xs);
    uint32_t u_abs = u & 0x7FFFFFFFu;
    if (u_abs >= 0x38800000u) {
        uint32_t u_sr = (u + r13) & ~0x1FFFu;
        return (_Float16)__uint_as_float(u_sr);
    } else {
        float ax = fabsf(xs) * 16777216.0f + (float)r13 * (1.0f / 8192.0f);
        float q = floorf(ax) * (1.0f / 16777216.0f);
        return (_Float16)((u & 0x80000000u) ? -q : q);
    }
}

__device__ __forceinline__ uint32_t sr_pack_f16x2(float a, float b, uint32_t r13) {
    f16x2 v = {sr_f32_to_f16(a, r13), sr_f32_to_f16(b, r13)};
    return f16x2_to_u32(v);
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

__device__ __forceinline__ uint32_t tcpu_sr_r13(uint64_t lseed, uint64_t step_idx, uint32_t orig_pc) {
    uint64_t h = splitmix64(
        lseed
        ^ 0x9E3779B97F4A7C15ULL
        ^ (step_idx * 0xBF58476D1CE4E5B9ULL)
        ^ ((uint64_t)orig_pc * 0x94D049BB133111EBULL)
    );
    return ((uint32_t)(h >> 32)) & 0x1FFFu;
}

__device__ __forceinline__ void tcpu_fill_step_z_f32(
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
        PL[24 + 2 * i][lane]     = __float_as_uint(r * __cosf(th));
        PL[24 + 2 * i + 1][lane] = __float_as_uint(r * __sinf(th));
    }
}

// ============================================================================
// ART-v4: Exact MuJoCo Euler 2D Bottom-Up CRBA + LDL^T + VGPR Delassus Physics
//   - Compile-time rigid-body constants (M[0], M[6], I_self, link lengths^2)
//   - Unit-diagonal LDL^T (0 rsqrtf, matches MuJoCo mj_factorM)
//   - Half-zero leg specialized fwd_sub
//   - 100% VGPR-resident Delassus PGS for n_act <= 2, n_lim == 0 (~75% of substeps:
//     0 LDS loads, 0 FP16 unpacks, exact FP32, no M=LDL^T reconstruction!)
//   - Contiguous LP[s*11 + 0..10] for rare general path (n_act >= 3 || n_lim > 0)
// ============================================================================
#define HC_I0_SELF 1.04629713f
#define HC_I1_SELF 0.05836455f
#define HC_I2_SELF 0.05715948f
#define HC_I3_SELF 0.01764245f
#define HC_I4_SELF 0.04149485f
#define HC_I5_SELF 0.02302232f
#define HC_I6_SELF 0.00965379f
#define HC_M0_CONST 0.11764245f
#define HC_M6_CONST 0.10965379f
#define HC_INV_M0_CONST 8.5003330f
#define HC_INV_M6_CONST 9.1196118f
#define HC_M0_IMP_CONST 0.14764245f
#define HC_M6_IMP_CONST 0.12465379f
#define HC_INV_M0_IMP_CONST 6.7731200f
#define HC_INV_M6_IMP_CONST 8.0222186f

// Unit-diagonal LDL^T in-place: strict lower triangle stores L, diagonals store D, inv_d = 1/D.
// `imp_const`: true for factor #2 (implicit damping added -> const M[0], M[6] reciprocals).
template<bool IMP_CONST>
__device__ __forceinline__ void sparse_ldlt_factor_vgpr(float M[36], float inv_d[9]) {
    float d0 = IMP_CONST ? HC_M0_IMP_CONST : HC_M0_CONST;
    inv_d[0] = IMP_CONST ? HC_INV_M0_IMP_CONST : HC_INV_M0_CONST;
    M[0] = d0;
    float t10 = M[1];
    M[1] = t10 * inv_d[0];
    float d1 = fmaxf(fmaf(-M[1], t10, M[2]), 1e-8f);
    inv_d[1] = __fdividef(1.0f, d1);
    M[2] = d1;
    float t20 = M[3];
    M[3] = t20 * inv_d[0];
    float t21 = fmaf(-M[1], t20, M[4]);
    M[4] = t21 * inv_d[1];
    float d2 = fmaxf(fmaf(-M[4], t21, fmaf(-M[3], t20, M[5])), 1e-8f);
    inv_d[2] = __fdividef(1.0f, d2);
    M[5] = d2;

    float d3 = IMP_CONST ? HC_M6_IMP_CONST : HC_M6_CONST;
    inv_d[3] = IMP_CONST ? HC_INV_M6_IMP_CONST : HC_INV_M6_CONST;
    M[6] = d3;
    float t43 = M[7];
    M[7] = t43 * inv_d[3];
    float d4 = fmaxf(fmaf(-M[7], t43, M[8]), 1e-8f);
    inv_d[4] = __fdividef(1.0f, d4);
    M[8] = d4;
    float t53 = M[9];
    M[9] = t53 * inv_d[3];
    float t54 = fmaf(-M[7], t53, M[10]);
    M[10] = t54 * inv_d[4];
    float d5 = fmaxf(fmaf(-M[10], t54, fmaf(-M[9], t53, M[11])), 1e-8f);
    inv_d[5] = __fdividef(1.0f, d5);
    M[11] = d5;

    float t60 = M[12]; M[12] = t60 * inv_d[0];
    float t61 = fmaf(-M[1], t60, M[13]); M[13] = t61 * inv_d[1];
    float t62 = fmaf(-M[4], t61, fmaf(-M[3], t60, M[14])); M[14] = t62 * inv_d[2];
    float t63 = M[15]; M[15] = t63 * inv_d[3];
    float t64 = fmaf(-M[7], t63, M[16]); M[16] = t64 * inv_d[4];
    float t65 = fmaf(-M[10], t64, fmaf(-M[9], t63, M[17])); M[17] = t65 * inv_d[5];
    float d6 = M[18];
    d6 = fmaf(-M[12], t60, d6); d6 = fmaf(-M[13], t61, d6); d6 = fmaf(-M[14], t62, d6);
    d6 = fmaf(-M[15], t63, d6); d6 = fmaf(-M[16], t64, d6); d6 = fmaf(-M[17], t65, d6);
    d6 = fmaxf(d6, 1e-8f);
    inv_d[6] = __fdividef(1.0f, d6);
    M[18] = d6;

    float t70 = M[19]; M[19] = t70 * inv_d[0];
    float t71 = fmaf(-M[1], t70, M[20]); M[20] = t71 * inv_d[1];
    float t72 = fmaf(-M[4], t71, fmaf(-M[3], t70, M[21])); M[21] = t72 * inv_d[2];
    float t73 = M[22]; M[22] = t73 * inv_d[3];
    float t74 = fmaf(-M[7], t73, M[23]); M[23] = t74 * inv_d[4];
    float t75 = fmaf(-M[10], t74, fmaf(-M[9], t73, M[24])); M[24] = t75 * inv_d[5];
    float t76 = M[25];
    t76 = fmaf(-M[12], t70, t76); t76 = fmaf(-M[13], t71, t76); t76 = fmaf(-M[14], t72, t76);
    t76 = fmaf(-M[15], t73, t76); t76 = fmaf(-M[16], t74, t76); t76 = fmaf(-M[17], t75, t76);
    M[25] = t76 * inv_d[6];
    float d7 = M[26];
    d7 = fmaf(-M[19], t70, d7); d7 = fmaf(-M[20], t71, d7); d7 = fmaf(-M[21], t72, d7);
    d7 = fmaf(-M[22], t73, d7); d7 = fmaf(-M[23], t74, d7); d7 = fmaf(-M[24], t75, d7);
    d7 = fmaf(-M[25], t76, d7);
    d7 = fmaxf(d7, 1e-8f);
    inv_d[7] = __fdividef(1.0f, d7);
    M[26] = d7;

    float t80 = M[27]; M[27] = t80 * inv_d[0];
    float t81 = fmaf(-M[1], t80, M[28]); M[28] = t81 * inv_d[1];
    float t82 = fmaf(-M[4], t81, fmaf(-M[3], t80, M[29])); M[29] = t82 * inv_d[2];
    float t83 = M[30]; M[30] = t83 * inv_d[3];
    float t84 = fmaf(-M[7], t83, M[31]); M[31] = t84 * inv_d[4];
    float t85 = fmaf(-M[10], t84, fmaf(-M[9], t83, M[32])); M[32] = t85 * inv_d[5];
    float t86 = M[33];
    t86 = fmaf(-M[12], t80, t86); t86 = fmaf(-M[13], t81, t86); t86 = fmaf(-M[14], t82, t86);
    t86 = fmaf(-M[15], t83, t86); t86 = fmaf(-M[16], t84, t86); t86 = fmaf(-M[17], t85, t86);
    M[33] = t86 * inv_d[6];
    float t87 = M[34];
    t87 = fmaf(-M[19], t80, t87); t87 = fmaf(-M[20], t81, t87); t87 = fmaf(-M[21], t82, t87);
    t87 = fmaf(-M[22], t83, t87); t87 = fmaf(-M[23], t84, t87); t87 = fmaf(-M[24], t85, t87);
    t87 = fmaf(-M[25], t86, t87);
    M[34] = t87 * inv_d[7];
    float d8 = M[35];
    d8 = fmaf(-M[27], t80, d8); d8 = fmaf(-M[28], t81, d8); d8 = fmaf(-M[29], t82, d8);
    d8 = fmaf(-M[30], t83, d8); d8 = fmaf(-M[31], t84, d8); d8 = fmaf(-M[32], t85, d8);
    d8 = fmaf(-M[33], t86, d8); d8 = fmaf(-M[34], t87, d8);
    d8 = fmaxf(d8, 1e-8f);
    inv_d[8] = __fdividef(1.0f, d8);
    M[35] = d8;
}

// Unit-diagonal L * u = b -> u (0 diagonal multiplies!)
__device__ __forceinline__ void sparse_ldlt_fwd_sub(const float L[36], const float b[9], float u[9]) {
    u[0] = b[0];
    u[1] = fmaf(-L[1], u[0], b[1]);
    u[2] = fmaf(-L[4], u[1], fmaf(-L[3], u[0], b[2]));
    u[3] = b[3];
    u[4] = fmaf(-L[7], u[3], b[4]);
    u[5] = fmaf(-L[10], u[4], fmaf(-L[9], u[3], b[5]));
    float s6 = b[6];
    s6 = fmaf(-L[12], u[0], s6); s6 = fmaf(-L[13], u[1], s6); s6 = fmaf(-L[14], u[2], s6);
    s6 = fmaf(-L[15], u[3], s6); s6 = fmaf(-L[16], u[4], s6); s6 = fmaf(-L[17], u[5], s6);
    u[6] = s6;
    float s7 = b[7];
    s7 = fmaf(-L[19], u[0], s7); s7 = fmaf(-L[20], u[1], s7); s7 = fmaf(-L[21], u[2], s7);
    s7 = fmaf(-L[22], u[3], s7); s7 = fmaf(-L[23], u[4], s7); s7 = fmaf(-L[24], u[5], s7);
    u[7] = fmaf(-L[25], u[6], s7);
    float s8 = b[8];
    s8 = fmaf(-L[27], u[0], s8); s8 = fmaf(-L[28], u[1], s8); s8 = fmaf(-L[29], u[2], s8);
    s8 = fmaf(-L[30], u[3], s8); s8 = fmaf(-L[31], u[4], s8); s8 = fmaf(-L[32], u[5], s8);
    u[8] = fmaf(-L[34], u[7], fmaf(-L[33], u[6], s8));
}

// Half-zero leg specialized L * u = j for body `b` (returns the 6 active components u0,u1,u2,u6,u7,u8)
__device__ __forceinline__ void sparse_ldlt_fwd_contact(
    const float L[36], int b,
    float j0, float j1, float j2, float j6, float j7, float j8,
    float& u0, float& u1, float& u2, float& u6, float& u7, float& u8
) {
    if (b == 0) {
        u0 = 0.f; u1 = 0.f; u2 = 0.f;
        u6 = j6;
        u7 = fmaf(-L[25], u6, j7);
        u8 = fmaf(-L[34], u7, fmaf(-L[33], u6, j8));
    } else if (b < 4) {
        u0 = j0;
        u1 = fmaf(-L[1], u0, j1);
        u2 = fmaf(-L[4], u1, fmaf(-L[3], u0, j2));
        u6 = fmaf(-L[14], u2, fmaf(-L[13], u1, fmaf(-L[12], u0, j6)));
        u7 = fmaf(-L[25], u6, fmaf(-L[21], u2, fmaf(-L[20], u1, fmaf(-L[19], u0, j7))));
        u8 = fmaf(-L[34], u7, fmaf(-L[33], u6, fmaf(-L[29], u2, fmaf(-L[28], u1, fmaf(-L[27], u0, j8)))));
    } else {
        u0 = j0;
        u1 = fmaf(-L[7], u0, j1);
        u2 = fmaf(-L[10], u1, fmaf(-L[9], u0, j2));
        u6 = fmaf(-L[17], u2, fmaf(-L[16], u1, fmaf(-L[15], u0, j6)));
        u7 = fmaf(-L[25], u6, fmaf(-L[24], u2, fmaf(-L[23], u1, fmaf(-L[22], u0, j7))));
        u8 = fmaf(-L[34], u7, fmaf(-L[33], u6, fmaf(-L[32], u2, fmaf(-L[31], u1, fmaf(-L[30], u0, j8)))));
    }
}

// Solves L^T * x = D^{-1} * u (unit-diagonal L^T!)
__device__ __forceinline__ void sparse_ldlt_bwd_sub(const float L[36], const float inv_d[9], const float u[9], float x[9]) {
    x[8] = u[8] * inv_d[8];
    x[7] = fmaf(-L[34], x[8], u[7] * inv_d[7]);
    x[6] = fmaf(-L[33], x[8], fmaf(-L[25], x[7], u[6] * inv_d[6]));
    x[5] = fmaf(-L[32], x[8], fmaf(-L[24], x[7], fmaf(-L[17], x[6], u[5] * inv_d[5])));
    x[4] = fmaf(-L[31], x[8], fmaf(-L[23], x[7], fmaf(-L[16], x[6], fmaf(-L[10], x[5], u[4] * inv_d[4]))));
    x[3] = fmaf(-L[30], x[8], fmaf(-L[22], x[7], fmaf(-L[15], x[6], fmaf(-L[9], x[5], fmaf(-L[7], x[4], u[3] * inv_d[3])))));
    x[2] = fmaf(-L[29], x[8], fmaf(-L[21], x[7], fmaf(-L[14], x[6], u[2] * inv_d[2])));
    x[1] = fmaf(-L[28], x[8], fmaf(-L[20], x[7], fmaf(-L[13], x[6], fmaf(-L[4], x[2], u[1] * inv_d[1]))));
    x[0] = fmaf(-L[27], x[8], fmaf(-L[19], x[7], fmaf(-L[12], x[6], fmaf(-L[3], x[2], fmaf(-L[1], x[1], u[0] * inv_d[0])))));
}

// Computes b = L * (D * z) where z = D^{-1} L^{-1} b_total (unit-diagonal L, D on L's diagonals)
__device__ __forceinline__ void sparse_mul_LD(const float L[36], const float z[9], float b[9]) {
    float dz0 = L[0] * z[0], dz1 = L[2] * z[1], dz2 = L[5] * z[2];
    float dz3 = L[6] * z[3], dz4 = L[8] * z[4], dz5 = L[11] * z[5];
    float dz6 = L[18] * z[6], dz7 = L[26] * z[7], dz8 = L[35] * z[8];
    b[0] = dz0;
    b[1] = fmaf(L[1], dz0, dz1);
    b[2] = fmaf(L[3], dz0, fmaf(L[4], dz1, dz2));
    b[3] = dz3;
    b[4] = fmaf(L[7], dz3, dz4);
    b[5] = fmaf(L[9], dz3, fmaf(L[10], dz4, dz5));
    b[6] = fmaf(L[12], dz0, fmaf(L[13], dz1, fmaf(L[14], dz2,
           fmaf(L[15], dz3, fmaf(L[16], dz4, fmaf(L[17], dz5, dz6))))));
    b[7] = fmaf(L[19], dz0, fmaf(L[20], dz1, fmaf(L[21], dz2,
           fmaf(L[22], dz3, fmaf(L[23], dz4, fmaf(L[24], dz5, fmaf(L[25], dz6, dz7)))))));
    b[8] = fmaf(L[27], dz0, fmaf(L[28], dz1, fmaf(L[29], dz2,
           fmaf(L[30], dz3, fmaf(L[31], dz4, fmaf(L[32], dz5, fmaf(L[33], dz6, fmaf(L[34], dz7, dz8))))))));
}

__device__ __forceinline__ void hc_save_M32_lds(const float M[36], uint32_t (*LP)[32], int lane) {
    LP[0][lane]=__float_as_uint(M[1]);  LP[1][lane]=__float_as_uint(M[2]);
    LP[2][lane]=__float_as_uint(M[3]);  LP[3][lane]=__float_as_uint(M[4]);  LP[4][lane]=__float_as_uint(M[5]);
    LP[5][lane]=__float_as_uint(M[7]);  LP[6][lane]=__float_as_uint(M[8]);  LP[7][lane]=__float_as_uint(M[9]);
    LP[8][lane]=__float_as_uint(M[10]); LP[9][lane]=__float_as_uint(M[11]); LP[10][lane]=__float_as_uint(M[12]);
    LP[11][lane]=__float_as_uint(M[13]); LP[12][lane]=__float_as_uint(M[14]); LP[13][lane]=__float_as_uint(M[15]);
    LP[14][lane]=__float_as_uint(M[16]); LP[15][lane]=__float_as_uint(M[17]); LP[16][lane]=__float_as_uint(M[18]);
    LP[17][lane]=__float_as_uint(M[19]); LP[18][lane]=__float_as_uint(M[20]); LP[19][lane]=__float_as_uint(M[21]);
    LP[20][lane]=__float_as_uint(M[22]); LP[21][lane]=__float_as_uint(M[23]); LP[22][lane]=__float_as_uint(M[24]);
    LP[23][lane]=__float_as_uint(M[25]); LP[24][lane]=__float_as_uint(M[27]); LP[25][lane]=__float_as_uint(M[28]);
    LP[26][lane]=__float_as_uint(M[29]); LP[27][lane]=__float_as_uint(M[30]); LP[28][lane]=__float_as_uint(M[31]);
    LP[29][lane]=__float_as_uint(M[32]); LP[30][lane]=__float_as_uint(M[33]); LP[31][lane]=__float_as_uint(M[34]);
}

__device__ __forceinline__ void hc_load_M32_lds(float M[36], uint32_t (*LP)[32], int lane) {
    M[0] = HC_M0_CONST; M[6] = HC_M6_CONST; M[26] = 14.0f; M[35] = 14.0f;
    M[1]=__uint_as_float(LP[0][lane]);   M[2]=__uint_as_float(LP[1][lane]);
    M[3]=__uint_as_float(LP[2][lane]);   M[4]=__uint_as_float(LP[3][lane]);   M[5]=__uint_as_float(LP[4][lane]);
    M[7]=__uint_as_float(LP[5][lane]);   M[8]=__uint_as_float(LP[6][lane]);   M[9]=__uint_as_float(LP[7][lane]);
    M[10]=__uint_as_float(LP[8][lane]);  M[11]=__uint_as_float(LP[9][lane]);  M[12]=__uint_as_float(LP[10][lane]);
    M[13]=__uint_as_float(LP[11][lane]); M[14]=__uint_as_float(LP[12][lane]); M[15]=__uint_as_float(LP[13][lane]);
    M[16]=__uint_as_float(LP[14][lane]); M[17]=__uint_as_float(LP[15][lane]); M[18]=__uint_as_float(LP[16][lane]);
    M[19]=__uint_as_float(LP[17][lane]); M[20]=__uint_as_float(LP[18][lane]); M[21]=__uint_as_float(LP[19][lane]);
    M[22]=__uint_as_float(LP[20][lane]); M[23]=__uint_as_float(LP[21][lane]); M[24]=__uint_as_float(LP[22][lane]);
    M[25]=__uint_as_float(LP[23][lane]); M[27]=__uint_as_float(LP[24][lane]); M[28]=__uint_as_float(LP[25][lane]);
    M[29]=__uint_as_float(LP[26][lane]); M[30]=__uint_as_float(LP[27][lane]); M[31]=__uint_as_float(LP[28][lane]);
    M[32]=__uint_as_float(LP[29][lane]); M[33]=__uint_as_float(LP[30][lane]); M[34]=__uint_as_float(LP[31][lane]);
}

__device__ __forceinline__ void hc_apply_contact_jt(
    float qf[9], const float jx[7], const float jz[7], int b, float px, float phi, float fn, float ft
) {
    uint8_t hm = C_BODY_HMASK[b];
    float hp = 0.5f * phi;
    qf[8] += ft;
    qf[7] += fn;
    qf[6] = fmaf(hp - jz[0], ft, fmaf(-(px - jx[0]), fn, qf[6]));
    if (b < 4) {
        if (hm & 0x02) qf[2] = fmaf(hp - jz[1], ft, fmaf(-(px - jx[1]), fn, qf[2]));
        if (hm & 0x04) qf[1] = fmaf(hp - jz[2], ft, fmaf(-(px - jx[2]), fn, qf[1]));
        if (hm & 0x08) qf[0] = fmaf(hp - jz[3], ft, fmaf(-(px - jx[3]), fn, qf[0]));
    } else {
        if (hm & 0x10) qf[5] = fmaf(hp - jz[4], ft, fmaf(-(px - jx[4]), fn, qf[5]));
        if (hm & 0x20) qf[4] = fmaf(hp - jz[5], ft, fmaf(-(px - jx[5]), fn, qf[4]));
        if (hm & 0x40) qf[3] = fmaf(hp - jz[6], ft, fmaf(-(px - jx[6]), fn, qf[3]));
    }
}

__device__ __forceinline__ void hc_pyr_sub4(
    float& an, float& at, float& fp, float& fm, float& f0,
    float wnn, float wnt, float wtt, float Re, float aref0, float bvt,
    float iwp, float iwm, float iw0
) {
    const float MU = 0.4f;
    float dp_an = wnn + MU * wnt, dp_at = wnt + MU * wtt;
    float dm_an = wnn - MU * wnt, dm_at = wnt - MU * wtt;
    float arefp = aref0 - bvt, arefm = aref0 + bvt;
    float hRe = 0.5f * Re;
    #pragma unroll
    for (int sub = 0; sub < 4; ++sub) {
        float rp = (an + MU * at) - arefp + Re * fp;
        float nfp = fmaxf(0.f, fp - rp * iwp); float dfp = nfp - fp; fp = nfp;
        an = fmaf(dfp, dp_an, an); at = fmaf(dfp, dp_at, at);
        float rm = (an - MU * at) - arefm + Re * fm;
        float nfm = fmaxf(0.f, fm - rm * iwm); float dfm = nfm - fm; fm = nfm;
        an = fmaf(dfm, dm_an, an); at = fmaf(dfm, dm_at, at);
        float r0 = an - aref0 + hRe * f0;
        float nf0 = fmaxf(0.f, f0 - r0 * iw0); float df0 = nf0 - f0; f0 = nf0;
        an = fmaf(df0, wnn, an); at = fmaf(df0, wnt, at);
    }
}

__device__ __forceinline__ void hc_substep_art4(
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

    float jx[7], jz[7];
    jx[0] = qp[0]; jz[0] = qp[1] + 0.7f;
    float sx1 = -0.5f*ct[0],                 sz1 =  0.5f*st[0];
    float sx2 =  ct[1]*0.16f - st[1]*0.25f,  sz2 = -st[1]*0.16f - ct[1]*0.25f;
    float sx3 = -ct[2]*0.28f - st[2]*0.14f,  sz3 =  st[2]*0.28f - ct[2]*0.14f;
    float sx4 =  0.5f*ct[0],                 sz4 = -0.5f*st[0];
    float sx5 = -ct[4]*0.14f - st[4]*0.24f,  sz5 =  st[4]*0.14f - ct[4]*0.24f;
    float sx6 =  ct[5]*0.13f - st[5]*0.18f,  sz6 = -st[5]*0.13f - ct[5]*0.18f;
    jx[1] = jx[0] + sx1; jz[1] = jz[0] + sz1;
    jx[2] = jx[1] + sx2; jz[2] = jz[1] + sz2;
    jx[3] = jx[2] + sx3; jz[3] = jz[2] + sz3;
    jx[4] = jx[0] + sx4; jz[4] = jz[0] + sz4;
    jx[5] = jx[4] + sx5; jz[5] = jz[4] + sz5;
    jx[6] = jx[5] + sx6; jz[6] = jz[5] + sz6;

    // Capsule detection while ct[7]/st[7] are live; store px_rel/phi in LP[44..51] (free until limit setup!)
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
            LP[44 + n_act][lane] = __float_as_uint(px_rel);
            LP[48 + n_act][lane] = __float_as_uint(phi);
            ++n_act;
        }
    }

    // Body local COM offsets (rx[b] = cx[b]-jx[b], rz[b] = cz[b]-jz[b]); ct[7]/st[7] die right after!
    float rx0 = ct[0]*C_COM_X[0] + st[0]*C_COM_Z[0], rz0 = -st[0]*C_COM_X[0] + ct[0]*C_COM_Z[0];
    float rx1 = ct[1]*C_COM_X[1] + st[1]*C_COM_Z[1], rz1 = -st[1]*C_COM_X[1] + ct[1]*C_COM_Z[1];
    float rx2 = ct[2]*C_COM_X[2] + st[2]*C_COM_Z[2], rz2 = -st[2]*C_COM_X[2] + ct[2]*C_COM_Z[2];
    float rx3 = ct[3]*C_COM_X[3] + st[3]*C_COM_Z[3], rz3 = -st[3]*C_COM_X[3] + ct[3]*C_COM_Z[3];
    float rx4 = ct[4]*C_COM_X[4] + st[4]*C_COM_Z[4], rz4 = -st[4]*C_COM_X[4] + ct[4]*C_COM_Z[4];
    float rx5 = ct[5]*C_COM_X[5] + st[5]*C_COM_Z[5], rz5 = -st[5]*C_COM_X[5] + ct[5]*C_COM_Z[5];
    float rx6 = ct[6]*C_COM_X[6] + st[6]*C_COM_Z[6], rz6 = -st[6]*C_COM_X[6] + ct[6]*C_COM_Z[6];

    float M[36];
    M[0] = HC_M0_CONST; M[6] = HC_M6_CONST;
    M[26] = 14.0f; M[35] = 14.0f;

    float qf[9];
    qf[0] = clampf(act[2], -1.f, 1.f)*60.f  - 120.f*qp[5] - 3.0f*qv[5];
    qf[1] = clampf(act[1], -1.f, 1.f)*90.f  - 180.f*qp[4] - 4.5f*qv[4];
    qf[2] = clampf(act[0], -1.f, 1.f)*120.f - 240.f*qp[3] - 6.0f*qv[3];
    qf[3] = clampf(act[5], -1.f, 1.f)*30.f  - 60.f *qp[8] - 1.5f*qv[8];
    qf[4] = clampf(act[4], -1.f, 1.f)*60.f  - 120.f*qp[7] - 3.0f*qv[7];
    qf[5] = clampf(act[3], -1.f, 1.f)*120.f - 180.f*qp[6] - 4.5f*qv[6];

    float w0 = qv[2], w02 = w0 * w0;
    float mx_tot = C_MASS[0] * rx0;
    float mz_tot = C_MASS[0] * rz0;
    float I_tot  = HC_I0_SELF;
    {
        float f0x = C_MASS[0] * (-w02 * rx0);
        float f0z = C_MASS[0] * (-w02 * rz0 + GRAV);
        qf[8] = -f0x;
        qf[7] = -f0z;
        qf[6] = -(rz0 * f0x - rx0 * f0z);
    }

    // Back leg (1 -> 2 -> 3): 2D bottom-up CRBA + RNE (~30 FMA total!)
    {
        float m1 = C_MASS[1], m2 = C_MASS[2], m3 = C_MASS[3];
        float m23 = m2 + m3, m123 = m1 + m23;
        float mx3 = m3 * rx3, mz3 = m3 * rz3;
        float d32 = fmaf(mx3, sx3, mz3 * sz3);
        M[1] = HC_I3_SELF + d32;
        float I23 = HC_I2_SELF + HC_I3_SELF + 2.0f * d32 + m3 * 0.0980f;
        float mx23 = fmaf(m2, rx2, fmaf(m3, sx3, mx3));
        float mz23 = fmaf(m2, rz2, fmaf(m3, sz3, mz3));
        M[2] = 0.1f + I23;
        M[3] = fmaf(mx3, sx2, fmaf(mz3, sz2, M[1]));
        float d21 = fmaf(mx23, sx2, mz23 * sz2);
        M[4] = I23 + d21;
        float I123 = HC_I1_SELF + I23 + 2.0f * d21 + m23 * 0.0881f;
        float mx123 = fmaf(m1, rx1, fmaf(m23, sx2, mx23));
        float mz123 = fmaf(m1, rz1, fmaf(m23, sz2, mz23));
        M[5] = 0.1f + I123;
        M[12] = fmaf(mx3, sx1, fmaf(mz3, sz1, M[3]));
        M[13] = fmaf(mx23, sx1, fmaf(mz23, sz1, M[4]));
        float d10 = fmaf(mx123, sx1, mz123 * sz1);
        M[14] = I123 + d10;
        I_tot  += I123 + 2.0f * d10 + m123 * 0.2500f;
        mx_tot += fmaf(m123, sx1, mx123);
        mz_tot += fmaf(m123, sz1, mz123);
        M[19] = -mx3;  M[20] = -mx23; M[21] = -mx123;
        M[27] =  mz3;  M[28] =  mz23; M[29] =  mz123;

        float a1x = -w02 * sx1, a1z = -w02 * sz1;
        float w1 = w0 + qv[3], w12 = w1 * w1;
        float f1x = m1 * (a1x - w12 * rx1), f1z = m1 * (a1z - w12 * rz1 + GRAV);
        float a2x = a1x - w12 * sx2, a2z = a1z - w12 * sz2;
        float w2 = w1 + qv[4], w22 = w2 * w2;
        float f2x = m2 * (a2x - w22 * rx2), f2z = m2 * (a2z - w22 * rz2 + GRAV);
        float a3x = a2x - w22 * sx3, a3z = a2z - w22 * sz3;
        float w3 = w2 + qv[5], w32 = w3 * w3;
        float f3x = m3 * (a3x - w32 * rx3), f3z = m3 * (a3z - w32 * rz3 + GRAV);

        float T3 = fmaf(rz3, f3x, -rx3 * f3z);
        qf[0] -= T3;
        float F2x = f2x + f3x, F2z = f2z + f3z;
        float T2 = fmaf(rz2, f2x, -rx2 * f2z) + T3 + fmaf(sz3, f3x, -sx3 * f3z);
        qf[1] -= T2;
        float F1x = f1x + F2x, F1z = f1z + F2z;
        float T1 = fmaf(rz1, f1x, -rx1 * f1z) + T2 + fmaf(sz2, F2x, -sx2 * F2z);
        qf[2] -= T1;
        qf[8] -= F1x;
        qf[7] -= F1z;
        qf[6] -= T1 + fmaf(sz1, F1x, -sx1 * F1z);
    }

    // Front leg (4 -> 5 -> 6): 2D bottom-up CRBA + RNE
    {
        float m4 = C_MASS[4], m5 = C_MASS[5], m6 = C_MASS[6];
        float m56 = m5 + m6, m456 = m4 + m56;
        float mx6 = m6 * rx6, mz6 = m6 * rz6;
        float d65 = fmaf(mx6, sx6, mz6 * sz6);
        M[7] = HC_I6_SELF + d65;
        float I56 = HC_I5_SELF + HC_I6_SELF + 2.0f * d65 + m6 * 0.0493f;
        float mx56 = fmaf(m5, rx5, fmaf(m6, sx6, mx6));
        float mz56 = fmaf(m5, rz5, fmaf(m6, sz6, mz6));
        M[8] = 0.1f + I56;
        M[9] = fmaf(mx6, sx5, fmaf(mz6, sz5, M[7]));
        float d54 = fmaf(mx56, sx5, mz56 * sz5);
        M[10] = I56 + d54;
        float I456 = HC_I4_SELF + I56 + 2.0f * d54 + m56 * 0.0772f;
        float mx456 = fmaf(m4, rx4, fmaf(m56, sx5, mx56));
        float mz456 = fmaf(m4, rz4, fmaf(m56, sz5, mz56));
        M[11] = 0.1f + I456;
        M[15] = fmaf(mx6, sx4, fmaf(mz6, sz4, M[9]));
        M[16] = fmaf(mx56, sx4, fmaf(mz56, sz4, M[10]));
        float d40 = fmaf(mx456, sx4, mz456 * sz4);
        M[17] = I456 + d40;
        I_tot  += I456 + 2.0f * d40 + m456 * 0.2500f;
        mx_tot += fmaf(m456, sx4, mx456);
        mz_tot += fmaf(m456, sz4, mz456);
        M[22] = -mx6;  M[23] = -mx56; M[24] = -mx456;
        M[30] =  mz6;  M[31] =  mz56; M[32] =  mz456;

        float a4x = -w02 * sx4, a4z = -w02 * sz4;
        float w4 = w0 + qv[6], w42 = w4 * w4;
        float f4x = m4 * (a4x - w42 * rx4), f4z = m4 * (a4z - w42 * rz4 + GRAV);
        float a5x = a4x - w42 * sx5, a5z = a4z - w42 * sz5;
        float w5 = w4 + qv[7], w52 = w5 * w5;
        float f5x = m5 * (a5x - w52 * rx5), f5z = m5 * (a5z - w52 * rz5 + GRAV);
        float a6x = a5x - w52 * sx6, a6z = a5z - w52 * sz6;
        float w6 = w5 + qv[8], w62 = w6 * w6;
        float f6x = m6 * (a6x - w62 * rx6), f6z = m6 * (a6z - w62 * rz6 + GRAV);

        float T6 = fmaf(rz6, f6x, -rx6 * f6z);
        qf[3] -= T6;
        float F5x = f5x + f6x, F5z = f5z + f6z;
        float T5 = fmaf(rz5, f5x, -rx5 * f5z) + T6 + fmaf(sz6, f6x, -sx6 * f6z);
        qf[4] -= T5;
        float F4x = f4x + F5x, F4z = f4z + F5z;
        float T4 = fmaf(rz4, f4x, -rx4 * f4z) + T5 + fmaf(sz5, F5x, -sx5 * F5z);
        qf[5] -= T4;
        qf[8] -= F4x;
        qf[7] -= F4z;
        qf[6] -= T4 + fmaf(sz4, F4x, -sx4 * F4z);
    }

    M[18] = I_tot;
    M[25] = -mx_tot;
    M[33] =  mz_tot;
    M[34] =  0.0f;

    uint32_t lim_mask = 0u, lim_neg_mask = 0u;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        float q = qp[3 + j];
        if (q < C_JNT_MIN[j]) lim_mask |= (1u << j);
        else if (q > C_JNT_MAX[j]) { lim_mask |= (1u << j); lim_neg_mask |= (1u << j); }
    }

    float inv_d[9], u_rhs[9];
    if (n_act > 0 && n_act <= 2 && lim_mask == 0u) {
        // ====================================================================
        // FAST PATH (~75% of contact substeps): 100% VGPR-Resident Delassus PGS
        //   - ZERO LDS contact loads, ZERO FP16 unpacks, ZERO M=LDL^T rebuild!
        // ====================================================================
        int b0 = (int)(act_b_pack & 0xFu);
        bool hi0 = (b0 >= 4);

        hc_save_M32_lds(M, LP, lane);
        sparse_ldlt_factor_vgpr<false>(M, inv_d);
        sparse_ldlt_fwd_sub(M, qf, u_rhs);
        #pragma unroll
        for (int i = 0; i < 9; ++i) u_rhs[i] *= inv_d[i];

        float wnn0, wnt0, wtt0, Re0, bvt0, aref0, iwp0, iwm0, iw00, an0, at0;
        {
            float px0 = jx[0] + __uint_as_float(LP[44][lane]);
            float ph0 = __uint_as_float(LP[48][lane]);
            uint8_t hm0 = C_BODY_HMASK[b0];
            float hp0 = 0.5f * ph0;
            float jn0_0 = 0.f, jn0_1 = 0.f, jn0_2 = 0.f, jn0_6 = -(px0 - jx[0]);
            float jt0_0 = 0.f, jt0_1 = 0.f, jt0_2 = 0.f, jt0_6 = hp0 - jz[0];
            if (!hi0) {
                if (hm0 & 0x02) { jt0_2 = hp0 - jz[1]; jn0_2 = -(px0 - jx[1]); }
                if (hm0 & 0x04) { jt0_1 = hp0 - jz[2]; jn0_1 = -(px0 - jx[2]); }
                if (hm0 & 0x08) { jt0_0 = hp0 - jz[3]; jn0_0 = -(px0 - jx[3]); }
            } else {
                if (hm0 & 0x10) { jt0_2 = hp0 - jz[4]; jn0_2 = -(px0 - jx[4]); }
                if (hm0 & 0x20) { jt0_1 = hp0 - jz[5]; jn0_1 = -(px0 - jx[5]); }
                if (hm0 & 0x40) { jt0_0 = hp0 - jz[6]; jn0_0 = -(px0 - jx[6]); }
            }
            float un0_0, un0_1, un0_2, un0_6, un0_7, un0_8;
            float ut0_0, ut0_1, ut0_2, ut0_6, ut0_7, ut0_8;
            sparse_ldlt_fwd_contact(M, b0, jn0_0, jn0_1, jn0_2, jn0_6, 1.f, 0.f, un0_0, un0_1, un0_2, un0_6, un0_7, un0_8);
            sparse_ldlt_fwd_contact(M, b0, jt0_0, jt0_1, jt0_2, jt0_6, 0.f, 1.f, ut0_0, ut0_1, ut0_2, ut0_6, ut0_7, ut0_8);
            float d0a = hi0 ? inv_d[3] : inv_d[0], d0b = hi0 ? inv_d[4] : inv_d[1], d0c = hi0 ? inv_d[5] : inv_d[2];
            float yn0_0 = un0_0*d0a, yn0_1 = un0_1*d0b, yn0_2 = un0_2*d0c, yn0_6 = un0_6*inv_d[6], yn0_7 = un0_7*inv_d[7], yn0_8 = un0_8*inv_d[8];
            float yt0_0 = ut0_0*d0a, yt0_1 = ut0_1*d0b, yt0_2 = ut0_2*d0c, yt0_6 = ut0_6*inv_d[6], yt0_7 = ut0_7*inv_d[7], yt0_8 = ut0_8*inv_d[8];
            wnn0 = fmaf(un0_0, yn0_0, fmaf(un0_1, yn0_1, fmaf(un0_2, yn0_2, fmaf(un0_6, yn0_6, fmaf(un0_7, yn0_7, un0_8*yn0_8)))));
            wnt0 = fmaf(un0_0, yt0_0, fmaf(un0_1, yt0_1, fmaf(un0_2, yt0_2, fmaf(un0_6, yt0_6, fmaf(un0_7, yt0_7, un0_8*yt0_8)))));
            wtt0 = fmaf(ut0_0, yt0_0, fmaf(ut0_1, yt0_1, fmaf(ut0_2, yt0_2, fmaf(ut0_6, yt0_6, fmaf(ut0_7, yt0_7, ut0_8*yt0_8)))));
            if (n_act == 2) {
                LP[32][lane] = __float_as_uint(yn0_0); LP[33][lane] = __float_as_uint(yn0_1);
                LP[34][lane] = __float_as_uint(yn0_2); LP[35][lane] = __float_as_uint(yn0_6);
                LP[36][lane] = __float_as_uint(yn0_7); LP[37][lane] = __float_as_uint(yn0_8);
                LP[38][lane] = __float_as_uint(yt0_0); LP[39][lane] = __float_as_uint(yt0_1);
                LP[40][lane] = __float_as_uint(yt0_2); LP[41][lane] = __float_as_uint(yt0_6);
                LP[42][lane] = __float_as_uint(yt0_7); LP[43][lane] = __float_as_uint(yt0_8);
            }
            float za0 = hi0 ? u_rhs[3] : u_rhs[0], zb0 = hi0 ? u_rhs[4] : u_rhs[1], zc0 = hi0 ? u_rhs[5] : u_rhs[2];
            an0 = fmaf(un0_0, za0, fmaf(un0_1, zb0, fmaf(un0_2, zc0, fmaf(un0_6, u_rhs[6], fmaf(un0_7, u_rhs[7], un0_8*u_rhs[8])))));
            at0 = fmaf(ut0_0, za0, fmaf(ut0_1, zb0, fmaf(ut0_2, zc0, fmaf(ut0_6, u_rhs[6], fmaf(ut0_7, u_rhs[7], ut0_8*u_rhs[8])))));
            float qa0 = hi0 ? qv[8] : qv[5], qb0 = hi0 ? qv[7] : qv[4], qc0 = hi0 ? qv[6] : qv[3];
            float vn0 = qv[1] + jn0_6*qv[2] + jn0_2*qc0 + jn0_1*qb0 + jn0_0*qa0;
            float vt0 = qv[0] + jt0_6*qv[2] + jt0_2*qc0 + jt0_1*qb0 + jt0_0*qa0;
            float imp0 = mj_solimp(-ph0, 0.01f);
            Re0 = __fdividef(1.0f - imp0, imp0) * (C_BODY_INVW0[b0] * PYR_SCALE);
            bvt0 = B_SOL * MU * vt0;
            aref0 = -B_SOL * vn0 - K_SOL * imp0 * ph0;
            iwp0 = __fdividef(1.f, wnn0 + 2.f*MU*wnt0 + MU2*wtt0 + Re0);
            iwm0 = __fdividef(1.f, wnn0 - 2.f*MU*wnt0 + MU2*wtt0 + Re0);
            iw00 = __fdividef(1.f, wnn0 + 0.5f*Re0);
        }

        float fp0 = 0.f, fm0 = 0.f, f00 = 0.f;
        if (n_act == 1) {
            #pragma nounroll
            for (int it = 0; it < pgs_iters; ++it) {
                float old_fn = fp0 + fm0 + f00, old_ft = MU * (fp0 - fm0);
                hc_pyr_sub4(an0, at0, fp0, fm0, f00, wnn0, wnt0, wtt0, Re0, aref0, bvt0, iwp0, iwm0, iw00);
                float dfn = (fp0 + fm0 + f00) - old_fn;
                float dft = MU * (fp0 - fm0) - old_ft;
                if (fmaxf(fabsf(dfn), fabsf(dft)) < 0.05f) break;
            }
            hc_apply_contact_jt(
                qf, jx, jz, b0, jx[0] + __uint_as_float(LP[44][lane]), __uint_as_float(LP[48][lane]),
                fp0 + fm0 + f00, MU * (fp0 - fm0)
            );
        } else {
            // Contact 1 setup + 4 cross-Delassus scalars -> 100% VGPR 2-contact PGS!
            int b1 = (int)((act_b_pack >> 4) & 0xFu);
            float wnn1, wnt1, wtt1, Re1, bvt1, aref1, iwp1, iwm1, iw01, an1, at1;
            float w10_nn, w10_nt, w10_tn, w10_tt;
            {
                float px1 = jx[0] + __uint_as_float(LP[45][lane]);
                float ph1 = __uint_as_float(LP[49][lane]);
                uint8_t hm1 = C_BODY_HMASK[b1];
                bool hi1 = (b1 >= 4);
                float hp1 = 0.5f * ph1;
                float jn1_0 = 0.f, jn1_1 = 0.f, jn1_2 = 0.f, jn1_6 = -(px1 - jx[0]);
                float jt1_0 = 0.f, jt1_1 = 0.f, jt1_2 = 0.f, jt1_6 = hp1 - jz[0];
                if (!hi1) {
                    if (hm1 & 0x02) { jt1_2 = hp1 - jz[1]; jn1_2 = -(px1 - jx[1]); }
                    if (hm1 & 0x04) { jt1_1 = hp1 - jz[2]; jn1_1 = -(px1 - jx[2]); }
                    if (hm1 & 0x08) { jt1_0 = hp1 - jz[3]; jn1_0 = -(px1 - jx[3]); }
                } else {
                    if (hm1 & 0x10) { jt1_2 = hp1 - jz[4]; jn1_2 = -(px1 - jx[4]); }
                    if (hm1 & 0x20) { jt1_1 = hp1 - jz[5]; jn1_1 = -(px1 - jx[5]); }
                    if (hm1 & 0x40) { jt1_0 = hp1 - jz[6]; jn1_0 = -(px1 - jx[6]); }
                }
                float un1_0, un1_1, un1_2, un1_6, un1_7, un1_8;
                float ut1_0, ut1_1, ut1_2, ut1_6, ut1_7, ut1_8;
                sparse_ldlt_fwd_contact(M, b1, jn1_0, jn1_1, jn1_2, jn1_6, 1.f, 0.f, un1_0, un1_1, un1_2, un1_6, un1_7, un1_8);
                sparse_ldlt_fwd_contact(M, b1, jt1_0, jt1_1, jt1_2, jt1_6, 0.f, 1.f, ut1_0, ut1_1, ut1_2, ut1_6, ut1_7, ut1_8);
                float d1a = hi1 ? inv_d[3] : inv_d[0], d1b = hi1 ? inv_d[4] : inv_d[1], d1c = hi1 ? inv_d[5] : inv_d[2];
                wnn1 = un1_0*un1_0*d1a + un1_1*un1_1*d1b + un1_2*un1_2*d1c + un1_6*un1_6*inv_d[6] + un1_7*un1_7*inv_d[7] + un1_8*un1_8*inv_d[8];
                wnt1 = un1_0*ut1_0*d1a + un1_1*ut1_1*d1b + un1_2*ut1_2*d1c + un1_6*ut1_6*inv_d[6] + un1_7*ut1_7*inv_d[7] + un1_8*ut1_8*inv_d[8];
                wtt1 = ut1_0*ut1_0*d1a + ut1_1*ut1_1*d1b + ut1_2*ut1_2*d1c + ut1_6*ut1_6*inv_d[6] + ut1_7*ut1_7*inv_d[7] + ut1_8*ut1_8*inv_d[8];
                float yn0_6 = __uint_as_float(LP[35][lane]), yn0_7 = __uint_as_float(LP[36][lane]), yn0_8 = __uint_as_float(LP[37][lane]);
                float yt0_6 = __uint_as_float(LP[41][lane]), yt0_7 = __uint_as_float(LP[42][lane]), yt0_8 = __uint_as_float(LP[43][lane]);
                w10_nn = fmaf(un1_6, yn0_6, fmaf(un1_7, yn0_7, un1_8 * yn0_8));
                w10_nt = fmaf(un1_6, yt0_6, fmaf(un1_7, yt0_7, un1_8 * yt0_8));
                w10_tn = fmaf(ut1_6, yn0_6, fmaf(ut1_7, yn0_7, ut1_8 * yn0_8));
                w10_tt = fmaf(ut1_6, yt0_6, fmaf(ut1_7, yt0_7, ut1_8 * yt0_8));
                if (hi0 == hi1) {
                    float yn0_0 = __uint_as_float(LP[32][lane]), yn0_1 = __uint_as_float(LP[33][lane]), yn0_2 = __uint_as_float(LP[34][lane]);
                    float yt0_0 = __uint_as_float(LP[38][lane]), yt0_1 = __uint_as_float(LP[39][lane]), yt0_2 = __uint_as_float(LP[40][lane]);
                    w10_nn = fmaf(un1_0, yn0_0, fmaf(un1_1, yn0_1, fmaf(un1_2, yn0_2, w10_nn)));
                    w10_nt = fmaf(un1_0, yt0_0, fmaf(un1_1, yt0_1, fmaf(un1_2, yt0_2, w10_nt)));
                    w10_tn = fmaf(ut1_0, yn0_0, fmaf(ut1_1, yn0_1, fmaf(ut1_2, yn0_2, w10_tn)));
                    w10_tt = fmaf(ut1_0, yt0_0, fmaf(ut1_1, yt0_1, fmaf(ut1_2, yt0_2, w10_tt)));
                }
                float za1 = hi1 ? u_rhs[3] : u_rhs[0], zb1 = hi1 ? u_rhs[4] : u_rhs[1], zc1 = hi1 ? u_rhs[5] : u_rhs[2];
                an1 = fmaf(un1_0, za1, fmaf(un1_1, zb1, fmaf(un1_2, zc1, fmaf(un1_6, u_rhs[6], fmaf(un1_7, u_rhs[7], un1_8*u_rhs[8])))));
                at1 = fmaf(ut1_0, za1, fmaf(ut1_1, zb1, fmaf(ut1_2, zc1, fmaf(ut1_6, u_rhs[6], fmaf(ut1_7, u_rhs[7], ut1_8*u_rhs[8])))));
                float qa1 = hi1 ? qv[8] : qv[5], qb1 = hi1 ? qv[7] : qv[4], qc1 = hi1 ? qv[6] : qv[3];
                float vn1 = qv[1] + jn1_6*qv[2] + jn1_2*qc1 + jn1_1*qb1 + jn1_0*qa1;
                float vt1 = qv[0] + jt1_6*qv[2] + jt1_2*qc1 + jt1_1*qb1 + jt1_0*qa1;
                float imp1 = mj_solimp(-ph1, 0.01f);
                Re1 = __fdividef(1.0f - imp1, imp1) * (C_BODY_INVW0[b1] * PYR_SCALE);
                bvt1 = B_SOL * MU * vt1;
                aref1 = -B_SOL * vn1 - K_SOL * imp1 * ph1;
                iwp1 = __fdividef(1.f, wnn1 + 2.f*MU*wnt1 + MU2*wtt1 + Re1);
                iwm1 = __fdividef(1.f, wnn1 - 2.f*MU*wnt1 + MU2*wtt1 + Re1);
                iw01 = __fdividef(1.f, wnn1 + 0.5f*Re1);
            }

            float fp1 = 0.f, fm1 = 0.f, f01 = 0.f;
            #pragma nounroll
            for (int it = 0; it < pgs_iters; ++it) {
                float old_fn0 = fp0 + fm0 + f00, old_ft0 = MU * (fp0 - fm0);
                hc_pyr_sub4(an0, at0, fp0, fm0, f00, wnn0, wnt0, wtt0, Re0, aref0, bvt0, iwp0, iwm0, iw00);
                float dfn0 = (fp0 + fm0 + f00) - old_fn0;
                float dft0 = MU * (fp0 - fm0) - old_ft0;
                an1 = fmaf(dfn0, w10_nn, fmaf(dft0, w10_nt, an1));
                at1 = fmaf(dfn0, w10_tn, fmaf(dft0, w10_tt, at1));

                float old_fn1 = fp1 + fm1 + f01, old_ft1 = MU * (fp1 - fm1);
                hc_pyr_sub4(an1, at1, fp1, fm1, f01, wnn1, wnt1, wtt1, Re1, aref1, bvt1, iwp1, iwm1, iw01);
                float dfn1 = (fp1 + fm1 + f01) - old_fn1;
                float dft1 = MU * (fp1 - fm1) - old_ft1;
                an0 = fmaf(dfn1, w10_nn, fmaf(dft1, w10_tn, an0));
                at0 = fmaf(dfn1, w10_nt, fmaf(dft1, w10_tt, at0));

                if (fmaxf(fmaxf(fabsf(dfn0), fabsf(dft0)), fmaxf(fabsf(dfn1), fabsf(dft1))) < 0.05f) break;
            }
            hc_apply_contact_jt(
                qf, jx, jz, b0, jx[0] + __uint_as_float(LP[44][lane]), __uint_as_float(LP[48][lane]),
                fp0 + fm0 + f00, MU * (fp0 - fm0)
            );
            hc_apply_contact_jt(
                qf, jx, jz, b1, jx[0] + __uint_as_float(LP[45][lane]), __uint_as_float(LP[49][lane]),
                fp1 + fm1 + f01, MU * (fp1 - fm1)
            );
        }
        hc_load_M32_lds(M, LP, lane);
    } else if (n_act > 0 || lim_mask != 0u) {
        // ====================================================================
        // GENERAL PATH (~15% of substeps): n_act >= 3 or joint limits active
        //   - Contiguous LP[s * 11 + 0..10] (no s==0 branch!) + LDL^T
        // ====================================================================
        sparse_ldlt_factor_vgpr<false>(M, inv_d);
        sparse_ldlt_fwd_sub(M, qf, u_rhs);
        #pragma unroll
        for (int i = 0; i < 9; ++i) u_rhs[i] *= inv_d[i];
        float* z = u_rhs;

        #pragma nounroll
        for (int s = 0; s < n_act; ++s) {
            int b = (int)((act_b_pack >> (s * 4)) & 0xFu);
            float px = jx[0] + __uint_as_float(LP[44 + s][lane]);
            float phi = __uint_as_float(LP[48 + s][lane]);
            uint8_t hm = C_BODY_HMASK[b];
            bool hi_leg = (b >= 4);
            float hp = 0.5f * phi;
            float jn0 = 0.f, jn1 = 0.f, jn2 = 0.f, jn6 = -(px - jx[0]);
            float jt0 = 0.f, jt1 = 0.f, jt2 = 0.f, jt6 = hp - jz[0];
            if (!hi_leg) {
                if (hm & 0x02) { jt2 = hp - jz[1]; jn2 = -(px - jx[1]); }
                if (hm & 0x04) { jt1 = hp - jz[2]; jn1 = -(px - jx[2]); }
                if (hm & 0x08) { jt0 = hp - jz[3]; jn0 = -(px - jx[3]); }
            } else {
                if (hm & 0x10) { jt2 = hp - jz[4]; jn2 = -(px - jx[4]); }
                if (hm & 0x20) { jt1 = hp - jz[5]; jn1 = -(px - jx[5]); }
                if (hm & 0x40) { jt0 = hp - jz[6]; jn0 = -(px - jx[6]); }
            }
            float un0, un1, un2, un6, un7, un8;
            float ut0, ut1, ut2, ut6, ut7, ut8;
            sparse_ldlt_fwd_contact(M, b, jn0, jn1, jn2, jn6, 1.f, 0.f, un0, un1, un2, un6, un7, un8);
            sparse_ldlt_fwd_contact(M, b, jt0, jt1, jt2, jt6, 0.f, 1.f, ut0, ut1, ut2, ut6, ut7, ut8);
            float da = hi_leg ? inv_d[3] : inv_d[0], db = hi_leg ? inv_d[4] : inv_d[1], dc = hi_leg ? inv_d[5] : inv_d[2];
            float wnn = un0*un0*da + un1*un1*db + un2*un2*dc + un6*un6*inv_d[6] + un7*un7*inv_d[7] + un8*un8*inv_d[8];
            float wnt = un0*ut0*da + un1*ut1*db + un2*ut2*dc + un6*ut6*inv_d[6] + un7*ut7*inv_d[7] + un8*ut8*inv_d[8];
            float wtt = ut0*ut0*da + ut1*ut1*db + ut2*ut2*dc + ut6*ut6*inv_d[6] + ut7*ut7*inv_d[7] + ut8*ut8*inv_d[8];

            float qa = hi_leg ? qv[8] : qv[5], qb = hi_leg ? qv[7] : qv[4], qc = hi_leg ? qv[6] : qv[3];
            float vn = qv[1] + jn6*qv[2] + jn2*qc + jn1*qb + jn0*qa;
            float vt = qv[0] + jt6*qv[2] + jt2*qc + jt1*qb + jt0*qa;
            float imp = mj_solimp(-phi, 0.01f);
            float Re = __fdividef(1.0f - imp, imp) * (C_BODY_INVW0[b] * PYR_SCALE);
            float bvt = B_SOL * MU * vt;
            int base = s * 11;
            LP[base + 0][lane] = pack_f16x2(un0, un1);
            LP[base + 1][lane] = pack_f16x2(un2, un6);
            LP[base + 2][lane] = pack_f16x2(un7, un8);
            LP[base + 3][lane] = pack_f16x2(ut0, ut1);
            LP[base + 4][lane] = pack_f16x2(ut2, ut6);
            LP[base + 5][lane] = pack_f16x2(ut7, ut8);
            LP[base + 6][lane] = pack_f16x2(wnn, wnt);
            LP[base + 7][lane] = pack_f16x2(wtt, Re);
            LP[base + 8][lane] = pack_f16x2(bvt, __fdividef(1.f, wnn + 2.f*MU*wnt + MU2*wtt + Re));
            LP[base + 9][lane] = pack_f16x2(__fdividef(1.f, wnn - 2.f*MU*wnt + MU2*wtt + Re), __fdividef(1.f, wnn + 0.5f*Re));
            LP[base + 10][lane] = __float_as_uint(-B_SOL * vn - K_SOL * imp * phi);
        }

        int n_lim = 0;
        uint32_t lim_hi_mask = 0u;
        uint32_t l0_y0 = 0, l0_y1 = 0, l0_y2 = 0, l0_r = 0;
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
                float u0 = 0.f, u1 = 0.f, u2 = 0.f, u6, u7, u8;
                if (j == 2) { u0 = lsgn; u1 = -M[1]*u0; u2 = fmaf(-M[4], u1, -M[3]*u0); }
                else if (j == 1) { u1 = lsgn; u2 = -M[4]*u1; }
                else if (j == 0) { u2 = lsgn; }
                else if (j == 5) { u0 = lsgn; u1 = -M[7]*u0; u2 = fmaf(-M[10], u1, -M[9]*u0); }
                else if (j == 4) { u1 = lsgn; u2 = -M[10]*u1; }
                else { u2 = lsgn; }
                bool hi = (j >= 3);
                if (!hi) {
                    u6 = fmaf(-M[14], u2, fmaf(-M[13], u1, -M[12]*u0));
                    u7 = fmaf(-M[25], u6, fmaf(-M[21], u2, fmaf(-M[20], u1, -M[19]*u0)));
                    u8 = fmaf(-M[34], u7, fmaf(-M[33], u6, fmaf(-M[29], u2, fmaf(-M[28], u1, -M[27]*u0))));
                } else {
                    lim_hi_mask |= (1u << n_lim);
                    u6 = fmaf(-M[17], u2, fmaf(-M[16], u1, -M[15]*u0));
                    u7 = fmaf(-M[25], u6, fmaf(-M[24], u2, fmaf(-M[23], u1, -M[22]*u0)));
                    u8 = fmaf(-M[34], u7, fmaf(-M[33], u6, fmaf(-M[32], u2, fmaf(-M[31], u1, -M[30]*u0))));
                }
                float da = hi ? inv_d[3] : inv_d[0], db = hi ? inv_d[4] : inv_d[1], dc = hi ? inv_d[5] : inv_d[2];
                float wl = u0*u0*da + u1*u1*db + u2*u2*dc + u6*u6*inv_d[6] + u7*u7*inv_d[7] + u8*u8*inv_d[8];
                float imp = mj_solimp(-lp, 0.03f);
                float R_lim = __fdividef(1.0f - imp, imp) * C_DOF_INVW0[j];
                float rhs = -B_SOL * (lsgn * vj) - K_SOL * imp * lp;
                float inv_w = __fdividef(1.f, wl + R_lim);
                uint32_t py0 = pack_f16x2(u0, u1), py1 = pack_f16x2(u2, u6), py2 = pack_f16x2(u7, u8);
                uint32_t pr = pack_f16x2(R_lim, inv_w);
                if (n_lim == 0) { l0_y0=py0; l0_y1=py1; l0_y2=py2; l0_r=pr; l0_rhs=rhs; }
                else {
                    int k = n_lim - 1;
                    LP[44 + k*4 + 0][lane]=py0; LP[44 + k*4 + 1][lane]=py1;
                    LP[44 + k*4 + 2][lane]=py2; LP[44 + k*4 + 3][lane]=pr;
                    if (k == 0) l1_rhs = rhs; else l2_rhs = rhs;
                }
                ++n_lim;
            }
            if (n_lim > 1) LP[52][lane] = pack_f16x2(l1_rhs, l2_rhs);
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
                    u0=LP[44+k*4+0][lane]; u1=LP[44+k*4+1][lane]; u2=LP[44+k*4+2][lane]; ur=LP[44+k*4+3][lane];
                    f16x2 rh2 = unpack_f16x2(LP[52][lane]);
                    rhs = (k == 0) ? (float)rh2.x : (float)rh2.y;
                }
                f16x2 p0=unpack_f16x2(u0), p1=unpack_f16x2(u1), p2=unpack_f16x2(u2), pr=unpack_f16x2(ur);
                float c0=(float)p0.x, c1=(float)p0.y, c2=(float)p1.x, c6=(float)p1.y, c7=(float)p2.x, c8=(float)p2.y;
                float Rl=(float)pr.x, iwl=(float)pr.y;
                bool hi = ((lim_hi_mask >> l) & 1u) != 0u;
                float za = hi ? z[3] : z[0], zb = hi ? z[4] : z[1], zc = hi ? z[5] : z[2];
                float al = fmaf(c0, za, fmaf(c1, zb, fmaf(c2, zc, fmaf(c6, z[6], fmaf(c7, z[7], c8*z[8])))));
                float cur_fl = (l==0)?fl0:((l==1)?fl1:fl2);
                float res = al - rhs + Rl * cur_fl;
                float nf = fmaxf(0.f, cur_fl - res * iwl);
                float df = nf - cur_fl;
                if (l==0) fl0=nf; else if (l==1) fl1=nf; else fl2=nf;
                max_df = fmaxf(max_df, fabsf(df));
                if (hi) { z[3]=fmaf(df*inv_d[3],c0,z[3]); z[4]=fmaf(df*inv_d[4],c1,z[4]); z[5]=fmaf(df*inv_d[5],c2,z[5]); }
                else    { z[0]=fmaf(df*inv_d[0],c0,z[0]); z[1]=fmaf(df*inv_d[1],c1,z[1]); z[2]=fmaf(df*inv_d[2],c2,z[2]); }
                z[6]=fmaf(df*inv_d[6],c6,z[6]); z[7]=fmaf(df*inv_d[7],c7,z[7]); z[8]=fmaf(df*inv_d[8],c8,z[8]);
            }
            #pragma nounroll
            for (int s = 0; s < n_act; ++s) {
                int b = (int)((act_b_pack >> (s * 4)) & 0xFu);
                bool hi = (b >= 4);
                int base = s * 11;
                f16x2 q0=unpack_f16x2(LP[base+0][lane]), q1=unpack_f16x2(LP[base+1][lane]), q2=unpack_f16x2(LP[base+2][lane]);
                f16x2 q3=unpack_f16x2(LP[base+3][lane]), q4=unpack_f16x2(LP[base+4][lane]), q5=unpack_f16x2(LP[base+5][lane]);
                float un0=(float)q0.x, un1=(float)q0.y, un2=(float)q1.x, un6=(float)q1.y, un7=(float)q2.x, un8=(float)q2.y;
                float ut0=(float)q3.x, ut1=(float)q3.y, ut2=(float)q4.x, ut6=(float)q4.y, ut7=(float)q5.x, ut8=(float)q5.y;
                float za = hi ? z[3] : z[0], zb = hi ? z[4] : z[1], zc = hi ? z[5] : z[2];
                float an = fmaf(un0, za, fmaf(un1, zb, fmaf(un2, zc, fmaf(un6, z[6], fmaf(un7, z[7], un8*z[8])))));
                float at = fmaf(ut0, za, fmaf(ut1, zb, fmaf(ut2, zc, fmaf(ut6, z[6], fmaf(ut7, z[7], ut8*z[8])))));
                f16x2 c0=unpack_f16x2(LP[base+6][lane]), c1=unpack_f16x2(LP[base+7][lane]);
                f16x2 c2=unpack_f16x2(LP[base+8][lane]), c3=unpack_f16x2(LP[base+9][lane]);
                float aref0 = __uint_as_float(LP[base+10][lane]);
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
                    z[3]=fmaf(inv_d[3], fmaf(dfn,un0,dft*ut0), z[3]);
                    z[4]=fmaf(inv_d[4], fmaf(dfn,un1,dft*ut1), z[4]);
                    z[5]=fmaf(inv_d[5], fmaf(dfn,un2,dft*ut2), z[5]);
                } else {
                    z[0]=fmaf(inv_d[0], fmaf(dfn,un0,dft*ut0), z[0]);
                    z[1]=fmaf(inv_d[1], fmaf(dfn,un1,dft*ut1), z[1]);
                    z[2]=fmaf(inv_d[2], fmaf(dfn,un2,dft*ut2), z[2]);
                }
                z[6]=fmaf(inv_d[6], fmaf(dfn,un6,dft*ut6), z[6]);
                z[7]=fmaf(inv_d[7], fmaf(dfn,un7,dft*ut7), z[7]);
                z[8]=fmaf(inv_d[8], fmaf(dfn,un8,dft*ut8), z[8]);
            }
            if (max_df < 0.05f) break;
        }
        sparse_mul_LD(M, z, qf);
        // Reconstruct M = L * D * L^T IN-PLACE in reverse order 35 -> 0 (only runs on rare ~15% general path!)
        float d0=M[0], d1=M[2], d2=M[5], d3=M[6], d4=M[8], d5=M[11], d6=M[18], d7=M[26], d8=M[35];
        M[35]=fmaf(M[27]*d0,M[27],fmaf(M[28]*d1,M[28],fmaf(M[29]*d2,M[29],fmaf(M[30]*d3,M[30],fmaf(M[31]*d4,M[31],fmaf(M[32]*d5,M[32],fmaf(M[33]*d6,M[33],fmaf(M[34]*d7,M[34],d8))))))));
        M[34]=fmaf(M[27]*d0,M[19],fmaf(M[28]*d1,M[20],fmaf(M[29]*d2,M[21],fmaf(M[30]*d3,M[22],fmaf(M[31]*d4,M[23],fmaf(M[32]*d5,M[24],fmaf(M[33]*d6,M[25],M[34]*d7)))))));
        M[33]=fmaf(M[27]*d0,M[12],fmaf(M[28]*d1,M[13],fmaf(M[29]*d2,M[14],fmaf(M[30]*d3,M[15],fmaf(M[31]*d4,M[16],fmaf(M[32]*d5,M[17],M[33]*d6))))));
        M[32]=fmaf(M[30]*d3,M[9],fmaf(M[31]*d4,M[10],M[32]*d5)); M[31]=fmaf(M[30]*d3,M[7],M[31]*d4); M[30]=M[30]*d3;
        M[29]=fmaf(M[27]*d0,M[3],fmaf(M[28]*d1,M[4],M[29]*d2)); M[28]=fmaf(M[27]*d0,M[1],M[28]*d1); M[27]=M[27]*d0;
        M[26]=fmaf(M[19]*d0,M[19],fmaf(M[20]*d1,M[20],fmaf(M[21]*d2,M[21],fmaf(M[22]*d3,M[22],fmaf(M[23]*d4,M[23],fmaf(M[24]*d5,M[24],fmaf(M[25]*d6,M[25],d7)))))));
        M[25]=fmaf(M[19]*d0,M[12],fmaf(M[20]*d1,M[13],fmaf(M[21]*d2,M[14],fmaf(M[22]*d3,M[15],fmaf(M[23]*d4,M[16],fmaf(M[24]*d5,M[17],M[25]*d6))))));
        M[24]=fmaf(M[22]*d3,M[9],fmaf(M[23]*d4,M[10],M[24]*d5)); M[23]=fmaf(M[22]*d3,M[7],M[23]*d4); M[22]=M[22]*d3;
        M[21]=fmaf(M[19]*d0,M[3],fmaf(M[20]*d1,M[4],M[21]*d2)); M[20]=fmaf(M[19]*d0,M[1],M[20]*d1); M[19]=M[19]*d0;
        M[18]=fmaf(M[12]*d0,M[12],fmaf(M[13]*d1,M[13],fmaf(M[14]*d2,M[14],fmaf(M[15]*d3,M[15],fmaf(M[16]*d4,M[16],fmaf(M[17]*d5,M[17],d6))))));
        M[17]=fmaf(M[15]*d3,M[9],fmaf(M[16]*d4,M[10],M[17]*d5)); M[16]=fmaf(M[15]*d3,M[7],M[16]*d4); M[15]=M[15]*d3;
        M[14]=fmaf(M[12]*d0,M[3],fmaf(M[13]*d1,M[4],M[14]*d2)); M[13]=fmaf(M[12]*d0,M[1],M[13]*d1); M[12]=M[12]*d0;
        M[11]=fmaf(M[9]*d3,M[9],fmaf(M[10]*d4,M[10],d5)); M[10]=fmaf(M[9]*d3,M[7],M[10]*d4); M[9]=M[9]*d3;
        M[8]=fmaf(M[7]*d3,M[7],d4); M[7]=M[7]*d3; M[6]=d3;
        M[5]=fmaf(M[3]*d0,M[3],fmaf(M[4]*d1,M[4],d2)); M[4]=fmaf(M[3]*d0,M[1],M[4]*d1); M[3]=M[3]*d0;
        M[2]=fmaf(M[1]*d0,M[1],d1); M[1]=M[1]*d0; M[0]=d0;
    }

    M[0] = HC_M0_IMP_CONST; M[2] += dt * 4.5f; M[5] += dt * 6.0f;
    M[6] = HC_M6_IMP_CONST; M[8] += dt * 3.0f; M[11] += dt * 4.5f;
    sparse_ldlt_factor_vgpr<true>(M, inv_d);
    sparse_ldlt_fwd_sub(M, qf, u_rhs);

    float qacc[9];
    sparse_ldlt_bwd_sub(M, inv_d, u_rhs, qacc);

    float qa[9] = {qacc[8], qacc[7], qacc[6], qacc[2], qacc[1], qacc[0], qacc[5], qacc[4], qacc[3]};
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        qv[i] += dt * qa[i];
        qp[i] += dt * qv[i];
    }
}

// ============================================================================
// TensorCPU v8 Helpers: FP32 V/S + Hash-Seeded SR FP16 M + Unified exp(-(l*g)^2)
// ============================================================================
__device__ __forceinline__ float tcpu_welford_obs_elem(
    float x, float& mean, float& var, float alpha, float one_m_alpha
) {
    float delta = x - mean;
    float m_new = fmaf(alpha, delta, mean);
    float delta2 = x - m_new;
    float v_new = fmaxf(fmaf(one_m_alpha, var, alpha * delta * delta2), 0.0f);
    mean = m_new;
    var = v_new;
    return (x - m_new) * rsqrtf(v_new + TCPU_RMS_EPS);
}

__device__ __forceinline__ void tcpu_welford_obs_pair_f32(
    uint4* __restrict__ wp_slot, float x0, float x1, float alpha, float one_m_alpha,
    float& out0, float& out1
) {
    uint4 u = *wp_slot;
    float m0 = __uint_as_float(u.x), v0 = __uint_as_float(u.y);
    float m1 = __uint_as_float(u.z), v1 = __uint_as_float(u.w);
    out0 = tcpu_welford_obs_elem(x0, m0, v0, alpha, one_m_alpha);
    out1 = tcpu_welford_obs_elem(x1, m1, v1, alpha, one_m_alpha);
    *wp_slot = make_uint4(__float_as_uint(m0), __float_as_uint(v0), __float_as_uint(m1), __float_as_uint(v1));
}

__device__ __forceinline__ float tcpu_dot_s12(
    const float S[4], float (*SHI)[32], int lane, float rew_raw, float rew_cen, float done_p, const uint32_t u[6]
) {
    f16x2 a0 = unpack_f16x2(u[0]), a1 = unpack_f16x2(u[1]);
    f16x2 a4 = unpack_f16x2(u[4]), a5 = unpack_f16x2(u[5]);
    float acc = (float)a0.x * S[0] + (float)a0.y * S[1] + (float)a1.x * S[2] + (float)a1.y * S[3]
              + (float)a4.x * rew_raw + (float)a4.y * rew_cen
              + (float)a5.x * done_p + (float)a5.y;
    if (u[2] != 0u) {
        f16x2 a2 = unpack_f16x2(u[2]);
        acc += (float)a2.x * SHI[0][lane] + (float)a2.y * SHI[1][lane];
    }
    if (u[3] != 0u) {
        f16x2 a3 = unpack_f16x2(u[3]);
        acc += (float)a3.x * SHI[2][lane] + (float)a3.y * SHI[3][lane];
    }
    return acc;
}

__device__ __forceinline__ float tcpu_unpack_lane8(const uint32_t u[4], int idx) {
    f16x2 h = unpack_f16x2(u[idx >> 1]);
    return (idx & 1) ? (float)h.y : (float)h.x;
}

__device__ __forceinline__ void tcpu_mix_v10_f32(
    const float RV0[24], const float RI[17], uint4* __restrict__ wp,
    uint32_t (*PL)[32], int lane, const uint32_t u[5], uint32_t vmask, float out[24]
) {
    #pragma unroll
    for (int j = 0; j < 24; ++j) out[j] = 0.0f;
    if (vmask & 0x1u) {
        f16x2 c01 = unpack_f16x2(u[0]);
        float k0 = (float)c01.x;
        #pragma unroll
        for (int j = 0; j < 24; ++j) out[j] = fmaf(k0, RV0[j], out[j]);
    }
    // V[1..7] live in FP32 inside wp[TCPU_VHI_BASE + (d-1)*6 .. +5] (L1/L2 resident)
    if (vmask & 0xFEu) {
        #pragma nounroll
        for (int d = 1; d < 8; ++d) {
            if (!(vmask & (1u << d))) continue;
            float kd = tcpu_unpack_lane8(u, d);
            int vb = TCPU_VHI_BASE + (d - 1) * TCPU_VU4;
            #pragma unroll
            for (int b = 0; b < 6; ++b) {
                uint4 v = wp[(vb + b) * 32];
                out[b * 4 + 0] = fmaf(kd, __uint_as_float(v.x), out[b * 4 + 0]);
                out[b * 4 + 1] = fmaf(kd, __uint_as_float(v.y), out[b * 4 + 1]);
                out[b * 4 + 2] = fmaf(kd, __uint_as_float(v.z), out[b * 4 + 2]);
                out[b * 4 + 3] = fmaf(kd, __uint_as_float(v.w), out[b * 4 + 3]);
            }
        }
    }
    if (vmask & 0x300u) {
        f16x2 c89 = unpack_f16x2(u[4]);
        if (vmask & 0x100u) {
            float k8 = (float)c89.x;
            #pragma unroll
            for (int j = 0; j < 17; ++j) out[j] = fmaf(k8, RI[j], out[j]);
            out[23] += k8;
        }
        if (vmask & 0x200u) {
            float k9 = (float)c89.y;
            #pragma unroll
            for (int j = 0; j < 24; ++j) out[j] = fmaf(k9, __uint_as_float(PL[24 + j][lane]), out[j]);
        }
    }
}

__device__ __forceinline__ void tcpu_mix_v10_to_lds(
    const float RV0[24], const float RI[17], uint4* __restrict__ wp,
    uint32_t (*PL)[32], int lane, const uint32_t u[5], uint32_t vmask
) {
    float tmp[24];
    tcpu_mix_v10_f32(RV0, RI, wp, PL, lane, u, vmask, tmp);
    #pragma unroll
    for (int j = 0; j < 24; ++j) PL[j][lane] = __float_as_uint(tmp[j]);
}

__device__ __forceinline__ void tcpu_write_s8_f32(
    float S[4], float (*SHI)[32], int lane, float term,
    const uint32_t wu[4], float gv, uint32_t wmask
) {
    if (gv == 0.0f) return;
    float t_fin = sat_f32(term);
    if (wmask & 0xFu) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            if (!(wmask & (1u << d))) continue;
            float wd = tcpu_unpack_lane8(wu, d);
            float lam, alpha;
            soft_assign_weights(wd * gv, lam, alpha);
            if (alpha == 0.0f) continue;
            float tgt = (wd < 0.0f) ? -t_fin : t_fin;
            S[d] = sat_f32(fmaf(lam, S[d], alpha * tgt));
        }
    }
    if (wmask & 0xF0u) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            int reg = 4 + d;
            if (!(wmask & (1u << reg))) continue;
            float wd = tcpu_unpack_lane8(wu, reg);
            float lam, alpha;
            soft_assign_weights(wd * gv, lam, alpha);
            if (alpha == 0.0f) continue;
            float tgt = (wd < 0.0f) ? -t_fin : t_fin;
            SHI[d][lane] = sat_f32(fmaf(lam, SHI[d][lane], alpha * tgt));
        }
    }
}

__device__ __forceinline__ void tcpu_write_v8_f32(
    float RV0[24], uint4* __restrict__ wp, const float term[24],
    const uint32_t wu[4], float gv, uint32_t wmask
) {
    if (gv == 0.0f) return;
    if (wmask & 0x1u) {
        float wd = tcpu_unpack_lane8(wu, 0);
        float lam, alpha;
        soft_assign_weights(wd * gv, lam, alpha);
        if (alpha != 0.0f) {
            float sgn_a = (wd < 0.0f) ? -alpha : alpha;
            #pragma unroll
            for (int j = 0; j < 24; ++j) {
                RV0[j] = sat_f32(fmaf(lam, RV0[j], sgn_a * sat_f32(term[j])));
            }
        }
    }
    if (wmask & 0xFEu) {
        #pragma nounroll
        for (int reg = 1; reg < 8; ++reg) {
            if (!(wmask & (1u << reg))) continue;
            float wd = tcpu_unpack_lane8(wu, reg);
            float lam, alpha;
            soft_assign_weights(wd * gv, lam, alpha);
            if (alpha == 0.0f) continue;
            float sgn_a = (wd < 0.0f) ? -alpha : alpha;
            int vb = TCPU_VHI_BASE + (reg - 1) * TCPU_VU4;
            #pragma unroll
            for (int b = 0; b < 6; ++b) {
                uint4 v = wp[(vb + b) * 32];
                float v0 = sat_f32(fmaf(lam, __uint_as_float(v.x), sgn_a * sat_f32(term[b * 4 + 0])));
                float v1 = sat_f32(fmaf(lam, __uint_as_float(v.y), sgn_a * sat_f32(term[b * 4 + 1])));
                float v2 = sat_f32(fmaf(lam, __uint_as_float(v.z), sgn_a * sat_f32(term[b * 4 + 2])));
                float v3 = sat_f32(fmaf(lam, __uint_as_float(v.w), sgn_a * sat_f32(term[b * 4 + 3])));
                wp[(vb + b) * 32] = make_uint4(
                    __float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), __float_as_uint(v3)
                );
            }
        }
    }
}

__device__ __forceinline__ void tcpu_clear_vs_f32(
    float RV0[24], uint4* __restrict__ wp, float S[4], float (*SHI)[32], int lane, bool uses_vhi
) {
    #pragma unroll
    for (int j = 0; j < 24; ++j) RV0[j] = 0.0f;
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        S[d] = 0.0f;
        SHI[d][lane] = 0.0f;
    }
    if (uses_vhi) {
        #pragma nounroll
        for (int i = 0; i < 7 * TCPU_VU4; ++i) {
            wp[(TCPU_VHI_BASE + i) * 32] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void tcpu_init_w32_l3(
    uint4* __restrict__ wp, float RV0[24], float S[4], float (*SHI)[32], int lane,
    float& obs_count, float& rew_mean, float& rew_var, float& rew_count,
    uint64_t lseed, int k_live, uint32_t m_orig_pack, bool uses_vhi, bool zero_ram
) {
    const uint32_t f1 = 0x3F800000u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        wp[(TCPU_WELFORD_BASE + i) * 32] = make_uint4(0u, f1, 0u, f1);
    }
    wp[(TCPU_WELFORD_BASE + 8) * 32] = make_uint4(0u, f1, 0u, 0u);

    tcpu_clear_vs_f32(RV0, wp, S, SHI, lane, uses_vhi);

    #pragma nounroll
    for (int k = 0; k < k_live; ++k) {
        int mbase = TCPU_M_BASE + k * TCPU_MU4;
        #pragma nounroll
        for (int i = 0; i < TCPU_MU4; ++i) {
            wp[(mbase + i) * 32] = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    obs_count = TCPU_RMS_COUNT_INIT;
    rew_mean = 0.0f;
    rew_var = 1.0f;
    rew_count = TCPU_RMS_COUNT_INIT;
}

__device__ __forceinline__ float tcpu_dot_u4_lds(uint4 u, uint32_t (*PL)[32], int lane, int c0) {
    f16x2 h0 = unpack_f16x2(u.x), h1 = unpack_f16x2(u.y), h2 = unpack_f16x2(u.z), h3 = unpack_f16x2(u.w);
    float acc = (float)h0.x * __uint_as_float(PL[c0 + 0][lane]);
    acc = fmaf((float)h0.y, __uint_as_float(PL[c0 + 1][lane]), acc);
    acc = fmaf((float)h1.x, __uint_as_float(PL[c0 + 2][lane]), acc);
    acc = fmaf((float)h1.y, __uint_as_float(PL[c0 + 3][lane]), acc);
    acc = fmaf((float)h2.x, __uint_as_float(PL[c0 + 4][lane]), acc);
    acc = fmaf((float)h2.y, __uint_as_float(PL[c0 + 5][lane]), acc);
    acc = fmaf((float)h3.x, __uint_as_float(PL[c0 + 6][lane]), acc);
    acc = fmaf((float)h3.y, __uint_as_float(PL[c0 + 7][lane]), acc);
    return acc;
}

__device__ __forceinline__ void tcpu_axpy_u4_yt(uint4 u, float sr, float yt[24], int c0) {
    f16x2 h0 = unpack_f16x2(u.x), h1 = unpack_f16x2(u.y), h2 = unpack_f16x2(u.z), h3 = unpack_f16x2(u.w);
    yt[c0 + 0] = fmaf(sr, (float)h0.x, yt[c0 + 0]);
    yt[c0 + 1] = fmaf(sr, (float)h0.y, yt[c0 + 1]);
    yt[c0 + 2] = fmaf(sr, (float)h1.x, yt[c0 + 2]);
    yt[c0 + 3] = fmaf(sr, (float)h1.y, yt[c0 + 3]);
    yt[c0 + 4] = fmaf(sr, (float)h2.x, yt[c0 + 4]);
    yt[c0 + 5] = fmaf(sr, (float)h2.y, yt[c0 + 5]);
    yt[c0 + 6] = fmaf(sr, (float)h3.x, yt[c0 + 6]);
    yt[c0 + 7] = fmaf(sr, (float)h3.y, yt[c0 + 7]);
}

__device__ __forceinline__ uint4 tcpu_mwrite_u4(
    uint4 d, uint4 o, float lam, float alpha, float r_self, float sr, float sw_mix,
    const float lv[24], int c0, bool do_out, bool do_mix, uint32_t r13
) {
    uint32_t du[4] = {d.x, d.y, d.z, d.w};
    uint32_t ou[4] = {o.x, o.y, o.z, o.w};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        f16x2 dm = unpack_f16x2(du[k]);
        float d0 = (float)dm.x, d1 = (float)dm.y;
        float t0 = r_self * d0, t1 = r_self * d1;
        int col0 = c0 + 2 * k;
        if (do_out) {
            t0 = fmaf(sr, lv[col0 + 0], t0);
            t1 = fmaf(sr, lv[col0 + 1], t1);
        }
        if (do_mix) {
            f16x2 om = unpack_f16x2(ou[k]);
            t0 = fmaf(sw_mix, (float)om.x, t0);
            t1 = fmaf(sw_mix, (float)om.y, t1);
        }
        float v0 = fmaf(lam, d0, alpha * sat_f16_range(t0));
        float v1 = fmaf(lam, d1, alpha * sat_f16_range(t1));
        du[k] = sr_pack_f16x2(v0, v1, r13);
    }
    return make_uint4(du[0], du[1], du[2], du[3]);
}

// ============================================================================
// Templated Full-SIMD L3-Resident TensorCPU v8 (`W32-L3` Persistent Workqueue)
// ============================================================================
template<bool FAST_EVOLVE>
__device__ __forceinline__ void hc_tcpu_run_wave(
    const uint32_t* __restrict__ g_prog,
    const int* __restrict__ g_nops,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint4* __restrict__ wp,
    float* __restrict__ out_ep_returns,
    uint32_t (*PL)[32],
    float (*SHI)[32],
    int global_wave, int lane,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters, int mode
) {
    const int lid  = global_wave * 32 + lane;
    const bool active = (lid < B_lives);
    const int safe_lid = active ? lid : 0;

    const int org_id = FAST_EVOLVE ? ((global_wave * 32) / lives_per_org) : (safe_lid / lives_per_org);
    const uint32_t* __restrict__ prog_hdr = g_prog + (size_t)org_id * (size_t)(TCPU_MAX_OPS * TCPU_OP_U32 + TCPU_PROG_HDR_U32);
    const uint32_t* __restrict__ prog = prog_hdr + TCPU_PROG_HDR_U32;
    const int n_ops = g_nops[org_id];
    const uint32_t meta = prog_hdr[0];
    const int k_live = (int)(meta & 0xFu);
    const uint32_t m_orig_pack = (meta >> 4) & 0xFFFFu;
    const bool uses_z = ((meta >> 20) & 1u) != 0u;
    const bool uses_vhi = FAST_EVOLVE ? (((meta >> 21) & 1u) != 0u) : true;
    const uint64_t lseed = life_seeds[safe_lid];
    const int base_reset = life_reset_stride[safe_lid];

    // FP32 V[0] in 24 VGPRs; FP32 V[1..7] in wp[9..50]; FP32 S[0..3] in 4 VGPRs; S[4..7] in SHI LDS
    float RV0[24];
    float S[4];
    float obs_count, rew_mean, rew_var, rew_count;

    tcpu_init_w32_l3(wp, RV0, S, SHI, lane, obs_count, rew_mean, rew_var, rew_count, lseed, k_live, m_orig_pack, uses_vhi, (!FAST_EVOLVE && mode == 3));

    float prev_rew = 0.0f;
    bool diverged = false;

    for (int ep = 0; ep < episodes; ++ep) {
        if (!FAST_EVOLVE && mode == 7 && ep > 0) {
            tcpu_init_w32_l3(wp, RV0, S, SHI, lane, obs_count, rew_mean, rew_var, rew_count, lseed, k_live, m_orig_pack, uses_vhi, false);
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

        const bool write_ram = FAST_EVOLVE ? true : ((mode != 1) && (mode != 3) && (mode != 8) && !(mode == 2 && ep >= 1));
        const bool clear_vs  = FAST_EVOLVE ? false : (mode == 3 || mode == 8);
        const bool zero_obs  = FAST_EVOLVE ? false : (mode == 6);
        float ep_ret = 0.0f;

        for (int step = 0; step < ep_len; ++step) {
            if (diverged) break;

            // 1) Unified fixed-timescale EMA obs norm into FP32 RI[17] (zero arbitrary clip; I[17..22]=0, I[23]=1)
            float RI[17];
            if (zero_obs) {
                #pragma unroll
                for (int i = 0; i < 17; ++i) RI[i] = 0.0f;
            } else {
                float eff_n = fminf(obs_count + 1.0f, TCPU_REW_EMA_TAU);
                float alpha = __fdividef(1.0f, eff_n);
                float one_m_alpha = 1.0f - alpha;
                tcpu_welford_obs_pair_f32(wp + (TCPU_WELFORD_BASE + 0) * 32, qp[1], qp[2], alpha, one_m_alpha, RI[0], RI[1]);
                tcpu_welford_obs_pair_f32(wp + (TCPU_WELFORD_BASE + 1) * 32, qp[3], qp[4], alpha, one_m_alpha, RI[2], RI[3]);
                tcpu_welford_obs_pair_f32(wp + (TCPU_WELFORD_BASE + 2) * 32, qp[5], qp[6], alpha, one_m_alpha, RI[4], RI[5]);
                tcpu_welford_obs_pair_f32(wp + (TCPU_WELFORD_BASE + 3) * 32, qp[7], qp[8], alpha, one_m_alpha, RI[6], RI[7]);
                tcpu_welford_obs_pair_f32(wp + (TCPU_WELFORD_BASE + 4) * 32, qv[0], qv[1], alpha, one_m_alpha, RI[8], RI[9]);
                tcpu_welford_obs_pair_f32(wp + (TCPU_WELFORD_BASE + 5) * 32, qv[2], qv[3], alpha, one_m_alpha, RI[10], RI[11]);
                tcpu_welford_obs_pair_f32(wp + (TCPU_WELFORD_BASE + 6) * 32, qv[4], qv[5], alpha, one_m_alpha, RI[12], RI[13]);
                tcpu_welford_obs_pair_f32(wp + (TCPU_WELFORD_BASE + 7) * 32, qv[6], qv[7], alpha, one_m_alpha, RI[14], RI[15]);
                {
                    uint4 u = wp[(TCPU_WELFORD_BASE + 8) * 32];
                    float m16 = __uint_as_float(u.x), v16 = __uint_as_float(u.y);
                    RI[16] = tcpu_welford_obs_elem(qv[8], m16, v16, alpha, one_m_alpha);
                    wp[(TCPU_WELFORD_BASE + 8) * 32] = make_uint4(__float_as_uint(m16), __float_as_uint(v16), 0u, 0u);
                }
                obs_count = eff_n;
            }

            const uint64_t step_idx = (!FAST_EVOLVE && mode == 7)
                ? (uint64_t)step
                : ((uint64_t)ep * (uint64_t)ep_len + (uint64_t)step);

            if (uses_z) {
                tcpu_fill_step_z_f32(PL, lane, lseed, step_idx);
            }

            // 2) Dual reward ports: raw REW + fixed-timescale EMA-centered REW_C (tau = 200 steps)
            const bool has_rew = (step > 0) || (ep > 0 && (FAST_EVOLVE || mode != 7));
            float rew_raw = 0.0f;
            float rew_cen = 0.0f;
            if (has_rew) {
                float eff_rew = FAST_EVOLVE ? prev_rew : ((mode == 4) ? 0.0f : ((mode == 5) ? -prev_rew : prev_rew));
                rew_raw = eff_rew;
                float eff_n = fminf(rew_count + 1.0f, TCPU_REW_EMA_TAU);
                float alpha = __fdividef(1.0f, eff_n);
                float rdelta = eff_rew - rew_mean;
                float m_new = fmaf(alpha, rdelta, rew_mean);
                float rdelta2 = eff_rew - m_new;
                rew_var = fmaxf(fmaf(1.0f - alpha, rew_var, alpha * rdelta * rdelta2), 0.0f);
                rew_mean = m_new;
                rew_count = eff_n;
                rew_cen = (eff_rew - m_new) * rsqrtf(rew_var + TCPU_RMS_EPS);
            }
            const float done_p = (ep > 0 && step == 0) ? 1.0f : 0.0f;

            // 3) Execute 3-Axiom Soft-Assign TensorCPU v11 Program (6 universal opcodes, FP32 V/S, SR FP16 M)
            #pragma nounroll
            for (int pc = 0; pc < n_ops; ++pc) {
                const uint32_t* ins = prog + pc * TCPU_OP_U32;
                uint32_t hdr = ins[0];
                int op    = (int)(hdr & 0xFFu);
                int m_idx = (int)((hdr >> 8) & 0xFFu);
                int m_src = (int)((hdr >> 16) & 0xFFu);
                uint32_t orig_pc = (hdr >> 24) & 0xFFu;
                uint32_t mask0 = ins[27];
                uint32_t gh_mask = ins[28];
                uint32_t g_mask = gh_mask & 0xFFFu;
                uint32_t h_mask = (gh_mask >> 12) & 0xFFFu;
                uint32_t p_mask = mask0 & 0x3FFu;
                uint32_t q_mask = (mask0 >> 10) & 0x3FFu;
                uint32_t w_mask = (mask0 >> 20) & 0xFFu;
                if (g_mask == 0u || w_mask == 0u) continue;
                if (op == 7 && !(w_mask & 1u)) continue;

                float gv = tcpu_dot_s12(S, SHI, lane, rew_raw, rew_cen, done_p, ins + 13);
                if (gv == 0.0f) continue;

                if (op == 1) { // OP_S_BILIN
                    float pv = tcpu_dot_s12(S, SHI, lane, rew_raw, rew_cen, done_p, ins + 1);
                    float qv_s = tcpu_dot_s12(S, SHI, lane, rew_raw, rew_cen, done_p, ins + 7);
                    tcpu_write_s8_f32(S, SHI, lane, pv * qv_s, ins + 19, gv, w_mask);
                } else if (op == 2) { // OP_V_LIN
                    float term[24];
                    #pragma unroll
                    for (int j = 0; j < 24; ++j) term[j] = 0.0f;
                    float sv = tcpu_dot_s12(S, SHI, lane, rew_raw, rew_cen, done_p, ins + 7);
                    if (sv != 0.0f && p_mask != 0u) {
                        tcpu_mix_v10_f32(RV0, RI, wp, PL, lane, ins + 1, p_mask, term);
                        #pragma unroll
                        for (int j = 0; j < 24; ++j) term[j] *= sv;
                    }
                    tcpu_write_v8_f32(RV0, wp, term, ins + 19, gv, w_mask);
                } else if (op == 3) { // OP_V_NL: monotone algebraic tanh / scale-invariant c1 + (c0 - c1)/sqrt(1 + y^2)
                    float term[24];
                    #pragma unroll
                    for (int j = 0; j < 24; ++j) term[j] = 0.0f;
                    if (p_mask != 0u) {
                        f16x2 c01 = unpack_f16x2(ins[12]);
                        float c0 = (float)c01.x, c1 = (float)c01.y;
                        if (c0 != 0.0f || c1 != 0.0f) {
                            tcpu_mix_v10_to_lds(RV0, RI, wp, PL, lane, ins + 7, q_mask);
                            tcpu_mix_v10_f32(RV0, RI, wp, PL, lane, ins + 1, p_mask, term);
                            float dc = c0 - c1;
                            #pragma unroll
                            for (int j = 0; j < 24; ++j) {
                                float yj = __uint_as_float(PL[j][lane]);
                                float ay = fabsf(yj);
                                float inv_r = (ay > 1.0e16f) ? 0.0f : rsqrtf(fmaf(yj, yj, 1.0f));
                                term[j] *= fmaf(dc, inv_r, c1);
                            }
                        }
                    }
                    tcpu_write_v8_f32(RV0, wp, term, ins + 19, gv, w_mask);
                } else if (op == 4) { // OP_V_NORM: pure scale-free unit-RMS projection (zero magic floor!)
                    float term[24];
                    #pragma unroll
                    for (int j = 0; j < 24; ++j) term[j] = 0.0f;
                    float sv = tcpu_dot_s12(S, SHI, lane, rew_raw, rew_cen, done_p, ins + 7);
                    if (sv != 0.0f && p_mask != 0u) {
                        tcpu_mix_v10_f32(RV0, RI, wp, PL, lane, ins + 1, p_mask, term);
                        float mx = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 24; ++j) mx = fmaxf(mx, fabsf(term[j]));
                        if (mx > 1.0e16f) {
                            float inv_m = __fdividef(1.0f, mx);
                            float ss = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 24; ++j) {
                                float s = term[j] * inv_m;
                                ss = fmaf(s, s, ss);
                            }
                            float scale = sv * rsqrtf(ss * (1.0f / 24.0f));
                            #pragma unroll
                            for (int j = 0; j < 24; ++j) term[j] = scale * (term[j] * inv_m);
                        } else if (mx > 0.0f) {
                            float ss = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 24; ++j) ss = fmaf(term[j], term[j], ss);
                            float scale = sv * rsqrtf(ss * (1.0f / 24.0f) + 1.0e-12f);
                            #pragma unroll
                            for (int j = 0; j < 24; ++j) term[j] *= scale;
                        }
                    }
                    tcpu_write_v8_f32(RV0, wp, term, ins + 19, gv, w_mask);
                } else if (op == 5) { // OP_V_DOT
                    float dt_v = 0.0f;
                    if (p_mask != 0u && q_mask != 0u) {
                        tcpu_mix_v10_to_lds(RV0, RI, wp, PL, lane, ins + 7, q_mask);
                        float x[24];
                        tcpu_mix_v10_f32(RV0, RI, wp, PL, lane, ins + 1, p_mask, x);
                        float acc = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 24; ++j) acc = fmaf(x[j], __uint_as_float(PL[j][lane]), acc);
                        dt_v = acc * (1.0f / 24.0f);
                    }
                    tcpu_write_s8_f32(S, SHI, lane, dt_v, ins + 19, gv, w_mask);
                } else if (op == 6) { // OP_M_READ (single-pass fused M & M^T load!)
                    float yt[24];
                    #pragma unroll
                    for (int j = 0; j < 24; ++j) yt[j] = 0.0f;
                    if (p_mask != 0u) {
                        f16x2 ab = unpack_f16x2(ins[7]);
                        float qa = (float)ab.x, qb = (float)ab.y;
                        bool do_f = (qa != 0.0f);
                        bool do_t = (qb != 0.0f);
                        if (do_f || do_t) {
                            tcpu_mix_v10_to_lds(RV0, RI, wp, PL, lane, ins + 1, p_mask);
                            const int mbase = TCPU_M_BASE + m_idx * TCPU_MU4;
                            float yf[24];
                            #pragma nounroll
                            for (int r = 0; r < 24; ++r) {
                                int b = mbase + r * 3;
                                uint4 m0 = wp[(b + 0) * 32];
                                uint4 m1 = wp[(b + 1) * 32];
                                uint4 m2 = wp[(b + 2) * 32];
                                if (do_f) {
                                    float acc = tcpu_dot_u4_lds(m0, PL, lane, 0)
                                              + tcpu_dot_u4_lds(m1, PL, lane, 8)
                                              + tcpu_dot_u4_lds(m2, PL, lane, 16);
                                    yf[r] = qa * acc;
                                }
                                if (do_t) {
                                    float sr = qb * __uint_as_float(PL[r][lane]);
                                    tcpu_axpy_u4_yt(m0, sr, yt, 0);
                                    tcpu_axpy_u4_yt(m1, sr, yt, 8);
                                    tcpu_axpy_u4_yt(m2, sr, yt, 16);
                                }
                            }
                            if (do_f) {
                                #pragma unroll
                                for (int j = 0; j < 24; ++j) yt[j] += yf[j];
                            }
                        }
                    }
                    tcpu_write_v8_f32(RV0, wp, yt, ins + 19, gv, w_mask);
                } else if (op == 7) { // OP_M_WRITE: M <- sr((1-a)*M + a*(r_self*M + dot_s(h)*(w2*(u (x) v) + w3*M_src)))
                    if (write_ram) {
                        f16x2 w01 = unpack_f16x2(ins[19]), w23 = unpack_f16x2(ins[20]);
                        float lam, alpha;
                        soft_assign_weights((float)w01.x * gv, lam, alpha);
                        if (alpha == 0.0f) continue;
                        float r_self, _unused_a;
                        soft_assign_weights((float)w01.y, r_self, _unused_a);
                        const float w2 = (float)w23.x, w3 = (float)w23.y;
                        float sv = (h_mask != 0u && ((w_mask & 12u) != 0u))
                            ? tcpu_dot_s12(S, SHI, lane, rew_raw, rew_cen, done_p, ins + 21)
                            : 0.0f;
                        bool do_out = (sv != 0.0f) && ((w_mask & 4u) != 0u) && (p_mask != 0u) && (q_mask != 0u);
                        bool do_mix = (sv != 0.0f) && ((w_mask & 8u) != 0u);
                        if (r_self == 1.0f && !do_out && !do_mix) continue;
                        const float sw_out = do_out ? (sv * w2) : 0.0f;
                        const float sw_mix = do_mix ? (sv * w3) : 0.0f;
                        const uint32_t r13 = tcpu_sr_r13(lseed, step_idx, orig_pc);
                        const int mb = TCPU_M_BASE + m_idx * TCPU_MU4;
                        float lv[24];
                        if (do_out) {
                            tcpu_mix_v10_to_lds(RV0, RI, wp, PL, lane, ins + 1, p_mask);
                            tcpu_mix_v10_f32(RV0, RI, wp, PL, lane, ins + 7, q_mask, lv);
                        }
                        const bool same_mat = (m_src == m_idx);
                        const int ob = TCPU_M_BASE + m_src * TCPU_MU4;
                        #pragma nounroll
                        for (int r = 0; r < 24; ++r) {
                            float sr = do_out ? (sw_out * __uint_as_float(PL[r][lane])) : 0.0f;
                            int b = mb + r * 3;
                            int o = ob + r * 3;
                            #pragma unroll
                            for (int blk = 0; blk < 3; ++blk) {
                                uint4 d = wp[(b + blk) * 32];
                                uint4 os = (!do_mix || same_mat) ? d : wp[(o + blk) * 32];
                                wp[(b + blk) * 32] = tcpu_mwrite_u4(
                                    d, os, lam, alpha, r_self, sr, sw_mix, lv, blk * 8, do_out, do_mix, r13
                                );
                            }
                        }
                    }
                }
            }

            // 4) Read act[0..5] from FP32 RV0[17..22] + HalfCheetah-v4 ClipAction [-1, 1]
            float raw0 = RV0[17], raw1 = RV0[18], raw2 = RV0[19];
            float raw3 = RV0[20], raw4 = RV0[21], raw5 = RV0[22];
            if (!is_finite_f32(raw0 + raw1 + raw2 + raw3 + raw4 + raw5
                               + S[0] + S[1] + S[2] + S[3]
                               + SHI[0][lane] + SHI[1][lane] + SHI[2][lane] + SHI[3][lane])) {
                diverged = true;
                ep_ret = TCPU_DIV_PENALTY;
                break;
            }
            float act[6] = {
                clampf(raw0, -1.0f, 1.0f), clampf(raw1, -1.0f, 1.0f), clampf(raw2, -1.0f, 1.0f),
                clampf(raw3, -1.0f, 1.0f), clampf(raw4, -1.0f, 1.0f), clampf(raw5, -1.0f, 1.0f)
            };
            if (clear_vs) {
                tcpu_clear_vs_f32(RV0, wp, S, SHI, lane, uses_vhi);
            }

            // 5) ART-v4 Exact MuJoCo 5-Substep Physics (2D Bottom-Up CRBA + LDL^T + VGPR Delassus!)
            float x_before = qp[0];
            #pragma nounroll
            for (int sub = 0; sub < 5; ++sub) {
                hc_substep_art4(qp, qv, act, PL, lane, pgs_iters);
            }
            float x_after = qp[0];
            float ctrl_cost = 0.1f * (act[0]*act[0] + act[1]*act[1] + act[2]*act[2]
                                    + act[3]*act[3] + act[4]*act[4] + act[5]*act[5]);
            float rew = (x_after - x_before) * 20.0f - ctrl_cost;
            if (!is_finite_f32(rew) || fabsf(qp[1]) > 50.0f || fabsf(qv[0]) > 200.0f) {
                diverged = true;
                ep_ret = TCPU_DIV_PENALTY;
            } else {
                ep_ret += rew;
                prev_rew = rew;
            }
        }
        if (active) {
            out_ep_returns[(size_t)lid * (size_t)episodes + (size_t)ep] = diverged ? TCPU_DIV_PENALTY : ep_ret;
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
    const int* __restrict__ g_wave_order,
    int* __restrict__ g_work_idx,
    int total_waves,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters
) {
    __shared__ uint32_t PL[53][32]; // 6,784 B LDS
    __shared__ float SHI[4][32];    //   512 B LDS -> total 7,300 B (8 waves/CU!)
    __shared__ int s_qidx;
    const int lane = threadIdx.x;
    const int slot = blockIdx.x;
    uint4* __restrict__ wp = g_mem_l3 + (size_t)slot * (size_t)(TCPU_L3_U4_PER_LIFE * 32) + lane;

    while (true) {
        if (lane == 0) s_qidx = atomicAdd(g_work_idx, 1);
        __syncthreads();
        int qidx = s_qidx;
        if (qidx >= total_waves) break;
        int global_wave = g_wave_order[qidx];
        hc_tcpu_run_wave<true>(
            g_prog, g_nops, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
            wp, out_ep_returns, PL, SHI, global_wave, lane,
            B_lives, lives_per_org, episodes, ep_len, pgs_iters, 0
        );
    }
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
    __shared__ uint32_t PL[53][32];
    __shared__ float SHI[4][32];
    const int lane = threadIdx.x;
    const int wg   = blockIdx.x;
    const int global_wave = chunk_wave_offset + wg;
    uint4* __restrict__ wp = g_mem_l3 + (size_t)wg * (size_t)(TCPU_L3_U4_PER_LIFE * 32) + lane;
    hc_tcpu_run_wave<false>(
        g_prog, g_nops, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
        wp, out_ep_returns, PL, SHI, global_wave, lane,
        B_lives, lives_per_org, episodes, ep_len, pgs_iters, ablation_mode
    );
}
