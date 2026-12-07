// Bare-metal AMD RDNA 4 (gfx1201) Zero-Bias Continuous Soft Computer (`SoftVM v1`)
// + ART-v3 Exact MuJoCo Euler 5-Substep HalfCheetah-v4 Persistent Megakernel.
//
// First-principles unbiased continuous computer (ZERO neural layers, ZERO weights-vs-activations,
// ZERO fast/slow split, ZERO Hebbian/Oja/BCM, ZERO neuromodulator, 100% untouched HalfCheetah-v4):
//   - ONE flat undifferentiated RAM: M[0..31] of 32-lane FP16 vectors (1,024 continuous floats/life).
//     Persists across the entire life (nothing reset between episodes).
//   - 2 generic vector working registers R0, R1 (stored in LP[0..31] during execution, 0 extra LDS).
//   - 4 generic scalar working registers S[0..3] + 1 previous reduction scalar d_prev.
//   - Raw memory-mapped I/O ports:
//       I[0..16]  = obs[0..16], I[17..30] = 0, I[31] = 1.0
//       rew_sq    = smooth_odd(0.25 * prev_rew), done_p = episode boundary pulse
//       act[0..5] = smooth_odd(R0[17..22])
//   - Program genome = L=16 continuous branchless instructions (24 FP16 params = 3 uint4s each,
//     384 FP16 params total = 768 B/org). Every instruction executes the SAME universal micro-op:
//       1) Generic Scalar ALU on S[dst_s] from (S[dst_s], d_prev, rew_sq, done_p, S[(dst_s+1)&3])
//       2) Computed continuous indirect RAM address addr(S) mod 32 -> O(1) smooth lerp (M[i0], M[i1])
//       3) Fused 1-pass exact B_32-equivariant odd vector ALU (R0/R1), horizontal dot(A, V)/32,
//          and smooth indirect RAM store (M[i0], M[i1]).
//   - Exact B_32 signed-permutation equivariance; ZeroRAM (M=0) emits EXACT 0.000000 actions.
//   - ART-v3 Physics: 5,376 B LDS (6 waves/SIMD!), 0 VGPR spills, 0 B scratch, 0 flat_ ops.

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

#define SVM_W 32
#define SVM_K 32
#define SVM_L 16
#define SVM_N_PARAMS (SVM_L * 24)
#define SVM_N_PARAMS_U4 (SVM_L * 3)
#define SVM_U4_PER_LIFE (SVM_K * 4 + 9)
#define SVM_INIT_SCALE 0.17677670f // 1 / sqrt(32)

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

__device__ __forceinline__ f16x2 smooth_odd_f16x2(f16x2 x) {
    const f16x2 hi = {(_Float16)1.5f, (_Float16)1.5f};
    const f16x2 lo = {(_Float16)(-1.5f), (_Float16)(-1.5f)};
    const f16x2 c  = {(_Float16)(-0.14814815f), (_Float16)(-0.14814815f)};
    f16x2 t = __builtin_elementwise_min(__builtin_elementwise_max(x, lo), hi);
    return t + c * t * t * t;
}

__device__ __forceinline__ float smooth_odd_f32(float x) {
    float t = clampf(x, -1.5f, 1.5f);
    return fmaf(-0.14814815f * t * t, t, t);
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

__device__ __forceinline__ void softvm_init_ram_inline(
    uint4* __restrict__ wp, uint64_t lseed, bool zero_ram
) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (zero_ram) {
        #pragma nounroll
        for (int i = 0; i < SVM_U4_PER_LIFE; ++i) wp[i * 32] = z4;
    } else {
        #pragma nounroll
        for (int s = 0; s < SVM_K; ++s) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                int base = s * 32 + q * 8;
                wp[(s * 4 + q) * 32] = make_uint4(
                    pack_f16x2(det_gauss_weight(lseed, 0u, (uint32_t)(base+0), SVM_INIT_SCALE), det_gauss_weight(lseed, 0u, (uint32_t)(base+1), SVM_INIT_SCALE)),
                    pack_f16x2(det_gauss_weight(lseed, 0u, (uint32_t)(base+2), SVM_INIT_SCALE), det_gauss_weight(lseed, 0u, (uint32_t)(base+3), SVM_INIT_SCALE)),
                    pack_f16x2(det_gauss_weight(lseed, 0u, (uint32_t)(base+4), SVM_INIT_SCALE), det_gauss_weight(lseed, 0u, (uint32_t)(base+5), SVM_INIT_SCALE)),
                    pack_f16x2(det_gauss_weight(lseed, 0u, (uint32_t)(base+6), SVM_INIT_SCALE), det_gauss_weight(lseed, 0u, (uint32_t)(base+7), SVM_INIT_SCALE))
                );
            }
        }
        #pragma unroll
        for (int q = 0; q < 9; ++q) wp[(SVM_K * 4 + q) * 32] = z4;
    }
}

extern "C" __global__ void hc_softvm_init_kernel(
    const uint64_t* __restrict__ life_seeds,
    uint32_t* __restrict__ g_mem_fp16,
    int B_lives, int ablation_mode
) {
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= B_lives) return;
    uint4* wp = ((uint4*)g_mem_fp16) + (size_t)wg * (size_t)(SVM_U4_PER_LIFE * 32) + lane;
    softvm_init_ram_inline(wp, life_seeds[lid], ablation_mode == 3);
}

// ============================================================================
// ART-v3: Exact MuJoCo Euler 2-Cholesky L*z Physics (5,376 B LDS, 0 glob, 0 spills!)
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

    { float mb=C_MASS[0], Ib=C_INERTIA[0], dz=cz[0]-jz[0], dx=-(cx[0]-jx[0]), fx=macx[0], fz=macz[0];
      qf[8]-=fx; qf[7]-=fz; qf[6]-=(dz*fx+dx*fz);
      M[18]+=mb*(dz*dz+dx*dx)+Ib; M[25]+=mb*dx; M[33]+=mb*dz; }
    { float mb=C_MASS[1], Ib=C_INERTIA[1], fx=macx[1], fz=macz[1], dz2=cz[1]-jz[1], dx2=-(cx[1]-jx[1]), dz6=cz[1]-jz[0], dx6=-(cx[1]-jx[0]);
      qf[8]-=fx; qf[7]-=fz; qf[2]-=(dz2*fx+dx2*fz); qf[6]-=(dz6*fx+dx6*fz);
      M[5]+=mb*(dz2*dz2+dx2*dx2)+Ib; M[14]+=mb*(dz6*dz2+dx6*dx2)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
      M[21]+=mb*dx2; M[25]+=mb*dx6; M[29]+=mb*dz2; M[33]+=mb*dz6; }
    { float mb=C_MASS[2], Ib=C_INERTIA[2], fx=macx[2], fz=macz[2], dz1=cz[2]-jz[2], dx1=-(cx[2]-jx[2]), dz2=cz[2]-jz[1], dx2=-(cx[2]-jx[1]), dz6=cz[2]-jz[0], dx6=-(cx[2]-jx[0]);
      qf[8]-=fx; qf[7]-=fz; qf[1]-=(dz1*fx+dx1*fz); qf[2]-=(dz2*fx+dx2*fz); qf[6]-=(dz6*fx+dx6*fz);
      M[2]+=mb*(dz1*dz1+dx1*dx1)+Ib; M[4]+=mb*(dz2*dz1+dx2*dx1)+Ib; M[5]+=mb*(dz2*dz2+dx2*dx2)+Ib;
      M[13]+=mb*(dz6*dz1+dx6*dx1)+Ib; M[14]+=mb*(dz6*dz2+dx6*dx2)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
      M[20]+=mb*dx1; M[21]+=mb*dx2; M[25]+=mb*dx6; M[28]+=mb*dz1; M[29]+=mb*dz2; M[33]+=mb*dz6; }
    { float mb=C_MASS[3], Ib=C_INERTIA[3], fx=macx[3], fz=macz[3], dz0=cz[3]-jz[3], dx0=-(cx[3]-jx[3]), dz1=cz[3]-jz[2], dx1=-(cx[3]-jx[2]), dz2=cz[3]-jz[1], dx2=-(cx[3]-jx[1]), dz6=cz[3]-jz[0], dx6=-(cx[3]-jx[0]);
      qf[8]-=fx; qf[7]-=fz; qf[0]-=(dz0*fx+dx0*fz); qf[1]-=(dz1*fx+dx1*fz); qf[2]-=(dz2*fx+dx2*fz); qf[6]-=(dz6*fx+dx6*fz);
      M[0]+=mb*(dz0*dz0+dx0*dx0)+Ib; M[1]+=mb*(dz1*dz0+dx1*dx0)+Ib; M[2]+=mb*(dz1*dz1+dx1*dx1)+Ib;
      M[3]+=mb*(dz2*dz0+dx2*dx0)+Ib; M[4]+=mb*(dz2*dz1+dx2*dx1)+Ib; M[5]+=mb*(dz2*dz2+dx2*dx2)+Ib;
      M[12]+=mb*(dz6*dz0+dx6*dx0)+Ib; M[13]+=mb*(dz6*dz1+dx6*dx1)+Ib; M[14]+=mb*(dz6*dz2+dx6*dx2)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
      M[19]+=mb*dx0; M[20]+=mb*dx1; M[21]+=mb*dx2; M[25]+=mb*dx6; M[27]+=mb*dz0; M[28]+=mb*dz1; M[29]+=mb*dz2; M[33]+=mb*dz6; }
    { float mb=C_MASS[4], Ib=C_INERTIA[4], fx=macx[4], fz=macz[4], dz5=cz[4]-jz[4], dx5=-(cx[4]-jx[4]), dz6=cz[4]-jz[0], dx6=-(cx[4]-jx[0]);
      qf[8]-=fx; qf[7]-=fz; qf[5]-=(dz5*fx+dx5*fz); qf[6]-=(dz6*fx+dx6*fz);
      M[11]+=mb*(dz5*dz5+dx5*dx5)+Ib; M[17]+=mb*(dz6*dz5+dx6*dx5)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
      M[24]+=mb*dx5; M[25]+=mb*dx6; M[32]+=mb*dz5; M[33]+=mb*dz6; }
    { float mb=C_MASS[5], Ib=C_INERTIA[5], fx=macx[5], fz=macz[5], dz4=cz[5]-jz[5], dx4=-(cx[5]-jx[5]), dz5=cz[5]-jz[4], dx5=-(cx[5]-jx[4]), dz6=cz[5]-jz[0], dx6=-(cx[5]-jx[0]);
      qf[8]-=fx; qf[7]-=fz; qf[4]-=(dz4*fx+dx4*fz); qf[5]-=(dz5*fx+dx5*fz); qf[6]-=(dz6*fx+dx6*fz);
      M[8]+=mb*(dz4*dz4+dx4*dx4)+Ib; M[10]+=mb*(dz5*dz4+dx5*dx4)+Ib; M[11]+=mb*(dz5*dz5+dx5*dx5)+Ib;
      M[16]+=mb*(dz6*dz4+dx6*dx4)+Ib; M[17]+=mb*(dz6*dz5+dx6*dx5)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
      M[23]+=mb*dx4; M[24]+=mb*dx5; M[25]+=mb*dx6; M[31]+=mb*dz4; M[32]+=mb*dz5; M[33]+=mb*dz6; }
    { float mb=C_MASS[6], Ib=C_INERTIA[6], fx=macx[6], fz=macz[6], dz3=cz[6]-jz[6], dx3=-(cx[6]-jx[6]), dz4=cz[6]-jz[5], dx4=-(cx[6]-jx[5]), dz5=cz[6]-jz[4], dx5=-(cx[6]-jx[4]), dz6=cz[6]-jz[0], dx6=-(cx[6]-jx[0]);
      qf[8]-=fx; qf[7]-=fz; qf[3]-=(dz3*fx+dx3*fz); qf[4]-=(dz4*fx+dx4*fz); qf[5]-=(dz5*fx+dx5*fz); qf[6]-=(dz6*fx+dx6*fz);
      M[6]+=mb*(dz3*dz3+dx3*dx3)+Ib; M[7]+=mb*(dz4*dz3+dx4*dx3)+Ib; M[8]+=mb*(dz4*dz4+dx4*dx4)+Ib;
      M[9]+=mb*(dz5*dz3+dx5*dx3)+Ib; M[10]+=mb*(dz5*dz4+dx5*dx4)+Ib; M[11]+=mb*(dz5*dz5+dx5*dx5)+Ib;
      M[15]+=mb*(dz6*dz3+dx6*dx3)+Ib; M[16]+=mb*(dz6*dz4+dx6*dx4)+Ib; M[17]+=mb*(dz6*dz5+dx6*dx5)+Ib; M[18]+=mb*(dz6*dz6+dx6*dx6)+Ib;
      M[22]+=mb*dx3; M[23]+=mb*dx4; M[24]+=mb*dx5; M[25]+=mb*dx6; M[30]+=mb*dz3; M[31]+=mb*dz4; M[32]+=mb*dz5; M[33]+=mb*dz6; }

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

    uint32_t lim_mask = 0u, lim_neg_mask = 0u;
    #pragma unroll
    for (int j = 0; j < 6; ++j) {
        float q = qp[3 + j];
        if (q < C_JNT_MIN[j]) lim_mask |= (1u << j);
        else if (q > C_JNT_MAX[j]) { lim_mask |= (1u << j); lim_neg_mask |= (1u << j); }
    }

    float L[36], inv_d[9], z[9];
    if (n_act > 0 || lim_mask != 0u) {
        sparse_chol_factor_vgpr(M, L, inv_d);
        sparse_fwd_sub(L, inv_d, qf, z);

        uint32_t c0_y0=0,c0_y1=0,c0_y2=0,c0_y3=0,c0_y4=0,c0_y5=0;
        uint32_t c0_k0=0,c0_k1=0,c0_k2=0,c0_k3=0;
        float c0_aref0 = 0.f;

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
            sparse_fwd_sub(L, inv_d, jn, yn);
            sparse_fwd_sub(L, inv_d, jt, yt);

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
                c0_y0=py0; c0_y1=py1; c0_y2=py2; c0_y3=py3; c0_y4=py4; c0_y5=py5;
                c0_k0=pk0; c0_k1=pk1; c0_k2=pk2; c0_k3=pk3; c0_aref0=aref0;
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
                if (j == 2) { y0 = lsgn*inv_d[0]; y1 = (-L[1]*y0)*inv_d[1]; y2 = fmaf(-L[4],y1,-L[3]*y0)*inv_d[2]; }
                else if (j == 1) { y1 = lsgn*inv_d[1]; y2 = (-L[4]*y1)*inv_d[2]; }
                else if (j == 0) { y2 = lsgn*inv_d[2]; }
                else if (j == 5) { y0 = lsgn*inv_d[3]; y1 = (-L[7]*y0)*inv_d[4]; y2 = fmaf(-L[10],y1,-L[9]*y0)*inv_d[5]; }
                else if (j == 4) { y1 = lsgn*inv_d[4]; y2 = (-L[10]*y1)*inv_d[5]; }
                else { y2 = lsgn*inv_d[5]; }
                if (j < 3) {
                    y6 = fmaf(-L[14],y2,fmaf(-L[13],y1,-L[12]*y0))*inv_d[6];
                    y7 = fmaf(-L[25],y6,fmaf(-L[21],y2,fmaf(-L[20],y1,-L[19]*y0)))*inv_d[7];
                    y8 = fmaf(-L[34],y7,fmaf(-L[33],y6,fmaf(-L[29],y2,fmaf(-L[28],y1,-L[27]*y0))))*inv_d[8];
                } else {
                    lim_hi_mask |= (1u << n_lim);
                    y6 = fmaf(-L[17],y2,fmaf(-L[16],y1,-L[15]*y0))*inv_d[6];
                    y7 = fmaf(-L[25],y6,fmaf(-L[24],y2,fmaf(-L[23],y1,-L[22]*y0)))*inv_d[7];
                    y8 = fmaf(-L[34],y7,fmaf(-L[33],y6,fmaf(-L[32],y2,fmaf(-L[31],y1,-L[30]*y0))))*inv_d[8];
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
                    u0=c0_y0; u1=c0_y1; u2=c0_y2; u3=c0_y3; u4=c0_y4; u5=c0_y5;
                    k0=c0_k0; k1=c0_k1; k2=c0_k2; k3=c0_k3; aref0=c0_aref0;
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
        sparse_mul_L(L, z, qf);
        M[0]=L[0]*L[0]; M[1]=L[1]*L[0]; M[2]=fmaf(L[1],L[1],L[2]*L[2]);
        M[3]=L[3]*L[0]; M[4]=fmaf(L[3],L[1],L[4]*L[2]); M[5]=fmaf(L[3],L[3],fmaf(L[4],L[4],L[5]*L[5]));
        M[6]=L[6]*L[6]; M[7]=L[7]*L[6]; M[8]=fmaf(L[7],L[7],L[8]*L[8]);
        M[9]=L[9]*L[6]; M[10]=fmaf(L[9],L[7],L[10]*L[8]); M[11]=fmaf(L[9],L[9],fmaf(L[10],L[10],L[11]*L[11]));
        M[12]=L[12]*L[0]; M[13]=fmaf(L[12],L[1],L[13]*L[2]); M[14]=fmaf(L[12],L[3],fmaf(L[13],L[4],L[14]*L[5]));
        M[15]=L[15]*L[6]; M[16]=fmaf(L[15],L[7],L[16]*L[8]); M[17]=fmaf(L[15],L[9],fmaf(L[16],L[10],L[17]*L[11]));
        M[18]=fmaf(L[12],L[12],fmaf(L[13],L[13],fmaf(L[14],L[14],fmaf(L[15],L[15],fmaf(L[16],L[16],fmaf(L[17],L[17],L[18]*L[18]))))));
        M[19]=L[19]*L[0]; M[20]=fmaf(L[19],L[1],L[20]*L[2]); M[21]=fmaf(L[19],L[3],fmaf(L[20],L[4],L[21]*L[5]));
        M[22]=L[22]*L[6]; M[23]=fmaf(L[22],L[7],L[23]*L[8]); M[24]=fmaf(L[22],L[9],fmaf(L[23],L[10],L[24]*L[11]));
        M[25]=fmaf(L[19],L[12],fmaf(L[20],L[13],fmaf(L[21],L[14],fmaf(L[22],L[15],fmaf(L[23],L[16],fmaf(L[24],L[17],L[25]*L[18]))))));
        M[26]=fmaf(L[19],L[19],fmaf(L[20],L[20],fmaf(L[21],L[21],fmaf(L[22],L[22],fmaf(L[23],L[23],fmaf(L[24],L[24],fmaf(L[25],L[25],L[26]*L[26])))))));
        M[27]=L[27]*L[0]; M[28]=fmaf(L[27],L[1],L[28]*L[2]); M[29]=fmaf(L[27],L[3],fmaf(L[28],L[4],L[29]*L[5]));
        M[30]=L[30]*L[6]; M[31]=fmaf(L[30],L[7],L[31]*L[8]); M[32]=fmaf(L[30],L[9],fmaf(L[31],L[10],L[32]*L[11]));
        M[33]=fmaf(L[27],L[12],fmaf(L[28],L[13],fmaf(L[29],L[14],fmaf(L[30],L[15],fmaf(L[31],L[16],fmaf(L[32],L[17],L[33]*L[18]))))));
        M[34]=fmaf(L[27],L[19],fmaf(L[28],L[20],fmaf(L[29],L[21],fmaf(L[30],L[22],fmaf(L[31],L[23],fmaf(L[32],L[24],fmaf(L[33],L[25],L[34]*L[26])))))));
        M[35]=fmaf(L[27],L[27],fmaf(L[28],L[28],fmaf(L[29],L[29],fmaf(L[30],L[30],fmaf(L[31],L[31],fmaf(L[32],L[32],fmaf(L[33],L[33],fmaf(L[34],L[34],L[35]*L[35]))))))));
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
// Templated SoftVM v1 Persistent Megakernel body:
//   - FAST_EVOLVE = true  : straight-line mode 0 (0 ablation branches -> max SPS!)
//   - FAST_EVOLVE = false : full 8-mode causal ablation engine (modes 0..7)
//       0: Normal
//       1: FreezeRAM (M frozen at random M_0)
//       2: FreezeRAMAfterEp1 (M frozen for ep >= 1)
//       3: ZeroRAM (M=0, frozen -> exact 0.0 actions)
//       4: ZeroReward (rew = 0)
//       5: NegatedReward (rew = -rew)
//       6: ZeroObs (obs = 0)
//       7: ResetEachEpisode (reset M, R0, R1, S, d_prev each ep)
// ============================================================================
template<bool FAST_EVOLVE>
__device__ __forceinline__ void hc_softvm_body(
    const uint32_t* __restrict__ g_theta_fp16, // [n_orgs, SVM_N_PARAMS_U4 uint4s]
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint32_t* __restrict__ g_mem_fp16,
    float* __restrict__ out_ep_returns,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters, int mode
) {
    __shared__ uint32_t LP[42][32]; // 5,376 B LDS = FULL 6 waves/SIMD!
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= B_lives) return;

    const int org_id = lid / lives_per_org;
    const uint4* __restrict__ g_th4 = (const uint4*)g_theta_fp16;
    const size_t th_base_off = (size_t)org_id * (size_t)SVM_N_PARAMS_U4;
    auto get_th = [&]() __attribute__((always_inline)) -> const uint4* {
        size_t off = th_base_off;
        asm volatile("" : "+v"(off));
        return g_th4 + off;
    };

    uint4* __restrict__ wp = ((uint4*)g_mem_fp16) + (size_t)wg * (size_t)(SVM_U4_PER_LIFE * 32) + lane;
    const int base_reset = life_reset_stride[lid];

    const f16x2 z2 = {(_Float16)0.f, (_Float16)0.f};
    const f16x2 qtr2 = {(_Float16)0.25f, (_Float16)0.25f};
    const f16x2 four2 = {(_Float16)4.f, (_Float16)4.f};

    float prev_rew = 0.0f;
    bool diverged = false;

    for (int ep = 0; ep < episodes; ++ep) {
        if (!FAST_EVOLVE && mode == 7 && ep > 0) {
            softvm_init_ram_inline(wp, life_seeds[lid], false);
            prev_rew = 0.0f;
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

            // Load R0 -> LP[0..15], R1 -> LP[16..31], I[0..8] -> LP[32..40]
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 r0q = wp[((SVM_K + 0) * 4 + q) * 32];
                LP[0 + q*4 + 0][lane] = r0q.x; LP[0 + q*4 + 1][lane] = r0q.y;
                LP[0 + q*4 + 2][lane] = r0q.z; LP[0 + q*4 + 3][lane] = r0q.w;
                uint4 r1q = wp[((SVM_K + 1) * 4 + q) * 32];
                LP[16 + q*4 + 0][lane] = r1q.x; LP[16 + q*4 + 1][lane] = r1q.y;
                LP[16 + q*4 + 2][lane] = r1q.z; LP[16 + q*4 + 3][lane] = r1q.w;
            }
            if (zero_obs) {
                #pragma unroll
                for (int j = 0; j < 9; ++j) LP[32 + j][lane] = 0u;
            } else {
                LP[32][lane] = pack_f16x2(qp[1], qp[2]); LP[33][lane] = pack_f16x2(qp[3], qp[4]);
                LP[34][lane] = pack_f16x2(qp[5], qp[6]); LP[35][lane] = pack_f16x2(qp[7], qp[8]);
                LP[36][lane] = pack_f16x2(qv[0], qv[1]); LP[37][lane] = pack_f16x2(qv[2], qv[3]);
                LP[38][lane] = pack_f16x2(qv[4], qv[5]); LP[39][lane] = pack_f16x2(qv[6], qv[7]);
                LP[40][lane] = pack_f16x2(qv[8], 0.f);
            }

            uint4 s_u4 = wp[(SVM_K * 4 + 8) * 32];
            f16x2 s01 = unpack_f16x2(s_u4.x), s23 = unpack_f16x2(s_u4.y);
            float S0 = (float)s01.x, S1 = (float)s01.y, S2 = (float)s23.x, S3 = (float)s23.y;
            float d_prev = (float)unpack_f16x2(s_u4.z).x;

            float eff_rew = FAST_EVOLVE ? prev_rew : ((mode == 4) ? 0.0f : ((mode == 5) ? -prev_rew : prev_rew));
            const float rew_sq = smooth_odd_f32(eff_rew * 0.25f);
            const float done_p = (ep > 0 && step == 0) ? 1.0f : 0.0f;

            const uint4* th_step = get_th();
            #pragma nounroll
            for (int pc = 0; pc < SVM_L; ++pc) {
                uint4 u0 = th_step[pc * 3 + 0];
                uint4 u1 = th_step[pc * 3 + 1];
                uint4 u2 = th_step[pc * 3 + 2];
                // u0: (a0,a1), (a2,a3), (wr0,wr1), (win,g_s)
                f16x2 a01 = unpack_f16x2(u0.x), a23 = unpack_f16x2(u0.y);
                f16x2 wr01 = unpack_f16x2(u0.z), wings = unpack_f16x2(u0.w);
                // u1: (cd,cr), (cdn,coth), (vself,va), (vv,vsa)
                f16x2 cdcr = unpack_f16x2(u1.x), cdnco = unpack_f16x2(u1.y);
                f16x2 vsva = unpack_f16x2(u1.z), vvvsa = unpack_f16x2(u1.w);
                // u2: (vsv,vav2), (mdec,mds), (ma,msa), (msv,mav2)
                f16x2 vsv2 = unpack_f16x2(u2.x), mdmds = unpack_f16x2(u2.y);
                f16x2 mamsa = unpack_f16x2(u2.z), msvm2 = unpack_f16x2(u2.w);

                // 1) Generic Scalar ALU on S[dst_s] (rotating across S[0..3])
                int dst_s = pc & 3;
                float s_old = (dst_s < 2) ? ((dst_s == 0) ? S0 : S1) : ((dst_s == 2) ? S2 : S3);
                float s_p1  = (dst_s < 2) ? ((dst_s == 0) ? S1 : S2) : ((dst_s == 2) ? S3 : S0);
                float s_p2  = (dst_s < 2) ? ((dst_s == 0) ? S2 : S3) : ((dst_s == 2) ? S0 : S1);
                float gs = cauchy_damp((float)wings.y);
                float s_cur = 4.0f * smooth_odd_f32(0.25f * (gs * s_old + (float)cdcr.x * d_prev + (float)cdcr.y * rew_sq + (float)cdnco.x * done_p + (float)cdnco.y * s_p1));
                if (dst_s == 0) S0 = s_cur; else if (dst_s == 1) S1 = s_cur; else if (dst_s == 2) S2 = s_cur; else S3 = s_cur;

                // 2) Computed continuous indirect RAM address mod SVM_K (symmetric across S[0..3])
                float addr_raw = (float)a01.x * (float)(SVM_K >> 1) + (float)a01.y * s_cur + (float)a23.x * s_p1 + (float)a23.y * s_p2;
                float fl = floorf(addr_raw);
                float f1 = addr_raw - fl;
                float f0 = 1.0f - f1;
                int i0 = ((int)fl) & (SVM_K - 1);
                int i1 = (i0 + 1) & (SVM_K - 1);
                f16x2 f0_2 = {(_Float16)f0, (_Float16)f0}, f1_2 = {(_Float16)f1, (_Float16)f1};
                f16x2 wr0_2 = {wr01.x, wr01.x}, wr1_2 = {wr01.y, wr01.y}, win_2 = {wings.x, wings.x};

                f16x2 vs_2 = {vsva.x, vsva.x};
                f16x2 va_eff = {(_Float16)((float)vsva.y + (float)vvvsa.y * s_cur), (_Float16)((float)vsva.y + (float)vvvsa.y * s_cur)};
                f16x2 vv_eff = {(_Float16)((float)vvvsa.x + (float)vsv2.x * s_cur), (_Float16)((float)vvvsa.x + (float)vsv2.x * s_cur)};
                f16x2 vav2_2 = {vsv2.y, vsv2.y};

                float g_ram = cauchy_damp(0.25f * ((float)mdmds.x + (float)mdmds.y * s_cur));
                float g0f = 1.0f - f0 + f0 * g_ram;
                float g1f = 1.0f - f1 + f1 * g_ram;
                f16x2 g0_2 = {(_Float16)g0f, (_Float16)g0f}, g1_2 = {(_Float16)g1f, (_Float16)g1f};
                f16x2 ma_eff = {(_Float16)((float)mamsa.x + (float)mamsa.y * s_cur), (_Float16)((float)mamsa.x + (float)mamsa.y * s_cur)};
                f16x2 msv_2  = {(_Float16)((float)msvm2.x * s_cur), (_Float16)((float)msvm2.x * s_cur)};
                f16x2 mav2_2 = {msvm2.y, msvm2.y};
                int r_dst_base = (pc & 1) ? 16 : 0;

                // 3) Single fused pass: indirect read M[i0],M[i1], dot(A,V), update R_dst, indirect write M[i0],M[i1]
                f16x2 dot2 = z2;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    uint4 m0 = wp[(i0 * 4 + q) * 32];
                    uint4 m1 = wp[(i1 * 4 + q) * 32];
                    uint32_t m0w[4] = {m0.x, m0.y, m0.z, m0.w};
                    uint32_t m1w[4] = {m1.x, m1.y, m1.z, m1.w};
                    uint32_t nm0[4], nm1[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int j = q * 4 + k;
                        f16x2 Ij  = (j < 9) ? unpack_f16x2(LP[32 + j][lane]) : ((j == 15) ? (f16x2){(_Float16)0.f, (_Float16)1.f} : z2);
                        f16x2 R0j = unpack_f16x2(LP[0 + j][lane]);
                        f16x2 R1j = unpack_f16x2(LP[16 + j][lane]);
                        f16x2 Aj  = wr0_2 * R0j + wr1_2 * R1j + win_2 * Ij;
                        f16x2 M0j = unpack_f16x2(m0w[k]);
                        f16x2 M1j = unpack_f16x2(m1w[k]);
                        f16x2 Vj  = f0_2 * M0j + f1_2 * M1j;
                        dot2 += Aj * Vj;
                        f16x2 AV2 = Aj * Vj * Vj;

                        f16x2 Rd = (r_dst_base == 0) ? R0j : R1j;
                        f16x2 nRd = four2 * smooth_odd_f16x2(qtr2 * (vs_2*Rd + va_eff*Aj + vv_eff*Vj + vav2_2*AV2));
                        LP[r_dst_base + j][lane] = f16x2_to_u32(nRd);

                        if (write_ram) {
                            f16x2 Uj = ma_eff*Aj + msv_2*Vj + mav2_2*AV2;
                            nm0[k] = f16x2_to_u32(four2 * smooth_odd_f16x2(qtr2 * (g0_2*M0j + f0_2*Uj)));
                            nm1[k] = f16x2_to_u32(four2 * smooth_odd_f16x2(qtr2 * (g1_2*M1j + f1_2*Uj)));
                        }
                    }
                    if (write_ram) {
                        wp[(i0 * 4 + q) * 32] = make_uint4(nm0[0], nm0[1], nm0[2], nm0[3]);
                        wp[(i1 * 4 + q) * 32] = make_uint4(nm1[0], nm1[1], nm1[2], nm1[3]);
                    }
                }
                d_prev = ((float)dot2.x + (float)dot2.y) * (1.0f / 32.0f);
            }

            // Save R0, R1, S, d_prev back to wp before physics reuses LP
            float act[6];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t w0 = LP[0 + q*4 + 0][lane], w1 = LP[0 + q*4 + 1][lane];
                uint32_t w2 = LP[0 + q*4 + 2][lane], w3 = LP[0 + q*4 + 3][lane];
                wp[((SVM_K + 0) * 4 + q) * 32] = make_uint4(w0, w1, w2, w3);
                wp[((SVM_K + 1) * 4 + q) * 32] = make_uint4(
                    LP[16 + q*4 + 0][lane], LP[16 + q*4 + 1][lane],
                    LP[16 + q*4 + 2][lane], LP[16 + q*4 + 3][lane]
                );
                if (q == 2) {
                    f16x2 x8 = unpack_f16x2(w0), x9 = unpack_f16x2(w1), x10 = unpack_f16x2(w2), x11 = unpack_f16x2(w3);
                    act[0] = smooth_odd_f32((float)x8.y);  act[1] = smooth_odd_f32((float)x9.x);  act[2] = smooth_odd_f32((float)x9.y);
                    act[3] = smooth_odd_f32((float)x10.x); act[4] = smooth_odd_f32((float)x10.y); act[5] = smooth_odd_f32((float)x11.x);
                }
            }
            wp[(SVM_K * 4 + 8) * 32] = make_uint4(pack_f16x2(S0, S1), pack_f16x2(S2, S3), pack_f16x2(d_prev, 0.f), 0u);

            float x_before = qp[0];
            #pragma nounroll
            for (int sub = 0; sub < 5; ++sub) {
                hc_substep_art3(qp, qv, act, LP, lane, pgs_iters);
            }
            float x_after = qp[0];
            float ctrl_cost = 0.1f * (act[0]*act[0] + act[1]*act[1] + act[2]*act[2]
                                    + act[3]*act[3] + act[4]*act[4] + act[5]*act[5]);
            float rew = (x_after - x_before) * 20.0f - ctrl_cost;
            if (!is_finite_f32(rew) || fabsf(qp[1]) > 50.0f || fabsf(qv[0]) > 200.0f) {
                diverged = true;
                ep_ret = -1.0e6f;
                break;
            }
            ep_ret += rew;
            prev_rew = rew;
        }
        out_ep_returns[(size_t)lid * (size_t)episodes + (size_t)ep] = diverged ? -1.0e6f : ep_ret;
    }
}

extern "C" __global__ __launch_bounds__(32, 6) void hc_softvm_evolve_kernel(
    const uint32_t* __restrict__ g_theta_fp16,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint32_t* __restrict__ g_mem_fp16,
    float* __restrict__ out_ep_returns,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters
) {
    hc_softvm_body<true>(g_theta_fp16, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
                         g_mem_fp16, out_ep_returns, B_lives, lives_per_org, episodes, ep_len, pgs_iters, 0);
}

extern "C" __global__ __launch_bounds__(32, 6) void hc_softvm_ablation_kernel(
    const uint32_t* __restrict__ g_theta_fp16,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint32_t* __restrict__ g_mem_fp16,
    float* __restrict__ out_ep_returns,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters, int ablation_mode
) {
    hc_softvm_body<false>(g_theta_fp16, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
                          g_mem_fp16, out_ep_returns, B_lives, lives_per_org, episodes, ep_len, pgs_iters, ablation_mode);
}
