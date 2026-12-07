// Bare-metal AMD RDNA 4 (gfx1201) Ultra-Fast Principled Unified Continuous Plastic Field
// (`UniField v2`: N=32 homogeneous neurons, R=8 full-motor-rank nonlinear latent bottleneck,
//  C=2 field channels, 4-dim Cauchy-damped scalar modulator, 128 continuous genome params in FP16)
// + ART-v3 Zero-Global, Zero-Scratch, 5,376 B LDS Exact MuJoCo HalfCheetah-v4 Persistent Megakernel.
//
// First-principles design (zero RL bias, zero hand-wired O/H/A silos, exact B_32 x B_8 equivariance):
//   - ONE homogeneous continuous 2-channel field X[0..1][0..31] (N=32 neurons):
//       neurons  0..16 : 17 sensory ports (receive external input I[i] = obs[i])
//       neurons 17..22 : 6 motor ports (I[i] = 0; emit act[j] = smooth_odd(X0[17+j]))
//       neurons 23..30 : 8 internal hidden neurons (I[i] = 0)
//       neuron  31     : 1 reference port (I[31] = 1.0)
//   - ONE homogeneous factorized plastic operator pair (U, V) in FP16 (32x8 + 32x8 = 512 synapses = 1024 B/life):
//       Pass 1 (V): z = smooth_odd(z_decay*z_prev + z_scale*(V^T v_in)) * gain(S)  AND  update V in-place
//                   with feedback-aligned local signal zu_prev = U^T u_field (+ c_self_v * z_prev).
//       Pass 2 (U): f = U z_act, zu_next = U^T u_field  AND  update U in-place with u_field x z_act,
//                   fused per-row ball regulation (||row||_2 <= 4.0) + Cauchy-Oja damping (1 rsqrtf/row),
//                   and odd-symmetric local BCM gating (1 + 2*smooth_odd(c_bcm * X0 * X1)).
//   - Zero-lag 2-layer nonlinear mapping x -> U sigma(V^T x) in ONE pass per env step.
//   - Exact B_32 x B_8 signed-permutation equivariance; ZeroMatrices (U=V=0) emits EXACT 0.000000 actions.
//   - 4-dim Cauchy-damped multi-timescale scalar modulator S[0..3] reading 8 exact B_32 x B_8 invariants.
//   - ART-v3 Physics: 5,376 B LDS (LP[42][32]), 0 bytes global memory, 0 scratch spills, exact 2-Cholesky
//     MuJoCo Euler 5-substep dynamics.

typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef _Float16 f16x2 __attribute__((ext_vector_type(2)));

#define UF_N 32
#define UF_N2 16
#define UF_R 8
#define UF_R2 4
#define UF_C 2
#define UF_DS 4
#define UF_N_PARAMS 128
#define UF_N_PARAMS_U4 16

#define OFFU4_U 0
#define OFFU4_V 32
#define OFFU4_X 64
#define OFFU4_Z 72
#define UF_MEM_U4_STRIDE 75

#define ROW_BALL_INV_R2 0.0625f // 1 / 4.0^2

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

__device__ __forceinline__ float fast_sigmoid(float x) {
    float c = clampf(x, -12.0f, 12.0f);
    return __fdividef(1.0f, 1.0f + __expf(-c));
}

__device__ __forceinline__ float cauchy_damp(float g) {
    return __fdividef(1.0f, 1.0f + g * g);
}

// Smooth C^1 strictly-odd [-1, 1] activation in packed f16x2:
//   s(x) = t - (4/27)*t^3 for t = clamp(x, -1.5, 1.5).
//   s(0)=0, s'(0)=1, s(+-1.5)=+-1, s'(+-1.5)=0, s(-x) = -s(x) bit-exact!
//   ZERO SFU instructions! Executes 2 neurons in 3 packed f16x2 cycles!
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

__device__ __forceinline__ void unifield_init_weights_inline(
    uint4* __restrict__ wp, uint64_t lseed, float u_scale, float v_scale, bool zero_mats
) {
    const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
    if (zero_mats) {
        #pragma nounroll
        for (int i = 0; i < 64; ++i) wp[i * 32] = z4;
    } else {
        #pragma nounroll
        for (int r = 0; r < 32; ++r) {
            int c = r * 8;
            wp[(OFFU4_U + r) * 32] = make_uint4(
                pack_f16x2(det_gauss_weight(lseed, 0u, (uint32_t)(c + 0), u_scale), det_gauss_weight(lseed, 0u, (uint32_t)(c + 1), u_scale)),
                pack_f16x2(det_gauss_weight(lseed, 0u, (uint32_t)(c + 2), u_scale), det_gauss_weight(lseed, 0u, (uint32_t)(c + 3), u_scale)),
                pack_f16x2(det_gauss_weight(lseed, 0u, (uint32_t)(c + 4), u_scale), det_gauss_weight(lseed, 0u, (uint32_t)(c + 5), u_scale)),
                pack_f16x2(det_gauss_weight(lseed, 0u, (uint32_t)(c + 6), u_scale), det_gauss_weight(lseed, 0u, (uint32_t)(c + 7), u_scale))
            );
            wp[(OFFU4_V + r) * 32] = make_uint4(
                pack_f16x2(det_gauss_weight(lseed, 1u, (uint32_t)(c + 0), v_scale), det_gauss_weight(lseed, 1u, (uint32_t)(c + 1), v_scale)),
                pack_f16x2(det_gauss_weight(lseed, 1u, (uint32_t)(c + 2), v_scale), det_gauss_weight(lseed, 1u, (uint32_t)(c + 3), v_scale)),
                pack_f16x2(det_gauss_weight(lseed, 1u, (uint32_t)(c + 4), v_scale), det_gauss_weight(lseed, 1u, (uint32_t)(c + 5), v_scale)),
                pack_f16x2(det_gauss_weight(lseed, 1u, (uint32_t)(c + 6), v_scale), det_gauss_weight(lseed, 1u, (uint32_t)(c + 7), v_scale))
            );
        }
    }
}

extern "C" __global__ void hc_unifield_init_kernel(
    const uint32_t* __restrict__ g_theta_fp16,
    const uint64_t* __restrict__ life_seeds,
    uint32_t* __restrict__ g_w_fp16,
    int B_lives, int lives_per_org, int ablation_mode
) {
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= B_lives) return;

    const int org_id = lid / lives_per_org;
    const uint4* __restrict__ th = ((const uint4*)g_theta_fp16) + (size_t)org_id * (size_t)UF_N_PARAMS_U4;
    f16x2 p13_hi = unpack_f16x2(th[6].w);
    float u_scale = 0.02f + 0.48f * fast_sigmoid((float)p13_hi.x);
    float v_scale = 0.02f + 0.48f * fast_sigmoid((float)p13_hi.y);

    uint4* wp = ((uint4*)g_w_fp16) + (size_t)wg * (size_t)(UF_MEM_U4_STRIDE * 32) + lane;
    unifield_init_weights_inline(wp, life_seeds[lid], u_scale, v_scale, ablation_mode == 3);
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
// Templated UniField v2 Persistent Megakernel body:
//   - FAST_EVOLVE = true  : straight-line mode 0 (ZERO ablation branches, ZERO init call -> max SPS!)
//   - FAST_EVOLVE = false : full 8-mode causal ablation engine (modes 0..7 for audits & tests)
// ============================================================================
template<bool FAST_EVOLVE>
__device__ __forceinline__ void hc_unifield_body(
    const uint32_t* __restrict__ g_theta_fp16, // [n_orgs, 16 uint4s] (256 B/org)
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint32_t* __restrict__ g_w_fp16,
    float* __restrict__ out_ep_returns,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters, int mode
) {
    __shared__ uint32_t LP[42][32];
    const int lane = threadIdx.x;
    const int wg = blockIdx.x;
    const int lid = wg * 32 + lane;
    if (lid >= B_lives) return;

    const int org_id = lid / lives_per_org;
    const uint4* __restrict__ g_th4 = (const uint4*)g_theta_fp16;
    const size_t th_base_off = (size_t)org_id * (size_t)UF_N_PARAMS_U4;
    // Prevent LLVM LICM from hoisting all 16 uint4s (64 VGPRs!) out of the step loop across physics,
    // while preserving pure global_load_b128 (0 flat_ loads!).
    auto get_th_step = [&]() __attribute__((always_inline)) -> const uint4* {
        size_t off = th_base_off;
        asm volatile("" : "+v"(off));
        return g_th4 + off;
    };

    uint4* __restrict__ wp_wg = ((uint4*)g_w_fp16) + (size_t)wg * (size_t)(UF_MEM_U4_STRIDE * 32);
    uint4* __restrict__ wp = wp_wg + lane;
    uint2* __restrict__ wp_x = ((uint2*)(wp_wg + OFFU4_X * 32)) + lane;
    const int base_reset = life_reset_stride[lid];

    const f16x2 z2 = {(_Float16)0.0f, (_Float16)0.0f};
    const f16x2 one2 = {(_Float16)1.0f, (_Float16)1.0f};
    const f16x2 two2 = {(_Float16)2.0f, (_Float16)2.0f};
    const f16x2 half2 = {(_Float16)0.5f, (_Float16)0.5f};
    const f16x2 qtr2 = {(_Float16)0.25f, (_Float16)0.25f};
    const f16x2 four2 = {(_Float16)4.0f, (_Float16)4.0f};

    #pragma nounroll
    for (int j = 0; j < 16; ++j) { wp_x[j * 32] = make_uint2(0u, 0u); }
    wp[(OFFU4_Z + 0) * 32] = make_uint4(0u, 0u, 0u, 0u);
    wp[(OFFU4_Z + 1) * 32] = make_uint4(0u, 0u, 0u, 0u);
    wp[(OFFU4_Z + 2) * 32] = make_uint4(0u, 0u, 0u, 0u);

    float prev_rew = 0.0f;
    bool diverged = false;

    for (int ep = 0; ep < episodes; ++ep) {
        if (!FAST_EVOLVE && mode == 7 && ep > 0) {
            f16x2 p13_hi = unpack_f16x2(get_th_step()[6].w);
            float u_sc = 0.02f + 0.48f * fast_sigmoid((float)p13_hi.x);
            float v_sc = 0.02f + 0.48f * fast_sigmoid((float)p13_hi.y);
            unifield_init_weights_inline(wp, life_seeds[lid], u_sc, v_sc, false);
            #pragma nounroll
            for (int j = 0; j < 16; ++j) { wp_x[j * 32] = make_uint2(0u, 0u); }
            wp[(OFFU4_Z + 0) * 32] = make_uint4(0u, 0u, 0u, 0u);
            wp[(OFFU4_Z + 1) * 32] = make_uint4(0u, 0u, 0u, 0u);
            wp[(OFFU4_Z + 2) * 32] = make_uint4(0u, 0u, 0u, 0u);
            prev_rew = 0.0f;
        }
        const int ridx = base_reset + ep;
        float qp[9], qv[9];
        #pragma unroll
        for (int i = 0; i < 9; ++i) {
            qp[i] = reset_qpos[ridx * 9 + i];
            qv[i] = reset_qvel[ridx * 9 + i];
        }

        const bool do_plast = FAST_EVOLVE ? true : ((mode != 1) && (mode != 3) && !(mode == 2 && ep >= 1));
        const bool zero_obs = FAST_EVOLVE ? false : (mode == 6);
        float ep_ret = 0.0f;

        for (int step = 0; step < ep_len; ++step) {
            if (diverged) break;

            float eff_rew = FAST_EVOLVE ? prev_rew : ((mode == 4) ? 0.0f : ((mode == 5) ? -prev_rew : prev_rew));
            float done_pulse = (ep > 0 && step == 0) ? 1.0f : 0.0f;

            // On-demand L1/L2-cached genome loads (barrier prevents LICM hoisting across physics; 0 flat_ ops!)
            const uint4* th_step = get_th_step();
            uint4 t4 = th_step[4], t5 = th_step[5], t6 = th_step[6];
            f16x2 p8_lo = unpack_f16x2(t4.x), p8_hi = unpack_f16x2(t4.y);
            f16x2 p9_lo = unpack_f16x2(t4.z), p9_hi = unpack_f16x2(t4.w);
            const f16x2 vx0 = {p8_lo.x, p8_lo.x}, vx1 = {p8_lo.y, p8_lo.y}, vxI = {p8_hi.x, p8_hi.x}, vpm = {p8_hi.y, p8_hi.y};

            f16x2 en2 = z2, x0n2 = z2, x1n2 = z2, x01d = z2;
            #define STAGE_OBS(J, IA, IB) { \
                uint2 xj = wp_x[(J) * 32]; \
                f16x2 x0j = unpack_f16x2(xj.x), x1j = unpack_f16x2(xj.y); \
                f16x2 Ij = zero_obs ? z2 : (f16x2){(_Float16)(IA), (_Float16)(IB)}; \
                LP[32 + J][lane] = f16x2_to_u32(Ij); \
                f16x2 err = Ij - x0j; \
                en2 += err * err; x0n2 += x0j * x0j; x1n2 += x1j * x1j; x01d += x0j * x1j; \
                f16x2 vin = vx0 * x0j + vx1 * x1j + vxI * Ij; \
                LP[J][lane]      = f16x2_to_u32(vin); \
                LP[16 + J][lane] = f16x2_to_u32(smooth_odd_f16x2(vin + vpm * (x0j - x1j))); \
            }
            #define STAGE_ZERO(J, IB) { \
                uint2 xj = wp_x[(J) * 32]; \
                f16x2 x0j = unpack_f16x2(xj.x), x1j = unpack_f16x2(xj.y); \
                f16x2 Ij = {(_Float16)0.f, (_Float16)(IB)}; \
                f16x2 err = Ij - x0j; \
                en2 += err * err; x0n2 += x0j * x0j; x1n2 += x1j * x1j; x01d += x0j * x1j; \
                f16x2 vin = vx0 * x0j + vx1 * x1j + vxI * Ij; \
                LP[J][lane]      = f16x2_to_u32(vin); \
                LP[16 + J][lane] = f16x2_to_u32(smooth_odd_f16x2(vin + vpm * (x0j - x1j))); \
            }
            STAGE_OBS(0, qp[1], qp[2]) STAGE_OBS(1, qp[3], qp[4]) STAGE_OBS(2, qp[5], qp[6]) STAGE_OBS(3, qp[7], qp[8])
            STAGE_OBS(4, qv[0], qv[1]) STAGE_OBS(5, qv[2], qv[3]) STAGE_OBS(6, qv[4], qv[5]) STAGE_OBS(7, qv[6], qv[7])
            STAGE_OBS(8, qv[8], 0.f)
            STAGE_ZERO(9, 0.f)  STAGE_ZERO(10, 0.f) STAGE_ZERO(11, 0.f)
            STAGE_ZERO(12, 0.f) STAGE_ZERO(13, 0.f) STAGE_ZERO(14, 0.f) STAGE_ZERO(15, 1.0f)
            #undef STAGE_OBS
            #undef STAGE_ZERO

            uint4 zp_u4 = wp[(OFFU4_Z + 0) * 32];
            uint4 zup_u4 = wp[(OFFU4_Z + 1) * 32];
            uint4 sp_u4 = wp[(OFFU4_Z + 2) * 32];
            f16x2 z_prev[4]  = {unpack_f16x2(zp_u4.x),  unpack_f16x2(zp_u4.y),  unpack_f16x2(zp_u4.z),  unpack_f16x2(zp_u4.w)};
            f16x2 zu_prev[4] = {unpack_f16x2(zup_u4.x), unpack_f16x2(zup_u4.y), unpack_f16x2(zup_u4.z), unpack_f16x2(zup_u4.w)};
            f16x2 s01 = unpack_f16x2(sp_u4.x), s23 = unpack_f16x2(sp_u4.y);

            f16x2 zpn2 = z2, zzud = z2;
            #pragma unroll
            for (int k = 0; k < 4; ++k) { zpn2 += z_prev[k]*z_prev[k]; zzud += z_prev[k]*zu_prev[k]; }

            // 4-dim Cauchy-damped scalar modulator S[0..3]
            float rew_sq = smooth_odd_f32(eff_rew * 0.25f);
            float e_n2_f = (float)en2.x + (float)en2.y;
            float x0_n2_f = (float)x0n2.x + (float)x0n2.y;
            float x1_n2_f = (float)x1n2.x + (float)x1n2.y;
            f16x2 q0 = {(_Float16)rew_sq, (_Float16)done_pulse};
            f16x2 q1 = smooth_odd_f16x2((f16x2){(_Float16)(e_n2_f * (1.0f/32.0f)), (_Float16)(x0_n2_f * (1.0f/32.0f))});
            f16x2 q2 = smooth_odd_f16x2((f16x2){(_Float16)(x1_n2_f * (1.0f/32.0f)), (_Float16)(((float)x01d.x+(float)x01d.y) * (1.0f/32.0f))});
            f16x2 q3 = smooth_odd_f16x2((f16x2){(_Float16)(((float)zpn2.x+(float)zpn2.y) * 0.125f), (_Float16)(((float)zzud.x+(float)zzud.y) * 0.125f)});

            uint4 t11 = th_step[11], t12 = th_step[12], t13 = th_step[13];
            f16x2 bs01 = unpack_f16x2(t13.x), bs23 = unpack_f16x2(t13.y);
            f16x2 gs01 = unpack_f16x2(t13.z), gs23 = unpack_f16x2(t13.w);
            float hs[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 wq = th_step[7 + i];
                f16x2 d2 = unpack_f16x2(wq.x)*q0 + unpack_f16x2(wq.y)*q1 + unpack_f16x2(wq.z)*q2 + unpack_f16x2(wq.w)*q3;
                uint32_t ws_lo = (i<2) ? ((i==0)?t11.x:t11.z) : ((i==2)?t12.x:t12.z);
                uint32_t ws_hi = (i<2) ? ((i==0)?t11.y:t11.w) : ((i==2)?t12.y:t12.w);
                d2 += unpack_f16x2(ws_lo)*s01 + unpack_f16x2(ws_hi)*s23;
                float bi = (i<2)?((i==0)?(float)bs01.x:(float)bs01.y):((i==2)?(float)bs23.x:(float)bs23.y);
                hs[i] = smooth_odd_f32(bi + (float)d2.x + (float)d2.y);
            }
            f16x2 h01 = {(_Float16)hs[0], (_Float16)hs[1]}, h23 = {(_Float16)hs[2], (_Float16)hs[3]};
            uint4 t14 = th_step[14], t15 = th_step[15];
            {
                f16x2 d0 = unpack_f16x2(t14.x)*h01 + unpack_f16x2(t14.y)*h23;
                f16x2 d1 = unpack_f16x2(t14.z)*h01 + unpack_f16x2(t14.w)*h23;
                f16x2 d2 = unpack_f16x2(t15.x)*h01 + unpack_f16x2(t15.y)*h23;
                f16x2 d3 = unpack_f16x2(t15.z)*h01 + unpack_f16x2(t15.w)*h23;
                float dd0=(float)d0.x+(float)d0.y, dd1=(float)d1.x+(float)d1.y, dd2=(float)d2.x+(float)d2.y, dd3=(float)d3.x+(float)d3.y;
                float g0=cauchy_damp((float)gs01.x), g1=cauchy_damp((float)gs01.y), g2=cauchy_damp((float)gs23.x), g3=cauchy_damp((float)gs23.y);
                s01 = four2 * smooth_odd_f16x2((f16x2){
                    (_Float16)(0.25f * fmaf(g0, (float)s01.x, (1.0f-g0) * dd0 * cauchy_damp(0.5f*dd0))),
                    (_Float16)(0.25f * fmaf(g1, (float)s01.y, (1.0f-g1) * dd1 * cauchy_damp(0.5f*dd1)))
                });
                s23 = four2 * smooth_odd_f16x2((f16x2){
                    (_Float16)(0.25f * fmaf(g2, (float)s23.x, (1.0f-g2) * dd2 * cauchy_damp(0.5f*dd2))),
                    (_Float16)(0.25f * fmaf(g3, (float)s23.y, (1.0f-g3) * dd3 * cauchy_damp(0.5f*dd3)))
                });
            }

            // V plasticity scalars
            float S0 = (float)s01.x, S1 = (float)s01.y, S2 = (float)s23.x, S3 = (float)s23.y;
            f16x2 p10_lo = unpack_f16x2(t5.x), p10_hi = unpack_f16x2(t5.y);
            f16x2 p11_lo = unpack_f16x2(t5.z), p11_hi = unpack_f16x2(t5.w);
            float g_v_base = cauchy_damp((float)p9_lo.x + (float)p11_hi.x * S0 + (float)p11_hi.y * S1);
            float ev_mod   = smooth_odd_f32((float)p11_lo.x + (float)p11_lo.y * rew_sq
                                          + (float)p10_lo.x*S0 + (float)p10_lo.y*S1 + (float)p10_hi.x*S2 + (float)p10_hi.y*S3);
            float eta_v    = 0.15f * ev_mod * __fdividef(1.0f, 1.0f + (x0_n2_f + x1_n2_f) * (1.0f / 64.0f));
            float c_oja_v2 = (float)p9_lo.y * (float)p9_lo.y;
            f16x2 cbcm_v2  = {p9_hi.x, p9_hi.x};
            f16x2 cself_v2 = {p9_hi.y, p9_hi.y};
            f16x2 etav2    = {(_Float16)eta_v, (_Float16)eta_v};

            f16x2 zu_v[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) zu_v[k] = smooth_odd_f16x2(zu_prev[k] + cself_v2 * z_prev[k]);

            // PASS 1 (V: 32x8 = 32 uint4s): z_raw = V^T v_in AND in-place V plasticity
            f16x2 z_raw[4] = {z2, z2, z2, z2};
            #pragma nounroll
            for (int j = 0; j < 16; ++j) {
                f16x2 vin = unpack_f16x2(LP[j][lane]);
                f16x2 v0_2 = {vin.x, vin.x}, v1_2 = {vin.y, vin.y};
                uint4 r0 = wp[(OFFU4_V + 2*j + 0) * 32];
                uint4 r1 = wp[(OFFU4_V + 2*j + 1) * 32];
                f16x2 m00=unpack_f16x2(r0.x), m01=unpack_f16x2(r0.y), m02=unpack_f16x2(r0.z), m03=unpack_f16x2(r0.w);
                f16x2 m10=unpack_f16x2(r1.x), m11=unpack_f16x2(r1.y), m12=unpack_f16x2(r1.z), m13=unpack_f16x2(r1.w);
                z_raw[0] += m00*v0_2 + m10*v1_2; z_raw[1] += m01*v0_2 + m11*v1_2;
                z_raw[2] += m02*v0_2 + m12*v1_2; z_raw[3] += m03*v0_2 + m13*v1_2;

                if (do_plast) {
                    uint2 xj = wp_x[j * 32];
                    f16x2 x0j = unpack_f16x2(xj.x), x1j = unpack_f16x2(xj.y);
                    f16x2 pv = unpack_f16x2(LP[16 + j][lane]);
                    f16x2 bcm = one2 + two2 * smooth_odd_f16x2(cbcm_v2 * x0j * x1j);
                    f16x2 epv = etav2 * pv * bcm;
                    f16x2 sq0 = m00*m00 + m01*m01 + m02*m02 + m03*m03;
                    f16x2 sq1 = m10*m10 + m11*m11 + m12*m12 + m13*m13;
                    float g0f = g_v_base * rsqrtf(fmaxf(1.0f, ((float)sq0.x+(float)sq0.y)*ROW_BALL_INV_R2) + c_oja_v2*(float)vin.x*(float)vin.x);
                    float g1f = g_v_base * rsqrtf(fmaxf(1.0f, ((float)sq1.x+(float)sq1.y)*ROW_BALL_INV_R2) + c_oja_v2*(float)vin.y*(float)vin.y);
                    f16x2 g0 = {(_Float16)g0f, (_Float16)g0f}, g1 = {(_Float16)g1f, (_Float16)g1f};
                    f16x2 e0 = {epv.x, epv.x}, e1 = {epv.y, epv.y};
                    m00 = g0*m00 + e0*zu_v[0]; m01 = g0*m01 + e0*zu_v[1]; m02 = g0*m02 + e0*zu_v[2]; m03 = g0*m03 + e0*zu_v[3];
                    m10 = g1*m10 + e1*zu_v[0]; m11 = g1*m11 + e1*zu_v[1]; m12 = g1*m12 + e1*zu_v[2]; m13 = g1*m13 + e1*zu_v[3];
                    wp[(OFFU4_V + 2*j + 0) * 32] = make_uint4(f16x2_to_u32(m00), f16x2_to_u32(m01), f16x2_to_u32(m02), f16x2_to_u32(m03));
                    wp[(OFFU4_V + 2*j + 1) * 32] = make_uint4(f16x2_to_u32(m10), f16x2_to_u32(m11), f16x2_to_u32(m12), f16x2_to_u32(m13));
                }
            }

            // Latent bottleneck recurrence
            f16x2 p12_lo = unpack_f16x2(t6.x), p12_hi = unpack_f16x2(t6.y), p13_lo = unpack_f16x2(t6.z);
            uint4 t2 = th_step[2], t3 = th_step[3];
            f16x2 p4_lo = unpack_f16x2(t2.x), p4_hi = unpack_f16x2(t2.y);
            f16x2 p5_lo = unpack_f16x2(t2.z), p5_hi = unpack_f16x2(t2.w);
            f16x2 p6_lo = unpack_f16x2(t3.x), p6_hi = unpack_f16x2(t3.y);
            f16x2 p7_lo = unpack_f16x2(t3.z), p7_hi = unpack_f16x2(t3.w);

            float z_dec_f = cauchy_damp((float)p12_lo.x);
            float z_gain_f = 1.0f + 0.5f * smooth_odd_f32((float)p12_hi.x * S0 + (float)p12_hi.y * S1);
            f16x2 zdec2 = {(_Float16)z_dec_f, (_Float16)z_dec_f}, zsc2 = {p12_lo.y, p12_lo.y};
            f16x2 zgn2  = {(_Float16)z_gain_f, (_Float16)z_gain_f}, czp2 = {p5_hi.y, p5_hi.y};
            f16x2 z_act[4], z_pre_u[4], zn2 = z2;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                z_act[k]   = smooth_odd_f16x2(zdec2 * z_prev[k] + zsc2 * z_raw[k]) * zgn2;
                z_pre_u[k] = smooth_odd_f16x2(z_act[k] + czp2 * z_prev[k]);
                zn2 += z_pre_u[k] * z_pre_u[k];
                z_prev[k] = z_act[k];
            }

            // U plasticity scalars
            float g_u_base = cauchy_damp((float)p5_lo.x + (float)p7_hi.x * S0 + (float)p7_hi.y * S1);
            float eu_mod   = smooth_odd_f32((float)p7_lo.x + (float)p7_lo.y * rew_sq
                                          + (float)p6_lo.x*S0 + (float)p6_lo.y*S1 + (float)p6_hi.x*S2 + (float)p6_hi.y*S3);
            float eta_u    = 0.15f * eu_mod * __fdividef(1.0f, 1.0f + ((float)zn2.x + (float)zn2.y) * 0.125f);
            float c_oja_u2 = (float)p5_lo.y * (float)p5_lo.y;
            f16x2 cbcm_u2  = {p5_hi.x, p5_hi.x};
            f16x2 etau2    = {(_Float16)eta_u, (_Float16)eta_u};
            f16x2 ux0={p4_lo.x,p4_lo.x}, ux1={p4_lo.y,p4_lo.y}, uI={p4_hi.x,p4_hi.x}, uf_c={p4_hi.y,p4_hi.y};

            // PASS 2 (U: 32x8 = 32 uint4s): f = U z_act, zu_acc = U^T u_field, in-place U plasticity!
            f16x2 zu_acc[4] = {z2, z2, z2, z2};
            #pragma nounroll
            for (int j = 0; j < 16; ++j) {
                f16x2 Ij = (j < 9) ? unpack_f16x2(LP[32 + j][lane]) : ((j == 15) ? (f16x2){(_Float16)0.f, (_Float16)1.f} : z2);
                uint4 r0 = wp[(OFFU4_U + 2*j + 0) * 32];
                uint4 r1 = wp[(OFFU4_U + 2*j + 1) * 32];
                f16x2 m00=unpack_f16x2(r0.x), m01=unpack_f16x2(r0.y), m02=unpack_f16x2(r0.z), m03=unpack_f16x2(r0.w);
                f16x2 m10=unpack_f16x2(r1.x), m11=unpack_f16x2(r1.y), m12=unpack_f16x2(r1.z), m13=unpack_f16x2(r1.w);

                f16x2 f0_2 = m00*z_act[0] + m01*z_act[1] + m02*z_act[2] + m03*z_act[3];
                f16x2 f1_2 = m10*z_act[0] + m11*z_act[1] + m12*z_act[2] + m13*z_act[3];
                f16x2 fj = {f0_2.x + f0_2.y, f1_2.x + f1_2.y};
                LP[j][lane] = f16x2_to_u32(fj);

                uint2 xj = wp_x[j * 32];
                f16x2 x0j = unpack_f16x2(xj.x), x1j = unpack_f16x2(xj.y);
                f16x2 uf = smooth_odd_f16x2(ux0*x0j + ux1*x1j + uI*Ij + uf_c*fj);
                f16x2 u0_2 = {uf.x, uf.x}, u1_2 = {uf.y, uf.y};
                zu_acc[0] += m00*u0_2 + m10*u1_2; zu_acc[1] += m01*u0_2 + m11*u1_2;
                zu_acc[2] += m02*u0_2 + m12*u1_2; zu_acc[3] += m03*u0_2 + m13*u1_2;

                if (do_plast) {
                    f16x2 bcm = one2 + two2 * smooth_odd_f16x2(cbcm_u2 * x0j * x1j);
                    f16x2 euf = etau2 * uf * bcm;
                    f16x2 sq0 = m00*m00 + m01*m01 + m02*m02 + m03*m03;
                    f16x2 sq1 = m10*m10 + m11*m11 + m12*m12 + m13*m13;
                    float g0f = g_u_base * rsqrtf(fmaxf(1.0f, ((float)sq0.x+(float)sq0.y)*ROW_BALL_INV_R2) + c_oja_u2*(float)fj.x*(float)fj.x);
                    float g1f = g_u_base * rsqrtf(fmaxf(1.0f, ((float)sq1.x+(float)sq1.y)*ROW_BALL_INV_R2) + c_oja_u2*(float)fj.y*(float)fj.y);
                    f16x2 g0 = {(_Float16)g0f, (_Float16)g0f}, g1 = {(_Float16)g1f, (_Float16)g1f};
                    f16x2 e0 = {euf.x, euf.x}, e1 = {euf.y, euf.y};
                    m00 = g0*m00 + e0*z_pre_u[0]; m01 = g0*m01 + e0*z_pre_u[1]; m02 = g0*m02 + e0*z_pre_u[2]; m03 = g0*m03 + e0*z_pre_u[3];
                    m10 = g1*m10 + e1*z_pre_u[0]; m11 = g1*m11 + e1*z_pre_u[1]; m12 = g1*m12 + e1*z_pre_u[2]; m13 = g1*m13 + e1*z_pre_u[3];
                    wp[(OFFU4_U + 2*j + 0) * 32] = make_uint4(f16x2_to_u32(m00), f16x2_to_u32(m01), f16x2_to_u32(m02), f16x2_to_u32(m03));
                    wp[(OFFU4_U + 2*j + 1) * 32] = make_uint4(f16x2_to_u32(m10), f16x2_to_u32(m11), f16x2_to_u32(m12), f16x2_to_u32(m13));
                }
            }

            float zu_dec_f = cauchy_damp((float)p13_lo.x);
            f16x2 zud2 = {(_Float16)zu_dec_f, (_Float16)zu_dec_f}, zusc2 = {p13_lo.y, p13_lo.y};
            #pragma unroll
            for (int k = 0; k < 4; ++k) zu_prev[k] = four2 * smooth_odd_f16x2(qtr2 * (zud2*zu_prev[k] + zusc2*zu_acc[k]));
            wp[(OFFU4_Z + 0) * 32] = make_uint4(f16x2_to_u32(z_prev[0]), f16x2_to_u32(z_prev[1]), f16x2_to_u32(z_prev[2]), f16x2_to_u32(z_prev[3]));
            wp[(OFFU4_Z + 1) * 32] = make_uint4(f16x2_to_u32(zu_prev[0]), f16x2_to_u32(zu_prev[1]), f16x2_to_u32(zu_prev[2]), f16x2_to_u32(zu_prev[3]));
            wp[(OFFU4_Z + 2) * 32] = make_uint4(f16x2_to_u32(s01), f16x2_to_u32(s23), 0u, 0u);

            // Homogeneous odd-preserving 2-channel field update
            uint4 t0 = th_step[0], t1 = th_step[1];
            f16x2 p0_lo = unpack_f16x2(t0.x), p0_hi = unpack_f16x2(t0.y);
            f16x2 p1_lo = unpack_f16x2(t0.z), p1_hi = unpack_f16x2(t0.w);
            f16x2 p2_lo = unpack_f16x2(t1.x), p2_hi = unpack_f16x2(t1.y);
            f16x2 p3_lo = unpack_f16x2(t1.z), p3_hi = unpack_f16x2(t1.w);
            const f16x2 ax0={p0_lo.x,p0_lo.x}, ax1={p0_lo.y,p0_lo.y}, af0={p0_hi.x,p0_hi.x}, aI0={p0_hi.y,p0_hi.y};
            const f16x2 bx0={p2_lo.x,p2_lo.x}, bx1={p2_lo.y,p2_lo.y}, bf1={p2_hi.x,p2_hi.x}, bI1={p2_hi.y,p2_hi.y};
            const f16x2 cl0={p1_lo.x,p1_lo.x}, ct0={p1_lo.y,p1_lo.y}, cg0={p1_hi.x,p1_hi.x};
            const f16x2 cl1={p3_lo.x,p3_lo.x}, ct1={p3_lo.y,p3_lo.y}, cg1={p3_hi.x,p3_hi.x};
            const f16x2 sm0={(_Float16)((float)p1_hi.y * S0), (_Float16)((float)p1_hi.y * S0)};
            const f16x2 sm1={(_Float16)((float)p3_hi.y * S1), (_Float16)((float)p3_hi.y * S1)};

            float act[6];
            #pragma nounroll
            for (int j = 0; j < 16; ++j) {
                uint2 xj = wp_x[j * 32];
                f16x2 x0j = unpack_f16x2(xj.x), x1j = unpack_f16x2(xj.y);
                f16x2 Ij = (j < 9) ? unpack_f16x2(LP[32 + j][lane]) : ((j == 15) ? (f16x2){(_Float16)0.f, (_Float16)1.f} : z2);
                f16x2 fj = unpack_f16x2(LP[j][lane]);
                f16x2 z0 = ax0*x0j + ax1*x1j + af0*fj + aI0*Ij;
                f16x2 z1 = bx0*x0j + bx1*x1j + bf1*fj + bI1*Ij;
                f16x2 g0 = one2 + half2 * smooth_odd_f16x2(cg0 * x1j * x1j + sm0);
                f16x2 g1 = one2 + half2 * smooth_odd_f16x2(cg1 * x0j * x0j + sm1);
                f16x2 nx0 = four2 * smooth_odd_f16x2(qtr2 * (cl0*z0 + ct0*smooth_odd_f16x2(z0)) * g0);
                f16x2 nx1 = four2 * smooth_odd_f16x2(qtr2 * (cl1*z1 + ct1*smooth_odd_f16x2(z1)) * g1);
                wp_x[j * 32] = make_uint2(f16x2_to_u32(nx0), f16x2_to_u32(nx1));
                if (j == 8)  { act[0] = smooth_odd_f32((float)nx0.y); }
                if (j == 9)  { act[1] = smooth_odd_f32((float)nx0.x); act[2] = smooth_odd_f32((float)nx0.y); }
                if (j == 10) { act[3] = smooth_odd_f32((float)nx0.x); act[4] = smooth_odd_f32((float)nx0.y); }
                if (j == 11) { act[5] = smooth_odd_f32((float)nx0.x); }
            }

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

extern "C" __global__ __launch_bounds__(32, 6) void hc_unifield_evolve_kernel(
    const uint32_t* __restrict__ g_theta_fp16,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint32_t* __restrict__ g_w_fp16,
    float* __restrict__ out_ep_returns,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters
) {
    hc_unifield_body<true>(g_theta_fp16, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
                           g_w_fp16, out_ep_returns, B_lives, lives_per_org, episodes, ep_len, pgs_iters, 0);
}

extern "C" __global__ __launch_bounds__(32, 6) void hc_unifield_ablation_kernel(
    const uint32_t* __restrict__ g_theta_fp16,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint32_t* __restrict__ g_w_fp16,
    float* __restrict__ out_ep_returns,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters, int ablation_mode
) {
    hc_unifield_body<false>(g_theta_fp16, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
                            g_w_fp16, out_ep_returns, B_lives, lives_per_org, episodes, ep_len, pgs_iters, ablation_mode);
}
