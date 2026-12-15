// ============================================================================
// HyperTensor-24 (`v33`): Pure Elementary FP32-M Rational-Gate Zero-RMSNorm VM
//   - 256 Persistent L3-Resident WGs (1 Wave32 = 32 lives, LPT work-stealing over all 512 waves!)
//   - Width W = 24: 0..16 = RAW untouched HalfCheetah obs (ZERO Welford/RMSNorm!),
//     17..22 = proprioceptive efference copy a_{t-1} (exact odd irrep, FreezeAllState+ZeroZ==0),
//     23 = homogeneous coordinate 1.0
//   - Register file: S[4] (FP32 VGPR), V0 (FP32 VGPR) + V1..V3 (288 B/life coalesced L1/L2),
//     blank FULL FP32 M[2] (24x24 = 2,304 B/mat = 144 uint4s -> 256 WGs = 38.25 MiB < 64 MiB L3!)
//   - FP32 lazy m_scale[2]: eliminates 100% of autonomous keep_m & pure-damp L3 matrix sweeps!
//   - Exact 32-bit operand/output bitmask in ins[15] + heavy-tailed cauchy(r) = 1/(1+r^2) (zero expf!)
//   - 8 pure elementary B_24-equivariant opcodes (NO V_NORM/RMSNorm, NO U bloat):
//       1=S_BILIN (m0: a*b, m1: a/sqrt(b^2+c0^2), m2: a/sqrt(|b|+c0^2))
//       2=S_DAMP  (cauchy)
//       3=V_LIN
//       4=V_NL    (m0: x*(c0+c1*y^2)/(1+y^2) rational gate, m1: x/sqrt(x^2+y^2+c0^2) algebraic tanh)
//       5=V_DAMP  (cauchy)
//       6=V_DOT   (<x,y>/24)
//       7=M_READ  (coalesced 6-float4/row FP32 fused M and M^T, lazy m_scale)
//       8=M_WRITE (coalesced 6-float4/row FP32, cauchy gated decay, lazy m_scale)
// ============================================================================

#define H24_W 24
#define H24_NV 4
#define H24_NS 4
#define H24_K 2
#define H24_VIN 6
#define H24_SIN 7
#define H24_MAX_OPS 48
#define H24_OP_U32 16
#define H24_PROG_HDR_U32 30
#define H24_PROG_U32 (H24_PROG_HDR_U32 + H24_MAX_OPS * H24_OP_U32)

#define H24_VU4 6
#define H24_MU4 144 // 24x24 FP32 = 576 floats = 144 uint4s (6 uint4s/row = 2,304 B/mat!)
#define H24_VHI_BASE 0
#define H24_NONMAT_U4_PER_LIFE (3 * H24_VU4) // 18 uint4s = 288 B/life
#define H24_DIV_PENALTY -1.0e5f

__device__ __forceinline__ float h24_cauchy_damp_f32(float r) {
    float x = r * r;
    if (!is_finite_f32(x)) return 0.0f;
    return __fdividef(1.0f, 1.0f + x);
}

__device__ __forceinline__ float h24_safe_div_sqrt(float num, float den, float c) {
    if (!is_finite_f32(num) || !is_finite_f32(den)) {
        return __uint_as_float(0x7FC00000u);
    }
    float ad = fabsf(den), ac = fabsf(c);
    float m = fmaxf(ad, ac);
    if (__builtin_expect(m > 1.0e18f, 0)) {
        float s = __fdividef(1.0f, m);
        float ds = den * s, cs = c * s;
        return __fdividef(num * s, sqrtf(fmaf(ds, ds, cs * cs)));
    }
    return num * rsqrtf(fmaf(den, den, fmaf(c, c, HA_ALG_EPS)));
}

__device__ __forceinline__ float h24_safe_div_rsqrt_abs(float num, float den, float c) {
    if (!is_finite_f32(num) || !is_finite_f32(den)) {
        return __uint_as_float(0x7FC00000u);
    }
    float ad = fabsf(den);
    float c2 = fmaf(c, c, HA_ALG_EPS);
    if (__builtin_expect(ad > 1.0e30f, 0)) {
        return (num * 1.0e-16f) * rsqrtf(ad * 1.0e-32f + c2 * 1.0e-32f);
    }
    return num * rsqrtf(ad + c2);
}

__device__ __forceinline__ float h24_dot_s7(
    const float S[4], const uint32_t u[4], uint32_t mask, float rew_raw, float done_p
) {
    if (mask == 0u) return 0.0f;
    float acc = 0.0f;
    if (mask & 0x03u) {
        f16x2 h0 = unpack_f16x2(u[0]);
        if (mask & 0x01u) acc = fmaf((float)h0.x, S[0], acc);
        if (mask & 0x02u) acc = fmaf((float)h0.y, S[1], acc);
    }
    if (mask & 0x0Cu) {
        f16x2 h1 = unpack_f16x2(u[1]);
        if (mask & 0x04u) acc = fmaf((float)h1.x, S[2], acc);
        if (mask & 0x08u) acc = fmaf((float)h1.y, S[3], acc);
    }
    if (mask & 0x30u) {
        f16x2 h2 = unpack_f16x2(u[2]);
        if (mask & 0x10u) acc = fmaf((float)h2.x, rew_raw, acc);
        if (mask & 0x20u) acc = fmaf((float)h2.y, done_p, acc);
    }
    if (mask & 0x40u) {
        f16x2 h3 = unpack_f16x2(u[3]);
        acc += (float)h3.x;
    }
    return acc;
}

__device__ __forceinline__ void h24_lin_v6(
    const float RV0[24], const float RI[23], uint4* __restrict__ wp,
    uint32_t (*PL)[32], int lane, const uint32_t u[4], uint32_t mask, float out[24]
) {
    if (mask & 0x01u) {
        float c0 = (float)unpack_f16x2(u[0]).x;
        #pragma unroll
        for (int j = 0; j < 24; ++j) out[j] = c0 * RV0[j];
    } else {
        #pragma unroll
        for (int j = 0; j < 24; ++j) out[j] = 0.0f;
    }
    if (mask & 0x0Eu) {
        float c1 = (mask & 0x02u) ? (float)unpack_f16x2(u[0]).y : 0.0f;
        f16x2 h1 = (mask & 0x0Cu) ? unpack_f16x2(u[1]) : f16x2{(_Float16)0.0f, (_Float16)0.0f};
        float c_hi[3] = {c1, (mask & 0x04u) ? (float)h1.x : 0.0f, (mask & 0x08u) ? (float)h1.y : 0.0f};
        #pragma unroll
        for (int d = 1; d < 4; ++d) {
            if (mask & (1u << d)) {
                float cd = c_hi[d - 1];
                int vb = H24_VHI_BASE + (d - 1) * H24_VU4;
                #pragma unroll
                for (int b = 0; b < 6; ++b) {
                    uint4 v = wp[(vb + b) * 32];
                    out[b * 4 + 0] = fmaf(cd, __uint_as_float(v.x), out[b * 4 + 0]);
                    out[b * 4 + 1] = fmaf(cd, __uint_as_float(v.y), out[b * 4 + 1]);
                    out[b * 4 + 2] = fmaf(cd, __uint_as_float(v.z), out[b * 4 + 2]);
                    out[b * 4 + 3] = fmaf(cd, __uint_as_float(v.w), out[b * 4 + 3]);
                }
            }
        }
    }
    if (mask & 0x30u) {
        f16x2 h2 = unpack_f16x2(u[2]);
        if (mask & 0x10u) {
            float ci = (float)h2.x;
            #pragma unroll
            for (int j = 0; j < 23; ++j) out[j] = fmaf(ci, RI[j], out[j]);
            out[23] += ci;
        }
        if (mask & 0x20u) {
            float cz = (float)h2.y;
            #pragma unroll
            for (int j = 0; j < 24; ++j) out[j] = fmaf(cz, __uint_as_float(PL[24 + j][lane]), out[j]);
        }
    }
}

__device__ __forceinline__ void h24_lin_v6_to_lds(
    const float RV0[24], const float RI[23], uint4* __restrict__ wp,
    uint32_t (*PL)[32], int lane, const uint32_t u[4], uint32_t mask
) {
    float c0 = (mask & 0x01u) ? (float)unpack_f16x2(u[0]).x : 0.0f;
    float c1 = (mask & 0x02u) ? (float)unpack_f16x2(u[0]).y : 0.0f;
    f16x2 h1 = (mask & 0x0Cu) ? unpack_f16x2(u[1]) : f16x2{(_Float16)0.0f, (_Float16)0.0f};
    f16x2 h2 = (mask & 0x30u) ? unpack_f16x2(u[2]) : f16x2{(_Float16)0.0f, (_Float16)0.0f};
    float c_hi[3] = {c1, (mask & 0x04u) ? (float)h1.x : 0.0f, (mask & 0x08u) ? (float)h1.y : 0.0f};
    float ci = (mask & 0x10u) ? (float)h2.x : 0.0f;
    float cz = (mask & 0x20u) ? (float)h2.y : 0.0f;

    #pragma unroll
    for (int b = 0; b < 6; ++b) {
        int j0 = b * 4;
        float a0 = (mask & 0x01u) ? (c0 * RV0[j0 + 0]) : 0.0f;
        float a1 = (mask & 0x01u) ? (c0 * RV0[j0 + 1]) : 0.0f;
        float a2 = (mask & 0x01u) ? (c0 * RV0[j0 + 2]) : 0.0f;
        float a3 = (mask & 0x01u) ? (c0 * RV0[j0 + 3]) : 0.0f;
        #pragma unroll
        for (int d = 1; d < 4; ++d) {
            if (mask & (1u << d)) {
                float cd = c_hi[d - 1];
                uint4 v = wp[(H24_VHI_BASE + (d - 1) * H24_VU4 + b) * 32];
                a0 = fmaf(cd, __uint_as_float(v.x), a0);
                a1 = fmaf(cd, __uint_as_float(v.y), a1);
                a2 = fmaf(cd, __uint_as_float(v.z), a2);
                a3 = fmaf(cd, __uint_as_float(v.w), a3);
            }
        }
        if (mask & 0x10u) {
            if (j0 + 0 < 23) a0 = fmaf(ci, RI[j0 + 0], a0);
            if (j0 + 1 < 23) a1 = fmaf(ci, RI[j0 + 1], a1);
            if (j0 + 2 < 23) a2 = fmaf(ci, RI[j0 + 2], a2);
            if (j0 + 3 < 23) a3 = fmaf(ci, RI[j0 + 3], a3);
            if (b == 5) a3 += ci;
        }
        if (mask & 0x20u) {
            a0 = fmaf(cz, __uint_as_float(PL[24 + j0 + 0][lane]), a0);
            a1 = fmaf(cz, __uint_as_float(PL[24 + j0 + 1][lane]), a1);
            a2 = fmaf(cz, __uint_as_float(PL[24 + j0 + 2][lane]), a2);
            a3 = fmaf(cz, __uint_as_float(PL[24 + j0 + 3][lane]), a3);
        }
        PL[j0 + 0][lane] = __float_as_uint(a0);
        PL[j0 + 1][lane] = __float_as_uint(a1);
        PL[j0 + 2][lane] = __float_as_uint(a2);
        PL[j0 + 3][lane] = __float_as_uint(a3);
    }
}

__device__ __forceinline__ void h24_acc_v4(
    float RV0[24], uint4* __restrict__ wp, const float w[4], uint32_t w_mask, float scale, const float term[24], bool& ov
) {
    if (w_mask & 1u) {
        float w0 = w[0] * scale;
        if (!is_finite_f32(w0)) { ov = true; return; }
        if (w0 != 0.0f) {
            #pragma unroll
            for (int j = 0; j < 24; ++j) {
                float nv = fmaf(w0, term[j], RV0[j]);
                if (!is_finite_f32(nv)) ov = true;
                RV0[j] = nv;
            }
        }
    }
    if (w_mask & 0x0Eu) {
        #pragma unroll
        for (int d = 1; d < 4; ++d) {
            if (w_mask & (1u << d)) {
                float wd = w[d] * scale;
                if (!is_finite_f32(wd)) { ov = true; continue; }
                if (wd != 0.0f) {
                    int vb = H24_VHI_BASE + (d - 1) * H24_VU4;
                    #pragma unroll
                    for (int b = 0; b < 6; ++b) {
                        uint4 v = wp[(vb + b) * 32];
                        float v0 = fmaf(wd, term[b * 4 + 0], __uint_as_float(v.x));
                        float v1 = fmaf(wd, term[b * 4 + 1], __uint_as_float(v.y));
                        float v2 = fmaf(wd, term[b * 4 + 2], __uint_as_float(v.z));
                        float v3 = fmaf(wd, term[b * 4 + 3], __uint_as_float(v.w));
                        if (!is_finite_f32(v0) || !is_finite_f32(v1) || !is_finite_f32(v2) || !is_finite_f32(v3)) ov = true;
                        wp[(vb + b) * 32] = make_uint4(__float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), __float_as_uint(v3));
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ void h24_scale_v_one(
    float RV0[24], uint4* __restrict__ wp, int d, float dg
) {
    if (d == 0) {
        #pragma unroll
        for (int j = 0; j < 24; ++j) RV0[j] *= dg;
    } else {
        int vb = H24_VHI_BASE + (d - 1) * H24_VU4;
        #pragma unroll
        for (int b = 0; b < 6; ++b) {
            uint4 v = wp[(vb + b) * 32];
            wp[(vb + b) * 32] = make_uint4(
                __float_as_uint(__uint_as_float(v.x) * dg),
                __float_as_uint(__uint_as_float(v.y) * dg),
                __float_as_uint(__uint_as_float(v.z) * dg),
                __float_as_uint(__uint_as_float(v.w) * dg)
            );
        }
    }
}

__device__ __forceinline__ uint4* h24_mat_ptr(
    uint4* __restrict__ g_mem_mat, int slot, int mk, int lane
) {
    return g_mem_mat + ((size_t)slot * (size_t)H24_K + (size_t)mk) * (size_t)(H24_MU4 * 32) + (size_t)lane;
}

__device__ __forceinline__ void h24_flush_m_scale_f32(uint4* __restrict__ md, float& ms) {
    if (ms == 1.0f) return;
    float s = ms;
    #pragma nounroll
    for (int idx = 0; idx < H24_MU4; ++idx) {
        uint4 d = md[idx * 32];
        md[idx * 32] = make_uint4(
            __float_as_uint(__uint_as_float(d.x) * s),
            __float_as_uint(__uint_as_float(d.y) * s),
            __float_as_uint(__uint_as_float(d.z) * s),
            __float_as_uint(__uint_as_float(d.w) * s)
        );
    }
    ms = 1.0f;
}

__device__ __forceinline__ void h24_fill_step_z24(uint32_t (*PL)[32], int lane, uint64_t lseed, uint64_t step_idx) {
    uint64_t h = lseed ^ 0x5A5A1234ABCD9876ull ^ (step_idx * 0xD6E8FEB86659FD93ull);
    #pragma unroll
    for (int i = 0; i < 12; ++i) {
        h = splitmix64(h);
        float u1 = ((float)((uint32_t)(h >> 40)) + 0.5f) * (1.0f / 16777216.0f);
        float u2 = ((float)((uint32_t)((h >> 16) & 0xFFFFFFu)) + 0.5f) * (1.0f / 16777216.0f);
        float r = sqrtf(-2.0f * logf(fmaxf(u1, 1.0e-7f)));
        float th = 6.2831853071795864769f * u2;
        float s, c;
        __sincosf(th, &s, &c);
        PL[24 + 2 * i + 0][lane] = __float_as_uint(r * c);
        PL[24 + 2 * i + 1][lane] = __float_as_uint(r * s);
    }
}

__device__ __forceinline__ void h24_clear_vs(
    float RV0[24], uint4* __restrict__ wp, float S[4], bool uses_vhi
) {
    #pragma unroll
    for (int j = 0; j < 24; ++j) RV0[j] = 0.0f;
    S[0] = 0.0f; S[1] = 0.0f; S[2] = 0.0f; S[3] = 0.0f;
    if (uses_vhi) {
        #pragma nounroll
        for (int i = 0; i < 3 * H24_VU4; ++i) wp[(H24_VHI_BASE + i) * 32] = make_uint4(0u, 0u, 0u, 0u);
    }
}

__device__ __forceinline__ void h24_init_life(
    uint4* __restrict__ wp, uint4* __restrict__ g_mem_mat, int slot, int lane,
    float RV0[24], float S[4], float m_scale[2], int k_live, bool uses_vhi
) {
    h24_clear_vs(RV0, wp, S, uses_vhi);
    m_scale[0] = 1.0f;
    m_scale[1] = 1.0f;
    #pragma nounroll
    for (int k = 0; k < k_live; ++k) {
        uint4* mp = h24_mat_ptr(g_mem_mat, slot, k, lane);
        #pragma nounroll
        for (int idx = 0; idx < H24_MU4; ++idx) {
            mp[idx * 32] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// End-of-life off-diagonal effective rank (once per 8,000 steps; requires ||M_off||_F >= 0.5)
__device__ __attribute__((noinline)) float h24_offdiag_eff_rank_f32(
    const uint4* __restrict__ mp, float m_scale, uint32_t (*PL)[32], int lane
) {
    float s2 = m_scale * m_scale;
    float f2 = 0.0f;
    #pragma nounroll
    for (int r = 0; r < 24; ++r) {
        #pragma unroll
        for (int b = 0; b < 6; ++b) {
            uint4 u = mp[(r * 6 + b) * 32];
            int c = b * 4;
            float v0 = (c + 0 == r) ? 0.0f : __uint_as_float(u.x);
            float v1 = (c + 1 == r) ? 0.0f : __uint_as_float(u.y);
            float v2 = (c + 2 == r) ? 0.0f : __uint_as_float(u.z);
            float v3 = (c + 3 == r) ? 0.0f : __uint_as_float(u.w);
            f2 = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, f2))));
        }
    }
    if (!is_finite_f32(f2 * s2) || f2 * s2 < 0.25f) return 0.0f;

    float gram2 = 0.0f;
    #pragma nounroll
    for (int r = 0; r < 24; ++r) {
        #pragma unroll
        for (int b = 0; b < 6; ++b) {
            uint4 u = mp[(r * 6 + b) * 32];
            int c = b * 4;
            PL[c + 0][lane] = (c + 0 == r) ? 0u : u.x;
            PL[c + 1][lane] = (c + 1 == r) ? 0u : u.y;
            PL[c + 2][lane] = (c + 2 == r) ? 0u : u.z;
            PL[c + 3][lane] = (c + 3 == r) ? 0u : u.w;
        }
        #pragma nounroll
        for (int r2 = 0; r2 < 24; ++r2) {
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 6; ++b) {
                uint4 u = mp[(r2 * 6 + b) * 32];
                int c = b * 4;
                if (c + 0 != r2) dot = fmaf(__uint_as_float(u.x), __uint_as_float(PL[c + 0][lane]), dot);
                if (c + 1 != r2) dot = fmaf(__uint_as_float(u.y), __uint_as_float(PL[c + 1][lane]), dot);
                if (c + 2 != r2) dot = fmaf(__uint_as_float(u.z), __uint_as_float(PL[c + 2][lane]), dot);
                if (c + 3 != r2) dot = fmaf(__uint_as_float(u.w), __uint_as_float(PL[c + 3][lane]), dot);
            }
            gram2 = fmaf(dot, dot, gram2);
        }
    }
    if (!is_finite_f32(gram2) || gram2 <= 1.0e-12f) return 0.0f;
    return __fdividef(f2 * f2, gram2);
}

// End-of-life motor readout effective rank on the 6x17 action-from-obs block M[17..22, 0..17]
__device__ __attribute__((noinline)) float h24_motor_eff_rank_f32(
    const uint4* __restrict__ mp, float m_scale, uint32_t (*PL)[32], int lane
) {
    float s2 = m_scale * m_scale;
    float f2 = 0.0f;
    #pragma nounroll
    for (int ar = 0; ar < 6; ++ar) {
        int r = 17 + ar;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint4 u = mp[(r * 6 + b) * 32];
            float v0 = __uint_as_float(u.x), v1 = __uint_as_float(u.y);
            float v2 = __uint_as_float(u.z), v3 = __uint_as_float(u.w);
            f2 = fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3, f2))));
        }
        uint4 u4 = mp[(r * 6 + 4) * 32];
        float v16 = __uint_as_float(u4.x);
        f2 = fmaf(v16, v16, f2);
    }
    if (!is_finite_f32(f2 * s2) || f2 * s2 < 0.0625f) return 0.0f;

    float gram2 = 0.0f;
    #pragma nounroll
    for (int ar = 0; ar < 6; ++ar) {
        int r = 17 + ar;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint4 u = mp[(r * 6 + b) * 32];
            int c = b * 4;
            PL[c + 0][lane] = u.x; PL[c + 1][lane] = u.y;
            PL[c + 2][lane] = u.z; PL[c + 3][lane] = u.w;
        }
        PL[16][lane] = mp[(r * 6 + 4) * 32].x;
        #pragma nounroll
        for (int ar2 = 0; ar2 < 6; ++ar2) {
            int r2 = 17 + ar2;
            float dot = 0.0f;
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint4 u = mp[(r2 * 6 + b) * 32];
                int c = b * 4;
                dot = fmaf(__uint_as_float(u.x), __uint_as_float(PL[c + 0][lane]), dot);
                dot = fmaf(__uint_as_float(u.y), __uint_as_float(PL[c + 1][lane]), dot);
                dot = fmaf(__uint_as_float(u.z), __uint_as_float(PL[c + 2][lane]), dot);
                dot = fmaf(__uint_as_float(u.w), __uint_as_float(PL[c + 3][lane]), dot);
            }
            dot = fmaf(__uint_as_float(mp[(r2 * 6 + 4) * 32].x), __uint_as_float(PL[16][lane]), dot);
            gram2 = fmaf(dot, dot, gram2);
        }
    }
    if (!is_finite_f32(gram2) || gram2 <= 1.0e-12f) return 0.0f;
    return __fdividef(f2 * f2, gram2);
}

template<bool FAST_EVOLVE>
__device__ __forceinline__ void hc_ht24_run_wave(
    const uint32_t* __restrict__ g_prog,
    const int* __restrict__ g_nops,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint4* __restrict__ wp,
    uint4* __restrict__ g_mem_mat,
    float* __restrict__ out_ep_returns,
    float* __restrict__ out_life_ranks,
    uint32_t (*PL)[32],
    int slot, int global_wave, int lane,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters, int mode
) {
    const int lid = global_wave * 32 + lane;
    const bool active = (lid < B_lives);
    const int safe_lid = active ? lid : 0;

    const int org_id = FAST_EVOLVE ? ((global_wave * 32) / lives_per_org) : (safe_lid / lives_per_org);
    const uint32_t* __restrict__ prog_hdr = g_prog + (size_t)org_id * (size_t)H24_PROG_U32;
    const uint32_t* __restrict__ prog = prog_hdr + H24_PROG_HDR_U32;
    const int n_ops = g_nops[org_id];
    const uint32_t meta = prog_hdr[0];
    const int k_live = (int)(meta & 0xFu);
    const bool uses_z   = ((meta >> 4) & 1u) != 0u;
    const bool uses_vhi = FAST_EVOLVE ? (((meta >> 5) & 1u) != 0u) : true;

    const uint64_t lseed = life_seeds[safe_lid];
    const int base_reset = life_reset_stride[safe_lid];

    float RV0[24];
    float S[4];
    float m_scale[2];

    h24_init_life(wp, g_mem_mat, slot, lane, RV0, S, m_scale, k_live, uses_vhi);

    float prev_rew = 0.0f;
    bool diverged = false;

    for (int ep = 0; ep < episodes; ++ep) {
        if constexpr (!FAST_EVOLVE) {
            if (mode == 7 && ep > 0) {
                h24_init_life(wp, g_mem_mat, slot, lane, RV0, S, m_scale, k_live, uses_vhi);
                prev_rew = 0.0f;
                diverged = false;
            }
        }
        if (diverged) {
            if (active) out_ep_returns[(size_t)lid * (size_t)episodes + (size_t)ep] = H24_DIV_PENALTY;
            continue;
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
        float prev_act[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float ep_ret = 0.0f;

        for (int step = 0; step < ep_len; ++step) {
            if (diverged) break;

            float RI[23];
            if (zero_obs) {
                #pragma unroll
                for (int i = 0; i < 17; ++i) RI[i] = 0.0f;
            } else {
                RI[0]  = qp[1]; RI[1]  = qp[2]; RI[2]  = qp[3]; RI[3]  = qp[4];
                RI[4]  = qp[5]; RI[5]  = qp[6]; RI[6]  = qp[7]; RI[7]  = qp[8];
                RI[8]  = qv[0]; RI[9]  = qv[1]; RI[10] = qv[2]; RI[11] = qv[3];
                RI[12] = qv[4]; RI[13] = qv[5]; RI[14] = qv[6]; RI[15] = qv[7];
                RI[16] = qv[8];
            }
            #pragma unroll
            for (int k = 0; k < 6; ++k) RI[17 + k] = prev_act[k];

            const uint64_t step_idx = (!FAST_EVOLVE && mode == 7)
                ? (uint64_t)step
                : ((uint64_t)ep * (uint64_t)ep_len + (uint64_t)step);

            if (uses_z) {
                if (!FAST_EVOLVE && mode == 8) {
                    #pragma unroll
                    for (int j = 0; j < 24; ++j) PL[24 + j][lane] = 0u;
                } else {
                    h24_fill_step_z24(PL, lane, lseed, step_idx);
                }
            }

            const bool has_rew = (step > 0) || (ep > 0 && (FAST_EVOLVE || mode != 7));
            float rew_raw = 0.0f;
            if (has_rew) {
                rew_raw = FAST_EVOLVE ? prev_rew : ((mode == 4) ? 0.0f : ((mode == 5) ? -prev_rew : prev_rew));
            }
            const float done_p = (ep > 0 && step == 0) ? 1.0f : 0.0f;

            // Autonomous continuous-time relaxation (FP32 lazy m_scale -> ZERO L3 matrix sweeps!)
            {
                float kv0 = __uint_as_float(prog_hdr[17]);
                if (kv0 < 1.0f) {
                    #pragma unroll
                    for (int j = 0; j < 24; ++j) RV0[j] *= kv0;
                }
            }
            if (uses_vhi) {
                #pragma unroll
                for (int d = 1; d < 4; ++d) {
                    float kv = __uint_as_float(prog_hdr[17 + d]);
                    if (kv < 1.0f) h24_scale_v_one(RV0, wp, d, kv);
                }
            }
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                float ks = __uint_as_float(prog_hdr[21 + d]);
                if (ks < 1.0f) S[d] *= ks;
            }
            if (write_ram) {
                #pragma unroll
                for (int k = 0; k < 2; ++k) {
                    if (k < k_live) {
                        float km = __uint_as_float(prog_hdr[25 + k]);
                        if (km < 1.0f) {
                            m_scale[k] *= km;
                            if (m_scale[k] < 1.0e-12f) {
                                uint4* mp = h24_mat_ptr(g_mem_mat, slot, k, lane);
                                h24_flush_m_scale_f32(mp, m_scale[k]);
                            }
                        }
                    }
                }
            }

            bool step_ov = false;
            #pragma nounroll
            for (int pc = 0; pc < n_ops; ++pc) {
                if (step_ov) break;
                const uint32_t* ins = prog + pc * H24_OP_U32;
                uint32_t hdr = ins[0];
                int op    = (int)(hdr & 0xFu);
                if (op == 0) continue;
                int m     = (int)((hdr >> 4) & 0x3u);
                int mdst  = (int)((hdr >> 8) & 0x1u);
                int msrc0 = (int)((hdr >> 12) & 0x1u);
                uint32_t masks  = ins[15];
                uint32_t p_mask = masks & 0xFFu;
                uint32_t q_mask = (masks >> 8) & 0xFFu;
                uint32_t g_mask = (masks >> 16) & 0xFFu;
                uint32_t w_mask = (masks >> 24) & 0xFFu;

                const uint32_t* up = ins + 1;
                const uint32_t* uq = ins + 5;
                const uint32_t* ug = ins + 9;
                f16x2 hw0 = unpack_f16x2(ins[13]);
                f16x2 hw1 = unpack_f16x2(ins[14]);
                float w[4] = {(float)hw0.x, (float)hw0.y, (float)hw1.x, (float)hw1.y};
                float c0 = (float)unpack_f16x2(up[3]).y;
                float c1 = (float)unpack_f16x2(uq[3]).y;

                if (op == 1) { // OP_S_BILIN (m0: a*b, m1: a/sqrt(b^2+c0^2), m2: a/sqrt(|b|+c0^2))
                    if (w_mask == 0u || p_mask == 0u) continue;
                    float av = h24_dot_s7(S, up, p_mask, rew_raw, done_p);
                    float bv = h24_dot_s7(S, uq, q_mask, rew_raw, done_p);
                    float val;
                    if (m == 0) val = av * bv;
                    else if (m == 1) val = h24_safe_div_sqrt(av, bv, c0);
                    else val = h24_safe_div_rsqrt_abs(av, bv, c0);
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) if (w_mask & (1u << d)) {
                        float nv = fmaf(w[d], val, S[d]);
                        if (!is_finite_f32(nv)) step_ov = true;
                        S[d] = nv;
                    }
                } else if (op == 2) { // OP_S_DAMP (cauchy)
                    if (w_mask == 0u || g_mask == 0u) continue;
                    float gv = h24_dot_s7(S, ug, g_mask, rew_raw, done_p);
                    if (!is_finite_f32(gv)) step_ov = true;
                    else if (gv != 0.0f) {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) if (w_mask & (1u << d)) S[d] *= h24_cauchy_damp_f32(w[d] * gv);
                    }
                } else if (op == 3) { // OP_V_LIN
                    if (w_mask == 0u || g_mask == 0u || p_mask == 0u) continue;
                    float gv = h24_dot_s7(S, ug, g_mask, rew_raw, done_p);
                    if (!is_finite_f32(gv)) step_ov = true;
                    else if (gv != 0.0f) {
                        float x[24];
                        h24_lin_v6(RV0, RI, wp, PL, lane, up, p_mask, x);
                        h24_acc_v4(RV0, wp, w, w_mask, gv, x, step_ov);
                    }
                } else if (op == 4) { // OP_V_NL: m0 rational gate x*(c0+c1*y^2)/(1+y^2), m1 algebraic tanh x/sqrt(x^2+y^2+c0^2)
                    if (w_mask == 0u || p_mask == 0u) continue;
                    float x[24];
                    if (m == 0) {
                        if (q_mask != 0u) h24_lin_v6_to_lds(RV0, RI, wp, PL, lane, uq, q_mask);
                        h24_lin_v6(RV0, RI, wp, PL, lane, up, p_mask, x);
                        #pragma unroll
                        for (int j = 0; j < 24; ++j) {
                            float xj = x[j];
                            float yj = (q_mask != 0u) ? __uint_as_float(PL[j][lane]) : 0.0f;
                            if (!is_finite_f32(xj) || !is_finite_f32(yj)) {
                                step_ov = true; x[j] = 0.0f;
                            } else if (q_mask == 0u) {
                                float nv = xj * c0;
                                if (!is_finite_f32(nv)) step_ov = true;
                                x[j] = nv;
                            } else if (__builtin_expect(fabsf(yj) > 1.0e18f, 0)) {
                                float nv = xj * c1;
                                if (!is_finite_f32(nv)) step_ov = true;
                                x[j] = nv;
                            } else {
                                float y2 = yj * yj;
                                float nv = xj * __fdividef(fmaf(c1, y2, c0), 1.0f + y2);
                                if (!is_finite_f32(nv)) step_ov = true;
                                x[j] = nv;
                            }
                        }
                    } else {
                        float c0_sq = fmaf(c0, c0, HA_ALG_EPS);
                        if (q_mask != 0u) h24_lin_v6_to_lds(RV0, RI, wp, PL, lane, uq, q_mask);
                        h24_lin_v6(RV0, RI, wp, PL, lane, up, p_mask, x);
                        #pragma unroll
                        for (int j = 0; j < 24; ++j) {
                            float xj = x[j];
                            float yj = (q_mask != 0u) ? __uint_as_float(PL[j][lane]) : 0.0f;
                            if (!is_finite_f32(xj) || !is_finite_f32(yj)) {
                                step_ov = true; x[j] = 0.0f;
                            } else {
                                float mm = fmaxf(fabsf(xj), fmaxf(fabsf(yj), fabsf(c0)));
                                if (__builtin_expect(mm > 1.0e18f, 0)) {
                                    float s = __fdividef(1.0f, mm);
                                    float xs = xj * s, ys = yj * s, cs = c0 * s;
                                    x[j] = xs * rsqrtf(fmaf(xs, xs, fmaf(ys, ys, cs * cs)));
                                } else {
                                    x[j] = xj * rsqrtf(fmaf(xj, xj, fmaf(yj, yj, c0_sq)));
                                }
                            }
                        }
                    }
                    h24_acc_v4(RV0, wp, w, w_mask, 1.0f, x, step_ov);
                } else if (op == 5) { // OP_V_DAMP (cauchy)
                    if (w_mask == 0u || g_mask == 0u) continue;
                    float gv = h24_dot_s7(S, ug, g_mask, rew_raw, done_p);
                    if (!is_finite_f32(gv)) step_ov = true;
                    else if (gv != 0.0f) {
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) if (w_mask & (1u << d)) h24_scale_v_one(RV0, wp, d, h24_cauchy_damp_f32(w[d] * gv));
                    }
                } else if (op == 6) { // OP_V_DOT (<x,y>/24)
                    if (w_mask == 0u || p_mask == 0u || q_mask == 0u) continue;
                    h24_lin_v6_to_lds(RV0, RI, wp, PL, lane, uq, q_mask);
                    float x[24];
                    h24_lin_v6(RV0, RI, wp, PL, lane, up, p_mask, x);
                    float acc = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 24; ++j) acc = fmaf(x[j], __uint_as_float(PL[j][lane]), acc);
                    float val = acc * (1.0f / 24.0f);
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) if (w_mask & (1u << d)) {
                        float nv = fmaf(w[d], val, S[d]);
                        if (!is_finite_f32(nv)) step_ov = true;
                        S[d] = nv;
                    }
                } else if (op == 7) { // OP_M_READ (coalesced 6-float4/row FP32, lazy m_scale!)
                    if (w_mask == 0u || p_mask == 0u || (q_mask & 3u) == 0u) continue;
                    f16x2 q01 = unpack_f16x2(uq[0]);
                    float ms_s = m_scale[msrc0];
                    float wf = (float)q01.x * ms_s;
                    float wt = (float)q01.y * ms_s;
                    if (wf != 0.0f || wt != 0.0f) {
                        const uint4* mk = h24_mat_ptr(g_mem_mat, slot, msrc0, lane);
                        h24_lin_v6_to_lds(RV0, RI, wp, PL, lane, up, p_mask);
                        float out[24];
                        #pragma unroll
                        for (int j = 0; j < 24; ++j) out[j] = 0.0f;
                        #pragma nounroll
                        for (int r = 0; r < 24; ++r) {
                            int rb = r * 6;
                            float dr = 0.0f;
                            float xr = (wt != 0.0f) ? (wt * __uint_as_float(PL[r][lane])) : 0.0f;
                            #pragma unroll
                            for (int b = 0; b < 6; ++b) {
                                uint4 u = mk[(rb + b) * 32];
                                float m0 = __uint_as_float(u.x), m1 = __uint_as_float(u.y);
                                float m2 = __uint_as_float(u.z), m3 = __uint_as_float(u.w);
                                int c = b * 4;
                                if (wf != 0.0f) {
                                    dr = fmaf(m0, __uint_as_float(PL[c + 0][lane]), dr);
                                    dr = fmaf(m1, __uint_as_float(PL[c + 1][lane]), dr);
                                    dr = fmaf(m2, __uint_as_float(PL[c + 2][lane]), dr);
                                    dr = fmaf(m3, __uint_as_float(PL[c + 3][lane]), dr);
                                }
                                if (wt != 0.0f) {
                                    out[c + 0] = fmaf(xr, m0, out[c + 0]);
                                    out[c + 1] = fmaf(xr, m1, out[c + 1]);
                                    out[c + 2] = fmaf(xr, m2, out[c + 2]);
                                    out[c + 3] = fmaf(xr, m3, out[c + 3]);
                                }
                            }
                            if (wf != 0.0f) out[r] = fmaf(wf, dr, out[r]);
                        }
                        h24_acc_v4(RV0, wp, w, w_mask, 1.0f, out, step_ov);
                    }
                } else if (op == 8) { // OP_M_WRITE (coalesced 6-float4/row FP32, cauchy gated decay, lazy m_scale!)
                    if (write_ram) {
                        float gv = h24_dot_s7(S, ug, g_mask, rew_raw, done_p);
                        if (!is_finite_f32(gv)) {
                            step_ov = true;
                        } else {
                            bool do_out_p = ((w_mask & 1u) != 0u) && (p_mask != 0u) && (q_mask != 0u) && (gv != 0.0f);
                            bool do_mix_p = ((w_mask & 2u) != 0u) && (gv != 0.0f);
                            float sc_out = do_out_p ? (w[0] * gv) : 0.0f;
                            float sc_mix = do_mix_p ? (w[1] * gv) : 0.0f;
                            float darg = fmaf(w[3], gv, w[2]);
                            if (!is_finite_f32(sc_out) || !is_finite_f32(sc_mix) || !is_finite_f32(darg)) {
                                step_ov = true;
                            } else {
                                float dg = (darg != 0.0f) ? h24_cauchy_damp_f32(darg) : 1.0f;
                                if (sc_out == 0.0f && sc_mix == 0.0f) {
                                    if (dg < 1.0f) {
                                        m_scale[mdst] *= dg;
                                        if (m_scale[mdst] < 1.0e-12f) {
                                            uint4* md = h24_mat_ptr(g_mem_mat, slot, mdst, lane);
                                            h24_flush_m_scale_f32(md, m_scale[mdst]);
                                        }
                                    }
                                } else {
                                    float dg_eff = dg * m_scale[mdst];
                                    float sc_mix_eff = sc_mix * m_scale[msrc0];
                                    uint4* md = h24_mat_ptr(g_mem_mat, slot, mdst, lane);
                                    const uint4* ms = (sc_mix_eff != 0.0f) ? h24_mat_ptr(g_mem_mat, slot, msrc0, lane) : md;
                                    float y[24];
                                    if (sc_out != 0.0f) {
                                        h24_lin_v6_to_lds(RV0, RI, wp, PL, lane, up, p_mask);
                                        h24_lin_v6(RV0, RI, wp, PL, lane, uq, q_mask, y);
                                    }
                                    #pragma nounroll
                                    for (int r = 0; r < 24; ++r) {
                                        float sr = (sc_out != 0.0f) ? (sc_out * __uint_as_float(PL[r][lane])) : 0.0f;
                                        int rb = r * 6;
                                        #pragma unroll
                                        for (int b = 0; b < 6; ++b) {
                                            uint4 d = md[(rb + b) * 32];
                                            float v0 = dg_eff * __uint_as_float(d.x);
                                            float v1 = dg_eff * __uint_as_float(d.y);
                                            float v2 = dg_eff * __uint_as_float(d.z);
                                            float v3 = dg_eff * __uint_as_float(d.w);
                                            if (sc_mix_eff != 0.0f) {
                                                uint4 s = (msrc0 == mdst) ? d : ms[(rb + b) * 32];
                                                v0 = fmaf(sc_mix_eff, __uint_as_float(s.x), v0);
                                                v1 = fmaf(sc_mix_eff, __uint_as_float(s.y), v1);
                                                v2 = fmaf(sc_mix_eff, __uint_as_float(s.z), v2);
                                                v3 = fmaf(sc_mix_eff, __uint_as_float(s.w), v3);
                                            }
                                            if (sr != 0.0f) {
                                                int c = b * 4;
                                                v0 = fmaf(sr, y[c + 0], v0);
                                                v1 = fmaf(sr, y[c + 1], v1);
                                                v2 = fmaf(sr, y[c + 2], v2);
                                                v3 = fmaf(sr, y[c + 3], v3);
                                            }
                                            if (!is_finite_f32(v0) || !is_finite_f32(v1) || !is_finite_f32(v2) || !is_finite_f32(v3)) {
                                                step_ov = true;
                                            }
                                            md[(rb + b) * 32] = make_uint4(
                                                __float_as_uint(v0), __float_as_uint(v1),
                                                __float_as_uint(v2), __float_as_uint(v3)
                                            );
                                        }
                                    }
                                    m_scale[mdst] = 1.0f;
                                }
                            }
                        }
                    }
                }
            }

            float raw0 = RV0[17], raw1 = RV0[18], raw2 = RV0[19];
            float raw3 = RV0[20], raw4 = RV0[21], raw5 = RV0[22];
            if (step_ov || !is_finite_f32(S[0]) || !is_finite_f32(S[1]) || !is_finite_f32(S[2]) || !is_finite_f32(S[3])
                || !is_finite_f32(raw0) || !is_finite_f32(raw1) || !is_finite_f32(raw2)
                || !is_finite_f32(raw3) || !is_finite_f32(raw4) || !is_finite_f32(raw5)) {
                diverged = true;
                ep_ret = H24_DIV_PENALTY;
                break;
            }
            float act[6] = {
                clampf(raw0, -1.0f, 1.0f), clampf(raw1, -1.0f, 1.0f), clampf(raw2, -1.0f, 1.0f),
                clampf(raw3, -1.0f, 1.0f), clampf(raw4, -1.0f, 1.0f), clampf(raw5, -1.0f, 1.0f)
            };
            #pragma unroll
            for (int k = 0; k < 6; ++k) prev_act[k] = act[k];
            if (clear_vs) {
                h24_clear_vs(RV0, wp, S, uses_vhi);
            }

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
                ep_ret = H24_DIV_PENALTY;
                break;
            }
            ep_ret += rew;
            prev_rew = rew;
        }
        if (active) {
            out_ep_returns[(size_t)lid * (size_t)episodes + (size_t)ep] = diverged ? H24_DIV_PENALTY : ep_ret;
        }
    }

    float rk_off = 0.0f;
    float rk_mot = 0.0f;
    if (!diverged && k_live > 0) {
        const uint4* m0 = h24_mat_ptr(g_mem_mat, slot, 0, lane);
        rk_off = h24_offdiag_eff_rank_f32(m0, m_scale[0], PL, lane);
        rk_mot = h24_motor_eff_rank_f32(m0, m_scale[0], PL, lane);
        if (k_live > 1) {
            const uint4* m1 = h24_mat_ptr(g_mem_mat, slot, 1, lane);
            rk_off = fmaxf(rk_off, h24_offdiag_eff_rank_f32(m1, m_scale[1], PL, lane));
            rk_mot = fmaxf(rk_mot, h24_motor_eff_rank_f32(m1, m_scale[1], PL, lane));
        }
    }
    if (active) {
        out_life_ranks[(size_t)lid * 2u + 0u] = rk_off;
        out_life_ranks[(size_t)lid * 2u + 1u] = rk_mot;
    }
}

extern "C" __global__ __launch_bounds__(32, 4) void hc_ht24_evolve_kernel(
    const uint32_t* __restrict__ g_prog,
    const int* __restrict__ g_nops,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint4* __restrict__ g_mem_nonmat,
    uint4* __restrict__ g_mem_mat,
    float* __restrict__ out_ep_returns,
    float* __restrict__ out_life_ranks,
    const int* __restrict__ g_wave_order,
    int* __restrict__ g_work_idx,
    int total_waves,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters
) {
    __shared__ uint32_t PL[53][32];
    __shared__ int s_qidx;
    const int lane = threadIdx.x;
    const int slot = blockIdx.x;
    uint4* __restrict__ wp = g_mem_nonmat + (size_t)slot * (size_t)(H24_NONMAT_U4_PER_LIFE * 32) + lane;

    while (true) {
        if (lane == 0) s_qidx = atomicAdd(g_work_idx, 1);
        __syncthreads();
        int qidx = s_qidx;
        if (qidx >= total_waves) break;
        int global_wave = g_wave_order[qidx];
        hc_ht24_run_wave<true>(
            g_prog, g_nops, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
            wp, g_mem_mat, out_ep_returns, out_life_ranks, PL,
            slot, global_wave, lane, B_lives, lives_per_org, episodes, ep_len, pgs_iters, 0
        );
    }
}

extern "C" __global__ __launch_bounds__(32, 4) void hc_ht24_ablation_kernel(
    const uint32_t* __restrict__ g_prog,
    const int* __restrict__ g_nops,
    const uint64_t* __restrict__ life_seeds,
    const float* __restrict__ reset_qpos,
    const float* __restrict__ reset_qvel,
    const int* __restrict__ life_reset_stride,
    uint4* __restrict__ g_mem_nonmat,
    uint4* __restrict__ g_mem_mat,
    float* __restrict__ out_ep_returns,
    float* __restrict__ out_life_ranks,
    int chunk_wave_offset,
    int B_lives, int lives_per_org, int episodes, int ep_len, int pgs_iters, int ablation_mode
) {
    __shared__ uint32_t PL[53][32];
    const int lane = threadIdx.x;
    const int slot = blockIdx.x;
    const int global_wave = chunk_wave_offset + slot;
    uint4* __restrict__ wp = g_mem_nonmat + (size_t)slot * (size_t)(H24_NONMAT_U4_PER_LIFE * 32) + lane;
    hc_ht24_run_wave<false>(
        g_prog, g_nops, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
        wp, g_mem_mat, out_ep_returns, out_life_ranks, PL,
        slot, global_wave, lane, B_lives, lives_per_org, episodes, ep_len, pgs_iters, ablation_mode
    );
}
