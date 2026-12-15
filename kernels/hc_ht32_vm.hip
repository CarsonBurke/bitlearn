// ============================================================================
// HyperTensor-32 (`v19`) Dense-Port B_32 Register Machine + Native RDNA 4 WMMA
//   - Register file: S[4] (7 in), odd V[4] (6 in), even U[2] (3 in), blank FP16+SR M[3] (32x32)
//   - 64-Byte (16 x u32) exact GPU cache-line instructions with full-port linear combinations
//   - Heritable autonomous continuous-time relaxation `keep = exp(-r^2)` on all 13 registers
//   - Native RDNA 4 FP16 WMMA (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12`) for M_MUL
//     and end-of-life off-diagonal effective rank `||M_off||_F^4 / ||M_off^T M_off||_F^2`
//   - Nonmat footprint: 49 uint4s = 784 B/life (2.0x leaner than v18!)
// ============================================================================

#define HT_W 32
#define HT_NV 4
#define HT_NU 2
#define HT_NS 4
#define HT_K 3
#define HT_VIN 6
#define HT_UIN 3
#define HT_SIN 7
#define HT_MAX_OPS 64
#define HT_OP_U32 16
#define HT_PROG_HDR_U32 30
#define HT_PROG_U32 (HT_PROG_HDR_U32 + HT_MAX_OPS * HT_OP_U32)

#define HT_VU4 8
#define HT_MU4 128
#define HT_WELFORD_BASE 0
#define HT_VHI_BASE 9
#define HT_U_BASE 33
#define HT_NONMAT_U4_PER_LIFE 49

#define HT_RMS_COUNT_INIT 1e-4f
#define HT_RMS_EPS 1e-8f
#define HT_DIV_PENALTY -1.0e5f

__device__ __forceinline__ float ht_welford_obs_elem(
    float x, float& mean, float& var, float n_prev, float inv_n
) {
    float delta = x - mean;
    float m_new = fmaf(delta, inv_n, mean);
    float delta2 = x - m_new;
    float v_new = fmaxf(fmaf(var, n_prev, delta * delta2) * inv_n, 0.0f);
    mean = m_new;
    var = v_new;
    return (x - m_new) * rsqrtf(v_new + HT_RMS_EPS);
}

__device__ __forceinline__ void ht_welford_obs_pair(
    uint4* __restrict__ wp_slot, float x0, float x1, float n_prev, float inv_n,
    float& out0, float& out1
) {
    uint4 u = *wp_slot;
    float m0 = __uint_as_float(u.x), v0 = __uint_as_float(u.y);
    float m1 = __uint_as_float(u.z), v1 = __uint_as_float(u.w);
    out0 = ht_welford_obs_elem(x0, m0, v0, n_prev, inv_n);
    out1 = ht_welford_obs_elem(x1, m1, v1, n_prev, inv_n);
    *wp_slot = make_uint4(__float_as_uint(m0), __float_as_uint(v0), __float_as_uint(m1), __float_as_uint(v1));
}

__device__ __forceinline__ float ht_dot_s7(
    const float S[4], const uint32_t u[4], float rew_raw, float done_p
) {
    f16x2 h0 = unpack_f16x2(u[0]);
    f16x2 h1 = unpack_f16x2(u[1]);
    f16x2 h2 = unpack_f16x2(u[2]);
    f16x2 h3 = unpack_f16x2(u[3]);
    float acc = 0.0f;
    float c0 = (float)h0.x; if (c0 != 0.0f) acc = fmaf(c0, S[0], acc);
    float c1 = (float)h0.y; if (c1 != 0.0f) acc = fmaf(c1, S[1], acc);
    float c2 = (float)h1.x; if (c2 != 0.0f) acc = fmaf(c2, S[2], acc);
    float c3 = (float)h1.y; if (c3 != 0.0f) acc = fmaf(c3, S[3], acc);
    float c4 = (float)h2.x; if (c4 != 0.0f) acc = fmaf(c4, rew_raw, acc);
    float c5 = (float)h2.y; if (c5 != 0.0f) acc = fmaf(c5, done_p, acc);
    float c6 = (float)h3.x; if (c6 != 0.0f) acc += c6;
    return acc;
}

__device__ __forceinline__ void ht_lin_v6(
    const float RV0[32], const float RI[23], uint4* __restrict__ wp,
    uint32_t (*PL)[32], int lane, const uint32_t u[4], float out[32]
) {
    f16x2 h0 = unpack_f16x2(u[0]);
    f16x2 h1 = unpack_f16x2(u[1]);
    f16x2 h2 = unpack_f16x2(u[2]);
    float c0 = (float)h0.x, c1 = (float)h0.y;
    float c2 = (float)h1.x, c3 = (float)h1.y;
    float c4 = (float)h2.x, c5 = (float)h2.y;

    #pragma unroll
    for (int j = 0; j < 32; ++j) out[j] = (c0 != 0.0f) ? (c0 * RV0[j]) : 0.0f;
    if (c1 != 0.0f) {
        int vb = HT_VHI_BASE + 0 * HT_VU4;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint4 v = wp[(vb + b) * 32];
            out[b * 4 + 0] = fmaf(c1, __uint_as_float(v.x), out[b * 4 + 0]);
            out[b * 4 + 1] = fmaf(c1, __uint_as_float(v.y), out[b * 4 + 1]);
            out[b * 4 + 2] = fmaf(c1, __uint_as_float(v.z), out[b * 4 + 2]);
            out[b * 4 + 3] = fmaf(c1, __uint_as_float(v.w), out[b * 4 + 3]);
        }
    }
    if (c2 != 0.0f) {
        int vb = HT_VHI_BASE + 1 * HT_VU4;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint4 v = wp[(vb + b) * 32];
            out[b * 4 + 0] = fmaf(c2, __uint_as_float(v.x), out[b * 4 + 0]);
            out[b * 4 + 1] = fmaf(c2, __uint_as_float(v.y), out[b * 4 + 1]);
            out[b * 4 + 2] = fmaf(c2, __uint_as_float(v.z), out[b * 4 + 2]);
            out[b * 4 + 3] = fmaf(c2, __uint_as_float(v.w), out[b * 4 + 3]);
        }
    }
    if (c3 != 0.0f) {
        int vb = HT_VHI_BASE + 2 * HT_VU4;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint4 v = wp[(vb + b) * 32];
            out[b * 4 + 0] = fmaf(c3, __uint_as_float(v.x), out[b * 4 + 0]);
            out[b * 4 + 1] = fmaf(c3, __uint_as_float(v.y), out[b * 4 + 1]);
            out[b * 4 + 2] = fmaf(c3, __uint_as_float(v.z), out[b * 4 + 2]);
            out[b * 4 + 3] = fmaf(c3, __uint_as_float(v.w), out[b * 4 + 3]);
        }
    }
    if (c4 != 0.0f) {
        #pragma unroll
        for (int j = 0; j < 23; ++j) out[j] = fmaf(c4, RI[j], out[j]);
        out[23] += c4;
    }
    if (c5 != 0.0f) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) out[j] = fmaf(c5, __uint_as_float(PL[21 + j][lane]), out[j]);
    }
}

__device__ __forceinline__ void ht_lin_u3(
    uint4* __restrict__ wp, const uint32_t u[4], float out[32]
) {
    f16x2 h0 = unpack_f16x2(u[0]);
    f16x2 h1 = unpack_f16x2(u[1]);
    float c0 = (float)h0.x, c1 = (float)h0.y, c2 = (float)h1.x;
    #pragma unroll
    for (int j = 0; j < 32; ++j) out[j] = c2;
    if (c0 != 0.0f) {
        int ub = HT_U_BASE + 0 * HT_VU4;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint4 v = wp[(ub + b) * 32];
            out[b * 4 + 0] = fmaf(c0, __uint_as_float(v.x), out[b * 4 + 0]);
            out[b * 4 + 1] = fmaf(c0, __uint_as_float(v.y), out[b * 4 + 1]);
            out[b * 4 + 2] = fmaf(c0, __uint_as_float(v.z), out[b * 4 + 2]);
            out[b * 4 + 3] = fmaf(c0, __uint_as_float(v.w), out[b * 4 + 3]);
        }
    }
    if (c1 != 0.0f) {
        int ub = HT_U_BASE + 1 * HT_VU4;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            uint4 v = wp[(ub + b) * 32];
            out[b * 4 + 0] = fmaf(c1, __uint_as_float(v.x), out[b * 4 + 0]);
            out[b * 4 + 1] = fmaf(c1, __uint_as_float(v.y), out[b * 4 + 1]);
            out[b * 4 + 2] = fmaf(c1, __uint_as_float(v.z), out[b * 4 + 2]);
            out[b * 4 + 3] = fmaf(c1, __uint_as_float(v.w), out[b * 4 + 3]);
        }
    }
}

__device__ __forceinline__ _Float16 ht_sr_f16_checked(float x, uint32_t r13, bool& ov) {
    if (!is_finite_f32(x) || fabsf(x) >= HA_F16_MAX) {
        ov = true;
        return (_Float16)0.0f;
    }
    return sr_f32_to_f16(x, r13);
}

__device__ __forceinline__ uint32_t ht_sr_pack_f16x2_checked(float a, float b, uint32_t r13, bool& ov) {
    f16x2 h;
    h.x = ht_sr_f16_checked(a, r13, ov);
    h.y = ht_sr_f16_checked(b, r13, ov);
    return f16x2_to_u32(h);
}

__device__ __forceinline__ void ht_acc_v4(
    float RV0[32], uint4* __restrict__ wp, const float w[4], float scale, const float term[32], bool& ov
) {
    float w0 = w[0] * scale;
    if (!is_finite_f32(w0)) { ov = true; return; }
    if (w0 != 0.0f) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            float nv = fmaf(w0, term[j], RV0[j]);
            if (!is_finite_f32(nv)) ov = true;
            RV0[j] = nv;
        }
    }
    #pragma unroll
    for (int d = 1; d < 4; ++d) {
        float wd = w[d] * scale;
        if (!is_finite_f32(wd)) { ov = true; continue; }
        if (wd != 0.0f) {
            int vb = HT_VHI_BASE + (d - 1) * HT_VU4;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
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

__device__ __forceinline__ void ht_scale_v_one(
    float RV0[32], uint4* __restrict__ wp, int d, float dg
) {
    if (d == 0) {
        #pragma unroll
        for (int j = 0; j < 32; ++j) RV0[j] *= dg;
    } else {
        int vb = HT_VHI_BASE + (d - 1) * HT_VU4;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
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

__device__ __forceinline__ void ht_acc_u2(
    uint4* __restrict__ wp, const float w[2], const float term[32], bool& ov
) {
    #pragma unroll
    for (int d = 0; d < 2; ++d) {
        float wd = w[d];
        if (wd != 0.0f) {
            int ub = HT_U_BASE + d * HT_VU4;
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                uint4 u = wp[(ub + b) * 32];
                float u0 = fmaf(wd, term[b * 4 + 0], __uint_as_float(u.x));
                float u1 = fmaf(wd, term[b * 4 + 1], __uint_as_float(u.y));
                float u2 = fmaf(wd, term[b * 4 + 2], __uint_as_float(u.z));
                float u3 = fmaf(wd, term[b * 4 + 3], __uint_as_float(u.w));
                if (!is_finite_f32(u0) || !is_finite_f32(u1) || !is_finite_f32(u2) || !is_finite_f32(u3)) ov = true;
                wp[(ub + b) * 32] = make_uint4(__float_as_uint(u0), __float_as_uint(u1), __float_as_uint(u2), __float_as_uint(u3));
            }
        }
    }
}

__device__ __forceinline__ void ht_scale_u_one(
    uint4* __restrict__ wp, int d, float dg
) {
    int ub = HT_U_BASE + d * HT_VU4;
    #pragma unroll
    for (int b = 0; b < 8; ++b) {
        uint4 u = wp[(ub + b) * 32];
        wp[(ub + b) * 32] = make_uint4(
            __float_as_uint(__uint_as_float(u.x) * dg),
            __float_as_uint(__uint_as_float(u.y) * dg),
            __float_as_uint(__uint_as_float(u.z) * dg),
            __float_as_uint(__uint_as_float(u.w) * dg)
        );
    }
}

__device__ __forceinline__ uint4* ht_mat_ptr(uint4* __restrict__ g_mem_mat, int slot, int mk, int life_lane) {
    // Coalesced wave32 lane-innermost layout: adjacent lanes are stride-1 uint4 (16B) apart,
    // giving 100% coalesced 512B wave32 transactions on M_READ / M_OUT / keep_m / M_DIAG.
    // Element `idx` in 0..HT_MU4 is accessed at `ptr[idx * 32]`.
    return g_mem_mat + ((size_t)slot * (size_t)HT_K + (size_t)mk) * (size_t)(HT_MU4 * 32) + (size_t)life_lane;
}

__device__ __forceinline__ float ht_dot_u4_f32(uint4 u, const float* x) {
    f16x2 h0 = unpack_f16x2(u.x), h1 = unpack_f16x2(u.y), h2 = unpack_f16x2(u.z), h3 = unpack_f16x2(u.w);
    float a = (float)h0.x * x[0];
    a = fmaf((float)h0.y, x[1], a);
    a = fmaf((float)h1.x, x[2], a);
    a = fmaf((float)h1.y, x[3], a);
    a = fmaf((float)h2.x, x[4], a);
    a = fmaf((float)h2.y, x[5], a);
    a = fmaf((float)h3.x, x[6], a);
    a = fmaf((float)h3.y, x[7], a);
    return a;
}

__device__ __forceinline__ void ht_axpy_u4_f32(uint4 u, float xr, float* out) {
    f16x2 h0 = unpack_f16x2(u.x), h1 = unpack_f16x2(u.y), h2 = unpack_f16x2(u.z), h3 = unpack_f16x2(u.w);
    out[0] = fmaf(xr, (float)h0.x, out[0]);
    out[1] = fmaf(xr, (float)h0.y, out[1]);
    out[2] = fmaf(xr, (float)h1.x, out[2]);
    out[3] = fmaf(xr, (float)h1.y, out[3]);
    out[4] = fmaf(xr, (float)h2.x, out[4]);
    out[5] = fmaf(xr, (float)h2.y, out[5]);
    out[6] = fmaf(xr, (float)h3.x, out[6]);
    out[7] = fmaf(xr, (float)h3.y, out[7]);
}

__device__ __forceinline__ uint32_t ht_sr_r13(uint64_t lseed, uint64_t step_idx, uint32_t orig_pc) {
    uint64_t h = splitmix64(
        lseed ^ 0x9E3779B97F4A7C15ull
        ^ (step_idx * 0xBF58476D1CE4E5B9ull)
        ^ ((uint64_t)orig_pc * 0x94D049BB133111EBull)
    );
    return (uint32_t)(h & 0x1FFFull);
}

__device__ __forceinline__ void ht_fill_step_z32(uint32_t (*PL)[32], int lane, uint64_t lseed, uint64_t step_idx) {
    uint64_t h = lseed ^ 0x5A5A1234ABCD9876ull ^ (step_idx * 0xD6E8FEB86659FD93ull);
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        h = splitmix64(h);
        float u1 = ((float)((uint32_t)(h >> 40)) + 0.5f) * (1.0f / 16777216.0f);
        float u2 = ((float)((uint32_t)((h >> 16) & 0xFFFFFFu)) + 0.5f) * (1.0f / 16777216.0f);
        float r = sqrtf(-2.0f * logf(fmaxf(u1, 1.0e-7f)));
        float th = 6.2831853071795864769f * u2;
        float s, c;
        __sincosf(th, &s, &c);
        PL[21 + 2 * i + 0][lane] = __float_as_uint(r * c);
        PL[21 + 2 * i + 1][lane] = __float_as_uint(r * s);
    }
}

__device__ __forceinline__ half8 ht_u4_to_half8(uint4 u) {
    f16x2 h0 = unpack_f16x2(u.x), h1 = unpack_f16x2(u.y), h2 = unpack_f16x2(u.z), h3 = unpack_f16x2(u.w);
    half8 out;
    out[0] = h0.x; out[1] = h0.y; out[2] = h1.x; out[3] = h1.y;
    out[4] = h2.x; out[5] = h2.y; out[6] = h3.x; out[7] = h3.y;
    return out;
}

__device__ __forceinline__ void ht_load_mat_to_lds(const uint4* __restrict__ m, uint32_t (*PL)[32], int lane) {
    uint32_t* dst = &PL[0][0];
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        uint4 u = m[(lane * 4 + blk) * 32];
        int base = lane * 16 + blk * 4;
        dst[base + 0] = u.x; dst[base + 1] = u.y; dst[base + 2] = u.z; dst[base + 3] = u.w;
    }
}

__device__ __forceinline__ void ht_store_lds_to_mat(uint4* __restrict__ m, uint32_t (*PL)[32], int lane) {
    const uint32_t* src = &PL[0][0];
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int base = lane * 16 + blk * 4;
        m[(lane * 4 + blk) * 32] = make_uint4(src[base + 0], src[base + 1], src[base + 2], src[base + 3]);
    }
}

__device__ __forceinline__ bool ht_wave_transpose_add_life(
    uint4* __restrict__ md, const uint4* __restrict__ ms,
    float sc, uint32_t r13, uint32_t (*PL)[32], int lane
) {
    _Float16 (*SM)[32] = reinterpret_cast<_Float16 (*)[32]>(&PL[0][0]);
    ht_load_mat_to_lds(ms, PL, lane);
    __syncthreads();
    bool local_ov = false;
    uint4 out[4];
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        uint4 d = md[(lane * 4 + blk) * 32];
        int c0 = blk * 8;
        f16x2 d0 = unpack_f16x2(d.x), d1 = unpack_f16x2(d.y), d2 = unpack_f16x2(d.z), d3 = unpack_f16x2(d.w);
        out[blk].x = ht_sr_pack_f16x2_checked(fmaf(sc, (float)SM[c0 + 0][lane], (float)d0.x), fmaf(sc, (float)SM[c0 + 1][lane], (float)d0.y), r13, local_ov);
        out[blk].y = ht_sr_pack_f16x2_checked(fmaf(sc, (float)SM[c0 + 2][lane], (float)d1.x), fmaf(sc, (float)SM[c0 + 3][lane], (float)d1.y), r13, local_ov);
        out[blk].z = ht_sr_pack_f16x2_checked(fmaf(sc, (float)SM[c0 + 4][lane], (float)d2.x), fmaf(sc, (float)SM[c0 + 5][lane], (float)d2.y), r13, local_ov);
        out[blk].w = ht_sr_pack_f16x2_checked(fmaf(sc, (float)SM[c0 + 6][lane], (float)d3.x), fmaf(sc, (float)SM[c0 + 7][lane], (float)d3.y), r13, local_ov);
    }
    __syncthreads();
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) md[(lane * 4 + blk) * 32] = out[blk];
    return (__ballot(local_ov) != 0u);
}

__device__ __forceinline__ bool ht_wmma_mul_add_life(
    uint4* __restrict__ md, const uint4* __restrict__ ma, const uint4* __restrict__ mb,
    float sc, bool ta, bool tb, uint32_t r13, uint32_t (*PL)[32], int lane
) {
    _Float16 (*SM)[32] = reinterpret_cast<_Float16 (*)[32]>(&PL[0][0]);
    const int l16 = lane & 15;
    const int h = lane >> 4;
    half8 a00, a01, a10, a11, b00, b01, b10, b11;

    if (!ta) {
        a00 = ht_u4_to_half8(ma[((l16)      * 4 + h) * 32]);
        a01 = ht_u4_to_half8(ma[((l16)      * 4 + 2 + h) * 32]);
        a10 = ht_u4_to_half8(ma[((16 + l16) * 4 + h) * 32]);
        a11 = ht_u4_to_half8(ma[((16 + l16) * 4 + 2 + h) * 32]);
    } else {
        ht_load_mat_to_lds(ma, PL, lane);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            a00[i] = SM[h * 8 + i][l16];
            a01[i] = SM[16 + h * 8 + i][l16];
            a10[i] = SM[h * 8 + i][16 + l16];
            a11[i] = SM[16 + h * 8 + i][16 + l16];
        }
        __syncthreads();
    }

    if (tb) {
        b00 = ht_u4_to_half8(mb[((l16)      * 4 + h) * 32]);
        b10 = ht_u4_to_half8(mb[((l16)      * 4 + 2 + h) * 32]);
        b01 = ht_u4_to_half8(mb[((16 + l16) * 4 + h) * 32]);
        b11 = ht_u4_to_half8(mb[((16 + l16) * 4 + 2 + h) * 32]);
    } else {
        ht_load_mat_to_lds(mb, PL, lane);
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            b00[i] = SM[h * 8 + i][l16];
            b10[i] = SM[16 + h * 8 + i][l16];
            b01[i] = SM[h * 8 + i][16 + l16];
            b11[i] = SM[16 + h * 8 + i][16 + l16];
        }
        __syncthreads();
    }

    float8 c00 = {0,0,0,0,0,0,0,0}, c01 = {0,0,0,0,0,0,0,0};
    float8 c10 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
    c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a00, b00, c00);
    c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a01, b10, c00);
    c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a00, b01, c01);
    c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a01, b11, c01);
    c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a10, b00, c10);
    c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a11, b10, c10);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a10, b01, c11);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a11, b11, c11);

    ht_load_mat_to_lds(md, PL, lane);
    __syncthreads();
    bool local_ov = false;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r0 = h * 8 + i;
        int r1 = 16 + r0;
        SM[r0][l16]      = ht_sr_f16_checked(fmaf(sc, c00[i], (float)SM[r0][l16]), r13, local_ov);
        SM[r0][16 + l16] = ht_sr_f16_checked(fmaf(sc, c01[i], (float)SM[r0][16 + l16]), r13, local_ov);
        SM[r1][l16]      = ht_sr_f16_checked(fmaf(sc, c10[i], (float)SM[r1][l16]), r13, local_ov);
        SM[r1][16 + l16] = ht_sr_f16_checked(fmaf(sc, c11[i], (float)SM[r1][16 + l16]), r13, local_ov);
    }
    __syncthreads();
    ht_store_lds_to_mat(md, PL, lane);
    __syncthreads();
    return (__ballot(local_ov) != 0u);
}

__device__ __forceinline__ float ht_warp_sum_f32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float ht_wmma_offdiag_eff_rank_life(
    const uint4* __restrict__ m, uint32_t (*PL)[32], int lane, float& out_f2
) {
    _Float16 (*SM)[32] = reinterpret_cast<_Float16 (*)[32]>(&PL[0][0]);
    ht_load_mat_to_lds(m, PL, lane);
    __syncthreads();
    SM[lane][lane] = (_Float16)0.0f;
    __syncthreads();

    float row_f2 = 0.0f;
    #pragma unroll
    for (int c = 0; c < 32; ++c) {
        float v = (float)SM[lane][c];
        row_f2 = fmaf(v, v, row_f2);
    }
    float f2 = ht_warp_sum_f32(row_f2);
    if (f2 <= 1.0e-4f || !is_finite_f32(f2)) {
        __syncthreads();
        out_f2 = 0.0f;
        return 0.0f;
    }

    const int l16 = lane & 15;
    const int h = lane >> 4;
    half8 t00, t01, t10, t11;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        t00[i] = SM[h * 8 + i][l16];
        t01[i] = SM[16 + h * 8 + i][l16];
        t10[i] = SM[h * 8 + i][16 + l16];
        t11[i] = SM[16 + h * 8 + i][16 + l16];
    }
    __syncthreads();

    float8 c00 = {0,0,0,0,0,0,0,0}, c01 = {0,0,0,0,0,0,0,0};
    float8 c10 = {0,0,0,0,0,0,0,0}, c11 = {0,0,0,0,0,0,0,0};
    c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(t00, t00, c00);
    c00 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(t01, t01, c00);
    c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(t00, t10, c01);
    c01 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(t01, t11, c01);
    c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(t10, t00, c10);
    c10 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(t11, t01, c10);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(t10, t10, c11);
    c11 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(t11, t11, c11);

    float my_g2 = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        my_g2 = fmaf(c00[i], c00[i], my_g2);
        my_g2 = fmaf(c01[i], c01[i], my_g2);
        my_g2 = fmaf(c10[i], c10[i], my_g2);
        my_g2 = fmaf(c11[i], c11[i], my_g2);
    }
    float g2 = ht_warp_sum_f32(my_g2);
    if (g2 <= 1.0e-30f || !is_finite_f32(g2)) {
        out_f2 = 0.0f;
        return 0.0f;
    }
    out_f2 = f2;
    return (f2 * f2) / g2;
}

__device__ __forceinline__ float ht_scalar_offdiag_eff_rank(const uint4* __restrict__ m, float& out_f2) {
    float mf[32][32];
    float f2 = 0.0f;
    for (int r = 0; r < 32; ++r) {
        for (int b = 0; b < 4; ++b) {
            uint4 u = m[(r * 4 + b) * 32];
            f16x2 h0 = unpack_f16x2(u.x), h1 = unpack_f16x2(u.y), h2 = unpack_f16x2(u.z), h3 = unpack_f16x2(u.w);
            float vals[8] = {(float)h0.x, (float)h0.y, (float)h1.x, (float)h1.y, (float)h2.x, (float)h2.y, (float)h3.x, (float)h3.y};
            for (int k = 0; k < 8; ++k) {
                int c = b * 8 + k;
                float v = (r == c) ? 0.0f : vals[k];
                mf[r][c] = v;
                f2 = fmaf(v, v, f2);
            }
        }
    }
    if (f2 <= 1.0e-4f || !is_finite_f32(f2)) {
        out_f2 = 0.0f;
        return 0.0f;
    }
    float g2 = 0.0f;
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) {
            float acc = 0.0f;
            for (int r = 0; r < 32; ++r) acc = fmaf(mf[r][i], mf[r][j], acc);
            g2 = fmaf(acc, acc, g2);
        }
    }
    if (g2 > 1.0e-30f && is_finite_f32(g2)) {
        out_f2 = f2;
        return (f2 * f2) / g2;
    }
    out_f2 = 0.0f;
    return 0.0f;
}

__device__ __forceinline__ void ht_clear_vsu(
    float RV0[32], uint4* __restrict__ wp, float S[4], bool uses_vhi, bool uses_u
) {
    #pragma unroll
    for (int j = 0; j < 32; ++j) RV0[j] = 0.0f;
    #pragma unroll
    for (int d = 0; d < 4; ++d) S[d] = 0.0f;
    if (uses_vhi) {
        #pragma nounroll
        for (int i = 0; i < 3 * HT_VU4; ++i) wp[(HT_VHI_BASE + i) * 32] = make_uint4(0u, 0u, 0u, 0u);
    }
    if (uses_u) {
        #pragma nounroll
        for (int i = 0; i < 2 * HT_VU4; ++i) wp[(HT_U_BASE + i) * 32] = make_uint4(0u, 0u, 0u, 0u);
    }
}

template<bool FAST_EVOLVE>
__device__ __forceinline__ void ht_init_life(
    uint4* __restrict__ wp, uint4* __restrict__ g_mem_mat, int slot, int lane,
    float RV0[32], float S[4], float prev_act[6], float& obs_count,
    int k_live, bool uses_vhi, bool uses_u
) {
    const uint32_t f1 = 0x3F800000u;
    #pragma unroll
    for (int i = 0; i < 8; ++i) wp[(HT_WELFORD_BASE + i) * 32] = make_uint4(0u, f1, 0u, f1);
    wp[(HT_WELFORD_BASE + 8) * 32] = make_uint4(0u, f1, 0u, 0u);

    ht_clear_vsu(RV0, wp, S, uses_vhi, uses_u);
    #pragma unroll
    for (int k = 0; k < 6; ++k) prev_act[k] = 0.0f;
    obs_count = HT_RMS_COUNT_INIT;

    #pragma nounroll
    for (int k = 0; k < k_live; ++k) {
        uint4* mp = ht_mat_ptr(g_mem_mat, slot, k, lane);
        #pragma nounroll
        for (int idx = 0; idx < HT_MU4; ++idx) {
            mp[idx * 32] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if constexpr (FAST_EVOLVE) {
        __syncthreads();
    }
}

template<bool FAST_EVOLVE>
__device__ __forceinline__ void hc_ht32_run_wave(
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
    const uint32_t* __restrict__ prog_hdr = g_prog + (size_t)org_id * (size_t)HT_PROG_U32;
    const uint32_t* __restrict__ prog = prog_hdr + HT_PROG_HDR_U32;
    const int n_ops = g_nops[org_id];
    const uint32_t meta = prog_hdr[0];
    const int k_live = (int)(meta & 0xFu);
    const bool uses_z = ((meta >> 4) & 1u) != 0u;
    const bool uses_vhi = FAST_EVOLVE ? (((meta >> 5) & 1u) != 0u) : true;
    const bool uses_u = FAST_EVOLVE ? (((meta >> 6) & 1u) != 0u) : true;
    const uint32_t orig_m_arr[3] = {(meta >> 8) & 3u, (meta >> 10) & 3u, (meta >> 12) & 3u};

    float keep_v[4], keep_s[4], keep_u[2], keep_m[3];
    #pragma unroll
    for (int i = 0; i < 4; ++i) keep_v[i] = __uint_as_float(prog_hdr[17 + i]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) keep_s[i] = __uint_as_float(prog_hdr[21 + i]);
    #pragma unroll
    for (int i = 0; i < 2; ++i) keep_u[i] = __uint_as_float(prog_hdr[25 + i]);
    #pragma unroll
    for (int i = 0; i < 3; ++i) keep_m[i] = __uint_as_float(prog_hdr[27 + i]);

    const uint64_t lseed = life_seeds[safe_lid];
    const int base_reset = life_reset_stride[safe_lid];

    float RV0[32];
    float S[4];
    float prev_act[6];
    float obs_count;

    ht_init_life<FAST_EVOLVE>(wp, g_mem_mat, slot, lane, RV0, S, prev_act, obs_count, k_live, uses_vhi, uses_u);

    float prev_rew = 0.0f;
    bool diverged = false;

    for (int ep = 0; ep < episodes; ++ep) {
        if constexpr (!FAST_EVOLVE) {
            if (mode == 7 && ep > 0) {
                ht_init_life<FAST_EVOLVE>(wp, g_mem_mat, slot, lane, RV0, S, prev_act, obs_count, k_live, uses_vhi, uses_u);
                prev_rew = 0.0f;
                diverged = false;
            }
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

        if constexpr (FAST_EVOLVE) {
            if (__ballot(!diverged) == 0u) {
                if (active) {
                    out_ep_returns[(size_t)lid * (size_t)episodes + (size_t)ep] = HT_DIV_PENALTY;
                }
                continue;
            }
        }

        for (int step = 0; step < ep_len; ++step) {
            if constexpr (FAST_EVOLVE) {
                if (__ballot(!diverged) == 0u) break;
            } else {
                if (diverged) break;
            }

            float RI[23];
            if (!diverged) {
                if (zero_obs) {
                    #pragma unroll
                    for (int i = 0; i < 17; ++i) RI[i] = 0.0f;
                } else {
                    float n_prev = obs_count;
                    float n_new = n_prev + 1.0f;
                    float inv_n = __fdividef(1.0f, n_new);
                    ht_welford_obs_pair(wp + (HT_WELFORD_BASE + 0) * 32, qp[1], qp[2], n_prev, inv_n, RI[0], RI[1]);
                    ht_welford_obs_pair(wp + (HT_WELFORD_BASE + 1) * 32, qp[3], qp[4], n_prev, inv_n, RI[2], RI[3]);
                    ht_welford_obs_pair(wp + (HT_WELFORD_BASE + 2) * 32, qp[5], qp[6], n_prev, inv_n, RI[4], RI[5]);
                    ht_welford_obs_pair(wp + (HT_WELFORD_BASE + 3) * 32, qp[7], qp[8], n_prev, inv_n, RI[6], RI[7]);
                    ht_welford_obs_pair(wp + (HT_WELFORD_BASE + 4) * 32, qv[0], qv[1], n_prev, inv_n, RI[8], RI[9]);
                    ht_welford_obs_pair(wp + (HT_WELFORD_BASE + 5) * 32, qv[2], qv[3], n_prev, inv_n, RI[10], RI[11]);
                    ht_welford_obs_pair(wp + (HT_WELFORD_BASE + 6) * 32, qv[4], qv[5], n_prev, inv_n, RI[12], RI[13]);
                    ht_welford_obs_pair(wp + (HT_WELFORD_BASE + 7) * 32, qv[6], qv[7], n_prev, inv_n, RI[14], RI[15]);
                    {
                        uint4 u = wp[(HT_WELFORD_BASE + 8) * 32];
                        float m16 = __uint_as_float(u.x), v16 = __uint_as_float(u.y);
                        RI[16] = ht_welford_obs_elem(qv[8], m16, v16, n_prev, inv_n);
                        wp[(HT_WELFORD_BASE + 8) * 32] = make_uint4(__float_as_uint(m16), __float_as_uint(v16), 0u, 0u);
                    }
                    obs_count = n_new;
                }
                #pragma unroll
                for (int k = 0; k < 6; ++k) RI[17 + k] = prev_act[k];
            } else {
                #pragma unroll
                for (int i = 0; i < 23; ++i) RI[i] = 0.0f;
            }

            const uint64_t step_idx = (!FAST_EVOLVE && mode == 7)
                ? (uint64_t)step
                : ((uint64_t)ep * (uint64_t)ep_len + (uint64_t)step);

            if (uses_z) {
                if (!FAST_EVOLVE && mode == 8) {
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) PL[21 + j][lane] = 0u;
                } else {
                    ht_fill_step_z32(PL, lane, lseed, step_idx);
                }
            }

            const bool has_rew = (step > 0) || (ep > 0 && (FAST_EVOLVE || mode != 7));
            float rew_raw = 0.0f;
            if (has_rew && !diverged) {
                rew_raw = FAST_EVOLVE ? prev_rew : ((mode == 4) ? 0.0f : ((mode == 5) ? -prev_rew : prev_rew));
            }
            const float done_p = (ep > 0 && step == 0) ? 1.0f : 0.0f;

            // Autonomous continuous-time register relaxation
            if (!diverged) {
                if (keep_v[0] < 1.0f) {
                    float kv0 = keep_v[0];
                    #pragma unroll
                    for (int j = 0; j < 32; ++j) RV0[j] *= kv0;
                }
                if (uses_vhi) {
                    #pragma unroll
                    for (int d = 1; d < 4; ++d) {
                        if (keep_v[d] < 1.0f) ht_scale_v_one(RV0, wp, d, keep_v[d]);
                    }
                }
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    if (keep_s[d] < 1.0f) S[d] *= keep_s[d];
                }
                if (uses_u) {
                    #pragma unroll
                    for (int d = 0; d < 2; ++d) {
                        if (keep_u[d] < 1.0f) ht_scale_u_one(wp, d, keep_u[d]);
                    }
                }
                if (write_ram) {
                    #pragma nounroll
                    for (int k = 0; k < k_live; ++k) {
                        float km = keep_m[k];
                        if (km < 1.0f) {
                            uint4* md = ht_mat_ptr(g_mem_mat, slot, k, lane);
                            uint32_t r13_m = ht_sr_r13(lseed, step_idx, 250u + orig_m_arr[k]);
                            #pragma nounroll
                            for (int idx = 0; idx < HT_MU4; ++idx) {
                                uint4 d = md[idx * 32];
                                f16x2 h0 = unpack_f16x2(d.x), h1 = unpack_f16x2(d.y), h2 = unpack_f16x2(d.z), h3 = unpack_f16x2(d.w);
                                d.x = sr_pack_f16x2(km * (float)h0.x, km * (float)h0.y, r13_m);
                                d.y = sr_pack_f16x2(km * (float)h1.x, km * (float)h1.y, r13_m);
                                d.z = sr_pack_f16x2(km * (float)h2.x, km * (float)h2.y, r13_m);
                                d.w = sr_pack_f16x2(km * (float)h3.x, km * (float)h3.y, r13_m);
                                md[idx * 32] = d;
                            }
                        }
                    }
                }
            }

            bool step_ov = false;
            #pragma nounroll
            for (int pc = 0; pc < n_ops; ++pc) {
                const uint32_t* ins = prog + pc * HT_OP_U32;
                uint32_t hdr = ins[0];
                int op = (int)(hdr & 0xFu);
                if (op == 0) continue;
                int m     = (int)((hdr >> 4) & 0x3u);
                int mdst  = (int)((hdr >> 8) & 0x3u);
                int msrc0 = (int)((hdr >> 12) & 0x3u);
                int msrc1 = (int)((hdr >> 16) & 0x3u);
                uint32_t orig_pc = (prog_hdr[1 + (pc >> 2)] >> ((pc & 3) * 8)) & 0xFFu;

                const uint32_t* up = ins + 1;
                const uint32_t* uq = ins + 5;
                const uint32_t* ug = ins + 9;
                f16x2 w01 = unpack_f16x2(ins[13]);
                f16x2 w23 = unpack_f16x2(ins[14]);
                float w[4] = {(float)w01.x, (float)w01.y, (float)w23.x, (float)w23.y};
                float c0 = (float)unpack_f16x2(up[3]).y;
                float c1 = (float)unpack_f16x2(uq[3]).y;
                bool active_step = (!diverged && !step_ov);

                if (op == 1) { // OP_S_ALG
                    if (active_step) {
                        if (m == 0) {
                            float av = ht_dot_s7(S, up, rew_raw, done_p);
                            float bv = ht_dot_s7(S, uq, rew_raw, done_p);
                            float prod = av * bv;
                            #pragma unroll
                            for (int d = 0; d < 4; ++d) if (w[d] != 0.0f) {
                                float nv = fmaf(w[d], prod, S[d]);
                                if (!is_finite_f32(nv)) step_ov = true;
                                S[d] = nv;
                            }
                        } else if (m == 1) {
                            float av = ht_dot_s7(S, up, rew_raw, done_p);
                            float bv = ht_dot_s7(S, uq, rew_raw, done_p);
                            float qv_s = safe_signed_div(av, bv, c0);
                            #pragma unroll
                            for (int d = 0; d < 4; ++d) if (w[d] != 0.0f) {
                                float nv = fmaf(w[d], qv_s, S[d]);
                                if (!is_finite_f32(nv)) step_ov = true;
                                S[d] = nv;
                            }
                        } else if (m == 2) {
                            float av = fabsf(ht_dot_s7(S, up, rew_raw, done_p));
                            #pragma unroll
                            for (int d = 0; d < 4; ++d) if (w[d] != 0.0f) {
                                float nv = fmaf(w[d], av, S[d]);
                                if (!is_finite_f32(nv)) step_ov = true;
                                S[d] = nv;
                            }
                        } else {
                            float gv = ht_dot_s7(S, ug, rew_raw, done_p);
                            if (!is_finite_f32(gv)) {
                                step_ov = true;
                            } else if (gv != 0.0f) {
                                #pragma unroll
                                for (int d = 0; d < 4; ++d) if (w[d] != 0.0f) S[d] *= exp_damp_f32(w[d] * gv);
                            }
                        }
                    }
                } else if (op == 2) { // OP_V_LIN
                    if (active_step) {
                        float gv = ht_dot_s7(S, ug, rew_raw, done_p);
                        if (!is_finite_f32(gv)) {
                            step_ov = true;
                        } else if (gv != 0.0f) {
                            if ((m & 1) == 0) {
                                float x[32];
                                ht_lin_v6(RV0, RI, wp, PL, lane, up, x);
                                ht_acc_v4(RV0, wp, w, gv, x, step_ov);
                            } else {
                                #pragma unroll
                                for (int d = 0; d < 4; ++d) if (w[d] != 0.0f) ht_scale_v_one(RV0, wp, d, exp_damp_f32(w[d] * gv));
                            }
                        }
                    }
                } else if (op == 3) { // OP_V_NL (exact odd rational nonlinearity)
                    if (active_step) {
                        float x[32], y[32];
                        ht_lin_v6(RV0, RI, wp, PL, lane, up, x);
                        ht_lin_v6(RV0, RI, wp, PL, lane, uq, y);
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            float yj = y[j];
                            float ay = fabsf(yj);
                            float frac;
                            if (!is_finite_f32(yj)) {
                                step_ov = true;
                                frac = 0.0f;
                            } else if (ay > 1.0e9f) {
                                frac = c1;
                            } else {
                                float y2 = yj * yj;
                                frac = __fdividef(fmaf(c1, y2, c0), 1.0f + y2);
                            }
                            x[j] = x[j] * frac;
                        }
                        ht_acc_v4(RV0, wp, w, 1.0f, x, step_ov);
                    }
                } else if (op == 4) { // OP_U_ALG
                    if (active_step) {
                        if (m == 0) {
                            float x[32], y[32];
                            ht_lin_v6(RV0, RI, wp, PL, lane, up, x);
                            ht_lin_v6(RV0, RI, wp, PL, lane, uq, y);
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) x[j] = x[j] * y[j];
                            ht_acc_u2(wp, w, x, step_ov);
                        } else if (m == 1) {
                            float x[32];
                            ht_lin_v6(RV0, RI, wp, PL, lane, up, x);
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) x[j] = fabsf(x[j]);
                            ht_acc_u2(wp, w, x, step_ov);
                        } else if (m == 2) {
                            float ua[32], ub[32];
                            ht_lin_u3(wp, up, ua);
                            ht_lin_u3(wp, uq, ub);
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) ua[j] = ua[j] * ub[j];
                            ht_acc_u2(wp, w, ua, step_ov);
                        } else {
                            float gv = ht_dot_s7(S, ug, rew_raw, done_p);
                            if (!is_finite_f32(gv)) {
                                step_ov = true;
                            } else if (gv != 0.0f) {
                                #pragma unroll
                                for (int d = 0; d < 2; ++d) if (w[d] != 0.0f) ht_scale_u_one(wp, d, exp_damp_f32(w[d] * gv));
                            }
                        }
                    }
                } else if (op == 5) { // OP_V_MOD
                    if (active_step) {
                        float x[32];
                        ht_lin_v6(RV0, RI, wp, PL, lane, up, x);
                        if (m == 0) {
                            float u[32];
                            ht_lin_u3(wp, uq, u);
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) x[j] = u[j] * x[j];
                            ht_acc_v4(RV0, wp, w, 1.0f, x, step_ov);
                        } else if (m == 1) {
                            float u[32];
                            ht_lin_u3(wp, uq, u);
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) {
                                if (!is_finite_f32(x[j]) || !is_finite_f32(u[j])) step_ov = true;
                                x[j] = safe_inv_sqrt(x[j], u[j], c0);
                            }
                            ht_acc_v4(RV0, wp, w, 1.0f, x, step_ov);
                        } else if (m == 2) {
                            float u[32];
                            ht_lin_u3(wp, uq, u);
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) {
                                if (!is_finite_f32(x[j]) || !is_finite_f32(u[j])) step_ov = true;
                                x[j] = safe_u_div(x[j], u[j], c0);
                            }
                            ht_acc_v4(RV0, wp, w, 1.0f, x, step_ov);
                        } else {
                            float mx = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) {
                                if (!is_finite_f32(x[j])) step_ov = true;
                                mx = fmaxf(mx, fabsf(x[j]));
                            }
                            if (!step_ov && mx > 1.0e16f) {
                                float ss = 0.0f;
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) { float s = x[j] * 1.0e-25f; ss = fmaf(s, s, ss); }
                                float cs = c0 * 1.0e-25f;
                                float sc = rsqrtf(fmaf(cs, cs, ss * (1.0f / 32.0f)));
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) x[j] *= 1.0e-25f;
                                ht_acc_v4(RV0, wp, w, sc, x, step_ov);
                            } else if (!step_ov && mx > 0.0f) {
                                float ss = 0.0f;
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) ss = fmaf(x[j], x[j], ss);
                                float sc = rsqrtf(fmaf(c0, c0, ss * (1.0f / 32.0f) + HA_ALG_EPS));
                                ht_acc_v4(RV0, wp, w, sc, x, step_ov);
                            }
                        }
                    }
                } else if (op == 6) { // OP_V_DOT
                    if (active_step) {
                        float val = 0.0f;
                        if ((m & 1) == 0) {
                            float x[32], y[32];
                            ht_lin_v6(RV0, RI, wp, PL, lane, up, x);
                            ht_lin_v6(RV0, RI, wp, PL, lane, uq, y);
                            float acc = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) acc = fmaf(x[j], y[j], acc);
                            val = acc * (1.0f / 32.0f);
                        } else {
                            float u[32];
                            ht_lin_u3(wp, up, u);
                            float acc = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < 32; ++j) acc += u[j];
                            val = acc * (1.0f / 32.0f);
                        }
                        #pragma unroll
                        for (int d = 0; d < 4; ++d) if (w[d] != 0.0f) {
                            float nv = fmaf(w[d], val, S[d]);
                            if (!is_finite_f32(nv)) step_ov = true;
                            S[d] = nv;
                        }
                    }
                } else if (op == 7) { // OP_M_READ
                    if (active_step) {
                        int mk_idx = msrc0 % HT_K;
                        const uint4* mk = ht_mat_ptr(g_mem_mat, slot, mk_idx, lane);
                        if (m == 0) {
                            f16x2 q01 = unpack_f16x2(uq[0]);
                            float wf = (float)q01.x, wt = (float)q01.y;
                            if (wf != 0.0f || wt != 0.0f) {
                                float x[32], out[32];
                                ht_lin_v6(RV0, RI, wp, PL, lane, up, x);
                                #pragma unroll
                                for (int j = 0; j < 32; ++j) out[j] = 0.0f;
                                #pragma nounroll
                                for (int r = 0; r < 32; ++r) {
                                    int b = r * 4;
                                    uint4 m0 = mk[(b + 0) * 32], m1 = mk[(b + 1) * 32], m2 = mk[(b + 2) * 32], m3 = mk[(b + 3) * 32];
                                    if (wf != 0.0f) {
                                        float dr = ht_dot_u4_f32(m0, x + 0) + ht_dot_u4_f32(m1, x + 8)
                                                 + ht_dot_u4_f32(m2, x + 16) + ht_dot_u4_f32(m3, x + 24);
                                        out[r] = fmaf(wf, dr, out[r]);
                                    }
                                    if (wt != 0.0f) {
                                        float xr = wt * x[r];
                                        ht_axpy_u4_f32(m0, xr, out + 0);
                                        ht_axpy_u4_f32(m1, xr, out + 8);
                                        ht_axpy_u4_f32(m2, xr, out + 16);
                                        ht_axpy_u4_f32(m3, xr, out + 24);
                                    }
                                }
                                ht_acc_v4(RV0, wp, w, 1.0f, out, step_ov);
                            }
                        } else if (m == 1) {
                            float diag[32];
                            #pragma nounroll
                            for (int r = 0; r < 32; ++r) {
                                uint4 u = mk[(r * 4 + (r >> 3)) * 32];
                                uint32_t uw = ((r & 6) == 0) ? u.x : (((r & 6) == 2) ? u.y : (((r & 6) == 4) ? u.z : u.w));
                                f16x2 h = unpack_f16x2(uw);
                                diag[r] = (r & 1) ? (float)h.y : (float)h.x;
                            }
                            ht_acc_u2(wp, w, diag, step_ov);
                        } else {
                            float rmsq[32];
                            #pragma nounroll
                            for (int r = 0; r < 32; ++r) {
                                float ss = 0.0f;
                                #pragma unroll
                                for (int blk = 0; blk < 4; ++blk) {
                                    uint4 u = mk[(r * 4 + blk) * 32];
                                    f16x2 h0 = unpack_f16x2(u.x), h1 = unpack_f16x2(u.y), h2 = unpack_f16x2(u.z), h3 = unpack_f16x2(u.w);
                                    float v0 = (float)h0.x, v1 = (float)h0.y, v2 = (float)h1.x, v3 = (float)h1.y;
                                    float v4 = (float)h2.x, v5 = (float)h2.y, v6 = (float)h3.x, v7 = (float)h3.y;
                                    ss = fmaf(v0, v0, ss); ss = fmaf(v1, v1, ss);
                                    ss = fmaf(v2, v2, ss); ss = fmaf(v3, v3, ss);
                                    ss = fmaf(v4, v4, ss); ss = fmaf(v5, v5, ss);
                                    ss = fmaf(v6, v6, ss); ss = fmaf(v7, v7, ss);
                                }
                                rmsq[r] = ss * (1.0f / 32.0f);
                            }
                            ht_acc_u2(wp, w, rmsq, step_ov);
                        }
                    }
                } else if (op == 8) { // OP_M_WRITE
                    if (write_ram) {
                        int md_idx = mdst % HT_K;
                        int ms_idx = msrc0 % HT_K;
                        if (m == 1) { // M_TRANS_ADD: M_d += (w[0]*g) * M_src^T
                            float my_gv = active_step ? ht_dot_s7(S, ug, rew_raw, done_p) : 0.0f;
                            float my_sc = (active_step && my_gv != 0.0f && w[0] != 0.0f) ? (w[0] * my_gv) : 0.0f;
                            if (active_step && !is_finite_f32(my_sc)) { step_ov = true; my_sc = 0.0f; }
                            uint32_t my_r13 = ht_sr_r13(lseed, step_idx, orig_pc);
                            if constexpr (FAST_EVOLVE) {
                                uint32_t mask = (uint32_t)__ballot(my_sc != 0.0f);
                                while (mask != 0u) {
                                    int l = __ffs(mask) - 1;
                                    mask &= (mask - 1u);
                                    float sc_l = __shfl(my_sc, l, 32);
                                    uint32_t r13_l = __shfl(my_r13, l, 32);
                                    bool ov_l = ht_wave_transpose_add_life(
                                        ht_mat_ptr(g_mem_mat, slot, md_idx, l),
                                        ht_mat_ptr(g_mem_mat, slot, ms_idx, l),
                                        sc_l, r13_l, PL, lane
                                    );
                                    if (lane == l && ov_l) step_ov = true;
                                }
                            } else if (my_sc != 0.0f) {
                                const uint4* ms = ht_mat_ptr(g_mem_mat, slot, ms_idx, lane);
                                uint4* md = ht_mat_ptr(g_mem_mat, slot, md_idx, lane);
                                _Float16 tmp[32][32];
                                for (int r = 0; r < 32; ++r) {
                                    for (int blk = 0; blk < 4; ++blk) {
                                        uint4 s = ms[(r * 4 + blk) * 32];
                                        f16x2 h0 = unpack_f16x2(s.x), h1 = unpack_f16x2(s.y), h2 = unpack_f16x2(s.z), h3 = unpack_f16x2(s.w);
                                        tmp[r][blk*8+0] = h0.x; tmp[r][blk*8+1] = h0.y;
                                        tmp[r][blk*8+2] = h1.x; tmp[r][blk*8+3] = h1.y;
                                        tmp[r][blk*8+4] = h2.x; tmp[r][blk*8+5] = h2.y;
                                        tmp[r][blk*8+6] = h3.x; tmp[r][blk*8+7] = h3.y;
                                    }
                                }
                                for (int r = 0; r < 32; ++r) {
                                    for (int blk = 0; blk < 4; ++blk) {
                                        uint4 d = md[(r * 4 + blk) * 32];
                                        int c_b = blk * 8;
                                        f16x2 d0 = unpack_f16x2(d.x), d1 = unpack_f16x2(d.y), d2 = unpack_f16x2(d.z), d3 = unpack_f16x2(d.w);
                                        d.x = ht_sr_pack_f16x2_checked(fmaf(my_sc, (float)tmp[c_b+0][r], (float)d0.x), fmaf(my_sc, (float)tmp[c_b+1][r], (float)d0.y), my_r13, step_ov);
                                        d.y = ht_sr_pack_f16x2_checked(fmaf(my_sc, (float)tmp[c_b+2][r], (float)d1.x), fmaf(my_sc, (float)tmp[c_b+3][r], (float)d1.y), my_r13, step_ov);
                                        d.z = ht_sr_pack_f16x2_checked(fmaf(my_sc, (float)tmp[c_b+4][r], (float)d2.x), fmaf(my_sc, (float)tmp[c_b+5][r], (float)d2.y), my_r13, step_ov);
                                        d.w = ht_sr_pack_f16x2_checked(fmaf(my_sc, (float)tmp[c_b+6][r], (float)d3.x), fmaf(my_sc, (float)tmp[c_b+7][r], (float)d3.y), my_r13, step_ov);
                                        md[(r * 4 + blk) * 32] = d;
                                    }
                                }
                            }
                        } else if (active_step) {
                            uint4* md = ht_mat_ptr(g_mem_mat, slot, md_idx, lane);
                            uint32_t r13 = ht_sr_r13(lseed, step_idx, orig_pc);
                            float gv = ht_dot_s7(S, ug, rew_raw, done_p);
                            if (!is_finite_f32(gv)) {
                                step_ov = true;
                            } else if (m == 0) { // M_OUT_DAMP: dg*M_d + (w[0]*g)*(x (x) y) + (w[1]*g)*M_src
                                float sc_out = (w[0] != 0.0f && gv != 0.0f) ? (w[0] * gv) : 0.0f;
                                float sc_mix = (w[1] != 0.0f && gv != 0.0f) ? (w[1] * gv) : 0.0f;
                                float darg = fmaf(w[3], gv, w[2]);
                                if (!is_finite_f32(sc_out) || !is_finite_f32(sc_mix) || !is_finite_f32(darg)) {
                                    step_ov = true;
                                } else {
                                    float dg = (darg != 0.0f) ? exp_damp_f32(darg) : 1.0f;
                                    if (sc_out != 0.0f || sc_mix != 0.0f || dg < 1.0f) {
                                        float x[32], y[32];
                                        if (sc_out != 0.0f) {
                                            ht_lin_v6(RV0, RI, wp, PL, lane, up, x);
                                            ht_lin_v6(RV0, RI, wp, PL, lane, uq, y);
                                        }
                                        const uint4* ms = (sc_mix != 0.0f) ? ht_mat_ptr(g_mem_mat, slot, ms_idx, lane) : md;
                                        #pragma nounroll
                                        for (int r = 0; r < 32; ++r) {
                                            float sr = (sc_out != 0.0f) ? (sc_out * x[r]) : 0.0f;
                                            int b = r * 4;
                                            #pragma unroll
                                            for (int blk = 0; blk < 4; ++blk) {
                                                uint4 d = md[(b + blk) * 32];
                                                f16x2 d0 = unpack_f16x2(d.x), d1 = unpack_f16x2(d.y), d2 = unpack_f16x2(d.z), d3 = unpack_f16x2(d.w);
                                                float v0 = dg * (float)d0.x, v1 = dg * (float)d0.y;
                                                float v2 = dg * (float)d1.x, v3 = dg * (float)d1.y;
                                                float v4 = dg * (float)d2.x, v5 = dg * (float)d2.y;
                                                float v6 = dg * (float)d3.x, v7 = dg * (float)d3.y;
                                                if (sc_mix != 0.0f) {
                                                    uint4 s = (ms_idx == md_idx) ? d : ms[(b + blk) * 32];
                                                    f16x2 s0 = unpack_f16x2(s.x), s1 = unpack_f16x2(s.y), s2 = unpack_f16x2(s.z), s3 = unpack_f16x2(s.w);
                                                    v0 = fmaf(sc_mix, (float)s0.x, v0); v1 = fmaf(sc_mix, (float)s0.y, v1);
                                                    v2 = fmaf(sc_mix, (float)s1.x, v2); v3 = fmaf(sc_mix, (float)s1.y, v3);
                                                    v4 = fmaf(sc_mix, (float)s2.x, v4); v5 = fmaf(sc_mix, (float)s2.y, v5);
                                                    v6 = fmaf(sc_mix, (float)s3.x, v6); v7 = fmaf(sc_mix, (float)s3.y, v7);
                                                }
                                                if (sr != 0.0f) {
                                                    int c_b = blk * 8;
                                                    v0 = fmaf(sr, y[c_b + 0], v0); v1 = fmaf(sr, y[c_b + 1], v1);
                                                    v2 = fmaf(sr, y[c_b + 2], v2); v3 = fmaf(sr, y[c_b + 3], v3);
                                                    v4 = fmaf(sr, y[c_b + 4], v4); v5 = fmaf(sr, y[c_b + 5], v5);
                                                    v6 = fmaf(sr, y[c_b + 6], v6); v7 = fmaf(sr, y[c_b + 7], v7);
                                                }
                                                d.x = ht_sr_pack_f16x2_checked(v0, v1, r13, step_ov);
                                                d.y = ht_sr_pack_f16x2_checked(v2, v3, r13, step_ov);
                                                d.z = ht_sr_pack_f16x2_checked(v4, v5, r13, step_ov);
                                                d.w = ht_sr_pack_f16x2_checked(v6, v7, r13, step_ov);
                                                md[(b + blk) * 32] = d;
                                            }
                                        }
                                    }
                                }
                            } else { // m == 2: M_DIAG_RDAMP
                                float sc = (w[0] != 0.0f && gv != 0.0f) ? (w[0] * gv) : 0.0f;
                                if (!is_finite_f32(sc)) {
                                    step_ov = true;
                                } else if (sc != 0.0f) {
                                    float u[32];
                                    ht_lin_u3(wp, up, u);
                                    if (c0 >= 0.0f) {
                                        #pragma nounroll
                                        for (int r = 0; r < 32; ++r) {
                                            int idx = r * 4 + (r >> 3);
                                            uint4 d = md[idx * 32];
                                            uint32_t* up_p = ((r & 6) == 0) ? &d.x : (((r & 6) == 2) ? &d.y : (((r & 6) == 4) ? &d.z : &d.w));
                                            f16x2 h = unpack_f16x2(*up_p);
                                            float add = sc * u[r];
                                            if ((r & 1) == 0) h.x = ht_sr_f16_checked((float)h.x + add, r13, step_ov);
                                            else              h.y = ht_sr_f16_checked((float)h.y + add, r13, step_ov);
                                            *up_p = f16x2_to_u32(h);
                                            md[idx * 32] = d;
                                        }
                                    } else {
                                        #pragma nounroll
                                        for (int r = 0; r < 32; ++r) {
                                            float arg = sc * u[r];
                                            if (!is_finite_f32(arg)) { step_ov = true; break; }
                                            float dg = exp_damp_f32(arg);
                                            int b = r * 4;
                                            #pragma unroll
                                            for (int blk = 0; blk < 4; ++blk) {
                                                uint4 d = md[(b + blk) * 32];
                                                f16x2 h0 = unpack_f16x2(d.x), h1 = unpack_f16x2(d.y), h2 = unpack_f16x2(d.z), h3 = unpack_f16x2(d.w);
                                                d.x = ht_sr_pack_f16x2_checked(dg * (float)h0.x, dg * (float)h0.y, r13, step_ov);
                                                d.y = ht_sr_pack_f16x2_checked(dg * (float)h1.x, dg * (float)h1.y, r13, step_ov);
                                                d.z = ht_sr_pack_f16x2_checked(dg * (float)h2.x, dg * (float)h2.y, r13, step_ov);
                                                d.w = ht_sr_pack_f16x2_checked(dg * (float)h3.x, dg * (float)h3.y, r13, step_ov);
                                                md[(b + blk) * 32] = d;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else if (op == 9) { // OP_M_MUL (Native RDNA 4 FP16 WMMA in FAST_EVOLVE!)
                    if (write_ram) {
                        int md_idx = mdst % HT_K;
                        int ma_idx = msrc0 % HT_K;
                        int mb_idx = msrc1 % HT_K;
                        bool ta = (m & 1) != 0;
                        bool tb = (m & 2) != 0;
                        float my_gv = active_step ? ht_dot_s7(S, ug, rew_raw, done_p) : 0.0f;
                        float my_sc = (active_step && my_gv != 0.0f && w[0] != 0.0f) ? (w[0] * my_gv) : 0.0f;
                        if (active_step && !is_finite_f32(my_sc)) { step_ov = true; my_sc = 0.0f; }
                        uint32_t my_r13 = ht_sr_r13(lseed, step_idx, orig_pc);
                        if constexpr (FAST_EVOLVE) {
                            uint32_t mask = (uint32_t)__ballot(my_sc != 0.0f);
                            while (mask != 0u) {
                                int l = __ffs(mask) - 1;
                                mask &= (mask - 1u);
                                float sc_l = __shfl(my_sc, l, 32);
                                uint32_t r13_l = __shfl(my_r13, l, 32);
                                bool ov_l = ht_wmma_mul_add_life(
                                    ht_mat_ptr(g_mem_mat, slot, md_idx, l),
                                    ht_mat_ptr(g_mem_mat, slot, ma_idx, l),
                                    ht_mat_ptr(g_mem_mat, slot, mb_idx, l),
                                    sc_l, ta, tb, r13_l, PL, lane
                                );
                                if (lane == l && ov_l) step_ov = true;
                            }
                        } else if (my_sc != 0.0f) {
                            const uint4* ma_p = ht_mat_ptr(g_mem_mat, slot, ma_idx, lane);
                            const uint4* mb_p = ht_mat_ptr(g_mem_mat, slot, mb_idx, lane);
                            uint4* md_p = ht_mat_ptr(g_mem_mat, slot, md_idx, lane);
                            float ma[32][32], mb[32][32];
                            for (int r = 0; r < 32; ++r) {
                                for (int blk = 0; blk < 4; ++blk) {
                                    uint4 ua = ma_p[(r * 4 + blk) * 32], ub = mb_p[(r * 4 + blk) * 32];
                                    f16x2 a0h = unpack_f16x2(ua.x), a1h = unpack_f16x2(ua.y), a2h = unpack_f16x2(ua.z), a3h = unpack_f16x2(ua.w);
                                    f16x2 b0h = unpack_f16x2(ub.x), b1h = unpack_f16x2(ub.y), b2h = unpack_f16x2(ub.z), b3h = unpack_f16x2(ub.w);
                                    ma[r][blk*8+0] = (float)a0h.x; ma[r][blk*8+1] = (float)a0h.y;
                                    ma[r][blk*8+2] = (float)a1h.x; ma[r][blk*8+3] = (float)a1h.y;
                                    ma[r][blk*8+4] = (float)a2h.x; ma[r][blk*8+5] = (float)a2h.y;
                                    ma[r][blk*8+6] = (float)a3h.x; ma[r][blk*8+7] = (float)a3h.y;
                                    mb[r][blk*8+0] = (float)b0h.x; mb[r][blk*8+1] = (float)b0h.y;
                                    mb[r][blk*8+2] = (float)b1h.x; mb[r][blk*8+3] = (float)b1h.y;
                                    mb[r][blk*8+4] = (float)b2h.x; mb[r][blk*8+5] = (float)b2h.y;
                                    mb[r][blk*8+6] = (float)b3h.x; mb[r][blk*8+7] = (float)b3h.y;
                                }
                            }
                            for (int r = 0; r < 32; ++r) {
                                for (int blk = 0; blk < 4; ++blk) {
                                    float pv[8];
                                    for (int o = 0; o < 8; ++o) {
                                        int col = blk * 8 + o;
                                        float acc = 0.0f;
                                        for (int k = 0; k < 32; ++k) {
                                            float av = ta ? ma[k][r] : ma[r][k];
                                            float bv = tb ? mb[col][k] : mb[k][col];
                                            acc = fmaf(av, bv, acc);
                                        }
                                        pv[o] = acc;
                                    }
                                    uint4 d = md_p[(r * 4 + blk) * 32];
                                    f16x2 d0 = unpack_f16x2(d.x), d1 = unpack_f16x2(d.y), d2 = unpack_f16x2(d.z), d3 = unpack_f16x2(d.w);
                                    d.x = ht_sr_pack_f16x2_checked(fmaf(my_sc, pv[0], (float)d0.x), fmaf(my_sc, pv[1], (float)d0.y), my_r13, step_ov);
                                    d.y = ht_sr_pack_f16x2_checked(fmaf(my_sc, pv[2], (float)d1.x), fmaf(my_sc, pv[3], (float)d1.y), my_r13, step_ov);
                                    d.z = ht_sr_pack_f16x2_checked(fmaf(my_sc, pv[4], (float)d2.x), fmaf(my_sc, pv[5], (float)d2.y), my_r13, step_ov);
                                    d.w = ht_sr_pack_f16x2_checked(fmaf(my_sc, pv[6], (float)d3.x), fmaf(my_sc, pv[7], (float)d3.y), my_r13, step_ov);
                                    md_p[(r * 4 + blk) * 32] = d;
                                }
                            }
                        }
                    }
                }
            }

            if (!diverged) {
                float raw0 = RV0[17], raw1 = RV0[18], raw2 = RV0[19];
                float raw3 = RV0[20], raw4 = RV0[21], raw5 = RV0[22];
                if (step_ov || !is_finite_f32(raw0) || !is_finite_f32(raw1) || !is_finite_f32(raw2)
                    || !is_finite_f32(raw3) || !is_finite_f32(raw4) || !is_finite_f32(raw5)
                    || !is_finite_f32(S[0]) || !is_finite_f32(S[1]) || !is_finite_f32(S[2]) || !is_finite_f32(S[3])) {
                    diverged = true;
                    ep_ret = HT_DIV_PENALTY;
                } else {
                    float act[6] = {
                        clampf(raw0, -1.0f, 1.0f), clampf(raw1, -1.0f, 1.0f), clampf(raw2, -1.0f, 1.0f),
                        clampf(raw3, -1.0f, 1.0f), clampf(raw4, -1.0f, 1.0f), clampf(raw5, -1.0f, 1.0f)
                    };
                    if (clear_vs) {
                        ht_clear_vsu(RV0, wp, S, uses_vhi, uses_u);
                        #pragma unroll
                        for (int k = 0; k < 6; ++k) prev_act[k] = 0.0f;
                    } else {
                        #pragma unroll
                        for (int k = 0; k < 6; ++k) prev_act[k] = act[k];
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
                        ep_ret = HT_DIV_PENALTY;
                    } else {
                        ep_ret += rew;
                        prev_rew = rew;
                    }
                }
            }
        }
        if (active) {
            out_ep_returns[(size_t)lid * (size_t)episodes + (size_t)ep] = diverged ? HT_DIV_PENALTY : ep_ret;
        }
    }

    float best_rk = 0.0f;
    if (k_live > 0) {
        if constexpr (FAST_EVOLVE) {
            for (int l = 0; l < 32; ++l) {
                float l_num = 0.0f;
                float l_den = 0.0f;
                for (int k = 0; k < k_live; ++k) {
                    float fk = 0.0f;
                    float rk = ht_wmma_offdiag_eff_rank_life(ht_mat_ptr(g_mem_mat, slot, k, l), PL, lane, fk);
                    if (fk > 1.0e-4f && rk > 0.0f) {
                        l_num = fmaf(fk, rk, l_num);
                        l_den += fk;
                    }
                }
                if (lane == l) best_rk = (l_den > 1.0e-4f) ? (l_num / l_den) : 0.0f;
            }
        } else {
            float l_num = 0.0f;
            float l_den = 0.0f;
            for (int k = 0; k < k_live; ++k) {
                float fk = 0.0f;
                float rk = ht_scalar_offdiag_eff_rank(ht_mat_ptr(g_mem_mat, slot, k, lane), fk);
                if (fk > 1.0e-4f && rk > 0.0f) {
                    l_num = fmaf(fk, rk, l_num);
                    l_den += fk;
                }
            }
            best_rk = (l_den > 1.0e-4f) ? (l_num / l_den) : 0.0f;
        }
    }
    if (active) {
        out_life_ranks[lid] = diverged ? 0.0f : best_rk;
    }
}

extern "C" __global__ __launch_bounds__(32, 4) void hc_ht32_evolve_kernel(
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
    uint4* __restrict__ wp = g_mem_nonmat + (size_t)slot * (size_t)(HT_NONMAT_U4_PER_LIFE * 32) + lane;

    while (true) {
        if (lane == 0) s_qidx = atomicAdd(g_work_idx, 1);
        __syncthreads();
        int qidx = s_qidx;
        if (qidx >= total_waves) break;
        int global_wave = g_wave_order[qidx];
        hc_ht32_run_wave<true>(
            g_prog, g_nops, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
            wp, g_mem_mat, out_ep_returns, out_life_ranks, PL,
            slot, global_wave, lane, B_lives, lives_per_org, episodes, ep_len, pgs_iters, 0
        );
    }
}

extern "C" __global__ __launch_bounds__(32, 4) void hc_ht32_ablation_kernel(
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
    const int wg = blockIdx.x;
    const int global_wave = chunk_wave_offset + wg;
    uint4* __restrict__ wp = g_mem_nonmat + (size_t)wg * (size_t)(HT_NONMAT_U4_PER_LIFE * 32) + lane;
    hc_ht32_run_wave<false>(
        g_prog, g_nops, life_seeds, reset_qpos, reset_qvel, life_reset_stride,
        wp, g_mem_mat, out_ep_returns, out_life_ranks, PL,
        wg, global_wave, lane, B_lives, lives_per_org, episodes, ep_len, pgs_iters, ablation_mode
    );
}
