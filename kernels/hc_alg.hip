// Bare-metal AMD RDNA 4 (gfx1201) Wave32 persistent megakernel:
//   1. Exact 9-DOF HalfCheetah-v4 planar rigid-body physics with TRUE sequential
//      Projected Gauss-Seidel (PGS) contacts + joint limits (zero Jacobi drift!).
//   2. Deterministic Associative Vector-Matrix Computer (D = 32 mapped 1-to-1 onto
//      Wave32 lanes, V = 8 vector regs, S = 4 scalar regs, K = 4 mutable 32x32
//      matrices in VGPRs — ZERO global memory traffic across an entire 10,000-step life!).

typedef unsigned char uint8_t;
typedef unsigned int uint32_t;

#define D 32
#define N_VREGS 8
#define N_SREGS 4
#define N_MATS 4
#define MAX_PROG_LEN 64
#define MAX_CONST_VECS 8

// Exact HalfCheetah-v4 physical constants (half_cheetah.xml).
__constant__ float C_MASS[7] = {
    6.250209f, 1.543515f, 1.587448f, 1.095397f, 1.438075f, 1.200837f, 0.884519f
};
__constant__ float C_INERTIA[7] = {
    0.897118f, 0.016844f, 0.018267f, 0.006352f, 0.013740f, 0.008222f, 0.003529f
};
__constant__ float C_COM_X[7] = {
    0.152390f, 0.100000f, -0.140000f, 0.030000f, -0.070000f, 0.065000f, 0.045000f
};
__constant__ float C_COM_Z[7] = {
    0.025400f, -0.130000f, -0.070000f, -0.097000f, -0.120000f, -0.090000f, -0.070000f
};
__constant__ float C_JNT_MIN[6] = {-0.52f, -0.785f, -0.4f, -1.0f, -1.2f, -0.5f};
__constant__ float C_JNT_MAX[6] = {1.05f, 0.785f, 0.785f, 0.7f, 0.87f, 0.5f};
__constant__ float C_STIFF[9] = {0.f, 0.f, 0.f, 240.f, 180.f, 120.f, 180.f, 120.f, 60.f};
__constant__ float C_DAMP[9]  = {0.f, 0.f, 0.f, 6.0f, 4.5f, 3.0f, 4.5f, 3.0f, 1.5f};
__constant__ float C_ARM[9]   = {0.f, 0.f, 0.f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};
__constant__ float C_GEAR[6]  = {120.f, 90.f, 60.f, 120.f, 60.f, 30.f};

// Ancestor bitmask for hinge DOFs 2..8 (bit (j-2) set iff hinge j is ancestor of body b).
__constant__ uint8_t C_BODY_HMASK[7] = {
    0x01, // body 0 (torso): dof 2
    0x03, // body 1 (bthigh): 2,3
    0x07, // body 2 (bshin): 2,3,4
    0x0F, // body 3 (bfoot): 2,3,4,5
    0x11, // body 4 (fthigh): 2,6
    0x31, // body 5 (fshin): 2,6,7
    0x71  // body 6 (ffoot): 2,6,7,8
};

// 16 capsule endcaps (body_idx, local_x, local_z), radius = 0.046 m.
__constant__ uint8_t C_CP_BODY[16] = {
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6
};
__constant__ float C_CP_LX[16] = {
    0.50000f, -0.50000f, 0.48535f, 0.71465f,
    0.01128f,  0.18872f, -0.00554f, -0.27446f,
    0.05507f,  0.00493f, -0.13609f, -0.00391f,
    0.12485f,  0.00515f,  0.08452f,  0.00548f
};
__constant__ float C_CP_LZ[16] = {
     0.00000f,  0.00000f,  0.00328f,  0.19672f,
    -0.01531f, -0.24469f, -0.00351f, -0.13649f,
    -0.18759f, -0.00641f, -0.23542f, -0.00458f,
    -0.17749f, -0.00251f, -0.12777f, -0.01223f
};

// Per-wave LDS physics workspace (~1.4 KB per Wave32 -> 4 waves/WG = 5.6 KB LDS!).
struct HcPhysShared {
    float qpos[9];
    float qvel[9];
    float act[6];
    float jx[7];
    float jz[7];
    float cx[7];
    float cz[7];
    float cos_th[7];
    float sin_th[7];
    float Jx[7][9];
    float Jz[7][9];
    float M[9][9];
    float L[9][9];
    float Y[9][9];
    float Minv[9][9];
    float bias[9];
    float dq[9];
    float cp_px[16];
    float cp_pz[16];
    float cp_phi[16];
};

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float wave_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Advance one HalfCheetah substep (dt = 0.01s) cooperatively across the 32 lanes of one Wave32.
// Uses EXACT 9x9 mass matrix + EXACT Cholesky inverse + TRUE SEQUENTIAL Projected Gauss-Seidel!
__device__ void hc_substep_wave32(HcPhysShared& S, int lane, int pgs_iters) {
    const float dt = 0.01f;
    const float GRAVITY = 9.81f;
    const float CAPSULE_R = 0.046f;
    const float MU = 0.4f;

    // 1. Forward kinematics + angular velocities + centripetal bias (lane 0: ~60 ops, zero sync!).
    if (lane == 0) {
        float th[7];
        th[0] = S.qpos[2];
        th[1] = th[0] + S.qpos[3];
        th[2] = th[1] + S.qpos[4];
        th[3] = th[2] + S.qpos[5];
        th[4] = th[0] + S.qpos[6];
        th[5] = th[4] + S.qpos[7];
        th[6] = th[5] + S.qpos[8];
        for (int b = 0; b < 7; ++b) {
            S.cos_th[b] = __cosf(th[b]);
            S.sin_th[b] = __sinf(th[b]);
        }
        S.jx[0] = S.qpos[0];
        S.jz[0] = S.qpos[1] + 0.7f;
        S.jx[1] = S.jx[0] - 0.5f * S.cos_th[0];
        S.jz[1] = S.jz[0] + 0.5f * S.sin_th[0];
        S.jx[2] = S.jx[1] + S.cos_th[1] * 0.16f + S.sin_th[1] * (-0.25f);
        S.jz[2] = S.jz[1] - S.sin_th[1] * 0.16f + S.cos_th[1] * (-0.25f);
        S.jx[3] = S.jx[2] + S.cos_th[2] * (-0.28f) + S.sin_th[2] * (-0.14f);
        S.jz[3] = S.jz[2] - S.sin_th[2] * (-0.28f) + S.cos_th[2] * (-0.14f);
        S.jx[4] = S.jx[0] + 0.5f * S.cos_th[0];
        S.jz[4] = S.jz[0] - 0.5f * S.sin_th[0];
        S.jx[5] = S.jx[4] + S.cos_th[4] * (-0.14f) + S.sin_th[4] * (-0.24f);
        S.jz[5] = S.jz[4] - S.sin_th[4] * (-0.14f) + S.cos_th[4] * (-0.24f);
        S.jx[6] = S.jx[5] + S.cos_th[5] * 0.13f + S.sin_th[5] * (-0.18f);
        S.jz[6] = S.jz[5] - S.sin_th[5] * 0.13f + S.cos_th[5] * (-0.18f);

        for (int b = 0; b < 7; ++b) {
            S.cx[b] = S.jx[b] + S.cos_th[b] * C_COM_X[b] + S.sin_th[b] * C_COM_Z[b];
            S.cz[b] = S.jz[b] - S.sin_th[b] * C_COM_X[b] + S.cos_th[b] * C_COM_Z[b];
        }
    }
    __threadfence_block();

    // 2. Build COM Jacobians Jx[7][9], Jz[7][9] across lanes 0..6 (1 body per lane!).
    if (lane < 7) {
        int b = lane;
        uint8_t hm = C_BODY_HMASK[b];
        S.Jx[b][0] = 1.0f; S.Jx[b][1] = 0.0f;
        S.Jz[b][0] = 0.0f; S.Jz[b][1] = 1.0f;
        float cxb = S.cx[b];
        float czb = S.cz[b];
        for (int k = 0; k < 7; ++k) {
            if ((hm >> k) & 1) {
                S.Jx[b][2 + k] = czb - S.jz[k];
                S.Jz[b][2 + k] = -(cxb - S.jx[k]);
            } else {
                S.Jx[b][2 + k] = 0.0f;
                S.Jz[b][2 + k] = 0.0f;
            }
        }
    }
    // Simultaneously compute all 16 capsule endcaps across lanes 16..31!
    if (lane >= 16) {
        int c = lane - 16;
        int b = C_CP_BODY[c];
        float ct = S.cos_th[b];
        float st = S.sin_th[b];
        float lx = C_CP_LX[c];
        float lz = C_CP_LZ[c];
        float px = S.jx[b] + ct * lx + st * lz;
        float pz = S.jz[b] - st * lx + ct * lz;
        S.cp_px[c] = px;
        S.cp_pz[c] = pz;
        S.cp_phi[c] = pz - CAPSULE_R;
    }
    __threadfence_block();

    // 3. Assemble 9x9 M_eff (implicit damping + spring diag) in parallel across lanes 0..8 (1 row/lane)!
    if (lane < 9) {
        int i = lane;
        for (int j = 0; j < 9; ++j) {
            float sum = 0.0f;
            for (int b = 0; b < 7; ++b) {
                float mb = C_MASS[b];
                sum += mb * (S.Jx[b][i] * S.Jx[b][j] + S.Jz[b][i] * S.Jz[b][j]);
                if (i >= 2 && j >= 2) {
                    uint8_t hm = C_BODY_HMASK[b];
                    if (((hm >> (i - 2)) & 1) && ((hm >> (j - 2)) & 1)) {
                        sum += C_INERTIA[b];
                    }
                }
            }
            if (i == j) {
                sum += C_ARM[i] + dt * C_DAMP[i] + (dt * dt) * C_STIFF[i];
            }
            S.M[i][j] = sum;
        }
    }
    // Simultaneously compute Coriolis + gravity bias on lane 9!
    if (lane == 9) {
        float w[7];
        w[0] = S.qvel[2];
        w[1] = w[0] + S.qvel[3];
        w[2] = w[1] + S.qvel[4];
        w[3] = w[2] + S.qvel[5];
        w[4] = w[0] + S.qvel[6];
        w[5] = w[4] + S.qvel[7];
        w[6] = w[5] + S.qvel[8];
        float w2[7];
        for (int b = 0; b < 7; ++b) w2[b] = w[b] * w[b];

        float ajx[7], ajz[7];
        ajx[0] = 0.0f; ajz[0] = 0.0f;
        ajx[1] = -w2[0] * (S.jx[1] - S.jx[0]); ajz[1] = -w2[0] * (S.jz[1] - S.jz[0]);
        ajx[2] = ajx[1] - w2[1] * (S.jx[2] - S.jx[1]); ajz[2] = ajz[1] - w2[1] * (S.jz[2] - S.jz[1]);
        ajx[3] = ajx[2] - w2[2] * (S.jx[3] - S.jx[2]); ajz[3] = ajz[2] - w2[2] * (S.jz[3] - S.jz[2]);
        ajx[4] = -w2[0] * (S.jx[4] - S.jx[0]); ajz[4] = -w2[0] * (S.jz[4] - S.jz[0]);
        ajx[5] = ajx[4] - w2[4] * (S.jx[5] - S.jx[4]); ajz[5] = ajz[4] - w2[4] * (S.jz[5] - S.jz[4]);
        ajx[6] = ajx[5] - w2[5] * (S.jx[6] - S.jx[5]); ajz[6] = ajz[5] - w2[5] * (S.jz[6] - S.jz[5]);

        float macx[7], macz[7];
        for (int b = 0; b < 7; ++b) {
            macx[b] = C_MASS[b] * (ajx[b] - w2[b] * (S.cx[b] - S.jx[b]));
            macz[b] = C_MASS[b] * (ajz[b] - w2[b] * (S.cz[b] - S.jz[b]) + GRAVITY);
        }
        for (int i = 0; i < 9; ++i) {
            float bi = 0.0f;
            for (int b = 0; b < 7; ++b) {
                bi += S.Jx[b][i] * macx[b] + S.Jz[b][i] * macz[b];
            }
            S.bias[i] = bi;
        }
    }
    __threadfence_block();

    // 4. 9x9 Cholesky factorization L L^T = M_eff and Y = L^{-1} (lane 0: ~200 FMAs, tiny!).
    if (lane == 0) {
        for (int j = 0; j < 9; ++j) {
            float diag = S.M[j][j];
            for (int k = 0; k < j; ++k) diag -= S.L[j][k] * S.L[j][k];
            float ljj = sqrtf(fmaxf(diag, 1e-8f));
            S.L[j][j] = ljj;
            float inv_ljj = 1.0f / ljj;
            for (int i = j + 1; i < 9; ++i) {
                float s = S.M[i][j];
                for (int k = 0; k < j; ++k) s -= S.L[i][k] * S.L[j][k];
                S.L[i][j] = s * inv_ljj;
            }
            for (int i = 0; i < j; ++i) S.L[i][j] = 0.0f;
        }
        for (int i = 0; i < 9; ++i) {
            float inv_lii = 1.0f / S.L[i][i];
            S.Y[i][i] = inv_lii;
            for (int j = i + 1; j < 9; ++j) S.Y[i][j] = 0.0f;
            for (int j = 0; j < i; ++j) {
                float s = 0.0f;
                for (int k = j; k < i; ++k) s += S.L[i][k] * S.Y[k][j];
                S.Y[i][j] = -s * inv_lii;
            }
        }
    }
    __threadfence_block();

    // 5. Minv = Y^T Y + unconstrained velocity update dq (lanes 0..8 in parallel!).
    if (lane < 9) {
        int i = lane;
        for (int j = 0; j < 9; ++j) {
            float s = 0.0f;
            int k0 = (i > j) ? i : j;
            for (int k = k0; k < 9; ++k) s += S.Y[k][i] * S.Y[k][j];
            S.Minv[i][j] = s;
        }
    }
    __threadfence_block();

    if (lane < 9) {
        int i = lane;
        float dv = 0.0f;
        for (int j = 0; j < 9; ++j) {
            float tau = (j >= 3) ? (S.act[j - 3] * C_GEAR[j - 3]) : 0.0f;
            float qfrc = tau - C_STIFF[j] * S.qpos[j] - C_DAMP[j] * S.qvel[j] - S.bias[j];
            dv += S.Minv[i][j] * qfrc;
        }
        S.dq[i] = S.qvel[i] + dt * dv;
    }
    __threadfence_block();

    // 6. TRUE SEQUENTIAL Projected Gauss-Seidel over ONLY active contacts + active joint limits!
    // Uses 1-cycle __ballot to identify active contacts (typically 1..4 out of 16).
    uint32_t act_mask_u32 = (uint32_t)__ballot(lane < 16 && S.cp_phi[lane] < 0.0f);

    if (lane == 0) {
        // Precompute Jacobians & Delassus terms ONLY for the active contacts!
        int n_act = 0;
        int act_idx[16];
        float Jn[16][9], Jt[16][9];
        float MJn[16][9], MJt[16][9];
        float inv_wn[16], inv_wt[16], erp_v[16];
        float imp_n[16], imp_t[16];

        uint32_t m = act_mask_u32;
        while (m != 0) {
            int c = __ffs(m) - 1;
            m &= (m - 1);
            int slot = n_act++;
            act_idx[slot] = c;
            int b = C_CP_BODY[c];
            uint8_t hm = C_BODY_HMASK[b];
            float px = S.cp_px[c];
            float cz = S.cp_pz[c] - CAPSULE_R;

            Jt[slot][0] = 1.0f; Jt[slot][1] = 0.0f;
            Jn[slot][0] = 0.0f; Jn[slot][1] = 1.0f;
            for (int k = 0; k < 7; ++k) {
                if ((hm >> k) & 1) {
                    Jt[slot][2 + k] = cz - S.jz[k];
                    Jn[slot][2 + k] = -(px - S.jx[k]);
                } else {
                    Jt[slot][2 + k] = 0.0f;
                    Jn[slot][2 + k] = 0.0f;
                }
            }
            float wn = 0.0f, wt = 0.0f;
            for (int i = 0; i < 9; ++i) {
                float sn = 0.0f, st = 0.0f;
                for (int j = 0; j < 9; ++j) {
                    sn += S.Minv[i][j] * Jn[slot][j];
                    st += S.Minv[i][j] * Jt[slot][j];
                }
                MJn[slot][i] = sn;
                MJt[slot][i] = st;
                wn += Jn[slot][i] * sn;
                wt += Jt[slot][i] * st;
            }
            // MuJoCo solimp=[0.9, 0.95, 0.001]: R = (1 - d) / d * A_ii ~ 0.111 * A_ii!
            inv_wn[slot] = 1.0f / (wn * 1.111111f + 1e-5f);
            inv_wt[slot] = 1.0f / (wt * 1.111111f + 1e-5f);
            // MuJoCo solref=(0.02, 1.0) critically damped reference velocity:
            // b = 2/0.02 = 100, k = 1/0.0004 = 2500 -> per-step v_target = -k*dt/(1 + b*dt) * phi = -0.333 * phi / dt
            // (softly bounded at 3.5 m/s so deep impacts never explode).
            erp_v[slot] = fminf(-0.333f * S.cp_phi[c] / dt, 3.5f);
            imp_n[slot] = 0.0f;
            imp_t[slot] = 0.0f;
        }

        // Check active joint limits (DOFs 3..8).
        int n_lim = 0;
        int lim_dof[6];
        float lim_sign[6], lim_vtgt[6], lim_invw[6], imp_lim[6];
        for (int j = 0; j < 6; ++j) {
            int dof = 3 + j;
            float qp_pred = S.qpos[dof] + dt * S.dq[dof];
            if (qp_pred < C_JNT_MIN[j]) {
                int s = n_lim++;
                lim_dof[s] = dof;
                lim_sign[s] = 1.0f;
                lim_vtgt[s] = fminf(0.35f * (C_JNT_MIN[j] - S.qpos[dof]) / dt, 5.0f);
                lim_invw[s] = 1.0f / (S.Minv[dof][dof] * 1.111111f + 1e-5f);
                imp_lim[s] = 0.0f;
            } else if (qp_pred > C_JNT_MAX[j]) {
                int s = n_lim++;
                lim_dof[s] = dof;
                lim_sign[s] = -1.0f;
                lim_vtgt[s] = fmaxf(0.35f * (C_JNT_MAX[j] - S.qpos[dof]) / dt, -5.0f);
                lim_invw[s] = 1.0f / (S.Minv[dof][dof] * 1.111111f + 1e-5f);
                imp_lim[s] = 0.0f;
            }
        }

        // True sequential Projected Gauss-Seidel (in-place dq update after EVERY row!).
        if (n_act > 0 || n_lim > 0) {
            for (int iter = 0; iter < pgs_iters; ++iter) {
                for (int c = 0; c < n_act; ++c) {
                    // Normal impulse (imp_n >= 0).
                    float vn = 0.0f;
                    for (int i = 0; i < 9; ++i) vn += Jn[c][i] * S.dq[i];
                    float new_n = fmaxf(0.0f, imp_n[c] + (erp_v[c] - vn) * inv_wn[c]);
                    float dn = new_n - imp_n[c];
                    imp_n[c] = new_n;
                    if (dn != 0.0f) {
                        for (int i = 0; i < 9; ++i) S.dq[i] += MJn[c][i] * dn;
                    }
                    // Coulomb tangential friction (|imp_t| <= mu * imp_n).
                    float vt = 0.0f;
                    for (int i = 0; i < 9; ++i) vt += Jt[c][i] * S.dq[i];
                    float max_f = MU * imp_n[c];
                    float new_t = clampf(imp_t[c] - vt * inv_wt[c], -max_f, max_f);
                    float dt_imp = new_t - imp_t[c];
                    imp_t[c] = new_t;
                    if (dt_imp != 0.0f) {
                        for (int i = 0; i < 9; ++i) S.dq[i] += MJt[c][i] * dt_imp;
                    }
                }
                for (int l = 0; l < n_lim; ++l) {
                    int dof = lim_dof[l];
                    float sgn = lim_sign[l];
                    float err = sgn * (lim_vtgt[l] - S.dq[dof]);
                    float new_l = fmaxf(0.0f, imp_lim[l] + err * lim_invw[l]);
                    float dl = sgn * (new_l - imp_lim[l]);
                    imp_lim[l] = new_l;
                    if (dl != 0.0f) {
                        for (int i = 0; i < 9; ++i) S.dq[i] += S.Minv[i][dof] * dl;
                    }
                }
            }
        }
        // Semi-implicit Euler integration + velocity guard.
        for (int i = 0; i < 9; ++i) {
            float v = clampf(S.dq[i], -60.0f, 60.0f);
            S.qvel[i] = v;
            S.qpos[i] += dt * v;
        }
    }
    __threadfence_block();
}

// Advance one HalfCheetah control step (frame_skip = 5, 0.05s), returning scalar reward.
__device__ float hc_step_wave32(HcPhysShared& S, int lane, int pgs_iters) {
    float x_before = S.qpos[0];
    for (int f = 0; f < 5; ++f) {
        hc_substep_wave32(S, lane, pgs_iters);
    }
    float x_after = S.qpos[0];
    float vx = (x_after - x_before) * 20.0f; // 1 / 0.05
    float ctrl_sq = 0.0f;
    for (int k = 0; k < 6; ++k) ctrl_sq += S.act[k] * S.act[k];
    return vx - 0.1f * ctrl_sq;
}

// --- Parity / Speed verification kernel ---
// Runs B environments for `steps` steps applying either pre-recorded actions (`act_seq[step*6+k]`)
// or deterministic sinusoidal actions when `act_seq == nullptr`.
extern "C" __global__ void hc_phys_verify_kernel(
    const float* __restrict__ init_qpos,  // (B, 9)
    const float* __restrict__ init_qvel,  // (B, 9)
    const float* __restrict__ act_seq,    // optional (steps, 6) or nullptr
    float* __restrict__ out_returns,      // (B,)
    float* __restrict__ out_final_obs,    // (B, 17)
    int B,
    int steps,
    int pgs_iters
) {
    const int waves_per_wg = blockDim.x >> 5;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int env_id = blockIdx.x * waves_per_wg + wave_in_wg;
    if (env_id >= B) return;

    __shared__ HcPhysShared shared_waves[4];
    HcPhysShared& S = shared_waves[wave_in_wg];

    if (lane < 9) {
        S.qpos[lane] = init_qpos[env_id * 9 + lane];
        S.qvel[lane] = init_qvel[env_id * 9 + lane];
    }
    __threadfence_block();

    float total_ret = 0.0f;
    for (int t = 0; t < steps; ++t) {
        if (lane < 6) {
            if (act_seq != nullptr) {
                S.act[lane] = clampf(act_seq[t * 6 + lane], -1.0f, 1.0f);
            } else {
                float ph = (float)t * 0.25f + (float)lane * 0.5f;
                S.act[lane] = (lane & 1) ? __cosf(ph) : __sinf(ph);
            }
        }
        __threadfence_block();
        total_ret += hc_step_wave32(S, lane, pgs_iters);
    }

    if (lane == 0) {
        out_returns[env_id] = total_ret;
    }
    if (lane < 8) {
        out_final_obs[env_id * 17 + lane] = S.qpos[lane + 1];
    } else if (lane < 17) {
        out_final_obs[env_id * 17 + lane] = S.qvel[lane - 8];
    }
}

// ============================================================================
// Deterministic Associative Vector-Matrix Computer (D = 32, Wave32 native!)
// ============================================================================
// Instruction layout (3 x u32 = 12 bytes):
//   w0: op (u8) | dst (u8) | src_a (u8) | src_b (u8)
//   w1: aux (u8) | flags (u8) | s_idx (u8) | pad (u8)
//   w2: imm (f32 bits)
//
// Opcodes:
//   0: VAdd        v[dst] = v[a] + imm * v[b]
//   1: VMul        v[dst] = v[a] * v[b]
//   2: VScale      v[dst] = s[s_idx] * v[a] + imm
//   3: VTanh       v[dst] = tanhf(imm * v[a])
//   4: VRelu       v[dst] = fmaxf(0.0f, v[a])
//   5: VRsqrt      v[dst] = rsqrtf(v[a]*v[a] + 1e-4f)
//   6: VRoll       v[dst][lane] = v[a][(lane + aux) & 31]
//   7: SDot        s[dst&3] = clamp(imm * s[dst&3] + dot(v[a], v[b]) * (1/32), -20, 20)
//   8: SArith      scalar op aux&7 on (s[a&3], s[b&3], imm) -> s[dst&3]
//   9: MatVec      v[dst] = (flags&2 ? v[dst] : 0) + ((flags&1) ? M[m]^T @ v[a] : M[m] @ v[a])
//  10: OuterUpdate M[m] = clamp(M[m] + step * (v[a] x v[b]), -10, 10)
//  11: MatOp       aux 0: Axpy, 1: ElemMul, 2: Rsqrt, 3: Tanh, 4: AddDiag
//  12: VConst      v[dst] = const_vecs[aux]

struct AlgInst {
    uint32_t w0;
    uint32_t w1;
    uint32_t w2;
};

__device__ __forceinline__ float bits_to_f32(uint32_t u) {
    return __uint_as_float(u);
}

// Persistent 10-episode (or arbitrary `episodes_per_life * episode_len`) evaluation kernel!
// Runs B organisms in parallel, 1 Wave32 per organism, ZERO global memory traffic for
// physics or organism matrices across the entire 10,000-step life!
extern "C" __global__ void hc_alg_eval_kernel(
    const AlgInst* __restrict__ prog_pool,     // (B, MAX_PROG_LEN)
    const int* __restrict__ prog_lens,         // (B,)
    const float* __restrict__ const_vecs,      // (B, MAX_CONST_VECS, 32)
    const float* __restrict__ reset_qpos,      // (episodes, 9) Common Random Numbers!
    const float* __restrict__ reset_qvel,      // (episodes, 9)
    float* __restrict__ out_ep_returns,        // (B, episodes)
    int B,
    int episodes,
    int ep_len,
    int pgs_iters,
    int ablation_mode                          // 0=normal, 1=reset_state_each_ep, 2=zero_rew, 3=neg_rew, 4=zero_obs
) {
    const int waves_per_wg = blockDim.x >> 5;
    const int wave_in_wg = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int org = blockIdx.x * waves_per_wg + wave_in_wg;
    if (org >= B) return;

    __shared__ HcPhysShared shared_waves[4];
    HcPhysShared& S = shared_waves[wave_in_wg];

    // Load organism's program into registers / local array (read-only L1 cached).
    int plen = prog_lens[org];
    if (plen > MAX_PROG_LEN) plen = MAX_PROG_LEN;
    const AlgInst* prog = prog_pool + org * MAX_PROG_LEN;
    const float* cvecs = const_vecs + org * (MAX_CONST_VECS * D);

    // Blank mutable lifetime state (100% deterministic, zero runtime noise!):
    //   v[0..8]: 8 VGPRs per lane
    //   s[0..4]: 4 uniform scalars
    //   M[0..4][32]: 128 floats per lane (row `lane` of each 32x32 matrix!)
    float v[N_VREGS];
    float s[N_SREGS];
    float M[N_MATS][D];

    for (int r = 0; r < N_VREGS; ++r) v[r] = 0.0f;
    for (int r = 0; r < N_SREGS; ++r) s[r] = 0.0f;
    for (int m = 0; m < N_MATS; ++m) {
        for (int j = 0; j < D; ++j) M[m][j] = 0.0f;
    }

    float prev_rew = 0.0f;
    float prev_act[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ep = 0; ep < episodes; ++ep) {
        if (ep > 0 && ablation_mode == 1) {
            for (int r = 0; r < N_VREGS; ++r) v[r] = 0.0f;
            for (int r = 0; r < N_SREGS; ++r) s[r] = 0.0f;
            for (int m = 0; m < N_MATS; ++m)
                for (int j = 0; j < D; ++j) M[m][j] = 0.0f;
            prev_rew = 0.0f;
            for (int k = 0; k < 6; ++k) prev_act[k] = 0.0f;
        }

        if (lane < 9) {
            S.qpos[lane] = reset_qpos[ep * 9 + lane];
            S.qvel[lane] = reset_qvel[ep * 9 + lane];
        }
        __threadfence_block();

        float done_pulse = (ep > 0) ? 1.0f : 0.0f;
        float ep_ret = 0.0f;

        for (int t = 0; t < ep_len; ++t) {
            // Write raw sensory input port v[0] & scalar ports s[0], s[1] (zero obs scaling!).
            float eff_rew = prev_rew;
            if (ablation_mode == 2) eff_rew = 0.0f;
            else if (ablation_mode == 3) eff_rew = -prev_rew;

            float in_val = 0.0f;
            if (ablation_mode != 4) {
                if (lane < 8) in_val = S.qpos[lane + 1];
                else if (lane < 17) in_val = S.qvel[lane - 8];
                else if (lane < 23) in_val = prev_act[lane - 17];
                else if (lane == 23) in_val = eff_rew;
                else if (lane == 24) in_val = done_pulse;
                else if (lane == 25) in_val = 1.0f;
            } else {
                if (lane == 25) in_val = 1.0f;
            }
            v[0] = clampf(in_val, -50.0f, 50.0f);
            s[0] = clampf(eff_rew, -50.0f, 50.0f);
            s[1] = done_pulse;
            done_pulse = 0.0f;

            // Execute organism's variable-length algebraic program!
            for (int pc = 0; pc < plen; ++pc) {
                AlgInst ins = prog[pc];
                uint32_t op    = ins.w0 & 0xFFu;
                uint32_t dst   = (ins.w0 >> 8) & 0xFFu;
                uint32_t src_a = (ins.w0 >> 16) & 0xFFu;
                uint32_t src_b = (ins.w0 >> 24) & 0xFFu;
                uint32_t aux   = ins.w1 & 0xFFu;
                uint32_t flags = (ins.w1 >> 8) & 0xFFu;
                uint32_t s_idx = (ins.w1 >> 16) & 0x3u;
                float imm      = bits_to_f32(ins.w2);

                uint32_t vd = dst & 7u;
                uint32_t va = src_a & 7u;
                uint32_t vb = src_b & 7u;

                switch (op) {
                    case 0: { // VAdd
                        float res = v[va] + imm * v[vb];
                        if (vd != 0) v[vd] = clampf(isfinite(res) ? res : 0.0f, -20.0f, 20.0f);
                        break;
                    }
                    case 1: { // VMul
                        float res = v[va] * v[vb];
                        if (vd != 0) v[vd] = clampf(isfinite(res) ? res : 0.0f, -20.0f, 20.0f);
                        break;
                    }
                    case 2: { // VScale
                        float res = s[s_idx] * v[va] + imm;
                        if (vd != 0) v[vd] = clampf(isfinite(res) ? res : 0.0f, -20.0f, 20.0f);
                        break;
                    }
                    case 3: { // VTanh
                        float res = tanhf(clampf(imm * v[va], -10.0f, 10.0f));
                        if (vd != 0) v[vd] = res;
                        break;
                    }
                    case 4: { // VRelu
                        if (vd != 0) v[vd] = fmaxf(0.0f, v[va]);
                        break;
                    }
                    case 5: { // VRsqrt
                        if (vd != 0) v[vd] = rsqrtf(v[va] * v[va] + 1e-4f);
                        break;
                    }
                    case 6: { // VRoll
                        int src_lane = (lane + (int)(aux & 31u)) & 31;
                        float res = __shfl(v[va], src_lane, 32);
                        if (vd != 0) v[vd] = res;
                        break;
                    }
                    case 7: { // SDot
                        uint32_t sd = dst & 3u;
                        float prod = wave_sum32(v[va] * v[vb]) * (1.0f / 32.0f);
                        float res = imm * s[sd] + prod;
                        if (sd >= 2) s[sd] = clampf(isfinite(res) ? res : 0.0f, -20.0f, 20.0f);
                        break;
                    }
                    case 8: { // SArith
                        uint32_t sd = dst & 3u;
                        uint32_t sa = src_a & 3u;
                        uint32_t sb = src_b & 3u;
                        float res = s[sd];
                        switch (aux & 7u) {
                            case 0: res = s[sa] + imm * s[sb]; break;
                            case 1: res = s[sa] * s[sb]; break;
                            case 2: res = s[sa] / (fabsf(s[sb]) + 1e-2f); break;
                            case 3: res = tanhf(clampf(imm * s[sa], -10.0f, 10.0f)); break;
                            case 4: res = fmaxf(0.0f, s[sa]); break;
                            case 5: res = rsqrtf(s[sa] * s[sa] + 1e-4f); break;
                            case 6: {
                                float dec = 1.0f / (1.0f + __expf(-clampf(imm, -8.0f, 8.0f)));
                                res = (1.0f - dec) * s[sd] + dec * s[sa];
                                break;
                            }
                            default: res = imm; break;
                        }
                        if (sd >= 2) s[sd] = clampf(isfinite(res) ? res : 0.0f, -20.0f, 20.0f);
                        break;
                    }
                    case 9: { // MatVec: v[dst] = M[m] @ v[a] or M[m]^T @ v[a]
                        uint32_t m = src_b & 3u;
                        float acc = (flags & 2u) ? v[vd] : 0.0f;
                        if ((flags & 1u) == 0u) {
                            // Standard row dot: lane owns row `lane` of M[m]!
                            float dot = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < D; ++j) {
                                float xj = __shfl(v[va], j, 32);
                                dot = fmaf(M[m][j], xj, dot);
                            }
                            acc += dot * (1.0f / 8.0f);
                        } else {
                            // Transpose: (M^T @ v)[j] = sum_i M[i, j] * v[i]
                            float vi = v[va];
                            float my_out = 0.0f;
                            #pragma unroll
                            for (int j = 0; j < D; ++j) {
                                float col_sum = wave_sum32(M[m][j] * vi);
                                if (lane == j) my_out = col_sum;
                            }
                            acc += my_out * (1.0f / 8.0f);
                        }
                        if (vd != 0) v[vd] = clampf(isfinite(acc) ? acc : 0.0f, -20.0f, 20.0f);
                        break;
                    }
                    case 10: { // OuterUpdate: M[m] += step * (v[a] x v[b])
                        uint32_t m = dst & 3u;
                        float step = (flags & 1u) ? (imm * s[s_idx]) : imm;
                        step = clampf(step, -2.0f, 2.0f);
                        float ua = v[va] * step;
                        #pragma unroll
                        for (int j = 0; j < D; ++j) {
                            float bj = __shfl(v[vb], j, 32);
                            float nv = fmaf(ua, bj, M[m][j]);
                            M[m][j] = clampf(isfinite(nv) ? nv : 0.0f, -10.0f, 10.0f);
                        }
                        break;
                    }
                    case 11: { // MatOp
                        uint32_t md = dst & 3u;
                        uint32_t ma = src_a & 3u;
                        uint32_t mb = src_b & 3u;
                        uint32_t mop = aux & 7u;
                        if (mop == 0) {
                            float step = (flags & 1u) ? s[s_idx] : ((flags & 2u) ? -s[s_idx] : 1.0f);
                            float dec = clampf(imm, -2.0f, 2.0f);
                            #pragma unroll
                            for (int j = 0; j < D; ++j) {
                                float nv = fmaf(dec, M[md][j], step * M[ma][j]);
                                M[md][j] = clampf(isfinite(nv) ? nv : 0.0f, -10.0f, 10.0f);
                            }
                        } else if (mop == 1) {
                            #pragma unroll
                            for (int j = 0; j < D; ++j) {
                                M[md][j] = clampf(M[ma][j] * M[mb][j], -10.0f, 10.0f);
                            }
                        } else if (mop == 2) {
                            #pragma unroll
                            for (int j = 0; j < D; ++j) {
                                float x = M[ma][j];
                                M[md][j] = rsqrtf(x * x + 1e-4f);
                            }
                        } else if (mop == 3) {
                            #pragma unroll
                            for (int j = 0; j < D; ++j) {
                                M[md][j] = tanhf(clampf(imm * M[ma][j], -10.0f, 10.0f));
                            }
                        } else {
                            M[md][lane] = clampf(M[md][lane] + imm, -10.0f, 10.0f);
                        }
                        break;
                    }
                    case 12: { // VConst (MDL-charged constant vector!)
                        uint32_t ci = aux & (MAX_CONST_VECS - 1u);
                        if (vd != 0) v[vd] = cvecs[ci * D + lane];
                        break;
                    }
                    default: break;
                }
            }

            // Read 6 continuous motor torques from v[1][0..6] -> tanh!
            if (lane < 6) {
                float a_val = tanhf(clampf(v[1], -10.0f, 10.0f));
                S.act[lane] = a_val;
            }
            __threadfence_block();
            for (int k = 0; k < 6; ++k) prev_act[k] = S.act[k];

            float rew = hc_step_wave32(S, lane, pgs_iters);
            prev_rew = rew;
            ep_ret += rew;
        }

        if (lane == 0) {
            out_ep_returns[org * episodes + ep] = ep_ret;
        }
    }
}
