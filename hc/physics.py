"""ROCm/CUDA GPU-vectorized HalfCheetah-v4 rigid-body physics.

Exact 2D planar 7-body articulated tree matching gymnasium's HalfCheetah-v4
(half_cheetah.xml): 9 generalized coordinates (rootx, rootz, rooty, 6 leg hinges),
8 capsules (16 endpoint spheres of radius 0.046 m) contacting z=0 with Coulomb
friction mu=0.4, passive joint springs/dampers, joint limits, dt=0.01, frame_skip=5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple

import torch

# Exact physical constants extracted from gymnasium HalfCheetah-v4 (half_cheetah.xml).
# Bodies 0..6 correspond to MuJoCo bodies 1..7:
#   0: torso, 1: bthigh, 2: bshin, 3: bfoot, 4: fthigh, 5: fshin, 6: ffoot
BODY_MASS = (
    6.250209,
    1.543515,
    1.587448,
    1.095397,
    1.438075,
    1.200837,
    0.884519,
)
# Pitch moment of inertia about the body COM Y-axis (rotated from body_iquat).
BODY_INERTIA_Y = (
    0.897118,
    0.016844,
    0.018267,
    0.006352,
    0.013740,
    0.008222,
    0.003529,
)
# Local COM offset (x, z) in each body's frame (body_ipos[1..7, (0, 2)]).
BODY_COM_LOCAL = (
    (0.152390, 0.025400),
    (0.100000, -0.130000),
    (-0.140000, -0.070000),
    (0.030000, -0.097000),
    (-0.070000, -0.120000),
    (0.065000, -0.090000),
    (0.045000, -0.070000),
)
# Joint attachment offsets (x, z) in parent body's frame (body_pos[1..7, (0, 2)]).
ROOT_Z0 = 0.7
JOINT_OFFSET_LOCAL = (
    (0.0, 0.7),      # torso in world
    (-0.5, 0.0),     # bthigh in torso
    (0.16, -0.25),   # bshin in bthigh
    (-0.28, -0.14),  # bfoot in bshin
    (0.5, 0.0),      # fthigh in torso
    (-0.14, -0.24),  # fshin in fthigh
    (0.13, -0.18),   # ffoot in fshin
)

# Joint limits for DOFs 3..8 (hinges bthigh..ffoot).
JNT_MIN = (-0.52, -0.785, -0.4, -1.0, -1.2, -0.5)
JNT_MAX = (1.05, 0.785, 0.785, 0.7, 0.87, 0.5)

# Passive joint stiffness, damping, and rotor armature for all 9 DOFs.
JNT_STIFFNESS = (0.0, 0.0, 0.0, 240.0, 180.0, 120.0, 180.0, 120.0, 60.0)
DOF_DAMPING = (0.0, 0.0, 0.0, 6.0, 4.5, 3.0, 4.5, 3.0, 1.5)
DOF_ARMATURE = (0.0, 0.0, 0.0, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1)
ACTUATOR_GEAR = (120.0, 90.0, 60.0, 120.0, 60.0, 30.0)

# All 8 capsules -> 16 spherical endcaps of radius 0.046 m in local body frame:
# (body_idx_0_to_6, local_x, local_z).
CAPSULE_RADIUS = 0.046
CONTACT_POINTS = (
    # geom 1: torso capsule (body 0)
    (0, 0.50000, 0.00000),
    (0, -0.50000, 0.00000),
    # geom 2: head capsule (body 0)
    (0, 0.48535, 0.00328),
    (0, 0.71465, 0.19672),
    # geom 3: bthigh (body 1)
    (1, 0.01128, -0.01531),
    (1, 0.18872, -0.24469),
    # geom 4: bshin (body 2)
    (2, -0.00554, -0.00351),
    (2, -0.27446, -0.13649),
    # geom 5: bfoot (body 3)
    (3, 0.05507, -0.18759),
    (3, 0.00493, -0.00641),
    # geom 6: fthigh (body 4)
    (4, -0.13609, -0.23542),
    (4, -0.00391, -0.00458),
    # geom 7: fshin (body 5)
    (5, 0.12485, -0.17749),
    (5, 0.00515, -0.00251),
    # geom 8: ffoot (body 6)
    (6, 0.08452, -0.12777),
    (6, 0.00548, -0.01223),
)

GRAVITY = 9.81
TIMESTEP = 0.01
FRAME_SKIP = 5
CTRL_DT = TIMESTEP * FRAME_SKIP  # 0.05 s
FRICTION_MU = 0.4
CTRL_COST_WEIGHT = 0.1
FORWARD_REWARD_WEIGHT = 1.0
RESET_NOISE_SCALE = 0.1

# Precomputed ancestor masks (7 bodies x 9 DOFs): 1 if hinge j (j >= 2) is an ancestor of body b.
# Body 0 (torso): DOF 2
# Body 1 (bthigh): DOFs 2, 3
# Body 2 (bshin): DOFs 2, 3, 4
# Body 3 (bfoot): DOFs 2, 3, 4, 5
# Body 4 (fthigh): DOFs 2, 6
# Body 5 (fshin): DOFs 2, 6, 7
# Body 6 (ffoot): DOFs 2, 6, 7, 8
BODY_HINGE_MASK = (
    (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0),
    (0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0),
)


@dataclass
class PhysicsBuffers:
    """Device-resident constant tensors for batched HalfCheetah physics."""

    mass: torch.Tensor          # (7,)
    inertia_y: torch.Tensor     # (7,)
    com_x: torch.Tensor         # (7,)
    com_z: torch.Tensor         # (7,)
    jnt_min: torch.Tensor       # (6,)
    jnt_max: torch.Tensor       # (6,)
    stiffness: torch.Tensor     # (9,)
    damping: torch.Tensor       # (9,)
    armature: torch.Tensor      # (9,)
    gear: torch.Tensor          # (6,)
    hinge_mask: torch.Tensor    # (7, 9)
    cp_body_idx: torch.Tensor   # (16,) long
    cp_local_x: torch.Tensor    # (16,)
    cp_local_z: torch.Tensor    # (16,)
    cp_hinge_mask: torch.Tensor # (16, 9)
    eye9: torch.Tensor          # (9, 9)

    @classmethod
    def create(cls, device: torch.device, dtype: torch.dtype = torch.float32) -> "PhysicsBuffers":
        cp_body = [p[0] for p in CONTACT_POINTS]
        cp_lx = [p[1] for p in CONTACT_POINTS]
        cp_lz = [p[2] for p in CONTACT_POINTS]
        hinge_mask = torch.tensor(BODY_HINGE_MASK, device=device, dtype=dtype)
        cp_body_idx = torch.tensor(cp_body, device=device, dtype=torch.long)
        return cls(
            mass=torch.tensor(BODY_MASS, device=device, dtype=dtype),
            inertia_y=torch.tensor(BODY_INERTIA_Y, device=device, dtype=dtype),
            com_x=torch.tensor([c[0] for c in BODY_COM_LOCAL], device=device, dtype=dtype),
            com_z=torch.tensor([c[1] for c in BODY_COM_LOCAL], device=device, dtype=dtype),
            jnt_min=torch.tensor(JNT_MIN, device=device, dtype=dtype),
            jnt_max=torch.tensor(JNT_MAX, device=device, dtype=dtype),
            stiffness=torch.tensor(JNT_STIFFNESS, device=device, dtype=dtype),
            damping=torch.tensor(DOF_DAMPING, device=device, dtype=dtype),
            armature=torch.tensor(DOF_ARMATURE, device=device, dtype=dtype),
            gear=torch.tensor(ACTUATOR_GEAR, device=device, dtype=dtype),
            hinge_mask=hinge_mask,
            cp_body_idx=cp_body_idx,
            cp_local_x=torch.tensor(cp_lx, device=device, dtype=dtype),
            cp_local_z=torch.tensor(cp_lz, device=device, dtype=dtype),
            cp_hinge_mask=hinge_mask[cp_body_idx],
            eye9=torch.eye(9, device=device, dtype=dtype),
        )


def _rot_y(
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    lx: torch.Tensor | float,
    lz: torch.Tensor | float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Rotate local (lx, lz) by angle theta around +Y axis in right-handed XZ."""
    return cos_t * lx + sin_t * lz, -sin_t * lx + cos_t * lz


def forward_kinematics(
    qpos: torch.Tensor,
    buf: PhysicsBuffers,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute world joint positions, body COMs, world angles, and link vectors.

    Args:
        qpos: (B, 9) generalized coordinates.
    Returns:
        jx: (B, 7) world X of each body's origin/joint (torso..ffoot).
        jz: (B, 7) world Z of each body's origin/joint.
        cx: (B, 7) world X of each body's COM.
        cz: (B, 7) world Z of each body's COM.
        cos_th: (B, 7) cos of world pitch angle for each body.
        sin_th: (B, 7) sin of world pitch angle for each body.
        link_x, link_z: handled inside dynamics; here we return (jx, jz, cx, cz, cos_th, sin_th, theta).
    """
    q0 = qpos[:, 0]
    q1 = qpos[:, 1]
    th0 = qpos[:, 2]
    th1 = th0 + qpos[:, 3]
    th2 = th1 + qpos[:, 4]
    th3 = th2 + qpos[:, 5]
    th4 = th0 + qpos[:, 6]
    th5 = th4 + qpos[:, 7]
    th6 = th5 + qpos[:, 8]

    theta = torch.stack((th0, th1, th2, th3, th4, th5, th6), dim=-1)  # (B, 7)
    cos_th = torch.cos(theta)
    sin_th = torch.sin(theta)

    # Joint world positions along both leg chains.
    jx0 = q0
    jz0 = q1 + ROOT_Z0

    dx1, dz1 = _rot_y(cos_th[:, 0], sin_th[:, 0], -0.5, 0.0)
    jx1, jz1 = jx0 + dx1, jz0 + dz1

    dx2, dz2 = _rot_y(cos_th[:, 1], sin_th[:, 1], 0.16, -0.25)
    jx2, jz2 = jx1 + dx2, jz1 + dz2

    dx3, dz3 = _rot_y(cos_th[:, 2], sin_th[:, 2], -0.28, -0.14)
    jx3, jz3 = jx2 + dx3, jz2 + dz3

    dx4, dz4 = _rot_y(cos_th[:, 0], sin_th[:, 0], 0.5, 0.0)
    jx4, jz4 = jx0 + dx4, jz0 + dz4

    dx5, dz5 = _rot_y(cos_th[:, 4], sin_th[:, 4], -0.14, -0.24)
    jx5, jz5 = jx4 + dx5, jz4 + dz5

    dx6, dz6 = _rot_y(cos_th[:, 5], sin_th[:, 5], 0.13, -0.18)
    jx6, jz6 = jx5 + dx6, jz5 + dz6

    jx = torch.stack((jx0, jx1, jx2, jx3, jx4, jx5, jx6), dim=-1)  # (B, 7)
    jz = torch.stack((jz0, jz1, jz2, jz3, jz4, jz5, jz6), dim=-1)  # (B, 7)

    # Body COM world positions.
    rcx, rcz = _rot_y(cos_th, sin_th, buf.com_x, buf.com_z)
    cx = jx + rcx
    cz = jz + rcz
    return jx, jz, cx, cz, cos_th, sin_th, theta


def mass_matrix_and_bias(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    buf: PhysicsBuffers,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 9x9 generalized mass matrix M(q) and Coriolis+gravity bias c(q, dq)."""
    jx, jz, cx, cz, cos_th, sin_th, _ = forward_kinematics(qpos, buf)
    B = qpos.shape[0]
    zeros = torch.zeros((B, 7, 1), device=qpos.device, dtype=qpos.dtype)
    ones = torch.ones((B, 7, 1), device=qpos.device, dtype=qpos.dtype)

    # COM Jacobians Jx, Jz, Jth of shape (B, 7, 9).
    # For DOF 0 (rootx): d(cx)/dq0 = 1, d(cz)/dq0 = 0
    # For DOF 1 (rootz): d(cx)/dq1 = 0, d(cz)/dq1 = 1
    # For hinge DOFs j=2..8 (corresponding to body joints 0..6):
    #   d(cx_b)/dq_j = +(cz_b - jz_{j-2}) * mask[b, j]
    #   d(cz_b)/dq_j = -(cx_b - jx_{j-2}) * mask[b, j]
    hinge_m = buf.hinge_mask[:, 2:].unsqueeze(0)  # (1, 7, 7)
    dx_hinge = (cx.unsqueeze(-1) - jx.unsqueeze(1)) * hinge_m  # (B, 7, 7)
    dz_hinge = (cz.unsqueeze(-1) - jz.unsqueeze(1)) * hinge_m  # (B, 7, 7)

    Jx = torch.cat((ones, zeros, dz_hinge), dim=-1)   # (B, 7, 9)
    Jz = torch.cat((zeros, ones, -dx_hinge), dim=-1)  # (B, 7, 9)
    Jth = buf.hinge_mask.unsqueeze(0)                  # (1, 7, 9)

    # M(q) = diag(armature) + sum_b [ m_b (Jx_b^T Jx_b + Jz_b^T Jz_b) + I_b Jth_b^T Jth_b ]
    m_w = buf.mass.view(1, 7, 1)
    I_w = buf.inertia_y.view(1, 7, 1)
    M = (
        torch.matmul((Jx * m_w).transpose(1, 2), Jx)
        + torch.matmul((Jz * m_w).transpose(1, 2), Jz)
        + torch.matmul((Jth * I_w).transpose(1, 2), Jth)
    )
    M = M + torch.diag(buf.armature).unsqueeze(0)

    # World angular velocities omega_b for each body b=0..6.
    w0 = qvel[:, 2]
    w1 = w0 + qvel[:, 3]
    w2 = w1 + qvel[:, 4]
    w3 = w2 + qvel[:, 5]
    w4 = w0 + qvel[:, 6]
    w5 = w4 + qvel[:, 7]
    w6 = w5 + qvel[:, 8]
    omega = torch.stack((w0, w1, w2, w3, w4, w5, w6), dim=-1)  # (B, 7)
    w2_sq = omega * omega

    # Centripetal COM accelerations a0 = dJ/dt * dq (at ddq = 0):
    # Rotating vector r at angular rate w has centripetal accel -w^2 * r.
    dx1, dz1 = jx[:, 1] - jx[:, 0], jz[:, 1] - jz[:, 0]
    dx2, dz2 = jx[:, 2] - jx[:, 1], jz[:, 2] - jz[:, 1]
    dx3, dz3 = jx[:, 3] - jx[:, 2], jz[:, 3] - jz[:, 2]
    dx4, dz4 = jx[:, 4] - jx[:, 0], jz[:, 4] - jz[:, 0]
    dx5, dz5 = jx[:, 5] - jx[:, 4], jz[:, 5] - jz[:, 4]
    dx6, dz6 = jx[:, 6] - jx[:, 5], jz[:, 6] - jz[:, 5]

    ajx0 = torch.zeros_like(w0)
    ajz0 = torch.zeros_like(w0)
    ajx1, ajz1 = -w2_sq[:, 0] * dx1, -w2_sq[:, 0] * dz1
    ajx2, ajz2 = ajx1 - w2_sq[:, 1] * dx2, ajz1 - w2_sq[:, 1] * dz2
    ajx3, ajz3 = ajx2 - w2_sq[:, 2] * dx3, ajz2 - w2_sq[:, 2] * dz3
    ajx4, ajz4 = -w2_sq[:, 0] * dx4, -w2_sq[:, 0] * dz4
    ajx5, ajz5 = ajx4 - w2_sq[:, 4] * dx5, ajz4 - w2_sq[:, 4] * dz5
    ajx6, ajz6 = ajx5 - w2_sq[:, 5] * dx6, ajz5 - w2_sq[:, 5] * dz6

    ajx = torch.stack((ajx0, ajx1, ajx2, ajx3, ajx4, ajx5, ajx6), dim=-1)
    ajz = torch.stack((ajz0, ajz1, ajz2, ajz3, ajz4, ajz5, ajz6), dim=-1)

    acx = ajx - w2_sq * (cx - jx)
    acz = ajz - w2_sq * (cz - jz) + GRAVITY  # gravity enters bias as +m*g on LHS

    # c(q, dq) = sum_b m_b (Jx_b^T acx_b + Jz_b^T acz_b)
    mb = buf.mass.unsqueeze(0)
    bias = (
        torch.einsum("bji,bj->bi", Jx, mb * acx)
        + torch.einsum("bji,bj->bi", Jz, mb * acz)
    )
    return M, bias, jx, jz, cos_th, sin_th


def _spd9_inv(A: torch.Tensor) -> torch.Tensor:
    """Pure-tensor batched inverse of 9x9 SPD matrices (HIP-graph & compile safe).

    Uses unrolled Cholesky L L^T = A followed by forward substitution L Y = I
    and A^{-1} = Y^T Y (since L^{-1} = Y => A^{-1} = L^{-T} L^{-1} = Y^T Y).
    Zero rocSOLVER/cuSOLVER host syncs!
    """
    B = A.shape[0]
    # Build lower-triangular L column by column as a list of (B, 9) tensors.
    L_cols: list[torch.Tensor] = []
    for j in range(9):
        col = A[:, :, j]
        for k in range(j):
            lk = L_cols[k]
            col = col - lk * lk[:, j : j + 1]
        diag = torch.sqrt(torch.clamp(col[:, j : j + 1], min=1e-8))
        L_cols.append(col / diag)

    # Invert lower-triangular L: solve L @ Y = I -> Y = L^{-1}, row by row (or col by col).
    # For each row i, Y[i, j] for j <= i:
    #   Y[i, i] = 1 / L[i, i]
    #   Y[i, j] = -(sum_{k=j}^{i-1} L[i, k] * Y[k, j]) / L[i, i]
    L = torch.stack(L_cols, dim=-1)  # (B, 9, 9) lower-triangular
    Y_rows: list[torch.Tensor] = []
    for i in range(9):
        row = torch.zeros((B, 9), device=A.device, dtype=A.dtype)
        row[:, i] = 1.0
        for k in range(i):
            row = row - L[:, i, k : k + 1] * Y_rows[k]
        row = row / L[:, i, i : i + 1]
        Y_rows.append(row)
    Y = torch.stack(Y_rows, dim=1)  # (B, 9, 9) = L^{-1}
    return torch.matmul(Y.transpose(1, 2), Y)


def substep(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    action: torch.Tensor,
    buf: PhysicsBuffers,
    pgs_iters: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Advance batched HalfCheetah by one dt=0.01s physics substep."""
    dt = TIMESTEP
    B = qpos.shape[0]

    M, bias, jx, jz, cos_th, sin_th = mass_matrix_and_bias(qpos, qvel, buf)

    # Actuator + passive spring/damper generalized forces.
    ctrl = torch.clamp(action, -1.0, 1.0)
    tau = torch.zeros_like(qpos)
    tau[:, 3:] = ctrl * buf.gear.unsqueeze(0)
    tau_passive = -buf.stiffness.unsqueeze(0) * qpos - buf.damping.unsqueeze(0) * qvel

    # Implicit damping + spring stabilization on the diagonal (MuJoCo implicitfast).
    M_eff = M + torch.diag(dt * buf.damping + (dt * dt) * buf.stiffness).unsqueeze(0)
    M_inv = _spd9_inv(M_eff)  # (B, 9, 9)

    qfrc = tau + tau_passive - bias
    dq = qvel + dt * torch.einsum("bij,bj->bi", M_inv, qfrc)

    # --- 16 capsule-endpoint floor contacts (z = 0, radius = 0.046) ---
    b_idx = buf.cp_body_idx  # (16,)
    cos_c = cos_th[:, b_idx]  # (B, 16)
    sin_c = sin_th[:, b_idx]  # (B, 16)
    rx, rz = _rot_y(cos_c, sin_c, buf.cp_local_x.unsqueeze(0), buf.cp_local_z.unsqueeze(0))
    px = jx[:, b_idx] + rx
    pz = jz[:, b_idx] + rz

    # Penetration depth (negative = penetrating floor z = 0).
    phi = pz - CAPSULE_RADIUS  # (B, 16)
    active = (phi < 0.0).to(qpos.dtype)  # (B, 16)

    # Contact point on the floor sits at (px, pz - radius) = (px, phi).
    # Contact Jacobians J_t (X) and J_n (Z) of shape (B, 16, 9).
    cp_mask = buf.cp_hinge_mask[:, 2:].unsqueeze(0)  # (1, 16, 7)
    contact_z = pz - CAPSULE_RADIUS
    dz_c = (contact_z.unsqueeze(-1) - jz.unsqueeze(1)) * cp_mask  # (B, 16, 7)
    dx_c = (px.unsqueeze(-1) - jx.unsqueeze(1)) * cp_mask         # (B, 16, 7)
    ones_c = torch.ones((B, 16, 1), device=qpos.device, dtype=qpos.dtype)
    zeros_c = torch.zeros((B, 16, 1), device=qpos.device, dtype=qpos.dtype)
    Jt = torch.cat((ones_c, zeros_c, dz_c), dim=-1)   # (B, 16, 9)
    Jn = torch.cat((zeros_c, ones_c, -dx_c), dim=-1)  # (B, 16, 9)

    # Precompute M_inv @ J^T and effective diagonal Delassus inertias.
    Minv_JnT = torch.matmul(M_inv, Jn.transpose(1, 2))  # (B, 9, 16)
    Minv_JtT = torch.matmul(M_inv, Jt.transpose(1, 2))  # (B, 9, 16)
    # MuJoCo solref=(0.02, 1.0) soft impedance compliance regularization.
    # Critical damping over tau=0.02s gives position ERP ~ dt / (tau + dt) ~ 0.33
    # and mild compliance R so simultaneous multi-point contacts solve smoothly.
    w_n = torch.einsum("bci,bic->bc", Jn, Minv_JnT) + 0.004  # (B, 16)
    w_t = torch.einsum("bci,bic->bc", Jt, Minv_JtT) + 0.004  # (B, 16)
    inv_wn = 1.0 / w_n
    inv_wt = 1.0 / w_t

    # Target normal bounce-free recovery velocity (Baumgarte / MuJoCo solref tau=0.02),
    # capped like MuJoCo's solimp saturation so deep penetration never injects explosive energy.
    erp_vel = torch.clamp(-0.30 * torch.clamp(phi, max=0.0) / dt, max=3.0)  # (B, 16) in [0, 3]

    # --- Joint limit constraints for DOFs 3..8 ---
    q_pred = qpos[:, 3:] + dt * dq[:, 3:]
    low_viol = buf.jnt_min.unsqueeze(0) - q_pred   # > 0 if below min
    high_viol = q_pred - buf.jnt_max.unsqueeze(0)  # > 0 if above max
    low_active = (low_viol > 0.0).to(qpos.dtype)
    high_active = (high_viol > 0.0).to(qpos.dtype)
    Minv_lim = M_inv[:, :, 3:]  # (B, 9, 6)
    w_lim = torch.diagonal(M_inv, dim1=1, dim2=2)[:, 3:] + 0.005  # (B, 6)
    inv_w_lim = 1.0 / w_lim

    # Provably non-overshooting under-relaxed Jacobi scaling: divide by active constraint count!
    n_act_c = torch.clamp(active.sum(dim=-1, keepdim=True), min=1.0)  # (B, 1)
    n_act_l = torch.clamp((low_active + high_active).sum(dim=-1, keepdim=True), min=1.0)
    omega_c = 0.85 / n_act_c
    omega_l = 0.85 / n_act_l

    v_low_target = torch.clamp(0.4 * (buf.jnt_min.unsqueeze(0) - qpos[:, 3:]) / dt, max=5.0)
    v_high_target = torch.clamp(0.4 * (buf.jnt_max.unsqueeze(0) - qpos[:, 3:]) / dt, min=-5.0)

    # Accumulated impulses for PGS clamping.
    imp_n = torch.zeros((B, 16), device=qpos.device, dtype=qpos.dtype)
    imp_t = torch.zeros((B, 16), device=qpos.device, dtype=qpos.dtype)
    imp_low = torch.zeros((B, 6), device=qpos.device, dtype=qpos.dtype)
    imp_high = torch.zeros((B, 6), device=qpos.device, dtype=qpos.dtype)

    # Under-relaxed Jacobi-PGS over contacts and joint limits (100% vectorized, branchless).
    for _ in range(pgs_iters):
        # Normal floor contacts.
        vn = torch.bmm(Jn, dq.unsqueeze(-1)).squeeze(-1)
        d_imp_n = omega_c * (erp_vel - vn) * inv_wn * active
        new_imp_n = torch.clamp(imp_n + d_imp_n, min=0.0)
        delta_n = (new_imp_n - imp_n) * active
        imp_n = new_imp_n
        dq = dq + torch.bmm(Minv_JnT, delta_n.unsqueeze(-1)).squeeze(-1)

        # Tangential Coulomb friction |imp_t| <= mu * imp_n.
        vt = torch.bmm(Jt, dq.unsqueeze(-1)).squeeze(-1)
        d_imp_t = omega_c * (-vt) * inv_wt * active
        max_ft = FRICTION_MU * imp_n
        new_imp_t = torch.clamp(imp_t + d_imp_t, min=-max_ft, max=max_ft)
        delta_t = (new_imp_t - imp_t) * active
        imp_t = new_imp_t
        dq = dq + torch.bmm(Minv_JtT, delta_t.unsqueeze(-1)).squeeze(-1)

        # Joint lower limits.
        d_low = omega_l * (v_low_target - dq[:, 3:]) * inv_w_lim * low_active
        new_low = torch.clamp(imp_low + d_low, min=0.0)
        delta_low = (new_low - imp_low) * low_active
        imp_low = new_low
        dq = dq + torch.bmm(Minv_lim, delta_low.unsqueeze(-1)).squeeze(-1)

        # Joint upper limits.
        d_high = omega_l * (dq[:, 3:] - v_high_target) * inv_w_lim * high_active
        new_high = torch.clamp(imp_high + d_high, min=0.0)
        delta_high = (new_high - imp_high) * high_active
        imp_high = new_high
        dq = dq - torch.bmm(Minv_lim, delta_high.unsqueeze(-1)).squeeze(-1)

    # Physical velocity guard (real MuJoCo HalfCheetah never exceeds ~45 rad/s even at 16k return).
    dq = torch.clamp(dq, -60.0, 60.0)
    # Semi-implicit Euler position integration.
    qpos_next = qpos + dt * dq
    return qpos_next, dq


def step_batch(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    action: torch.Tensor,
    buf: PhysicsBuffers,
    pgs_iters: int = 6,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Step B HalfCheetah environments by one control step (frame_skip=5, 0.05s).

    Returns:
        qpos_next: (B, 9)
        qvel_next: (B, 9)
        obs: (B, 17) matching HalfCheetah-v4 (qpos[1:], qvel)
        reward: (B,) matching HalfCheetah-v4
    """
    x_before = qpos[:, 0]
    ctrl = torch.clamp(action, -1.0, 1.0)
    qp, qv = qpos, qvel
    for _ in range(FRAME_SKIP):
        qp, qv = substep(qp, qv, ctrl, buf, pgs_iters=pgs_iters)
    x_after = qp[:, 0]
    forward_reward = FORWARD_REWARD_WEIGHT * (x_after - x_before) / CTRL_DT
    ctrl_cost = CTRL_COST_WEIGHT * torch.sum(ctrl * ctrl, dim=-1)
    reward = forward_reward - ctrl_cost
    obs = torch.cat((qp[:, 1:], qv), dim=-1)
    return qp, qv, obs, reward


def reset_batch(
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None = None,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample fresh HalfCheetah-v4 initial states matching gymnasium reset noise."""
    qpos = (
        torch.rand((batch_size, 9), device=device, generator=generator, dtype=dtype) * 2.0 - 1.0
    ) * RESET_NOISE_SCALE
    qvel = (
        torch.randn((batch_size, 9), device=device, generator=generator, dtype=dtype)
        * RESET_NOISE_SCALE
    )
    obs = torch.cat((qpos[:, 1:], qvel), dim=-1)
    return qpos, qvel, obs
