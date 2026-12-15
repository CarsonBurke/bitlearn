"""ROCm/CUDA GPU-vectorized Pure Bilinear Self-Routing Field Computer for HalfCheetah.

Direct GPU port of bitlearn's `origin/CarsonBurke/universal-substrate`
(`src/field/mod.rs`):
  - Unified writable field `field[0..N_CELLS] in R^8` (default 256 cells) +
    `P` active self-routing particles `particles[0..P] in R^8` (default 4).
  - Zero separate code vs RAM vs weights vs plasticity vs gates vs activations
    vs critics vs optimizers.
  - One shared pure bilinear map per particle rule (`16 x 41 = 656` floats):
      `[s'_p, deposit] = W_0 + W_s*s_p + W_a*a + W_b*b + W_ab*(a*b) + W_sa*(s_p*a)`
    with `CLAMP = 5.0`, `POS_SCALE = 4.0`, smooth `ring_lerp` reads/deposits,
    and conservation of state on all unaddressed field cells.
  - Raw HalfCheetah sensory boundary injected into `field[0..4]` (17 obs, 6 prev_act,
    prev_rew, prev_done, 1.0); 6 motor torques read directly from `particles[0, 2:8]`
    (channels 0..1 are pointer velocities `CH_ADDR_A`, `CH_ADDR_B`, leaving exactly
    6 channels for HalfCheetah's 6 actuators—zero extra readout weights!).
  - Exact biological evolution from `src/field/mod.rs`:
      * `random_diverse` inside stable spectral disk (`diag in [0.50, 0.98]`)
      * Neutral gene duplication (`duplicate_rule` / `delete_rule`, up to `MAX_RULES=4`)
      * Collapse-free fixed log-uniform multi-scale `mutate_bio` (`[0.001, 0.10]`)
      * Channel-level exon crossover (`crossover_channels`)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field as dc_field
from typing import List, Tuple

import numpy as np
import torch

D = 8
CLAMP = 5.0
POS_SCALE = 4.0

CH_ADDR_A = 0
CH_ADDR_B = 1
# Channels 2..8 of particle 0 directly emit HalfCheetah's 6 continuous torques.

N_INPUTS = 5 * D       # 40: s_p, a, b, a*b, s_p*a
STRIDE = 1 + N_INPUTS  # 41: bias + 40 features
N_OUTPUTS = 2 * D      # 16: s'_p (0..8), deposit (8..16)
N_PARAMS = N_OUTPUTS * STRIDE  # 656
MAX_RULES = 4


@dataclass
class FieldLayout:
    n_cells: int = 256       # must be power of 2 for fast ring bitmask
    n_particles: int = 4     # active self-routing particles per env
    steps_per_env: int = 2   # bilinear computer ticks per HalfCheetah control step


@dataclass
class FieldGenome:
    """Purely continuous bilinear field genome (`1..=MAX_RULES` rules x 656 floats)."""

    # Each rule is shape (STRIDE, N_OUTPUTS) = (41, 16) float32 for direct GPU matmul:
    # feat (..., 41) @ W (41, 16) -> out (..., 16).
    rules: List[np.ndarray]
    particle_rule: List[int] = dc_field(default_factory=list)

    @property
    def n_rules(self) -> int:
        return len(self.rules)

    @classmethod
    def scaled_identity(cls, diag: float = 1.0) -> "FieldGenome":
        w = np.zeros((STRIDE, N_OUTPUTS), dtype=np.float32)
        for o in range(D):
            w[1 + o, o] = float(diag)
        return cls(rules=[w], particle_rule=[])

    @classmethod
    def random_diverse(cls, rng: np.random.Generator) -> "FieldGenome":
        """Match src/field/mod.rs::random_diverse: spectral diag in [0.50, 0.98] + sparse seed."""
        diag = float(rng.uniform(0.50, 0.98))
        g = cls.scaled_identity(diag)
        k = int(rng.integers(4, 17))
        flat = g.rules[0].reshape(-1)
        idxs = rng.integers(0, N_PARAMS, size=k)
        noise = rng.standard_normal(k).astype(np.float32) * 0.05
        for idx, n in zip(idxs, noise):
            flat[idx] = float(np.clip(flat[idx] + n, -20.0, 20.0))
        return g

    def clone(self) -> "FieldGenome":
        return FieldGenome(
            rules=[r.copy() for r in self.rules],
            particle_rule=list(self.particle_rule),
        )

    def resolved_particle_rules(self, n_particles: int) -> List[int]:
        nr = len(self.rules)
        if not self.particle_rule:
            return [0] * n_particles
        return [self.particle_rule[p % len(self.particle_rule)] % nr for p in range(n_particles)]

    def duplicate_rule(self, n_particles: int, rng: np.random.Generator) -> None:
        """100% neutral gene duplication (exact bit-for-bit identical dynamics at birth)."""
        if len(self.rules) >= MAX_RULES or n_particles < 2:
            return
        nr = len(self.rules)
        if len(self.particle_rule) < n_particles:
            old = list(self.particle_rule)
            self.particle_rule = [
                (old[i % len(old)] % nr) if old else 0 for i in range(n_particles)
            ]
        src = int(rng.integers(0, nr))
        new_id = nr
        self.rules.append(self.rules[src].copy())
        src_pts = [i for i in range(n_particles) if (self.particle_rule[i] % nr) == src]
        if len(src_pts) >= 2:
            split = int(rng.integers(1, len(src_pts)))
            chosen = src_pts[:split] if rng.random() < 0.5 else src_pts[split:]
            for idx in chosen:
                self.particle_rule[idx] = new_id
        elif len(src_pts) == 1:
            self.particle_rule[src_pts[0]] = new_id

    def delete_rule(self, rng: np.random.Generator) -> None:
        if len(self.rules) <= 1:
            return
        victim = int(rng.integers(0, len(self.rules)))
        self.rules.pop(victim)
        new_nr = len(self.rules)
        fallback = int(rng.integers(0, new_nr))
        for i, r in enumerate(self.particle_rule):
            if r == victim:
                self.particle_rule[i] = fallback
            elif r > victim:
                self.particle_rule[i] = (r - 1) % new_nr
            else:
                self.particle_rule[i] = r % new_nr

    def mutate_bio(self, n_particles: int, rng: np.random.Generator) -> "FieldGenome":
        """Exact port of src/field/mod.rs::mutate_bio (collapse-free multi-scale)."""
        out = self.clone()
        p_struct = float(rng.random())
        if p_struct < 0.03 and len(out.rules) < MAX_RULES:
            out.duplicate_rule(n_particles, rng)
        elif p_struct < 0.04 and len(out.rules) > 1:
            out.delete_rule(rng)
        elif p_struct < 0.09 and len(out.rules) > 1 and n_particles > 0:
            if len(out.particle_rule) < n_particles:
                out.particle_rule = out.resolved_particle_rules(n_particles)
            c = int(rng.integers(0, n_particles))
            out.particle_rule[c] = int(rng.integers(0, len(out.rules)))

        # Fixed log-uniform step scale in [0.001, 0.10] (immune to mutator collapse).
        step_scale = math.exp(float(rng.uniform(-6.907_755, -2.302_585)))
        r_idx = int(rng.integers(0, len(out.rules)))
        rule = out.rules[r_idx]
        if rng.random() < 0.7:
            u = max(1e-4, float(rng.random()))
            k = max(1, min(16, int(math.floor(1.0 / (u * u)))))
            flat = rule.reshape(-1)
            idxs = rng.integers(0, N_PARAMS, size=k)
            noise = rng.standard_normal(k).astype(np.float32) * step_scale
            for idx, n in zip(idxs, noise):
                flat[idx] = float(np.clip(flat[idx] + n, -20.0, 20.0))
        else:
            scale = step_scale / math.sqrt(float(N_PARAMS))
            rule[:] = np.clip(
                rule + rng.standard_normal(rule.shape).astype(np.float32) * scale,
                -20.0,
                20.0,
            )
        return out

    def crossover_channels(self, other: "FieldGenome", rng: np.random.Generator) -> "FieldGenome":
        """Channel-level exon crossover: pairs channel k's local s'_k and deposit_k."""
        rules = []
        for r_idx, my_r in enumerate(self.rules):
            oth_r = other.rules[r_idx % len(other.rules)]
            child_r = np.empty_like(my_r)
            for k in range(D):
                src = my_r if rng.random() < 0.5 else oth_r
                child_r[:, k] = src[:, k]
                child_r[:, D + k] = src[:, D + k]
            rules.append(child_r)
        return FieldGenome(rules=rules, particle_rule=list(self.particle_rule))

    def to_dict(self) -> dict:
        return {
            "rules": [r.tolist() for r in self.rules],
            "particle_rule": list(self.particle_rule),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "FieldGenome":
        return cls(
            rules=[np.asarray(r, dtype=np.float32) for r in d["rules"]],
            particle_rule=list(d.get("particle_rule", [])),
        )


def pack_field_population(
    genomes: List[FieldGenome],
    n_particles: int,
    lanes: int,
    device: torch.device,
) -> torch.Tensor:
    """Pack per-particle bilinear rules for all (N * M) envs into one tensor `(B, P, 41, 16)`.

    Pre-indexing each particle's rule on host turns the GPU step into ONE pure
    dense batched matmul with zero indirect rule lookups on GPU!
    """
    N = len(genomes)
    w_np = np.empty((N, n_particles, STRIDE, N_OUTPUTS), dtype=np.float32)
    for i, g in enumerate(genomes):
        pr = g.resolved_particle_rules(n_particles)
        for p in range(n_particles):
            w_np[i, p] = g.rules[pr[p]]
    w_t = torch.from_numpy(w_np).to(device)  # (N, P, 41, 16)
    # Broadcast across M lanes -> (N, M, P, 41, 16) -> (B, P, 41, 16).
    return w_t.unsqueeze(1).expand(N, lanes, n_particles, STRIDE, N_OUTPUTS).reshape(
        N * lanes, n_particles, STRIDE, N_OUTPUTS
    ).contiguous()


def inject_hc_boundary(
    field: torch.Tensor,     # (B, N_CELLS, 8)
    obs: torch.Tensor,       # (B, 17)
    prev_act: torch.Tensor,  # (B, 6)
    prev_rew: torch.Tensor,  # (B,)
    prev_done: torch.Tensor, # (B,)
) -> torch.Tensor:
    """Write raw HalfCheetah sensory stream into boundary cells 0..3 (cells 4..N-1 free)."""
    # Keep positions/angles 1:1 (natural range ~[-1.2, 1.2]) and gently scale velocities
    # by 0.2 so velocities up to 25 m/s fit cleanly inside [-CLAMP, CLAMP] without clipping.
    c0 = torch.clamp(obs[:, 0:8], -CLAMP, CLAMP)
    c1 = torch.clamp(obs[:, 8:16] * 0.2, -CLAMP, CLAMP)
    c2 = torch.cat(
        (
            torch.clamp(obs[:, 16:17] * 0.2, -CLAMP, CLAMP),
            prev_act,
            torch.clamp(prev_rew.unsqueeze(-1) * 0.2, -CLAMP, CLAMP),
        ),
        dim=-1,
    )
    ones = torch.ones_like(prev_done).unsqueeze(-1)
    zeros6 = torch.zeros((obs.shape[0], 6), device=obs.device, dtype=obs.dtype)
    c3 = torch.cat((prev_done.unsqueeze(-1), ones, zeros6), dim=-1)
    boundary = torch.stack((c0, c1, c2, c3), dim=1)  # (B, 4, 8)
    return torch.cat((boundary, field[:, 4:, :]), dim=1)


def step_particles_gpu(
    field: torch.Tensor,      # (B, N_CELLS, 8)
    particles: torch.Tensor,  # (B, P, 8)
    pos_a: torch.Tensor,      # (B, P)
    pos_b: torch.Tensor,      # (B, P)
    rules_bp: torch.Tensor,   # (B, P, 41, 16)
    n_cells: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One pure bilinear self-routing particle tick across all B envs on GPU.

    100% branchless, zero dynamic shapes, torch.compile / Triton friendly.
    """
    B, P, _ = particles.shape
    mask = n_cells - 1  # n_cells is power of 2
    n_f = float(n_cells)

    # Smooth ring_lerp reads at pos_a and pos_b.
    pa_base = torch.floor(pos_a)
    fa = (pos_a - pa_base).unsqueeze(-1)  # (B, P, 1)
    ia0 = pa_base.to(torch.long) & mask
    ia1 = (ia0 + 1) & mask

    pb_base = torch.floor(pos_b)
    fb = (pos_b - pb_base).unsqueeze(-1)  # (B, P, 1)
    ib0 = pb_base.to(torch.long) & mask
    ib1 = (ib0 + 1) & mask

    idx_a0 = ia0.unsqueeze(-1).expand(B, P, D)
    idx_a1 = ia1.unsqueeze(-1).expand(B, P, D)
    idx_b0 = ib0.unsqueeze(-1).expand(B, P, D)
    idx_b1 = ib1.unsqueeze(-1).expand(B, P, D)

    a = (1.0 - fa) * torch.gather(field, 1, idx_a0) + fa * torch.gather(field, 1, idx_a1)
    b = (1.0 - fb) * torch.gather(field, 1, idx_b0) + fb * torch.gather(field, 1, idx_b1)

    # Pure bilinear feature vector [1, s, a, b, a*b, s*a] -> (B, P, 41).
    ones = torch.ones((B, P, 1), device=field.device, dtype=field.dtype)
    feat = torch.cat((ones, particles, a, b, a * b, particles * a), dim=-1)  # (B, P, 41)

    # Batched bilinear matmul: (B*P, 1, 41) @ (B*P, 41, 16) -> (B, P, 16).
    out = torch.bmm(
        feat.reshape(B * P, 1, STRIDE),
        rules_bp.reshape(B * P, STRIDE, N_OUTPUTS),
    ).reshape(B, P, N_OUTPUTS)

    out = torch.nan_to_num(out, nan=0.0, posinf=CLAMP, neginf=-CLAMP)
    next_s = torch.clamp(out[:, :, :D], -CLAMP, CLAMP)
    dep = torch.clamp(out[:, :, D:], -CLAMP, CLAMP)

    # Self-routing pointer advance (modulo n_cells).
    next_pa = torch.remainder(pos_a + POS_SCALE * next_s[:, :, CH_ADDR_A], n_f)
    next_pb = torch.remainder(pos_b + POS_SCALE * next_s[:, :, CH_ADDR_B], n_f)

    # Smooth deposits into addressed field cells; all other cells conserve state.
    next_field = field.clone()
    next_field.scatter_add_(1, idx_b0, (1.0 - fb) * dep)
    next_field.scatter_add_(1, idx_b1, fb * dep)
    next_field = torch.clamp(next_field, -CLAMP, CLAMP)

    return next_field, next_s, next_pa, next_pb


def init_field_state(
    batch_size: int,
    layout: FieldLayout,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Initialize blank field (0.0) and particles staggered across boundary cells 0..3."""
    field = torch.zeros((batch_size, layout.n_cells, D), device=device, dtype=dtype)
    particles = torch.zeros((batch_size, layout.n_particles, D), device=device, dtype=dtype)
    # Initial pointers spread over the 4 boundary cells so every particle reads
    # live sensory inputs immediately at t=0 before routing evolves.
    init_pos = torch.tensor(
        [float(p % 4) for p in range(layout.n_particles)], device=device, dtype=dtype
    ).unsqueeze(0).expand(batch_size, layout.n_particles).clone()
    return field, particles, init_pos, init_pos.clone()
