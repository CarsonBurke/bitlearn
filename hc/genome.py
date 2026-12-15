"""Continuous plastic-synapse genome, KT description rent, and lifecycle controller.

Faithful continuous-control counterpart of bitlearn's collective_genome +
collective_life:
  - Coexisting inherited weights W0 (charged exact KT description bits when
    nonzero) and blank runtime plastic weights Wt (0 at birth -> free of
    description rent, updated every step by a tiny inherited per-synapse rule).
  - No artificial ban on inherited weights: evolution trades off instinct (W0)
    vs within-life learning (Wt) purely under lifetime W - description_rent -
    metabolic_energy.
  - Neutral hidden-neuron duplication preserves exact function at birth until
    later mutations specialize either copy.
  - Inherited recurrent lifecycle controller observes 6 ecological sensors and
    controls each parent's own mutation dose and structural-mutation probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
import torch

OBS_DIM = 17
ACT_DIM = 6
IN_DIM = OBS_DIM + ACT_DIM + 2  # obs(17) + prev_act(6) + prev_rew(1) + prev_done(1) = 25
OUT_DIM = ACT_DIM + 1           # torques(6) + authority(1) = 7

# Per-synapse plasticity rule: tiny shared MLP (6 -> 8 -> 1) = 65 parameters.
# Inputs per synapse: [w_total, u_pre, v_post, r_t, done_t, eps_t]
PLAST_IN = 6
PLAST_HID = 8
PLAST_PARAM_COUNT = PLAST_IN * PLAST_HID + PLAST_HID + PLAST_HID * 1 + 1  # 65
PLAST_STEP_SCALE = 0.05
PLAST_WEIGHT_CLIP = 4.0

# Lifecycle controller (directly ported from bitlearn collective_life.rs).
SENSOR_COUNT = 6
CONTROL_COUNT = 2
MAX_LIFE_NODES = 32
MAX_MUTATION_EVENTS = 64.0

# Bits charged per nonzero inherited real parameter (in addition to KT flag bits).
PARAM_PRECISION_BITS = 8.0


def kt_flag_bits(m: int, k: int) -> float:
    """Exact Krichevsky-Trofimov code length (bits) for k nonblank flags out of m.

    Matches bitlearn's src/chem/machine.rs::kt_flag_bits to floating-point precision:
      -log2( Gamma(k + 0.5) * Gamma(m - k + 0.5) / (Gamma(0.5)^2 * Gamma(m + 1)) )
    """
    if m <= 0:
        return 0.0
    k = max(0, min(k, m))
    ln2 = math.log(2.0)
    log_num = math.lgamma(k + 0.5) + math.lgamma(m - k + 0.5)
    log_den = 2.0 * math.lgamma(0.5) + math.lgamma(m + 1.0)
    return -(log_num - log_den) / ln2


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _mutate_real_sparse(rng: np.random.Generator, value: float, scale: float = 0.5) -> float:
    """Sparsity-preserving mutation: 20% prune to 0, 20% redraw, 60% log-uniform step."""
    u = float(rng.random())
    if u < 0.20:
        return 0.0
    if u < 0.40:
        return float(rng.uniform(-scale, scale))
    mag = 10.0 ** (-3.5 * float(rng.random()))
    step = mag if rng.random() < 0.5 else -mag
    cand = value + step
    return float(cand) if math.isfinite(cand) else value


def _mutate_prob(rng: np.random.Generator, value: float) -> float:
    """Reflected log-uniform probability mutation in [0, 1] (bitlearn convention)."""
    if rng.random() < 0.25:
        return float(rng.random())
    mag = 10.0 ** (-4.0 * float(rng.random()))
    nxt = value + (mag if rng.random() < 0.5 else -mag)
    if nxt < 0.0:
        nxt = -nxt
    elif nxt > 1.0:
        nxt = 2.0 - nxt
    return float(max(0.0, min(1.0, nxt)))


@dataclass
class LifeController:
    """Inherited recurrent lifecycle controller outputting (mutation_dose, struct_prob)."""

    w_rec: np.ndarray    # (L, L)
    w_sens: np.ndarray   # (L, SENSOR_COUNT)
    bias: np.ndarray     # (L,)
    lam: np.ndarray      # (L,) in [0, 1]
    h_init: np.ndarray   # (L,)
    w_head: np.ndarray   # (CONTROL_COUNT, L)
    b_head: np.ndarray   # (CONTROL_COUNT,)

    @property
    def num_nodes(self) -> int:
        return int(self.bias.shape[0])

    @classmethod
    def random(cls, rng: np.random.Generator, nodes: int = 8) -> "LifeController":
        offsets = np.array(
            [_logit(2.0 / MAX_MUTATION_EVENTS), _logit(0.02)], dtype=np.float32
        )
        return cls(
            w_rec=rng.uniform(-0.1, 0.1, size=(nodes, nodes)).astype(np.float32),
            w_sens=rng.uniform(-0.1, 0.1, size=(nodes, SENSOR_COUNT)).astype(np.float32),
            bias=rng.uniform(-0.05, 0.05, size=(nodes,)).astype(np.float32),
            lam=rng.uniform(0.0, 1.0, size=(nodes,)).astype(np.float32),
            h_init=rng.uniform(-0.05, 0.05, size=(nodes,)).astype(np.float32),
            w_head=rng.uniform(-0.25, 0.25, size=(CONTROL_COUNT, nodes)).astype(np.float32),
            b_head=(offsets + rng.uniform(-0.25, 0.25, size=(CONTROL_COUNT,))).astype(np.float32),
        )

    def clone(self) -> "LifeController":
        return LifeController(
            w_rec=self.w_rec.copy(),
            w_sens=self.w_sens.copy(),
            bias=self.bias.copy(),
            lam=self.lam.copy(),
            h_init=self.h_init.copy(),
            w_head=self.w_head.copy(),
            b_head=self.b_head.copy(),
        )

    def initial_state(self) -> np.ndarray:
        return self.h_init.copy()

    def tick(self, state: np.ndarray, sensors: np.ndarray) -> Tuple[np.ndarray, float, float]:
        pre = self.w_rec @ state + self.w_sens @ sensors + self.bias
        nxt = (1.0 - self.lam) * state + self.lam * np.tanh(pre)
        raw = self.w_head @ nxt + self.b_head
        mutation_events = MAX_MUTATION_EVENTS * _sigmoid(float(raw[0]))
        structural_prob = _sigmoid(float(raw[1]))
        return nxt.astype(np.float32), mutation_events, structural_prob

    def field_count(self) -> int:
        L = self.num_nodes
        return L * L + L * SENSOR_COUNT + 3 * L + CONTROL_COUNT * L + CONTROL_COUNT

    def mutate_one_field(self, rng: np.random.Generator) -> None:
        L = self.num_nodes
        sizes = [
            L * L,
            L * SENSOR_COUNT,
            L,
            L,
            L,
            CONTROL_COUNT * L,
            CONTROL_COUNT,
        ]
        idx = int(rng.integers(0, sum(sizes)))
        if idx < sizes[0]:
            r, c = divmod(idx, L)
            self.w_rec[r, c] = _mutate_real_sparse(rng, float(self.w_rec[r, c]), 0.5)
            return
        idx -= sizes[0]
        if idx < sizes[1]:
            r, c = divmod(idx, SENSOR_COUNT)
            self.w_sens[r, c] = _mutate_real_sparse(rng, float(self.w_sens[r, c]), 0.5)
            return
        idx -= sizes[1]
        if idx < sizes[2]:
            self.bias[idx] = _mutate_real_sparse(rng, float(self.bias[idx]), 0.5)
            return
        idx -= sizes[2]
        if idx < sizes[3]:
            self.lam[idx] = _mutate_prob(rng, float(self.lam[idx]))
            return
        idx -= sizes[3]
        if idx < sizes[4]:
            self.h_init[idx] = _mutate_real_sparse(rng, float(self.h_init[idx]), 0.5)
            return
        idx -= sizes[4]
        if idx < sizes[5]:
            r, c = divmod(idx, L)
            self.w_head[r, c] = _mutate_real_sparse(rng, float(self.w_head[r, c]), 0.5)
            return
        idx -= sizes[5]
        self.b_head[idx] = _mutate_real_sparse(rng, float(self.b_head[idx]), 1.0)

    def duplicate_node(self, index: int) -> bool:
        L = self.num_nodes
        if L >= MAX_LIFE_NODES or index < 0 or index >= L:
            return False
        # Neutral split: duplicate row, split outgoing column in half.
        w_rec = np.zeros((L + 1, L + 1), dtype=np.float32)
        w_rec[:L, :L] = self.w_rec
        w_rec[L, :L] = self.w_rec[index, :]
        w_rec[:, index] *= 0.5
        w_rec[:, L] = w_rec[:, index]

        w_sens = np.vstack([self.w_sens, self.w_sens[index : index + 1]])
        bias = np.append(self.bias, self.bias[index])
        lam = np.append(self.lam, self.lam[index])
        h_init = np.append(self.h_init, self.h_init[index])

        w_head = np.zeros((CONTROL_COUNT, L + 1), dtype=np.float32)
        w_head[:, :L] = self.w_head
        w_head[:, index] *= 0.5
        w_head[:, L] = w_head[:, index]

        self.w_rec, self.w_sens, self.bias, self.lam, self.h_init, self.w_head = (
            w_rec,
            w_sens,
            bias,
            lam,
            h_init,
            w_head,
        )
        return True

    def delete_node(self, index: int) -> bool:
        L = self.num_nodes
        if L <= 1 or index < 0 or index >= L:
            return False
        keep = [i for i in range(L) if i != index]
        self.w_rec = self.w_rec[np.ix_(keep, keep)].copy()
        self.w_sens = self.w_sens[keep].copy()
        self.bias = self.bias[keep].copy()
        self.lam = self.lam[keep].copy()
        self.h_init = self.h_init[keep].copy()
        self.w_head = self.w_head[:, keep].copy()
        return True


@dataclass
class ContinuousGenome:
    """Self-modifying continuous-control organism genome.

    Inherited base weights (w_in, w_rec, w_out, b_h, b_out) coexist with runtime
    plastic deltas (initialized to exact 0.0 at birth) controlled every step by
    the inherited per-synapse rule (p_w1, p_b1, p_w2, p_b2).
    """

    # Inherited base body parameters (nonzero entries pay KT description bits).
    w_in: np.ndarray     # (H, IN_DIM)
    w_rec: np.ndarray    # (H, H)
    w_out: np.ndarray    # (OUT_DIM, H)
    b_h: np.ndarray      # (H,)
    b_out: np.ndarray    # (OUT_DIM,)
    lam: np.ndarray      # (H,) in [0, 1]
    h_init: np.ndarray   # (H,)

    # Inherited per-synapse plasticity rule f_phi: (6 -> 8 -> 1).
    p_w1: np.ndarray     # (PLAST_HID, PLAST_IN)
    p_b1: np.ndarray     # (PLAST_HID,)
    p_w2: np.ndarray     # (PLAST_HID,)
    p_b2: float

    # Inherited lifecycle controller.
    life: LifeController

    @property
    def hidden_dim(self) -> int:
        return int(self.b_h.shape[0])

    @classmethod
    def random(
        cls,
        rng: np.random.Generator,
        hidden_dim: int = 16,
        life_nodes: int = 8,
        init_density: float = 0.25,
        init_plastic_density: float = 0.25,
    ) -> "ContinuousGenome":
        """Corpus/task-blind sparse random initialization (no planted gait or learner)."""
        def sparse_mat(shape: Tuple[int, ...], scale: float, density: float) -> np.ndarray:
            vals = rng.uniform(-scale, scale, size=shape).astype(np.float32)
            mask = (rng.random(size=shape) < density).astype(np.float32)
            return vals * mask

        return cls(
            w_in=sparse_mat((hidden_dim, IN_DIM), 0.25, init_density),
            w_rec=sparse_mat((hidden_dim, hidden_dim), 0.15, init_density),
            w_out=sparse_mat((OUT_DIM, hidden_dim), 0.25, init_density),
            b_h=sparse_mat((hidden_dim,), 0.05, init_density),
            b_out=np.zeros((OUT_DIM,), dtype=np.float32),
            lam=rng.uniform(0.1, 1.0, size=(hidden_dim,)).astype(np.float32),
            h_init=np.zeros((hidden_dim,), dtype=np.float32),
            p_w1=sparse_mat((PLAST_HID, PLAST_IN), 0.25, init_plastic_density),
            p_b1=np.zeros((PLAST_HID,), dtype=np.float32),
            p_w2=sparse_mat((PLAST_HID,), 0.25, init_plastic_density),
            p_b2=0.0,
            life=LifeController.random(rng, nodes=life_nodes),
        )

    def clone(self) -> "ContinuousGenome":
        return ContinuousGenome(
            w_in=self.w_in.copy(),
            w_rec=self.w_rec.copy(),
            w_out=self.w_out.copy(),
            b_h=self.b_h.copy(),
            b_out=self.b_out.copy(),
            lam=self.lam.copy(),
            h_init=self.h_init.copy(),
            p_w1=self.p_w1.copy(),
            p_b1=self.p_b1.copy(),
            p_w2=self.p_w2.copy(),
            p_b2=float(self.p_b2),
            life=self.life.clone(),
        )

    def inherited_param_counts(self) -> Tuple[int, int, int]:
        """Return (total_slots, nonzero_body, nonzero_plasticity)."""
        body_arrays = (self.w_in, self.w_rec, self.w_out, self.b_h, self.b_out, self.h_init)
        plast_arrays = (self.p_w1, self.p_b1, self.p_w2)
        total_body = sum(a.size for a in body_arrays) + self.lam.size
        nz_body = sum(int(np.count_nonzero(a)) for a in body_arrays) + int(
            np.count_nonzero(self.lam != 1.0)
        )
        total_plast = sum(a.size for a in plast_arrays) + 1
        nz_plast = sum(int(np.count_nonzero(a)) for a in plast_arrays) + int(self.p_b2 != 0.0)
        return total_body + total_plast, nz_body, nz_plast

    def description_bits(self) -> float:
        """Exact KT flag bits + parameter payload bits for nonzero inherited parameters.

        Runtime plastic weights start at 0.0 and pay zero description bits.
        """
        m_total, nz_body, nz_plast = self.inherited_param_counts()
        k_nz = nz_body + nz_plast
        return kt_flag_bits(m_total, k_nz) + k_nz * PARAM_PRECISION_BITS

    def duplicate_hidden_node(self, index: int, max_hidden: int) -> bool:
        """Neutral neuron split: exact outputs preserved at birth until specialization."""
        H = self.hidden_dim
        if H >= max_hidden or index < 0 or index >= H:
            return False
        w_in = np.vstack([self.w_in, self.w_in[index : index + 1]])
        w_rec = np.zeros((H + 1, H + 1), dtype=np.float32)
        w_rec[:H, :H] = self.w_rec
        w_rec[H, :H] = self.w_rec[index, :]
        w_rec[:, index] *= 0.5
        w_rec[:, H] = w_rec[:, index]

        w_out = np.zeros((OUT_DIM, H + 1), dtype=np.float32)
        w_out[:, :H] = self.w_out
        w_out[:, index] *= 0.5
        w_out[:, H] = w_out[:, index]

        self.w_in = w_in
        self.w_rec = w_rec
        self.w_out = w_out
        self.b_h = np.append(self.b_h, self.b_h[index])
        self.lam = np.append(self.lam, self.lam[index])
        self.h_init = np.append(self.h_init, self.h_init[index])
        return True

    def delete_hidden_node(self, index: int) -> bool:
        H = self.hidden_dim
        if H <= 1 or index < 0 or index >= H:
            return False
        keep = [i for i in range(H) if i != index]
        self.w_in = self.w_in[keep].copy()
        self.w_rec = self.w_rec[np.ix_(keep, keep)].copy()
        self.w_out = self.w_out[:, keep].copy()
        self.b_h = self.b_h[keep].copy()
        self.lam = self.lam[keep].copy()
        self.h_init = self.h_init[keep].copy()
        return True

    def mutate(
        self,
        rng: np.random.Generator,
        max_hidden: int,
        events: float,
        structural_prob: float,
    ) -> dict:
        """Stochastic-rounded mutation dose routed uniformly over body, plasticity, life."""
        events = max(0.0, min(MAX_MUTATION_EVENTS, float(events)))
        structural_prob = max(0.0, min(1.0, float(structural_prob)))
        count = int(math.floor(events)) + int(rng.random() < (events - math.floor(events)))
        h_before = self.hidden_dim
        l_before = self.life.num_nodes

        H = self.hidden_dim
        body_sizes = [
            H * IN_DIM,
            H * H,
            OUT_DIM * H,
            H,
            OUT_DIM,
            H,
            H,
        ]
        body_total = sum(body_sizes)
        plast_total = PLAST_PARAM_COUNT
        life_total = self.life.field_count()
        # Give plasticity rule a fair mutation share so tiny rules aren't drowned out
        # by dense body matrices (uniform over 3 loci: body / plasticity / lifecycle,
        # or proportional? Wait: proportional by field count would starve the 65-param
        # plasticity rule vs 2000 body params; equal-kind routing matches bitlearn's
        # kind-first source mutation principle!).
        for _ in range(count):
            u = float(rng.random())
            if u < 0.50:
                idx = int(rng.integers(0, body_total))
                if idx < body_sizes[0]:
                    r, c = divmod(idx, IN_DIM)
                    self.w_in[r, c] = _mutate_real_sparse(rng, float(self.w_in[r, c]), 0.5)
                elif idx < body_sizes[0] + body_sizes[1]:
                    r, c = divmod(idx - body_sizes[0], H)
                    self.w_rec[r, c] = _mutate_real_sparse(rng, float(self.w_rec[r, c]), 0.4)
                elif idx < sum(body_sizes[:3]):
                    r, c = divmod(idx - sum(body_sizes[:2]), H)
                    self.w_out[r, c] = _mutate_real_sparse(rng, float(self.w_out[r, c]), 0.5)
                elif idx < sum(body_sizes[:4]):
                    k = idx - sum(body_sizes[:3])
                    self.b_h[k] = _mutate_real_sparse(rng, float(self.b_h[k]), 0.3)
                elif idx < sum(body_sizes[:5]):
                    k = idx - sum(body_sizes[:4])
                    self.b_out[k] = _mutate_real_sparse(rng, float(self.b_out[k]), 0.5)
                elif idx < sum(body_sizes[:6]):
                    k = idx - sum(body_sizes[:5])
                    self.lam[k] = _mutate_prob(rng, float(self.lam[k]))
                else:
                    k = idx - sum(body_sizes[:6])
                    self.h_init[k] = _mutate_real_sparse(rng, float(self.h_init[k]), 0.3)
            elif u < 0.80:
                # Mutate one parameter of the shared per-synapse plasticity rule.
                p_idx = int(rng.integers(0, plast_total))
                s0 = PLAST_HID * PLAST_IN
                if p_idx < s0:
                    r, c = divmod(p_idx, PLAST_IN)
                    self.p_w1[r, c] = _mutate_real_sparse(rng, float(self.p_w1[r, c]), 0.5)
                elif p_idx < s0 + PLAST_HID:
                    k = p_idx - s0
                    self.p_b1[k] = _mutate_real_sparse(rng, float(self.p_b1[k]), 0.3)
                elif p_idx < s0 + 2 * PLAST_HID:
                    k = p_idx - (s0 + PLAST_HID)
                    self.p_w2[k] = _mutate_real_sparse(rng, float(self.p_w2[k]), 0.5)
                else:
                    self.p_b2 = _mutate_real_sparse(rng, float(self.p_b2), 0.3)
            else:
                self.life.mutate_one_field(rng)

        if rng.random() < structural_prob:
            idx = int(rng.integers(0, self.hidden_dim))
            if rng.random() < 0.5:
                self.duplicate_hidden_node(idx, max_hidden)
            else:
                self.delete_hidden_node(idx)

        if rng.random() < structural_prob:
            idx = int(rng.integers(0, self.life.num_nodes))
            if rng.random() < 0.5:
                self.life.duplicate_node(idx)
            else:
                self.life.delete_node(idx)

        return {
            "events": count,
            "hidden_before": h_before,
            "hidden_after": self.hidden_dim,
            "life_before": l_before,
            "life_after": self.life.num_nodes,
        }


@dataclass
class BatchedPopulationTensors:
    """Packed GPU tensors for running N heterogeneous-width organisms x M lanes in lockstep."""

    N: int
    M: int
    H: int
    # Inherited base parameters broadcastable to (N, M, ...)
    w_in0: torch.Tensor   # (N, H, IN_DIM)
    w_rec0: torch.Tensor  # (N, H, H)
    w_out0: torch.Tensor  # (N, OUT_DIM, H)
    b_h: torch.Tensor     # (N, H)
    b_out: torch.Tensor   # (N, OUT_DIM)
    lam: torch.Tensor     # (N, H)
    h_init: torch.Tensor  # (N, H)
    node_mask: torch.Tensor  # (N, H) 1.0 for active nodes, 0.0 for padding
    # Per-synapse plasticity rule params per organism
    p_w1: torch.Tensor    # (N, PLAST_HID, PLAST_IN)
    p_b1: torch.Tensor    # (N, PLAST_HID)
    p_w2: torch.Tensor    # (N, PLAST_HID)
    p_b2: torch.Tensor    # (N,)
    # Precomputed per-organism inherited description bits & active synapse count
    desc_bits: torch.Tensor       # (N,)
    active_synapses: torch.Tensor # (N,)
    has_plasticity: torch.Tensor  # (N,) bool mask (skip plasticity compute if all 0!)
    any_plastic: bool             # Python bool precomputed on host (zero GPU sync!)

    @classmethod
    def pack(
        cls,
        genomes: List[ContinuousGenome],
        lanes: int,
        device: torch.device,
        pad_n: int | None = None,
        pad_h: int | None = None,
    ) -> "BatchedPopulationTensors":
        n_real = len(genomes)
        N = max(n_real, pad_n) if pad_n is not None else n_real
        h_real = max(g.hidden_dim for g in genomes)
        H = max(h_real, pad_h) if pad_h is not None else h_real
        w_in0 = np.zeros((N, H, IN_DIM), dtype=np.float32)
        w_rec0 = np.zeros((N, H, H), dtype=np.float32)
        w_out0 = np.zeros((N, OUT_DIM, H), dtype=np.float32)
        b_h = np.zeros((N, H), dtype=np.float32)
        b_out = np.zeros((N, OUT_DIM), dtype=np.float32)
        lam = np.ones((N, H), dtype=np.float32)
        h_init = np.zeros((N, H), dtype=np.float32)
        node_mask = np.zeros((N, H), dtype=np.float32)
        p_w1 = np.zeros((N, PLAST_HID, PLAST_IN), dtype=np.float32)
        p_b1 = np.zeros((N, PLAST_HID), dtype=np.float32)
        p_w2 = np.zeros((N, PLAST_HID), dtype=np.float32)
        p_b2 = np.zeros((N,), dtype=np.float32)
        desc_bits = np.zeros((N,), dtype=np.float32)
        active_syn = np.zeros((N,), dtype=np.float32)
        has_plast = np.zeros((N,), dtype=np.bool_)

        for i, g in enumerate(genomes):
            h = g.hidden_dim
            w_in0[i, :h, :] = g.w_in
            w_rec0[i, :h, :h] = g.w_rec
            w_out0[i, :, :h] = g.w_out
            b_h[i, :h] = g.b_h
            b_out[i, :] = g.b_out
            lam[i, :h] = g.lam
            h_init[i, :h] = g.h_init
            node_mask[i, :h] = 1.0
            p_w1[i] = g.p_w1
            p_b1[i] = g.p_b1
            p_w2[i] = g.p_w2
            p_b2[i] = g.p_b2
            desc_bits[i] = g.description_bits()
            active_syn[i] = float(h * (IN_DIM + h + OUT_DIM))
            has_plast[i] = bool(
                np.any(g.p_w2 != 0.0) or g.p_b2 != 0.0
            )

        return cls(
            N=N,
            M=lanes,
            H=H,
            w_in0=torch.from_numpy(w_in0).to(device),
            w_rec0=torch.from_numpy(w_rec0).to(device),
            w_out0=torch.from_numpy(w_out0).to(device),
            b_h=torch.from_numpy(b_h).to(device),
            b_out=torch.from_numpy(b_out).to(device),
            lam=torch.from_numpy(lam).to(device),
            h_init=torch.from_numpy(h_init).to(device),
            node_mask=torch.from_numpy(node_mask).to(device),
            p_w1=torch.from_numpy(p_w1).to(device),
            p_b1=torch.from_numpy(p_b1).to(device),
            p_w2=torch.from_numpy(p_w2).to(device),
            p_b2=torch.from_numpy(p_b2).to(device),
            desc_bits=torch.from_numpy(desc_bits).to(device),
            active_synapses=torch.from_numpy(active_syn).to(device),
            has_plasticity=torch.from_numpy(has_plast).to(device),
            any_plastic=bool(np.any(has_plast)),
        )


def _apply_synapse_plasticity(
    w_base: torch.Tensor,     # (N, 1, R, C)
    w_plast: torch.Tensor,    # (N, M, R, C)
    u_pre: torch.Tensor,      # (N, M, C)
    v_post: torch.Tensor,     # (N, M, R)
    r_sig: torch.Tensor,      # (N, M)
    d_sig: torch.Tensor,      # (N, M)
    p_w1: torch.Tensor,       # (N, PLAST_HID, 6)
    p_b1: torch.Tensor,       # (N, PLAST_HID)
    p_w2: torch.Tensor,       # (N, PLAST_HID)
    p_b2: torch.Tensor,       # (N,)
    valid_mask: torch.Tensor, # (N, 1, R, C)
    eps: torch.Tensor,        # (N, M, R, C)
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply shared per-synapse rule f_phi to a (N, M, R, C) weight block on GPU."""
    N, M, R, C = w_plast.shape
    w_tot = w_base + w_plast  # (N, M, R, C)
    w1 = p_w1.transpose(1, 2)  # (N, 6, PLAST_HID)
    z = (
        p_b1.view(N, 1, 1, 1, PLAST_HID)
        + r_sig.view(N, M, 1, 1, 1) * w1[:, 3].view(N, 1, 1, 1, PLAST_HID)
        + d_sig.view(N, M, 1, 1, 1) * w1[:, 4].view(N, 1, 1, 1, PLAST_HID)
        + u_pre.view(N, M, 1, C, 1) * w1[:, 1].view(N, 1, 1, 1, PLAST_HID)
        + v_post.view(N, M, R, 1, 1) * w1[:, 2].view(N, 1, 1, 1, PLAST_HID)
        + w_tot.unsqueeze(-1) * w1[:, 0].view(N, 1, 1, 1, PLAST_HID)
        + eps.unsqueeze(-1) * w1[:, 5].view(N, 1, 1, 1, PLAST_HID)
    )
    hid = torch.tanh(z)
    raw_dw = torch.einsum("nmrck,nk->nmrc", hid, p_w2) + p_b2.view(N, 1, 1, 1)
    dw = (PLAST_STEP_SCALE * torch.tanh(raw_dw)) * valid_mask
    w_next = torch.clamp(w_plast + dw, -PLAST_WEIGHT_CLIP, PLAST_WEIGHT_CLIP)
    edit_energy = torch.sum(torch.abs(dw), dim=(-2, -1))  # (N, M)
    return w_next, edit_energy


def brain_forward_and_plastic(
    obs: torch.Tensor,
    prev_act: torch.Tensor,
    prev_rew: torch.Tensor,
    prev_done: torch.Tensor,
    h_prev: torch.Tensor,
    w_in_p: torch.Tensor,
    w_rec_p: torch.Tensor,
    w_out_p: torch.Tensor,
    w_in0: torch.Tensor,
    w_rec0: torch.Tensor,
    w_out0: torch.Tensor,
    b_h: torch.Tensor,
    b_out: torch.Tensor,
    lam: torch.Tensor,
    node_mask: torch.Tensor,
    p_w1: torch.Tensor,
    p_b1: torch.Tensor,
    p_w2: torch.Tensor,
    p_b2: torch.Tensor,
    mask_in: torch.Tensor,
    mask_rec: torch.Tensor,
    mask_out: torch.Tensor,
    p_mask: torch.Tensor,
    do_plastic: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure functional brain forward + optional per-synapse plastic update (compile-friendly)."""
    N, M, H = h_prev.shape
    obs_nm = obs.view(N, M, OBS_DIM)
    x = torch.cat(
        (
            obs_nm,
            prev_act,
            (prev_rew * 0.1).unsqueeze(-1),
            prev_done.unsqueeze(-1),
        ),
        dim=-1,
    )
    w_in = w_in0.unsqueeze(1) + w_in_p
    w_rec = w_rec0.unsqueeze(1) + w_rec_p
    w_out = w_out0.unsqueeze(1) + w_out_p

    pre_h = (
        torch.einsum("nmhi,nmi->nmh", w_in, x)
        + torch.einsum("nmhj,nmj->nmh", w_rec, h_prev)
        + b_h.unsqueeze(1)
    )
    lam_u = lam.unsqueeze(1)
    h_next = ((1.0 - lam_u) * h_prev + lam_u * torch.tanh(pre_h)) * node_mask.unsqueeze(1)

    out = torch.einsum("nmoh,nmh->nmo", w_out, h_next) + b_out.unsqueeze(1)
    act = torch.tanh(out[:, :, :ACT_DIM])
    auth = torch.sigmoid(out[:, :, ACT_DIM])

    if do_plastic:
        r_sig = torch.tanh(prev_rew * 0.1)
        d_sig = prev_done
        eps_in = torch.randn_like(w_in_p)
        eps_rec = torch.randn_like(w_rec_p)
        eps_out = torch.randn_like(w_out_p)
        w_in_next, e_in = _apply_synapse_plasticity(
            w_in0.unsqueeze(1), w_in_p, x, h_next, r_sig, d_sig,
            p_w1, p_b1, p_w2, p_b2, mask_in * p_mask, eps_in,
        )
        w_rec_next, e_rec = _apply_synapse_plasticity(
            w_rec0.unsqueeze(1), w_rec_p, h_prev, h_next, r_sig, d_sig,
            p_w1, p_b1, p_w2, p_b2, mask_rec * p_mask, eps_rec,
        )
        act_auth = torch.cat((act, auth.unsqueeze(-1)), dim=-1)
        w_out_next, e_out = _apply_synapse_plasticity(
            w_out0.unsqueeze(1), w_out_p, h_next, act_auth, r_sig, d_sig,
            p_w1, p_b1, p_w2, p_b2, mask_out * p_mask, eps_out,
        )
        edit_energy = e_in + e_rec + e_out
    else:
        w_in_next, w_rec_next, w_out_next = w_in_p, w_rec_p, w_out_p
        edit_energy = torch.zeros((N, M), device=obs.device, dtype=obs.dtype)

    return act, auth, h_next, w_in_next, w_rec_next, w_out_next, edit_energy


class BatchedRuntimeState:
    """Mutable per-life GPU state (recurrent h + blank plastic weights Wt) for (N, M)."""

    def __init__(self, pop: BatchedPopulationTensors, step_fn=None) -> None:
        N, M, H = pop.N, pop.M, pop.H
        dev = pop.w_in0.device
        self._step_fn = step_fn if step_fn is not None else brain_forward_and_plastic
        self.h = pop.h_init.unsqueeze(1).expand(N, M, H).clone()
        self.w_in_p = torch.zeros((N, M, H, IN_DIM), device=dev)
        self.w_rec_p = torch.zeros((N, M, H, H), device=dev)
        self.w_out_p = torch.zeros((N, M, OUT_DIM, H), device=dev)
        self.prev_act = torch.zeros((N, M, ACT_DIM), device=dev)
        self.prev_rew = torch.zeros((N, M), device=dev)
        self.prev_done = torch.zeros((N, M), device=dev)
        nm = pop.node_mask  # (N, H)
        self.mask_in = nm.view(N, 1, H, 1)
        self.mask_rec = nm.view(N, 1, H, 1) * nm.view(N, 1, 1, H)
        self.mask_out = nm.view(N, 1, 1, H)
        self.p_mask = pop.has_plasticity.view(N, 1, 1, 1).to(dev, dtype=self.h.dtype)

    def forward_and_plastic_step(
        self,
        pop: BatchedPopulationTensors,
        obs: torch.Tensor,          # (N*M, 17)
        rng: torch.Generator | None = None,
        plastic_every: int = 1,
        step_idx: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute actions for all (N*M) lanes and optionally update plastic weights."""
        N, M = pop.N, pop.M
        do_plastic = (plastic_every > 0) and (step_idx % plastic_every == 0) and pop.any_plastic
        act, auth, h_next, w_in_n, w_rec_n, w_out_n, edit_energy = self._step_fn(
            obs,
            self.prev_act,
            self.prev_rew,
            self.prev_done,
            self.h,
            self.w_in_p,
            self.w_rec_p,
            self.w_out_p,
            pop.w_in0,
            pop.w_rec0,
            pop.w_out0,
            pop.b_h,
            pop.b_out,
            pop.lam,
            pop.node_mask,
            pop.p_w1,
            pop.p_b1,
            pop.p_w2,
            pop.p_b2,
            self.mask_in,
            self.mask_rec,
            self.mask_out,
            self.p_mask,
            do_plastic,
        )
        self.h = h_next
        self.w_in_p = w_in_n
        self.w_rec_p = w_rec_n
        self.w_out_p = w_out_n
        self.prev_act = act
        return act.reshape(N * M, ACT_DIM), auth.reshape(N * M), edit_energy

    def record_feedback(self, reward: torch.Tensor, done: torch.Tensor) -> None:
        N, M = self.prev_rew.shape
        self.prev_rew = reward.view(N, M)
        self.prev_done = done.view(N, M)
