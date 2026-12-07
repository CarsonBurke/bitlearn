"""bitlearn-faithful fair-trial quota ecology for continuous-control organisms.

Direct Python/NumPy port of src/emergence/collective_ecology.rs:
  - Guaranteed K trial rounds before an organism is eligible for quota death.
  - Capacity-paced free births: 1 opportunity per (K + 1) organism-evaluations.
  - No greedy accuracy-admission gate; worse children are still admitted.
  - Stochastic order-based selection:
      parent_weight_i = exp(4 * s_i)
      victim_weight_i = exp(4 * (1 - s_i))  [only if evaluated_contexts >= K]
  - Inherited recurrent lifecycle controller ticked per round to supply each
    parent's state-dependent mutation dose and structural-mutation probability.
  - Supports both pure energy-pressured lifetime W scoring (`standalone`) and
    leave-one-out multi-context collective advantage (`collective`).
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np

from .genome import ContinuousGenome, SENSOR_COUNT

RANK_PRESSURE = 4.0


@dataclass
class EcologyConfig:
    initial_population: int = 64
    max_population: int = 256
    max_hidden_dim: int = 64
    initial_hidden_dim: int = 16
    life_nodes: int = 8
    trial_contexts: int = 8
    scoring_mode: str = "standalone"  # "standalone" or "collective"
    collective_beta: float = 0.01     # softmax inverse-temp for collective mode
    # Pure energy / description-length pricing (all >= 0; 0 disables a term)
    desc_bit_cost: float = 0.02       # reward-units per inherited description bit
    synapse_op_cost: float = 5e-7     # metabolic cost per active synapse-step
    edit_energy_cost: float = 0.005   # metabolic cost per unit |dW_t| weight edit


@dataclass
class Organism:
    org_id: int
    parent_id: Optional[int]
    genome: ContinuousGenome
    born_at: int
    controller_state: np.ndarray
    last_birth: Optional[int] = None
    offspring: int = 0
    last_score: float = 0.0
    last_lifetime_return: float = 0.0
    last_adaptation_gain: float = 0.0
    last_rank: float = 0.5
    evaluated_contexts: int = 0
    rank_history: Deque[float] = field(default_factory=deque)

    def selection_rank(self) -> float:
        if not self.rank_history:
            return 0.5
        return float(sum(self.rank_history) / len(self.rank_history))


@dataclass
class RoundOutcome:
    round_idx: int
    population_before: int
    population_after: int
    birth_opportunities: int
    births: int
    competitive_deaths: int
    deferred_births: int
    protected_count: int
    mean_parent_rank: float
    mean_victim_rank: float
    mean_mutation_events: float
    mean_struct_prob: float


def _ratio(v: float) -> float:
    return v / (1.0 + v)


def average_tied_ranks(values: np.ndarray) -> np.ndarray:
    """Average tied percentile ranks in [0, 1], high is good (singleton = 0.5)."""
    n = int(values.shape[0])
    if n == 0:
        return np.empty(0, dtype=np.float64)
    if n == 1:
        return np.array([0.5], dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    start = 0
    while start < n:
        end = start + 1
        while end < n and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + (end - 1)) / (2.0 * (n - 1))
        ranks[order[start:end]] = rank
        start = end
    return ranks


def leave_one_out_collective_advantage(
    context_returns: np.ndarray,
    authorities: Optional[np.ndarray],
    beta: float,
) -> np.ndarray:
    """Exact leave-one-out soft-max guild advantage over (N, M) context returns.

    For each context m, guild performance is:
      G(m) = (1/beta) * log( sum_i a_i * exp(beta * J_{i, m}) / sum_i a_i )
    Leave-one-out advantage_i = mean_m [ G(m) - G_{-i}(m) ].
    Crowding identical copies shrinks each copy's marginal contribution naturally;
    complementary specialists that outperform the guild on some context survive.
    """
    N, M = context_returns.shape
    if N <= 1:
        return np.zeros(N, dtype=np.float64)
    ret = context_returns.astype(np.float64)
    if authorities is None:
        auth = np.ones((N, M), dtype=np.float64)
    else:
        auth = np.clip(authorities.astype(np.float64), 1e-6, 1.0)

    # Shift by column max for numerical stability.
    col_max = np.max(ret, axis=0, keepdims=True)  # (1, M)
    scaled = np.clip(beta * (ret - col_max), -500.0, 0.0)
    w_exp = auth * np.exp(scaled)  # (N, M)

    total_w_exp = np.sum(w_exp, axis=0, keepdims=True)  # (1, M)
    total_auth = np.sum(auth, axis=0, keepdims=True)    # (1, M)

    loo_w_exp = np.maximum(total_w_exp - w_exp, 1e-300)
    loo_auth = np.maximum(total_auth - auth, 1e-300)

    # G_full - G_loo = (1/beta) * (log(total_w_exp / total_auth) - log(loo_w_exp / loo_auth))
    # Use log1p-style ratio for high precision when N is large.
    log_ratio = np.log(total_w_exp / loo_w_exp) - np.log(total_auth / loo_auth)
    adv_nm = log_ratio / beta
    return np.mean(adv_nm, axis=1)


def _sample_weighted(
    weights: np.ndarray,
    dead: np.ndarray,
    rng: np.random.Generator,
) -> Optional[int]:
    alive_w = np.where(dead, 0.0, weights)
    total = float(np.sum(alive_w))
    if total <= 0.0 or not math.isfinite(total):
        return None
    target = float(rng.random()) * total
    cum = 0.0
    last = None
    for idx in range(alive_w.shape[0]):
        w = float(alive_w[idx])
        if w <= 0.0:
            continue
        last = idx
        cum += w
        if target < cum:
            return idx
    return last


class ContinuousEcology:
    """Quota-limited ecology with fair trials and inherited lifecycle control."""

    def __init__(self, cfg: EcologyConfig, seed: int = 1) -> None:
        assert cfg.max_population > 0
        assert 1 <= cfg.initial_population <= cfg.max_population
        assert cfg.trial_contexts > 0
        self.cfg = cfg
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.round_idx: int = 0
        self.birth_credit: int = 0
        self.next_id: int = 0
        self.organisms: List[Organism] = []

        for _ in range(cfg.initial_population):
            genome = ContinuousGenome.random(
                self.rng,
                hidden_dim=cfg.initial_hidden_dim,
                life_nodes=cfg.life_nodes,
            )
            self.organisms.append(
                Organism(
                    org_id=self.next_id,
                    parent_id=None,
                    genome=genome,
                    born_at=0,
                    controller_state=genome.life.initial_state(),
                )
            )
            self.next_id += 1

    def compute_scores(
        self,
        context_returns: np.ndarray,      # (N, M) lifetime returns per lane
        edit_energy: np.ndarray,          # (N,) mean total |dW| per lane
        authorities: Optional[np.ndarray], # (N, M) mean authority per lane
        life_steps: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute net fitness scores = lifetime W - description_rent - metabolic_energy.

        Returns:
            net_scores: (N,) selection score
            desc_rent: (N,) description-length charge
            metabolic_cost: (N,) runtime synapse + weight-edit energy charge
        """
        N = len(self.organisms)
        assert context_returns.shape[0] == N

        desc_bits = np.array(
            [o.genome.description_bits() for o in self.organisms], dtype=np.float64
        )
        active_syn = np.array(
            [
                float(o.genome.hidden_dim * (25 + o.genome.hidden_dim + 7))
                for o in self.organisms
            ],
            dtype=np.float64,
        )
        desc_rent = self.cfg.desc_bit_cost * desc_bits
        metabolic_cost = (
            self.cfg.synapse_op_cost * active_syn * float(life_steps)
            + self.cfg.edit_energy_cost * edit_energy.astype(np.float64)
        )

        if self.cfg.scoring_mode == "collective":
            # Net context return before leave-one-out guild mixture.
            net_ctx = (
                context_returns.astype(np.float64)
                - (desc_rent + metabolic_cost)[:, None]
            )
            scores = leave_one_out_collective_advantage(
                net_ctx, authorities, self.cfg.collective_beta
            )
        else:
            mean_ret = np.mean(context_returns.astype(np.float64), axis=1)
            scores = mean_ret - desc_rent - metabolic_cost

        return scores, desc_rent, metabolic_cost

    def step_round(
        self,
        scores: np.ndarray,
        mean_lifetime_returns: np.ndarray,
        adaptation_gains: np.ndarray,
    ) -> RoundOutcome:
        """Record round scores, tick lifecycle controllers, and process quota turnover."""
        N = len(self.organisms)
        assert scores.shape == (N,)
        assert np.all(np.isfinite(scores)), "Non-finite fitness scores encountered"

        ranks = average_tied_ranks(scores)
        K = self.cfg.trial_contexts

        for i, org in enumerate(self.organisms):
            org.last_score = float(scores[i])
            org.last_lifetime_return = float(mean_lifetime_returns[i])
            org.last_adaptation_gain = float(adaptation_gains[i])
            org.last_rank = float(ranks[i])
            org.evaluated_contexts += 1
            if len(org.rank_history) == K:
                org.rank_history.popleft()
            org.rank_history.append(float(ranks[i]))

        # Tick every resident's inherited lifecycle controller on the 6 ecological sensors.
        pop_frac = float(N) / float(self.cfg.max_population)
        mut_doses = np.empty(N, dtype=np.float64)
        struct_probs = np.empty(N, dtype=np.float64)
        for i, org in enumerate(self.organisms):
            age = float(self.round_idx - org.born_at)
            since_birth = float(
                self.round_idx - (org.last_birth if org.last_birth is not None else org.born_at)
            )
            adv_norm = 0.5 + 0.5 * (org.last_score / (1000.0 + abs(org.last_score)))
            sensors = np.array(
                [
                    _ratio(age),
                    _ratio(since_birth),
                    adv_norm,
                    org.selection_rank(),
                    pop_frac,
                    _ratio(float(org.offspring)),
                ],
                dtype=np.float32,
            )
            nxt_state, dose, sprob = org.genome.life.tick(org.controller_state, sensors)
            org.controller_state = nxt_state
            mut_doses[i] = dose
            struct_probs[i] = sprob

        # Capacity-paced free birth clock: 1 opportunity per (K + 1) organism-evals.
        total_credit = self.birth_credit + N
        period = K + 1
        opportunities = total_credit // period
        self.birth_credit = total_credit % period

        originals = N
        dead = np.zeros(originals, dtype=np.bool_)
        parent_weights = np.empty(originals, dtype=np.float64)
        victim_weights = np.empty(originals, dtype=np.float64)
        protected_count = 0

        for i, org in enumerate(self.organisms):
            s_rank = org.selection_rank()
            parent_weights[i] = math.exp(RANK_PRESSURE * s_rank)
            if org.evaluated_contexts >= K:
                victim_weights[i] = math.exp(RANK_PRESSURE * (1.0 - s_rank))
            else:
                victim_weights[i] = 0.0
                protected_count += 1

        living = originals
        births = 0
        deaths = 0
        deferred = 0
        parent_ranks: List[float] = []
        victim_ranks: List[float] = []
        children: List[Organism] = []
        next_round = self.round_idx + 1

        for _ in range(opportunities):
            victim: Optional[int] = None
            if living == self.cfg.max_population:
                victim = _sample_weighted(victim_weights, dead, self.rng)
                if victim is None:
                    deferred += opportunities - births - deferred
                    break
            parent_row = _sample_weighted(parent_weights, dead, self.rng)
            if parent_row is None:
                deferred += opportunities - births - deferred
                break

            parent = self.organisms[parent_row]
            child_genome = parent.genome.clone()
            child_genome.mutate(
                self.rng,
                max_hidden=self.cfg.max_hidden_dim,
                events=float(mut_doses[parent_row]),
                structural_prob=float(struct_probs[parent_row]),
            )
            child = Organism(
                org_id=self.next_id,
                parent_id=parent.org_id,
                genome=child_genome,
                born_at=next_round,
                controller_state=child_genome.life.initial_state(),
            )
            self.next_id += 1

            if victim is not None:
                victim_ranks.append(self.organisms[victim].selection_rank())
                dead[victim] = True
                living -= 1
                deaths += 1

            parent_ranks.append(parent.selection_rank())
            parent.last_birth = next_round
            parent.offspring += 1
            children.append(child)
            living += 1
            births += 1

        # Compact surviving originals + newly born children.
        survivors = [org for i, org in enumerate(self.organisms) if not dead[i]]
        survivors.extend(children)
        self.organisms = survivors
        self.round_idx = next_round

        return RoundOutcome(
            round_idx=next_round - 1,
            population_before=originals,
            population_after=len(self.organisms),
            birth_opportunities=opportunities,
            births=births,
            competitive_deaths=deaths,
            deferred_births=deferred,
            protected_count=protected_count,
            mean_parent_rank=float(np.mean(parent_ranks)) if parent_ranks else 0.5,
            mean_victim_rank=float(np.mean(victim_ranks)) if victim_ranks else 0.5,
            mean_mutation_events=float(np.mean(mut_doses)),
            mean_struct_prob=float(np.mean(struct_probs)),
        )
