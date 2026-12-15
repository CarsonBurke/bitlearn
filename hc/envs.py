"""Scattered sequential GPU-vectorized HalfCheetah environments + MuJoCo evaluator.

Each organism runs across `lanes` parallel sequential environments whose episode
boundaries are scattered (staggered phase offsets) and whose initial/reset states
are paired across organisms within each round (matching bitlearn's shared context
per round for low-variance rank comparison). Physical state resets on truncation
at `episode_len` (1000 steps), while the organism's runtime plastic state persists
across episode resets so lifetime return W = sum(r_t) rewards within-life learning.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Tuple

import numpy as np
import torch

from .physics import PhysicsBuffers, RESET_NOISE_SCALE, reset_batch, step_batch


@dataclass
class ScatteredEnvConfig:
    episode_len: int = 1000
    pgs_iters: int = 6
    scatter_phases: bool = True
    warmup_random_scale: float = 0.25


class ScatteredSequentialHalfCheetah:
    """Batched (N_orgs * M_lanes) scattered sequential HalfCheetah envs on GPU."""

    def __init__(
        self,
        num_organisms: int,
        lanes_per_org: int,
        device: torch.device,
        cfg: ScatteredEnvConfig | None = None,
        compile_step: bool = False,
    ) -> None:
        self.num_organisms = num_organisms
        self.lanes = lanes_per_org
        self.batch_size = num_organisms * lanes_per_org
        self.device = device
        self.cfg = cfg or ScatteredEnvConfig()
        self.buf = PhysicsBuffers.create(device)
        # Compile only the fixed-capacity main batch step (warmup uses tiny batch M).
        self._step_main = torch.compile(step_batch) if compile_step else step_batch
        self._step_warm = step_batch

        self.qpos = torch.zeros((self.batch_size, 9), device=device)
        self.qvel = torch.zeros((self.batch_size, 9), device=device)
        self.step_in_ep = torch.zeros((self.batch_size,), device=device, dtype=torch.long)
        self._lane_step_cpu = np.zeros((self.lanes,), dtype=np.int64)
        self.episode_returns = torch.zeros((self.batch_size,), device=device)
        self.rng = torch.Generator(device=device)

    def reset_round(self, round_seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """Reset all (N * M) envs with paired scattered initial conditions per lane.

        Every organism receives the exact same M initial physical states and phase
        offsets in a given round so selection compares organisms on shared contexts.
        """
        self.rng.manual_seed(int(round_seed) & 0x7FFF_FFFF_FFFF_FFFF)
        M = self.lanes
        N = self.num_organisms
        ep_len = self.cfg.episode_len

        # Generate M distinct base initial states, optionally scattered in phase
        # by advancing lane m through staggered short warmup steps.
        base_qpos, base_qvel, _ = reset_batch(M, self.device, generator=self.rng)
        if self.cfg.scatter_phases and M > 1:
            phase_offsets_np = np.array([(m * ep_len) // M for m in range(M)], dtype=np.int64)
            phase_offsets = torch.from_numpy(phase_offsets_np).to(self.device)
            # Short staggered physics warmup (up to 24 steps) so lanes start in
            # genuinely distinct physical poses (grounded, tilted, mid-motion),
            # while lane 0 always starts from the exact HalfCheetah-v4 reset pose.
            max_warm = min(24, M * 4)
            warm_steps = torch.tensor(
                [0 if m == 0 else min(max_warm, 4 * m) for m in range(M)],
                device=self.device,
                dtype=torch.long,
            )
            qp_w, qv_w = base_qpos.clone(), base_qvel.clone()
            for t in range(max_warm):
                act_w = (
                    torch.randn((M, 6), device=self.device, generator=self.rng)
                    * self.cfg.warmup_random_scale
                ).clamp(-1.0, 1.0)
                qp_next, qv_next, _, _ = self._step_warm(
                    qp_w, qv_w, act_w, self.buf, self.cfg.pgs_iters
                )
                active_w = (warm_steps > t).unsqueeze(-1)
                qp_w = torch.where(active_w, qp_next, qp_w)
                qv_w = torch.where(active_w, qv_next, qv_w)
            # Zero rootx so all lanes start at x=0 in clean coordinates.
            qp_w[:, 0] = 0.0
            base_qpos, base_qvel = qp_w, qv_w
        else:
            phase_offsets_np = np.zeros((M,), dtype=np.int64)
            phase_offsets = torch.zeros((M,), device=self.device, dtype=torch.long)

        # Broadcast the M paired lane states across all N organisms -> (N, M, 9) -> (B, 9).
        self.qpos = base_qpos.unsqueeze(0).expand(N, M, 9).reshape(self.batch_size, 9).clone()
        self.qvel = base_qvel.unsqueeze(0).expand(N, M, 9).reshape(self.batch_size, 9).clone()
        self.step_in_ep = (
            phase_offsets.unsqueeze(0).expand(N, M).reshape(self.batch_size).clone()
        )
        self._lane_step_cpu = phase_offsets_np.copy()
        self.episode_returns.zero_()

        obs = torch.cat((self.qpos[:, 1:], self.qvel), dim=-1)
        done = torch.zeros((self.batch_size,), device=self.device)
        return obs, done

    def step(
        self, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Advance all B envs by one control step with zero-sync sequential resets.

        Returns:
            obs: (B, 17) next observation (already reset for truncated lanes)
            reward: (B,) step reward
            done: (B,) float 1.0 if physical episode truncated and reset, else 0.0
            completed_return: (B,) episode return where done==1.0, else 0.0
        """
        qp, qv, obs, reward = self._step_main(
            self.qpos, self.qvel, actions, self.buf, self.cfg.pgs_iters
        )
        self._lane_step_cpu += 1
        lane_trunc = self._lane_step_cpu >= self.cfg.episode_len
        self.episode_returns = self.episode_returns + reward

        # Zero GPU-CPU sync: truncation schedule is deterministic across the M paired lanes.
        if bool(lane_trunc.any()):
            M = self.lanes
            N = self.num_organisms
            trunc_m = torch.from_numpy(lane_trunc).to(self.device)
            truncated = trunc_m.unsqueeze(0).expand(N, M).reshape(self.batch_size)
            done = truncated.to(reward.dtype)
            completed_return = torch.where(
                truncated, self.episode_returns, torch.zeros_like(self.episode_returns)
            )
            fresh_qp, fresh_qv, fresh_obs = reset_batch(
                M, self.device, generator=self.rng, dtype=qp.dtype
            )
            fresh_qp = fresh_qp.unsqueeze(0).expand(N, M, 9).reshape(self.batch_size, 9)
            fresh_qv = fresh_qv.unsqueeze(0).expand(N, M, 9).reshape(self.batch_size, 9)
            fresh_obs = fresh_obs.unsqueeze(0).expand(N, M, 17).reshape(self.batch_size, 17)
            mask = truncated.unsqueeze(-1)
            qp = torch.where(mask, fresh_qp, qp)
            qv = torch.where(mask, fresh_qv, qv)
            obs = torch.where(mask, fresh_obs, obs)
            self._lane_step_cpu[lane_trunc] = 0
            self.step_in_ep = (
                torch.from_numpy(self._lane_step_cpu)
                .to(self.device)
                .unsqueeze(0)
                .expand(N, M)
                .reshape(self.batch_size)
            )
            self.episode_returns = torch.where(
                truncated, torch.zeros_like(self.episode_returns), self.episode_returns
            )
        else:
            done = torch.zeros_like(reward)
            completed_return = torch.zeros_like(reward)

        self.qpos = qp
        self.qvel = qv
        return obs, reward, done, completed_return


def eval_on_real_mujoco(
    policy_step_fn: Callable[[np.ndarray, np.ndarray, float, float], np.ndarray],
    reset_life_fn: Callable[[], None],
    num_episodes: int = 3,
    seed: int = 1,
) -> dict:
    """Evaluate a single organism over sequential episodes on real gymnasium HalfCheetah-v4.

    The organism's runtime state is reset once before episode 0 and persists across
    all `num_episodes` sequential episodes so both initial skill and within-life
    adaptation are measured honestly on real MuJoCo 2.3.3.
    """
    import gymnasium as gym

    env = gym.make("HalfCheetah-v4")
    reset_life_fn()
    ep_returns = []
    prev_act = np.zeros(6, dtype=np.float32)
    prev_rew = 0.0
    prev_done = 0.0

    for ep in range(num_episodes):
        obs, _ = env.reset(seed=seed + ep)
        ep_ret = 0.0
        for _ in range(1000):
            act = np.clip(
                policy_step_fn(obs.astype(np.float32), prev_act, prev_rew, prev_done),
                -1.0,
                1.0,
            )
            obs, rew, term, trunc, _ = env.step(act)
            ep_ret += float(rew)
            prev_act = act
            prev_rew = float(rew)
            prev_done = 1.0 if (term or trunc) else 0.0
            if term or trunc:
                break
        ep_returns.append(ep_ret)
    env.close()
    return {
        "episode_returns": ep_returns,
        "mean_return": float(np.mean(ep_returns)),
        "first_return": float(ep_returns[0]),
        "last_return": float(ep_returns[-1]),
        "adaptation_gain": float(ep_returns[-1] - ep_returns[0]),
    }
