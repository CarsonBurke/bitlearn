"""Fast ROCm GPU multi-island biological evolution of a Pure Bilinear Self-Routing
Field Computer (`origin/CarsonBurke/universal-substrate`) on HalfCheetah-v4.

Zero backprop, zero TD critic, zero Adam/SGD, zero hand-crafted exploration
bonuses or arbitrary description-rent knobs:
  - Compact universal substrate: 1..4 pure bilinear rules (656 floats each)
    routing 4 particles across a 256-cell blank writable field in R^8.
  - Scattered sequential envs: each organism runs multiple sequential episodes
    across staggered lanes while its field memory persists across episode resets.
  - Exact multi-island order-based rank evolution with channel crossover,
    collapse-free log-uniform multi-scale mutation, neutral gene duplication,
    and periodic ring migration (ported directly from src/field/mod.rs).
  - Ground-truth real `gymnasium` HalfCheetah-v4 (1,000-step sequential episodes)
    validation + memory/closed-loop diagnostics logged directly to TensorBoard.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from .envs import ScatteredEnvConfig, ScatteredSequentialHalfCheetah, eval_on_real_mujoco
from .field import (
    CLAMP,
    D,
    FieldGenome,
    FieldLayout,
    init_field_state,
    inject_hc_boundary,
    pack_field_population,
    step_particles_gpu,
)
from .physics import PhysicsBuffers, step_batch


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ROCm GPU multi-island bilinear field computer evolution on HalfCheetah-v4"
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--pop", type=int, default=512)
    p.add_argument("--islands", type=int, default=8)
    p.add_argument("--lanes", type=int, default=4, help="Scattered sequential env lanes per organism")
    p.add_argument("--life-steps", type=int, default=600, help="Total sequential steps per lane per gen")
    p.add_argument("--episode-len", type=int, default=300, help="Physical env reset period inside a life")
    p.add_argument("--cells", type=int, default=256, help="Writable field cells (power of 2)")
    p.add_argument("--particles", type=int, default=4, help="Active self-routing particles")
    p.add_argument("--steps-per-env", type=int, default=2, help="Bilinear field ticks per env step")
    p.add_argument("--pgs-iters", type=int, default=4, help="Contact/limit solver iterations per substep")
    p.add_argument("--gens", type=int, default=2000)
    p.add_argument("--select-frac", type=float, default=0.25)
    p.add_argument("--select-rank-temp", type=float, default=0.15)
    p.add_argument("--explore-frac", type=float, default=0.05)
    p.add_argument("--crossover-p", type=float, default=0.25)
    p.add_argument("--migrate-every", type=int, default=25)
    p.add_argument("--mujoco-eval-every", type=int, default=20)
    p.add_argument("--mujoco-eval-episodes", type=int, default=3)
    p.add_argument("--time-limit-seconds", type=float, default=0.0)
    p.add_argument("--resume", type=Path, default=None)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--no-scatter", action="store_true")
    return p.parse_args()


def fused_field_physics_step(
    qpos: torch.Tensor,
    qvel: torch.Tensor,
    obs: torch.Tensor,
    prev_act: torch.Tensor,
    prev_rew: torch.Tensor,
    prev_done: torch.Tensor,
    field: torch.Tensor,
    particles: torch.Tensor,
    pos_a: torch.Tensor,
    pos_b: torch.Tensor,
    rules_bp: torch.Tensor,
    buf: PhysicsBuffers,
    n_cells: int,
    steps_per_env: int,
    pgs_iters: int,
) -> Tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """One fused GPU step: inject HalfCheetah sensors -> bilinear field ticks -> physics step."""
    field = inject_hc_boundary(field, obs, prev_act, prev_rew, prev_done)
    for _ in range(steps_per_env):
        field, particles, pos_a, pos_b = step_particles_gpu(
            field, particles, pos_a, pos_b, rules_bp, n_cells
        )
    act = torch.tanh(particles[:, 0, 2:8])
    qpos_n, qvel_n, obs_n, rew = step_batch(qpos, qvel, act, buf, pgs_iters=pgs_iters)
    return qpos_n, qvel_n, obs_n, rew, act, field, particles, pos_a, pos_b


@torch.no_grad()
def evaluate_field_on_mujoco(
    genome: FieldGenome,
    layout: FieldLayout,
    device: torch.device,
    num_episodes: int = 3,
    seed: int = 1,
    reset_field_each_ep: bool = False,
    zero_obs: bool = False,
) -> dict:
    """Evaluate one FieldGenome on real gymnasium HalfCheetah-v4 (1,000-step episodes)."""
    rules_bp = pack_field_population([genome], layout.n_particles, lanes=1, device=device)
    state: list = []

    def reset_life() -> None:
        state.clear()
        state.extend(init_field_state(1, layout, device))

    def step_policy(obs: np.ndarray, prev_act: np.ndarray, prev_rew: float, prev_done: float) -> np.ndarray:
        if reset_field_each_ep and prev_done > 0.5:
            reset_life()
        field, particles, pos_a, pos_b = state[0], state[1], state[2], state[3]
        obs_in = np.zeros_like(obs) if zero_obs else obs
        obs_t = torch.from_numpy(obs_in).to(device).unsqueeze(0)
        pa_t = torch.from_numpy(prev_act).to(device).unsqueeze(0)
        pr_t = torch.tensor([prev_rew], device=device, dtype=torch.float32)
        pd_t = torch.tensor([prev_done], device=device, dtype=torch.float32)
        field = inject_hc_boundary(field, obs_t, pa_t, pr_t, pd_t)
        for _ in range(layout.steps_per_env):
            field, particles, pos_a, pos_b = step_particles_gpu(
                field, particles, pos_a, pos_b, rules_bp, layout.n_cells
            )
        state[0], state[1], state[2], state[3] = field, particles, pos_a, pos_b
        return torch.tanh(particles[0, 0, 2:8]).cpu().numpy()

    return eval_on_real_mujoco(step_policy, reset_life, num_episodes=num_episodes, seed=seed)


@torch.no_grad()
def evaluate_population_gpu(
    pop: List[FieldGenome],
    layout: FieldLayout,
    env: ScatteredSequentialHalfCheetah,
    fused_step_fn,
    life_steps: int,
    pgs_iters: int,
    device: torch.device,
    gen_seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate all N organisms x M scattered sequential lanes for `life_steps` on GPU.

    Returns:
        ep_equiv_returns: (N,) mean return per organism scaled to 1,000-step HalfCheetah episode
        within_life_gain: (N,) (second-half - first-half) return scaled to 1,000 steps
    """
    N = len(pop)
    M = env.lanes
    B = N * M
    rules_bp = pack_field_population(pop, layout.n_particles, lanes=M, device=device)

    obs, done = env.reset_round(gen_seed)
    qpos, qvel = env.qpos, env.qvel
    field, particles, pos_a, pos_b = init_field_state(B, layout, device)
    prev_act = torch.zeros((B, 6), device=device)
    prev_rew = torch.zeros((B,), device=device)

    total_rew = torch.zeros((B,), device=device)
    first_half = torch.zeros((B,), device=device)
    second_half = torch.zeros((B,), device=device)
    half = life_steps // 2

    from .physics import reset_batch

    for step in range(life_steps):
        qpos, qvel, obs, rew, act, field, particles, pos_a, pos_b = fused_step_fn(
            qpos,
            qvel,
            obs,
            prev_act,
            prev_rew,
            done,
            field,
            particles,
            pos_a,
            pos_b,
            rules_bp,
            env.buf,
            layout.n_cells,
            layout.steps_per_env,
            pgs_iters,
        )
        total_rew += rew
        if step < half:
            first_half += rew
        else:
            second_half += rew

        # Zero-sync deterministic scattered episode reset (field memory persists!).
        env._lane_step_cpu += 1
        lane_trunc = env._lane_step_cpu >= env.cfg.episode_len
        if bool(lane_trunc.any()):
            trunc_m = torch.from_numpy(lane_trunc).to(device)
            truncated = trunc_m.unsqueeze(0).expand(N, M).reshape(B)
            done = truncated.to(rew.dtype)
            fresh_qp, fresh_qv, fresh_obs = reset_batch(M, device, generator=env.rng)
            fresh_qp = fresh_qp.unsqueeze(0).expand(N, M, 9).reshape(B, 9)
            fresh_qv = fresh_qv.unsqueeze(0).expand(N, M, 9).reshape(B, 9)
            fresh_obs = fresh_obs.unsqueeze(0).expand(N, M, 17).reshape(B, 17)
            mask = truncated.unsqueeze(-1)
            qpos = torch.where(mask, fresh_qp, qpos)
            qvel = torch.where(mask, fresh_qv, qvel)
            obs = torch.where(mask, fresh_obs, obs)
            env._lane_step_cpu[lane_trunc] = 0
        else:
            done = torch.zeros_like(rew)

        prev_act = act
        prev_rew = rew

    env.qpos, env.qvel = qpos, qvel

    ep_scale = 1000.0 / float(life_steps)
    ep_equiv = (total_rew.view(N, M).mean(dim=1) * ep_scale).cpu().numpy()
    s1 = 1000.0 / max(1, half)
    s2 = 1000.0 / max(1, life_steps - half)
    gain = (second_half.view(N, M) * s2 - first_half.view(N, M) * s1).mean(dim=1).cpu().numpy()
    return ep_equiv, gain


def reproduce_multi_island(
    pop: List[FieldGenome],
    scores: np.ndarray,
    n_islands: int,
    n_particles: int,
    select_frac: float,
    select_rank_temp: float,
    explore_frac: float,
    crossover_p: float,
    migrate_every: int,
    gen: int,
    rng: np.random.Generator,
) -> List[FieldGenome]:
    """Exact port of src/field/mod.rs::evolve_pop multi-island rank selection + ring migration."""
    n_pop = len(pop)
    n_islands = max(1, min(n_islands, n_pop))
    next_pop: List[FieldGenome] = []

    for isl in range(n_islands):
        lo = (isl * n_pop) // n_islands
        hi = ((isl + 1) * n_pop) // n_islands
        isl_len = hi - lo
        # Sort descending (higher HalfCheetah return is better).
        order = sorted(range(lo, hi), key=lambda idx: -float(scores[idx]))

        pool = max(1, min(isl_len, int(round(isl_len * select_frac))))
        denom = max(1e-6, select_rank_temp * float(pool))
        weights = np.exp(-np.arange(pool, dtype=np.float64) / denom)
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]

        def pick_parent() -> int:
            if rng.random() < explore_frac:
                return order[int(rng.integers(0, isl_len))]
            u = float(rng.random())
            r = int(np.searchsorted(cdf, u, side="left"))
            return order[min(r, pool - 1)]

        for _ in range(isl_len):
            pa = pick_parent()
            if isl_len > 1 and rng.random() < crossover_p:
                pb = pick_parent()
                for _ in range(4):
                    if pb != pa:
                        break
                    pb = pick_parent()
                if pb == pa:
                    pb = order[(int(rng.integers(0, isl_len - 1)) + 1) % isl_len]
                    if pb == pa:
                        pb = lo + 1 if pa == lo else lo
                child = pop[pa].crossover_channels(pop[pb], rng).mutate_bio(n_particles, rng)
            else:
                child = pop[pa].mutate_bio(n_particles, rng)
            next_pop.append(child)

    # Periodic ring migration between islands (1 migrant per island).
    if n_islands > 1 and migrate_every > 0 and (gen + 1) % migrate_every == 0:
        migrants = []
        for isl in range(n_islands):
            lo = (isl * n_pop) // n_islands
            hi = ((isl + 1) * n_pop) // n_islands
            migrants.append(next_pop[int(rng.integers(lo, hi))].clone())
        for isl in range(n_islands):
            dst_isl = (isl + 1) % n_islands
            lo = (dst_isl * n_pop) // n_islands
            hi = ((dst_isl + 1) * n_pop) // n_islands
            next_pop[int(rng.integers(lo, hi))] = migrants[isl]

    return next_pop


def main() -> None:
    args = parse_args()
    assert (args.cells & (args.cells - 1)) == 0 and args.cells >= 8, "--cells must be power of 2 >= 8"
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(run_dir / "tb"))
    metrics_path = run_dir / "metrics.jsonl"

    layout = FieldLayout(
        n_cells=args.cells,
        n_particles=args.particles,
        steps_per_env=args.steps_per_env,
    )
    with open(run_dir / "config.json", "w") as f:
        json.dump(
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            f,
            indent=2,
        )

    rng = np.random.default_rng(args.seed)
    if args.resume is not None:
        seed_g = FieldGenome.from_dict(json.loads(args.resume.read_text()))
        pop = [seed_g.clone()] + [
            seed_g.mutate_bio(layout.n_particles, rng) for _ in range(args.pop - 1)
        ]
    else:
        pop = [FieldGenome.random_diverse(rng) for _ in range(args.pop)]

    env = ScatteredSequentialHalfCheetah(
        num_organisms=args.pop,
        lanes_per_org=args.lanes,
        device=device,
        cfg=ScatteredEnvConfig(
            episode_len=args.episode_len,
            pgs_iters=args.pgs_iters,
            scatter_phases=not args.no_scatter,
        ),
        compile_step=False,  # fused_step_fn compiles field + physics together!
    )
    fused_step_fn = (
        torch.compile(fused_field_physics_step) if args.compile else fused_field_physics_step
    )

    print(
        f"[hc-field] device={device} pop={args.pop} islands={args.islands} lanes={args.lanes} "
        f"(B={args.pop * args.lanes}) life={args.life_steps} (ep={args.episode_len}) "
        f"cells={layout.n_cells} particles={layout.n_particles} ticks={layout.steps_per_env} "
        f"pgs={args.pgs_iters} compile={args.compile} scatter={not args.no_scatter}",
        flush=True,
    )

    t_start = time.monotonic()
    total_env_steps = 0
    best_ever_sim = float("-inf")
    best_ever_mujoco = float("-inf")
    gen0_mujoco: float | None = None
    best_hist: deque[float] = deque(maxlen=51)
    best_mujoco_genome: FieldGenome | None = None

    for gen in range(args.gens):
        if args.time_limit_seconds > 0.0 and (time.monotonic() - t_start) >= args.time_limit_seconds:
            print(f"[hc-field] time limit {args.time_limit_seconds}s reached at gen {gen}", flush=True)
            break

        t_gen = time.monotonic()
        gen_seed = args.seed * 1_000_003 + gen * 7919 + 17
        ep_returns, within_gains = evaluate_population_gpu(
            pop=pop,
            layout=layout,
            env=env,
            fused_step_fn=fused_step_fn,
            life_steps=args.life_steps,
            pgs_iters=args.pgs_iters,
            device=device,
            gen_seed=gen_seed,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()

        gen_steps = args.pop * args.lanes * args.life_steps
        total_env_steps += gen_steps

        order = np.argsort(-ep_returns)
        best_idx = int(order[0])
        best_sim = float(ep_returns[best_idx])
        top10_sim = float(np.mean(ep_returns[order[: max(1, args.pop // 10)]]))
        med_sim = float(np.median(ep_returns))
        mean_sim = float(np.mean(ep_returns))
        best_genome = pop[best_idx].clone()

        if best_sim > best_ever_sim:
            best_ever_sim = best_sim
            (run_dir / "best_sim_genome.json").write_text(json.dumps(best_genome.to_dict()))

        best_hist.append(best_sim)
        delta_50g = best_sim - best_hist[0] if len(best_hist) > 1 else 0.0

        # Island-best diversity spread.
        isl_bests = []
        for isl in range(args.islands):
            lo = (isl * args.pop) // args.islands
            hi = ((isl + 1) * args.pop) // args.islands
            isl_bests.append(float(np.max(ep_returns[lo:hi])))
        island_spread = float(np.std(isl_bests))
        mean_rules = float(np.mean([g.n_rules for g in pop]))
        best_rules = best_genome.n_rules

        # Reproduce next generation via exact multi-island biological evolution.
        pop = reproduce_multi_island(
            pop=pop,
            scores=ep_returns,
            n_islands=args.islands,
            n_particles=layout.n_particles,
            select_frac=args.select_frac,
            select_rank_temp=args.select_rank_temp,
            explore_frac=args.explore_frac,
            crossover_p=args.crossover_p,
            migrate_every=args.migrate_every,
            gen=gen,
            rng=rng,
        )

        gen_dt = time.monotonic() - t_gen
        sps = gen_steps / max(gen_dt, 1e-6)
        elapsed_min = max((time.monotonic() - t_start) / 60.0, 1e-6)
        gens_per_min = (gen + 1) / elapsed_min

        # Crystal-clear TensorBoard metrics (CleanRL-compatible tags + progress + diagnostics).
        writer.add_scalar("charts/episodic_return", best_sim, total_env_steps)
        writer.add_scalar("charts/pop_top10_return", top10_sim, total_env_steps)
        writer.add_scalar("charts/pop_median_return", med_sim, total_env_steps)
        writer.add_scalar("charts/pop_mean_return", mean_sim, total_env_steps)
        writer.add_scalar("charts/best_ever_sim_return", best_ever_sim, total_env_steps)
        writer.add_scalar("progress/delta_50gen", delta_50g, total_env_steps)
        writer.add_scalar("learning/sim_within_life_gain_best", float(within_gains[best_idx]), total_env_steps)
        writer.add_scalar("learning/sim_within_life_gain_mean", float(np.mean(within_gains)), total_env_steps)
        writer.add_scalar("genome/mean_rules", mean_rules, total_env_steps)
        writer.add_scalar("genome/best_rules", float(best_rules), total_env_steps)
        writer.add_scalar("genome/island_best_spread", island_spread, total_env_steps)
        writer.add_scalar("perf/env_sps", sps, total_env_steps)
        writer.add_scalar("perf/sec_per_gen", gen_dt, total_env_steps)
        writer.add_scalar("perf/gens_per_min", gens_per_min, total_env_steps)
        writer.add_scalar("perf/generation", float(gen), total_env_steps)

        row = {
            "gen": gen,
            "total_env_steps": total_env_steps,
            "best_sim": round(best_sim, 2),
            "top10_sim": round(top10_sim, 2),
            "med_sim": round(med_sim, 2),
            "delta_50g": round(delta_50g, 2),
            "rules_mean": round(mean_rules, 2),
            "rules_best": best_rules,
            "island_spread": round(island_spread, 1),
            "sps": round(sps, 0),
            "sec_per_gen": round(gen_dt, 3),
        }

        # Periodic real MuJoCo HalfCheetah-v4 ground-truth validation + ablations!
        if args.mujoco_eval_every > 0 and (gen % args.mujoco_eval_every == 0 or gen == args.gens - 1):
            mj = evaluate_field_on_mujoco(
                best_genome,
                layout,
                device=device,
                num_episodes=args.mujoco_eval_episodes,
                seed=args.seed,
            )
            mj_mean = mj["mean_return"]
            if gen0_mujoco is None:
                gen0_mujoco = mj_mean
            if mj_mean > best_ever_mujoco:
                best_ever_mujoco = mj_mean
                best_mujoco_genome = best_genome.clone()
                (run_dir / "best_mujoco_genome.json").write_text(
                    json.dumps(best_mujoco_genome.to_dict())
                )

            sim_to_real = mj_mean / best_sim if abs(best_sim) > 10.0 else 1.0
            writer.add_scalar("charts/mujoco_episodic_return", mj_mean, total_env_steps)
            writer.add_scalar("charts/mujoco_best_ever", best_ever_mujoco, total_env_steps)
            writer.add_scalar("progress/mujoco_delta_from_gen0", mj_mean - gen0_mujoco, total_env_steps)
            writer.add_scalar("learning/mujoco_ep1_return", mj["first_return"], total_env_steps)
            writer.add_scalar("learning/mujoco_ep_last_return", mj["last_return"], total_env_steps)
            writer.add_scalar("learning/mujoco_within_life_gain", mj["adaptation_gain"], total_env_steps)
            writer.add_scalar("learning/sim_to_real_ratio", sim_to_real, total_env_steps)

            row["mujoco_mean"] = round(mj_mean, 2)
            row["mujoco_best_ever"] = round(best_ever_mujoco, 2)
            row["mujoco_ep1"] = round(mj["first_return"], 2)
            row["mujoco_ep_last"] = round(mj["last_return"], 2)
            row["sim_to_real"] = round(sim_to_real, 3)

            # Deeper memory & closed-loop ablation every 5x mujoco evals (e.g., every 100 gens).
            if gen > 0 and gen % (args.mujoco_eval_every * 5) == 0:
                mj_reset = evaluate_field_on_mujoco(
                    best_genome, layout, device=device, num_episodes=args.mujoco_eval_episodes,
                    seed=args.seed, reset_field_each_ep=True,
                )
                mj_blind = evaluate_field_on_mujoco(
                    best_genome, layout, device=device, num_episodes=1,
                    seed=args.seed, zero_obs=True,
                )
                mem_gain = mj_mean - mj_reset["mean_return"]
                cl_gain = mj["first_return"] - mj_blind["first_return"]
                writer.add_scalar("learning/memory_ablation_gain", mem_gain, total_env_steps)
                writer.add_scalar("learning/closed_loop_ablation_gain", cl_gain, total_env_steps)
                row["memory_gain"] = round(mem_gain, 2)
                row["closed_loop_gain"] = round(cl_gain, 2)

        writer.flush()
        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")

        if gen % 5 == 0 or "mujoco_mean" in row or gen == args.gens - 1:
            mj_txt = (
                f" | MUJOCO {row['mujoco_mean']:+7.1f} (best {row['mujoco_best_ever']:+7.1f}, "
                f"ep1->3 {row['mujoco_ep1']:+.0f}->{row['mujoco_ep_last']:+.0f}, s2r {row['sim_to_real']:.2f})"
                if "mujoco_mean" in row
                else ""
            )
            print(
                f"gen {gen:4d} | sim {best_sim:+7.1f} (top10 {top10_sim:+7.1f}, med {med_sim:+7.1f}) "
                f"| Δ50g {delta_50g:+6.1f} | rules {mean_rules:.2f}(b:{best_rules}) "
                f"| {sps/1e6:.2f}M SPS ({gen_dt:.2f}s/g){mj_txt}",
                flush=True,
            )

    writer.close()


if __name__ == "__main__":
    main()
