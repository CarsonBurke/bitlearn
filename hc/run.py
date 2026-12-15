"""CLI runner for ROCm GPU-vectorized HalfCheetah plastic-synapse ecology in bitlearn.

Usage example:
  PYTHONPATH=/home/marvin/Documents/repositories/bitlearn \
    /home/marvin/Documents/repositories/cleanrl/.venv/bin/python -u -m hc.run \
    --run-dir runs/hc_eco_v1 --max-population 256 --lanes 4 --life-steps 2000 \
    --rounds 500 --compile
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from .ecology import ContinuousEcology, EcologyConfig
from .envs import ScatteredEnvConfig, ScatteredSequentialHalfCheetah, eval_on_real_mujoco
from .genome import (
    ACT_DIM,
    BatchedPopulationTensors,
    BatchedRuntimeState,
    ContinuousGenome,
    IN_DIM,
    OUT_DIM,
    brain_forward_and_plastic,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="bitlearn GPU-vectorized HalfCheetah energy-pressured plastic ecology"
    )
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--initial-population", type=int, default=64)
    p.add_argument("--max-population", type=int, default=256)
    p.add_argument("--lanes", type=int, default=4, help="Scattered sequential envs per organism")
    p.add_argument("--life-steps", type=int, default=2000, help="Sequential steps per scoring life")
    p.add_argument("--episode-len", type=int, default=1000)
    p.add_argument("--trial-contexts", type=int, default=8)
    p.add_argument("--initial-hidden-dim", type=int, default=16)
    p.add_argument("--max-hidden-dim", type=int, default=64)
    p.add_argument("--life-nodes", type=int, default=8)
    p.add_argument("--plastic-every", type=int, default=1, help="Apply per-synapse plasticity every N steps (0=off)")
    p.add_argument("--scoring", choices=("standalone", "collective"), default="standalone")
    p.add_argument("--collective-beta", type=float, default=0.01)
    p.add_argument("--desc-bit-cost", type=float, default=0.02)
    p.add_argument("--synapse-op-cost", type=float, default=5e-7)
    p.add_argument("--edit-energy-cost", type=float, default=0.005)
    p.add_argument("--pgs-iters", type=int, default=6)
    p.add_argument("--rounds", type=int, default=500)
    p.add_argument("--time-limit-seconds", type=float, default=0.0)
    p.add_argument("--mujoco-eval-every", type=int, default=25)
    p.add_argument("--mujoco-eval-episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--compile", action="store_true", help="Use torch.compile for GPU physics")
    p.add_argument("--no-scatter", action="store_true", help="Disable staggered episode phases")
    return p.parse_args()


def evaluate_single_genome_on_mujoco(
    genome: ContinuousGenome,
    device: torch.device,
    num_episodes: int,
    plastic_every: int,
    seed: int,
) -> dict:
    """Run one organism sequentially on real gymnasium HalfCheetah-v4."""
    pop = BatchedPopulationTensors.pack([genome], lanes=1, device=device)
    rng = torch.Generator(device=device)
    state_holder: list[BatchedRuntimeState] = []
    step_counter = [0]

    def reset_life() -> None:
        rng.manual_seed(seed * 997 + 13)
        state_holder.clear()
        state_holder.append(BatchedRuntimeState(pop))
        step_counter[0] = 0

    @torch.no_grad()
    def step_policy(obs: np.ndarray, prev_act: np.ndarray, prev_rew: float, prev_done: float) -> np.ndarray:
        st = state_holder[0]
        if step_counter[0] > 0:
            st.record_feedback(
                torch.tensor([prev_rew], device=device, dtype=torch.float32),
                torch.tensor([prev_done], device=device, dtype=torch.float32),
            )
        obs_t = torch.from_numpy(obs).to(device).unsqueeze(0)
        act_t, _, _ = st.forward_and_plastic_step(
            pop, obs_t, rng, plastic_every=plastic_every, step_idx=step_counter[0]
        )
        step_counter[0] += 1
        return act_t[0].cpu().numpy()

    return eval_on_real_mujoco(
        step_policy, reset_life, num_episodes=num_episodes, seed=seed
    )


@torch.no_grad()
def evaluate_population_round(
    ecology: ContinuousEcology,
    env: ScatteredSequentialHalfCheetah,
    brain_step_fn,
    max_pop: int,
    max_hidden: int,
    lanes: int,
    life_steps: int,
    plastic_every: int,
    device: torch.device,
    round_seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run all N organisms x M scattered sequential lanes for `life_steps` on GPU.

    Packs organisms into fixed capacity (max_pop, M, H_bucket) so BOTH compiled
    physics and compiled per-synapse plasticity run with zero recompiles!

    Returns:
        context_returns: (N, M) cumulative lifetime reward per lane
        edit_energy: (N,) mean total |dW| edit energy per lane
        authorities: (N, M) mean authority per lane
        adaptation_gains: (N,) (second-half - first-half) return scaled to 1000 steps
    """
    N = len(ecology.organisms)
    M = lanes
    # Bucket H into {16, 32, 64} to avoid recompiling on every +1 node duplication
    # while keeping synapse memory small when genomes are compact.
    cur_max_h = max(o.genome.hidden_dim for o in ecology.organisms)
    if cur_max_h <= 16:
        h_bucket = min(16, max_hidden)
    elif cur_max_h <= 32:
        h_bucket = min(32, max_hidden)
    else:
        h_bucket = max_hidden

    pop = BatchedPopulationTensors.pack(
        [o.genome for o in ecology.organisms],
        lanes=M,
        device=device,
        pad_n=max_pop,
        pad_h=h_bucket,
    )
    runtime = BatchedRuntimeState(pop, step_fn=brain_step_fn)
    torch.manual_seed(int(round_seed * 6364136223846793005 + 1442695040888963407) & 0x7FFF_FFFF_FFFF_FFFF)

    obs_full, _ = env.reset_round(round_seed)
    total_rew = torch.zeros((max_pop, M), device=device)
    first_half_rew = torch.zeros((max_pop, M), device=device)
    second_half_rew = torch.zeros((max_pop, M), device=device)
    total_edit = torch.zeros((max_pop, M), device=device)
    total_auth = torch.zeros((max_pop, M), device=device)
    half = life_steps // 2

    for step in range(life_steps):
        actions, auth, edit_e = runtime.forward_and_plastic_step(
            pop, obs_full, plastic_every=plastic_every, step_idx=step
        )
        obs_full, rew_full, done_full, _ = env.step(actions)
        runtime.record_feedback(rew_full, done_full)
        rew_nm = rew_full.view(max_pop, M)
        total_rew += rew_nm
        if step < half:
            first_half_rew += rew_nm
        else:
            second_half_rew += rew_nm
        total_edit += edit_e
        total_auth += auth.view(max_pop, M)

    # Slice back to the N living organisms (exclude padding slots).
    scale = 1000.0 / max(1, life_steps - half)
    first_scale = 1000.0 / max(1, half)
    adapt = (second_half_rew[:N] * scale - first_half_rew[:N] * first_scale).mean(dim=1)

    return (
        total_rew[:N].cpu().numpy(),
        total_edit[:N].mean(dim=1).cpu().numpy(),
        (total_auth[:N] / float(life_steps)).cpu().numpy(),
        adapt.cpu().numpy(),
    )


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    run_dir: Path = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = run_dir / "tb"
    writer = SummaryWriter(log_dir=str(tb_dir))
    metrics_path = run_dir / "metrics.jsonl"

    eco_cfg = EcologyConfig(
        initial_population=args.initial_population,
        max_population=args.max_population,
        max_hidden_dim=args.max_hidden_dim,
        initial_hidden_dim=args.initial_hidden_dim,
        life_nodes=args.life_nodes,
        trial_contexts=args.trial_contexts,
        scoring_mode=args.scoring,
        collective_beta=args.collective_beta,
        desc_bit_cost=args.desc_bit_cost,
        synapse_op_cost=args.synapse_op_cost,
        edit_energy_cost=args.edit_energy_cost,
    )
    with open(run_dir / "config.json", "w") as f:
        json.dump({"args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "ecology": asdict(eco_cfg)}, f, indent=2)

    ecology = ContinuousEcology(eco_cfg, seed=args.seed)
    env = ScatteredSequentialHalfCheetah(
        num_organisms=args.max_population,
        lanes_per_org=args.lanes,
        device=device,
        cfg=ScatteredEnvConfig(
            episode_len=args.episode_len,
            pgs_iters=args.pgs_iters,
            scatter_phases=not args.no_scatter,
        ),
        compile_step=args.compile,
    )
    brain_step_fn = (
        torch.compile(brain_forward_and_plastic) if args.compile else brain_forward_and_plastic
    )
    t_start = time.monotonic()
    total_env_steps = 0
    best_mujoco_ret = float("-inf")
    best_sim_ep_ret = float("-inf")
    ep_scale = 1000.0 / float(args.life_steps)

    print(
        f"[hc-ecology] device={device} init_pop={args.initial_population} "
        f"quota={args.max_population} lanes={args.lanes} life_steps={args.life_steps} "
        f"scoring={args.scoring} compile={args.compile} scatter={not args.no_scatter}",
        flush=True,
    )

    for r in range(args.rounds):
        if args.time_limit_seconds > 0.0 and (time.monotonic() - t_start) >= args.time_limit_seconds:
            print(f"[hc-ecology] time limit {args.time_limit_seconds}s reached at round {r}", flush=True)
            break

        t_round = time.monotonic()
        N = len(ecology.organisms)
        round_seed = args.seed * 1_000_003 + r * 7919 + 17

        ctx_ret, edit_e, auths, adapt_gains = evaluate_population_round(
            ecology=ecology,
            env=env,
            brain_step_fn=brain_step_fn,
            max_pop=args.max_population,
            max_hidden=args.max_hidden_dim,
            lanes=args.lanes,
            life_steps=args.life_steps,
            plastic_every=args.plastic_every,
            device=device,
            round_seed=round_seed,
        )
        if device.type == "cuda":
            torch.cuda.synchronize()

        scores, desc_rent, met_cost = ecology.compute_scores(
            ctx_ret, edit_e, auths, life_steps=args.life_steps
        )
        mean_life_ret = np.mean(ctx_ret, axis=1)
        best_idx = int(np.argmax(scores))
        best_ret_idx = int(np.argmax(mean_life_ret))
        best_org_genome = ecology.organisms[best_idx].genome.clone()
        best_ret_genome = ecology.organisms[best_ret_idx].genome.clone()

        # Gather structural/description diagnostics before turnover.
        desc_bits_arr = np.array([o.genome.description_bits() for o in ecology.organisms])
        param_counts = [o.genome.inherited_param_counts() for o in ecology.organisms]
        nz_body_arr = np.array([p[1] for p in param_counts], dtype=np.float64)
        nz_plast_arr = np.array([p[2] for p in param_counts], dtype=np.float64)
        hid_arr = np.array([o.genome.hidden_dim for o in ecology.organisms], dtype=np.float64)
        plast_active_frac = float(np.mean(nz_plast_arr > 0))

        outcome = ecology.step_round(scores, mean_life_ret, adapt_gains)

        round_dt = time.monotonic() - t_round
        round_steps = N * args.lanes * args.life_steps
        total_env_steps += round_steps
        sps = round_steps / max(round_dt, 1e-6)

        best_ep_equiv = float(mean_life_ret[best_ret_idx] * ep_scale)
        mean_ep_equiv = float(np.mean(mean_life_ret) * ep_scale)
        if best_ep_equiv > best_sim_ep_ret:
            best_sim_ep_ret = best_ep_equiv
            with open(run_dir / "best_sim_genome.pkl", "wb") as f:
                pickle.dump(best_ret_genome, f)

        # TensorBoard logging (indexed by total_env_steps for direct CleanRL comparison!).
        writer.add_scalar("fitness/best_ep_return_equiv", best_ep_equiv, total_env_steps)
        writer.add_scalar("fitness/mean_ep_return_equiv", mean_ep_equiv, total_env_steps)
        writer.add_scalar("fitness/best_net_score", float(scores[best_idx]), total_env_steps)
        writer.add_scalar("fitness/mean_net_score", float(np.mean(scores)), total_env_steps)
        writer.add_scalar("learning/mean_adaptation_gain", float(np.mean(adapt_gains)), total_env_steps)
        writer.add_scalar("learning/best_adaptation_gain", float(np.max(adapt_gains)), total_env_steps)
        writer.add_scalar("learning/frac_plastic_active", plast_active_frac, total_env_steps)
        writer.add_scalar("learning/mean_edit_energy", float(np.mean(edit_e)), total_env_steps)
        writer.add_scalar("energy/mean_desc_bits", float(np.mean(desc_bits_arr)), total_env_steps)
        writer.add_scalar("energy/best_desc_bits", float(desc_bits_arr[best_idx]), total_env_steps)
        writer.add_scalar("energy/mean_nz_body", float(np.mean(nz_body_arr)), total_env_steps)
        writer.add_scalar("energy/mean_nz_plast", float(np.mean(nz_plast_arr)), total_env_steps)
        writer.add_scalar("energy/mean_hidden_dim", float(np.mean(hid_arr)), total_env_steps)
        writer.add_scalar("energy/mean_metabolic_cost", float(np.mean(met_cost)), total_env_steps)
        writer.add_scalar("ecology/population", outcome.population_after, total_env_steps)
        writer.add_scalar("ecology/births", outcome.births, total_env_steps)
        writer.add_scalar("ecology/deaths", outcome.competitive_deaths, total_env_steps)
        writer.add_scalar("ecology/protected", outcome.protected_count, total_env_steps)
        writer.add_scalar("ecology/mean_mutation_events", outcome.mean_mutation_events, total_env_steps)
        writer.add_scalar("ecology/mean_struct_prob", outcome.mean_struct_prob, total_env_steps)
        writer.add_scalar("ecology/mean_parent_rank", outcome.mean_parent_rank, total_env_steps)
        writer.add_scalar("ecology/mean_victim_rank", outcome.mean_victim_rank, total_env_steps)
        writer.add_scalar("perf/env_sps", sps, total_env_steps)
        writer.add_scalar("perf/round", r, total_env_steps)

        row = {
            "round": r,
            "total_env_steps": total_env_steps,
            "pop": outcome.population_after,
            "best_ep_equiv": round(best_ep_equiv, 2),
            "mean_ep_equiv": round(mean_ep_equiv, 2),
            "best_score": round(float(scores[best_idx]), 2),
            "mean_adapt": round(float(np.mean(adapt_gains)), 2),
            "mean_desc_bits": round(float(np.mean(desc_bits_arr)), 1),
            "mean_nz_body": round(float(np.mean(nz_body_arr)), 1),
            "mean_nz_plast": round(float(np.mean(nz_plast_arr)), 1),
            "mean_hid": round(float(np.mean(hid_arr)), 2),
            "mut_dose": round(outcome.mean_mutation_events, 2),
            "sps": round(sps, 0),
        }

        if args.mujoco_eval_every > 0 and (r % args.mujoco_eval_every == 0 or r == args.rounds - 1):
            mj = evaluate_single_genome_on_mujoco(
                best_ret_genome,
                device=device,
                num_episodes=args.mujoco_eval_episodes,
                plastic_every=args.plastic_every,
                seed=args.seed,
            )
            writer.add_scalar("mujoco_eval/mean_return", mj["mean_return"], total_env_steps)
            writer.add_scalar("mujoco_eval/first_return", mj["first_return"], total_env_steps)
            writer.add_scalar("mujoco_eval/last_return", mj["last_return"], total_env_steps)
            writer.add_scalar("mujoco_eval/adaptation_gain", mj["adaptation_gain"], total_env_steps)
            row["mujoco_mean"] = round(mj["mean_return"], 2)
            row["mujoco_adapt"] = round(mj["adaptation_gain"], 2)
            if mj["mean_return"] > best_mujoco_ret:
                best_mujoco_ret = mj["mean_return"]
                with open(run_dir / "best_mujoco_genome.pkl", "wb") as f:
                    pickle.dump(best_ret_genome, f)

        with open(metrics_path, "a") as f:
            f.write(json.dumps(row) + "\n")

        if r % 10 == 0 or "mujoco_mean" in row or r == args.rounds - 1:
            mj_str = (
                f" | mujoco={row['mujoco_mean']:.1f} (adapt={row['mujoco_adapt']:+.1f})"
                if "mujoco_mean" in row
                else ""
            )
            print(
                f"round={r:4d} steps={total_env_steps/1e6:6.2f}M pop={outcome.population_after:3d} "
                f"best_ep={best_ep_equiv:7.1f} mean_ep={mean_ep_equiv:7.1f} "
                f"bits={row['mean_desc_bits']:6.0f} (b={row['mean_nz_body']:.0f},p={row['mean_nz_plast']:.0f}) "
                f"H={row['mean_hid']:.1f} mut={row['mut_dose']:.2f} sps={sps:,.0f}{mj_str}",
                flush=True,
            )

    writer.close()


if __name__ == "__main__":
    main()
