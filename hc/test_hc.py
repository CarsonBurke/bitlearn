"""Unit tests pinning HalfCheetah GPU physics parity, scattered envs, KT rent,
neutral structural growth, and bitlearn-faithful fair-trial quota ecology."""

from __future__ import annotations

import math

import gymnasium as gym
import mujoco
import numpy as np
import torch

from hc.ecology import (
    ContinuousEcology,
    EcologyConfig,
    average_tied_ranks,
    leave_one_out_collective_advantage,
)
from hc.envs import ScatteredEnvConfig, ScatteredSequentialHalfCheetah
from hc.field import (
    FieldGenome,
    FieldLayout,
    init_field_state,
    inject_hc_boundary,
    pack_field_population,
    step_particles_gpu,
)
from hc.field_evolve import fused_field_physics_step, reproduce_multi_island
from hc.genome import (
    BatchedPopulationTensors,
    BatchedRuntimeState,
    ContinuousGenome,
    kt_flag_bits,
)
from hc.physics import (
    PhysicsBuffers,
    _spd9_inv,
    forward_kinematics,
    mass_matrix_and_bias,
    step_batch,
)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def test_physics_exact_mujoco_kinematics_mass_and_bias() -> None:
    device = _device()
    buf = PhysicsBuffers.create(device)
    env = gym.make("HalfCheetah-v4")
    m, d = env.unwrapped.model, env.unwrapped.data

    rng = np.random.default_rng(7)
    for _ in range(5):
        qpos_np = rng.uniform(-0.4, 0.4, size=9)
        qvel_np = rng.uniform(-1.5, 1.5, size=9)
        d.qpos[:] = qpos_np
        d.qvel[:] = qvel_np
        mujoco.mj_forward(m, d)
        M_mj = np.zeros((9, 9))
        mujoco.mj_fullM(m, M_mj, d.qM)

        qp = torch.tensor(qpos_np, device=device, dtype=torch.float32).unsqueeze(0)
        qv = torch.tensor(qvel_np, device=device, dtype=torch.float32).unsqueeze(0)
        M_gpu, bias_gpu, jx, jz, _, _ = mass_matrix_and_bias(qp, qv, buf)
        _, _, cx, cz, _, _, _ = forward_kinematics(qp, buf)

        jxz = np.stack([jx[0].cpu().numpy(), jz[0].cpu().numpy()], axis=-1)
        cxz = np.stack([cx[0].cpu().numpy(), cz[0].cpu().numpy()], axis=-1)
        assert np.max(np.abs(d.xpos[1:, [0, 2]] - jxz)) < 1e-5
        assert np.max(np.abs(d.xipos[1:, [0, 2]] - cxz)) < 1e-5
        assert np.max(np.abs(M_mj - M_gpu[0].cpu().numpy())) < 1e-4
        assert np.max(np.abs(d.qfrc_bias - bias_gpu[0].cpu().numpy())) < 2e-4
    env.close()


def test_spd9_inv_matches_identity() -> None:
    device = _device()
    X = torch.randn(32, 9, 9, device=device)
    A = X @ X.transpose(1, 2) + 0.5 * torch.eye(9, device=device)
    err = (A @ _spd9_inv(A) - torch.eye(9, device=device)).abs().max().item()
    assert err < 1e-4


def test_physics_gait_correlation_against_mujoco() -> None:
    device = _device()
    buf = PhysicsBuffers.create(device)
    env = gym.make("HalfCheetah-v4")
    env.reset(seed=0)
    env.unwrapped.data.qpos[:] = 0.0
    env.unwrapped.data.qvel[:] = 0.0
    mujoco.mj_forward(env.unwrapped.model, env.unwrapped.data)

    qp = torch.zeros((1, 9), device=device)
    qv = torch.zeros((1, 9), device=device)
    mj_rews, gpu_rews = [], []
    phase = np.array([0.0, -0.8, 0.4, 2.5, 1.7, 2.9], dtype=np.float32)
    for t in range(150):
        act = np.sin(0.4 * t + phase)
        _, r_mj, _, _, _ = env.step(act)
        qp, qv, _, r_g = step_batch(qp, qv, torch.tensor(act, device=device).unsqueeze(0), buf)
        mj_rews.append(float(r_mj))
        gpu_rews.append(float(r_g.item()))
    env.close()
    corr = float(np.corrcoef(mj_rews, gpu_rews)[0, 1])
    assert corr > 0.85, f"Expected strong gait reward correlation, got {corr:.3f}"


def test_scattered_sequential_envs_paired_and_staggered() -> None:
    device = _device()
    env = ScatteredSequentialHalfCheetah(
        num_organisms=4,
        lanes_per_org=4,
        device=device,
        cfg=ScatteredEnvConfig(episode_len=40, scatter_phases=True),
    )
    obs, done = env.reset_round(round_seed=123)
    assert obs.shape == (16, 17)
    assert float(done.sum().item()) == 0.0

    # All 4 organisms must receive identical paired initial states per lane.
    obs_nm = obs.view(4, 4, 17)
    for org in range(1, 4):
        assert torch.allclose(obs_nm[0], obs_nm[org])

    # Phases must be scattered: resets should happen at 4 distinct ticks over 40 steps.
    reset_steps = []
    act = torch.zeros((16, 6), device=device)
    for t in range(40):
        obs, rew, done, comp_ret = env.step(act)
        if done.any():
            reset_steps.append(t)
            # Every organism resets on the exact same lane(s) simultaneously.
            done_nm = done.view(4, 4)
            for org in range(1, 4):
                assert torch.equal(done_nm[0], done_nm[org])
    assert len(reset_steps) == 4, f"Expected 4 staggered reset steps, got {reset_steps}"


def test_kt_flag_bits_matches_bitlearn_invariants() -> None:
    assert abs(kt_flag_bits(1, 0) - 1.0) < 1e-12
    assert abs(kt_flag_bits(1, 1) - 1.0) < 1e-12
    # Exchangeability, no-discount on balanced tapes, and Shannon+redundancy bound.
    for m in (64, 256, 1024):
        even = kt_flag_bits(m, m // 2)
        assert even >= m and even <= m + 0.5 * math.log2(m) + 1.0
        for k in (0, 1, 4, m // 4, m // 2):
            p = k / m
            q = 1.0 - p
            h = (0.0 if p <= 0 else -p * math.log2(p)) + (0.0 if q <= 0 else -q * math.log2(q))
            bound = m * h + 0.5 * math.log2(m) + 1.0
            assert kt_flag_bits(m, k) <= bound
        assert kt_flag_bits(m, 4) < 0.5 * m
        assert abs(kt_flag_bits(m, 7) - kt_flag_bits(m, m - 7)) < 1e-9


def test_neutral_duplication_preserves_exact_outputs() -> None:
    device = _device()
    rng = np.random.default_rng(42)
    g1 = ContinuousGenome.random(rng, hidden_dim=8, life_nodes=4, init_density=0.8, init_plastic_density=0.0)
    g2 = g1.clone()
    assert g2.duplicate_hidden_node(3, max_hidden=16)
    assert g2.hidden_dim == 9

    # Without plasticity, duplicated hidden node must produce identical actions.
    pop = BatchedPopulationTensors.pack([g1, g2], lanes=2, device=device)
    rt = BatchedRuntimeState(pop)
    g_rng = torch.Generator(device=device)
    g_rng.manual_seed(99)
    for step in range(10):
        obs = torch.randn((2, 17), device=device).unsqueeze(0).expand(2, 2, 17).reshape(4, 17)
        act, auth, _ = rt.forward_and_plastic_step(pop, obs, g_rng, plastic_every=0, step_idx=step)
        act_nm = act.view(2, 2, 6)
        assert torch.allclose(act_nm[0], act_nm[1], atol=1e-5)

    # Lifecycle neutral duplication must also preserve exact actions.
    l1 = g1.life.clone()
    l2 = g1.life.clone()
    assert l2.duplicate_node(1)
    s1, s2 = l1.initial_state(), l2.initial_state()
    for t in range(8):
        sens = np.full(6, t / 8.0, dtype=np.float32)
        s1, d1, p1 = l1.tick(s1, sens)
        s2, d2, p2 = l2.tick(s2, sens)
        assert abs(d1 - d2) < 1e-5
        assert abs(p1 - p2) < 1e-5


def test_ecology_fair_trials_and_ledger_conservation() -> None:
    cfg = EcologyConfig(
        initial_population=10,
        max_population=10,
        trial_contexts=4,
        initial_hidden_dim=8,
        max_hidden_dim=16,
    )
    eco = ContinuousEcology(cfg, seed=17)
    scores = np.arange(10, dtype=np.float64) - 100.0
    zeros = np.zeros(10, dtype=np.float64)

    # Rounds 0..2 (evaluations 1..3 < K=4): zero deaths allowed!
    for r in range(3):
        out = eco.step_round(scores, zeros, zeros)
        assert out.births == 0 and out.competitive_deaths == 0
        assert out.deferred_births == out.birth_opportunities
        assert out.population_after == 10
        assert all(o.org_id < 10 and o.evaluated_contexts == r + 1 for o in eco.organisms)

    # Round 3 (evaluation 4 == K=4): founders become eligible for replacement.
    out = eco.step_round(scores, zeros, zeros)
    assert out.births == 2 and out.competitive_deaths == 2
    assert out.births + out.deferred_births == out.birth_opportunities
    assert out.population_after == 10
    newborns = [o for o in eco.organisms if o.org_id >= 10]
    assert len(newborns) == 2
    assert all(o.evaluated_contexts == 0 and len(o.rank_history) == 0 for o in newborns)


def test_collective_leave_one_out_rewards_complementary_specialist() -> None:
    # 5 identical copies of generalist (scores 100 on ctx 0, 0 on ctx 1)
    # + 1 weaker standalone specialist (scores 0 on ctx 0, 60 on ctx 1).
    # Standalone: generalist=50 > specialist=30.
    # Collective leave-one-out: removing 1 of 5 identical generalists barely hurts,
    # whereas removing the sole specialist loses ctx 1 completely!
    ctx = np.array(
        [
            [100.0, 0.0],
            [100.0, 0.0],
            [100.0, 0.0],
            [100.0, 0.0],
            [100.0, 0.0],
            [0.0, 60.0],
        ],
        dtype=np.float64,
    )
    adv = leave_one_out_collective_advantage(ctx, authorities=None, beta=0.05)
    assert adv[5] > adv[0], f"Specialist advantage {adv[5]} should beat crowded generalist {adv[0]}"
    assert np.allclose(adv[:5], adv[0])
    assert np.allclose(average_tied_ranks(np.array([1.0, 1.0, 2.0])), [0.25, 0.25, 1.0])


def test_physics_adversarial_bang_bang_stability() -> None:
    device = _device()
    buf = PhysicsBuffers.create(device)
    B = 256
    qp = torch.zeros((B, 9), device=device)
    qv = torch.zeros((B, 9), device=device)
    act = torch.where(torch.rand((B, 6), device=device) > 0.5, 1.0, -1.0)
    for t in range(250):
        act = -act
        qp, qv, obs, r = step_batch(qp, qv, act, buf, pgs_iters=4)
        assert torch.isfinite(qp).all() and torch.isfinite(qv).all() and torch.isfinite(r).all()
        assert qv.abs().max().item() < 60.0
        assert r.abs().max().item() < 25.0


def test_field_neutral_gene_duplication_and_conservation() -> None:
    device = _device()
    layout = FieldLayout(n_cells=64, n_particles=4, steps_per_env=2)
    rng = np.random.default_rng(77)

    # 1. Neutral gene duplication must be bit-for-bit identical before specialization.
    g1 = FieldGenome.random_diverse(rng)
    g2 = g1.clone()
    g2.duplicate_rule(layout.n_particles, rng)
    assert g2.n_rules == 2

    rules = pack_field_population([g1, g2], layout.n_particles, lanes=1, device=device)
    field, particles, pa, pb = init_field_state(2, layout, device)
    obs = torch.randn((1, 17), device=device).expand(2, 17).clone()
    pa_act = torch.zeros((2, 6), device=device)
    pr = torch.zeros((2,), device=device)
    pd = torch.zeros((2,), device=device)
    for _ in range(5):
        field = inject_hc_boundary(field, obs, pa_act, pr, pd)
        field, particles, pa, pb = step_particles_gpu(field, particles, pa, pb, rules, layout.n_cells)
    assert torch.allclose(particles[0], particles[1], atol=1e-6)
    assert torch.allclose(field[0], field[1], atol=1e-6)

    # 2. Scaled identity(1.0) conserves particle state and does not write deposits.
    gid = FieldGenome.scaled_identity(1.0)
    rules_id = pack_field_population([gid], layout.n_particles, lanes=1, device=device)
    f, p, pos_a, pos_b = init_field_state(1, layout, device)
    p[0, 0, 3] = 1.5
    f2, p2, _, _ = step_particles_gpu(f, p, pos_a, pos_b, rules_id, layout.n_cells)
    assert torch.allclose(p2, p, atol=1e-6)
    assert torch.allclose(f2, f, atol=1e-6)


def test_field_multi_island_reproduction_preserves_pop_and_valid_rules() -> None:
    rng = np.random.default_rng(13)
    pop = [FieldGenome.random_diverse(rng) for _ in range(32)]
    scores = rng.standard_normal(32)
    nxt = reproduce_multi_island(
        pop=pop,
        scores=scores,
        n_islands=4,
        n_particles=4,
        select_frac=0.25,
        select_rank_temp=0.15,
        explore_frac=0.05,
        crossover_p=0.25,
        migrate_every=1,
        gen=0,
        rng=rng,
    )
    assert len(nxt) == 32
    assert all(1 <= g.n_rules <= 4 for g in nxt)


if __name__ == "__main__":
    test_physics_exact_mujoco_kinematics_mass_and_bias()
    test_spd9_inv_matches_identity()
    test_physics_gait_correlation_against_mujoco()
    test_physics_adversarial_bang_bang_stability()
    test_scattered_sequential_envs_paired_and_staggered()
    test_kt_flag_bits_matches_bitlearn_invariants()
    test_neutral_duplication_preserves_exact_outputs()
    test_ecology_fair_trials_and_ledger_conservation()
    test_collective_leave_one_out_rewards_complementary_specialist()
    test_field_neutral_gene_duplication_and_conservation()
    test_field_multi_island_reproduction_preserves_pop_and_valid_rules()
    print("ALL TESTS PASSED!")
