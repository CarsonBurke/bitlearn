//! CPU-only 50-episode Surgical Causal Ablation Inspector for `MachineGenome`.
//! Critically includes `FreezeMatrices` (keeps `r -> S -> A` intact while freezing `M` at `W_0`)
//! to separate true within-life synaptic plasticity from fast reward-coupled reflexes!

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_machine::{MachineCpuState, MachineGenome, MACH_DA, MACH_DO};
use bitlearn::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_EPISODE_LEN, HC_OBS_DIM};
use bitlearn::rng::stream_rng;
use rayon::prelude::*;
use std::fs;
use std::sync::Arc;

#[derive(Clone, Copy)]
enum Mode {
    Normal,
    FreezeMatrices,
    FreezeAfterEp1,
    ZeroMatrices,
    ZeroReward,
    NegatedReward,
    ZeroObs,
    ResetEachEp,
}

fn sample_resets(seed: u64, n: usize) -> Vec<ResetNoise> {
    let mut rng = stream_rng(seed, 0);
    (0..n).map(|_| ResetNoise::sample(&mut rng)).collect()
}

fn participation_rank(mat: &[f32], rows: usize, cols: usize) -> f64 {
    let mut g = vec![0.0f64; rows * rows];
    for r1 in 0..rows {
        for r2 in 0..rows {
            let mut s = 0.0;
            for c in 0..cols {
                s += (mat[r1 * cols + c] as f64) * (mat[r2 * cols + c] as f64);
            }
            g[r1 * rows + r2] = s;
        }
    }
    let tr: f64 = (0..rows).map(|i| g[i * rows + i]).sum();
    let fro2: f64 = g.iter().map(|&v| v * v).sum();
    if fro2 > 1e-12 { (tr * tr) / fro2 } else { 0.0 }
}

fn eval_mode(
    model: &Arc<HcModel>,
    g: &MachineGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    mode: Mode,
) -> (Vec<f64>, [f64; 6]) {
    let mut env = HcEnv::new(Arc::clone(model));
    let mut st = MachineCpuState::new(life_seed);
    if matches!(mode, Mode::ZeroMatrices) {
        st.zero_matrices();
    }
    let mut diverged = false;
    let mut rets = Vec::with_capacity(resets.len());

    for (ep, rn) in resets.iter().enumerate() {
        if ep > 0 && matches!(mode, Mode::ResetEachEp) {
            st.reset(life_seed);
            diverged = false;
        }
        if diverged {
            rets.push(-1.0e9);
            continue;
        }
        let freeze_mats = matches!(mode, Mode::FreezeMatrices | Mode::ZeroMatrices)
            || (matches!(mode, Mode::FreezeAfterEp1) && ep >= 1);
        let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
        st.a[1] = [0.0; MACH_DA];
        let mut prev_rew = 0.0f64;
        let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
        let mut ep_ret = 0.0f64;
        for _ in 0..HC_EPISODE_LEN {
            let eff_rew = match mode {
                Mode::ZeroReward => 0.0f32,
                Mode::NegatedReward => -(prev_rew as f32),
                _ => prev_rew as f32,
            };
            let mut obs = [0.0f32; MACH_DO];
            if !matches!(mode, Mode::ZeroObs) {
                for i in 0..HC_OBS_DIM { obs[i] = obs_d[i] as f32; }
            }
            obs[17] = 1.0;
            let Some(act_f) = st.step_ex(g, &obs, eff_rew, done_pulse, freeze_mats) else {
                diverged = true;
                ep_ret = -1.0e9;
                break;
            };
            done_pulse = 0.0;
            let mut act = [0.0f64; HC_ACT_DIM];
            for k in 0..HC_ACT_DIM { act[k] = act_f[k] as f64; }
            let (next_obs, rew) = env.step(&act);
            if !rew.is_finite() {
                diverged = true;
                ep_ret = -1.0e9;
                break;
            }
            obs_d = next_obs;
            prev_rew = rew;
            ep_ret += rew;
        }
        rets.push(ep_ret);
    }
    (rets, st.mat_norms())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: hc_machine_inspect <genome.json> [episodes=30] [lives=4]");
    let episodes: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(30);
    let lives: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);

    let g: MachineGenome = serde_json::from_str(&fs::read_to_string(path).expect("read")).expect("json");
    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah"));
    let resets: Vec<Vec<ResetNoise>> = (0..lives).map(|li| sample_resets(0x8888_0001 + li as u64, episodes)).collect();
    let seeds: Vec<u64> = (0..lives).map(|li| 0x6666_0001 + li as u64).collect();

    let run = |mode: Mode| -> (Vec<Vec<f64>>, [f64; 6]) {
        let rows: Vec<(Vec<f64>, [f64; 6])> = (0..lives)
            .into_par_iter()
            .map(|li| eval_mode(&model, &g, &resets[li], seeds[li], mode))
            .collect();
        let mut avg_n = [0.0; 6];
        for (_, n) in &rows {
            for k in 0..6 { avg_n[k] += n[k] / (lives as f64); }
        }
        (rows.into_iter().map(|(r, _)| r).collect(), avg_n)
    };

    let mean_ep = |rows: &[Vec<f64>], e: usize| -> f64 {
        rows.iter().map(|r| r[e.min(r.len() - 1)]).sum::<f64>() / (rows.len() as f64)
    };

    println!("=== SURGICAL CAUSAL AUDIT: {path} ({episodes} eps x {lives} unseen W_0) ===");
    let modes = [
        ("Normal         ", Mode::Normal),
        ("FreezeMatrices ", Mode::FreezeMatrices),
        ("FreezeAfterEp1 ", Mode::FreezeAfterEp1),
        ("ZeroMatrices   ", Mode::ZeroMatrices),
        ("ZeroReward     ", Mode::ZeroReward),
        ("NegatedReward  ", Mode::NegatedReward),
        ("ZeroObs        ", Mode::ZeroObs),
        ("ResetEachEp    ", Mode::ResetEachEp),
    ];
    for (name, m) in modes {
        let (rows, norms) = run(m);
        let mall = (0..episodes).map(|e| mean_ep(&rows, e)).sum::<f64>() / (episodes as f64);
        println!(
            "  {name}: mean={mall:+7.1} | ep1={:+7.1} ep2={:+7.1} ep5={:+7.1} ep10={:+7.1} ep{episodes}={:+7.1} | ||M||=({:.2},{:.2},{:.2},{:.2},{:.2},{:.2})",
            mean_ep(&rows, 0),
            mean_ep(&rows, 1.min(episodes - 1)),
            mean_ep(&rows, 4.min(episodes - 1)),
            mean_ep(&rows, 9.min(episodes - 1)),
            mean_ep(&rows, episodes - 1),
            norms[0], norms[1], norms[2], norms[3], norms[4], norms[5]
        );
        if matches!(m, Mode::Normal) {
            for li in 0..lives {
                let r = &rows[li];
                println!(
                    "    life[{li}]: ep1={:+7.1} ep2={:+7.1} ep5={:+7.1} ep10={:+7.1} ep{episodes}={:+7.1}",
                    r[0], r[1.min(episodes-1)], r[4.min(episodes-1)], r[9.min(episodes-1)], r[episodes-1]
                );
            }
        }
    }

    // Mechanistic X-ray of life 0 on final episode: action distribution, pairwise correlations, torso pitch, M_ao rank
    {
        let mut env = HcEnv::new(Arc::clone(&model));
        let mut st = MachineCpuState::new(seeds[0]);
        let mut acts_last: Vec<[f64; HC_ACT_DIM]> = Vec::with_capacity(HC_EPISODE_LEN);
        let mut sum_vx = 0.0;
        let mut sum_pitch = 0.0;
        let mut flip_steps = 0usize;
        for (ep, rn) in resets[0].iter().enumerate() {
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            st.a[1] = [0.0; MACH_DA];
            let mut prev_rew = 0.0f64;
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            for _ in 0..HC_EPISODE_LEN {
                let mut obs = [0.0f32; MACH_DO];
                for i in 0..HC_OBS_DIM { obs[i] = obs_d[i] as f32; }
                obs[17] = 1.0;
                let act_f = st.step(&g, &obs, prev_rew as f32, done_pulse).unwrap();
                done_pulse = 0.0;
                let mut act = [0.0f64; HC_ACT_DIM];
                for k in 0..HC_ACT_DIM { act[k] = act_f[k] as f64; }
                let (next_obs, rew) = env.step(&act);
                if ep == episodes - 1 {
                    acts_last.push(act);
                    sum_vx += next_obs[8];
                    sum_pitch += next_obs[1];
                    if next_obs[1].abs() > 1.5 { flip_steps += 1; }
                }
                obs_d = next_obs;
                prev_rew = rew;
            }
        }
        let t = acts_last.len() as f64;
        let mut mean_a = [0.0; HC_ACT_DIM];
        for a in &acts_last { for k in 0..HC_ACT_DIM { mean_a[k] += a[k] / t; } }
        let mut std_a = [0.0; HC_ACT_DIM];
        for a in &acts_last { for k in 0..HC_ACT_DIM { std_a[k] += (a[k] - mean_a[k]).powi(2) / t; } }
        for k in 0..HC_ACT_DIM { std_a[k] = std_a[k].sqrt(); }
        let mut abs_corr_sum = 0.0;
        let mut n_pairs = 0;
        for i in 0..HC_ACT_DIM {
            for j in (i+1)..HC_ACT_DIM {
                let mut cov = 0.0;
                for a in &acts_last { cov += (a[i] - mean_a[i]) * (a[j] - mean_a[j]) / t; }
                let c = cov / (std_a[i] * std_a[j]).max(1e-9);
                abs_corr_sum += c.abs();
                n_pairs += 1;
            }
        }
        println!("\n=== MECHANISTIC X-RAY (life 0, ep {episodes}) ===");
        println!("  mean_vx={:+.3} m/s | mean_pitch={:+.3} rad | upside_down_frac={:.1}% | mean|corr(a_i,a_j)|={:.3}",
            sum_vx / t, sum_pitch / t, 100.0 * (flip_steps as f64) / t, abs_corr_sum / (n_pairs as f64));
        println!("  act mean: [{:+.2}, {:+.2}, {:+.2}, {:+.2}, {:+.2}, {:+.2}]",
            mean_a[0], mean_a[1], mean_a[2], mean_a[3], mean_a[4], mean_a[5]);
        println!("  act std : [{:.2}, {:.2}, {:.2}, {:.2}, {:.2}, {:.2}]",
            std_a[0], std_a[1], std_a[2], std_a[3], std_a[4], std_a[5]);
        println!(
            "  Ranks (PR): M_ho=({:.2},{:.2})/16  M_hh=({:.2},{:.2})/16  M_ao=({:.2},{:.2})/6  M_ah=({:.2},{:.2})/6  M_aa=({:.2},{:.2})/6  M_sh=({:.2},{:.2})/4",
            participation_rank(&st.m_ho[0], 16, 18), participation_rank(&st.m_ho[1], 16, 18),
            participation_rank(&st.m_hh[0], 16, 16), participation_rank(&st.m_hh[1], 16, 16),
            participation_rank(&st.m_ao[0], 6, 18),  participation_rank(&st.m_ao[1], 6, 18),
            participation_rank(&st.m_ah[0], 6, 16),  participation_rank(&st.m_ah[1], 6, 16),
            participation_rank(&st.m_aa[0], 6, 6),   participation_rank(&st.m_aa[1], 6, 6),
            participation_rank(&st.m_sh[0], 4, 16),  participation_rank(&st.m_sh[1], 4, 16),
        );
        println!("  First 12 steps of ep {episodes} act[0..5]:");
        for step in 0..12.min(acts_last.len()) {
            let a = acts_last[step];
            println!("    t={step:2}: [{:+.2}, {:+.2}, {:+.2}, {:+.2}, {:+.2}, {:+.2}]", a[0], a[1], a[2], a[3], a[4], a[5]);
        }
    }
}
