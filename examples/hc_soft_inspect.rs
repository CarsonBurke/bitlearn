//! CPU-only Real-MuJoCo Long-Horizon (e.g. 50-episode) Mechanistic Inspector for `SoftGenome`.
//! Runs 100% on CPU (`libmujoco.so`), zero GPU interference with active `mlq` runs.

use bitlearn::hc_alg::AlgAblation;
use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_EPISODE_LEN, HC_OBS_DIM};
use bitlearn::hc_soft::{SoftCpuState, SoftGenome, SOFT_DA, SOFT_DO};
use bitlearn::rng::stream_rng;
use rayon::prelude::*;
use std::fs;
use std::sync::Arc;

fn sample_resets(seed: u64, n: usize) -> Vec<ResetNoise> {
    let mut rng = stream_rng(seed, 0);
    (0..n).map(|_| ResetNoise::sample(&mut rng)).collect()
}

fn fro(xs: &[f32]) -> f64 {
    xs.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt()
}

fn eval_with_norms(
    model: &Arc<HcModel>,
    g: &SoftGenome,
    resets: &[ResetNoise],
    life_seed: u64,
    ablation: AlgAblation,
    pure_zero_obs_only: bool,
) -> (Vec<f64>, [f64; 4]) {
    let mut env = HcEnv::new(Arc::clone(model));
    let mut st = SoftCpuState::new(life_seed);
    let mut diverged = false;
    let mut rets = Vec::with_capacity(resets.len());
    for (ep, rn) in resets.iter().enumerate() {
        if ep > 0 && ablation == AlgAblation::ResetEachEpisode {
            st.reset(life_seed);
            diverged = false;
        }
        if diverged {
            rets.push(-1.0e9);
            continue;
        }
        let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
        st.a_prev = [0.0; SOFT_DA];
        let mut prev_rew = 0.0f64;
        let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
        let mut ep_ret = 0.0f64;
        for _ in 0..HC_EPISODE_LEN {
            let mut eff_rew = match ablation {
                AlgAblation::ZeroReward => 0.0f32,
                AlgAblation::NegatedReward => -(prev_rew as f32),
                _ => prev_rew as f32,
            };
            let mut obs = [0.0f32; SOFT_DO];
            if ablation != AlgAblation::ZeroObs {
                for i in 0..HC_OBS_DIM {
                    obs[i] = obs_d[i] as f32;
                }
                obs[17] = 1.0;
            } else {
                obs[17] = 1.0;
                if !pure_zero_obs_only {
                    eff_rew = 0.0;
                    done_pulse = 0.0;
                    st.a_prev = [0.0; SOFT_DA];
                }
            }
            let Some(act_f) = st.step(g, &obs, eff_rew, done_pulse) else {
                diverged = true;
                ep_ret = -1.0e9;
                break;
            };
            done_pulse = 0.0;
            let mut act = [0.0f64; HC_ACT_DIM];
            for k in 0..HC_ACT_DIM {
                act[k] = act_f[k] as f64;
            }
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
    (rets, [fro(&st.w_ho), fro(&st.w_ah), fro(&st.w_hh), fro(&st.w_ao)])
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("usage: hc_soft_inspect <genome.json> [episodes=50] [lives=4]");
    let episodes: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(50);
    let lives: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);

    let g: SoftGenome = serde_json::from_str(&fs::read_to_string(path).expect("read")).expect("json");
    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah"));

    let resets: Vec<Vec<ResetNoise>> = (0..lives)
        .map(|li| sample_resets(0x9999_0001 + li as u64, episodes))
        .collect();
    let seeds: Vec<u64> = (0..lives).map(|li| 0x7777_0001 + li as u64).collect();

    let run = |ab: AlgAblation, pure_zo: bool| -> (Vec<Vec<f64>>, [f64; 4]) {
        let out: Vec<(Vec<f64>, [f64; 4])> = (0..lives)
            .into_par_iter()
            .map(|li| eval_with_norms(&model, &g, &resets[li], seeds[li], ab, pure_zo))
            .collect();
        let mut avg_n = [0.0; 4];
        for (_, n) in &out {
            for k in 0..4 { avg_n[k] += n[k] / (lives as f64); }
        }
        (out.into_iter().map(|(r, _)| r).collect(), avg_n)
    };

    let (norm, norms) = run(AlgAblation::Normal, false);
    let (zrew, _) = run(AlgAblation::ZeroReward, false);
    let (nrew, _) = run(AlgAblation::NegatedReward, false);
    let (zobs, _) = run(AlgAblation::ZeroObs, true);

    let mean_ep = |rows: &[Vec<f64>], e: usize| -> f64 {
        rows.iter().map(|r| r[e.min(r.len() - 1)]).sum::<f64>() / (rows.len() as f64)
    };
    println!("=== LONG-HORIZON REAL MUJOCO AUDIT: {path} ({episodes} eps x {lives} unseen W_0) ===");
    println!("Final ||W||_F: W_ho={:.2} W_ah={:.2} W_hh={:.2} W_ao={:.2}", norms[0], norms[1], norms[2], norms[3]);
    print!("Ep curve (Normal): ");
    for &ep in &[0usize, 1, 2, 4, 9, 14, 19, 29, 39, 49] {
        if ep < episodes {
            print!("ep{}={:+.0} ", ep + 1, mean_ep(&norm, ep));
        }
    }
    println!();
    let last = episodes - 1;
    let m10 = (0..10.min(episodes)).map(|e| mean_ep(&norm, e)).sum::<f64>() / (10.min(episodes) as f64);
    let mall = (0..episodes).map(|e| mean_ep(&norm, e)).sum::<f64>() / (episodes as f64);
    println!(
        "mean(1..10)={m10:+.1} mean(1..{episodes})={mall:+.1} | ep{last1}: norm={:+.1} zero_rew={:+.1} neg_rew={:+.1} pure_zero_obs={:+.1}",
        mean_ep(&norm, last), mean_ep(&zrew, last), mean_ep(&nrew, last), mean_ep(&zobs, last),
        last1 = last + 1
    );
    println!(
        "CAUSAL GAPS @ ep{last1}: rew_abl={:+.1}  opp_rew={:+.1}  pure_sensory_obs_gap={:+.1}",
        mean_ep(&norm, last) - mean_ep(&zrew, last),
        mean_ep(&norm, last) - mean_ep(&nrew, last),
        mean_ep(&norm, last) - mean_ep(&zobs, last),
        last1 = last + 1
    );
}
