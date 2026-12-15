//! CPU Surgical Causal Ablation & Circular-RAM X-Ray Inspector for `RingRAM v1` (`RingRamGenome`).

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_EPISODE_LEN, HC_OBS_DIM};
use bitlearn::hc_ringram::{
    eval_ringram_real_mujoco_seeded, RingRamCpuState, RingRamEvalMode, RingRamGenome, RR_K, RR_W,
};
use bitlearn::rng::stream_rng;
use rayon::prelude::*;
use std::fs;
use std::sync::Arc;

fn sample_resets(seed: u64, n: usize) -> Vec<ResetNoise> {
    let mut rng = stream_rng(seed, 0);
    (0..n).map(|_| ResetNoise::sample(&mut rng)).collect()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args
        .get(1)
        .expect("usage: hc_ringram_inspect <genome.json> [episodes=16] [lives=4]");
    let episodes: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let lives: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);

    let g: RingRamGenome =
        serde_json::from_str(&fs::read_to_string(path).expect("read")).expect("json");
    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah"));
    let resets: Vec<Vec<ResetNoise>> = (0..lives)
        .map(|li| sample_resets(0x888A_0001 + li as u64, episodes))
        .collect();
    let seeds: Vec<u64> = (0..lives).map(|li| 0x6668_0001 + li as u64).collect();

    println!("{}", g.interpret_report());

    let run = |mode: RingRamEvalMode| -> (Vec<Vec<f64>>, [f64; 4], [f64; 4]) {
        let rows: Vec<(Vec<f64>, [f64; 4], [f64; 4])> = (0..lives)
            .into_par_iter()
            .map(|li| {
                eval_ringram_real_mujoco_seeded(
                    &model,
                    &g,
                    &resets[li],
                    seeds[li],
                    HC_EPISODE_LEN,
                    mode,
                )
            })
            .collect();
        let mut avg_n = [0.0; 4];
        let mut avg_r = [0.0; 4];
        for (_, n, r) in &rows {
            for k in 0..4 {
                avg_n[k] += n[k] / (lives as f64);
                avg_r[k] += r[k] / (lives as f64);
            }
        }
        (rows.into_iter().map(|(x, _, _)| x).collect(), avg_n, avg_r)
    };
    let mean_ep = |rows: &[Vec<f64>], e: usize| -> f64 {
        rows.iter()
            .map(|r| r[e.min(r.len() - 1)])
            .sum::<f64>()
            / (rows.len() as f64)
    };

    println!("=== SURGICAL CAUSAL AUDIT: {path} ({episodes} eps x {lives} unseen M_0) ===");
    let modes = [
        ("Normal          ", RingRamEvalMode::Normal),
        ("FreezeRam       ", RingRamEvalMode::FreezeRam),
        ("FreezeRamAfter1 ", RingRamEvalMode::FreezeRamAfterEp1),
        ("ZeroRam         ", RingRamEvalMode::ZeroRam),
        ("ZeroReward      ", RingRamEvalMode::ZeroReward),
        ("NegatedReward   ", RingRamEvalMode::NegatedReward),
        ("ZeroObs         ", RingRamEvalMode::ZeroObs),
        ("ResetEachEp     ", RingRamEvalMode::ResetEachEpisode),
    ];
    for (name, m) in modes {
        let (rows, norms, ranks) = run(m);
        let mall = (0..episodes).map(|e| mean_ep(&rows, e)).sum::<f64>() / (episodes as f64);
        println!(
            "  {name}: mean={mall:+7.1} | ep1={:+7.1} ep2={:+7.1} ep5={:+7.1} ep{episodes}={:+7.1} | RAM(rk={:.2} act={:.2} totS={:.1} stpS={:.1}) ||M||={:.1} ΔM={:.1}",
            mean_ep(&rows, 0),
            mean_ep(&rows, 1.min(episodes - 1)),
            mean_ep(&rows, 4.min(episodes - 1)),
            mean_ep(&rows, episodes - 1),
            ranks[0], ranks[1], ranks[2], ranks[3],
            norms[0], norms[1]
        );
        if m == RingRamEvalMode::Normal {
            for li in 0..lives {
                let r = &rows[li];
                println!(
                    "    life[{li}]: ep1={:+7.1} ep2={:+7.1} ep5={:+7.1} ep{episodes}={:+7.1}",
                    r[0],
                    r[1.min(episodes - 1)],
                    r[4.min(episodes - 1)],
                    r[episodes - 1]
                );
            }
        }
    }

    // Mechanistic X-ray of life 0 on final episode
    {
        let mut env = HcEnv::new(Arc::clone(&model));
        let mut st = RingRamCpuState::new(seeds[0]);
        let mut acts_last: Vec<[f64; HC_ACT_DIM]> = Vec::with_capacity(HC_EPISODE_LEN);
        let mut sum_vx = 0.0;
        let mut sum_pitch = 0.0;
        let mut flip_steps = 0usize;
        let mut prev_rew = 0.0f64;
        for (ep, rn) in resets[0].iter().enumerate() {
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            for _ in 0..HC_EPISODE_LEN {
                let mut inp = [0.0f32; RR_W];
                for i in 0..HC_OBS_DIM {
                    inp[i] = obs_d[i] as f32;
                }
                inp[31] = 1.0;
                let act_f = st.step(&g, &inp, prev_rew as f32, done_pulse).unwrap();
                done_pulse = 0.0;
                let mut act = [0.0f64; HC_ACT_DIM];
                for k in 0..HC_ACT_DIM {
                    act[k] = act_f[k] as f64;
                }
                let (next_obs, rew) = env.step(&act);
                if ep == episodes - 1 {
                    acts_last.push(act);
                    sum_vx += next_obs[8];
                    sum_pitch += next_obs[1];
                    if next_obs[1].abs() > 1.5 {
                        flip_steps += 1;
                    }
                }
                obs_d = next_obs;
                prev_rew = rew;
            }
        }
        let t = acts_last.len() as f64;
        let mut mean_a = [0.0; HC_ACT_DIM];
        for a in &acts_last {
            for k in 0..HC_ACT_DIM {
                mean_a[k] += a[k] / t;
            }
        }
        let mut std_a = [0.0; HC_ACT_DIM];
        for a in &acts_last {
            for k in 0..HC_ACT_DIM {
                std_a[k] += (a[k] - mean_a[k]).powi(2) / t;
            }
        }
        for k in 0..HC_ACT_DIM {
            std_a[k] = std_a[k].sqrt();
        }
        let mut abs_corr_sum = 0.0;
        let mut n_pairs = 0;
        for i in 0..HC_ACT_DIM {
            for j in (i + 1)..HC_ACT_DIM {
                let mut cov = 0.0;
                for a in &acts_last {
                    cov += (a[i] - mean_a[i]) * (a[j] - mean_a[j]) / t;
                }
                abs_corr_sum += (cov / (std_a[i] * std_a[j]).max(1e-9)).abs();
                n_pairs += 1;
            }
        }
        let ranks = st.ranks();
        let norms = st.norms();
        println!("\n=== MECHANISTIC X-RAY (life 0, ep {episodes}) ===");
        println!(
            "  mean_vx={:+.3} m/s | mean_pitch={:+.3} rad | upside_down_frac={:.1}% | mean|corr(a_i,a_j)|={:.3}",
            sum_vx / t,
            sum_pitch / t,
            100.0 * (flip_steps as f64) / t,
            abs_corr_sum / (n_pairs as f64)
        );
        println!(
            "  RAM: rank={:.2}/16  motor_rank={:.2}/6  eff_slots_total={:.2}/16  eff_slots_per_step={:.2}/16  ||M||={:.2}  ΔM={:.2}",
            ranks[0], ranks[1], ranks[2], ranks[3], norms[0], norms[1]
        );
        let tot_p: f64 = st.slot_p_acc.iter().sum();
        print!("  RAM slot p share% [0..15]:");
        for s in 0..RR_K {
            let pct = 100.0 * st.slot_p_acc[s] / tot_p.max(1e-12);
            if pct >= 1.0 {
                print!(" [{s}:{pct:.0}%]");
            }
        }
        println!();
        println!("  First 10 steps of ep {episodes} act[0..5]:");
        for step in 0..10.min(acts_last.len()) {
            let a = acts_last[step];
            println!(
                "    t={step:2}: [{:+.2}, {:+.2}, {:+.2}, {:+.2}, {:+.2}, {:+.2}]",
                a[0], a[1], a[2], a[3], a[4], a[5]
            );
        }
    }
}
