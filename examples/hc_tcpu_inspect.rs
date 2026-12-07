//! CPU Surgical Causal Ablation, Per-Instruction Knockouts, and Mechanistic X-Ray Inspector
//! for `TensorCPU v1` (`TcpuGenome`).

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_EPISODE_LEN, HC_OBS_DIM};
use bitlearn::hc_tcpu::{
    eval_tcpu_real_mujoco_seeded, TcpuEvalMode, TcpuGenome, TcpuState, TCPU_K, TCPU_W,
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
        .expect("usage: hc_tcpu_inspect <genome.json> [episodes=16] [lives=4]");
    let episodes: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);
    let lives: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(4);

    let g: TcpuGenome =
        serde_json::from_str(&fs::read_to_string(path).expect("read")).expect("json");
    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah"));
    let resets: Vec<Vec<ResetNoise>> = (0..lives)
        .map(|li| sample_resets(0x888B_0001 + li as u64, episodes))
        .collect();
    let seeds: Vec<u64> = (0..lives).map(|li| 0x6669_0001 + li as u64).collect();

    println!("{}", g.disassemble());

    let run = |genome: &TcpuGenome, mode: TcpuEvalMode| -> (Vec<Vec<f64>>, [f64; 4], [f64; 4]) {
        let rows: Vec<(Vec<f64>, [f64; 4], [f64; 4])> = (0..lives)
            .into_par_iter()
            .map(|li| {
                eval_tcpu_real_mujoco_seeded(
                    &model,
                    genome,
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
        ("Normal          ", TcpuEvalMode::Normal),
        ("FreezeRam       ", TcpuEvalMode::FreezeRam),
        ("FreezeRamAfter1 ", TcpuEvalMode::FreezeRamAfterEp1),
        ("ZeroRam         ", TcpuEvalMode::ZeroRam),
        ("ZeroReward      ", TcpuEvalMode::ZeroReward),
        ("NegatedReward   ", TcpuEvalMode::NegatedReward),
        ("ZeroObs         ", TcpuEvalMode::ZeroObs),
        ("ResetEachEp     ", TcpuEvalMode::ResetEachEpisode),
    ];
    let mut normal_mean = 0.0f64;
    for (name, m) in modes {
        let (rows, norms, ranks) = run(&g, m);
        let mall = (0..episodes).map(|e| mean_ep(&rows, e)).sum::<f64>() / (episodes as f64);
        if m == TcpuEvalMode::Normal {
            normal_mean = mall;
        }
        println!(
            "  {name}: mean={mall:+7.1} | ep1={:+7.1} ep2={:+7.1} ep5={:+7.1} ep{episodes}={:+7.1} | M(rk={:.2}/24 act={:.2}/6 chg={:.1}/{TCPU_K}) ||M||={:.1} ΔM={:.1}",
            mean_ep(&rows, 0),
            mean_ep(&rows, 1.min(episodes - 1)),
            mean_ep(&rows, 4.min(episodes - 1)),
            mean_ep(&rows, episodes - 1),
            ranks[0], ranks[1], ranks[2],
            norms[0], norms[1]
        );
        if m == TcpuEvalMode::Normal {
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

    // Per-instruction causal knockout (set imm=0 -> exact identity!) on first 8 eps x all lives
    let ko_eps = episodes.min(8);
    let ko_resets: Vec<Vec<ResetNoise>> = resets.iter().map(|r| r[..ko_eps].to_vec()).collect();
    let eval_ko = |genome: &TcpuGenome| -> f64 {
        let vals: Vec<f64> = (0..lives)
            .into_par_iter()
            .map(|li| {
                let (r, _, _) = eval_tcpu_real_mujoco_seeded(
                    &model,
                    genome,
                    &ko_resets[li],
                    seeds[li],
                    HC_EPISODE_LEN,
                    TcpuEvalMode::Normal,
                );
                r.iter().sum::<f64>() / (r.len() as f64)
            })
            .collect();
        vals.iter().sum::<f64>() / (vals.len() as f64)
    };
    let base_ko = eval_ko(&g);
    println!(
        "\n=== PER-INSTRUCTION KNOCKOUT (set imm=0, {ko_eps} eps x {lives} lives; base={base_ko:+.1}, full_mean={normal_mean:+.1}) ==="
    );
    for pc in 0..g.ops.len() {
        let mut kg = g.clone();
        kg.ops[pc].zero_effect();
        let ko_val = eval_ko(&kg);
        let delta = ko_val - base_ko;
        let tag = if delta < -50.0 {
            "ESSENTIAL"
        } else if delta.abs() < 10.0 {
            "neutral  "
        } else if delta > 50.0 {
            "HURTFUL  "
        } else {
            "minor    "
        };
        println!(
            "  pc={pc:2} [{tag}] ko={ko_val:+7.1} (Δ={delta:+7.1}) | {}",
            g.ops[pc].format_asm()
        );
    }

    // Mechanistic X-ray of life 0 on final episode
    {
        let mut env = HcEnv::new(Arc::clone(&model));
        let mut st = TcpuState::new(seeds[0]);
        let mut acts_last: Vec<[f64; HC_ACT_DIM]> = Vec::with_capacity(HC_EPISODE_LEN);
        let mut sum_vx = 0.0;
        let mut sum_pitch = 0.0;
        let mut flip_steps = 0usize;
        let mut prev_rew = 0.0f64;
        for (ep, rn) in resets[0].iter().enumerate() {
            let mut obs_d = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done_pulse = if ep > 0 { 1.0f32 } else { 0.0f32 };
            for _ in 0..HC_EPISODE_LEN {
                let mut inp = [0.0f32; TCPU_W];
                for i in 0..HC_OBS_DIM {
                    inp[i] = obs_d[i] as f32;
                }
                inp[23] = 1.0;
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
            "  Matrices: max_rank={:.2}/24  max_motor_rank={:.2}/6  changed_M={:.0}/{TCPU_K}  ||M||={:.2}  ΔM={:.2}  ||V||={:.2}  ||S||={:.2}",
            ranks[0], ranks[1], ranks[2], norms[0], norms[1], norms[2], norms[3]
        );
        for k in 0..TCPU_K {
            let m_norm: f64 = st.m[k].iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
            let d_norm: f64 = st.m[k]
                .iter()
                .zip(st.m0[k].iter())
                .map(|(&a, &b)| ((a - b) as f64).powi(2))
                .sum::<f64>()
                .sqrt();
            println!("    M{k}: ||M{k}||_F={m_norm:.2}  ||M{k}-M{k}_0||_F={d_norm:.2}");
        }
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
