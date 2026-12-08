//! Per-matrix probe of a saved TCPU genome on real MuJoCo (Normal mode).
//!
//! `TcpuState::ranks` reports the max participation rank over changed `M_k`, which hides
//! which matrix carries it. This replays the audit lives (same seeds as `hc_tcpu_evolve`)
//! and prints, per episode and per `M_k`: drift, norm, participation rank, motor rank,
//! diagonal energy share, and top singular-value energy share.
//!
//! `cargo run --release --example hc_tcpu_probe -- runs/X/latest_champ_genome.json [episodes] [seed] [lives]`

use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcEnv, HcModel, HC_ACT_DIM, HC_EPISODE_LEN, HC_OBS_DIM};
use bitlearn::hc_tcpu::{TcpuGenome, TcpuState, TCPU_K, TCPU_W};
use bitlearn::hc_unifield::participation_rank_rows;
use bitlearn::rng::stream_rng;
use std::sync::Arc;

fn top_energy_share(m: &[f32]) -> f64 {
    // Largest eigenvalue of G = M M^T over trace(G) = sigma_1^2 / sum sigma_i^2.
    let n = TCPU_W;
    let mut g = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            g[i * n + j] = (0..n).map(|c| m[i * n + c] as f64 * m[j * n + c] as f64).sum();
        }
    }
    let tr: f64 = (0..n).map(|i| g[i * n + i]).sum();
    if tr <= 1e-12 {
        return 0.0;
    }
    let mut x = vec![1.0f64; n];
    let mut lam = 0.0;
    for _ in 0..500 {
        let y: Vec<f64> = (0..n).map(|i| (0..n).map(|j| g[i * n + j] * x[j]).sum()).collect();
        let nrm = y.iter().map(|v| v * v).sum::<f64>().sqrt();
        if nrm <= 1e-300 {
            return 0.0;
        }
        lam = nrm;
        x = y.into_iter().map(|v| v / nrm).collect();
    }
    lam / tr
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("genome json path");
    let episodes: usize = args.get(2).map(|s| s.parse().unwrap()).unwrap_or(16);
    let seed: u64 = args.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
    let lives: usize = args.get(4).map(|s| s.parse().unwrap()).unwrap_or(4);
    let genome: TcpuGenome = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    let model = Arc::new(HcModel::load_default().expect("load HalfCheetah-v4"));

    let mut finals: Vec<[f32; TCPU_W * TCPU_W]> = Vec::new();
    for li in 0..lives {
        let mut rng = stream_rng(0xA0D4_8000_0000_0000 ^ seed.wrapping_mul(997) ^ (li as u64 + 1), 0);
        let resets: Vec<ResetNoise> = (0..episodes).map(|_| ResetNoise::sample(&mut rng)).collect();
        let life_seed = 0xA0D4_6EED_0000_0000 ^ seed.wrapping_mul(1315423911) ^ (li as u64 + 1);
        let mut env = HcEnv::new(Arc::clone(&model));
        let mut st = TcpuState::new(life_seed);
        let mut prev_rew = 0.0f64;
        println!("== life {li}");
        let mut dominant = 0usize;
        for (ep, rn) in resets.iter().enumerate() {
            let mut obs = env.reset_with_noise(&rn.qpos, &rn.qvel);
            let mut done = if ep > 0 { 1.0f32 } else { 0.0 };
            let mut ret = 0.0f64;
            let mut diverged = false;
            for _ in 0..HC_EPISODE_LEN {
                let mut inp = [0.0f32; TCPU_W];
                for i in 0..HC_OBS_DIM {
                    inp[i] = obs[i] as f32;
                }
                inp[23] = 1.0;
                let Some(a) = st.step_ex(&genome, &inp, prev_rew as f32, done, false, false) else {
                    diverged = true;
                    break;
                };
                done = 0.0;
                let mut act = [0.0f64; HC_ACT_DIM];
                for k in 0..HC_ACT_DIM {
                    act[k] = a[k] as f64;
                }
                let (o, r) = env.step(&act);
                obs = o;
                prev_rew = r;
                ret += r;
            }
            let mut line = format!("ep{:>2} ret={:>8.1}{} |", ep + 1, ret, if diverged { " DIV" } else { "" });
            let mut best_norm = 0.0;
            for k in 0..TCPU_K {
                let m = &st.m[k];
                let drift = m.iter().zip(st.m0[k].iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
                let norm = m.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
                let diag = (0..TCPU_W).map(|r| (m[r * TCPU_W + r] as f64).powi(2)).sum::<f64>();
                let rk = participation_rank_rows(m, 0, TCPU_W, TCPU_W);
                let ark = participation_rank_rows(m, 17, HC_ACT_DIM, TCPU_W);
                if norm > best_norm {
                    best_norm = norm;
                    dominant = k;
                }
                line += &format!(
                    " M{k}: d={:>7.2} |M|={:>7.2} rk={:>5.2} act={:>4.2} diag={:>4.2} top1={:>4.2} |",
                    drift,
                    norm,
                    rk,
                    ark,
                    if norm > 0.0 { diag / (norm * norm) } else { 0.0 },
                    top_energy_share(m)
                );
            }
            println!("{line}");
        }
        finals.push(st.m[dominant]);
    }
    // Cross-life similarity of the largest final matrix: is it a genome-fixed attractor?
    let cos = |a: &[f32], b: &[f32]| {
        let d: f64 = a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum();
        let na: f64 = a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        let nb: f64 = b.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
        d / (na * nb)
    };
    println!("== cross-life cosine of dominant final M");
    for i in 0..finals.len() {
        let row: Vec<String> = (0..finals.len()).map(|j| format!("{:+.3}", cos(&finals[i], &finals[j]))).collect();
        println!("{}", row.join(" "));
    }
}
