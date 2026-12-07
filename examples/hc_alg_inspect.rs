//! Mechanistic interpretability CLI for evolved / programmed `AlgGenome` programs.
//!
//! Prints:
//!   1. Full symbolic disassembly + multi-step static liveness (`[LIVE]` vs `[dead]`).
//!   2. Exact per-instruction causal knockout on 100% real `libmujoco.so` (`Δreturn` when
//!      replacing each single instruction with a no-op — flags load-bearing vs neutral lines).
//!   3. Per-episode return & matrix Frobenius norm traces `||M[0..3]||_F` across ep 1..10.
//!   4. Full falsifiable optimizer ablations (`within_life_gain`, `rew_ablation_gain`,
//!      `opp_rew_gap`, `memory_ablation_gain`, `closed_loop_gain`).
//!
//! Usage:
//!   cargo run --release --no-default-features --features mujoco,rocm --example hc_alg_inspect -- <genome.json | --backprop-seed> [--lives 2] [--episodes 10]

use bitlearn::hc_alg::{
    audit_on_real_mujoco, eval_alg_real_mujoco_with_trace, AlgAblation, AlgGenome, AlgInst,
    HipAlgEvaluator,
};
use std::time::Instant;
use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcModel, HC_EPISODE_LEN};
use bitlearn::rng::stream_rng;
use rayon::prelude::*;
use std::fs;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let lives_n: usize = args
        .iter()
        .position(|a| a == "--lives")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let eps_n: usize = args
        .iter()
        .position(|a| a == "--episodes")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);
    let skip_knockout = args.iter().any(|a| a == "--no-knockout");
    let tag_bound = args.iter().any(|a| a == "--tag-bound");
    let gpu_s2r = args.iter().any(|a| a == "--gpu-s2r");

    let (label, genome) = if args.iter().any(|a| a == "--backprop-seed") {
        if tag_bound {
            ("AlgGenome::backprop_tag_seed()".to_string(), AlgGenome::backprop_tag_seed())
        } else {
            ("AlgGenome::backprop_rl_seed()".to_string(), AlgGenome::backprop_rl_seed())
        }
    } else if let Some(path) = args.get(1) {
        let txt = fs::read_to_string(path).expect("read genome json");
        let g: AlgGenome = serde_json::from_str(&txt).expect("parse AlgGenome json");
        (path.clone(), g)
    } else {
        eprintln!("Usage: hc_alg_inspect <genome.json | --backprop-seed> [--lives 2] [--episodes 10]");
        std::process::exit(1);
    };

    let model = HcModel::load_default().expect("load half_cheetah.xml");
    let eval_lives: Vec<Vec<ResetNoise>> = (0..lives_n)
        .map(|li| {
            let mut rng = stream_rng(0xDEAD_BEEF_A160_0001, li as u64);
            (0..eps_n).map(|_| ResetNoise::sample(&mut rng)).collect()
        })
        .collect();

    println!("================================================================================");
    println!("HC_ALG MECHANISTIC INSPECTOR: {label}");
    println!("================================================================================");
    let (analysis, exec_genome) = if tag_bound {
        let c = genome.compile_tag_bound();
        println!("{}", genome.disassemble_tag_report());
        (c.analysis, c.exec_genome)
    } else {
        let a = genome.analyze_liveness();
        println!("{}", genome.disassemble_report());
        (a, genome.clone())
    };

    let audit = audit_on_real_mujoco(&model, &exec_genome, &eval_lives, true);
    println!("--- REAL MUJOCO CAUSAL ABLATIONS ({lives_n} lives x {eps_n} eps) ---");
    println!(
        "  mean_return          : {:+8.2}  (ep1={:+.1}, ep5={:+.1}, ep{eps_n}={:+.1})",
        audit.mean_return, audit.ep1_return, audit.ep5_return, audit.ep_last_return
    );
    println!("  within_life_gain     : {:+8.2}  (ep{eps_n} - ep1)", audit.within_life_gain);
    println!("  rew_ablation_gain    : {:+8.2}  (ep{eps_n}[real r] - ep{eps_n}[r=0])", audit.rew_ablation_gain);
    println!("  opp_rew_gap          : {:+8.2}  (ep{eps_n}[real r] - ep{eps_n}[-r])", audit.opp_rew_gap);
    println!("  memory_ablation_gain : {:+8.2}  (persistent - reset_each_ep)", audit.memory_ablation_gain);
    println!("  closed_loop_gain     : {:+8.2}  (ep1[obs] - ep1[zero_obs])", audit.closed_loop_gain);

    if gpu_s2r {
        println!("\n--- GPU SIM-TO-REAL & SPEED SWEEP (pgs = 4, 6, 8, 12 | B=8192 clones) ---");
        let mut gpu = HipAlgEvaluator::new(8192, eps_n, "gfx1201").expect("init hip");
        let lseeds: Vec<u64> = (0..lives_n)
            .map(|li| 0xA160_5EED_0000_0001u64.wrapping_add((li as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)))
            .collect();
        let clones2048 = vec![exec_genome.clone(); 8192 / lives_n.max(1)];
        for &pgs in &[4usize, 6, 8, 12] {
            let rets = gpu
                .eval_population_multi_life(&[exec_genome.clone()], &eval_lives, &lseeds, HC_EPISODE_LEN, pgs, 1.0, AlgAblation::Normal)
                .expect("gpu eval");
            let mut sum = 0.0f64;
            for l in 0..lives_n {
                sum += rets[0][l].iter().map(|&v| v as f64).sum::<f64>() / (eps_n as f64);
            }
            let gpu_mean = sum / (lives_n as f64);
            let ratio = if gpu_mean.abs() > 10.0 { audit.mean_return / gpu_mean } else { 1.0 };
            let _ = gpu.eval_population_multi_life_raw(&clones2048, &eval_lives, &lseeds, 50, pgs, 1.0, AlgAblation::Normal).unwrap();
            let t0 = Instant::now();
            let _ = gpu.eval_population_multi_life_raw(&clones2048, &eval_lives, &lseeds, HC_EPISODE_LEN, pgs, 1.0, AlgAblation::Normal).unwrap();
            let dt = t0.elapsed().as_secs_f64();
            let sps = ((clones2048.len() * lives_n * eps_n * HC_EPISODE_LEN) as f64) / dt / 1e6;
            println!("  pgs={pgs:2}: GPU={gpu_mean:+8.1} vs MuJoCo={:+8.1} (s2r={ratio:.3}) | B=8192: {dt:.3}s ({sps:5.1}M SPS)", audit.mean_return);
        }
    }

    println!("\n--- PER-EPISODE REAL MUJOCO LIFETIME TRACE (Life 0) ---");
    let traces = eval_alg_real_mujoco_with_trace(
        &model,
        &exec_genome,
        &eval_lives[0],
        HC_EPISODE_LEN,
        AlgAblation::Normal,
    );
    for tr in &traces {
        println!(
            "  ep {:2}: ret={:+8.1}{} | ||M[0..4]||_F=[{:6.2}, {:6.2}, {:6.2}, {:6.2}] ||M[4..8]||=[{:5.2}, {:5.2}, {:5.2}, {:5.2}] | s=[{:+.2}, {:+.2}]",
            tr.ep + 1,
            tr.ret,
            if tr.diverged { " DIVERGED" } else { "" },
            tr.mat_fro_norms[0],
            tr.mat_fro_norms[1],
            tr.mat_fro_norms[2],
            tr.mat_fro_norms[3],
            tr.mat_fro_norms[4],
            tr.mat_fro_norms[5],
            tr.mat_fro_norms[6],
            tr.mat_fro_norms[7],
            tr.s_regs[2],
            tr.s_regs[3],
        );
    }

    if !skip_knockout {
        println!("\n--- PER-INSTRUCTION CAUSAL KNOCKOUT (real MuJoCo, silence pc with NOP) ---");
        let base_ret = audit.mean_return;
        let deltas: Vec<(usize, f64)> = (0..genome.len())
            .into_par_iter()
            .map(|pc| {
                let mut ko = genome.clone();
                ko.prog[pc] = if tag_bound {
                    AlgInst::new(255, 0, 0, 0, 0, 0, 0, 0.0)
                } else {
                    AlgInst::noop(1)
                };
                let ko_exec = if tag_bound {
                    ko.compile_tag_bound().exec_genome
                } else {
                    ko
                };
                let a = audit_on_real_mujoco(&model, &ko_exec, &eval_lives, false);
                (pc, a.mean_return - base_ret)
            })
            .collect();
        let mut active_ko = 0usize;
        for (pc, dret) in &deltas {
            let tag = if analysis.live_mask[*pc] { "LIVE" } else { "dead" };
            let role = if dret.abs() > 1.0 {
                active_ko += 1;
                if *dret < -50.0 {
                    "CRITICAL"
                } else if *dret < -1.0 {
                    "helpful "
                } else if *dret > 5.0 {
                    "HARMFUL!"
                } else {
                    "minor   "
                }
            } else {
                "neutral "
            };
            println!(
                "  pc {:2} [{tag}] Δret={:+9.2} ({role}) | {}",
                pc,
                dret,
                genome.prog[*pc].disassemble()
            );
        }
        println!(
            "Summary: {} / {} instructions causally affect return (|Δret| > 1.0); {} / {} statically LIVE.",
            active_ko,
            genome.len(),
            analysis.effective_len,
            genome.len()
        );
    }
}
