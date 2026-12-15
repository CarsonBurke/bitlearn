//! Empirical Continuity Ramp Probe on 100% Real `libmujoco.so`:
//! Tests whether Job 425's evolved 8-op CPG (+2,164) has a SMOOTH, ZERO-CLIFF uphill ramp
//! into genuine closed-loop online learning via silent/zero-noise `M[6]` (A x O) & `M[2]` (A x H)!

use bitlearn::hc_alg::{
    eval_alg_real_mujoco_seeded, AlgAblation, AlgGenome, AlgInst, VecSpace,
};
use bitlearn::hc_field::ResetNoise;
use bitlearn::hc_mujoco::{HcModel, HC_EPISODE_LEN};
use bitlearn::rng::stream_rng;
use rayon::prelude::*;

fn eval_suite(
    model: &std::sync::Arc<HcModel>,
    g: &AlgGenome,
    lives: &[Vec<ResetNoise>],
    life_seed: u64,
) -> (f64, f64, f64, f64, f64, f64) {
    let run = |abl: AlgAblation| -> Vec<Vec<f64>> {
        lives
            .par_iter()
            .enumerate()
            .map(|(li, rs)| {
                let s = if life_seed <= 1 {
                    life_seed
                } else {
                    life_seed.wrapping_add((li as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                };
                eval_alg_real_mujoco_seeded(model, g, rs, s, HC_EPISODE_LEN, abl)
            })
            .collect()
    };
    let norm = run(AlgAblation::Normal);
    let zrew = run(AlgAblation::ZeroReward);
    let orew = run(AlgAblation::NegatedReward);
    let zobs = run(AlgAblation::ZeroObs);

    let n_l = lives.len() as f64;
    let n_e = lives[0].len();
    let mean = norm.iter().flat_map(|v| v.iter()).sum::<f64>() / (n_l * n_e as f64);
    let ep1 = norm.iter().map(|v| v[0]).sum::<f64>() / n_l;
    let ep_last = norm.iter().map(|v| v[n_e - 1]).sum::<f64>() / n_l;
    let zrew_last = zrew.iter().map(|v| v[n_e - 1]).sum::<f64>() / n_l;
    let orew_last = orew.iter().map(|v| v[n_e - 1]).sum::<f64>() / n_l;
    let zobs_last = zobs.iter().map(|v| v[n_e - 1]).sum::<f64>() / n_l;
    (mean, ep1, ep_last, ep_last - zrew_last, ep_last - orew_last, ep_last - zobs_last)
}

fn cpg_base() -> Vec<AlgInst> {
    let fa = VecSpace::A.flag_bits();
    // Exact 8-op evolved CPG from Job 425 (best_mujoco_genome.txt):
    vec![
        AlgInst::new(7, 2, 0, 0, 7, 0, 0, 1.0),          // s[2] = +1.0
        AlgInst::new(2, 3, 2, 0, 0, fa, 2, -1.0),        // A[3] = A[2] - 1.0
        AlgInst::new(7, 2, 0, 0, 7, 0, 0, -1.0),         // s[2] = -1.0
        AlgInst::new(0, 4, 1, 3, 0, fa, 0, -253.2424),   // A[4] = A[1] - 253.2424 * A[3]
        AlgInst::new(1, 5, 1, 1, 0, fa, 0, 0.0),         // A[5] = A[1] * A[1]
        AlgInst::new(2, 5, 5, 0, 0, fa, 2, 1.0),         // A[5] = 1.0 - A[1]^2
        AlgInst::new(0, 2, 4, 5, 0, fa, 0, 0.0),         // placeholder replaced below
        AlgInst::new(0, 0, 3, 2, 0, fa, 0, -0.08),       // A[0] = A[3] - 0.08 * A[2]
    ]
}

fn cpg_exact() -> Vec<AlgInst> {
    let mut p = cpg_base();
    let fa = VecSpace::A.flag_bits();
    p[6] = AlgInst::new(1, 2, 4, 5, 0, fa, 0, 0.0); // A[2] = A[4] * A[5]
    p
}

fn main() {
    let model = HcModel::load_default().expect("load half_cheetah.xml");
    let lives10: Vec<Vec<ResetNoise>> = (0..4)
        .map(|li| {
            let mut rng = stream_rng(0xDEAD_BEEF_A160_0001, li as u64);
            (0..10).map(|_| ResetNoise::sample(&mut rng)).collect()
        })
        .collect();
    let lives25: Vec<Vec<ResetNoise>> = (0..2)
        .map(|li| {
            let mut rng = stream_rng(0xDEAD_BEEF_A160_0001, li as u64);
            (0..25).map(|_| ResetNoise::sample(&mut rng)).collect()
        })
        .collect();

    // Rung 0: Pure 8-op CPG
    let g_r0 = AlgGenome { prog: cpg_exact() };

    // Rung 1: CPG + A[0] += M[6] @ O[0] (1 single op!)
    let mut p_r1 = cpg_exact();
    p_r1.push(AlgInst::new(8, 0, 0, 6, 0, 2, 0, 0.0)); // A[0] += M[6] @ O[0] (add_acc flag=2!)
    let g_r1 = AlgGenome { prog: p_r1 };

    // Rung 2a: CPG + A[0] += M[6] @ O[0] + 2-op centered reward-Hebbian on M[6]!
    let make_r2 = |lr: f32, decay: f32, trace: f32| -> AlgGenome {
        let mut p = cpg_exact();
        p.push(AlgInst::new(8, 0, 0, 6, 0, 2, 0, 0.0));           // A[0] += M[6] @ O[0]
        // Centered reward baseline s[3] = 0.98*s[3] + 0.02*s[0]; s[4] = s[0] - s[3]
        p.push(AlgInst::new(7, 4, 0, 3, 0, 0, 0, -1.0));          // s[4] = r - r_bar
        p.push(AlgInst::new(7, 3, 3, 4, 0, 0, 0, 0.02));          // r_bar += 0.02 * (r - r_bar)
        // Normalize by 1 + ||O[0]||^2 so learning rate is scale-safe!
        p.push(AlgInst::new(6, 5, 0, 0, 0, VecSpace::O.flag_bits(), 0, 0.0)); // s[5] = ||O[0]||^2
        p.push(AlgInst::new(7, 6, 0, 0, 7, 0, 0, 1.0));           // s[6] = 1.0
        p.push(AlgInst::new(7, 5, 5, 6, 0, 0, 0, 1.0));           // s[5] = 1 + ||O[0]||^2
        p.push(AlgInst::new(7, 4, 4, 5, 2, 0, 0, 0.0));           // s[4] = delta / (1 + ||O||^2)
        // A[4] = prev_act (A[1]) - EMA(prev_act) (stored in A[5]?) Wait: A[2] is CPG state, use A[3] for A_ema?
        // Actually A[3] is overwritten at pc=1, A[4], A[5] are overwritten at pc=3..5! So just use A[1] directly or trace!
        if trace > 0.0 {
            p.push(AlgInst::new(10, 7, 7, 0, 0, 0, 0, trace));     // M[7] *= trace
            p.push(AlgInst::new(9, 7, 1, 0, 0, 0, 0, 1.0));        // M[7] += A[1] ⊗ O[0]
            p.push(AlgInst::new(7, 6, 0, 0, 7, 0, 0, lr));         // s[6] = lr
            p.push(AlgInst::new(7, 4, 4, 6, 1, 0, 0, 0.0));        // s[4] *= lr
            p.push(AlgInst::new(10, 6, 7, 0, 0, 1, 4, decay));     // M[6] = decay*M[6] + s[4]*M[7]
        } else {
            p.push(AlgInst::new(10, 6, 6, 0, 0, 0, 0, decay));     // M[6] *= decay
            p.push(AlgInst::new(9, 6, 1, 0, 0, 1, 4, lr));         // M[6] += (lr*s[4]) * (A[1] ⊗ O[0])
        }
        AlgGenome { prog: p }
    };

    // Rung 2b: Same on 2-layer O -> H -> A (M[0]=Q_ho, M[2]=silent/0.02*Q_ah) on top of CPG!
    let make_r2_2layer = |lr: f32, trace: f32| -> AlgGenome {
        let mut p = cpg_exact();
        p.push(AlgInst::new(8, 0, 0, 0, 0, 0, 0, 0.0));           // H[0] = M[0] @ O[0]
        // tanh(H[0]) = 2/(1 + exp(-2*H[0])) - 1
        p.push(AlgInst::new(7, 6, 0, 0, 7, 0, 0, 1.0));           // s[6] = 1.0
        p.push(AlgInst::new(5, 0, 0, 0, 0, 0, 0, -2.0));
        p.push(AlgInst::new(2, 0, 0, 0, 0, 0, 6, 1.0));
        p.push(AlgInst::new(5, 0, 0, 0, 3, 0, 0, 2.0));
        p.push(AlgInst::new(2, 0, 0, 0, 0, 0, 6, -1.0));          // H[0] = tanh(M[0] @ O[0])
        p.push(AlgInst::new(8, 0, 0, 2, 0, 2, 0, 0.0));           // A[0] += M[2] @ H[0]
        // Centered reward delta
        p.push(AlgInst::new(7, 4, 0, 3, 0, 0, 0, -1.0));
        p.push(AlgInst::new(7, 3, 3, 4, 0, 0, 0, 0.02));
        p.push(AlgInst::new(6, 5, 0, 0, 0, 0, 0, 0.0));           // s[5] = ||H[0]||^2
        p.push(AlgInst::new(7, 5, 5, 6, 0, 0, 0, 1.0));
        p.push(AlgInst::new(7, 4, 4, 5, 2, 0, 0, 0.0));
        p.push(AlgInst::new(10, 3, 3, 0, 0, 0, 0, trace));
        p.push(AlgInst::new(9, 3, 1, 0, 0, 0, 0, 1.0));           // M[3] += A[1] ⊗ H[0]
        p.push(AlgInst::new(7, 6, 0, 0, 7, 0, 0, lr));
        p.push(AlgInst::new(7, 4, 4, 6, 1, 0, 0, 0.0));
        p.push(AlgInst::new(10, 2, 3, 0, 0, 1, 4, 0.9999));       // M[2] = 0.9999*M[2] + s[4]*M[3]
        AlgGenome { prog: p }
    };

    let g_bp = AlgGenome::backprop_tag_seed().compile_tag_bound().exec_genome;

    println!("==========================================================================================");
    println!("CONTINUITY RAMP ON 100% REAL libmujoco.so (10 eps, 4 lives | ZERO-NOISE vs RANDOM W_0)");
    println!("==========================================================================================");
    let cases: Vec<(&str, AlgGenome, u64)> = vec![
        ("Rung 0: 8-op CPG (seed=0)", g_r0.clone(), 0),
        ("Rung 1: CPG + M[6]@O (silent M[6]=0)", g_r1.clone(), 0),
        ("Rung 1: CPG + M[6]@O (0.02*Q_ao, ZERO noise)", g_r1.clone(), 1),
        ("Rung 2a: CPG+M[6] lr=1e-3 dec=.9999 (M6=0)", make_r2(1e-3, 0.9999, 0.0), 0),
        ("Rung 2a: CPG+M[6] lr=3e-3 dec=.9999 (M6=0)", make_r2(3e-3, 0.9999, 0.0), 0),
        ("Rung 2a: CPG+M[6] lr=1e-2 dec=.9999 (M6=0)", make_r2(1e-2, 0.9999, 0.0), 0),
        ("Rung 2a: CPG+M[6] lr=3e-3 dec=.9999 (0.02*Q)", make_r2(3e-3, 0.9999, 0.0), 1),
        ("Rung 2b: CPG+M[6] tr=.85 lr=1e-3 (M6=0)", make_r2(1e-3, 0.9999, 0.85), 0),
        ("Rung 2b: CPG+M[6] tr=.85 lr=3e-3 (M6=0)", make_r2(3e-3, 0.9999, 0.85), 0),
        ("Rung 2b: CPG+M[6] tr=.85 lr=3e-3 (0.02*Q)", make_r2(3e-3, 0.9999, 0.85), 1),
        ("Rung 3:  CPG+2L(M0,M2) tr=.85 lr=1e-3 (M2=0)", make_r2_2layer(1e-3, 0.85), 0),
        ("Rung 3:  CPG+2L(M0,M2) tr=.85 lr=3e-3 (M2=0)", make_r2_2layer(3e-3, 0.85), 0),
        ("Rung 3:  CPG+2L(M0,M2) tr=.85 lr=3e-3 (0.02*Q)", make_r2_2layer(3e-3, 0.85), 1),
        ("Backprop seed (ZERO noise: Q_ho, M2=0)", g_bp.clone(), 0),
        ("Backprop seed (ZERO noise: Q_ho, 0.02*Q_ah)", g_bp.clone(), 1),
        ("Backprop seed (Random Gaussian W_0)", g_bp.clone(), 0xA160_5EED_0000_0001),
    ];

    for (name, g, seed) in &cases {
        let (mean, ep1, ep10, rew_abl, opp_rew, cls_abl) = eval_suite(&model, g, &lives10, *seed);
        println!(
            "  {name:48} | mean={mean:+7.1} (ep1={ep1:+7.1} -> ep10={ep10:+7.1}) | rew={rew_abl:+7.1} opp={opp_rew:+7.1} obs={cls_abl:+7.1}"
        );
    }

    println!("\n--- 25-EPISODE HORIZON CHECK (2 lives) ---");
    let cases25: Vec<(&str, AlgGenome, u64)> = vec![
        ("Rung 0: 8-op CPG", g_r0, 0),
        ("Rung 2b: CPG+M[6] tr=.85 lr=3e-3 (M6=0)", make_r2(3e-3, 0.9999, 0.85), 0),
        ("Rung 2b: CPG+M[6] tr=.85 lr=3e-3 (0.02*Q)", make_r2(3e-3, 0.9999, 0.85), 1),
        ("Rung 3:  CPG+2L tr=.85 lr=3e-3 (0.02*Q)", make_r2_2layer(3e-3, 0.85), 1),
        ("Backprop seed (ZERO noise 0.02*Q)", g_bp.clone(), 1),
        ("Backprop seed (Random W_0)", g_bp, 0xA160_5EED_0000_0001),
    ];
    for (name, g, seed) in &cases25 {
        let (mean, ep1, ep25, rew_abl, opp_rew, cls_abl) = eval_suite(&model, g, &lives25, *seed);
        println!(
            "  {name:48} | mean={mean:+7.1} (ep1={ep1:+7.1} -> ep25={ep25:+7.1}) | rew={rew_abl:+7.1} opp={opp_rew:+7.1} obs={cls_abl:+7.1}"
        );
    }
}
