//! Constructive witnesses for the soft computer: the machine can count,
//! loop, and apply one instruction symmetrically across RAM through
//! computed addressing. These are semantics fixtures, never seeds.
use bitlearn::softcpu::{
    run_microsteps, segment_losses, segment_parent_weights, Genome, Instr, Layout, Op, N_OPS,
    REG_IN, REG_ONE, REG_PRED,
};

const HI: f32 = 20.0;
const LO: f32 = -20.0;

fn one_hot(n: usize, i: usize) -> Vec<f32> {
    (0..n).map(|j| if j == i { HI } else { LO }).collect()
}

fn instr(layout: &Layout, op: Op, a: usize, b: usize, dst: usize) -> Instr {
    Instr {
        op: one_hot(N_OPS, op as usize),
        a: one_hot(layout.regs, a),
        b: one_hot(layout.regs, b),
        dst: one_hot(layout.regs + 1, dst),
        jump_offset: 0.0,
        imm: 0.0,
        imm_vec: Vec::new(),
        imm_mix: LO,
        jump_bias: LO,
        jump_coef: 0.0,
    }
}

fn genome(layout: &Layout, prog: Vec<Instr>) -> Genome {
    Genome {
        prog,
        init_regs: vec![0.0; layout.regs],
        init_ram: vec![0.0; layout.ram],
    }
}

#[test]
fn counter_integrates_input() {
    let layout = Layout { regs: 8, ram: 8, prog: 1, microsteps: 1, hard_pc: false, fetch_restart: false, soft_ops: false, no_accum: false, lanes: 1, dynamic_steps: false, study_steps: 0, dynamic_emit: false, energy_cost: 0.0 };
    // R4 += IN every microstep (single slot, fallthrough wraps to itself).
    let g = genome(&layout, vec![instr(&layout, Op::Add, 4, REG_IN, 4)]);
    let mut st = g.initial();
    st.regs[REG_IN] = 1.0;
    run_microsteps(&layout, &g, &mut st, 5);
    assert!((st.regs[4] - 5.0).abs() < 0.05, "counter = {}", st.regs[4]);
}

#[test]
fn jump_loops_to_same_slot() {
    let layout = Layout { regs: 8, ram: 8, prog: 2, microsteps: 1, hard_pc: false, fetch_restart: false, soft_ops: false, no_accum: false, lanes: 1, dynamic_steps: false, study_steps: 0, dynamic_emit: false, energy_cost: 0.0 };
    let mut inc = instr(&layout, Op::Add, 4, REG_ONE, 4);
    inc.jump_bias = HI; // unconditional jump to slot 0
    let g = genome(
        &layout,
        vec![inc, instr(&layout, Op::Mov, REG_ONE, REG_ONE, 5)],
    );
    let mut st = g.initial();
    st.regs[REG_ONE] = 1.0;
    run_microsteps(&layout, &g, &mut st, 4);
    // Relative jump targets are soft kernels (nearest slot ~0.98 at L=2),
    // so the loop leaks ~2% of PC mass per step by definition.
    assert!((st.regs[4] - 4.0).abs() < 0.25, "loop counter = {}", st.regs[4]);
    assert!(st.regs[5].abs() < 0.25, "slot 1 leaked too much: {}", st.regs[5]);
    assert!(st.pc[0] > 0.7, "pc should stay at slot 0: {:?}", st.pc);
}

#[test]
fn one_instruction_addresses_any_cell_symmetrically() {
    let layout = Layout { regs: 8, ram: 8, prog: 1, microsteps: 1, hard_pc: false, fetch_restart: false, soft_ops: false, no_accum: false, lanes: 1, dynamic_steps: false, study_steps: 0, dynamic_emit: false, energy_cost: 0.0 };
    // STORE ram[R5] <- R6, no register write (dst = sink).
    let store = instr(&layout, Op::Store, 5, 6, layout.regs);
    let g = genome(&layout, vec![store]);
    let mut st = g.initial();
    st.regs[5] = 2.0;
    st.regs[6] = 7.0;
    run_microsteps(&layout, &g, &mut st, 1);
    assert!((st.ram[2] - 7.0).abs() < 0.4, "ram[2] = {}", st.ram[2]);
    // The *same* instruction now writes a different cell: symmetry comes
    // from computed addressing, not duplicated code.
    st.regs[5] = 5.0;
    st.regs[6] = -3.0;
    run_microsteps(&layout, &g, &mut st, 1);
    assert!((st.ram[5] + 3.0).abs() < 0.4, "ram[5] = {}", st.ram[5]);
    // LOAD R7 <- ram[R5] reads it back.
    let g2 = genome(&layout, vec![instr(&layout, Op::Load, 5, REG_ONE, 7)]);
    let mut st2 = st.clone();
    st2.pc = vec![1.0];
    run_microsteps(&layout, &g2, &mut st2, 1);
    assert!((st2.regs[7] + 3.0).abs() < 0.5, "loaded = {}", st2.regs[7]);
}

#[test]
fn lag_one_predictor_scores_better_on_constant_bits() {
    let layout = Layout { regs: 8, ram: 8, prog: 1, microsteps: 1, hard_pc: false, fetch_restart: false, soft_ops: false, no_accum: false, lanes: 1, dynamic_steps: false, study_steps: 0, dynamic_emit: false, energy_cost: 0.0 };
    // PRED <- IN: predict the next bit equals the last revealed bit.
    let mut g = genome(&layout, vec![instr(&layout, Op::Mov, REG_IN, REG_ONE, REG_PRED)]);
    g.init_regs[REG_PRED] = 0.5; // only the first bit is unpredicted
    let constant = segment_losses(&layout, &g, &[0xFF; 16], 16);
    let alternating = segment_losses(&layout, &g, &[0xAA; 16], 16);
    assert!(constant[0] < 12.0, "constant-bit loss {}", constant[0]);
    assert!(alternating[0] > constant[0] * 4.0, "alternating loss {}", alternating[0]);
}

#[test]
fn segment_weights_preserve_a_specialist_that_scalar_fitness_kills() {
    // Specialist wins segment 0 huge, loses segment 1 huge; generalist is
    // middling at both. Scalar totals (1000 vs 120) would erase the
    // specialist; equal per-segment budgets keep it fully alive.
    let losses = vec![vec![0.0, 1000.0], vec![60.0, 60.0]];
    let w = segment_parent_weights(&losses);
    assert!((w[0] - w[1]).abs() < 1e-9, "weights {w:?}");
}

#[test]
fn random_founders_are_finite() {
    use bitlearn::rng::stream_rng;
    use bitlearn::softcpu::sample_genome;
    let layout = Layout::default();
    let g = sample_genome(&layout, &mut stream_rng(1, 2));
    let losses = segment_losses(&layout, &g, &[0x5A; 64], 32);
    assert!(losses.iter().all(|l| l.is_finite() && *l >= 0.0), "{losses:?}");
}

#[test]
fn lag_one_predictor_uses_prefix_experience() {
    use bitlearn::softcpu::{suffix_loss_after_prefix, PrefixMode};
    let layout = Layout { regs: 8, ram: 8, prog: 1, microsteps: 1, hard_pc: false, fetch_restart: false, soft_ops: false, no_accum: false, lanes: 1, dynamic_steps: false, study_steps: 0, dynamic_emit: false, energy_cost: 0.0 };
    let mut g = genome(&layout, vec![instr(&layout, Op::Mov, REG_IN, REG_ONE, REG_PRED)]);
    g.init_regs[REG_PRED] = 0.0;
    let bytes = [0xFFu8; 16];
    // Informative prefix sets PRED=1 so the suffix is near-free; a neutral
    // prefix leaves PRED=0 and the first suffix bit is maximally wrong.
    let informative = suffix_loss_after_prefix(&layout, &g, &bytes, 8, PrefixMode::Informative);
    let neutral = suffix_loss_after_prefix(&layout, &g, &bytes, 8, PrefixMode::Neutral);
    assert!(neutral > informative + 5.0, "informative {informative} neutral {neutral}");
}

#[test]
fn hard_pc_founders_are_finite() {
    // Discrete fetch executes single memory instructions at full weight;
    // far computed addresses must still yield finite lives (the addressing
    // kernel is stabilized by its nearest cell).
    use bitlearn::rng::stream_rng;
    use bitlearn::softcpu::{sample_genome, segment_losses};
    let mut layout = Layout::default();
    layout.hard_pc = true;
    for i in 0..16 {
        let g = sample_genome(&layout, &mut stream_rng(9, i));
        let losses = segment_losses(&layout, &g, &[0xA5; 256], 64);
        assert!(losses.iter().all(|l| l.is_finite()), "founder {i}: {losses:?}");
    }
}

#[test]
fn duplication_grows_and_relative_loop_still_loops() {
    use bitlearn::rng::stream_rng;
    use bitlearn::softcpu::{delete_segment, duplicate_segment};
    let layout = Layout { regs: 8, ram: 8, prog: 8, microsteps: 1, hard_pc: false, fetch_restart: false, soft_ops: false, no_accum: false, lanes: 1, dynamic_steps: false, study_steps: 0, dynamic_emit: false, energy_cost: 0.0 };
    let mut inc = instr(&layout, Op::Add, 4, REG_ONE, 4);
    inc.jump_bias = HI; // jump_offset 0: loop on self, wherever it sits
    let mut g = genome(&layout, vec![inc]);
    let mut st = g.initial();
    st.regs[REG_ONE] = 1.0;
    run_microsteps(&layout, &g, &mut st, 3);
    let before = st.regs[4];
    assert!(duplicate_segment(&mut g, &mut stream_rng(3, 1), layout.prog));
    assert_eq!(g.prog.len(), 2);
    let mut st = g.initial();
    st.regs[REG_ONE] = 1.0;
    run_microsteps(&layout, &g, &mut st, 3);
    assert!((st.regs[4] - before).abs() < 0.1, "{} vs {before}", st.regs[4]);
    assert!(delete_segment(&mut g, &mut stream_rng(3, 2)));
    assert_eq!(g.prog.len(), 1);
    assert!(!delete_segment(&mut g, &mut stream_rng(3, 3)));
}

#[test]
fn resume_replays_uninterrupted_trajectory_exactly() {
    use bitlearn::softcpu::{evolve, EvolveConfig, PopulationCheckpoint};
    let layout = Layout {
        regs: 8,
        ram: 16,
        prog: 24,
        microsteps: 2,
        hard_pc: true,
        fetch_restart: false,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    // 512 B with 128 B windows: the cursor wraps after generation 3, so
    // the resumed segment must replay the wrap identically.
    let data: Vec<u8> = (0..512u32)
        .map(|i| ((i * 31 + i / 7) % 251) as u8)
        .collect();
    let base = |resume: Option<PopulationCheckpoint>| EvolveConfig {
        population: 24,
        generations: 6,
        segment_bytes: 32,
        segments_per_life: 2,
        trials: 2,
        sigma: 0.1,
        mutation_rate: 0.05,
        dup_rate: 0.2,
        del_rate: 0.1,
        seed: 7,
        life_relabel: false,
        life_complement: false,
        life_xor: false,
        islands: 1,
        resume,
        checkpoint_every: 3,
    };
    let mut captured: Option<PopulationCheckpoint> = None;
    let (pop_full, hist_full) = evolve(
        &layout,
        &base(None),
        &data,
        &mut |_| {},
        &mut |ck: &PopulationCheckpoint| {
            if ck.generation == 3 {
                captured = Some(ck.clone());
            }
        },
    );
    let ck = captured.expect("gen-3 checkpoint");
    assert_eq!(ck.generation, 3);
    assert_eq!(ck.cursor, 3 * 32 * 2 * 2);
    // The real resume path is through JSON; round-trip before resuming.
    let ck: PopulationCheckpoint =
        serde_json::from_str(&serde_json::to_string(&ck).unwrap()).unwrap();
    let mut captured_resumed: Option<PopulationCheckpoint> = None;
    let (pop_resumed, hist_resumed) = evolve(
        &layout,
        &base(Some(ck.clone())),
        &data,
        &mut |_| {},
        &mut |c: &PopulationCheckpoint| {
            if c.generation == 3 {
                captured_resumed = Some(c.clone());
            }
        },
    );
    assert_eq!(pop_resumed, pop_full);
    // Chained resume: the resumed segment re-emits the identical
    // checkpoint at the replayed generation.
    assert_eq!(captured_resumed.expect("chained checkpoint"), ck);
    assert_eq!(hist_resumed.len(), 3);
    for (r, f) in hist_resumed.iter().zip(&hist_full[3..]) {
        assert_eq!(r.generation, f.generation);
        assert_eq!(r.mean_bpb, f.mean_bpb);
        assert_eq!(r.best_bpb, f.best_bpb);
        assert_eq!(r.best_segment_bpbs, f.best_segment_bpbs);
        // Heritability bookkeeping survives the boundary (NaN != NaN).
        assert_eq!(r.rank_heritability.is_nan(), f.rank_heritability.is_nan());
        if !r.rank_heritability.is_nan() {
            assert_eq!(r.rank_heritability, f.rank_heritability);
            assert_eq!(r.expressed_frac, f.expressed_frac);
            assert_eq!(r.offspring_median_delta, f.offspring_median_delta);
        }
    }
}

#[test]
#[should_panic(expected = "checkpoint config mismatch")]
fn resume_with_drifted_config_is_rejected() {
    use bitlearn::softcpu::{evolve, EvolveConfig, PopulationCheckpoint};
    let layout = Layout {
        regs: 8,
        ram: 16,
        prog: 16,
        microsteps: 2,
        hard_pc: true,
        fetch_restart: false,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    let data: Vec<u8> = (0..2048u32).map(|i| (i % 251) as u8).collect();
    let cfg = |trials: usize, resume: Option<PopulationCheckpoint>| EvolveConfig {
        population: 8,
        generations: 3,
        segment_bytes: 32,
        segments_per_life: 2,
        trials,
        sigma: 0.1,
        mutation_rate: 0.05,
        dup_rate: 0.0,
        del_rate: 0.0,
        seed: 7,
        life_relabel: false,
        life_complement: false,
        life_xor: false,
        islands: 1,
        resume,
        checkpoint_every: 1,
    };
    let mut captured: Option<PopulationCheckpoint> = None;
    evolve(
        &layout,
        &cfg(2, None),
        &data,
        &mut |_| {},
        &mut |ck: &PopulationCheckpoint| {
            if ck.generation == 1 {
                captured = Some(ck.clone());
            }
        },
    );
    // Same checkpoint, drifted trials: must refuse, not silently fork.
    evolve(
        &layout,
        &cfg(3, Some(captured.expect("gen-1 checkpoint"))),
        &data,
        &mut |_| {},
        &mut |_: &PopulationCheckpoint| {},
    );
}

#[test]
fn relabel_evolve_replays_through_checkpoint() {
    use bitlearn::softcpu::{evolve, EvolveConfig, PopulationCheckpoint};
    let layout = Layout {
        regs: 8,
        ram: 16,
        prog: 24,
        microsteps: 2,
        hard_pc: true,
        fetch_restart: false,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    let data: Vec<u8> = (0..512u32)
        .map(|i| ((i * 31 + i / 7) % 251) as u8)
        .collect();
    let base = |resume: Option<PopulationCheckpoint>| EvolveConfig {
        population: 16,
        generations: 4,
        segment_bytes: 32,
        segments_per_life: 2,
        trials: 2,
        sigma: 0.1,
        mutation_rate: 0.05,
        dup_rate: 0.0,
        del_rate: 0.0,
        seed: 7,
        life_relabel: true,
        life_complement: false,
        life_xor: false,
        islands: 1,
        resume,
        checkpoint_every: 2,
    };
    let mut captured: Option<PopulationCheckpoint> = None;
    let (pop_full, hist_full) = evolve(
        &layout,
        &base(None),
        &data,
        &mut |_| {},
        &mut |ck: &PopulationCheckpoint| {
            if ck.generation == 2 {
                captured = Some(ck.clone());
            }
        },
    );
    assert!(hist_full.iter().all(|h| h.best_bpb.is_finite() && h.mean_bpb.is_finite()));
    let ck = captured.expect("gen-2 checkpoint");
    assert!(ck.life_relabel);
    let ck: PopulationCheckpoint =
        serde_json::from_str(&serde_json::to_string(&ck).unwrap()).unwrap();
    let (pop_resumed, _) = evolve(&layout, &base(Some(ck)), &data, &mut |_| {}, &mut |_| {});
    assert_eq!(pop_resumed, pop_full, "relabeled generations must replay exactly");
}

#[test]
fn online_unigram_learner_adapts_from_blank_ram() {
    use bitlearn::softcpu::{suffix_loss_after_prefix, PrefixMode, REG_ERR};
    let layout = Layout {
        regs: 8,
        ram: 8,
        prog: 1,
        microsteps: 1,
        hard_pc: true,
        fetch_restart: true,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    // 1-instruction online logistic-regression unigram learner:
    // ram[R4] += 0.5 * REG_ERR (imm=0, imm_mix=0 -> 1-sigm(0)=0.5), REG_PRED <- ram[R4].
    let mut store = instr(&layout, Op::Accum, 4, REG_ERR, REG_PRED);
    store.imm = 0.0;
    store.imm_mix = 0.0;
    let g = genome(&layout, vec![store]);
    let bytes = [0xFFu8; 64];
    let informative = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Informative);
    let neutral = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Neutral);
    let opposite = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Opposite);
    assert!(
        informative < 5.0,
        "informative suffix loss should be near 0 bits, got {informative}"
    );
    assert!(
        neutral > informative + 12.0,
        "informative prefix must beat neutral: info={informative}, neutral={neutral}"
    );
    assert!(
        opposite > neutral + 20.0,
        "opposite prefix must hurt more than neutral: opp={opposite}, neutral={neutral}"
    );
}

#[test]
fn online_markov_context_learner_learns_multi_bit_patterns_over_long_life() {
    use bitlearn::softcpu::{suffix_loss_after_prefix, PrefixMode, REG_ERR};
    let layout = Layout {
        regs: 8,
        ram: 32,
        prog: 4,
        microsteps: 4,
        hard_pc: true,
        fetch_restart: true,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    // 4-instruction online 5-bit Markov context learner from blank RAM:
    // [0] ACCUM sink <- ram[R4] += 0.5 * REG_ERR
    // [1] ADD   R4   <- R4 + R4       (shift context left, wrapped mod 64)
    // [2] ADD   R4   <- R4 + REG_IN   (append revealed bit)
    // [3] LOAD  PRED <- ram[R4]       (predict next bit from new 5-bit context)
    let mut s0 = instr(&layout, Op::Accum, 4, REG_ERR, layout.regs);
    s0.imm = 0.0;
    s0.imm_mix = 0.0;
    let s1 = instr(&layout, Op::Add, 4, 4, 4);
    let s2 = instr(&layout, Op::Add, 4, REG_IN, 4);
    let s3 = instr(&layout, Op::Load, 4, REG_ONE, REG_PRED);
    let g = genome(&layout, vec![s0, s1, s2, s3]);
    // 8192 bytes of repeating 0x3C (00111100): balanced 50% ones / 50% zeros
    // so any unigram learner gets 8.0 bpb, whereas a 5-bit context learner
    // predicts every transition after the prefix.
    let bytes = vec![0x3Cu8; 8192];
    let informative = suffix_loss_after_prefix(&layout, &g, &bytes, 4096, PrefixMode::Informative);
    let neutral = suffix_loss_after_prefix(&layout, &g, &bytes, 4096, PrefixMode::Neutral);
    let info_bpb = informative / 4096.0;
    let neutral_bpb = neutral / 4096.0;
    assert!(
        info_bpb < 0.01,
        "5-bit context learner should compress 0x3C stream to <0.01 bpb after prefix, got {info_bpb}"
    );
    assert!(
        neutral_bpb > info_bpb + 0.035,
        "informative prefix must beat neutral on 8 KiB life: info_bpb={info_bpb}, neutral_bpb={neutral_bpb}"
    );
}

#[test]
fn relabeled_window_permutes_each_life_independently() {
    use bitlearn::softcpu::{life_permutation, relabeled_window};
    let window: Vec<u8> = (0..512u32).map(|i| (i % 256) as u8).collect();
    let out = relabeled_window(7, 3, &window, 256);
    assert_eq!(out.len(), window.len());
    // Each life is a bijection of its source bytes (multiset preserved).
    for life in 0..2 {
        let mut a: Vec<u8> = window[life * 256..(life + 1) * 256].to_vec();
        let mut b: Vec<u8> = out[life * 256..(life + 1) * 256].to_vec();
        a.sort_unstable();
        b.sort_unstable();
        assert_eq!(a, b, "life {life} must preserve the byte multiset");
    }
    let p0 = life_permutation(7, 3, 0);
    let p1 = life_permutation(7, 3, 1);
    assert_ne!(p0, p1, "independent lives need independent permutations");
    assert_eq!(p0, life_permutation(7, 3, 0), "permutation must replay exactly");
    let mut seen = [false; 256];
    for &v in &p0 {
        assert!(!seen[v as usize], "permutation must be bijective");
        seen[v as usize] = true;
    }
}

#[test]
fn online_context_learner_survives_byte_relabeling() {
    use bitlearn::softcpu::{relabeled_window, suffix_loss_after_prefix, PrefixMode, REG_ERR};
    let layout = Layout {
        regs: 8,
        ram: 32,
        prog: 4,
        microsteps: 4,
        hard_pc: true,
        fetch_restart: true,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    let mut s0 = instr(&layout, Op::Accum, 4, REG_ERR, layout.regs);
    s0.imm = 0.0;
    s0.imm_mix = 0.0;
    let s1 = instr(&layout, Op::Add, 4, 4, 4);
    let s2 = instr(&layout, Op::Add, 4, REG_IN, 4);
    let s3 = instr(&layout, Op::Load, 4, REG_ONE, REG_PRED);
    let g = genome(&layout, vec![s0, s1, s2, s3]);
    // A repeated byte stays a repeated byte under any relabeling, so the
    // context learner must still acquire it within the life while a
    // fitted identity for 0x3C would be destroyed.
    let bytes = vec![0x3Cu8; 8192];
    let relabeled = relabeled_window(11, 0, &bytes, bytes.len());
    assert!(relabeled.iter().all(|&b| b == relabeled[0]), "repeated byte must stay repeated");
    let informative = suffix_loss_after_prefix(&layout, &g, &relabeled, 4096, PrefixMode::Informative);
    let neutral = suffix_loss_after_prefix(&layout, &g, &relabeled, 4096, PrefixMode::Neutral);
    let info_bpb = informative / 4096.0;
    assert!(info_bpb < 0.01, "relabeled context learner bpb {info_bpb}");
    assert!(
        neutral / 4096.0 > info_bpb + 0.035,
        "relabeled learner must still need its prefix"
    );
}

#[test]
fn hard_pc_soft_ops_is_smooth_and_matches_crisp_limit() {
    use bitlearn::rng::stream_rng;
    use bitlearn::softcpu::{mutated, sample_genome};
    let hard = Layout {
        regs: 12,
        ram: 32,
        prog: 16,
        microsteps: 4,
        hard_pc: true,
        fetch_restart: false,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    let hybrid = Layout { soft_ops: true, ..hard };
    // Crisp one-hot program: hard_pc+soft_ops agrees closely with hard_pc+hard_ops
    // (when registers stay within [-ram, ram) so wrap_reg is inactive).
    let bytes: Vec<u8> = (0..128u32).map(|i| (i * 53 + 17) as u8).collect();
    let mut store = instr(&hard, Op::Accum, 4, bitlearn::softcpu::REG_ERR, REG_PRED);
    store.imm = 0.0;
    store.imm_mix = 1.0986123; // 1 - sigmoid(ln 3) = 0.25
    let crisp = genome(&hard, vec![store]);
    let l_hard = segment_losses(&hard, &crisp, &bytes, 128)[0];
    let l_hybrid = segment_losses(&hybrid, &crisp, &bytes, 128)[0];
    assert!(
        (l_hard - l_hybrid).abs() < 1e-4,
        "crisp limit mismatch: hard {l_hard} vs hybrid {l_hybrid}"
    );
    // Random soft founder: tiny logit nudge changes behaviour smoothly under soft_ops
    // even when it does not flip any argmax.
    let g0 = sample_genome(&hybrid, &mut stream_rng(7, 0));
    let g1 = mutated(&g0, &mut stream_rng(7, 1), 0.01, 1.0);
    let b0 = segment_losses(&hybrid, &g0, &bytes, 128)[0];
    let b1 = segment_losses(&hybrid, &g1, &bytes, 128)[0];
    assert!(b0.is_finite() && b1.is_finite());
    assert!(
        (b0 - b1).abs() > 1e-9,
        "soft_ops must respond smoothly to small logit perturbations"
    );
}

#[test]
fn complement_twin_blocks_static_predictors_and_rewards_one_op_learner() {
    use bitlearn::softcpu::{complement_paired_window, segment_losses_trials, REG_ERR};
    let layout = Layout {
        regs: 8,
        ram: 8,
        prog: 1,
        microsteps: 1,
        hard_pc: true,
        fetch_restart: true,
        soft_ops: false,
        no_accum: false,
        lanes: 1,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    // Biased ASCII-like bytes (0x20 = space, 1 one / 7 zeros): static predictor
    // with positive PRED wins one half but loses on complement so twin average >= 8.0.
    let bytes = vec![0x20u8; 256];
    let paired = complement_paired_window(&bytes, 256);
    let mut static_biased = genome(&layout, vec![instr(&layout, Op::Mov, REG_ONE, REG_ONE, layout.regs)]);
    static_biased.init_regs[REG_PRED] = 1.5;
    let static_bpb =
        segment_losses_trials(&layout, &static_biased, &paired, 256, 256).iter().sum::<f64>()
            / paired.len() as f64;
    assert!(
        static_bpb > 8.0,
        "static biased predictor must score > 8.0 on complement twin, got {static_bpb}"
    );
    // 1-op online unigram learner beats 8.0 on BOTH halves of the complement twin.
    let mut store = instr(&layout, Op::Accum, 4, REG_ERR, REG_PRED);
    store.imm = 0.0;
    store.imm_mix = 2.1972246; // 1 - sigmoid(ln 9) = 0.10
    let learner = genome(&layout, vec![store]);
    let learner_bpb =
        segment_losses_trials(&layout, &learner, &paired, 256, 256).iter().sum::<f64>()
            / paired.len() as f64;
    assert!(
        learner_bpb < 5.0,
        "1-op online learner must strongly beat 8.0 on complement twin, got {learner_bpb}"
    );
}

#[test]
fn simd_lanes_support_dynamic_perm_sum_and_gather_scatter() {
    use bitlearn::softcpu::{suffix_loss_after_prefix, PrefixMode, REG_ERR};
    // 4-lane SIMD online learner using LANE + ACCUM (vectorized scatter) +
    // PERM (dynamic lane rotation) + SUM (horizontal reduction into PRED):
    // [0] LANE  R4   <- [0, 1, 2, 3]
    // [1] ADD   R4   <- R4 + 4*IN          (4 distinct RAM addresses per input bit!)
    // [2] ACCUM R5   <- ram[R4] += 0.25*ERR (simultaneous 4-cell scatter accumulate!)
    // [3] ADD   R6   <- R4 + 1             (rotation index = lane + 1)
    // [4] PERM  R7   <- perm(R5, R6)       (dynamic lane rotation!)
    // [5] SUM   PRED <- sum(R7)            (horizontal reduction into PRED!)
    let layout = Layout {
        regs: 12,
        ram: 32,
        prog: 6,
        microsteps: 6,
        hard_pc: true,
        fetch_restart: true,
        soft_ops: false,
        no_accum: false,
        lanes: 4,
        dynamic_steps: false,
        study_steps: 0,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    let mut s1 = instr(&layout, Op::Add, 4, REG_IN, 4);
    s1.imm = 0.0;
    s1.imm_mix = LO;
    let mut s2 = instr(&layout, Op::Accum, 4, REG_ERR, 5);
    s2.imm = 0.0;
    s2.imm_mix = 1.0986123; // 1 - sigm(ln 3) = 0.25
    let mut s3 = instr(&layout, Op::Add, 4, REG_ONE, 6);
    s3.imm = 1.0;
    s3.imm_mix = HI;
    let g = genome(
        &layout,
        vec![
            instr(&layout, Op::Lane, 0, 0, 4),
            s1,
            s2,
            s3,
            instr(&layout, Op::Perm, 5, 6, 7),
            instr(&layout, Op::Sum, 7, 0, REG_PRED),
        ],
    );
    let bytes = [0xFFu8; 64];
    let inf = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Informative) / 32.0;
    let neu = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Neutral) / 32.0;
    let opp = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Opposite) / 32.0;
    assert!(
        inf < 0.05 && neu > inf + 0.1 && opp > neu,
        "4-lane SIMD learner failed: inf={inf:.4} neu={neu:.4} opp={opp:.4}"
    );
}

#[test]
fn study_buffer_and_dynamic_yield_acquire_without_online_err() {
    use bitlearn::softcpu::{suffix_loss_after_prefix, PrefixMode};
    // Free-form Study Phase (no REG_ERR!):
    // [0] LANE  R4   <- [0, 1, 2, 3]
    // [1] RDBUF R5   <- read 4 bits at R4 from study_buf (0 or 1)
    // [2] SUB   R5   <- R5 - 0.5          (centered bit: -0.5 or +0.5)
    // [3] SUM   PRED <- sum(R5)           (estimate bit bias purely from study_buf!)
    // [4] YIELD                           (halt immediately after 5 steps!)
    // In query phase (with fetch_restart=false), PC stays after YIELD / yields
    // without touching PRED, proving acquisition came 100% from the Study Buffer.
    let layout = Layout {
        regs: 12,
        ram: 32,
        prog: 5,
        microsteps: 16,
        hard_pc: true,
        fetch_restart: false,
        soft_ops: false,
        no_accum: false,
        lanes: 4,
        dynamic_steps: true,
        study_steps: 64,
        dynamic_emit: false,
        energy_cost: 0.0,
    };
    let mut sub_half = instr(&layout, Op::Sub, 5, REG_ONE, 5);
    sub_half.imm = 0.5;
    sub_half.imm_mix = HI;
    let mut yld = instr(&layout, Op::Yield, 0, 0, layout.regs);
    yld.jump_bias = HI;
    yld.jump_offset = 0.0; // stay parked on Yield during query phase
    let g = genome(
        &layout,
        vec![
            instr(&layout, Op::Lane, 0, 0, 4),
            instr(&layout, Op::ReadBuf, 4, 0, 5),
            sub_half,
            instr(&layout, Op::Sum, 5, 0, REG_PRED),
            yld,
        ],
    );
    let bytes = [0xFFu8; 64];
    let inf = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Informative) / 32.0;
    let neu = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Neutral) / 32.0;
    let opp = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Opposite) / 32.0;
    assert!(
        inf < 2.0 && (neu - 8.0).abs() < 1e-3 && opp > 15.0,
        "study buffer learner failed: inf={inf:.4} neu={neu:.4} opp={opp:.4}"
    );
}

#[test]
fn dynamic_emit_chunks_8_bits_and_saves_energy() {
    // 8-lane organism emitting 8 bits per Yield step vs 1 bit per Yield step
    // on an all-1s byte stream: both predict perfectly, while the 8-bit
    // chunker pays ~8x less energy cost.
    let make_layout = |dynamic_emit: bool, energy_cost: f64| Layout {
        regs: 8,
        ram: 32,
        prog: 3,
        microsteps: 8,
        hard_pc: true,
        fetch_restart: false,
        soft_ops: false,
        no_accum: false,
        lanes: 8,
        dynamic_steps: true,
        study_steps: 0,
        dynamic_emit,
        energy_cost,
    };
    let l_fast = make_layout(true, 0.05);
    let l_slow = make_layout(false, 0.05);
    // 0: ADD R4 = ONE + 7.0 (= 8.0 -> Yield width 8)
    // 1: ADD PRED = ONE + 5.0 (= +6.0 -> p ~ 0.9975 on all 8 lanes)
    // 2: YIELD a=R4 (loops back to 2)
    let mut set_k = instr(&l_fast, Op::Add, REG_ONE, REG_ONE, 4);
    set_k.imm = 7.0;
    set_k.imm_mix = HI;
    let mut set_pred = instr(&l_fast, Op::Add, REG_ONE, REG_ONE, REG_PRED);
    set_pred.imm = 5.0;
    set_pred.imm_mix = HI;
    let mut yld = instr(&l_fast, Op::Yield, 4, 0, l_fast.regs);
    yld.jump_bias = HI;
    yld.jump_offset = 0.0;
    let g = genome(&l_fast, vec![set_k, set_pred, yld]);
    let bytes = [0xFFu8; 64];
    let bpb_chunked = segment_losses(&l_fast, &g, &bytes, 64)[0] / 64.0;
    let bpb_single = segment_losses(&l_slow, &g, &bytes, 64)[0] / 64.0;
    // Pure predictive bpb is ~0.03; energy adds 0.05*8 = 0.40 for 1-bit vs ~0.05 for 8-bit.
    assert!(
        bpb_chunked < 0.20 && bpb_single > 0.40 && bpb_single - bpb_chunked > 0.25,
        "expected 8-bit dynamic_emit to save energy: chunked={bpb_chunked:.4} single={bpb_single:.4}"
    );
    // And pure held-out predictive suffix bpb (no energy cost) is near 0 on both.
    let pred_only = bitlearn::softcpu::suffix_loss_after_prefix(
        &l_fast,
        &g,
        &bytes,
        16,
        bitlearn::softcpu::PrefixMode::Informative,
    ) / 48.0;
    assert!(pred_only < 0.10, "expected near-zero predictive bpb, got {pred_only:.4}");
}

#[test]
fn unbounded_ram_yield_emits_256_bits_in_one_step() {
    // Organism fills ram[0..256] with +6.0 in Phase 1 (using 8-lane scatter
    // across 32 steps), then yields with a=256, b=0 to emit 256 bits (32 bytes)
    // directly from RAM in a SINGLE step!
    let layout = Layout {
        regs: 8,
        ram: 256,
        prog: 6,
        microsteps: 8,
        hard_pc: true,
        fetch_restart: false,
        soft_ops: false,
        no_accum: false,
        lanes: 8,
        dynamic_steps: true,
        study_steps: 256,
        dynamic_emit: true,
        energy_cost: 0.01,
    };
    // 0: LANE R4 = [0..7]
    // 1: ADD  R5 = ONE + 5.0 (= +6.0)
    // 2: STORE ram[R4] = R5
    // 3: ADD  R4 = R4 + 8.0 (advance 8 cells)
    // 4: ADD  R6 = ONE + 255.0 (= 256.0 -> emit width 256!)
    //    Wait: loop 2..3 until R4 wraps back to 0? Even simpler: let study_steps
    //    run 32 passes of (STORE ram[R4] = +6; R4 += 8) via jump_offset = -1,
    //    Wait: we can just use 64-step study where 2..3 runs 32 times and then
    //    falls through when R4 == 248, OR fill init_ram? init_ram is tested
    //    directly too — let's fill ram[0..256] via R4 += 8 loop using GT!
    let mut set_val = instr(&layout, Op::Add, REG_ONE, REG_ONE, 5);
    set_val.imm = 5.0;
    set_val.imm_mix = HI;
    let store = instr(&layout, Op::Store, 4, 5, layout.regs);
    let mut adv = instr(&layout, Op::Add, 4, REG_ONE, 4);
    adv.imm = 8.0;
    adv.imm_mix = HI;
    // Jump back to slot 2 while R4[0] < 248 (i.e. 248 - R4[0] > 0 -> jump_coef < 0).
    adv.jump_bias = 247.5;
    adv.jump_coef = -1.0;
    adv.jump_offset = -1.0; // slot 3 - 1 = slot 2
    let mut set_k = instr(&layout, Op::Add, REG_ONE, REG_ONE, 6);
    set_k.imm = 255.0;
    set_k.imm_mix = HI;
    let mut yld = instr(&layout, Op::Yield, 6, 7, layout.regs);
    yld.jump_bias = HI;
    yld.jump_offset = 0.0; // stay parked on Yield(k=256, addr=0)
    let g = genome(
        &layout,
        vec![
            instr(&layout, Op::Lane, 0, 0, 4),
            set_val,
            store,
            adv,
            set_k,
            yld,
        ],
    );
    // Segment 0 (32 B) = study phase; Segment 1 (32 B = 256 bits) = emitted in 1 Yield!
    let bytes = [0xFFu8; 64];
    let losses = segment_losses(&layout, &g, &bytes, 32);
    let seg1_bpb = losses[1] / 32.0;
    // Predictive bpb ~0.0036; study ops ~67 * 0.01 / 32 ~0.021; query ops = 1 * 0.01 / 32 ~0.0003!
    assert!(
        seg1_bpb < 0.06,
        "expected 256-bit single-step RAM Yield to score near 0 bpb, got {seg1_bpb:.4}"
    );
    let pred_only = bitlearn::softcpu::suffix_loss_after_prefix(
        &layout,
        &g,
        &bytes,
        32,
        bitlearn::softcpu::PrefixMode::Informative,
    ) / 32.0;
    // Exact analytical bpb for logit=+6.0 across 256 bits is 8*log2(1+e^-6) = 0.02857.
    assert!(
        (pred_only - 0.02857).abs() < 1e-3,
        "expected exact 0.0286 bpb from 256-bit RAM Yield, got {pred_only:.4}"
    );
}

#[test]
fn vector_vload_vaccum_and_dot_enable_compact_online_learner() {
    // 4-instruction 8-lane vector learner on blank RAM:
    //   0: VACCUM ram[0..8] += ERR        (1 op updates all 8 byte-bit weights!)
    //   1: VLOAD  PRED = ram[0..8]        (1 op loads all 8 byte-bit logits!)
    //   2: ADD    R4 = ONE + 7.0 (= 8.0)  (emit width 8)
    //   3: YIELD  a=R4                    (emits 8 bits at once, loops to 0)
    // Plus verify `Op::Dot` computes exact inner product.
    let layout = Layout {
        regs: 8,
        ram: 64,
        prog: 4,
        microsteps: 8,
        hard_pc: true,
        fetch_restart: false,
        soft_ops: false,
        no_accum: false,
        lanes: 8,
        dynamic_steps: true,
        study_steps: 0,
        dynamic_emit: true,
        energy_cost: 0.0,
    };
    let vacc = instr(&layout, Op::VAccum, 5, bitlearn::softcpu::REG_ERR, layout.regs); // R5=0 -> ram[0..8]
    let vload = instr(&layout, Op::VLoad, 5, 0, REG_PRED);
    let mut set_k = instr(&layout, Op::Add, REG_ONE, REG_ONE, 4);
    set_k.imm = 7.0;
    set_k.imm_mix = HI;
    let yld = instr(&layout, Op::Yield, 4, 0, layout.regs);
    let g = genome(&layout, vec![vacc, vload, set_k, yld]);
    let bytes = [0xB5u8; 64]; // 10110101 repeated
    let inf = bitlearn::softcpu::suffix_loss_after_prefix(
        &layout,
        &g,
        &bytes,
        32,
        bitlearn::softcpu::PrefixMode::Informative,
    ) / 32.0;
    let opp = bitlearn::softcpu::suffix_loss_after_prefix(
        &layout,
        &g,
        &bytes,
        32,
        bitlearn::softcpu::PrefixMode::Opposite,
    ) / 32.0;
    assert!(
        inf < 0.5 && opp > 3.0 && opp - inf > 3.0,
        "4-op VLoad/VAccum learner failed: inf={inf:.4} opp={opp:.4}"
    );
    // Verify Op::Dot computes sum_k lane[k] * lane[k] = 0+1+4+9+16+25+36+49 = 140.
    let dot_layout = Layout {
        prog: 3,
        microsteps: 3,
        dynamic_steps: false,
        dynamic_emit: false,
        ..layout
    };
    let g_dot = genome(
        &dot_layout,
        vec![
            instr(&dot_layout, Op::Lane, 0, 0, 4),
            instr(&dot_layout, Op::Dot, 4, 4, REG_PRED),
            instr(&dot_layout, Op::Mov, REG_PRED, REG_PRED, REG_PRED),
        ],
    );
    // After 1st bit (logit 0), PRED becomes 140.0 -> sigmoid(140) ~ 1.0 -> near-0 loss on 0xFF.
    let dot_loss = segment_losses(&dot_layout, &g_dot, &[0xFFu8; 8], 8)[0] / 8.0;
    assert!(dot_loss < 0.2, "expected Op::Dot to produce large positive logit, got {dot_loss:.4}");
}

#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
#[test]
fn jit8_matches_interpreter_on_random_programs() {
    if !bitlearn::softcpu::jit::avx2_jit_available() {
        return;
    }
    let data: Vec<u8> = (0..512).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
    for &dynamic_emit in &[false, true] {
        let layout = Layout {
            regs: 12,
            ram: 64,
            prog: 24,
            microsteps: 8,
            hard_pc: true,
            fetch_restart: false,
            soft_ops: false,
            no_accum: false,
            lanes: 8,
            dynamic_steps: true,
            study_steps: 128,
            dynamic_emit,
            energy_cost: 0.001,
        };
        for seed in 0..50u64 {
            let mut rng = bitlearn::rng::stream_rng(777, seed + if dynamic_emit { 1000 } else { 0 });
            let g = bitlearn::softcpu::sample_genome(&layout, &mut rng);
            let ref_l = bitlearn::softcpu::segment_losses_trials_interp8(&layout, &g, &data, 64, 256);
            let jit_l = bitlearn::softcpu::segment_losses_trials_jit8(&layout, &g, &data, 64, 256);
            assert_eq!(ref_l.len(), jit_l.len());
            for (i, (&r, &j)) in ref_l.iter().zip(jit_l.iter()).enumerate() {
                assert!(
                    (r - j).abs() < 1e-2,
                    "JIT parity mismatch (dynamic_emit={dynamic_emit} seed={seed} seg={i}): ref={r:.6} jit={j:.6}"
                );
            }
        }
    }
}
