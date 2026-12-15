use bitlearn::field::{
    evolve_es, evolve_pop, segment_losses_trials, suffix_loss_after_prefix, CompiledField,
    EsConfig, FieldGenome, FieldLayout, PopConfig, CH_IN, CH_PRED, D, N_INPUTS,
};
use bitlearn::softcpu::PrefixMode;

#[test]
fn blank_identity_field_stays_exact_8_bpb() {
    let layout = FieldLayout {
        n_cells: 64,
        n_particles: 4,
        steps_per_bit: 2,
    };
    let g = FieldGenome::identity();
    let data = [0xAAu8; 64];
    let losses = segment_losses_trials(&layout, &g, &data, 32, 64);
    let bpb = losses.iter().sum::<f64>() / 64.0;
    assert!((bpb - 8.0).abs() < 1e-6, "expected 8.0 bpb, got {bpb:.6}");
}

#[test]
fn pure_bilinear_field_learns_online_from_blank_state() {
    // No coded gates, no coded decay, no coded layers, no precomputed BCE gradient:
    // just W_s[PRED, PRED] = 0.97, W_s[PRED, IN] = 0.25 (pure raw bipolar CH_IN).
    let layout = FieldLayout {
        n_cells: 64,
        n_particles: 4,
        steps_per_bit: 1,
    };
    let mut g = FieldGenome::scaled_identity(0.97);
    let stride = 1 + N_INPUTS;
    g.rules[0][CH_PRED * stride + 1 + CH_IN] = 0.25;
    let bytes = [0xFFu8; 64];
    let inf = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Informative) / 32.0;
    let neu = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Neutral) / 32.0;
    let opp = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Opposite) / 32.0;
    assert!(
        inf < 0.15 && inf < neu - 0.1 && neu < opp - 1.0,
        "bilinear online learner failed: inf={inf:.4} neu={neu:.4} opp={opp:.4}"
    );
}

#[test]
fn field_deposit_writes_dynamically_to_addressed_cell_and_persists() {
    // Particle 0 at pos_b = 5.0 deposits s[CH_PRED] into field[5], then moves away;
    // untouched field[5] conserves its exact value indefinitely (zero decay).
    let mut g = FieldGenome::identity();
    let stride = 1 + N_INPUTS;
    g.rules[0][(D + CH_PRED) * stride + 1 + CH_PRED] = 1.0;
    let compiled = CompiledField::compile(&g);
    let mut field = vec![[0.0f32; D]; 256];
    let mut particles = vec![[0.0f32; D]; 4];
    let mut pos_a = vec![0.0f32; 4];
    let mut pos_b = vec![0.0f32; 4];
    pos_b[0] = 5.0;
    particles[0][CH_PRED] = 3.5;
    compiled.step_particles(&mut field, &mut particles, &mut pos_a, &mut pos_b);
    assert!(
        (field[5][CH_PRED] - 3.5).abs() < 1e-5,
        "expected dynamic deposit to cell 5 = 3.5, got {}",
        field[5][CH_PRED]
    );
    // Move particle 0 away and run 1000 steps: untouched field[5] must stay exact 3.5.
    pos_b[0] = 20.0;
    particles[0][CH_PRED] = 0.0;
    for _ in 0..1000 {
        compiled.step_particles(&mut field, &mut particles, &mut pos_a, &mut pos_b);
    }
    assert!(
        (field[5][CH_PRED] - 3.5).abs() < 1e-5,
        "expected untouched cell 5 to persist at 3.5 after 1000 steps, got {}",
        field[5][CH_PRED]
    );
}

#[test]
fn es_evolves_bilinear_online_learner_on_complement_twins() {
    let layout = FieldLayout {
        n_cells: 64,
        n_particles: 2,
        steps_per_bit: 1,
    };
    let data = [0xFFu8; 256];
    let cfg = EsConfig {
        pairs: 32,
        generations: 80,
        segment_bytes: 32,
        segments_per_life: 2,
        trials: 1,
        sigma: 0.03,
        lr: 0.08,
        seed: 7,
        life_relabel: false,
        life_complement: true,
        life_xor: false,
    };
    let (center, hist) = evolve_es(&layout, &cfg, &data, &mut |_| {});
    let final_bpb = hist.last().unwrap().center_bpb;
    assert!(
        final_bpb < 5.0,
        "expected ES to evolve online bilinear learner < 5.0 bpb on complement twins, got {final_bpb:.4}"
    );
    let inf = suffix_loss_after_prefix(&layout, &center, &data[..64], 32, PrefixMode::Informative) / 32.0;
    let opp = suffix_loss_after_prefix(&layout, &center, &data[..64], 32, PrefixMode::Opposite) / 32.0;
    assert!(
        inf < 0.15 && opp > inf + 0.2,
        "expected strong causal acquisition (inf << opp): inf={inf:.4} opp={opp:.4}"
    );
}

#[test]
fn pop_evolves_bilinear_online_learner_on_complement_twins() {
    let layout = FieldLayout {
        n_cells: 64,
        n_particles: 2,
        steps_per_bit: 1,
    };
    let data = [0xFFu8; 256];
    let cfg = PopConfig {
        pop_size: 64,
        islands: 4,
        generations: 80,
        segment_bytes: 32,
        segments_per_life: 2,
        trials: 1,
        select_frac: 0.25,
        select_rank_temp: 0.15,
        explore_frac: 0.05,
        crossover_p: 0.25,
        migrate_every: 20,
        seed: 7,
        life_relabel: false,
        life_complement: true,
        life_xor: false,
    };
    let (best, hist) = evolve_pop(&layout, &cfg, &data, None, &mut |_| {});
    let final_bpb = hist.last().unwrap().best_bpb;
    assert!(
        final_bpb < 5.0,
        "expected pop evolution to evolve online bilinear learner < 5.0 bpb, got {final_bpb:.4}"
    );
    let inf = suffix_loss_after_prefix(&layout, &best, &data[..64], 32, PrefixMode::Informative) / 32.0;
    let opp = suffix_loss_after_prefix(&layout, &best, &data[..64], 32, PrefixMode::Opposite) / 32.0;
    assert!(
        inf < 0.1 && opp > inf + 0.5,
        "expected strong causal acquisition (inf << opp): inf={inf:.4} opp={opp:.4}"
    );
}

#[test]
fn gene_duplication_is_exact_neutral() {
    let layout = FieldLayout {
        n_cells: 64,
        n_particles: 4,
        steps_per_bit: 2,
    };
    let mut rng = bitlearn::rng::stream_rng(42, 0);
    let g0 = FieldGenome::random_diverse(&mut rng);
    let mut g1 = g0.clone();
    g1.duplicate_rule(layout.n_particles, &mut rng);
    assert_eq!(g1.n_rules(), 2);
    let data = b"The quick brown fox jumps over the lazy dog. 0123456789!@#$%^&*()";
    let l0 = segment_losses_trials(&layout, &g0, data, 32, 64);
    let l1 = segment_losses_trials(&layout, &g1, data, 32, 64);
    assert_eq!(l0, l1, "neutral gene duplication must preserve exact dynamics");
}
