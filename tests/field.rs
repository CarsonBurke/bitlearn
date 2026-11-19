use bitlearn::field::{
    evolve_es, segment_losses_trials, suffix_loss_after_prefix, CompiledField, EsConfig,
    FieldGenome, FieldLayout, CH_ADDR_B, CH_ERR, CH_PRED, D, N_INPUTS,
};
use bitlearn::softcpu::PrefixMode;

#[test]
fn blank_identity_field_stays_exact_8_bpb() {
    let layout = FieldLayout {
        n_cells: 16,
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
    // No coded gates, no coded decay, no coded layers:
    // just W_s = I plus W_s[CH_PRED, CH_ERR] = 0.25 (s_0[PRED] += 0.25 * s_0[ERR]).
    let layout = FieldLayout {
        n_cells: 16,
        steps_per_bit: 1,
    };
    let mut g = FieldGenome::identity();
    let stride = 1 + N_INPUTS;
    g.params[CH_PRED * stride + 1 + CH_ERR] = 0.25;
    let bytes = [0xFFu8; 64];
    let inf = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Informative) / 32.0;
    let neu = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Neutral) / 32.0;
    let opp = suffix_loss_after_prefix(&layout, &g, &bytes, 32, PrefixMode::Opposite) / 32.0;
    assert!(
        inf < 0.2 && inf < neu - 0.5 && neu < opp - 1.0,
        "bilinear online learner failed: inf={inf:.4} neu={neu:.4} opp={opp:.4}"
    );
}

#[test]
fn field_deposit_writes_dynamically_to_addressed_cell() {
    // Cell 0 sets addr_b = +5.0 and deposits s[CH_PRED] into cell 5.
    let mut g = FieldGenome::identity();
    let stride = 1 + N_INPUTS;
    // deposit[CH_PRED] = 1.0 * s_i[CH_PRED]
    g.params[(D + CH_PRED) * stride + 1 + CH_PRED] = 1.0;
    let compiled = CompiledField::compile(&g);
    let mut field = vec![[0.0f32; D]; 16];
    let mut next = vec![[0.0f32; D]; 16];
    field[0][CH_ADDR_B] = 5.0;
    field[0][CH_PRED] = 3.5;
    compiled.step(&field, &mut next);
    assert!(
        (next[5][CH_PRED] - 3.5).abs() < 1e-5,
        "expected dynamic deposit to cell 5 = 3.5, got {}",
        next[5][CH_PRED]
    );
}

#[test]
fn es_evolves_bilinear_online_learner_on_complement_twins() {
    // Complement-twinned constant-bit stream: static predictors are locked at >= 8.0 bpb.
    // Pure black-box rank-ES should evolve a genuine online bilinear learner cleanly < 5.0 bpb!
    let layout = FieldLayout {
        n_cells: 8,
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
        inf < 0.05 && opp > inf + 0.2,
        "expected strong causal acquisition (inf << opp): inf={inf:.4} opp={opp:.4}"
    );
}
