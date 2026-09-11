//! CUDA correctness fixtures only, never training seeds or learning evidence.
#![cfg(feature = "cuda")]
use bitlearn::emergence::collective_cuda::Engine;
use bitlearn::emergence::collective_genome::{ByteLogit, Member, BYTE_VALUES, LOOKAHEAD_BYTES};
use bitlearn::emergence::graph::{Graph, Node, Source};

// Two byte outcomes with near-zero remaining mass; biases name probabilities,
// not bit marginals. Initial authority is already present in initial forecasts.
fn member(p: f32, a: f32) -> Member {
    Member {
        graph: Graph {
            nodes: vec![Node {
                id: 7,
                sources: [Source::Half; 2],
                q: [a; 4],
                lambda: 1.0,
                initial: a,
            }],
            output: 7,
            next_id: 8,
        },
        authority: 7,
        logits: (0..LOOKAHEAD_BYTES * BYTE_VALUES)
            .map(|i| ByteLogit {
                source: 7,
                weight: 0.0,
                bias: match i % BYTE_VALUES {
                    255 => p.ln(),
                    0 => (1.0 - p).ln(),
                    _ => -40.0,
                },
            })
            .collect(),
    }
}
fn near(a: f64, b: f64) {
    assert!(
        a.is_finite() && b.is_finite() && (a - b).abs() < 1e-10,
        "{a:.17} != {b:.17}"
    );
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn abstention_transitions_and_uniform_control_use_actual_collective_probability() {
    let mut engine = Engine::new().unwrap();
    let data = [0xff; 8];
    let members = [member(0.875, 1.0), member(0.125, 0.0)];
    let predictions = engine.predict_members(&members, true, &data, 8).unwrap();
    let p = engine.download_predictions(&predictions).unwrap();
    let mut mix = engine.mixture(predictions).unwrap();
    near(engine.loss(&mix).unwrap(), -(p[255] as f64).log2());
    let children = engine
        .predict_members(&[member(0.125, 0.0)], true, &data, 8)
        .unwrap();
    let before = engine.loss(&mix).unwrap();
    let gain = engine.gains(&mix, &children, &[0]).unwrap()[0];
    engine.replace(&mut mix, 0, &children, 0).unwrap();
    near(engine.loss(&mix).unwrap(), 8.0);
    near(gain, before - 8.0);
    let returning = engine
        .predict_members(&[member(0.875, 0.25)], true, &data, 8)
        .unwrap();
    let gain = engine.gains(&mix, &returning, &[1]).unwrap()[0];
    engine.replace(&mut mix, 1, &returning, 0).unwrap();
    near(gain, 8.0 - engine.loss(&mix).unwrap());
    near(engine.loss(&mix).unwrap(), before);
    let control = engine.predict_members(&members, false, &data, 8).unwrap();
    let control_p = engine.download_predictions(&control).unwrap();
    let expected =
        -((control_p[255] as f64 + control_p[data.len() * BYTE_VALUES + 255] as f64) / 2.0).log2();
    let control = engine.mixture(control).unwrap();
    near(engine.loss(&control).unwrap(), expected);
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn excluding_dominant_authority_preserves_tiny_remaining_knowledge() {
    let mut engine = Engine::new().unwrap();
    let data = [0xff; 8];
    let tiny = 2.0f32.powi(-100);
    let predictions = engine
        .predict_members(&[member(0.875, 1.0), member(0.125, tiny)], true, &data, 8)
        .unwrap();
    let p = engine.download_predictions(&predictions).unwrap();
    let expected = -(p[data.len() * BYTE_VALUES + 255] as f64).log2();
    let mut mix = engine.mixture(predictions).unwrap();
    let child = engine
        .predict_members(&[member(0.5, 0.0)], true, &data, 8)
        .unwrap();
    let before = engine.loss(&mix).unwrap();
    let gain = engine.gains(&mix, &child, &[0]).unwrap()[0];
    engine.replace(&mut mix, 0, &child, 0).unwrap();
    near(engine.loss(&mix).unwrap(), expected);
    near(gain, before - expected);
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn cached_rows_and_fingerprints_include_authority_and_preserve_exact_predictions() {
    let mut engine = Engine::new().unwrap();
    let data = [0x55; 4];
    let predictions = engine
        .predict_members(
            &[member(0.75, 1.0), member(0.25, 0.0), member(0.75, 0.0)],
            true,
            &data,
            4,
        )
        .unwrap();
    let fp = engine.fingerprints(&predictions).unwrap();
    assert_ne!(fp[0], fp[2]);
    assert_eq!(
        fp[1], fp[2],
        "abstaining private predictions cannot change contribution"
    );
    let gathered = engine.gather(&predictions, &[2, 0, 2]).unwrap();
    assert_eq!(
        engine
            .equal_rows(&predictions, &gathered, &[2, 0, 0], &[0, 1, 2])
            .unwrap(),
        [true, true, false]
    );
    assert_eq!(
        engine.fingerprints(&gathered).unwrap(),
        [fp[2], fp[0], fp[2]]
    );
    let joined = engine.concatenate(&[&gathered, &predictions]).unwrap();
    assert_eq!(
        engine
            .equal_rows(
                &joined,
                &predictions,
                &[0, 1, 2, 3, 4, 5],
                &[2, 0, 2, 0, 1, 2]
            )
            .unwrap(),
        [true; 6]
    );
    let contiguous = engine.gather(&joined, &[2, 3]).unwrap();
    assert_eq!(engine.fingerprints(&contiguous).unwrap(), [fp[2], fp[0]]);
    let single = engine.gather(&joined, &[3]).unwrap();
    assert_eq!(engine.fingerprints(&single).unwrap(), [fp[0]]);
    let cloned = engine.clone_predictions(&predictions).unwrap();
    let mut mix = engine.mixture(cloned).unwrap();
    let snapshot = engine.snapshot(&mix).unwrap();
    assert_eq!(
        engine
            .equal_rows(&snapshot, &predictions, &[0, 1, 2], &[0, 1, 2])
            .unwrap(),
        [true; 3]
    );
    engine.replace(&mut mix, 0, &gathered, 0).unwrap();
    let replaced = engine.snapshot(&mix).unwrap();
    assert_eq!(
        engine
            .equal_rows(&snapshot, &replaced, &[0, 2], &[0, 0])
            .unwrap(),
        [false, true],
        "replacement changes the selected row without changing frozen snapshots"
    );
    assert_eq!(
        engine.fingerprints(&replaced).unwrap(),
        [fp[2], fp[1], fp[2]]
    );
    let mut independent = Engine::new().unwrap();
    let different = independent
        .predict_members(&[member(0.25, 1.0)], true, &data, 4)
        .unwrap();
    assert_eq!(
        engine
            .equal_rows(&snapshot, &different, &[0], &[0])
            .unwrap(),
        [false],
        "independent engines must not share prediction identities"
    );
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn equality_checks_unobserved_categories_not_just_realized_probability() {
    let mut engine = Engine::new().unwrap();
    let a = member(0.75, 1.0);
    let mut b = a.clone();
    for head in 0..LOOKAHEAD_BYTES {
        b.logits.swap(head * BYTE_VALUES, head * BYTE_VALUES + 1);
    }
    let predictions = engine
        .predict_members(&[a, b], false, &[0xff; 5], 5)
        .unwrap();
    let p = engine.download_predictions(&predictions).unwrap();
    assert_eq!(
        p[255],
        p[5 * BYTE_VALUES + 255],
        "same probability for the actual byte"
    );
    assert_ne!(p[0], p[5 * BYTE_VALUES]);
    assert_eq!(
        engine
            .equal_rows(&predictions, &predictions, &[0], &[1])
            .unwrap(),
        [false]
    );
    let fp = engine.fingerprints(&predictions).unwrap();
    assert_ne!(fp[0], fp[1]);
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn scoring_targets_cannot_drive_predictions_authorities_or_utf8_boundaries() {
    let mut engine = Engine::new().unwrap();
    let mut m = member(0.5, 0.5);
    m.graph.nodes[0].sources = [Source::PreviousInput, Source::Half];
    m.graph.nodes[0].q = [0.0, 0.0, 1.0, 1.0];
    for logit in m.logits.iter_mut().skip(255).step_by(BYTE_VALUES) {
        logit.weight = 2.0;
    }
    let inputs = "Aé€𐍈end!".as_bytes();
    let a = engine
        .predict_inputs(
            &[m.clone()],
            true,
            inputs,
            &vec![0; inputs.len()],
            inputs.len(),
            0,
        )
        .unwrap();
    let b = engine
        .predict_inputs(
            &[m],
            true,
            inputs,
            &vec![0xff; inputs.len()],
            inputs.len(),
            0,
        )
        .unwrap();
    assert_eq!(
        engine.download_predictions(&a).unwrap(),
        engine.download_predictions(&b).unwrap()
    );
    assert_eq!(
        engine.download_authorities(&a).unwrap(),
        engine.download_authorities(&b).unwrap()
    );
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn equality_checks_the_final_byte_after_a_long_equal_prefix() {
    let mut engine = Engine::new().unwrap();
    let mut m = member(0.5, 0.5);
    m.graph.nodes[0].sources = [Source::PreviousInput, Source::Half];
    m.graph.nodes[0].q = [0.0, 0.0, 1.0, 1.0];
    for logit in m.logits.iter_mut().skip(255).step_by(BYTE_VALUES) {
        logit.weight = 2.0;
    }
    let inputs = vec![0; 1029];
    let mut changed = inputs.clone();
    changed[1024] = 1;
    let a = engine
        .predict_inputs(&[m.clone()], false, &inputs, &inputs, inputs.len(), 0)
        .unwrap();
    let b = engine
        .predict_inputs(&[m], false, &changed, &inputs, inputs.len(), 0)
        .unwrap();
    let pa = engine.download_predictions(&a).unwrap();
    let pb = engine.download_predictions(&b).unwrap();
    let last = 1028 * BYTE_VALUES;
    assert_eq!(&pa[..last], &pb[..last]);
    assert_ne!(&pa[last..], &pb[last..]);
    assert_eq!(engine.equal_rows(&a, &b, &[0], &[0]).unwrap(), [false]);
    assert_eq!(engine.equal_rows(&a, &a, &[0], &[0]).unwrap(), [true]);
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn per_life_query_ranges_exclude_prefix_and_weight_the_short_tail() {
    let mut engine = Engine::new().unwrap();
    let bytes = [0x00, 0xff, 0xff, 0x00, 0x00, 0x00, 0xff];
    let predictions = engine
        .predict_members(&[member(0.75, 1.0)], true, &bytes, 4)
        .unwrap();
    let p = engine.download_predictions(&predictions).unwrap();
    let expected = (-(p[255] as f64).log2() * 2.0 - (p[0] as f64).log2()) / 3.0;
    let mixture = engine.mixture(predictions).unwrap();
    near(engine.loss_range(&mixture, 2, 4).unwrap(), expected);
    assert!(engine.loss_range(&mixture, 4, 5).is_err());
}
