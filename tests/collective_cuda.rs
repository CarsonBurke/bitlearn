//! Real-device correctness fixtures, not evidence of evolutionary competence.
//! Run through mlq with --include-ignored. No device failure is skipped.
#![cfg(feature = "cuda")]

use bitlearn::data::BitSlice;
use bitlearn::emergence::collective_cuda::Engine;
use bitlearn::emergence::graph::{self, Graph, Node, Source};

fn constant(p: f32) -> Graph {
    Graph {
        nodes: vec![Node {
            id: 17,
            sources: [Source::Half; 2],
            q: [p; 4],
            lambda: 1.0,
            initial: 0.5,
        }],
        output: 17,
        next_id: 18,
    }
}

fn near(a: f64, b: f64, tolerance: f64) {
    assert!(
        a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance,
        "actual={a:.17}, expected={b:.17}"
    );
}

fn balanced_loss(p: f64) -> f64 {
    -4.0 * (p.log2() + (1.0 - p).log2())
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn inferior_individual_is_useful_until_its_strategy_is_abundant() {
    let mut engine = Engine::new().unwrap();
    let bytes = [0x55; 8];
    let residents = engine
        .predict(&[constant(0.8), constant(0.8)], &bytes, 8)
        .unwrap();
    let baseline = engine.individual_losses(&residents).unwrap()[0];
    let children = engine
        .predict(&[constant(0.1), constant(0.1)], &bytes, 8)
        .unwrap();
    let child_loss = engine.individual_losses(&children).unwrap()[0];
    assert!(
        child_loss > baseline,
        "fixture must be worse under standalone selection"
    );
    let mut mixture = engine.mixture(residents).unwrap();
    let before = engine.loss(&mixture).unwrap();
    let stale_gains = engine.gains(&mixture, &children, &[0, 1]).unwrap();
    assert!(stale_gains.iter().all(|gain| *gain > 0.0));
    engine.replace(&mut mixture, 0, &children, 0).unwrap();
    let after = engine.loss(&mixture).unwrap();
    near(before - after, stale_gains[0], 1e-11);
    near(
        after,
        balanced_loss((0.8f32 as f64 + 0.1f32 as f64) / 2.0),
        1e-11,
    );
    // Installing both independently beneficial proposals would be harmful.
    let revised = engine.gains(&mixture, &children, &[0, 1]).unwrap();
    near(revised[0], 0.0, 1e-14);
    assert!(
        revised[1] < 0.0,
        "recompute credit after the first replacement"
    );
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn tiny_replacement_gain_is_not_lost_to_float_mixture_rounding() {
    let mut engine = Engine::new().unwrap();
    let bytes = [0xff; 16];
    let residents = engine
        .predict(&vec![constant(0.5); 64], &bytes, 16)
        .unwrap();
    let next = f32::from_bits(0.5f32.to_bits() + 1);
    let children = engine.predict(&[constant(next)], &bytes, 16).unwrap();
    let mixture = engine.mixture(residents).unwrap();
    let gain = engine.gains(&mixture, &children, &[63]).unwrap()[0];
    let expected = 8.0 * (((next as f64 - 0.5) / 64.0) / 0.5).ln_1p() / std::f64::consts::LN_2;
    assert!(gain > 0.0);
    near(gain, expected, 1e-14);
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn graph_prediction_and_partial_life_match_production_and_reference() {
    let mut engine = Engine::new().unwrap();
    let graph = Graph {
        nodes: vec![
            Node {
                id: 42,
                sources: [Source::Node(7), Source::PreviousInput],
                q: [0.17, 0.91, 0.38, 0.64],
                lambda: 0.37,
                initial: 0.81,
            },
            Node {
                id: 7,
                sources: [Source::PreviousInput, Source::Node(42)],
                q: [0.03, 0.77, 0.94, 0.26],
                lambda: 0.83,
                initial: 0.12,
            },
        ],
        output: 42,
        next_id: 43,
    };
    let mut dangling = graph.clone();
    dangling.output = 41;
    let graphs = [graph, dangling, constant(0.0), constant(1.0), constant(0.0)];
    let bytes = [0x81, 0x32, 0xff, 0x00, 0x69, 0x27, 0xa5, 0x11, 0xf0];
    let predictions = engine.predict(&graphs, &bytes, 4).unwrap();
    let losses = engine.individual_losses(&predictions).unwrap();
    let actual = engine.download_predictions(&predictions).unwrap();
    let production = graph::evaluate_windowed_cuda(&graphs, &bytes, 4, false).unwrap();
    let mut reference = vec![Vec::new(); graphs.len()];
    for (i, graph) in graphs.iter().enumerate() {
        near(losses[i], production[i], 1e-9);
        for chunk in bytes.chunks(4) {
            reference[i]
                .extend(graph::trace_cpu(graph, &BitSlice { bytes: chunk }, false).unwrap());
        }
        for (bit, &expected) in reference[i].iter().enumerate() {
            let p = (actual[i * bytes.len() * 8 + bit] as f64).clamp(
                bitlearn::config::DEFAULT_EPS,
                1.0 - bitlearn::config::DEFAULT_EPS,
            );
            near(p, expected, 1e-12);
        }
    }
    let expected: f64 = (0..bytes.len() * 8)
        .map(|bit| {
            let p = reference.iter().map(|trace| trace[bit]).sum::<f64>() / graphs.len() as f64;
            let target = (bytes[bit / 8] >> (7 - bit % 8)) & 1;
            -if target == 1 { p } else { 1.0 - p }.log2()
        })
        .sum::<f64>()
        / bytes.len() as f64;
    let mixture = engine.mixture(predictions).unwrap();
    near(engine.loss(&mixture).unwrap(), expected, 1e-9);
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn candidates_cannot_be_compared_across_data_or_reset_boundaries() {
    let mut engine = Engine::new().unwrap();
    let resident = engine.predict(&[constant(0.7)], &[0x55, 0xaa], 2).unwrap();
    let mut mixture = engine.mixture(resident).unwrap();
    let wrong_data = engine.predict(&[constant(0.7)], &[0x55, 0xab], 2).unwrap();
    assert!(engine.gains(&mixture, &wrong_data, &[0]).is_err());
    assert!(engine.replace(&mut mixture, 0, &wrong_data, 0).is_err());
    let resident = engine.predict(&[constant(0.7)], &[0x55, 0xaa], 2).unwrap();
    let mixture = engine.mixture(resident).unwrap();
    let wrong_reset = engine.predict(&[constant(0.7)], &[0x55, 0xaa], 1).unwrap();
    assert!(engine.gains(&mixture, &wrong_reset, &[0]).is_err());
    assert!(engine.predict(&[], &[1], 1).is_err());
    assert!(engine.predict(&[constant(0.5)], &[], 1).is_err());
}
