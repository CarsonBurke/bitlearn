//! Real-device tests: execute only through exclusive mlq; failures never skip.
#![cfg(feature = "cuda")]
use bitlearn::substrate::{
    advance_reference, cuda::Engine, score_reference, Boundary, ScoreRequest, Shape, BBM,
};

fn states(shape: &Shape, count: usize) -> Vec<Vec<f32>> {
    (0..count)
        .map(|world| {
            (0..shape.volume())
                .map(|i| (((i * 53 + world * 29) % 251) as f32 + 0.25) / 252.0)
                .collect()
        })
        .collect()
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn boolean_block_shortcut_preserves_every_collision_and_route() {
    let shape = Shape::uniform(2, 2).unwrap();
    let initial: Vec<Vec<f32>> = (0..16)
        .map(|word| (0..4).map(|bit| ((word >> bit) & 1) as f32).collect())
        .collect();
    let actual = Engine::new(&shape)
        .unwrap()
        .advance(&initial, 0, 1)
        .unwrap();
    for (state, output) in actual.iter().zip(BBM) {
        let expected: Vec<f32> = (0..4).map(|bit| ((output >> bit) & 1) as f32).collect();
        assert_eq!(*state, expected);
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn shared_and_global_trajectories_preserve_reference_phases_and_buffer_reuse() {
    for dims in [vec![6, 4], vec![6, 4, 2], vec![6, 4, 2, 8], vec![256, 256]] {
        let shape = Shape { dims };
        let mut engine = Engine::new(&shape).unwrap();
        if shape.volume() == 65536 {
            assert_eq!(engine.execution_mode(), "global-tiled");
        }
        for count in [3, 1, 4] {
            let initial = states(&shape, count);
            let actual = engine.advance(&initial, 7, 13).unwrap();
            for (mut expected, actual) in initial.into_iter().zip(actual) {
                advance_reference(&shape, &mut expected, 7, 13).unwrap();
                assert_eq!(actual, expected, "shape={shape:?}, count={count}");
            }
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn shared_and_global_prediction_match_independent_targets_and_neutral_interventions() {
    for dims in [vec![4, 6], vec![4, 4, 4], vec![4, 4, 4, 4], vec![256, 256]] {
        let shape = Shape { dims };
        let mut engine = Engine::new(&shape).unwrap();
        let initial = states(&shape, 2);
        let inputs = [0xa5, 0x7e];
        let targets = [0x18, 0xc3];
        for neutral_prefix_bits in [0, 7, 16] {
            let request = ScoreRequest {
                boundary: Boundary::for_shape(&shape, 3),
                neutral_prefix_bits,
                score_start_bit: 3,
                score_end_bit: 13,
                capture_terminal: true,
            };
            let actual = engine.score(&initial, &inputs, &targets, &request).unwrap();
            for (i, state) in initial.iter().enumerate() {
                let (loss, terminal) =
                    score_reference(&shape, state, &inputs, &targets, &request).unwrap();
                assert!(
                    (actual.loss_bits[i] - loss).abs() < 1e-10,
                    "{shape:?} actual={} reference={loss}",
                    actual.loss_bits[i]
                );
                assert_eq!(
                    actual.terminal.as_ref().unwrap()[i],
                    terminal,
                    "{shape:?} neutral={neutral_prefix_bits}"
                );
            }
            let without_capture = engine
                .score(
                    &initial[..1],
                    &inputs,
                    &targets,
                    &ScoreRequest {
                        capture_terminal: false,
                        ..request
                    },
                )
                .unwrap();
            assert_eq!(without_capture.loss_bits, actual.loss_bits[..1]);
            assert!(without_capture.terminal.is_none());
        }
        let first = ScoreRequest {
            boundary: Boundary::for_shape(&shape, 1),
            neutral_prefix_bits: 0,
            score_start_bit: 0,
            score_end_bit: 1,
            capture_terminal: false,
        };
        let a = engine.score(&initial, &[0, 0], &[0, 0], &first).unwrap();
        let b = engine
            .score(&initial, &[255, 255], &[0, 0], &first)
            .unwrap();
        assert_eq!(
            a.loss_bits, b.loss_bits,
            "current input leaked into its own prediction"
        );
    }
}
