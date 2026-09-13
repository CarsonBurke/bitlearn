//! Real-device tests: execute only through exclusive mlq; failures never skip.
#![cfg(feature = "cuda")]
use bitlearn::substrate::{
    advance_reference, collide, conserved, cuda::Engine, score_reference, Boundary, ScoreRequest,
    Shape,
};

fn states(shape: &Shape, count: usize) -> Vec<Vec<u64>> {
    (0..count)
        .map(|world| {
            let mut seed = world as u64 + 1;
            (0..shape.volume())
                .map(|_| {
                    let mut mask = 0;
                    for channel in 0..shape.channel_count() {
                        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
                        let mut value = seed;
                        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
                        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
                        if (value ^ (value >> 31)) & 7 == 0 {
                            mask |= 1 << channel;
                        }
                    }
                    mask
                })
                .collect()
        })
        .collect()
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn every_planar_collision_mask_matches_reference_after_streaming() {
    for dims in [vec![5, 3], vec![5, 3, 2], vec![3, 4, 5, 2]] {
        let shape = Shape { dims };
        let velocities = shape.velocities();
        let strides = shape.strides();
        let mut initial = Vec::new();
        let mut expected = Vec::new();
        for base in (1..shape.channel_count()).step_by(8) {
            // Enumerate every planar occupancy, including rest-particle blockers.
            for local in 0..512u64 {
                let mask = ((local >> 1) << base) | (local & 1);
                let mut world = vec![0; shape.volume()];
                for (channel, velocity) in velocities.iter().enumerate() {
                    if mask & (1 << channel) != 0 {
                        let source = velocity
                            .iter()
                            .enumerate()
                            .map(|(axis, &v)| {
                                (-(v as i64)).rem_euclid(shape.dims[axis] as i64) as usize
                                    * strides[axis]
                            })
                            .sum::<usize>();
                        world[source] |= 1 << channel;
                    }
                }
                let mut terminal = vec![0; shape.volume()];
                terminal[0] = collide(mask);
                initial.push(world);
                expected.push(terminal);
            }
        }
        let actual = Engine::new(&shape).unwrap().advance(&initial, 1).unwrap();
        assert_eq!(actual, expected, "shape={shape:?}");
        for (before, after) in initial.iter().zip(&actual) {
            assert_eq!(
                conserved(&shape, before).unwrap(),
                conserved(&shape, after).unwrap()
            );
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn shared_and_global_trajectories_preserve_mass_momentum_and_reuse_buffers() {
    for dims in [
        vec![16, 16],
        vec![5, 4],
        vec![5, 3, 2],
        vec![3, 4, 5, 2],
        vec![8, 8, 8, 8],
        vec![257, 129],
        vec![33, 33, 33],
        vec![13, 13, 13, 13],
    ] {
        let shape = Shape { dims };
        let mut engine = Engine::new(&shape).unwrap();
        if shape.volume() > 20_000 {
            assert_eq!(engine.execution_mode(), "global-tiled");
        } else if shape.volume() <= 256 {
            assert_eq!(engine.execution_mode(), "shared-fused");
        }
        for (count, steps) in [(3, 13), (1, 4), (4, 1)] {
            let initial = states(&shape, count);
            assert_eq!(engine.advance(&initial, 0).unwrap(), initial);
            let actual = engine.advance(&initial, steps).unwrap();
            for (mut expected, actual) in initial.into_iter().zip(actual) {
                let invariants = conserved(&shape, &expected).unwrap();
                advance_reference(&shape, &mut expected, steps).unwrap();
                assert_eq!(actual, expected, "shape={shape:?}, count={count}");
                assert!(actual.iter().all(|mask| mask & !shape.valid_mask() == 0));
                assert_eq!(
                    conserved(&shape, &actual).unwrap(),
                    invariants,
                    "shape={shape:?}"
                );
            }
        }
        // A fully occupied gas is stationary: all extra particles block every
        // collision, and streaming must preserve even the highest channel.
        let saturated = vec![vec![shape.valid_mask(); shape.volume()]];
        assert_eq!(engine.advance(&saturated, 2).unwrap(), saturated);
        let invalid = vec![vec![1 << shape.channel_count(); shape.volume()]];
        assert!(engine.advance(&invalid, 1).is_err());
        assert!(engine.advance(&[vec![0; shape.volume() - 1]], 1).is_err());
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn shared_and_global_prediction_match_independent_targets_and_neutral_interventions() {
    for dims in [
        vec![5, 3],
        vec![3, 4, 5],
        vec![3, 4, 5, 2],
        vec![8, 8, 8, 8],
        vec![257, 129],
        vec![33, 33, 33],
        vec![13, 13, 13, 13],
    ] {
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
            let changed_targets = engine.score(&initial, &inputs, &inputs, &request).unwrap();
            assert_eq!(
                actual.terminal, changed_targets.terminal,
                "targets changed physics"
            );
            if neutral_prefix_bits == 16 {
                let changed_inputs = engine
                    .score(&initial, &targets, &targets, &request)
                    .unwrap();
                assert_eq!(
                    actual.terminal, changed_inputs.terminal,
                    "neutral input leaked"
                );
                assert_eq!(actual.loss_bits, changed_inputs.loss_bits);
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
