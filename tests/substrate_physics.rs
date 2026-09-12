use bitlearn::substrate::{
    advance_reference, block_update,
    diagnostics::{advance_boolean, proof_report},
    score_reference, Boundary, ScoreRequest, Shape, BBM,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[test]
fn every_partition_is_disjoint_and_covers_rectangular_torus() {
    for dims in [vec![6, 4], vec![6, 4, 2], vec![6, 4, 2, 8]] {
        let shape = Shape { dims };
        shape.validate().unwrap();
        for phase in shape.schedule() {
            let mut visits = vec![0; shape.volume()];
            for block in 0..shape.volume() / 4 {
                for site in shape.corners(block, phase) {
                    visits[site] += 1;
                }
            }
            assert!(visits.iter().all(|&v| v == 1), "{shape:?} {phase:?}");
        }
    }
}

#[test]
fn boolean_correspondence_and_higher_dimensional_embedding_hold() {
    proof_report().unwrap();
    for (word, &output) in BBM.iter().enumerate() {
        assert_eq!(BBM[output as usize] as usize, word);
        assert_eq!(word.count_ones(), output.count_ones());
    }
}

#[test]
fn singleton_routes_through_every_coordinate_axis() {
    let shape = Shape::uniform(4, 8).unwrap();
    let mut state = vec![0u8; shape.volume()];
    state[0] = 1;
    advance_boolean(&shape, &mut state, 0, 12).unwrap();
    let expected = 6 * (1 + 8 + 64 + 512);
    assert_eq!(state.iter().position(|&v| v == 1), Some(expected));
    assert_eq!(state.iter().map(|&v| v as usize).sum::<usize>(), 1);
}

#[test]
fn continuous_rule_stays_in_cube_and_respects_local_lipschitz_bound() {
    let mut rng = ChaCha8Rng::seed_from_u64(3);
    for _ in 0..10_000 {
        let input: [f32; 4] = std::array::from_fn(|_| rng.gen());
        let perturbed = input.map(|x| if x <= 0.5 { x + 0.0001 } else { x - 0.0001 });
        let actual = block_update(input);
        let changed = block_update(perturbed);
        for (a, b) in actual.into_iter().zip(changed) {
            assert!((0.0..=1.0).contains(&a));
            assert!((a - b).abs() <= 0.0004 + 4.0 * f32::EPSILON);
        }
    }
    let soft = block_update([0.23, 0.37, 0.61, 0.84]);
    assert!(soft.iter().all(|v| *v > 0.0 && *v < 1.0));
}

#[test]
fn soft_collisions_conserve_mass_without_destroying_graded_memory() {
    let mut rng = ChaCha8Rng::seed_from_u64(0x4d415353);
    for _ in 0..1024 {
        let input: [f32; 4] = std::array::from_fn(|_| rng.gen());
        let before: f64 = input.iter().map(|&v| v as f64).sum();
        let after: f64 = block_update(input).iter().map(|&v| v as f64).sum();
        assert!((before - after).abs() <= 4.0 * f32::EPSILON as f64);
    }

    // Independent analog values shielded by Boolean cells are stationary.
    // This is a capability fixture, never an evolutionary initializer.
    let shape = Shape::uniform(3, 4).unwrap();
    let strides = shape.strides();
    let initial: Vec<f32> = (0..shape.volume())
        .map(|i| {
            if strides.iter().all(|&s| (i / s) % 4 % 2 == 0) {
                rng.gen_range(0.1..0.9)
            } else {
                1.0
            }
        })
        .collect();
    let mut state = initial.clone();
    advance_reference(&shape, &mut state, 0, 48).unwrap();
    for (before, after) in initial.iter().zip(state) {
        assert!((before - after).abs() <= 2.0 * f32::EPSILON);
    }
}

#[test]
fn automatic_boundary_allows_the_previous_bit_to_affect_prediction() {
    let shape = Shape::uniform(4, 8).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(0x504f5254);
    let state: Vec<f32> = (0..shape.volume()).map(|_| rng.gen()).collect();
    let request = ScoreRequest {
        boundary: Boundary::for_shape(&shape, 0),
        neutral_prefix_bits: 0,
        score_start_bit: 1,
        score_end_bit: 2,
        capture_terminal: false,
    };
    let a = score_reference(&shape, &state, &[0], &[0], &request).unwrap();
    let b = score_reference(&shape, &state, &[128], &[0], &request).unwrap();
    assert_ne!(
        a.0, b.0,
        "the previous revealed bit cannot reach prediction"
    );
    let old_boundary = ScoreRequest {
        boundary: Boundary::for_shape(&shape, 2),
        ..request
    };
    let a = score_reference(&shape, &state, &[0], &[0], &old_boundary).unwrap();
    let b = score_reference(&shape, &state, &[128], &[0], &old_boundary).unwrap();
    assert_eq!(
        a.0, b.0,
        "the explicit slow boundary has a two-phase light cone"
    );
}

#[test]
fn phase_cursor_preserves_partition_schedule_across_resume() {
    let shape = Shape::uniform(3, 4).unwrap();
    let initial: Vec<f32> = (0..shape.volume())
        .map(|i| ((i * 31 % 97) as f32 + 0.5) / 98.0)
        .collect();
    let mut whole = initial.clone();
    let mut split = initial;
    advance_reference(&shape, &mut whole, 7, 29).unwrap();
    advance_reference(&shape, &mut split, 7, 11).unwrap();
    advance_reference(&shape, &mut split, 18, 18).unwrap();
    assert_eq!(whole, split);
}

#[test]
fn prediction_is_before_reveal_and_targets_cannot_change_state() {
    let shape = Shape::uniform(2, 4).unwrap();
    let state: Vec<f32> = (0..shape.volume())
        .map(|i| (i as f32 + 1.0) / 18.0)
        .collect();
    let request = ScoreRequest {
        boundary: Boundary::for_shape(&shape, 2),
        neutral_prefix_bits: 0,
        score_start_bit: 0,
        score_end_bit: 1,
        capture_terminal: true,
    };
    let a = score_reference(&shape, &state, &[0, 0], &[0, 0], &request).unwrap();
    let b = score_reference(&shape, &state, &[255, 255], &[0, 0], &request).unwrap();
    assert_eq!(a.0, b.0, "unrevealed input influenced its prediction");
    assert_ne!(a.1, b.1, "revealed input had no effect on the world");
    let alternate_targets =
        score_reference(&shape, &state, &[0, 0], &[255, 255], &request).unwrap();
    assert_eq!(
        a.1, alternate_targets.1,
        "targets leaked into state updates"
    );
    let neutral = ScoreRequest {
        neutral_prefix_bits: 16,
        ..request
    };
    let a = score_reference(&shape, &state, &[0, 0], &[0, 0], &neutral).unwrap();
    let b = score_reference(&shape, &state, &[255, 255], &[0, 0], &neutral).unwrap();
    assert_eq!(a, b, "neutral intervention still depended on source bits");
}

#[test]
fn malformed_shapes_states_and_scored_intervals_are_rejected() {
    assert!(Shape {
        dims: vec![usize::MAX, 4]
    }
    .validate()
    .is_err());
    assert!(Shape::uniform(4, 3).is_err());
    let shape = Shape::uniform(2, 2).unwrap();
    assert!(advance_reference(&shape, &mut [0.0, f32::NAN, 0.0, 0.0], 0, 1).is_err());
    let request = ScoreRequest {
        boundary: Boundary::for_shape(&shape, 1),
        neutral_prefix_bits: 0,
        score_start_bit: 8,
        score_end_bit: 9,
        capture_terminal: false,
    };
    assert!(score_reference(&shape, &[0.5; 4], &[0], &[0], &request).is_err());
}
