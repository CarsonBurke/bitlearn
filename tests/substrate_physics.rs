use bitlearn::substrate::{
    advance_reference, collide, conserved, sample_state, score_reference, validate_state, Boundary,
    ScoreRequest, Shape,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

#[test]
fn every_two_dimensional_collision_is_reversible_and_conservative() {
    let shape = Shape::uniform(2, 2).unwrap();
    for word in 0..=shape.valid_mask() {
        let next = collide(word);
        assert_eq!(collide(next), word);
        let mut a = vec![0; 4];
        a[0] = word;
        let mut b = vec![0; 4];
        b[0] = next;
        assert_eq!(
            conserved(&shape, &a).unwrap(),
            conserved(&shape, &b).unwrap()
        );
        if word & 1 != 0 {
            assert_eq!(next, word, "a rest particle must inhibit interaction");
        }
    }
}

#[test]
fn every_plane_has_the_same_reversible_two_body_reaction() {
    for d in 2..=4 {
        let shape = Shape::uniform(d, 3).unwrap();
        for plane in 0..d * (d - 1) / 2 {
            let base = 1 + 8 * plane;
            for (pair, compound) in [(3u64, 4), (12, 5), (5, 6), (10, 7)] {
                assert_eq!(collide(pair << base), 1 << (base + compound));
                assert_eq!(collide(1 << (base + compound)), pair << base);
                assert_eq!(collide((pair << base) | 1), (pair << base) | 1);
            }
        }
        let mut rng = ChaCha8Rng::seed_from_u64(d as u64);
        for _ in 0..1024 {
            let word = rng.r#gen::<u64>() & shape.valid_mask();
            assert_eq!(collide(collide(word)), word);
        }
    }
}

#[test]
fn integer_mass_momentum_and_inverse_hold_on_odd_rectangular_tori() {
    for dims in [vec![5, 4], vec![3, 4, 5], vec![3, 2, 4, 3]] {
        let shape = Shape { dims };
        let mut rng = ChaCha8Rng::seed_from_u64(7);
        let initial = sample_state(&shape, &mut rng);
        let mut state = initial.clone();
        let conserved_initial = conserved(&shape, &initial).unwrap();
        let velocities = shape.velocities();
        for _ in 0..19 {
            advance_reference(&shape, &mut state, 1).unwrap();
            assert_eq!(conserved(&shape, &state).unwrap(), conserved_initial);
        }
        for _ in 0..19 {
            let collisions: Vec<_> = state.iter().map(|&w| collide(w)).collect();
            for (site, word) in state.iter_mut().enumerate() {
                *word = 0;
                for (channel, velocity) in velocities.iter().enumerate() {
                    let mut source = site;
                    for (axis, &v) in velocity.iter().enumerate() {
                        if v != 0 {
                            source = shape.neighbor(source, axis, v > 0);
                        }
                    }
                    *word |= collisions[source] & (1 << channel);
                }
            }
        }
        assert_eq!(state, initial);
    }
}

#[test]
fn two_dimensional_dynamics_embed_exactly_in_higher_dimensions() {
    let small = Shape { dims: vec![4, 5] };
    let mut rng = ChaCha8Rng::seed_from_u64(43);
    let initial = sample_state(&small, &mut rng);
    let mut expected = initial.clone();
    advance_reference(&small, &mut expected, 17).unwrap();
    for dims in [vec![4, 5, 3], vec![4, 5, 3, 2]] {
        let shape = Shape { dims };
        let mut actual = vec![0; shape.volume()];
        actual[..initial.len()].copy_from_slice(&initial);
        advance_reference(&shape, &mut actual, 17).unwrap();
        assert_eq!(&actual[..initial.len()], expected);
        assert!(actual[initial.len()..].iter().all(|&w| w == 0));
    }
}

#[test]
fn synchronous_steps_commute_with_translation_and_chunking() {
    let shape = Shape {
        dims: vec![3, 4, 5],
    };
    let mut rng = ChaCha8Rng::seed_from_u64(11);
    let initial = sample_state(&shape, &mut rng);
    let mut whole = initial.clone();
    advance_reference(&shape, &mut whole, 29).unwrap();
    let mut split = initial.clone();
    advance_reference(&shape, &mut split, 11).unwrap();
    advance_reference(&shape, &mut split, 18).unwrap();
    assert_eq!(whole, split);
    for axis in 0..3 {
        let mut shifted: Vec<_> = (0..shape.volume())
            .map(|i| initial[shape.neighbor(i, axis, true)])
            .collect();
        advance_reference(&shape, &mut shifted, 29).unwrap();
        for i in 0..shape.volume() {
            assert_eq!(shifted[i], whole[shape.neighbor(i, axis, true)]);
        }
    }
}

#[test]
fn default_observation_receives_a_particle_after_physical_travel_time() {
    let shape = Shape::uniform(2, 16).unwrap();
    let state = vec![0; shape.volume()];
    let request = ScoreRequest {
        boundary: Boundary::for_shape(&shape, 0),
        neutral_prefix_bits: 0,
        score_start_bit: 8,
        score_end_bit: 9,
        capture_terminal: false,
    };
    let a = score_reference(&shape, &state, &[0, 0], &[0, 0], &request).unwrap();
    let b = score_reference(&shape, &state, &[128, 0], &[0, 0], &request).unwrap();
    assert_ne!(a.0, b.0);
    let earlier = ScoreRequest {
        score_start_bit: 0,
        score_end_bit: 8,
        ..request
    };
    assert_eq!(
        score_reference(&shape, &state, &[0, 0], &[0, 0], &earlier)
            .unwrap()
            .0,
        score_reference(&shape, &state, &[128, 0], &[0, 0], &earlier)
            .unwrap()
            .0
    );
}

#[test]
fn prediction_precedes_reveal_and_targets_never_change_state() {
    let shape = Shape::uniform(2, 4).unwrap();
    let mut rng = ChaCha8Rng::seed_from_u64(55);
    let state = sample_state(&shape, &mut rng);
    let request = ScoreRequest {
        boundary: Boundary::for_shape(&shape, 1),
        neutral_prefix_bits: 0,
        score_start_bit: 0,
        score_end_bit: 1,
        capture_terminal: true,
    };
    let a = score_reference(&shape, &state, &[0, 0], &[0, 0], &request).unwrap();
    let b = score_reference(&shape, &state, &[255, 255], &[0, 0], &request).unwrap();
    assert_eq!(a.0, b.0);
    assert_ne!(a.1, b.1);
    assert_eq!(
        a.1,
        score_reference(&shape, &state, &[0, 0], &[255, 255], &request)
            .unwrap()
            .1
    );
    let neutral = ScoreRequest {
        neutral_prefix_bits: 16,
        ..request
    };
    assert_eq!(
        score_reference(&shape, &state, &[0, 0], &[0, 0], &neutral).unwrap(),
        score_reference(&shape, &state, &[255, 255], &[0, 0], &neutral).unwrap()
    );
}

#[test]
fn unsupported_particle_bits_and_malformed_shapes_are_rejected() {
    assert!(Shape {
        dims: vec![usize::MAX, 4]
    }
    .validate()
    .is_err());
    assert!(Shape::uniform(4, 1).is_err());
    let shape = Shape::uniform(2, 2).unwrap();
    assert!(validate_state(&shape, &[512, 0, 0, 0]).is_err());
    assert!(validate_state(&shape, &[0; 3]).is_err());
    let request = ScoreRequest {
        boundary: Boundary::for_shape(&shape, 1),
        neutral_prefix_bits: 0,
        score_start_bit: 8,
        score_end_bit: 9,
        capture_terminal: false,
    };
    assert!(score_reference(&shape, &[0; 4], &[0], &[0], &request).is_err());
}
