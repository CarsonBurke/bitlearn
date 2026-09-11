//! Real-device correctness fixtures only; not evidence of ecological learning.
//! Run ignored fixtures through mlq. CUDA initialization failures are fatal.
#![cfg(feature = "cuda")]

use bitlearn::emergence::collective_cuda::Engine;
use bitlearn::emergence::collective_genome::{ByteLogit, Member, BYTE_VALUES, LOOKAHEAD_BYTES};
use bitlearn::emergence::collective_life::{
    LifeGenome, LifeHead, LifeNode, LifeSource, Sensor, CONTROL_COUNT, MAX_LIFE_NODES,
};
use bitlearn::emergence::graph::{Graph, Node, Source};

fn near(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        actual.is_finite() && expected.is_finite() && (actual - expected).abs() <= tolerance,
        "actual={actual:.17}, expected={expected:.17}, tolerance={tolerance}"
    );
}

fn member(nodes: usize) -> Member {
    Member {
        graph: Graph {
            nodes: (0..nodes)
                .map(|i| Node {
                    id: 7 + 11 * i as u64,
                    sources: [
                        if i == 0 {
                            Source::PreviousInput
                        } else {
                            Source::Node(7 + 11 * (i - 1) as u64)
                        },
                        Source::Half,
                    ],
                    q: [0.0, 0.0, 1.0, 1.0],
                    lambda: 1.0,
                    initial: 0.5,
                })
                .collect(),
            output: 7,
            next_id: 7 + 11 * nodes as u64,
        },
        authority: 7,
        logits: (0..LOOKAHEAD_BYTES * BYTE_VALUES)
            .map(|i| ByteLogit {
                source: 7,
                weight: if i % BYTE_VALUES == 255 { 2.0 } else { 0.0 },
                bias: (i / BYTE_VALUES) as f32 * 0.125,
            })
            .collect(),
    }
}

fn constant(probability_255: f32, authority: f32) -> Member {
    let mut m = member(1);
    m.graph.nodes[0].sources = [Source::Half; 2];
    m.graph.nodes[0].q = [authority; 4];
    m.graph.nodes[0].initial = authority;
    for (i, head) in m.logits.iter_mut().enumerate() {
        head.weight = 0.0;
        head.bias = match i % BYTE_VALUES {
            255 => probability_255.ln(),
            0 => (1.0 - probability_255).ln(),
            _ => -80.0,
        };
    }
    m
}

fn controller(nodes: usize) -> LifeGenome {
    let observations = [
        Sensor::Energy,
        Sensor::Age,
        Sensor::SinceBirth,
        Sensor::Income,
        Sensor::Cost,
        Sensor::Population,
        Sensor::Births,
        Sensor::Activity,
    ];
    LifeGenome {
        nodes: (0..nodes)
            .map(|i| LifeNode {
                id: 3 + 7 * i as u64,
                sources: [
                    match i % 4 {
                        0 => LifeSource::Sensor(observations[(i / 4) % observations.len()]),
                        1 => LifeSource::Node(3 + 7 * (i - 1) as u64),
                        2 => LifeSource::Predictor(7),
                        _ => LifeSource::Node(1), // allocated, now deleted
                    },
                    if i % 3 == 0 {
                        LifeSource::Predictor(8)
                    } else {
                        LifeSource::One
                    },
                ],
                q: [0.125, 0.25, 0.5, 0.875],
                lambda: if i % 2 == 0 { 0.75 } else { 1.0 },
                initial: i as f32 / nodes as f32,
            })
            .collect(),
        next_id: 3 + 7 * nodes as u64,
        heads: (0..CONTROL_COUNT)
            .map(|i| LifeHead {
                source: match i {
                    0 => LifeSource::Node(3),
                    1 => LifeSource::Predictor(7),
                    2 => LifeSource::Predictor(8), // deleted predictor ID
                    3 => LifeSource::Zero,
                    4 => LifeSource::Half,
                    5 => LifeSource::One,
                    6 => LifeSource::Sensor(Sensor::Energy),
                    7 => LifeSource::Sensor(Sensor::Activity),
                    _ => LifeSource::Node(3 + 7 * (nodes - 1) as u64),
                },
                weight: i as f32 * 0.25 - 0.5,
                bias: i as f32 * 0.125 - 0.375,
            })
            .collect(),
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn terminal_capture_finishes_short_and_multibyte_tails_without_forecast_leakage() {
    let mut engine = Engine::new().unwrap();
    let members = [member(1), member(37)];
    let borrowed: Vec<_> = members.iter().collect();
    let inputs: &[&[u8]] = &[
        b"\0",
        b"abc",
        b"abcd",
        b"abcde",
        "Aé𐍈€z".as_bytes(),
        b"abcdef\xf0\x90",
        b"\xc0\x80\xed\xa0\x80\xfftail",
    ];
    for &bytes in inputs {
        let (captured, terminal) = engine.predict_terminal(&borrowed, true, bytes).unwrap();
        let diagnostic = engine
            .predict_members(&members, true, bytes, bytes.len())
            .unwrap();
        let actual = engine.download_predictions(&captured).unwrap();
        assert_eq!(actual, engine.download_predictions(&diagnostic).unwrap());
        let authorities = engine.download_authorities(&captured).unwrap();
        assert_eq!(
            authorities,
            engine.download_authorities(&diagnostic).unwrap()
        );
        let final_states = engine.download_terminal(&terminal).unwrap();
        for (row, m) in members.iter().enumerate() {
            let (reference, state) = m.reference_inputs_with_terminal(bytes, 0, true).unwrap();
            assert_eq!(final_states[row], state);
            assert_eq!(
                &authorities[row * bytes.len()..(row + 1) * bytes.len()],
                reference.authorities
            );
            for (got, expected) in actual
                [row * bytes.len() * BYTE_VALUES..(row + 1) * bytes.len() * BYTE_VALUES]
                .iter()
                .zip(reference.probabilities)
            {
                near(*got as f64, expected as f64, 1e-8);
            }
        }
    }
    let bytes = "Aé𐍈€ztruncated-tail".as_bytes();
    let owned = engine.predict_members(&members, true, bytes, 7).unwrap();
    let borrowed_predictions = engine.predict_borrowed(&borrowed, true, bytes, 7).unwrap();
    assert_eq!(
        engine.download_predictions(&owned).unwrap(),
        engine.download_predictions(&borrowed_predictions).unwrap()
    );
    assert_eq!(
        engine.download_authorities(&owned).unwrap(),
        engine.download_authorities(&borrowed_predictions).unwrap()
    );
    // A changed final input bit must reach lifecycle state, but cannot rewrite
    // a categorical commitment or its authority, even in a one-byte life.
    for bytes in [b"\0".as_slice(), b"a\0", b"abc\0", b"abcdef\0"] {
        let mut changed = bytes.to_vec();
        *changed.last_mut().unwrap() = 1;
        let (before, before_terminal) = engine.predict_terminal(&borrowed, true, bytes).unwrap();
        let (after, after_terminal) = engine.predict_terminal(&borrowed, true, &changed).unwrap();
        assert_eq!(
            engine.download_predictions(&before).unwrap(),
            engine.download_predictions(&after).unwrap()
        );
        assert_eq!(
            engine.download_authorities(&before).unwrap(),
            engine.download_authorities(&after).unwrap()
        );
        assert_eq!(
            engine.download_terminal(&before_terminal).unwrap()[0],
            [0.0]
        );
        assert_eq!(engine.download_terminal(&after_terminal).unwrap()[0], [1.0]);
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn lifecycle_cuda_matches_synchronous_cpu_ticks_with_sparse_ids_and_awake_mapping() {
    let mut engine = Engine::new().unwrap();
    let mut high = member(37);
    high.graph.nodes[0].sources = [Source::One; 2];
    let low = member(1);
    let (_, terminal) = engine
        .predict_terminal(&[&high, &low], true, b"tail\0")
        .unwrap();
    let predictor_states = engine.download_terminal(&terminal).unwrap();
    let lifes = [controller(MAX_LIFE_NODES), controller(1), controller(7)];
    let refs: Vec<_> = lifes.iter().collect();
    let sensors = [[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 1.0], [0.9; 8], [0.0; 8]];
    let mapping = [Some(1), None, Some(0)];
    let mut states: Vec<_> = lifes.iter().map(LifeGenome::initial_state).collect();
    for _ in 0..3 {
        let state_refs: Vec<_> = states.iter().map(Vec::as_slice).collect();
        let outputs = engine
            .life_actions(&refs, &state_refs, &sensors, Some(&terminal), &mapping)
            .unwrap();
        for row in 0..lifes.len() {
            let body = mapping[row]
                .map(|r| if r == 0 { &high } else { &low })
                .unwrap_or(&low);
            let terminal_state = mapping[row].map(|r| predictor_states[r].as_slice());
            let reference = lifes[row]
                .reference_tick(&states[row], &sensors[row], body, terminal_state)
                .unwrap();
            assert_eq!(outputs[row].state, reference.state);
            for (actual, expected) in outputs[row]
                .actions
                .values()
                .into_iter()
                .zip(reference.actions.values())
            {
                near(actual, expected, 2e-13);
            }
        }
        states = outputs.into_iter().map(|output| output.state).collect();
    }
    let state_refs: Vec<_> = states.iter().map(Vec::as_slice).collect();
    let dormant = engine
        .life_actions(&refs, &state_refs, &sensors, None, &[None; 3])
        .unwrap();
    for row in 0..lifes.len() {
        let reference = lifes[row]
            .reference_tick(&states[row], &sensors[row], &low, None)
            .unwrap();
        assert_eq!(dormant[row].state, reference.state);
        for (actual, expected) in dormant[row]
            .actions
            .values()
            .into_iter()
            .zip(reference.actions.values())
        {
            near(actual, expected, 2e-13);
        }
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn lifecycle_extreme_decoding_and_invalid_shapes_are_not_silently_accepted() {
    let mut engine = Engine::new().unwrap();
    let body = member(1);
    let (_, terminal) = engine.predict_terminal(&[&body], false, b"x").unwrap();
    let mut life = controller(1);
    for head in &mut life.heads {
        head.weight = f32::MAX;
        head.bias = -f32::MAX;
    }
    life.heads[6].bias = f32::MAX;
    life.heads[6].source = LifeSource::One;
    let initial_state = life.initial_state();
    let state = [initial_state.as_slice()];
    let sensors = [[1.0; 8]];
    let actual = engine
        .life_actions(&[&life], &state, &sensors, Some(&terminal), &[Some(0)])
        .unwrap();
    let predictor = engine.download_terminal(&terminal).unwrap();
    let expected = life
        .reference_tick(state[0], &sensors[0], &body, Some(&predictor[0]))
        .unwrap();
    for (actual, expected) in actual[0]
        .actions
        .values()
        .into_iter()
        .zip(expected.actions.values())
    {
        near(actual, expected, 2e-13 * expected.abs().max(1.0));
    }
    assert!(engine
        .life_actions(&[&life], &[], &sensors, None, &[None])
        .is_err());
    assert!(engine
        .life_actions(&[&life], &[&[]], &sensors, None, &[None])
        .is_err());
    assert!(engine
        .life_actions(&[&life], &[&[f32::NAN]], &sensors, None, &[None])
        .is_err());
    assert!(engine
        .life_actions(&[&life], &state, &[[f32::INFINITY; 8]], None, &[None])
        .is_err());
    assert!(engine
        .life_actions(&[&life], &state, &[[1.1; 8]], None, &[None])
        .is_err());
    assert!(engine
        .life_actions(&[&life], &state, &sensors, None, &[Some(0)])
        .is_err());
    assert!(engine
        .life_actions(&[&life], &state, &sensors, Some(&terminal), &[Some(1)])
        .is_err());
    life.heads[0].source = LifeSource::Predictor(body.graph.next_id);
    assert!(engine
        .life_actions(&[&life], &state, &sensors, Some(&terminal), &[Some(0)])
        .is_err());
    life.heads[0].source = LifeSource::Node(life.next_id);
    assert!(engine
        .life_actions(&[&life], &state, &sensors, None, &[None])
        .is_err());
    life.heads[0].source = LifeSource::Half;
    life.nodes[0].q[0] = f32::NAN;
    assert!(engine
        .life_actions(&[&life], &state, &sensors, None, &[None])
        .is_err());
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn rounded_recurrent_state_survives_the_next_tick_and_checkpoint() {
    use bitlearn::emergence::collective_ecology::{Ecology, EcologyConfig};
    use bitlearn::emergence::collective_life::EcologicalGenome;

    let mut engine = Engine::new().unwrap();
    let mut body = member(3);
    for (node, initial) in body.graph.nodes.iter_mut().zip([0.0032, 0.3408]) {
        node.initial = initial;
        node.lambda = 0.0;
    }
    body.graph.nodes[2].sources = [Source::Node(7), Source::Node(18)];
    body.graph.nodes[2].q = [1.0; 4];
    let (_, terminal) = engine.predict_terminal(&[&body], false, b"x").unwrap();
    let terminal_state = engine.download_terminal(&terminal).unwrap();
    assert_eq!(terminal_state[0][2].to_bits(), 1.0f32.to_bits() + 1);
    assert_eq!(
        terminal_state[0],
        body.reference_inputs_with_terminal(b"x", 0, false)
            .unwrap()
            .1
    );
    let mut life = controller(1);
    life.nodes[0].sources = [
        LifeSource::Sensor(Sensor::Energy),
        LifeSource::Sensor(Sensor::Age),
    ];
    life.nodes[0].q = [1.0; 4];
    life.nodes[0].lambda = 1.0;
    life.heads[0].source = LifeSource::Predictor(29);
    let sensors = [0.0032, 0.3408, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let initial = life.initial_state();
    let first = engine
        .life_actions(&[&life], &[&initial], &[sensors], None, &[None])
        .unwrap();
    // This is the real unfused interpolation result, not an injected bad state.
    assert_eq!(first[0].state[0].to_bits(), 1.0f32.to_bits() + 1);
    let reference = life
        .reference_tick(&initial, &sensors, &body, None)
        .unwrap();
    assert_eq!(first[0].state, reference.state);
    let second = engine
        .life_actions(&[&life], &[&first[0].state], &[sensors], None, &[None])
        .unwrap();
    assert_eq!(
        second[0].state,
        life.reference_tick(&first[0].state, &sensors, &body, None)
            .unwrap()
            .state
    );
    let awake = engine
        .life_actions(
            &[&life],
            &[&initial],
            &[sensors],
            Some(&terminal),
            &[Some(0)],
        )
        .unwrap();
    let reference = life
        .reference_tick(&initial, &sensors, &body, Some(&terminal_state[0]))
        .unwrap();
    assert_eq!(awake[0].state, reference.state);
    for (actual, expected) in awake[0]
        .actions
        .values()
        .into_iter()
        .zip(reference.actions.values())
    {
        near(actual, expected, 2e-13);
    }

    let cfg = EcologyConfig {
        max_population: 1,
        max_body_nodes: 3,
        memory_bytes: 65_536,
        window_bytes: 1,
        resource_supply: 0.0,
        initial_reserve: 8.0,
    };
    let mut ecology = Ecology::new(
        vec![EcologicalGenome {
            predictor: body,
            life,
        }],
        &cfg,
    )
    .unwrap();
    ecology.organisms[0]
        .controller_state
        .clone_from(&second[0].state);
    ecology.validate(&cfg).unwrap();
    let restored: Ecology = serde_json::from_slice(&serde_json::to_vec(&ecology).unwrap()).unwrap();
    restored.validate(&cfg).unwrap();
    assert_eq!(restored.organisms[0].controller_state, second[0].state);
}

fn credits(
    engine: &mut Engine,
    members: &[Member],
    bytes: &[u8],
    evolved: bool,
) -> (Vec<f64>, f64) {
    let predictions = engine
        .predict_members(members, evolved, bytes, bytes.len())
        .unwrap();
    let traces = engine.download_predictions(&predictions).unwrap();
    let authorities = engine.download_authorities(&predictions).unwrap();
    let mixture = engine.mixture(predictions).unwrap();
    let actual = engine.compression_credits(&mixture).unwrap();
    let loss = engine.loss(&mixture).unwrap();
    let mut reference = vec![0.0; members.len()];
    for (byte, &target) in bytes.iter().enumerate() {
        let total: f64 = (0..members.len())
            .map(|row| authorities[row * bytes.len() + byte] as f64)
            .sum();
        if total == 0.0 {
            continue;
        }
        let p: f64 = (0..members.len())
            .map(|row| {
                let sample = row * bytes.len() + byte;
                authorities[sample] as f64 * traces[sample * BYTE_VALUES + target as usize] as f64
            })
            .sum::<f64>()
            / total;
        let delta = p - 1.0 / 256.0;
        let slope = if delta == 0.0 {
            256.0 / std::f64::consts::LN_2
        } else {
            (p * 256.0).ln() / std::f64::consts::LN_2 / delta
        };
        for (row, credit) in reference.iter_mut().enumerate() {
            let sample = row * bytes.len() + byte;
            *credit += authorities[sample] as f64 / total
                * (traces[sample * BYTE_VALUES + target as usize] as f64 - 1.0 / 256.0)
                * slope
                / bytes.len() as f64;
        }
    }
    for (&actual, &expected) in actual.iter().zip(&reference) {
        near(actual, expected, 2e-11);
    }
    near(actual.iter().sum(), 8.0 - loss, 3e-12);
    (actual, loss)
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn credits_split_duplicates_preserve_negative_contributions_and_ignore_abstention() {
    let mut engine = Engine::new().unwrap();
    // Crosses both the 1024-byte partial boundary and a non-full reduction tile.
    let bytes = vec![255; 2057];
    let useful = constant(0.75, 0.5);
    let (single, _) = credits(&mut engine, std::slice::from_ref(&useful), &bytes, true);
    let (duplicates, _) = credits(&mut engine, &[useful.clone(), useful.clone()], &bytes, true);
    assert_eq!(duplicates[0], duplicates[1]);
    near(duplicates[0] * 2.0, single[0], 1e-13);
    let (mixed, _) = credits(
        &mut engine,
        &[useful.clone(), constant(1e-12, 0.5)],
        &bytes,
        true,
    );
    assert!(mixed[0] > 0.0 && mixed[1] < 0.0);
    let (abstained, _) = credits(&mut engine, &[useful, constant(1e-12, 0.0)], &bytes, true);
    near(abstained[0], single[0], 0.0);
    assert_eq!(abstained[1], 0.0);
    let (all_abstain, loss) = credits(
        &mut engine,
        &[constant(0.9, 0.0), constant(0.1, 0.0)],
        &bytes,
        true,
    );
    assert_eq!(all_abstain, [0.0, 0.0]);
    assert_eq!(loss, 8.0);
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn complementary_specialists_receive_positive_full_context_credit() {
    let mut engine = Engine::new().unwrap();
    let bytes: Vec<_> = (0..2048)
        .map(|i| if i % 2 == 0 { 0 } else { 255 })
        .collect();
    let members = [constant(0.999, 0.25), constant(0.001, 0.25)];
    let (scores, mixture_loss) = credits(&mut engine, &members, &bytes, false);
    for member in &members {
        let (_, individual_loss) =
            credits(&mut engine, std::slice::from_ref(member), &bytes, false);
        assert!(individual_loss > mixture_loss + 2.0);
    }
    assert!(scores.iter().all(|&credit| credit > 3.0));
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn credit_uniform_limit_and_extreme_probabilities_remain_finite_and_accounted() {
    let mut engine = Engine::new().unwrap();
    let bytes = vec![255; 1027];
    let mut uniform = constant(0.5, 0.5);
    for head in &mut uniform.logits {
        head.bias = 0.0;
    }
    let (zero, loss) = credits(&mut engine, std::slice::from_ref(&uniform), &bytes, true);
    assert_eq!(zero, [0.0]);
    assert_eq!(loss, 8.0);
    for bias in [-1e-5, 1e-5, -f32::MAX, f32::MAX] {
        let mut changed = uniform.clone();
        for head in 0..LOOKAHEAD_BYTES {
            changed.logits[head * BYTE_VALUES + 255].bias = bias;
        }
        let (score, _) = credits(&mut engine, &[changed, uniform.clone()], &bytes, true);
        assert_eq!(score[1], 0.0);
        assert_eq!(score[0].is_sign_positive(), bias.is_sign_positive());
    }
}
