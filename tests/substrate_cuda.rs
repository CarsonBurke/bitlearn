//! Real-device parity witnesses. Run ignored tests only through exclusive mlq.
#![cfg(feature = "cuda")]
use bitlearn::substrate::{
    cuda::Engine, probability, sample_genome, score_reference, transition_reference, Gate, Genome,
    Layout, ScoreRequest, State,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn assert_life(
    engine: &mut Engine,
    layout: &Layout,
    genomes: &[Genome],
    inputs: &[u8],
    targets: &[u8],
    request: &ScoreRequest,
) -> bitlearn::substrate::BatchScore {
    let actual = engine.score(genomes, inputs, targets, request).unwrap();
    for (i, genome) in genomes.iter().enumerate() {
        let (loss, terminal) = score_reference(layout, genome, inputs, targets, request).unwrap();
        assert!(
            (actual.loss_bits[i] - loss).abs() <= 1e-10 * loss.max(1.0),
            "{layout:?}: GPU {} versus reference {loss}",
            actual.loss_bits[i]
        );
        if request.capture_terminal {
            assert_eq!(actual.terminal.as_ref().unwrap()[i], terminal, "{layout:?}");
        } else {
            assert!(actual.terminal.is_none());
        }
    }
    actual
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn fused_lives_match_across_precision_depth_memory_and_cache_changes() {
    let mut rng = ChaCha8Rng::seed_from_u64(971);
    for (state_bits, expected_mode) in [
        (1, "shared-fused"),
        (127, "shared-fused"),
        (262_144, "global-fused"),
    ] {
        for prediction_bits in [1, 16, 31] {
            for deep in [false, true] {
                let layout = Layout {
                    gates: if deep { 67 } else { 513 },
                    state_bits,
                    prediction_bits,
                };
                let mut genomes: Vec<_> =
                    (0..3).map(|_| sample_genome(&layout, &mut rng)).collect();
                for genome in &mut genomes {
                    for (index, gate) in genome.gates.iter_mut().enumerate() {
                        if deep && index > 0 {
                            gate.sources[0] = (layout.input_count() + index - 1) as u32;
                        } else if !deep {
                            for source in &mut gate.sources {
                                *source %= layout.input_count() as u32;
                            }
                        }
                    }
                    // Keep the final gate observable, so schedule/depth mistakes
                    // affect both inherited memory and the prediction code.
                    genome.outputs[0] = (layout.wire_count() - 1) as u32;
                    genome.next_state[0] = (layout.wire_count() - 1) as u32;
                }
                let mut engine = Engine::new(&layout).unwrap();
                assert_eq!(engine.mode(), expected_mode);
                let inputs = [0xa5, 0x7e];
                let targets = [0x18, 0xc3];
                for neutral_prefix_bits in [0, 7, 16] {
                    let request = ScoreRequest {
                        neutral_prefix_bits,
                        score_start_bit: 3,
                        score_end_bit: 13,
                        capture_terminal: true,
                    };
                    let original =
                        assert_life(&mut engine, &layout, &genomes, &inputs, &targets, &request);
                    let changed_targets =
                        assert_life(&mut engine, &layout, &genomes, &inputs, &inputs, &request);
                    assert_eq!(
                        original.terminal, changed_targets.terminal,
                        "target-dependent feedback"
                    );
                    // A/B/A exercises separate target caches and a fresh birth
                    // despite the terminal state retained by the preceding call.
                    let replay =
                        assert_life(&mut engine, &layout, &genomes, &inputs, &targets, &request);
                    assert_eq!(original.loss_bits, replay.loss_bits);
                    assert_eq!(original.terminal, replay.terminal);
                    if neutral_prefix_bits == 16 {
                        let neutral = assert_life(
                            &mut engine,
                            &layout,
                            &genomes,
                            &targets,
                            &targets,
                            &request,
                        );
                        assert_eq!(original.terminal, neutral.terminal);
                        assert_eq!(original.loss_bits, neutral.loss_bits);
                    }
                    assert_life(
                        &mut engine,
                        &layout,
                        &genomes[..1],
                        &inputs,
                        &targets,
                        &ScoreRequest {
                            capture_terminal: false,
                            ..request
                        },
                    );
                }
                // Same batch length but changed birth, routes, tables, and
                // dependency levels must invalidate the packed-program cache.
                genomes[0].initial_state[0] ^= 1;
                genomes[0].initial_prediction ^= layout.prediction_mask();
                genomes[0].gates[0].table ^= 255;
                genomes[0].gates[1].sources = [layout.input_count() as u32; 3];
                genomes[0].outputs[0] = 0;
                let first = ScoreRequest {
                    neutral_prefix_bits: 0,
                    score_start_bit: 0,
                    score_end_bit: 1,
                    capture_terminal: true,
                };
                let a = assert_life(&mut engine, &layout, &genomes, &[0, 0], &[0, 0], &first);
                let b = assert_life(&mut engine, &layout, &genomes, &[255, 255], &[0, 0], &first);
                assert_eq!(
                    a.loss_bits, b.loss_bits,
                    "current reveal affected its own prediction"
                );
                for (loss, genome) in a.loss_bits.iter().zip(&genomes) {
                    let expected = -(1.0 - probability(&layout, genome.initial_prediction)).log2();
                    assert!((loss - expected).abs() <= 1e-10 * expected.max(1.0));
                }
            }
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn transition_exposes_exact_signed_feedback_and_simultaneous_commit() {
    for state_bits in [128, 262_144] {
        for prediction_bits in [1, 2, 16, 30, 31] {
            let layout = Layout {
                gates: 1,
                state_bits,
                prediction_bits,
            };
            let ports = layout.port_count();
            let mut genome = Genome {
                gates: vec![Gate {
                    sources: [0, 0, 0],
                    table: 0xaa,
                }],
                initial_state: vec![0; state_bits],
                next_state: (0..state_bits)
                    .map(|i| ((i + 1) % state_bits) as u32)
                    .collect(),
                outputs: (0..prediction_bits).collect(),
                initial_prediction: 0,
            };
            // Capture all feedback ports verbatim, including the 33rd sign bit.
            for i in 0..ports {
                genome.next_state[i] = (state_bits + i) as u32;
            }
            let mut engine = Engine::new(&layout).unwrap();
            let mut genomes = Vec::new();
            let mut states = Vec::new();
            let mut outcomes = Vec::new();
            let mut valid = Vec::new();
            for code in [0, layout.prediction_mask() / 2, layout.prediction_mask()] {
                for reveal in [0u8, 1] {
                    for outcome in [0u8, 1] {
                        genomes.push(genome.clone());
                        states.push(State {
                            bits: (0..state_bits).map(|i| (i % 2) as u8).collect(),
                            prediction: code,
                        });
                        outcomes.push(outcome);
                        valid.push(reveal);
                    }
                }
            }
            for _ in 0..3 {
                let actual = engine
                    .transition(&genomes, &states, &outcomes, &valid)
                    .unwrap();
                for i in 0..states.len() {
                    let mut reference = states[i].clone();
                    transition_reference(
                        &layout,
                        &genomes[i],
                        &mut reference,
                        outcomes[i] != 0,
                        valid[i] != 0,
                    )
                    .unwrap();
                    assert_eq!(actual[i], reference);
                    let old_code: u32 = states[i].bits[..prediction_bits as usize]
                        .iter()
                        .enumerate()
                        .map(|(bit, &value)| u32::from(value) << bit)
                        .sum();
                    assert_eq!(
                        actual[i].prediction, old_code,
                        "output observed newly committed memory"
                    );
                    let captured = &actual[i].bits[..ports];
                    assert_eq!(captured[0], 0);
                    assert_eq!(captured[1], 1);
                    assert_eq!(captured[2], valid[i]);
                    if valid[i] == 0 {
                        assert!(captured
                            .iter()
                            .enumerate()
                            .all(|(j, &bit)| bit == u8::from(j == 1)));
                    } else {
                        assert_eq!(captured[3], outcomes[i]);
                        let feedback_prediction: u32 = captured[4..4 + prediction_bits as usize]
                            .iter()
                            .enumerate()
                            .map(|(bit, &value)| u32::from(value) << bit)
                            .sum();
                        assert_eq!(feedback_prediction, states[i].prediction);
                        let residual = i64::from(outcomes[i]) * (1i64 << (prediction_bits + 1))
                            - (2 * i64::from(states[i].prediction) + 1);
                        let encoded: u64 = captured[4 + prediction_bits as usize..]
                            .iter()
                            .enumerate()
                            .map(|(bit, &value)| u64::from(value) << bit)
                            .sum();
                        assert_eq!(
                            encoded,
                            residual as u64 & ((1u64 << (prediction_bits + 2)) - 1)
                        );
                    }
                }
                states = actual;
            }
        }
    }
}

#[test]
#[ignore = "requires a real CUDA device; run through mlq"]
fn every_truth_table_and_source_combination_is_bit_exact() {
    let layout = Layout {
        gates: 1,
        state_bits: 3,
        prediction_bits: 1,
    };
    let genomes: Vec<_> = (0..=255)
        .map(|table| Genome {
            gates: vec![Gate {
                sources: [0, 1, 2],
                table,
            }],
            initial_state: vec![0; 3],
            next_state: vec![0, 1, 2],
            outputs: vec![layout.input_count() as u32],
            initial_prediction: 0,
        })
        .collect();
    let mut engine = Engine::new(&layout).unwrap();
    for index in 0..8 {
        let state = State {
            bits: (0..3).map(|bit| ((index >> bit) & 1) as u8).collect(),
            prediction: 0,
        };
        let states = vec![state; 256];
        let actual = engine
            .transition(&genomes, &states, &[0; 256], &[0; 256])
            .unwrap();
        for (table, result) in actual.iter().enumerate() {
            assert_eq!(result.prediction, ((table >> index) & 1) as u32);
            assert_eq!(result.bits, states[table].bits);
        }
    }
}
