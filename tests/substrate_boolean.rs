//! Constructive digital-program witnesses, not evolved learning results.
use bitlearn::substrate::{
    circuit_levels, probability, sample_genome, score_reference, transition_reference,
    validate_genome, Gate, Genome, Layout, ScoreRequest, State,
};
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn request(bits: usize) -> ScoreRequest {
    ScoreRequest {
        neutral_prefix_bits: 0,
        score_start_bit: 0,
        score_end_bit: bits,
        capture_terminal: true,
    }
}

fn constant(layout: &Layout) -> Genome {
    let zero = layout.state_bits as u32;
    Genome {
        gates: vec![
            Gate {
                sources: [zero; 3],
                table: 0
            };
            layout.gates
        ],
        initial_state: vec![0; layout.state_bits],
        next_state: (0..layout.state_bits as u32).collect(),
        outputs: vec![zero; layout.prediction_bits as usize],
        initial_prediction: 0,
    }
}

#[test]
fn arbitrary_four_input_function_has_a_three_gate_construction() {
    // Shannon decomposition: two arbitrary 3-input tables and an evolved mux.
    // Inputs are two memory bits, the revealed outcome and previous prediction.
    let layout = Layout {
        gates: 3,
        state_bits: 2,
        prediction_bits: 1,
    };
    let inputs = layout.input_count() as u32;
    let ports = layout.state_bits as u32;
    let mut genome = constant(&layout);
    genome.gates = vec![
        Gate {
            sources: [0, 1, ports + 3],
            table: 0,
        },
        Gate {
            sources: [0, 1, ports + 3],
            table: 0,
        },
        Gate {
            sources: [inputs, inputs + 1, ports + 4],
            table: 0xca,
        },
    ];
    genome.outputs[0] = inputs + 2;
    for function in 0u32..=u16::MAX as u32 {
        genome.gates[0].table = function as u8;
        genome.gates[1].table = (function >> 8) as u8;
        for argument in 0..16 {
            let mut state = State {
                bits: vec![argument & 1, (argument >> 1) & 1],
                prediction: (argument >> 3) as u32,
            };
            transition_reference(&layout, &genome, &mut state, argument & 4 != 0, true).unwrap();
            assert_eq!(state.prediction, (function >> argument) & 1);
        }
    }
}

#[test]
fn feedback_program_receives_exact_signed_error_and_its_own_prediction() {
    for precision in [1, 16, 31] {
        let layout = Layout {
            gates: 1,
            state_bits: (precision + 2) as usize,
            prediction_bits: precision,
        };
        let mut genome = constant(&layout);
        let ports = layout.state_bits as u32;
        genome.next_state = (0..precision + 2)
            .map(|bit| ports + 4 + precision + bit)
            .collect();
        genome.outputs = (0..precision).map(|bit| ports + 4 + bit).collect();
        for code in [0, layout.prediction_mask() / 2, layout.prediction_mask()] {
            for outcome in [false, true] {
                let mut state = State {
                    bits: vec![0; layout.state_bits],
                    prediction: code,
                };
                transition_reference(&layout, &genome, &mut state, outcome, true).unwrap();
                let unsigned: i64 = state
                    .bits
                    .iter()
                    .enumerate()
                    .map(|(bit, &value)| (value as i64) << bit)
                    .sum();
                let signed = if state.bits[layout.state_bits - 1] != 0 {
                    unsigned - (1i64 << layout.state_bits)
                } else {
                    unsigned
                };
                assert_eq!(
                    signed,
                    ((outcome as i64) << (precision + 1)) - (2 * code as i64 + 1)
                );
                assert_eq!(state.prediction, code);
                assert_eq!(
                    signed as f64 / (1u64 << (precision + 1)) as f64,
                    outcome as u8 as f64 - probability(&layout, code)
                );
                transition_reference(&layout, &genome, &mut state, !outcome, false).unwrap();
                assert_eq!(state.bits, vec![0; layout.state_bits]);
                assert_eq!(state.prediction, 0);
            }
        }
    }
}

#[test]
fn memory_and_prediction_read_old_state_before_simultaneous_commit() {
    let layout = Layout {
        gates: 1,
        state_bits: 3,
        prediction_bits: 3,
    };
    let mut genome = constant(&layout);
    genome.initial_state = vec![1, 0, 0];
    genome.next_state = vec![2, 0, 1];
    genome.outputs = vec![0, 1, 2];
    let mut state = genome.initial();
    for (bits, code) in [(vec![0, 1, 0], 1), (vec![0, 0, 1], 2), (vec![1, 0, 0], 4)] {
        transition_reference(&layout, &genome, &mut state, false, true).unwrap();
        assert_eq!(
            state,
            State {
                bits,
                prediction: code
            }
        );
    }
}

#[test]
fn prediction_precedes_reveal_and_targets_cannot_train_the_program() {
    let layout = Layout {
        gates: 1,
        state_bits: 1,
        prediction_bits: 1,
    };
    let mut genome = constant(&layout);
    genome.outputs[0] = layout.state_bits as u32 + 3; // Predict the last reveal.
    genome.next_state[0] = genome.outputs[0];
    let (zero_loss, zero_state) =
        score_reference(&layout, &genome, &[0], &[0], &request(8)).unwrap();
    let (flipped_loss, flipped_state) =
        score_reference(&layout, &genome, &[0], &[255], &request(8)).unwrap();
    assert_eq!(zero_state, flipped_state);
    assert!((zero_loss + 8.0 * 0.75f64.log2()).abs() < 1e-12);
    assert_eq!(flipped_loss, 16.0);
    let first = ScoreRequest {
        score_end_bit: 1,
        ..request(8)
    };
    let (loss, terminal) = score_reference(&layout, &genome, &[255], &[255], &first).unwrap();
    assert_eq!(loss, 2.0); // Initial p=.25; current target must not set p=.75.
    assert_eq!(terminal.prediction, 1);
    assert_eq!(
        score_reference(&layout, &genome, &[0], &[0], &request(8)).unwrap(),
        (zero_loss, zero_state)
    );
}

#[test]
fn a_constructed_error_driven_update_acquires_persistent_predictive_state() {
    // A deliberately constructed witness, never a founder: a two-bit saturating
    // counter moves one step in the signed-error direction. Two muxes retain its
    // acquired value when feedback is absent. The harness has no counter rule.
    let layout = Layout {
        gates: 4,
        state_bits: 2,
        prediction_bits: 2,
    };
    let ports = layout.state_bits as u32;
    let first = layout.input_count() as u32;
    let error_sign = ports + 2 * layout.prediction_bits + 5;
    let mut genome = constant(&layout);
    genome.initial_state = vec![1, 0];
    genome.initial_prediction = 1;
    genome.gates = vec![
        Gate {
            sources: [0, 1, error_sign],
            table: 0x4d,
        },
        Gate {
            sources: [0, 1, error_sign],
            table: 0x8e,
        },
        Gate {
            sources: [0, first, ports + 2],
            table: 0xca,
        },
        Gate {
            sources: [1, first + 1, ports + 2],
            table: 0xca,
        },
    ];
    genome.next_state = vec![first + 2, first + 3];
    genome.outputs = genome.next_state.clone();
    let mut positive = genome.initial();
    let mut negative = genome.initial();
    let mut unexposed = genome.initial();
    for _ in 0..8 {
        transition_reference(&layout, &genome, &mut positive, true, true).unwrap();
        transition_reference(&layout, &genome, &mut negative, false, true).unwrap();
        transition_reference(&layout, &genome, &mut unexposed, true, false).unwrap();
    }
    for _ in 0..8 {
        transition_reference(&layout, &genome, &mut positive, false, false).unwrap();
        transition_reference(&layout, &genome, &mut negative, true, false).unwrap();
    }
    assert_eq!(
        positive,
        State {
            bits: vec![1, 1],
            prediction: 3
        }
    );
    assert_eq!(
        negative,
        State {
            bits: vec![0, 0],
            prediction: 0
        }
    );
    assert_eq!(unexposed, genome.initial());
    let prior = probability(&layout, unexposed.prediction);
    assert!(-probability(&layout, positive.prediction).log2() < -prior.log2());
    assert!(-(1.0 - probability(&layout, negative.prediction)).log2() < -(1.0 - prior).log2());
    // An input-only predictor would jump to zero; this mechanism updates its
    // acquired value incrementally and preserves most of it after one reversal.
    transition_reference(&layout, &genome, &mut positive, false, true).unwrap();
    assert_eq!(
        positive,
        State {
            bits: vec![0, 1],
            prediction: 2
        }
    );
}

#[test]
fn arbitrary_acyclic_order_can_be_parallelized_without_changing_dependencies() {
    let layout = Layout {
        gates: 6,
        state_bits: 1,
        prediction_bits: 1,
    };
    let mut genome = constant(&layout);
    let start = layout.input_count() as u32;
    genome.gates[1].sources = [start; 3];
    genome.gates[3].sources = [start + 2; 3];
    genome.gates[4].sources = [start + 3; 3];
    assert_eq!(
        circuit_levels(&layout, &genome).unwrap(),
        vec![vec![0, 2, 5], vec![1, 3], vec![4]]
    );
    genome.gates[2].sources[0] = start + 2;
    assert!(circuit_levels(&layout, &genome).is_err());
}

#[test]
fn malformed_programs_cannot_read_future_gates_or_nonexistent_feedback() {
    let layout = Layout {
        gates: 3,
        state_bits: 2,
        prediction_bits: 16,
    };
    let mut rng = ChaCha8Rng::seed_from_u64(7);
    let original = sample_genome(&layout, &mut rng);
    validate_genome(&layout, &original).unwrap();
    let mut invalid = original.clone();
    invalid.gates[0].sources[0] = layout.input_count() as u32;
    assert!(validate_genome(&layout, &invalid).is_err());
    invalid = original.clone();
    invalid.next_state[0] = layout.wire_count() as u32;
    assert!(validate_genome(&layout, &invalid).is_err());
    invalid = original.clone();
    invalid.initial_state[0] = 2;
    assert!(validate_genome(&layout, &invalid).is_err());
    invalid = original;
    invalid.initial_prediction = 1 << 16;
    assert!(validate_genome(&layout, &invalid).is_err());
    for bits in [0, 32, u32::MAX] {
        assert!(Layout {
            prediction_bits: bits,
            ..layout.clone()
        }
        .validate()
        .is_err());
    }
    assert!(Layout {
        gates: usize::MAX,
        ..layout
    }
    .validate()
    .is_err());
}

#[test]
fn byte_permutation_is_a_deterministic_bijection() {
    use bitlearn::rng::stream_rng;
    use bitlearn::substrate::{byte_permutation, relabel_bytes};
    let a = byte_permutation(&mut stream_rng(7, 1));
    assert_eq!(a, byte_permutation(&mut stream_rng(7, 1)));
    assert_ne!(a, byte_permutation(&mut stream_rng(7, 2)));
    let mut seen = [false; 256];
    for &b in &a {
        assert!(!seen[b as usize], "permutation must be a bijection");
        seen[b as usize] = true;
    }
    // Relabeling preserves byte-equality structure (the isomorphism claim).
    let bytes = b"abacaba";
    let relabeled = relabel_bytes(bytes, &a);
    for i in 0..bytes.len() {
        for j in 0..bytes.len() {
            assert_eq!(bytes[i] == bytes[j], relabeled[i] == relabeled[j]);
        }
    }
}
