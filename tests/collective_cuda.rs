//! Real-device correctness fixtures, not evidence of evolutionary competence.
//! Run through mlq with --include-ignored. No device failure is skipped.
#![cfg(feature = "cuda")]

use bitlearn::config::DEFAULT_EPS;
use bitlearn::emergence::collective_cuda::Engine;
use bitlearn::emergence::collective_genome::{ByteLogit, Member, BYTE_VALUES};
use bitlearn::emergence::graph::{Graph, Node, Source};

fn near(a: f64, b: f64, tolerance: f64) {
    assert!(
        a.is_finite() && b.is_finite() && (a - b).abs() <= tolerance,
        "actual={a:.17}, expected={b:.17}"
    );
}
fn uniform() -> Member {
    Member {
        graph: Graph {
            nodes: vec![Node {
                id: 7,
                sources: [Source::Half; 2],
                q: [0.5; 4],
                lambda: 1.0,
                initial: 0.5,
            }],
            output: 7,
            next_id: 8,
        },
        authority: 7,
        logits: vec![
            ByteLogit {
                source: 7,
                weight: 0.0,
                bias: 0.0
            };
            BYTE_VALUES
        ],
    }
}
fn binary(p: f32) -> Member {
    let mut m = uniform();
    for (i, l) in m.logits.iter_mut().enumerate() {
        l.bias = match i {
            255 => p.ln(),
            0 => (1.0 - p).ln(),
            _ => -40.0,
        };
    }
    m
}
// Last tick drives logits; the previous tick drives authority. Distinct inherited
// states expose an unwanted initial neutral tick as well as premature feedback.
fn sensor_member() -> Member {
    let mut m = uniform();
    m.graph.nodes[0].sources = [Source::PreviousInput, Source::Half];
    m.graph.nodes[0].q = [0.0, 0.0, 1.0, 1.0];
    m.graph.nodes[0].initial = 0.25;
    m.graph.nodes.push(Node {
        id: 19,
        sources: [Source::Node(7), Source::Half],
        q: [0.0, 0.0, 1.0, 1.0],
        lambda: 1.0,
        initial: 0.75,
    });
    m.graph.next_id = 20;
    m.authority = 19;
    m.logits[255].weight = 2.0;
    m.logits[255].bias = 0.375;
    m
}
// Independent analytic readout and UTF-8 parser: neither calls graph/reference
// inference nor the production boundary helper.
fn distribution(last_bit: f32) -> Vec<f32> {
    let exp = (0.375 + 2.0 * (2.0 * last_bit as f64 - 1.0)).exp();
    (0..BYTE_VALUES)
        .map(|b| {
            let p = if b == 255 { exp } else { 1.0 };
            ((1.0 - DEFAULT_EPS) * p / (255.0 + exp) + DEFAULT_EPS / 256.0) as f32
        })
        .collect()
}
fn source_unit(bytes: &[u8]) -> (usize, bool) {
    match std::str::from_utf8(bytes) {
        Ok(text) => (text.chars().next().unwrap().len_utf8(), true),
        Err(error) if error.valid_up_to() > 0 => (
            std::str::from_utf8(&bytes[..error.valid_up_to()])
                .unwrap()
                .chars()
                .next()
                .unwrap()
                .len_utf8(),
            true,
        ),
        Err(error) if error.error_len().is_none() => (bytes.len(), false),
        Err(_) => (1, true),
    }
}

fn character_predictions(
    bytes: &[u8],
    window: usize,
    neutral_prefix: usize,
) -> Vec<(Vec<f32>, f32)> {
    let mut predicted = Vec::new();
    for life in bytes.chunks(window) {
        let (mut last, mut previous) = (0.25, 0.75);
        let mut position = 0;
        while position < life.len() {
            let (width, complete) = source_unit(&life[position..]);
            for byte in 0..width {
                if byte > 0 {
                    previous = last;
                    last = 0.5;
                }
                predicted.push((distribution(last), previous));
            }
            if complete {
                for (offset, &byte) in life[position..position + width].iter().enumerate() {
                    for bit in (0..8).rev() {
                        previous = last;
                        last = if position + offset < neutral_prefix {
                            0.5
                        } else {
                            ((byte >> bit) & 1) as f32
                        };
                    }
                }
            }
            position += width;
        }
    }
    predicted
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn shared_next_byte_readout_matches_independent_delayed_character_oracle() {
    let mut engine = Engine::new().unwrap();
    let inputs: &[&[u8]] = &[
        "Aé𐍈€zñ語𐐀tail".as_bytes(),
        b"\x80\xc0\x80\xed\xa0\x80\xf4\x90\x80\x80\xe2A\xff",
        b"A\xe2\x82",
        b"B\xf0\x90\x8d",
        b"\xe0\x80",
    ];
    for &bytes in inputs {
        for window in [1, 2, 3, 5, 7, bytes.len()] {
            for prefix in [0, 1, window.min(3)] {
                let predictions = engine
                    .predict_inputs(&[sensor_member()], true, bytes, bytes, window, prefix)
                    .unwrap();
                let actual = engine.download_predictions(&predictions).unwrap();
                let authorities = engine.download_authorities(&predictions).unwrap();
                for (byte, (expected, authority)) in character_predictions(bytes, window, prefix)
                    .iter()
                    .enumerate()
                {
                    for category in 0..BYTE_VALUES {
                        near(
                            actual[byte * BYTE_VALUES + category] as f64,
                            expected[category] as f64,
                            1e-8,
                        );
                    }
                    assert_eq!(authorities[byte], *authority);
                    near(
                        actual[byte * BYTE_VALUES..(byte + 1) * BYTE_VALUES]
                            .iter()
                            .map(|p| *p as f64)
                            .sum(),
                        1.0,
                        1e-7,
                    );
                }
            }
        }
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn whole_characters_cannot_influence_their_predictions_or_authorities() {
    let mut engine = Engine::new().unwrap();
    let text = "Aé𐍈€zñ語𐐀tail123456";
    let member = sensor_member();
    let baseline = engine
        .predict_members(
            std::slice::from_ref(&member),
            true,
            text.as_bytes(),
            text.len(),
        )
        .unwrap();
    let p = engine.download_predictions(&baseline).unwrap();
    let a = engine.download_authorities(&baseline).unwrap();
    for (start, character) in text.char_indices().take(8) {
        let end = start + character.len_utf8();
        let replacement = char::from_u32(character as u32 ^ 3).unwrap().to_string();
        assert_eq!(replacement.len(), character.len_utf8());
        let mut changed = text.to_owned();
        changed.replace_range(start..end, &replacement);
        let prediction = engine
            .predict_members(
                std::slice::from_ref(&member),
                true,
                changed.as_bytes(),
                changed.len(),
            )
            .unwrap();
        let changed_p = engine.download_predictions(&prediction).unwrap();
        let changed_a = engine.download_authorities(&prediction).unwrap();
        // The changed character cannot affect any of its own predictions, but
        // its last two bits affect the very next character without an extra tick.
        let influence = end;
        assert_eq!(
            &p[..influence * BYTE_VALUES],
            &changed_p[..influence * BYTE_VALUES]
        );
        assert_eq!(&a[..influence], &changed_a[..influence]);
        assert_ne!(
            &p[influence * BYTE_VALUES..(influence + 1) * BYTE_VALUES],
            &changed_p[influence * BYTE_VALUES..(influence + 1) * BYTE_VALUES]
        );
        assert_ne!(a[influence], changed_a[influence]);
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn character_length_and_scoring_targets_do_not_enter_partial_character_predictions() {
    let mut engine = Engine::new().unwrap();
    let mut common: Option<(Vec<f32>, Vec<f32>)> = None;
    // Different values, widths, and completion status share the same prediction
    // prefix. In particular an unfinished two-byte suffix gets no first-byte feedback.
    for bytes in [
        b"\xe2\x82".as_slice(),
        b"\xe3\x83",
        "é".as_bytes(),
        "€".as_bytes(),
        "𐍈".as_bytes(),
    ] {
        let prediction = engine
            .predict_members(&[sensor_member()], true, bytes, bytes.len())
            .unwrap();
        let p = engine.download_predictions(&prediction).unwrap();
        let a = engine.download_authorities(&prediction).unwrap();
        if let Some((expected_p, expected_a)) = &common {
            assert_eq!(&p[..2 * BYTE_VALUES], expected_p);
            assert_eq!(&a[..2], expected_a);
        } else {
            common = Some((p[..2 * BYTE_VALUES].to_vec(), a[..2].to_vec()));
        }
    }
    let ascii = engine
        .predict_members(&[sensor_member()], true, b"A", 1)
        .unwrap();
    let (p, a) = common.unwrap();
    assert_eq!(
        engine.download_predictions(&ascii).unwrap(),
        p[..BYTE_VALUES]
    );
    assert_eq!(engine.download_authorities(&ascii).unwrap(), a[..1]);

    let inputs = "Aé€𐍈z".as_bytes();
    let baseline = engine
        .predict_inputs(&[sensor_member()], true, inputs, inputs, inputs.len(), 1)
        .unwrap();
    let p = engine.download_predictions(&baseline).unwrap();
    let a = engine.download_authorities(&baseline).unwrap();
    for target in [0, 255] {
        let targets = vec![target; inputs.len()];
        let prediction = engine
            .predict_inputs(&[sensor_member()], true, inputs, &targets, inputs.len(), 1)
            .unwrap();
        assert_eq!(engine.download_predictions(&prediction).unwrap(), p);
        assert_eq!(engine.download_authorities(&prediction).unwrap(), a);
        let expected = a
            .iter()
            .enumerate()
            .map(|(byte, &authority)| {
                let probability = if authority == 0.0 {
                    1.0 / BYTE_VALUES as f64
                } else {
                    p[byte * BYTE_VALUES + target as usize] as f64
                };
                -probability.log2()
            })
            .sum::<f64>()
            / inputs.len() as f64;
        let mixture = engine.mixture(prediction).unwrap();
        near(engine.loss(&mixture).unwrap(), expected, 1e-10);
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn source_prefix_mask_restarts_for_each_life_and_short_tail() {
    let mut engine = Engine::new().unwrap();
    let member = sensor_member();
    let inputs = [0; 17];
    let window = 7;
    let baseline = engine
        .predict_inputs(
            std::slice::from_ref(&member),
            true,
            &inputs,
            &inputs,
            window,
            1,
        )
        .unwrap();
    let p = engine.download_predictions(&baseline).unwrap();
    let a = engine.download_authorities(&baseline).unwrap();
    let mut altered = inputs;
    for start in (0..inputs.len()).step_by(window) {
        altered[start] = 0x7f;
    }
    let masked = engine
        .predict_inputs(
            std::slice::from_ref(&member),
            true,
            &altered,
            &inputs,
            window,
            1,
        )
        .unwrap();
    assert_eq!(p, engine.download_predictions(&masked).unwrap());
    assert_eq!(a, engine.download_authorities(&masked).unwrap());
    let mut query = inputs;
    for start in (0..inputs.len()).step_by(window) {
        query[start + 1] = 3;
    }
    let changed = engine
        .predict_inputs(&[member], true, &query, &inputs, window, 1)
        .unwrap();
    let changed_p = engine.download_predictions(&changed).unwrap();
    let changed_a = engine.download_authorities(&changed).unwrap();
    for start in (0..inputs.len()).step_by(window) {
        let end = (start + window).min(inputs.len());
        let influence = (start + 2).min(end);
        assert_eq!(
            &p[start * BYTE_VALUES..influence * BYTE_VALUES],
            &changed_p[start * BYTE_VALUES..influence * BYTE_VALUES]
        );
        assert_eq!(&a[start..influence], &changed_a[start..influence]);
        if influence < end {
            assert_ne!(
                p[influence * BYTE_VALUES + 255],
                changed_p[influence * BYTE_VALUES + 255]
            );
            assert_ne!(a[influence], changed_a[influence]);
        }
    }
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn inferior_individual_is_useful_until_its_strategy_is_abundant() {
    let mut engine = Engine::new().unwrap();
    let bytes = [0xff, 0, 0xff, 0, 0xff, 0, 0xff, 0];
    let residents = engine
        .predict_members(&[binary(0.8), binary(0.8)], false, &bytes, 8)
        .unwrap();
    let baseline = engine.individual_losses(&residents).unwrap()[0];
    let resident_p = engine.download_predictions(&residents).unwrap();
    let children = engine
        .predict_members(&[binary(0.1), binary(0.1)], false, &bytes, 8)
        .unwrap();
    let child_loss = engine.individual_losses(&children).unwrap()[0];
    let child_p = engine.download_predictions(&children).unwrap();
    assert!(child_loss > baseline);
    let mut mixture = engine.mixture(residents).unwrap();
    let before = engine.loss(&mixture).unwrap();
    let stale = engine.gains(&mixture, &children, &[0, 1]).unwrap();
    assert!(stale.iter().all(|g| *g > 0.0));
    engine.replace(&mut mixture, 0, &children, 0).unwrap();
    let after = engine.loss(&mixture).unwrap();
    near(before - after, stale[0], 1e-11);
    let expected = [0, 255]
        .iter()
        .map(|&b| -0.5 * ((resident_p[b] as f64 + child_p[b] as f64) / 2.0).log2())
        .sum();
    near(after, expected, 1e-11);
    let revised = engine.gains(&mixture, &children, &[0, 1]).unwrap();
    near(revised[0], 0.0, 1e-14);
    assert!(
        revised[1] < 0.0,
        "refresh replacement gain after replacing another resident"
    );
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn tiny_replacement_gain_is_not_lost_to_float_mixture_rounding() {
    let mut engine = Engine::new().unwrap();
    let bytes = [0xff; 16];
    let residents = engine
        .predict_members(&vec![uniform(); 64], false, &bytes, 16)
        .unwrap();
    let old = engine.download_predictions(&residents).unwrap()[255] as f64;
    let mut child = uniform();
    child.logits[255].bias = 2e-7;
    let children = engine.predict_members(&[child], false, &bytes, 16).unwrap();
    let next = engine.download_predictions(&children).unwrap()[255] as f64;
    let mixture = engine.mixture(residents).unwrap();
    let gain = engine.gains(&mixture, &children, &[63]).unwrap()[0];
    let expected = (((next - old) / 64.0) / old).ln_1p() / std::f64::consts::LN_2;
    assert!(gain > 0.0);
    near(gain, expected, 1e-14);
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn categorical_softmax_handles_extreme_finite_logits_without_invalid_mass() {
    let mut engine = Engine::new().unwrap();
    let mut member = uniform();
    member.logits[17].bias = f32::MAX;
    member.logits[17].weight = f32::MAX;
    member.logits[18].bias = -f32::MAX;
    member.graph.nodes[0].initial = 1.0;
    let predictions = engine
        .predict_members(&[member], false, &[18, 17, 0], 3)
        .unwrap();
    let trace = engine.download_predictions(&predictions).unwrap();
    for p in trace.chunks_exact(BYTE_VALUES) {
        assert!(p.iter().all(|x| x.is_finite() && *x > 0.0 && *x <= 1.0));
        near(p.iter().map(|x| *x as f64).sum(), 1.0, 1e-7);
        assert!(p[17] > 0.999);
    }
    let expected = [18usize, 17, 0]
        .iter()
        .enumerate()
        .map(|(i, b)| -(trace[i * BYTE_VALUES + b] as f64).log2())
        .sum::<f64>()
        / 3.0;
    let mixture = engine.mixture(predictions).unwrap();
    near(engine.loss(&mixture).unwrap(), expected, 1e-10);
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn candidates_cannot_be_compared_across_data_or_reset_boundaries() {
    let mut engine = Engine::new().unwrap();
    let resident = engine
        .predict_members(&[uniform()], false, &[0x55, 0xaa], 2)
        .unwrap();
    let mut mixture = engine.mixture(resident).unwrap();
    let wrong = engine
        .predict_members(&[uniform()], false, &[0x55, 0xab], 2)
        .unwrap();
    assert!(engine.gains(&mixture, &wrong, &[0]).is_err());
    assert!(engine.replace(&mut mixture, 0, &wrong, 0).is_err());
    let wrong_reset = engine
        .predict_members(&[uniform()], false, &[0x55, 0xaa], 1)
        .unwrap();
    assert!(engine.gains(&mixture, &wrong_reset, &[0]).is_err());
    assert!(engine.predict_members(&[], false, &[1], 1).is_err());
    assert!(engine.predict_members(&[uniform()], false, &[], 1).is_err());
}

#[test]
#[ignore = "requires real CUDA; run through mlq"]
fn categorical_recurrence_dangling_readouts_and_partial_lives_match_cpu_reference() {
    let mut engine = Engine::new().unwrap();
    let mut member = sensor_member();
    member.graph.nodes[0].sources = [Source::Node(19), Source::PreviousInput];
    member.graph.nodes[0].q = [0.17, 0.91, 0.38, 0.64];
    member.graph.nodes[0].lambda = 0.37;
    member.graph.nodes[0].initial = 0.81;
    member.graph.nodes[1].sources = [Source::PreviousInput, Source::Node(7)];
    member.graph.nodes[1].q = [0.03, 0.77, 0.94, 0.26];
    member.graph.nodes[1].lambda = 0.83;
    member.graph.nodes[1].initial = 0.12;
    for (i, logit) in member.logits.iter_mut().enumerate() {
        logit.weight = (i % 11) as f32 * 0.3 - 1.5;
        logit.bias = (i % 19) as f32 * 0.2 - 1.8;
        logit.source = if i % 2 == 0 { 7 } else { 19 };
    }
    let mut dangling = member.clone();
    for logit in &mut dangling.logits {
        logit.source = 18;
    }
    let mut members = vec![member.clone(), dangling, uniform()];
    // Exercise the single-warp boundary and a graph spanning multiple update
    // iterations. Ring edges cross both warp and 256-thread block boundaries.
    for n in [31, 32, 33, 128, 257] {
        let mut ring = member.clone();
        ring.graph.nodes = (0..n)
            .map(|i| Node {
                id: i as u64,
                sources: [Source::Node(((i + 1) % n) as u64), Source::PreviousInput],
                q: [0.17, 0.91, 0.38, 0.64],
                lambda: 0.37,
                initial: i as f32 / n as f32,
            })
            .collect();
        ring.graph.next_id = n as u64;
        ring.authority = (n - 1) as u64;
        for (i, logit) in ring.logits.iter_mut().enumerate() {
            logit.source = (i % n) as u64;
        }
        members.push(ring);
    }
    let bytes = b"\x81A\xc3\xa9\xf0\x90\x8d\x88\xe2\x82\xac\0\xffhello!";
    let window = 7;
    let predictions = engine
        .predict_members(&members, true, bytes, window)
        .unwrap();
    let actual = engine.download_predictions(&predictions).unwrap();
    let authorities = engine.download_authorities(&predictions).unwrap();
    let row_values = bytes.len() * BYTE_VALUES;
    for (row, m) in members.iter().enumerate() {
        let mut probabilities = Vec::new();
        let mut expected_authority = Vec::new();
        for life in bytes.chunks(window) {
            let reference = m.reference_inputs(life, 0, true).unwrap();
            probabilities.extend(reference.probabilities);
            expected_authority.extend(reference.authorities);
        }
        for (i, &p) in probabilities.iter().enumerate() {
            near(actual[row * row_values + i] as f64, p as f64, 1e-8);
        }
        for (i, &a) in expected_authority.iter().enumerate() {
            near(authorities[row * bytes.len() + i] as f64, a as f64, 1e-7);
        }
    }
    let expected = bytes
        .iter()
        .enumerate()
        .map(|(i, &byte)| {
            let numerator = (0..members.len())
                .map(|row| {
                    actual[row * row_values + i * BYTE_VALUES + byte as usize] as f64
                        * authorities[row * bytes.len() + i] as f64
                })
                .sum::<f64>();
            let denominator = (0..members.len())
                .map(|row| authorities[row * bytes.len() + i] as f64)
                .sum::<f64>();
            -(numerator / denominator).log2()
        })
        .sum::<f64>()
        / bytes.len() as f64;
    let mixture = engine.mixture(predictions).unwrap();
    near(engine.loss(&mixture).unwrap(), expected, 1e-10);
}
