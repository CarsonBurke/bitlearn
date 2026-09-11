//! Four categorical byte forecasts backed by an inherited recurrent graph.
//! CPU execution is an explicit correctness reference, never an engine fallback.
use anyhow::{ensure, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use super::graph::{Graph, Source};
use crate::config::DEFAULT_EPS;

pub const LOOKAHEAD_BYTES: usize = 4;
pub const BYTE_VALUES: usize = 256;
const LOGIT_COUNT: usize = LOOKAHEAD_BYTES * BYTE_VALUES;
// Logical genotype storage (including vector length) and frozen life-local FIFO.
const HEAD_MEMORY_BYTES: usize = 8
    + 8
    + LOGIT_COUNT * 16
    + LOGIT_COUNT * std::mem::size_of::<f32>()
    + LOOKAHEAD_BYTES * std::mem::size_of::<f32>();

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct ByteLogit {
    /// Stable node ID; deleted sources read neutral 0.5.
    pub source: u64,
    pub weight: f32,
    pub bias: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Member {
    pub graph: Graph,
    /// Stable node ID. A deleted authority node reads neutral 0.5.
    pub authority: u64,
    /// Horizon-major: `logits[horizon * BYTE_VALUES + byte]`.
    pub logits: Vec<ByteLogit>,
}

/// Full committed distributions, suitable for exact FIFO and CPU/GPU checks.
#[derive(Clone, Debug, PartialEq)]
pub struct CategoricalTrace {
    /// Flattened `[byte position][256 categories]`.
    pub probabilities: Vec<f32>,
    /// Authority captured when each corresponding distribution was committed.
    pub authorities: Vec<f32>,
}

impl Member {
    pub fn random(rng: &mut impl Rng, authority_rng: &mut impl Rng, n: usize) -> Self {
        let graph = Graph::random(rng, n);
        let authority = graph.nodes[authority_rng.gen_range(0..graph.nodes.len())].id;
        let logits = (0..LOGIT_COUNT)
            .map(|_| ByteLogit {
                source: graph.nodes[rng.gen_range(0..graph.nodes.len())].id,
                weight: rng.gen_range(-0.01f32..0.01),
                bias: rng.gen_range(-0.01f32..0.01),
            })
            .collect();
        Self {
            graph,
            authority,
            logits,
        }
    }

    /// Stochastic-rounded event count, uniform over all inherited node/head
    /// fields. Uniform controls still mutate their latent authority allele.
    /// The graph's legacy scalar output is not a collective readout or locus.
    pub fn mutate(&mut self, rng: &mut impl Rng, max_nodes: usize, events: f64, length_p: f64) {
        assert!(events.is_finite() && events >= 0.0);
        assert!((0.0..=1.0).contains(&length_p));
        assert!(!self.graph.nodes.is_empty());
        assert_eq!(self.logits.len(), LOGIT_COUNT);
        let count = events.floor() as usize + usize::from(rng.gen_bool(events.fract()));
        let node_fields = self.graph.nodes.len() * 8;
        let head_fields = self.logits.len() * 3;
        for _ in 0..count {
            let field = rng.gen_range(0..node_fields + head_fields + 1);
            if field < node_fields {
                self.graph.mutate_node_field(rng, field);
            } else if field == node_fields + head_fields {
                self.authority = self.graph.nodes[rng.gen_range(0..self.graph.nodes.len())].id;
            } else {
                let field = field - node_fields;
                let logit = &mut self.logits[field / 3];
                match field % 3 {
                    0 => {
                        logit.source = self.graph.nodes[rng.gen_range(0..self.graph.nodes.len())].id
                    }
                    1 => mutate_real(rng, &mut logit.weight),
                    _ => mutate_real(rng, &mut logit.bias),
                }
            }
        }
        self.graph.mutate_structure(rng, max_nodes, length_p);
    }

    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Logical resident bytes: graph genotype/double-buffered state, categorical
    /// genotype, authority allele, and four frozen f32 distributions/authorities.
    /// Excludes allocator padding, corpus storage, packing and evaluator traces.
    pub fn memory_bytes(&self) -> usize {
        self.graph.memory_bytes().saturating_add(HEAD_MEMORY_BYTES)
    }

    pub fn max_nodes_for_memory(memory_bytes: usize) -> usize {
        super::graph::max_nodes_for_memory(memory_bytes.saturating_sub(HEAD_MEMORY_BYTES))
    }

    pub fn validate(&self, max_nodes: usize) -> Result<()> {
        self.graph.validate_nodes(max_nodes)?;
        ensure!(
            self.authority < self.graph.next_id,
            "authority ID was never allocated"
        );
        ensure!(
            self.logits.len() == LOGIT_COUNT,
            "expected {LOGIT_COUNT} byte logits"
        );
        for logit in &self.logits {
            ensure!(
                logit.source < self.graph.next_id,
                "logit source ID was never allocated"
            );
            ensure!(
                logit.weight.is_finite() && logit.bias.is_finite(),
                "logit parameters must be finite"
            );
        }
        Ok(())
    }

    /// Conservative all-input proof: compare every categorical readout and its
    /// transitive recurrent dependencies. Zero-weight sources, disconnected
    /// nodes, graph.output and allocator-only changes are provably latent.
    /// Different stable IDs are not treated as graph isomorphisms.
    pub fn same_computation(&self, other: &Self, evolved_authority: bool) -> bool {
        if self.logits.len() != other.logits.len()
            || (evolved_authority && self.authority != other.authority)
        {
            return false;
        }
        let left_nodes: HashMap<_, _> = self.graph.nodes.iter().map(|n| (n.id, n)).collect();
        let right_nodes: HashMap<_, _> = other.graph.nodes.iter().map(|n| (n.id, n)).collect();
        let mut reachable = Vec::new();
        let mut seen = HashSet::new();
        for (left, right) in self.logits.iter().zip(&other.logits) {
            if left.weight != right.weight || left.bias != right.bias {
                return false;
            }
            if left.weight != 0.0 {
                if left.source != right.source {
                    return false;
                }
                if seen.insert(left.source) {
                    reachable.push(left.source);
                }
            }
        }
        if evolved_authority && seen.insert(self.authority) {
            reachable.push(self.authority);
        }
        while let Some(id) = reachable.pop() {
            let left = left_nodes.get(&id);
            if left != right_nodes.get(&id) {
                return false;
            }
            if let Some(node) = left {
                for source in node.sources {
                    if let Source::Node(id) = source {
                        if seen.insert(id) {
                            reachable.push(id);
                        }
                    }
                }
            }
        }
        true
    }

    pub fn reference_bytes(
        &self,
        inputs: &[u8],
        evolved_authority: bool,
    ) -> Result<CategoricalTrace> {
        self.reference_inputs(inputs, 0, evolved_authority)
    }

    /// Correctness reference for arbitrary input bytes. No targets are accepted:
    /// input codepoint boundaries alone drive feedback. Invalid/truncated UTF-8
    /// bytes are single-byte units. A masked prefix advances the same ticks but
    /// supplies neutral 0.5 rather than any masked bit.
    pub fn reference_inputs(
        &self,
        inputs: &[u8],
        masked_prefix_bytes: usize,
        evolved_authority: bool,
    ) -> Result<CategoricalTrace> {
        self.reference_inputs_with_terminal(inputs, masked_prefix_bytes, evolved_authority)
            .map(|(trace, _)| trace)
    }

    /// The same frozen forecasts plus state after every source byte, including
    /// feedback from the final completed codepoint. Correctness reference only.
    pub fn reference_inputs_with_terminal(
        &self,
        inputs: &[u8],
        masked_prefix_bytes: usize,
        evolved_authority: bool,
    ) -> Result<(CategoricalTrace, Vec<f32>)> {
        self.validate(usize::MAX)?;
        let probability_count = inputs
            .len()
            .checked_mul(BYTE_VALUES)
            .ok_or_else(|| anyhow::anyhow!("categorical trace size overflow"))?;
        let mut trace = CategoricalTrace {
            probabilities: Vec::with_capacity(probability_count),
            authorities: Vec::with_capacity(inputs.len()),
        };
        let indices: HashMap<_, _> = self
            .graph
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| (node.id, i))
            .collect();
        let resolve = |id: u64| indices.get(&id).copied();
        let sources: Vec<_> = self
            .graph
            .nodes
            .iter()
            .map(|node| {
                node.sources.map(|source| match source {
                    Source::Node(id) => resolve(id).map_or(-3, |i| i as isize),
                    Source::PreviousInput => -1,
                    Source::Zero => -2,
                    Source::Half => -3,
                    Source::One => -4,
                })
            })
            .collect();
        let logit_sources: Vec<_> = self
            .logits
            .iter()
            .map(|head| resolve(head.source))
            .collect();
        let authority = resolve(self.authority);
        let mut state: Vec<f32> = self.graph.nodes.iter().map(|node| node.initial).collect();
        let mut next = vec![0.0; state.len()];
        let mut fifo = vec![[0.0; BYTE_VALUES]; LOOKAHEAD_BYTES];
        let mut authorities = [0.0; LOOKAHEAD_BYTES];
        for horizon in 0..LOOKAHEAD_BYTES {
            self.commit(horizon, &state, &logit_sources, &mut fifo[horizon]);
            authorities[horizon] = authority_value(authority, &state, evolved_authority);
        }
        let mut position = 0;
        while position < inputs.len() {
            let width = utf8_unit_len(&inputs[position..]);
            for horizon in 0..width {
                trace.probabilities.extend_from_slice(&fifo[horizon]);
                trace.authorities.push(authorities[horizon]);
            }
            // Reveal the entire completed unit before committing any new head.
            for offset in 0..width {
                let byte_position = position + offset;
                for shift in (0..8).rev() {
                    let input = if byte_position < masked_prefix_bytes {
                        0.5
                    } else {
                        ((inputs[byte_position] >> shift) & 1) as f32
                    };
                    for (i, node) in self.graph.nodes.iter().enumerate() {
                        let u = source_value(sources[i][0], &state, input);
                        let v = source_value(sources[i][1], &state, input);
                        let f = (1.0 - u) * (1.0 - v) * node.q[0]
                            + (1.0 - u) * v * node.q[1]
                            + u * (1.0 - v) * node.q[2]
                            + u * v * node.q[3];
                        next[i] = (1.0 - node.lambda) * state[i] + node.lambda * f;
                    }
                    std::mem::swap(&mut state, &mut next);
                }
            }
            fifo.rotate_left(width);
            authorities.rotate_left(width);
            for horizon in LOOKAHEAD_BYTES - width..LOOKAHEAD_BYTES {
                self.commit(horizon, &state, &logit_sources, &mut fifo[horizon]);
                authorities[horizon] = authority_value(authority, &state, evolved_authority);
            }
            position += width;
        }
        Ok((trace, state))
    }

    fn commit(
        &self,
        horizon: usize,
        state: &[f32],
        sources: &[Option<usize>],
        distribution: &mut [f32; BYTE_VALUES],
    ) {
        let start = horizon * BYTE_VALUES;
        let mut values = [0.0f64; BYTE_VALUES];
        let mut maximum = f64::NEG_INFINITY;
        for (category, value) in values.iter_mut().enumerate() {
            let logit = self.logits[start + category];
            let h = sources[start + category].map_or(0.5, |i| state[i] as f64);
            // f64 intermediates keep every finite f32 gene representable.
            *value = logit.bias as f64 + logit.weight as f64 * (2.0 * h - 1.0);
            maximum = maximum.max(*value);
        }
        let mut sum = 0.0;
        for value in values.iter_mut() {
            *value = (*value - maximum).exp();
            sum += *value;
        }
        // Total uniform contamination preserves the categorical simplex while
        // keeping log loss finite even when extreme finite logits underflow.
        // Do not clamp categories independently.
        for (probability, value) in distribution.iter_mut().zip(values) {
            *probability =
                ((1.0 - DEFAULT_EPS) * (value / sum) + DEFAULT_EPS / BYTE_VALUES as f64) as f32;
        }
    }
}

fn authority_value(authority: Option<usize>, state: &[f32], evolved: bool) -> f32 {
    if evolved {
        authority.map_or(0.5, |i| state[i]).clamp(0.0, 1.0)
    } else {
        1.0
    }
}

fn source_value(source: isize, state: &[f32], input: f32) -> f32 {
    match source {
        -1 => input,
        -2 => 0.0,
        -3 => 0.5,
        -4 => 1.0,
        _ => state[source as usize],
    }
}

/// Consume a valid, complete Unicode scalar if present, otherwise one byte.
/// Rejects overlong forms, surrogate codepoints, and values above U+10FFFF.
/// Empty input has width zero. Scanning resumes independently after each unit.
pub fn utf8_unit_len(bytes: &[u8]) -> usize {
    let Some(&first) = bytes.first() else {
        return 0;
    };
    let width = match first {
        0x00..=0x7f => return 1,
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => return 1,
    };
    if bytes.len() < width || !bytes[1..width].iter().all(|b| (0x80..=0xbf).contains(b)) {
        return 1;
    }
    match (first, bytes[1]) {
        (0xe0, 0x80..=0x9f) | (0xed, 0xa0..=0xbf) | (0xf0, 0x80..=0x8f) | (0xf4, 0x90..=0xbf) => 1,
        _ => width,
    }
}

/// Real-valued alleles are not reflected into the graph's probability interval.
/// Corpus-independent redraws and signed local steps allow either sign and
/// values outside [0, 1], without fitted priors.
fn mutate_real(rng: &mut impl Rng, value: &mut f32) {
    if rng.gen_bool(0.25) {
        *value = rng.gen_range(-1.0f32..1.0);
    } else {
        let step = 10f64.powf(-4.0 * rng.gen_range(0.0..1.0));
        let candidate = (*value as f64 + if rng.gen_bool(0.5) { step } else { -step }) as f32;
        if candidate.is_finite() {
            *value = candidate;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emergence::graph::Node;
    use rand::{rngs::StdRng, SeedableRng};

    fn member() -> Member {
        Member {
            graph: Graph {
                nodes: vec![
                    Node {
                        id: 7,
                        sources: [Source::PreviousInput, Source::Node(7)],
                        q: [0.0, 0.0, 1.0, 1.0],
                        lambda: 1.0,
                        initial: 0.5,
                    },
                    Node {
                        id: 19,
                        sources: [Source::Half; 2],
                        q: [0.3; 4],
                        lambda: 1.0,
                        initial: 0.5,
                    },
                ],
                output: 7,
                next_id: 20,
            },
            authority: 7,
            logits: (0..LOGIT_COUNT)
                .map(|i| ByteLogit {
                    source: 7,
                    weight: if i % BYTE_VALUES == 0 { 1.0 } else { 0.0 },
                    bias: (i / BYTE_VALUES) as f32 * if i % BYTE_VALUES == 0 { 0.1 } else { 0.0 },
                })
                .collect(),
        }
    }

    #[test]
    fn equivalence_tracks_every_head_and_only_reachable_dynamics() {
        let original = member();
        let mut child = original.clone();
        child.graph.nodes[1].q = [0.9; 4];
        child.graph.output = u64::MAX;
        assert!(child.validate(2).is_ok());
        assert!(original.same_computation(&child, true));
        child.logits[LOGIT_COUNT - 1].bias = 1.0;
        assert!(!original.same_computation(&child, false));
        child = original.clone();
        child.logits[1].source = 19; // A zero-weight source is latent.
        assert!(original.same_computation(&child, true));
        child.logits[1].weight = 0.1;
        assert!(!original.same_computation(&child, true));
        child = original.clone();
        child.authority = 19;
        assert!(original.same_computation(&child, false));
        assert!(!original.same_computation(&child, true));
        child = original.clone();
        child.graph.nodes[0].initial = 0.6;
        assert!(!original.same_computation(&child, false));
        child = original.clone();
        assert!(child.graph.duplicate_node(0, 4));
        child.graph.nodes.reverse();
        assert!(original.same_computation(&child, true));
    }

    #[test]
    fn dangling_heads_do_not_recruit_unrelated_nodes() {
        let mut original = member();
        for logit in &mut original.logits {
            logit.source = 18;
        }
        original.authority = 18;
        let mut child = original.clone();
        child.graph.nodes[0].q = [0.99; 4];
        assert!(original.same_computation(&child, true));
        child.logits[0].source = 7;
        assert!(!original.same_computation(&child, false));
    }

    #[test]
    fn completed_codepoints_preserve_full_frozen_fifo_and_authority() {
        let member = member();
        // After one ASCII byte, a 2-byte character consumes two old commitments;
        // the fourth remains frozen. Newly appended heads see the completed unit.
        let left = member.reference_bytes(b"A\xc2\xa2abcd", true).unwrap();
        let right = member.reference_bytes(b"A\xc2\xa3abcd", true).unwrap();
        assert_eq!(
            &left.probabilities[..5 * BYTE_VALUES],
            &right.probabilities[..5 * BYTE_VALUES]
        );
        assert_eq!(&left.authorities[..5], &right.authorities[..5]);
        assert_ne!(
            &left.probabilities[5 * BYTE_VALUES..6 * BYTE_VALUES],
            &right.probabilities[5 * BYTE_VALUES..6 * BYTE_VALUES]
        );
        assert_eq!(left.authorities[5], 0.0);
        assert_eq!(right.authorities[5], 1.0);
        let birth = member.reference_bytes(b"abcd", true).unwrap();
        let four = member
            .reference_bytes("\u{1f600}abcde".as_bytes(), true)
            .unwrap();
        assert_eq!(
            &birth.probabilities[..4 * BYTE_VALUES],
            &four.probabilities[..4 * BYTE_VALUES]
        );
        assert_eq!(&birth.authorities[..4], &four.authorities[..4]);
    }

    #[test]
    fn masked_bits_cannot_enter_later_forecasts() {
        let member = member();
        let left = member.reference_inputs(b"\xc2\xa2abcdef", 2, true).unwrap();
        let right = member.reference_inputs(b"\xc2\xa3abcdef", 2, true).unwrap();
        assert_eq!(left, right);
        assert_ne!(
            member.reference_bytes(b"\xc2\xa2abcdef", true).unwrap(),
            member.reference_bytes(b"\xc2\xa3abcdef", true).unwrap()
        );
    }

    #[test]
    fn utf8_scanner_rejects_invalid_scalars_and_fragmented_units() {
        for bytes in [
            b"\xc0\x80".as_slice(),
            b"\xe0\x9f\xbf",
            b"\xed\xa0\x80",
            b"\xf0\x8f\xbf\xbf",
            b"\xf4\x90\x80\x80",
            b"\xf5\x80\x80\x80",
            b"\xe2\x82",
            b"\x80",
            b"\xc2A",
        ] {
            assert_eq!(utf8_unit_len(bytes), 1, "{bytes:?}");
        }
        for scalar in [
            "\u{80}",
            "\u{800}",
            "\u{d7ff}",
            "\u{e000}",
            "\u{10000}",
            "\u{10ffff}",
        ] {
            assert_eq!(utf8_unit_len(scalar.as_bytes()), scalar.len());
        }
        assert_eq!(utf8_unit_len(b""), 0);
    }

    #[test]
    fn extreme_finite_logits_are_normalized_without_independent_clamps() {
        let mut member = member();
        member.logits.iter_mut().for_each(|head| {
            head.bias = -f32::MAX;
            head.weight = f32::MAX;
        });
        member.logits[42].bias = f32::MAX;
        let trace = member.reference_bytes(b"x", false).unwrap();
        assert_eq!(
            trace.probabilities[42],
            (1.0 - DEFAULT_EPS + DEFAULT_EPS / 256.0) as f32
        );
        assert!(trace
            .probabilities
            .iter()
            .all(|p| p.is_finite() && *p > 0.0));
        let sum: f64 = trace.probabilities.iter().map(|p| *p as f64).sum();
        assert!((sum - 1.0).abs() < 1e-7);
        assert_eq!(trace.authorities, vec![1.0]);
    }

    #[test]
    fn mutation_reaches_all_head_fields_and_recurrent_fields() {
        let original = member();
        let mut child = original.clone();
        let mut rng = StdRng::seed_from_u64(91);
        let mut source_changed = vec![false; LOGIT_COUNT];
        let mut weight_changed = vec![false; LOGIT_COUNT];
        let mut bias_changed = vec![false; LOGIT_COUNT];
        let mut authority_changed = false;
        for _ in 0..100 {
            child.mutate(&mut rng, 2, 2048.0, 0.0);
            for (i, (before, after)) in original.logits.iter().zip(&child.logits).enumerate() {
                source_changed[i] |= before.source != after.source;
                weight_changed[i] |= before.weight != after.weight;
                bias_changed[i] |= before.bias != after.bias;
            }
            authority_changed |= original.authority != child.authority;
        }
        assert!(source_changed.into_iter().all(|v| v));
        assert!(weight_changed.into_iter().all(|v| v));
        assert!(bias_changed.into_iter().all(|v| v));
        assert!(authority_changed);
        assert_ne!(original.graph.nodes, child.graph.nodes);
        child.validate(2).unwrap();
        assert_eq!(Member::max_nodes_for_memory(child.memory_bytes()), 2);
        assert_eq!(Member::max_nodes_for_memory(child.memory_bytes() - 1), 1);
    }
}
