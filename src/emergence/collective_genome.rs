//! Shared next-byte readout with character-delayed feedback on a recurrent graph.
//! CPU execution is an explicit correctness reference, never an engine fallback.
use anyhow::{ensure, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};

use super::graph::{Graph, Source};
use crate::config::DEFAULT_EPS;

pub const BYTE_VALUES: usize = 256;
// Authority ID and vector length, plus 256 (source ID, weight, bias) genes.
// Readout scratch belongs to the evaluator, not persistent organism state.
const HEAD_MEMORY_BYTES: usize = 8 + 8 + BYTE_VALUES * 16;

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
    /// One shared categorical readout, indexed by byte value.
    pub logits: Vec<ByteLogit>,
}

/// Sequential distributions and authority, suitable for exact CPU/GPU checks.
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
        let logits = (0..BYTE_VALUES)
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
        assert_eq!(self.logits.len(), BYTE_VALUES);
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
        if rng.gen_bool(length_p) {
            let index = rng.gen_range(0..self.graph.nodes.len());
            if rng.gen_bool(0.5) {
                self.duplicate_node(index, max_nodes);
            } else {
                self.graph.delete_node(index);
            }
        }
    }

    /// Preserve predictions while giving the clone a share of existing reads.
    pub fn duplicate_node(&mut self, index: usize, max_nodes: usize) -> bool {
        self.duplicate_node_with_consumers(index, max_nodes, std::iter::empty())
    }

    pub(super) fn duplicate_node_with_consumers<'a>(
        &'a mut self,
        index: usize,
        max_nodes: usize,
        consumers: impl Iterator<Item = &'a mut u64>,
    ) -> bool {
        self.graph.duplicate_node_with_consumers(
            index,
            max_nodes,
            false,
            self.logits
                .iter_mut()
                .map(|head| &mut head.source)
                .chain(std::iter::once(&mut self.authority))
                .chain(consumers),
        )
    }

    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Logical resident bytes: graph genotype/double-buffered state, shared
    /// categorical genotype and authority allele. No persistent forecast FIFO.
    /// Excludes allocator padding, corpus storage and evaluator scratch/traces.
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
            self.logits.len() == BYTE_VALUES,
            "expected {BYTE_VALUES} byte logits"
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
    /// input codepoint boundaries alone drive feedback. Malformed bytes are
    /// singleton units; a valid incomplete final prefix is never revealed.
    /// Masked feedback advances the same ticks with neutral 0.5 input.
    pub fn reference_inputs(
        &self,
        inputs: &[u8],
        masked_prefix_bytes: usize,
        evolved_authority: bool,
    ) -> Result<CategoricalTrace> {
        self.reference_inputs_with_terminal(inputs, masked_prefix_bytes, evolved_authority)
            .map(|(trace, _)| trace)
    }

    /// The same causal forecasts plus state after the final complete unit.
    /// An incomplete final prefix advances prediction ticks only.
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
        let mut distribution = [0.0; BYTE_VALUES];
        let mut position = 0;
        while position < inputs.len() {
            let (width, complete) = feedback_unit(&inputs[position..]);
            for offset in 0..width {
                if offset != 0 {
                    self.tick(&sources, &mut state, &mut next, 0.5);
                }
                self.commit(&state, &logit_sources, &mut distribution);
                trace.probabilities.extend_from_slice(&distribution);
                trace
                    .authorities
                    .push(authority_value(authority, &state, evolved_authority));
            }
            // No byte in this unit is visible until all its predictions exist.
            for offset in 0..if complete { width } else { 0 } {
                let byte_position = position + offset;
                for shift in (0..8).rev() {
                    let input = if byte_position < masked_prefix_bytes {
                        0.5
                    } else {
                        ((inputs[byte_position] >> shift) & 1) as f32
                    };
                    self.tick(&sources, &mut state, &mut next, input);
                }
            }
            position += width;
        }
        Ok((trace, state))
    }

    fn tick(&self, sources: &[[isize; 2]], state: &mut Vec<f32>, next: &mut Vec<f32>, input: f32) {
        for (i, node) in self.graph.nodes.iter().enumerate() {
            let u = source_value(sources[i][0], state, input);
            let v = source_value(sources[i][1], state, input);
            let f = (1.0 - u) * (1.0 - v) * node.q[0]
                + (1.0 - u) * v * node.q[1]
                + u * (1.0 - v) * node.q[2]
                + u * v * node.q[3];
            next[i] = (1.0 - node.lambda) * state[i] + node.lambda * f;
        }
        std::mem::swap(state, next);
    }

    fn commit(
        &self,
        state: &[f32],
        sources: &[Option<usize>],
        distribution: &mut [f32; BYTE_VALUES],
    ) {
        let mut values = [0.0f64; BYTE_VALUES];
        let mut maximum = f64::NEG_INFINITY;
        for (category, value) in values.iter_mut().enumerate() {
            let logit = self.logits[category];
            let h = sources[category].map_or(0.5, |i| state[i] as f64);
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

/// Return the next feedback unit's width and whether it is complete.
/// Valid final prefixes remain pending; malformed bytes are singleton units.
/// Reject overlong forms, surrogates and values beyond U+10FFFF immediately.
pub fn feedback_unit(bytes: &[u8]) -> (usize, bool) {
    let Some(&first) = bytes.first() else {
        return (0, false);
    };
    let width = match first {
        0x00..=0x7f => return (1, true),
        0xc2..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf4 => 4,
        _ => return (1, true),
    };
    let available = width.min(bytes.len());
    if !bytes[1..available]
        .iter()
        .all(|b| (0x80..=0xbf).contains(b))
    {
        return (1, true);
    }
    if available > 1
        && matches!(
            (first, bytes[1]),
            (0xe0, 0x80..=0x9f) | (0xed, 0xa0..=0xbf) | (0xf0, 0x80..=0x8f) | (0xf4, 0x90..=0xbf)
        )
    {
        return (1, true);
    }
    (available, available == width)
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
            logits: (0..BYTE_VALUES)
                .map(|i| ByteLogit {
                    source: 7,
                    weight: if i == 0 { 1.0 } else { 0.0 },
                    bias: 0.0,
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
        child.logits[BYTE_VALUES - 1].bias = 1.0;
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
    fn predictions_advance_neutrally_then_reveal_the_complete_character() {
        let member = member();
        let left = member.reference_bytes(b"A\xc2\xa2abcd", true).unwrap();
        let right = member.reference_bytes(b"A\xc2\xa3abcd", true).unwrap();
        assert_eq!(
            &left.probabilities[..3 * BYTE_VALUES],
            &right.probabilities[..3 * BYTE_VALUES]
        );
        assert_eq!(&left.authorities[..3], &[0.5, 1.0, 0.5]);
        assert_eq!(&left.authorities[..3], &right.authorities[..3]);
        assert_ne!(
            &left.probabilities[3 * BYTE_VALUES..4 * BYTE_VALUES],
            &right.probabilities[3 * BYTE_VALUES..4 * BYTE_VALUES]
        );
        assert_eq!(left.authorities[3], 0.0);
        assert_eq!(right.authorities[3], 1.0);
        // A different character of the same width cannot affect any of its
        // predictions, not even when its leading byte is different.
        let other = member.reference_bytes(b"A\xdf\xbfabcd", true).unwrap();
        assert_eq!(
            &left.probabilities[..3 * BYTE_VALUES],
            &other.probabilities[..3 * BYTE_VALUES]
        );
    }

    #[test]
    fn pending_prefix_never_enters_state_and_continuations_tick_once() {
        let mut member = member();
        member.graph.nodes[0].initial = 0.125;
        member.graph.nodes[0].lambda = 0.5;
        for (bytes, expected) in [
            (b"\xe2".as_slice(), vec![0.125]),
            (b"\xe2\x82".as_slice(), vec![0.125, 0.3125]),
            (b"\xf0\x90\x80".as_slice(), vec![0.125, 0.3125, 0.40625]),
        ] {
            let (trace, terminal) = member
                .reference_inputs_with_terminal(bytes, 0, true)
                .unwrap();
            assert_eq!(trace.authorities, expected);
            assert_eq!(terminal[0], *expected.last().unwrap());
            let masked = member
                .reference_inputs_with_terminal(bytes, bytes.len(), true)
                .unwrap();
            assert_eq!((trace, terminal), masked);
        }
        let left = member
            .reference_inputs_with_terminal(b"\xe2\x82", 0, true)
            .unwrap();
        let right = member
            .reference_inputs_with_terminal(b"\xef\xbf", 0, true)
            .unwrap();
        assert_eq!(left, right);
        let complete = member.reference_bytes(b"\xf0\x90\x80\x80", true).unwrap();
        assert_eq!(complete.authorities, vec![0.125, 0.3125, 0.40625, 0.453125]);
        let changed = member.reference_bytes(b"\xf4\x8f\xbf\xbf", true).unwrap();
        assert_eq!(complete, changed);
    }

    #[test]
    fn connected_duplication_preserves_predictions_and_allows_specialization() {
        let mut original = member();
        original.graph.nodes[0].q = [0.1, 0.7, 0.4, 0.9];
        original.graph.nodes[0].lambda = 0.375;
        original.graph.nodes[0].initial = 0.25;
        original.graph.nodes[1].sources = [Source::Node(7), Source::Node(7)];
        for head in &mut original.logits {
            head.weight = 0.75;
        }
        original.logits[1].weight = -0.5;
        original.logits[2].source = 18; // A deleted identity must remain neutral.
        let inputs = "Aé€𐍈end".as_bytes();
        let before = original.reference_bytes(inputs, true).unwrap();
        let mut child = original.clone();
        assert!(child.duplicate_node(0, 3));
        assert_eq!(before, child.reference_bytes(inputs, true).unwrap());
        assert_eq!(child.logits[2].source, 18);
        let copy_id = child.graph.nodes[1].id;
        assert!(child.logits.iter().any(|head| head.source == copy_id));
        assert!(child.logits.iter().any(|head| head.source == 7));
        child.graph.nodes[1].q = [0.0; 4];
        child.graph.nodes[1].initial = 0.0;
        assert_ne!(before, child.reference_bytes(inputs, true).unwrap());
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
    fn feedback_scanner_distinguishes_malformed_and_pending_units() {
        for bytes in [
            b"\xc0\x80".as_slice(),
            b"\xe0\x9f\xbf",
            b"\xed\xa0\x80",
            b"\xf0\x8f\xbf\xbf",
            b"\xf4\x90\x80\x80",
            b"\xf5\x80\x80\x80",
            b"\x80",
            b"\xc2A",
        ] {
            assert_eq!(feedback_unit(bytes), (1, true), "{bytes:?}");
        }
        for scalar in [
            "\u{80}",
            "\u{800}",
            "\u{d7ff}",
            "\u{e000}",
            "\u{10000}",
            "\u{10ffff}",
        ] {
            assert_eq!(feedback_unit(scalar.as_bytes()), (scalar.len(), true));
        }
        assert_eq!(feedback_unit(b""), (0, false));
        assert_eq!(feedback_unit(b"\xe2\x82"), (2, false));
        assert_eq!(feedback_unit(b"\xf4\x90"), (1, true));
        assert_eq!(feedback_unit(b"\xe2\x82A"), (1, true));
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
        let mut source_changed = vec![false; BYTE_VALUES];
        let mut weight_changed = vec![false; BYTE_VALUES];
        let mut bias_changed = vec![false; BYTE_VALUES];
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
