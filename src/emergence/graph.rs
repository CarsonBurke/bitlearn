//! Recurrent soft-logic graphs with inherited parameters and life-local state.
//!
//! Initialization is structure-blind: each q and initial h is independently
//! `0.5 + U[-0.01, 0.01)`, lambda is `U[0, 1)`, and the output is uniform
//! over nodes. Source kind is uniform before its address. No circuit is planted.
//! A tick reads only the previous tick's h and the previous target bit (0.5 at
//! reset). All nodes commit synchronously, then the output is scored, then the
//! target becomes the next input. CPU execution is a correctness reference only.

use std::collections::{HashMap, HashSet};

use anyhow::{ensure, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};

use super::Score;
use crate::config::DEFAULT_EPS;
use crate::data::BitSlice;

#[cfg(feature = "cuda")]
#[path = "graph_cuda.rs"]
mod cuda;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Source {
    Node(u64),
    PreviousInput,
    Zero,
    Half,
    One,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Node {
    pub id: u64,
    pub sources: [Source; 2],
    /// Truth-table entries in q00, q01, q10, q11 order.
    pub q: [f32; 4],
    pub lambda: f32,
    pub initial: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Graph {
    pub nodes: Vec<Node>,
    /// A stable ID, not a vector offset. A deleted output reads as 0.5.
    pub output: u64,
    /// Monotone allocator: deleted identities must never be reused.
    pub next_id: u64,
}

/// Maximum graph size admitted by the logical resident-memory accounting.
/// Zero means that even a single node does not fit.
pub fn max_nodes_for_memory(memory_bytes: usize) -> usize {
    memory_bytes.saturating_sub(24) / 58
}

impl Graph {
    pub fn random(rng: &mut impl Rng, n: usize) -> Self {
        let n = n.max(1);
        let mut graph = Self {
            nodes: (0..n)
                .map(|id| Node {
                    id: id as u64,
                    sources: [Source::Half; 2],
                    q: std::array::from_fn(|_| 0.5 + rng.gen_range(-0.01f32..0.01)),
                    lambda: rng.gen_range(0.0f32..1.0),
                    initial: 0.5 + rng.gen_range(-0.01f32..0.01),
                })
                .collect(),
            output: rng.gen_range(0..n) as u64,
            next_id: n as u64,
        };
        for i in 0..n {
            graph.nodes[i].sources = [graph.random_source(rng), graph.random_source(rng)];
        }
        graph
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    /// Logical resident bytes: 24 graph bytes (u64 length, output, next ID),
    /// plus 50 genotype bytes/node (u64 ID, two fixed 9-byte tagged sources,
    /// six f32 parameters) and 8 bytes/node for double-buffered f32 life state.
    /// This excludes allocator/ABI padding, spare capacity, CUDA launch packing,
    /// shared corpus storage and evaluator outputs. Every node is charged,
    /// including disconnected or duplicated nodes.
    pub fn memory_bytes(&self) -> usize {
        24usize.saturating_add(self.nodes.len().saturating_mul(58))
    }

    pub fn validate(&self, max_nodes: usize) -> Result<()> {
        self.validate_nodes(max_nodes)?;
        ensure!(self.output < self.next_id, "output ID was never allocated");
        Ok(())
    }

    /// Collective readouts replace `output`; validate only the recurrent graph.
    pub(super) fn validate_nodes(&self, max_nodes: usize) -> Result<()> {
        ensure!(
            !self.nodes.is_empty(),
            "graph must contain at least one node"
        );
        ensure!(
            self.nodes.len() <= max_nodes,
            "graph exceeds node cap {max_nodes}"
        );
        let mut ids = HashSet::with_capacity(self.nodes.len());
        for node in &self.nodes {
            ensure!(
                node.id < self.next_id,
                "node ID exceeds allocator high-water mark"
            );
            ensure!(ids.insert(node.id), "duplicate node ID {}", node.id);
            for source in node.sources {
                if let Source::Node(id) = source {
                    ensure!(id < self.next_id, "source ID was never allocated");
                }
            }
            ensure!(
                node.q
                    .iter()
                    .chain([&node.lambda, &node.initial])
                    .all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "node parameters must be finite probabilities"
            );
        }
        Ok(())
    }

    fn random_source(&self, rng: &mut impl Rng) -> Source {
        match rng.gen_range(0..3) {
            0 => Source::Node(self.nodes[rng.gen_range(0..self.nodes.len())].id),
            1 => Source::PreviousInput,
            _ => match rng.gen_range(0..3) {
                0 => Source::Zero,
                1 => Source::Half,
                _ => Source::One,
            },
        }
    }

    /// Clone exact dynamics and split consumers between equal-valued identities.
    /// Synchronous recurrence preserves every output until either copy diverges.
    pub fn duplicate_node(&mut self, index: usize, max_nodes: usize) -> bool {
        self.duplicate_node_with_consumers(index, max_nodes, true, std::iter::empty())
    }

    /// The enclosing genome supplies every external read; collective heads
    /// replace the standalone scalar output rather than treating it as active.
    pub(super) fn duplicate_node_with_consumers<'a>(
        &mut self,
        index: usize,
        max_nodes: usize,
        scalar_output: bool,
        consumers: impl Iterator<Item = &'a mut u64>,
    ) -> bool {
        if index >= self.nodes.len() || self.nodes.len() >= max_nodes || self.next_id == u64::MAX {
            return false;
        }
        let mut copy = self.nodes[index].clone();
        let mut split = ConsumerSplit::new(copy.id, self.next_id);
        copy.id = self.next_id;
        self.next_id += 1;
        self.nodes.insert(index + 1, copy);
        for source in self.nodes.iter_mut().flat_map(|node| &mut node.sources) {
            if let Source::Node(id) = source {
                split.redirect(id);
            }
        }
        if scalar_output {
            split.redirect(&mut self.output);
        }
        for id in consumers {
            split.redirect(id);
        }
        true
    }

    /// Surviving IDs never move. Dangling sources and a dangling output resolve
    /// to 0.5, never to a neighboring node. Deletion is not duplication's inverse.
    pub fn delete_node(&mut self, index: usize) -> bool {
        if self.nodes.len() <= 1 || index >= self.nodes.len() {
            return false;
        }
        self.nodes.remove(index);
        true
    }

    /// Stochastic-rounded absolute event count; each event uniformly selects
    /// one of 8 fields/node or the output. Six continuous fields use the VM's
    /// default mutation convention: 25% U[0,1) jumps, otherwise a random-sign
    /// log-uniform [1e-4,1] step reflected into [0,1]. Sources/output rewire.
    /// Independently, length_p gives one equal-probability single-node duplicate
    /// or deletion attempt; attempts at a size boundary are rejected.
    pub fn mutate(
        &mut self,
        rng: &mut impl Rng,
        max_nodes: usize,
        mutation_events: f64,
        length_p: f64,
    ) {
        assert!(mutation_events.is_finite() && mutation_events >= 0.0);
        assert!((0.0..=1.0).contains(&length_p));
        assert!(!self.nodes.is_empty());
        let events =
            mutation_events.floor() as usize + usize::from(rng.gen_bool(mutation_events.fract()));
        for _ in 0..events {
            let readout = self.nodes.len() * 8;
            let field = rng.gen_range(0..readout + 1);
            if field == readout {
                self.output = self.nodes[rng.gen_range(0..self.nodes.len())].id;
            } else {
                self.mutate_node_field(rng, field);
            }
        }
        self.mutate_structure(rng, max_nodes, length_p);
    }

    /// Mutate one of the eight inherited fields per node, excluding readouts.
    pub(super) fn mutate_node_field(&mut self, rng: &mut impl Rng, field: usize) {
        let (i, slot) = (field / 8, field % 8);
        if slot < 2 {
            self.nodes[i].sources[slot] = self.random_source(rng);
        } else {
            let node = &mut self.nodes[i];
            let value = match slot {
                2..=5 => &mut node.q[slot - 2],
                6 => &mut node.lambda,
                _ => &mut node.initial,
            };
            mutate_parameter(rng, value);
        }
    }

    pub(super) fn mutate_structure(&mut self, rng: &mut impl Rng, max_nodes: usize, length_p: f64) {
        if rng.gen_bool(length_p) {
            let i = rng.gen_range(0..self.nodes.len());
            if rng.gen_bool(0.5) {
                self.duplicate_node(i, max_nodes);
            } else {
                self.delete_node(i);
            }
        }
    }
}

/// Alternate matching consumers only; unrelated and dangling IDs stay untouched.
pub(super) struct ConsumerSplit {
    original: u64,
    copy: u64,
    redirect_next: bool,
}

impl ConsumerSplit {
    pub(super) fn new(original: u64, copy: u64) -> Self {
        Self {
            original,
            copy,
            redirect_next: true,
        }
    }

    pub(super) fn redirect(&mut self, id: &mut u64) {
        if *id == self.original {
            if self.redirect_next {
                *id = self.copy;
            }
            self.redirect_next = !self.redirect_next;
        }
    }
}

fn mutate_parameter(rng: &mut impl Rng, value: &mut f32) {
    if rng.gen_bool(0.25) {
        *value = rng.gen_range(0.0f32..1.0);
        return;
    }
    let magnitude = 10f64.powf(-4.0 * rng.gen_range(0.0..1.0));
    let mut v = *value as f64
        + if rng.gen_bool(0.5) {
            magnitude
        } else {
            -magnitude
        };
    if v < 0.0 {
        v = -v;
    } else if v > 1.0 {
        v = 2.0 - v;
    }
    *value = v.clamp(0.0, 1.0) as f32;
}

// Resolved source ABI, shared with eval_graph.cu: nonnegative local node index,
// -1 previous input, -2 zero, -3 neutral/dangling, -4 one.
pub(super) fn resolve(graph: &Graph) -> Result<(Vec<[i32; 2]>, i32)> {
    graph.validate(i32::MAX as usize)?;
    let ids: HashMap<_, _> = graph
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id, i as i32))
        .collect();
    let sources = graph
        .nodes
        .iter()
        .map(|node| {
            node.sources.map(|s| match s {
                Source::Node(id) => ids.get(&id).copied().unwrap_or(-3),
                Source::PreviousInput => -1,
                Source::Zero => -2,
                Source::Half => -3,
                Source::One => -4,
            })
        })
        .collect();
    Ok((sources, ids.get(&graph.output).copied().unwrap_or(-3)))
}

fn source_value(source: i32, state: &[f32], previous: f32) -> f32 {
    match source {
        -1 => previous,
        -2 => 0.0,
        -3 => 0.5,
        -4 => 1.0,
        _ => state[source as usize],
    }
}

fn reference(
    graph: &Graph,
    window: &BitSlice<'_>,
    mask_input: bool,
    input_delay_bits: usize,
    mut trace: Option<&mut Vec<f64>>,
) -> Result<Score> {
    let (sources, output) = resolve(graph)?;
    let mut state: Vec<f32> = graph.nodes.iter().map(|node| node.initial).collect();
    let mut next = vec![0.0; state.len()];
    let mut nll = 0.0;
    for bit in 0..window.n_bits() {
        let previous = if mask_input || bit < input_delay_bits {
            0.5
        } else {
            window.bit(bit - input_delay_bits) as f32
        };
        for (i, node) in graph.nodes.iter().enumerate() {
            let u = source_value(sources[i][0], &state, previous);
            let v = source_value(sources[i][1], &state, previous);
            let f = (1.0 - u) * (1.0 - v) * node.q[0]
                + (1.0 - u) * v * node.q[1]
                + u * (1.0 - v) * node.q[2]
                + u * v * node.q[3];
            next[i] = (1.0 - node.lambda) * state[i] + node.lambda * f;
        }
        std::mem::swap(&mut state, &mut next);
        let p =
            (source_value(output, &state, previous) as f64).clamp(DEFAULT_EPS, 1.0 - DEFAULT_EPS);
        if let Some(trace) = trace.as_deref_mut() {
            trace.push(p);
        }
        let target = window.bit(bit);
        nll += crate::chem::binary_nll_bits(target, p);
    }
    Ok(Score {
        bpb: if window.is_empty() {
            f64::INFINITY
        } else {
            nll / window.n_bytes() as f64
        },
        work: (graph.node_count() as u64)
            .checked_mul(window.n_bits() as u64)
            .ok_or_else(|| anyhow::anyhow!("graph work count overflow"))?,
    })
}

/// CPU next-bit reference (one-bit input delay); production uses evaluate_cuda.
pub fn evaluate_cpu(
    graphs: &[Graph],
    window: &BitSlice<'_>,
    mask_input: bool,
) -> Result<Vec<Score>> {
    graphs
        .iter()
        .map(|graph| reference(graph, window, mask_input, 1, None))
        .collect()
}

/// CPU-reference probabilities after each synchronous commit. Before tick `t`,
/// the sensor reads bit `t - input_delay_bits`, or neutral 0.5 before that source
/// exists (and throughout masked lives). Standalone next-bit graphs use delay 1;
/// categorical collectives have a separate complete-codepoint reference.
pub fn trace_cpu(
    graph: &Graph,
    window: &BitSlice<'_>,
    mask_input: bool,
    input_delay_bits: usize,
) -> Result<Vec<f64>> {
    let mut trace = Vec::with_capacity(window.n_bits());
    reference(
        graph,
        window,
        mask_input,
        input_delay_bits,
        Some(&mut trace),
    )?;
    Ok(trace)
}

/// Device-only batch evaluation. Missing CUDA/PTX, invalid graphs and launch
/// failures are errors; this function never substitutes the CPU reference.
pub fn evaluate_cuda(
    graphs: &[Graph],
    window: &BitSlice<'_>,
    mask_input: bool,
) -> Result<Vec<Score>> {
    #[cfg(feature = "cuda")]
    {
        cuda::evaluate(graphs, window, mask_input)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (graphs, window, mask_input);
        anyhow::bail!("soft-logic graph evaluation requires the cuda feature")
    }
}

/// Device-only full-file evaluation over fresh, independent byte windows.
/// Returns byte-weighted pooled bits/byte per graph in input order, including
/// the short final life. Genotypes are shared across concurrently run lives.
pub fn evaluate_windowed_cuda(
    graphs: &[Graph],
    bytes: &[u8],
    window_bytes: usize,
    mask_input: bool,
) -> Result<Vec<f64>> {
    ensure!(window_bytes > 0, "graph life window must contain bytes");
    ensure!(
        !bytes.is_empty(),
        "graph evaluation file must contain bytes"
    );
    #[cfg(feature = "cuda")]
    {
        cuda::evaluate_windowed(graphs, bytes, window_bytes, mask_input)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (graphs, mask_input);
        anyhow::bail!("soft-logic graph evaluation requires the cuda feature")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    #[test]
    fn input_source_kind_does_not_depend_on_graph_size() {
        fn kind(source: Source) -> i32 {
            match source {
                Source::Node(_) => 0,
                Source::PreviousInput => 1,
                _ => 2,
            }
        }
        let small = Graph::random(&mut StdRng::seed_from_u64(9), 1);
        let large = Graph::random(&mut StdRng::seed_from_u64(10), 1024);
        for seed in 0..128 {
            let mut expected_rng = StdRng::seed_from_u64(seed);
            let expected = expected_rng.gen_range(0..3);
            assert_eq!(
                kind(small.random_source(&mut StdRng::seed_from_u64(seed))),
                expected
            );
            assert_eq!(
                kind(large.random_source(&mut StdRng::seed_from_u64(seed))),
                expected
            );
        }
    }
}
