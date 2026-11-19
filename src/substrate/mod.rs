//! Evolved Boolean programs over writable memory and causal prediction feedback.
//!
//! Three-input truth tables include NAND, so scalable acyclic programs represent
//! every finite Boolean state/feedback transition. This is a digital computation
//! prior, not a supplied optimizer or evidence that evolution discovers learning.
use anyhow::{ensure, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod diagnostics;
pub mod runner;
pub mod tensorboard;
pub mod viewer;

pub const MODEL: &str = "boolean-feedback-v1";

/// Resource limits, not a prescribed learner architecture. Prediction precision
/// is a run-level encoding choice; gates and memory scale independently.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Layout {
    pub gates: usize,
    pub state_bits: usize,
    pub prediction_bits: u32,
}

impl Layout {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.gates > 0, "gates must be positive");
        ensure!(self.state_bits > 0, "state-bits must be positive");
        ensure!(
            (1..=31).contains(&self.prediction_bits),
            "prediction-bits must be in 1..=31"
        );
        let wires = self
            .state_bits
            .checked_add(self.port_count())
            .and_then(|n| n.checked_add(self.gates));
        ensure!(
            wires.is_some_and(|n| n <= u32::MAX as usize
                && n.checked_mul(4)
                    .is_some_and(|bytes| bytes <= isize::MAX as usize)),
            "circuit exceeds supported wire addressing"
        );
        Ok(())
    }

    pub fn port_count(&self) -> usize {
        2 * self.prediction_bits as usize + 6
    }
    pub fn input_count(&self) -> usize {
        self.state_bits + self.port_count()
    }
    pub fn wire_count(&self) -> usize {
        self.input_count() + self.gates
    }
    pub fn prediction_mask(&self) -> u32 {
        (1u32 << self.prediction_bits) - 1
    }
}

/// Bit k of table is the output for k = a | b<<1 | c<<2.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gate {
    pub sources: [u32; 3],
    pub table: u8,
}

/// Wiring and birth state are inherited; acquired state is never copied at birth.
/// Every gate reads memory, feedback ports, or earlier gates. Memory-write and
/// prediction wires can read any circuit wire and are committed simultaneously.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Genome {
    pub gates: Vec<Gate>,
    pub initial_state: Vec<u8>,
    pub next_state: Vec<u32>,
    pub outputs: Vec<u32>,
    pub initial_prediction: u32,
}

impl Genome {
    pub fn initial(&self) -> State {
        State {
            bits: self.initial_state.clone(),
            prediction: self.initial_prediction,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct State {
    pub bits: Vec<u8>,
    pub prediction: u32,
}

pub fn validate_genome(layout: &Layout, genome: &Genome) -> Result<()> {
    layout.validate()?;
    ensure!(
        genome.gates.len() == layout.gates,
        "gate count disagrees with layout"
    );
    ensure!(
        genome.initial_state.len() == layout.state_bits
            && genome.next_state.len() == layout.state_bits,
        "memory size disagrees with layout"
    );
    ensure!(
        genome.initial_state.iter().all(|&b| b <= 1),
        "initial memory must contain bits"
    );
    ensure!(
        genome.initial_prediction <= layout.prediction_mask(),
        "initial prediction exceeds encoding precision"
    );
    ensure!(
        genome.outputs.len() == layout.prediction_bits as usize,
        "output width disagrees with layout"
    );
    for (index, gate) in genome.gates.iter().enumerate() {
        ensure!(
            gate.sources
                .iter()
                .all(|&source| (source as usize) < layout.input_count() + index),
            "gate {index} reads a future or invalid wire"
        );
    }
    ensure!(
        genome
            .next_state
            .iter()
            .chain(&genome.outputs)
            .all(|&source| (source as usize) < layout.wire_count()),
        "memory/output routing reads an invalid wire"
    );
    Ok(())
}

pub fn validate_state(layout: &Layout, state: &State) -> Result<()> {
    layout.validate()?;
    ensure!(
        state.bits.len() == layout.state_bits && state.bits.iter().all(|&bit| bit <= 1),
        "state must contain exactly state-bits binary values"
    );
    ensure!(
        state.prediction <= layout.prediction_mask(),
        "prediction exceeds encoding precision"
    );
    Ok(())
}

/// Corpus-blind random wiring, truth tables, initial memory and output code.
/// No task-solving circuit or learning rule is supplied by initialization.
pub fn sample_genome<R: Rng + ?Sized>(layout: &Layout, rng: &mut R) -> Genome {
    Genome {
        gates: (0..layout.gates)
            .map(|index| Gate {
                sources: std::array::from_fn(|_| {
                    rng.gen_range(0..(layout.input_count() + index) as u32)
                }),
                table: rng.gen(),
            })
            .collect(),
        initial_state: (0..layout.state_bits)
            .map(|_| rng.gen_range(0..=1))
            .collect(),
        next_state: (0..layout.state_bits)
            .map(|_| rng.gen_range(0..layout.wire_count() as u32))
            .collect(),
        outputs: (0..layout.prediction_bits)
            .map(|_| rng.gen_range(0..layout.wire_count() as u32))
            .collect(),
        initial_prediction: rng.gen_range(0..=layout.prediction_mask()),
    }
}

/// One birth mutation event, exactly as the evolve loop applies it: the six
/// kinds and their discrete locations are uniform. Source bounds preserve
/// the DAG; rerouting can select the existing wire. Exposed so diagnostic
/// probes measure the real birth operator rather than a copy of it.
pub fn apply_mutation_event<R: Rng + ?Sized>(layout: &Layout, genome: &mut Genome, rng: &mut R) {
    match rng.gen_range(0..6) {
        0 => {
            let gate = rng.gen_range(0..layout.gates);
            let input = rng.gen_range(0..3);
            genome.gates[gate].sources[input] =
                rng.gen_range(0..layout.input_count() + gate) as u32;
        }
        1 => {
            let gate = rng.gen_range(0..layout.gates);
            genome.gates[gate].table ^= 1u8 << rng.gen_range(0..8);
        }
        2 => {
            let bit = rng.gen_range(0..layout.state_bits);
            genome.initial_state[bit] ^= 1;
        }
        3 => {
            let bit = rng.gen_range(0..layout.state_bits);
            genome.next_state[bit] = rng.gen_range(0..layout.wire_count()) as u32;
        }
        4 => {
            let bit = rng.gen_range(0..layout.prediction_bits) as usize;
            genome.outputs[bit] = rng.gen_range(0..layout.wire_count()) as u32;
        }
        5 => {
            genome.initial_prediction ^= 1u32 << rng.gen_range(0..layout.prediction_bits);
        }
        _ => unreachable!(),
    }
}

/// A uniform random permutation of the byte alphabet.
///
/// Relabeling a life's bytes by such a permutation preserves every
/// byte-sequence statistic up to isomorphism (entropy, order-k structure,
/// repetition), while destroying the identity of every byte value. A
/// predictor fitted across lives therefore cannot transfer; only state
/// acquired *within* the life can exploit the structure. This is an
/// environment prior aimed at selecting for acquisition itself, disclosed
/// as such; it supplies no architecture, estimator, or update rule.
pub fn byte_permutation<R: Rng + ?Sized>(rng: &mut R) -> [u8; 256] {
    let mut perm: [u8; 256] = std::array::from_fn(|i| i as u8);
    for i in (1..256).rev() {
        perm.swap(i, rng.gen_range(0..=i));
    }
    perm
}

/// Apply a byte-alphabet permutation to a whole life.
pub fn relabel_bytes(bytes: &[u8], perm: &[u8; 256]) -> Vec<u8> {
    bytes.iter().map(|&b| perm[b as usize]).collect()
}

/// Midpoint encoding supplies finite support without clipping a learner's output.
pub fn probability(layout: &Layout, prediction: u32) -> f64 {
    (prediction as f64 + 0.5) / (1u64 << layout.prediction_bits) as f64
}

/// Ports: zero, one, valid, revealed outcome, B prediction bits, B+2 residual
/// bits, all little-endian. Residual is signed two's complement and represents
/// (outcome - p) * 2^(B+1) exactly. Score targets never enter this function.
/// Neutral feedback removes the entire experience, not merely the outcome bit.
pub fn fill_feedback(
    layout: &Layout,
    ports: &mut [u8],
    prediction: u32,
    outcome: bool,
    valid: bool,
) {
    debug_assert_eq!(ports.len(), layout.port_count());
    ports.fill(0);
    ports[1] = 1;
    if !valid {
        return;
    }
    ports[2] = 1;
    ports[3] = u8::from(outcome);
    let bits = layout.prediction_bits as usize;
    for bit in 0..bits {
        ports[4 + bit] = ((prediction >> bit) & 1) as u8;
    }
    let residual = ((outcome as i64) << (bits + 1)) - (2 * prediction as i64 + 1);
    for bit in 0..bits + 2 {
        ports[4 + bits + bit] = ((residual >> bit) & 1) as u8;
    }
}

/// Parallel levels preserve the serial topological semantics. A source gate
/// must have completed in a strictly earlier level; independent gates may share
/// a level regardless of their original positions in the genome.
pub fn circuit_levels(layout: &Layout, genome: &Genome) -> Result<Vec<Vec<usize>>> {
    validate_genome(layout, genome)?;
    let mut depths = vec![0usize; layout.gates];
    let mut levels: Vec<Vec<usize>> = Vec::new();
    for (index, gate) in genome.gates.iter().enumerate() {
        let depth = gate
            .sources
            .iter()
            .filter_map(|&wire| {
                (wire as usize)
                    .checked_sub(layout.input_count())
                    .map(|gate| depths[gate] + 1)
            })
            .max()
            .unwrap_or(0);
        depths[index] = depth;
        if levels.len() <= depth {
            levels.resize_with(depth + 1, Vec::new);
        }
        levels[depth].push(index);
    }
    Ok(levels)
}

fn transition(
    layout: &Layout,
    genome: &Genome,
    state: &mut State,
    outcome: bool,
    valid: bool,
    wires: &mut [u8],
) {
    wires[..layout.state_bits].copy_from_slice(&state.bits);
    fill_feedback(
        layout,
        &mut wires[layout.state_bits..layout.input_count()],
        state.prediction,
        outcome,
        valid,
    );
    for (index, gate) in genome.gates.iter().enumerate() {
        let [a, b, c] = gate.sources;
        let row = wires[a as usize] | (wires[b as usize] << 1) | (wires[c as usize] << 2);
        wires[layout.input_count() + index] = (gate.table >> row) & 1;
    }
    // Read the immutable wire arena, not partially updated state. This also
    // makes direct memory permutations and outputs of OLD memory well-defined.
    for (bit, &source) in state.bits.iter_mut().zip(&genome.next_state) {
        *bit = wires[source as usize];
    }
    state.prediction = genome
        .outputs
        .iter()
        .enumerate()
        .fold(0, |code, (bit, &source)| {
            code | ((wires[source as usize] as u32) << bit)
        });
}

/// Correctness oracle and small constructive witnesses, never production inference.
pub fn transition_reference(
    layout: &Layout,
    genome: &Genome,
    state: &mut State,
    outcome: bool,
    valid: bool,
) -> Result<()> {
    validate_genome(layout, genome)?;
    validate_state(layout, state)?;
    let mut wires = vec![0u8; layout.wire_count()];
    transition(layout, genome, state, outcome, valid, &mut wires);
    Ok(())
}

#[derive(Clone, Debug)]
pub struct ScoreRequest {
    pub neutral_prefix_bits: usize,
    pub score_start_bit: usize,
    pub score_end_bit: usize,
    pub capture_terminal: bool,
}

impl ScoreRequest {
    pub fn validate(&self, layout: &Layout, inputs: &[u8], targets: &[u8]) -> Result<()> {
        layout.validate()?;
        ensure!(
            !inputs.is_empty() && inputs.len() == targets.len(),
            "input and target byte lengths must agree and be nonzero"
        );
        let bits = inputs
            .len()
            .checked_mul(8)
            .ok_or_else(|| anyhow::anyhow!("bit count overflow"))?;
        ensure!(
            self.score_start_bit < self.score_end_bit && self.score_end_bit <= bits,
            "invalid scored bit interval"
        );
        ensure!(
            self.neutral_prefix_bits <= bits,
            "neutral prefix exceeds input"
        );
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct BatchScore {
    pub loss_bits: Vec<f64>,
    pub terminal: Option<Vec<State>>,
}

/// Predict, score, reveal, then execute the inherited memory/prediction update.
/// Each call is a fresh life. Replacing score targets cannot change its state.
pub fn score_reference(
    layout: &Layout,
    genome: &Genome,
    inputs: &[u8],
    targets: &[u8],
    request: &ScoreRequest,
) -> Result<(f64, State)> {
    validate_genome(layout, genome)?;
    request.validate(layout, inputs, targets)?;
    let mut state = genome.initial();
    let mut wires = vec![0u8; layout.wire_count()];
    let mut loss = 0.0;
    for bit in 0..inputs.len() * 8 {
        if (request.score_start_bit..request.score_end_bit).contains(&bit) {
            let p = probability(layout, state.prediction);
            let target = (targets[bit / 8] >> (7 - bit % 8)) & 1;
            loss -= if target == 1 {
                p.log2()
            } else {
                (1.0 - p).log2()
            };
        }
        let outcome = (inputs[bit / 8] >> (7 - bit % 8)) & 1 != 0;
        transition(
            layout,
            genome,
            &mut state,
            outcome,
            bit >= request.neutral_prefix_bits,
            &mut wires,
        );
    }
    Ok((loss, state))
}
