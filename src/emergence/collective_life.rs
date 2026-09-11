//! Inherited recurrent lifecycle control. CPU ticks are correctness references;
//! production policy inference and action decoding run on CUDA.
use anyhow::{ensure, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use super::collective_genome::Member;

pub const SENSOR_COUNT: usize = 6;
pub const CONTROL_COUNT: usize = 7;
pub const MAX_LIFE_NODES: usize = 32;
pub const MAX_MUTATION_EVENTS: f64 = 64.0;
pub const MAX_BIRTH_ATTEMPTS: usize = 64;

// Three u64 headers (node length, next ID, head length), seven 17-byte
// heads (tagged source + two f32 alleles), seven f64 actions and six sensors.
const LIFE_FIXED_BYTES: usize = 24 + CONTROL_COUNT * (17 + 8) + SENSOR_COUNT * 4;
// ID, two 9-byte tagged sources, six f32 alleles, double-buffered f32 state.
const LIFE_NODE_BYTES: usize = 8 + 2 * 9 + 6 * 4 + 2 * 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum Sensor {
    Age = 0,
    SinceBirth = 1,
    Advantage = 2,
    Rank = 3,
    Population = 4,
    Births = 5,
}

impl Sensor {
    pub const fn index(self) -> usize {
        self as usize
    }
}

const SENSORS: [Sensor; SENSOR_COUNT] = [
    Sensor::Age,
    Sensor::SinceBirth,
    Sensor::Advantage,
    Sensor::Rank,
    Sensor::Population,
    Sensor::Births,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum LifeSource {
    Node(u64),
    Predictor(u64),
    Sensor(Sensor),
    Zero,
    Half,
    One,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LifeNode {
    pub id: u64,
    pub sources: [LifeSource; 2],
    pub q: [f32; 4],
    pub lambda: f32,
    pub initial: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LifeHead {
    pub source: LifeSource,
    pub weight: f32,
    pub bias: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LifeGenome {
    pub nodes: Vec<LifeNode>,
    pub next_id: u64,
    pub heads: Vec<LifeHead>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LifeActions {
    pub birth_weight: f64,
    pub mutation_events: f64,
    pub structural_probability: f64,
    pub death_probability: f64,
    pub maturity: f64,
    pub cooldown: f64,
    pub birth_phase: f64,
}

impl LifeActions {
    pub fn from_raw(raw: [f64; CONTROL_COUNT]) -> Self {
        Self::from_values([
            0.5 + sigmoid(raw[0]),
            MAX_MUTATION_EVENTS * sigmoid(raw[1]),
            sigmoid(raw[2]),
            sigmoid(raw[3]),
            softplus(raw[4]),
            softplus(raw[5]),
            sigmoid(raw[6]),
        ])
    }

    /// Construct from already decoded device output, without decoding twice.
    pub fn from_values(values: [f64; CONTROL_COUNT]) -> Self {
        Self {
            birth_weight: values[0],
            mutation_events: values[1],
            structural_probability: values[2],
            death_probability: values[3],
            maturity: values[4],
            cooldown: values[5],
            birth_phase: values[6],
        }
    }

    pub fn values(self) -> [f64; CONTROL_COUNT] {
        [
            self.birth_weight,
            self.mutation_events,
            self.structural_probability,
            self.death_probability,
            self.maturity,
            self.cooldown,
            self.birth_phase,
        ]
    }

    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.values().iter().all(|x| x.is_finite()),
            "lifecycle actions must be finite"
        );
        for probability in [
            self.structural_probability,
            self.death_probability,
            self.birth_phase,
        ] {
            ensure!(
                (0.0..=1.0).contains(&probability),
                "lifecycle probability outside [0,1]"
            );
        }
        ensure!(
            (0.5..=1.5).contains(&self.birth_weight),
            "invalid birth weight"
        );
        ensure!(
            (0.0..=MAX_MUTATION_EVENTS).contains(&self.mutation_events),
            "invalid mutation event count"
        );
        ensure!(
            self.maturity >= 0.0 && self.cooldown >= 0.0,
            "negative lifecycle interval"
        );
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LifeOutput {
    pub state: Vec<f32>,
    pub actions: LifeActions,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EcologicalGenome {
    pub predictor: Member,
    pub life: LifeGenome,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct MutationReport {
    pub events: usize,
    pub body_nodes_before: usize,
    pub body_nodes_after: usize,
    pub life_nodes_before: usize,
    pub life_nodes_after: usize,
}

impl EcologicalGenome {
    pub fn random(
        rng: &mut impl Rng,
        authority_rng: &mut impl Rng,
        body_nodes: usize,
        life_nodes: usize,
    ) -> Self {
        assert!((1..=MAX_LIFE_NODES).contains(&life_nodes));
        let predictor = Member::random(rng, authority_rng, body_nodes);
        let life = LifeGenome::random(rng, &predictor, life_nodes);
        Self { predictor, life }
    }

    /// One stochastic-rounded dose, uniformly routed over all inherited fields.
    /// Independent structural attempts on each graph can change either or both.
    pub fn mutate(
        &mut self,
        rng: &mut impl Rng,
        max_body_nodes: usize,
        events: f64,
        length_p: f64,
    ) -> MutationReport {
        assert!(events.is_finite() && (0.0..=MAX_MUTATION_EVENTS).contains(&events));
        assert!((0.0..=1.0).contains(&length_p));
        assert!(!self.predictor.graph.nodes.is_empty());
        assert!(self.predictor.node_count() <= max_body_nodes);
        assert!((1..=MAX_LIFE_NODES).contains(&self.life.nodes.len()));
        assert_eq!(self.life.heads.len(), CONTROL_COUNT);
        let count = events.floor() as usize + usize::from(rng.gen_bool(events.fract()));
        let mut report = MutationReport {
            events: count,
            body_nodes_before: self.predictor.node_count(),
            body_nodes_after: 0,
            life_nodes_before: self.life.nodes.len(),
            life_nodes_after: 0,
        };
        let body_fields = self.predictor.node_count() * 8 + self.predictor.logits.len() * 3 + 1;
        let life_fields = self.life.nodes.len() * 8 + CONTROL_COUNT * 3;
        for _ in 0..count {
            let field = rng.gen_range(0..body_fields + life_fields);
            if field < body_fields {
                self.predictor.mutate(rng, max_body_nodes, 1.0, 0.0);
            } else {
                self.life
                    .mutate_field(rng, &self.predictor, field - body_fields);
            }
        }
        if rng.gen_bool(length_p) {
            let index = rng.gen_range(0..self.predictor.node_count());
            if rng.gen_bool(0.5) {
                self.duplicate_predictor_node(index, max_body_nodes);
            } else {
                self.predictor.graph.delete_node(index);
            }
        }
        if rng.gen_bool(length_p) {
            let index = rng.gen_range(0..self.life.nodes.len());
            if rng.gen_bool(0.5) {
                self.life.duplicate_node(index);
            } else {
                self.life.delete_node(index);
            }
        }
        report.body_nodes_after = self.predictor.node_count();
        report.life_nodes_after = self.life.nodes.len();
        report
    }

    /// Split all predictor consumers, including controller inputs and heads.
    pub fn duplicate_predictor_node(&mut self, index: usize, max_nodes: usize) -> bool {
        let consumers = self
            .life
            .nodes
            .iter_mut()
            .flat_map(|node| &mut node.sources)
            .chain(self.life.heads.iter_mut().map(|head| &mut head.source))
            .filter_map(|source| match source {
                LifeSource::Predictor(id) => Some(id),
                _ => None,
            });
        self.predictor
            .duplicate_node_with_consumers(index, max_nodes, consumers)
    }

    pub fn memory_bytes(&self) -> usize {
        self.predictor
            .memory_bytes()
            .saturating_add(self.life.memory_bytes())
    }

    pub fn validate(&self, max_body_nodes: usize, memory_bytes: usize) -> Result<()> {
        self.predictor.validate(max_body_nodes)?;
        self.life.validate(&self.predictor)?;
        ensure!(
            self.memory_bytes() <= memory_bytes,
            "ecological genome exceeds memory cap {memory_bytes}"
        );
        Ok(())
    }

    /// Reserve the largest controller, so later structural mutation cannot
    /// exceed the same memory cap even when the initial controller is smaller.
    pub fn max_body_nodes_for_memory(memory_bytes: usize) -> usize {
        Member::max_nodes_for_memory(
            memory_bytes.saturating_sub(LIFE_FIXED_BYTES + MAX_LIFE_NODES * LIFE_NODE_BYTES),
        )
    }
}

impl LifeGenome {
    fn random(rng: &mut impl Rng, predictor: &Member, count: usize) -> Self {
        let mut life = Self {
            nodes: (0..count)
                .map(|id| LifeNode {
                    id: id as u64,
                    sources: [LifeSource::Half; 2],
                    q: std::array::from_fn(|_| 0.5 + rng.gen_range(-0.01f32..0.01)),
                    lambda: rng.gen_range(0.0f32..1.0),
                    initial: 0.5 + rng.gen_range(-0.01f32..0.01),
                })
                .collect(),
            next_id: count as u64,
            heads: Vec::with_capacity(CONTROL_COUNT),
        };
        for i in 0..count {
            life.nodes[i].sources = [
                life.random_source(rng, predictor),
                life.random_source(rng, predictor),
            ];
        }
        // These are inherited, mutable raw offsets, not conditional policies.
        let offsets = [
            logit(0.5),
            logit(2.0 / MAX_MUTATION_EVENTS),
            logit(0.02),
            logit(0.001),
            1.0f64.exp_m1().ln(),
            1.0f64.exp_m1().ln(),
            logit(0.5),
        ];
        for offset in offsets {
            life.heads.push(LifeHead {
                source: life.random_source(rng, predictor),
                weight: rng.gen_range(-0.25f32..0.25),
                bias: (offset + rng.gen_range(-0.25f64..0.25)) as f32,
            });
        }
        life
    }

    pub fn initial_state(&self) -> Vec<f32> {
        self.nodes.iter().map(|node| node.initial).collect()
    }

    /// Logical resident memory excludes allocator padding and backend packing.
    pub fn memory_bytes(&self) -> usize {
        // Use the actual head length so malformed/oversized genomes are not
        // undercharged even before validation rejects their shape.
        24usize
            .saturating_add(self.nodes.len().saturating_mul(LIFE_NODE_BYTES))
            .saturating_add(self.heads.len().saturating_mul(17 + 8))
            .saturating_add(SENSOR_COUNT * 4)
    }

    pub fn validate(&self, predictor: &Member) -> Result<()> {
        self.validate_without_predictor()?;
        for source in self
            .nodes
            .iter()
            .flat_map(|node| node.sources)
            .chain(self.heads.iter().map(|head| head.source))
        {
            if let LifeSource::Predictor(id) = source {
                ensure!(
                    id < predictor.graph.next_id,
                    "predictor source ID was never allocated"
                );
            }
        }
        Ok(())
    }

    /// Device callers also use this when terminal predictor observations are
    /// absent. Whole-genome validation still checks that namespace's high-water mark.
    pub(super) fn validate_without_predictor(&self) -> Result<()> {
        ensure!(
            (1..=MAX_LIFE_NODES).contains(&self.nodes.len()),
            "lifecycle node count outside 1..={MAX_LIFE_NODES}"
        );
        ensure!(
            self.heads.len() == CONTROL_COUNT,
            "expected {CONTROL_COUNT} lifecycle heads"
        );
        let mut ids = HashSet::with_capacity(self.nodes.len());
        for node in &self.nodes {
            ensure!(
                node.id < self.next_id,
                "lifecycle node ID exceeds allocator high-water mark"
            );
            ensure!(
                ids.insert(node.id),
                "duplicate lifecycle node ID {}",
                node.id
            );
            ensure!(
                node.q
                    .iter()
                    .chain([&node.lambda, &node.initial])
                    .all(|v| probability(*v)),
                "lifecycle node parameters must be finite probabilities"
            );
        }
        for source in self
            .nodes
            .iter()
            .flat_map(|node| node.sources)
            .chain(self.heads.iter().map(|head| head.source))
        {
            if let LifeSource::Node(id) = source {
                ensure!(id < self.next_id, "lifecycle source ID was never allocated");
            }
        }
        ensure!(
            self.heads
                .iter()
                .all(|head| head.weight.is_finite() && head.bias.is_finite()),
            "lifecycle head parameters must be finite"
        );
        Ok(())
    }

    /// Clone equal-valued dynamics and split recurrent and head consumers.
    /// Monotone identities cannot revive a dangling source after deletion.
    pub fn duplicate_node(&mut self, index: usize) -> bool {
        if index >= self.nodes.len()
            || self.nodes.len() >= MAX_LIFE_NODES
            || self.next_id == u64::MAX
        {
            return false;
        }
        let mut copy = self.nodes[index].clone();
        let mut split = super::graph::ConsumerSplit::new(copy.id, self.next_id);
        copy.id = self.next_id;
        self.next_id += 1;
        self.nodes.insert(index + 1, copy);
        for source in self
            .nodes
            .iter_mut()
            .flat_map(|node| &mut node.sources)
            .chain(self.heads.iter_mut().map(|head| &mut head.source))
        {
            if let LifeSource::Node(id) = source {
                split.redirect(id);
            }
        }
        true
    }

    pub fn delete_node(&mut self, index: usize) -> bool {
        if self.nodes.len() <= 1 || index >= self.nodes.len() {
            return false;
        }
        self.nodes.remove(index);
        true
    }

    /// One synchronous unfused f32 tick, then f64 heads from the updated state.
    /// Missing/deleted predictor state reads neutral, not genetic initial state.
    pub fn reference_tick(
        &self,
        state: &[f32],
        sensors: &[f32; SENSOR_COUNT],
        predictor: &Member,
        predictor_state: Option<&[f32]>,
    ) -> Result<LifeOutput> {
        predictor.validate(usize::MAX)?;
        self.validate(predictor)?;
        ensure!(
            state.len() == self.nodes.len(),
            "lifecycle state length mismatch"
        );
        // Unfused f32 interpolation can overshoot the unit interval by rounding;
        // dynamic state is finite machine state, not a bounded genetic allele.
        ensure!(
            state.iter().all(|v| v.is_finite()),
            "lifecycle state must be finite"
        );
        ensure!(
            sensors.iter().copied().all(probability),
            "lifecycle sensors must contain finite probabilities"
        );
        if let Some(body) = predictor_state {
            ensure!(
                body.len() == predictor.node_count(),
                "predictor state length mismatch"
            );
            ensure!(
                body.iter().all(|v| v.is_finite()),
                "predictor state must be finite"
            );
        }
        let resolve = |source: LifeSource, current: &[f32]| -> f32 {
            match source {
                LifeSource::Node(id) => self
                    .nodes
                    .iter()
                    .position(|n| n.id == id)
                    .map_or(0.5, |i| current[i]),
                LifeSource::Predictor(id) => predictor_state
                    .and_then(|body| {
                        predictor
                            .graph
                            .nodes
                            .iter()
                            .position(|n| n.id == id)
                            .map(|i| body[i])
                    })
                    .unwrap_or(0.5),
                LifeSource::Sensor(sensor) => sensors[sensor.index()],
                LifeSource::Zero => 0.0,
                LifeSource::Half => 0.5,
                LifeSource::One => 1.0,
            }
        };
        let next: Vec<f32> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(i, node)| {
                let u = resolve(node.sources[0], state);
                let v = resolve(node.sources[1], state);
                let f = (1.0 - u) * (1.0 - v) * node.q[0]
                    + (1.0 - u) * v * node.q[1]
                    + u * (1.0 - v) * node.q[2]
                    + u * v * node.q[3];
                (1.0 - node.lambda) * state[i] + node.lambda * f
            })
            .collect();
        let raw = std::array::from_fn(|i| {
            let head = self.heads[i];
            head.bias as f64 + head.weight as f64 * (2.0 * resolve(head.source, &next) as f64 - 1.0)
        });
        let actions = LifeActions::from_raw(raw);
        actions.validate()?;
        Ok(LifeOutput {
            state: next,
            actions,
        })
    }

    fn random_source(&self, rng: &mut impl Rng, predictor: &Member) -> LifeSource {
        match rng.gen_range(0..4) {
            0 => LifeSource::Node(self.nodes[rng.gen_range(0..self.nodes.len())].id),
            1 => LifeSource::Predictor(
                predictor.graph.nodes[rng.gen_range(0..predictor.node_count())].id,
            ),
            2 => LifeSource::Sensor(SENSORS[rng.gen_range(0..SENSOR_COUNT)]),
            _ => match rng.gen_range(0..3) {
                0 => LifeSource::Zero,
                1 => LifeSource::Half,
                _ => LifeSource::One,
            },
        }
    }

    fn mutate_field(&mut self, rng: &mut impl Rng, predictor: &Member, field: usize) {
        let node_fields = self.nodes.len() * 8;
        if field < node_fields {
            let (index, slot) = (field / 8, field % 8);
            if slot < 2 {
                self.nodes[index].sources[slot] = self.random_source(rng, predictor);
            } else {
                let node = &mut self.nodes[index];
                let value = match slot {
                    2..=5 => &mut node.q[slot - 2],
                    6 => &mut node.lambda,
                    _ => &mut node.initial,
                };
                mutate_probability(rng, value);
            }
        } else {
            let field = field - node_fields;
            let index = field / 3;
            match field % 3 {
                0 => self.heads[index].source = self.random_source(rng, predictor),
                1 => mutate_real(rng, &mut self.heads[index].weight),
                _ => mutate_real(rng, &mut self.heads[index].bias),
            }
        }
    }
}

fn probability(value: f32) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

fn softplus(value: f64) -> f64 {
    if value > 0.0 {
        value + (-value).exp().ln_1p()
    } else {
        value.exp().ln_1p()
    }
}

fn logit(probability: f64) -> f64 {
    (probability / (1.0 - probability)).ln()
}

// Same 25% corpus-blind redraw / reflected log-uniform local steps as Graph.
fn mutate_probability(rng: &mut impl Rng, value: &mut f32) {
    if rng.gen_bool(0.25) {
        *value = rng.gen_range(0.0f32..1.0);
        return;
    }
    let magnitude = 10f64.powf(-4.0 * rng.gen_range(0.0..1.0));
    let mut next = *value as f64
        + if rng.gen_bool(0.5) {
            magnitude
        } else {
            -magnitude
        };
    if next < 0.0 {
        next = -next;
    } else if next > 1.0 {
        next = 2.0 - next;
    }
    *value = next.clamp(0.0, 1.0) as f32;
}

// Same signed, unbounded finite readout mutation as Member's byte heads.
fn mutate_real(rng: &mut impl Rng, value: &mut f32) {
    if rng.gen_bool(0.25) {
        *value = rng.gen_range(-1.0f32..1.0);
    } else {
        let magnitude = 10f64.powf(-4.0 * rng.gen_range(0.0..1.0));
        let next = (*value as f64
            + if rng.gen_bool(0.5) {
                magnitude
            } else {
                -magnitude
            }) as f32;
        if next.is_finite() {
            *value = next;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::graph::Source;
    use super::*;
    use rand::{rngs::StdRng, SeedableRng};

    fn genome() -> EcologicalGenome {
        EcologicalGenome::random(
            &mut StdRng::seed_from_u64(11),
            &mut StdRng::seed_from_u64(12),
            2,
            2,
        )
    }

    fn constant_heads(life: &mut LifeGenome, source: LifeSource) {
        life.heads.fill(LifeHead {
            source,
            weight: 1.0,
            bias: 0.0,
        });
    }

    #[test]
    fn synchronous_controller_uses_previous_state_and_heads_use_new_state() {
        let mut genome = genome();
        let life = &mut genome.life;
        life.nodes[0].sources = [LifeSource::Node(1), LifeSource::Half];
        life.nodes[1].sources = [LifeSource::Node(0), LifeSource::Half];
        for node in &mut life.nodes {
            node.q = [0.0, 0.0, 1.0, 1.0];
            node.lambda = 1.0;
        }
        constant_heads(life, LifeSource::Node(0));
        let first = life
            .reference_tick(&[0.0, 1.0], &[0.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        assert_eq!(first.state, [1.0, 0.0]);
        assert_eq!(first.actions.birth_weight, 0.5 + sigmoid(1.0));
        let second = life
            .reference_tick(&first.state, &[0.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        assert_eq!(second.state, [0.0, 1.0]);
        assert_eq!(second.actions.birth_weight, 0.5 + sigmoid(-1.0));
    }

    #[test]
    fn predictor_and_controller_ids_are_separate_and_dangling_ids_stay_neutral() {
        let mut genome = genome();
        for node in &mut genome.life.nodes {
            node.lambda = 0.0;
        }
        constant_heads(&mut genome.life, LifeSource::Node(0));
        genome.life.heads[1].source = LifeSource::Predictor(0);
        genome.life.heads[2].source = LifeSource::Sensor(Sensor::Age);
        let sensors = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let captured = genome
            .life
            .reference_tick(&[0.0, 0.5], &sensors, &genome.predictor, Some(&[1.0, 0.5]))
            .unwrap();
        assert_eq!(captured.actions.birth_weight, 0.5 + sigmoid(-1.0));
        assert_eq!(captured.actions.mutation_events, 64.0 * sigmoid(1.0));
        assert_eq!(captured.actions.structural_probability, sigmoid(1.0));
        let uncaptured = genome
            .life
            .reference_tick(&[0.0, 0.5], &sensors, &genome.predictor, None)
            .unwrap();
        assert_eq!(uncaptured.actions.mutation_events, 32.0);
        assert!(genome.life.delete_node(0));
        assert!(genome.predictor.graph.delete_node(0));
        let deleted = genome
            .life
            .reference_tick(&[0.0], &sensors, &genome.predictor, Some(&[1.0]))
            .unwrap();
        assert_eq!(deleted.actions.birth_weight, 1.0);
        assert_eq!(deleted.actions.mutation_events, 32.0);
        assert!(genome.life.duplicate_node(0));
        assert!(genome.duplicate_predictor_node(0, 2));
        assert_eq!(genome.life.nodes[1].id, 2);
        assert_eq!(genome.predictor.graph.nodes[1].id, 2);
        let duplicated = genome
            .life
            .reference_tick(&[1.0, 1.0], &sensors, &genome.predictor, Some(&[1.0, 1.0]))
            .unwrap();
        assert_eq!(duplicated.actions.birth_weight, 1.0);
        assert_eq!(duplicated.actions.mutation_events, 32.0);
        genome.life.heads[0].source = LifeSource::Node(genome.life.next_id);
        assert!(genome.life.validate(&genome.predictor).is_err());
        genome.life.heads[0].source = LifeSource::Predictor(genome.predictor.graph.next_id);
        assert!(genome.life.validate(&genome.predictor).is_err());
    }

    #[test]
    fn every_control_allele_can_change_behavior() {
        let mut genome = genome();
        constant_heads(&mut genome.life, LifeSource::Half);
        let state = genome.life.initial_state();
        let before = genome
            .life
            .reference_tick(&state, &[0.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        let mut rng = StdRng::seed_from_u64(913);
        for index in 0..CONTROL_COUNT {
            let mut changed = genome.life.clone();
            changed.mutate_field(
                &mut rng,
                &genome.predictor,
                changed.nodes.len() * 8 + index * 3 + 2,
            );
            let after = changed
                .reference_tick(&state, &[0.0; SENSOR_COUNT], &genome.predictor, None)
                .unwrap();
            assert_ne!(
                before.actions.values()[index],
                after.actions.values()[index]
            );
            for other in 0..CONTROL_COUNT {
                if other != index {
                    assert_eq!(
                        before.actions.values()[other],
                        after.actions.values()[other]
                    );
                }
            }
        }
    }

    #[test]
    fn source_and_weight_genes_control_sensor_dependence() {
        let mut genome = genome();
        constant_heads(&mut genome.life, LifeSource::Sensor(Sensor::Advantage));
        let state = genome.life.initial_state();
        let low = genome
            .life
            .reference_tick(&state, &[0.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        let high = genome
            .life
            .reference_tick(&state, &[1.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        assert!(low.actions.birth_weight < high.actions.birth_weight);
        let mut rng = StdRng::seed_from_u64(41);
        let weight_field = genome.life.nodes.len() * 8 + 1;
        genome
            .life
            .mutate_field(&mut rng, &genome.predictor, weight_field);
        let altered = genome
            .life
            .reference_tick(&state, &[1.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        assert_ne!(altered.actions.birth_weight, high.actions.birth_weight);
        genome.life.heads[0].source = LifeSource::Half;
        let low = genome
            .life
            .reference_tick(&state, &[0.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        let high = genome
            .life
            .reference_tick(&state, &[1.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        assert_eq!(low.actions.birth_weight, high.actions.birth_weight);
    }

    #[test]
    fn duplication_preserves_recurrent_actions_and_connects_the_copy() {
        let mut original = genome();
        original.life.nodes[0].sources = [LifeSource::Node(0), LifeSource::Node(1)];
        original.life.nodes[0].initial = 0.125;
        original.life.nodes[1].sources = [LifeSource::Node(0); 2];
        constant_heads(&mut original.life, LifeSource::Node(0));
        let mut child = original.clone();
        assert!(child.life.duplicate_node(0));
        assert_eq!(
            child.memory_bytes(),
            original.memory_bytes() + LIFE_NODE_BYTES
        );
        let mut old_state = original.life.initial_state();
        let mut new_state = child.life.initial_state();
        for tick in 0..16 {
            let sensors = [tick as f32 / 16.0; SENSOR_COUNT];
            let old = original
                .life
                .reference_tick(&old_state, &sensors, &original.predictor, None)
                .unwrap();
            let new = child
                .life
                .reference_tick(&new_state, &sensors, &child.predictor, None)
                .unwrap();
            assert_eq!(old.actions.values(), new.actions.values());
            assert_eq!(old.state[0], new.state[0]);
            assert_eq!(old.state[0], new.state[1]);
            assert_eq!(old.state[1], new.state[2]);
            old_state = old.state;
            new_state = new.state;
        }
        child.life.nodes[1].q = [1.0; 4];
        child.life.nodes[1].lambda = 1.0;
        let old = original
            .life
            .reference_tick(&old_state, &[0.0; SENSOR_COUNT], &original.predictor, None)
            .unwrap();
        let new = child
            .life
            .reference_tick(&new_state, &[0.0; SENSOR_COUNT], &child.predictor, None)
            .unwrap();
        assert_ne!(old.actions.values(), new.actions.values());
        child.life.next_id = u64::MAX;
        assert!(!child.life.duplicate_node(0));
    }

    #[test]
    fn predictor_duplication_distributes_controller_taps_and_heads() {
        let mut original = genome();
        for node in &mut original.predictor.graph.nodes {
            node.sources = [Source::PreviousInput, Source::Half];
            node.q = [0.0, 0.0, 1.0, 1.0];
            node.lambda = 1.0;
        }
        for node in &mut original.life.nodes {
            node.sources = [LifeSource::Predictor(0); 2];
            node.q = [0.0, 0.0, 1.0, 1.0];
            node.lambda = 1.0;
        }
        constant_heads(&mut original.life, LifeSource::Predictor(0));
        original.life.heads[0].source = LifeSource::Node(0);
        let mut child = original.clone();
        assert!(child.duplicate_predictor_node(0, 3));
        let copy_id = child.predictor.graph.nodes[1].id;
        assert!(child
            .life
            .nodes
            .iter()
            .flat_map(|node| node.sources)
            .any(|source| source == LifeSource::Predictor(copy_id)));
        assert!(child
            .life
            .heads
            .iter()
            .any(|head| head.source == LifeSource::Predictor(copy_id)));
        let input = "a€𐍈z".as_bytes();
        let (old_trace, old_body) = original
            .predictor
            .reference_inputs_with_terminal(input, 0, true)
            .unwrap();
        let (new_trace, new_body) = child
            .predictor
            .reference_inputs_with_terminal(input, 0, true)
            .unwrap();
        assert_eq!(old_trace, new_trace);
        let old = original
            .life
            .reference_tick(
                &original.life.initial_state(),
                &[0.5; SENSOR_COUNT],
                &original.predictor,
                Some(&old_body),
            )
            .unwrap();
        let new = child
            .life
            .reference_tick(
                &child.life.initial_state(),
                &[0.5; SENSOR_COUNT],
                &child.predictor,
                Some(&new_body),
            )
            .unwrap();
        assert_eq!(old.state, new.state);
        assert_eq!(old.actions.values(), new.actions.values());
        child.predictor.graph.nodes[1].q = [1.0; 4];
        let (_, new_body) = child
            .predictor
            .reference_inputs_with_terminal(input, 0, true)
            .unwrap();
        let changed = child
            .life
            .reference_tick(
                &child.life.initial_state(),
                &[0.5; SENSOR_COUNT],
                &child.predictor,
                Some(&new_body),
            )
            .unwrap();
        assert_ne!(old.actions.values(), changed.actions.values());
        // Exercise the enclosing mutation route, not just its direct API.
        let mut duplicated = false;
        for seed in 0..32 {
            let mut mutated = original.clone();
            mutated.mutate(&mut StdRng::seed_from_u64(seed), 3, 0.0, 1.0);
            if mutated.predictor.node_count() == 3 {
                let id = original.predictor.graph.next_id;
                // All lifecycle taps name node zero, so only a clone of that
                // node can redirect them. Ignore attempts duplicating node one.
                if mutated.predictor.graph.nodes[1].id == id {
                    assert!(mutated
                        .life
                        .heads
                        .iter()
                        .any(|head| head.source == LifeSource::Predictor(id)));
                    duplicated = true;
                }
            }
        }
        assert!(duplicated);
    }

    #[test]
    fn lifecycle_source_kinds_are_independent_of_both_graph_sizes() {
        fn kind(source: LifeSource) -> i32 {
            match source {
                LifeSource::Node(_) => 0,
                LifeSource::Predictor(_) => 1,
                LifeSource::Sensor(_) => 2,
                _ => 3,
            }
        }
        let small = genome();
        let large = EcologicalGenome::random(
            &mut StdRng::seed_from_u64(51),
            &mut StdRng::seed_from_u64(52),
            1024,
            MAX_LIFE_NODES,
        );
        for seed in 0..128 {
            let expected = StdRng::seed_from_u64(seed).gen_range(0..4);
            for sample in [&small, &large] {
                let source = sample
                    .life
                    .random_source(&mut StdRng::seed_from_u64(seed), &sample.predictor);
                assert_eq!(kind(source), expected);
            }
        }
    }

    #[test]
    fn finite_extreme_heads_decode_without_overflow_and_invalid_inputs_fail() {
        let mut genome = genome();
        genome.life.heads.fill(LifeHead {
            source: LifeSource::One,
            weight: f32::MAX,
            bias: f32::MAX,
        });
        let state = genome.life.initial_state();
        let high = genome
            .life
            .reference_tick(&state, &[0.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        assert_eq!(high.actions.birth_weight, 1.5);
        assert_eq!(high.actions.mutation_events, MAX_MUTATION_EVENTS);
        assert_eq!(high.actions.maturity, 2.0 * f32::MAX as f64);
        for head in &mut genome.life.heads {
            head.weight = -f32::MAX;
            head.bias = -f32::MAX;
        }
        let low = genome
            .life
            .reference_tick(&state, &[0.0; SENSOR_COUNT], &genome.predictor, None)
            .unwrap();
        assert_eq!(low.actions.values(), [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        LifeActions::from_raw([f64::MAX; CONTROL_COUNT])
            .validate()
            .unwrap();
        LifeActions::from_raw([-f64::MAX; CONTROL_COUNT])
            .validate()
            .unwrap();
        assert!(LifeActions::from_raw([f64::NAN; CONTROL_COUNT])
            .validate()
            .is_err());
        let mut invalid = high.actions;
        invalid.mutation_events = 65.0;
        assert!(invalid.validate().is_err());
        for birth_weight in [0.49, 1.51] {
            let mut invalid = high.actions;
            invalid.birth_weight = birth_weight;
            assert!(invalid.validate().is_err());
        }
        assert!(genome
            .life
            .reference_tick(
                &[f32::NAN, 0.5],
                &[0.0; SENSOR_COUNT],
                &genome.predictor,
                None
            )
            .is_err());
        assert!(genome
            .life
            .reference_tick(
                &state,
                &[f32::INFINITY; SENSOR_COUNT],
                &genome.predictor,
                None
            )
            .is_err());
        assert!(genome
            .life
            .reference_tick(
                &state,
                &[0.0; SENSOR_COUNT],
                &genome.predictor,
                Some(&[0.5])
            )
            .is_err());
        genome.life.nodes[0].q[0] = f32::NAN;
        assert!(genome.life.validate(&genome.predictor).is_err());
    }

    #[test]
    fn genetic_initial_state_is_inherited_but_parent_controller_state_is_not() {
        let mut parent = genome();
        for node in &mut parent.life.nodes {
            node.q = [1.0; 4];
            node.lambda = 1.0;
            node.initial = 0.25;
        }
        let living = parent
            .life
            .reference_tick(
                &parent.life.initial_state(),
                &[0.0; SENSOR_COUNT],
                &parent.predictor,
                None,
            )
            .unwrap();
        assert_eq!(living.state, [1.0, 1.0]);
        let mut child = parent.clone();
        child.mutate(&mut StdRng::seed_from_u64(4), 2, 0.0, 0.0);
        assert_eq!(child.life.initial_state(), [0.25, 0.25]);
        child
            .life
            .mutate_field(&mut StdRng::seed_from_u64(8), &child.predictor, 7);
        assert_ne!(
            child.life.initial_state()[0],
            parent.life.initial_state()[0]
        );
        assert_eq!(living.state, [1.0, 1.0]);
    }

    #[test]
    fn mutation_reaches_both_genomes_and_respects_memory_and_node_caps() {
        let memory = 24_000;
        let maximum = EcologicalGenome::max_body_nodes_for_memory(memory);
        let mut genome = EcologicalGenome::random(
            &mut StdRng::seed_from_u64(19),
            &mut StdRng::seed_from_u64(20),
            maximum,
            MAX_LIFE_NODES,
        );
        genome.validate(maximum, memory).unwrap();
        assert!(genome.validate(maximum, genome.memory_bytes() - 1).is_err());
        let original = genome.clone();
        let mut rng = StdRng::seed_from_u64(29);
        for _ in 0..256 {
            let report = genome.mutate(&mut rng, maximum, MAX_MUTATION_EVENTS, 1.0);
            assert_eq!(report.events, 64);
            genome.validate(maximum, memory).unwrap();
        }
        assert_ne!(genome.predictor.logits, original.predictor.logits);
        assert_ne!(genome.life.heads, original.life.heads);
        assert_eq!(EcologicalGenome::max_body_nodes_for_memory(0), 0);
        let one = EcologicalGenome::random(
            &mut StdRng::seed_from_u64(1),
            &mut StdRng::seed_from_u64(2),
            1,
            MAX_LIFE_NODES,
        );
        assert_eq!(
            EcologicalGenome::max_body_nodes_for_memory(one.memory_bytes() - 1),
            0
        );
        assert_eq!(
            EcologicalGenome::max_body_nodes_for_memory(one.memory_bytes()),
            1
        );
        let mut rng = StdRng::seed_from_u64(67);
        let mut counts = [0usize; 2];
        for _ in 0..128 {
            let report = genome.mutate(&mut rng, maximum, 0.5, 0.0);
            counts[report.events] += 1;
        }
        assert!(counts[0] > 0 && counts[1] > 0);
    }

    #[test]
    fn one_event_mutates_at_most_one_inherited_field_without_structure() {
        let mut genome = genome();
        let before = genome.clone();
        let report = genome.mutate(&mut StdRng::seed_from_u64(37), 2, 1.0, 0.0);
        assert_eq!(report.events, 1);
        assert_eq!(report.body_nodes_before, report.body_nodes_after);
        assert_eq!(report.life_nodes_before, report.life_nodes_after);
        let mut differences = usize::from(genome.predictor.authority != before.predictor.authority);
        for (a, b) in genome
            .predictor
            .graph
            .nodes
            .iter()
            .zip(&before.predictor.graph.nodes)
        {
            differences += a
                .sources
                .iter()
                .zip(b.sources)
                .filter(|(x, y)| **x != *y)
                .count();
            differences +=
                a.q.iter()
                    .chain([&a.lambda, &a.initial])
                    .zip(b.q.iter().chain([&b.lambda, &b.initial]))
                    .filter(|(x, y)| x != y)
                    .count();
        }
        for (a, b) in genome.predictor.logits.iter().zip(&before.predictor.logits) {
            differences += usize::from(a.source != b.source)
                + usize::from(a.weight != b.weight)
                + usize::from(a.bias != b.bias);
        }
        for (a, b) in genome.life.nodes.iter().zip(&before.life.nodes) {
            differences += a
                .sources
                .iter()
                .zip(b.sources)
                .filter(|(x, y)| **x != *y)
                .count();
            differences +=
                a.q.iter()
                    .chain([&a.lambda, &a.initial])
                    .zip(b.q.iter().chain([&b.lambda, &b.initial]))
                    .filter(|(x, y)| x != y)
                    .count();
        }
        for (a, b) in genome.life.heads.iter().zip(&before.life.heads) {
            differences += usize::from(a.source != b.source)
                + usize::from(a.weight != b.weight)
                + usize::from(a.bias != b.bias);
        }
        assert!(differences <= 1);
    }

    #[test]
    fn terminal_reference_observes_final_feedback_without_changing_predictions() {
        let mut genome = genome();
        let node = &mut genome.predictor.graph.nodes[0];
        node.sources = [Source::PreviousInput, Source::Half];
        node.q = [0.0, 0.0, 1.0, 1.0];
        node.lambda = 1.0;
        node.initial = 0.25;
        for input in [
            b"".as_slice(),
            b"\0",
            b"\x01",
            "\u{20ac}".as_bytes(),
            "\u{1f600}".as_bytes(),
        ] {
            let old = genome.predictor.reference_inputs(input, 0, true).unwrap();
            let (trace, terminal) = genome
                .predictor
                .reference_inputs_with_terminal(input, 0, true)
                .unwrap();
            assert_eq!(trace, old);
            assert_eq!(
                terminal[0],
                input.last().map_or(0.25, |byte| (byte & 1) as f32)
            );
            let (_, masked) = genome
                .predictor
                .reference_inputs_with_terminal(input, input.len(), true)
                .unwrap();
            assert_eq!(masked[0], if input.is_empty() { 0.25 } else { 0.5 });
        }
    }
}
