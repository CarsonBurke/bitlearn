//! Prediction-driven quota turnover; model execution belongs to CUDA.
use std::{collections::HashSet, sync::Arc};

use anyhow::{ensure, Context, Result};
use rand::{distributions::Open01, Rng};
use serde::{Deserialize, Serialize};

#[cfg(test)]
use super::collective_life::LifeActions;
use super::collective_life::{
    EcologicalGenome, LifeOutput, MutationReport, MAX_BIRTH_ATTEMPTS, MAX_MUTATION_EVENTS,
    SENSOR_COUNT,
};
use crate::rng::stream_rng;

const DEATH_COIN: u64 = 0x4543_0002;
const DEATH_TIME: u64 = 0x4543_0003;
const BIRTH_TIME: u64 = 0x4543_0004;
const MUTATION: u64 = 0x4544_0000;
const COMPETITIVE_DEATH: u64 = 0x4545_0000;
const RANK_PRESSURE: f64 = 4.0;
/// Compulsory independent mortality prevents a birth-suppressed guild becoming immortal.
const BASELINE_DEATH_PROBABILITY: f64 = 0.001;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EcologyConfig {
    pub max_population: usize,
    pub max_body_nodes: usize,
    pub memory_bytes: usize,
    pub window_bytes: usize,
}

impl EcologyConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.max_population > 0, "max_population must be positive");
        ensure!(self.window_bytes > 0, "window_bytes must be positive");
        ensure!(
            self.max_body_nodes > 0
                && self.max_body_nodes
                    <= EcologicalGenome::max_body_nodes_for_memory(self.memory_bytes),
            "body/memory limits cannot accommodate the ecological genome"
        );
        self.max_population
            .checked_mul(MAX_BIRTH_ATTEMPTS + 1)
            .context("event capacity overflow")?;
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Organism {
    pub id: u64,
    pub parent_id: Option<u64>,
    pub genome: EcologicalGenome,
    pub born_at: f64,
    pub last_birth: Option<f64>,
    pub offspring: u64,
    pub controller_state: Vec<f32>,
    /// Last evaluated leave-one-out advantage, in bits per byte. Newborn prior: zero.
    pub last_advantage: f64,
    /// Average tied rank, high is good. Unevaluated newborns and singletons use 0.5.
    pub last_rank: f64,
}

#[derive(Clone, Debug, Default)]
enum Phase {
    #[default]
    Idle,
    Prepared(Arc<()>),
    Evaluated(Arc<()>),
    Failed,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Ecology {
    pub round: u64,
    pub next_id: u64,
    pub organisms: Vec<Organism>,
    #[serde(skip)]
    phase: Phase,
}

/// Move-only receipt. Every resident predicts, in population row order.
#[derive(Debug)]
pub struct RoundPlan {
    pub active_rows: Vec<usize>,
    round: u64,
    token: Arc<()>,
    config: EcologyConfig,
    residents: Vec<u64>,
    next_id: u64,
}

/// Move-only receipt binding evaluated advantages/ranks to this round's residents.
#[derive(Debug)]
pub struct Selection {
    token: Arc<()>,
    round: u64,
    scores: Vec<(f64, f64)>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LifeEvent {
    pub organism_id: u64,
    pub parent_id: Option<u64>,
    pub time: f64,
    pub predictive_advantage: f64,
    pub predictive_rank: f64,
    pub reason: String,
    pub mutation: Option<MutationReport>,
}

impl LifeEvent {
    fn new(organism: &Organism, time: f64, reason: &str) -> Self {
        Self {
            organism_id: organism.id,
            parent_id: organism.parent_id,
            time,
            predictive_advantage: organism.last_advantage,
            predictive_rank: organism.last_rank,
            reason: reason.into(),
            mutation: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoundOutcome {
    pub round: u64,
    pub active: usize,
    pub births: usize,
    pub competitive_deaths: usize,
    pub independent_deaths: usize,
    pub blocked_maturity: usize,
    pub blocked_cooldown: usize,
    pub population_before: usize,
    pub population_after: usize,
    pub events: Vec<LifeEvent>,
}

impl RoundOutcome {
    fn new(round: u64, population: usize) -> Self {
        Self {
            round,
            active: population,
            births: 0,
            competitive_deaths: 0,
            independent_deaths: 0,
            blocked_maturity: 0,
            blocked_cooldown: 0,
            population_before: population,
            population_after: population,
            events: Vec::new(),
        }
    }
}

fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

fn sum(values: impl IntoIterator<Item = f64>) -> f64 {
    let (mut total, mut correction) = (0.0, 0.0);
    for value in values {
        let adjusted = value - correction;
        let next = total + adjusted;
        correction = (next - total) - adjusted;
        total = next;
    }
    total
}

fn ratio(value: f64) -> f32 {
    (value / (1.0 + value)) as f32
}

/// Negative advantages still compete; neither their sign nor magnitude is a gate.
fn ranks(advantages: &[f64]) -> Vec<f64> {
    if advantages.len() <= 1 {
        return vec![0.5; advantages.len()];
    }
    let mut order: Vec<_> = (0..advantages.len()).collect();
    order.sort_unstable_by(|&a, &b| advantages[a].partial_cmp(&advantages[b]).unwrap());
    let mut result = vec![0.0; advantages.len()];
    let mut start = 0;
    while start < order.len() {
        let mut end = start + 1;
        while end < order.len() && advantages[order[end]] == advantages[order[start]] {
            end += 1;
        }
        let rank = (start as f64 + (end - 1) as f64) / (2.0 * (order.len() - 1) as f64);
        for &row in &order[start..end] {
            result[row] = rank;
        }
        start = end;
    }
    result
}

impl Ecology {
    pub fn new(genomes: Vec<EcologicalGenome>, cfg: &EcologyConfig) -> Result<Self> {
        cfg.validate()?;
        ensure!(
            genomes.len() <= cfg.max_population,
            "founders exceed capacity"
        );
        let next_id = u64::try_from(genomes.len()).context("founder ID overflow")?;
        let mut organisms = Vec::with_capacity(genomes.len());
        for (index, genome) in genomes.into_iter().enumerate() {
            genome.validate(cfg.max_body_nodes, cfg.memory_bytes)?;
            organisms.push(Organism {
                id: index as u64,
                parent_id: None,
                controller_state: genome.life.initial_state(),
                genome,
                born_at: 0.0,
                last_birth: None,
                offspring: 0,
                last_advantage: 0.0,
                last_rank: 0.5,
            });
        }
        let ecology = Self {
            round: 0,
            next_id,
            organisms,
            phase: Phase::Idle,
        };
        ecology.validate(cfg)?;
        Ok(ecology)
    }

    /// Only completed boundaries are valid checkpoints. Call before serialization.
    pub fn validate(&self, cfg: &EcologyConfig) -> Result<()> {
        ensure!(
            matches!(self.phase, Phase::Idle),
            "ecology has an incomplete round"
        );
        self.validate_population(cfg, self.round as f64)
    }

    fn validate_population(&self, cfg: &EcologyConfig, latest_time: f64) -> Result<()> {
        cfg.validate()?;
        ensure!(
            self.round <= u32::MAX as u64,
            "ecology round exceeds RNG namespace"
        );
        ensure!(
            self.organisms.len() <= cfg.max_population,
            "population exceeds capacity"
        );
        let mut ids = HashSet::with_capacity(self.organisms.len());
        for organism in &self.organisms {
            ensure!(
                organism.id < self.next_id && ids.insert(organism.id),
                "invalid or duplicate organism ID"
            );
            ensure!(
                organism.parent_id.is_none_or(|id| id < organism.id),
                "invalid parent ID"
            );
            ensure!(
                organism.last_advantage.is_finite()
                    && organism.last_rank.is_finite()
                    && (0.0..=1.0).contains(&organism.last_rank),
                "invalid predictive selection state"
            );
            ensure!(
                nonnegative(organism.born_at) && organism.born_at <= latest_time,
                "invalid organism birth time"
            );
            ensure!(
                organism.last_birth.is_none_or(|time| time.is_finite()
                    && time >= organism.born_at
                    && time <= latest_time),
                "invalid reproduction time"
            );
            ensure!(
                (organism.offspring == 0) == organism.last_birth.is_none()
                    && organism.offspring < self.next_id,
                "invalid reproduction count"
            );
            organism
                .genome
                .validate(cfg.max_body_nodes, cfg.memory_bytes)?;
            ensure!(
                organism.controller_state.len() == organism.genome.life.nodes.len()
                    && organism.controller_state.iter().all(|v| v.is_finite()),
                "invalid persistent controller state"
            );
        }
        Ok(())
    }

    fn check_plan(&self, cfg: &EcologyConfig, plan: &RoundPlan) -> Result<()> {
        ensure!(
            self.round == plan.round && *cfg == plan.config,
            "round/configuration mismatch"
        );
        ensure!(
            plan.active_rows.iter().copied().eq(0..self.organisms.len()),
            "prediction rows changed during round"
        );
        ensure!(
            self.next_id == plan.next_id
                && plan
                    .residents
                    .iter()
                    .copied()
                    .eq(self.organisms.iter().map(|o| o.id)),
            "resident identity changed during round"
        );
        self.validate_population(cfg, self.round as f64)
    }

    pub fn prepare(&mut self, cfg: &EcologyConfig) -> Result<RoundPlan> {
        self.validate(cfg)?;
        ensure!(self.round < u32::MAX as u64, "round namespace exhausted");
        let token = Arc::new(());
        let plan = RoundPlan {
            active_rows: (0..self.organisms.len()).collect(),
            round: self.round,
            token: Arc::clone(&token),
            config: cfg.clone(),
            residents: self.organisms.iter().map(|o| o.id).collect(),
            next_id: self.next_id,
        };
        self.phase = Phase::Prepared(token);
        Ok(plan)
    }

    pub fn record_advantages(
        &mut self,
        cfg: &EcologyConfig,
        plan: &RoundPlan,
        advantages: &[f64],
    ) -> Result<Selection> {
        ensure!(
            matches!(&self.phase, Phase::Prepared(token) if Arc::ptr_eq(token, &plan.token)),
            "selection requires this ecology's prepared round"
        );
        self.check_plan(cfg, plan)?;
        ensure!(
            advantages.len() == plan.active_rows.len() && advantages.iter().all(|v| v.is_finite()),
            "advantages must be finite and aligned with prediction rows"
        );
        let ranks = ranks(advantages);
        let scores: Vec<_> = advantages.iter().copied().zip(ranks).collect();
        for (organism, &(advantage, rank)) in self.organisms.iter_mut().zip(&scores) {
            organism.last_advantage = advantage;
            organism.last_rank = rank;
        }
        self.phase = Phase::Evaluated(Arc::clone(&plan.token));
        Ok(Selection {
            token: Arc::clone(&plan.token),
            round: self.round,
            scores,
        })
    }

    /// Read after evaluation, before the CUDA tick. Times refer to the round's start.
    pub fn sensors(&self, cfg: &EcologyConfig) -> Vec<[f32; SENSOR_COUNT]> {
        self.organisms
            .iter()
            .map(|o| {
                let age = self.round as f64 - o.born_at;
                let since_birth = self.round as f64 - o.last_birth.unwrap_or(o.born_at);
                [
                    ratio(age),
                    ratio(since_birth),
                    (0.5 + 0.5 * (o.last_advantage / (1.0 + o.last_advantage.abs()))) as f32,
                    o.last_rank as f32,
                    (self.organisms.len() as f64 / cfg.max_population as f64) as f32,
                    ratio(o.offspring as f64),
                ]
            })
            .collect()
    }

    pub fn finish(
        &mut self,
        cfg: &EcologyConfig,
        plan: RoundPlan,
        selection: Selection,
        outputs: &[LifeOutput],
        seed: u64,
    ) -> Result<RoundOutcome> {
        ensure!(
            matches!(&self.phase, Phase::Evaluated(token) if Arc::ptr_eq(token, &plan.token))
                && Arc::ptr_eq(&selection.token, &plan.token)
                && selection.round == self.round,
            "finish requires this ecology's completed selection step"
        );
        // A consumed, failed finish cannot be retried/checkpointed. The runner discards
        // its staged clone, including when subsequent device development fails.
        self.phase = Phase::Failed;
        self.check_plan(cfg, &plan)?;
        ensure!(
            selection.scores.iter().copied().eq(self
                .organisms
                .iter()
                .map(|o| (o.last_advantage, o.last_rank))),
            "selection state changed after evaluation"
        );
        ensure!(
            outputs.len() == self.organisms.len(),
            "controller output count mismatch"
        );
        for (organism, output) in self.organisms.iter().zip(outputs) {
            output.actions.validate()?;
            ensure!(
                output.state.len() == organism.controller_state.len()
                    && output.state.iter().all(|v| v.is_finite()),
                "invalid updated controller state"
            );
        }
        let pressure = SelectionPressure::new(&self.organisms, outputs);
        let scheduled = schedule(self.round, &self.organisms, outputs, &pressure, seed);
        let mut outcome = RoundOutcome::new(self.round, self.organisms.len());
        for (organism, output) in self.organisms.iter_mut().zip(outputs) {
            organism.controller_state.clone_from(&output.state);
        }
        self.apply_events(cfg, outputs, &pressure, seed, &scheduled, &mut outcome)?;
        ensure!(
            outcome
                .population_before
                .checked_add(outcome.births)
                .and_then(|n| n.checked_sub(outcome.competitive_deaths))
                .and_then(|n| n.checked_sub(outcome.independent_deaths))
                == Some(outcome.population_after),
            "population ledger failed conservation"
        );
        self.validate_population(cfg, self.round as f64 + 1.0)?;
        self.round = self.round.checked_add(1).context("round overflow")?;
        self.phase = Phase::Idle;
        Ok(outcome)
    }

    fn apply_events(
        &mut self,
        cfg: &EcologyConfig,
        outputs: &[LifeOutput],
        pressure: &SelectionPressure,
        seed: u64,
        scheduled: &[ScheduledEvent],
        outcome: &mut RoundOutcome,
    ) -> Result<()> {
        // Original rows stay stable until the batch ends. Newborns have no scheduled
        // events or victim weight: every admitted child survives to its first trial.
        let originals = self.organisms.len();
        let mut dead = vec![false; originals];
        let mut living = originals;
        for event in scheduled {
            let row = event.row;
            if dead[row] {
                continue;
            }
            if event.death {
                outcome.events.push(LifeEvent::new(
                    &self.organisms[row],
                    event.time,
                    "independent_death",
                ));
                dead[row] = true;
                living -= 1;
                outcome.independent_deaths += 1;
                continue;
            }
            let actions = &outputs[row].actions;
            let parent = &self.organisms[row];
            if event.time - parent.born_at < actions.maturity {
                outcome.blocked_maturity += 1;
                outcome
                    .events
                    .push(LifeEvent::new(parent, event.time, "immature"));
                continue;
            }
            if parent
                .last_birth
                .is_some_and(|time| event.time - time < actions.cooldown)
            {
                outcome.blocked_cooldown += 1;
                outcome
                    .events
                    .push(LifeEvent::new(parent, event.time, "cooldown"));
                continue;
            }
            let child_id = self.next_id;
            let next_id = child_id
                .checked_add(1)
                .context("organism ID space exhausted")?;
            let offspring = parent
                .offspring
                .checked_add(1)
                .context("offspring counter overflow")?;
            let parent_id = parent.id;
            // Capture inheritance before replacement: the parent itself is eligible.
            let mut genome = parent.genome.clone();
            let mutation = genome.mutate(
                &mut stream_rng(
                    seed ^ (MUTATION + event.ordinal as u64) ^ (self.round << 32),
                    parent_id,
                ),
                cfg.max_body_nodes,
                actions.mutation_events,
                actions.structural_probability,
            );
            genome.validate(cfg.max_body_nodes, cfg.memory_bytes)?;
            ensure!(
                mutation.events <= MAX_MUTATION_EVENTS as usize,
                "mutation event bound exceeded"
            );
            let child = Organism {
                id: child_id,
                parent_id: Some(parent_id),
                controller_state: genome.life.initial_state(),
                genome,
                born_at: event.time,
                last_birth: None,
                offspring: 0,
                last_advantage: 0.0,
                last_rank: 0.5,
            };
            if living == cfg.max_population {
                let victim = sample_victim(
                    &pressure.death_weights,
                    &dead,
                    &mut stream_rng(
                        seed ^ (COMPETITIVE_DEATH + event.ordinal as u64) ^ (self.round << 32),
                        parent_id,
                    ),
                )
                .context("full population has no evaluated incumbent")?;
                outcome.events.push(LifeEvent::new(
                    &self.organisms[victim],
                    event.time,
                    "competitive_death",
                ));
                dead[victim] = true;
                living -= 1;
                outcome.competitive_deaths += 1;
            }
            let parent = &mut self.organisms[row];
            parent.last_birth = Some(event.time);
            parent.offspring = offspring;
            let mut record = LifeEvent::new(parent, event.time, "birth");
            record.organism_id = child.id;
            record.parent_id = child.parent_id;
            record.mutation = Some(mutation);
            self.next_id = next_id;
            self.organisms.push(child);
            living += 1;
            outcome.births += 1;
            outcome.events.push(record);
        }
        let mut row = 0;
        self.organisms.retain(|_| {
            let keep = row >= originals || !dead[row];
            row += 1;
            keep
        });
        outcome.population_after = self.organisms.len();
        ensure!(
            outcome.population_after == living,
            "living population count mismatch"
        );
        Ok(())
    }
}

struct SelectionPressure {
    birth_rates: Vec<f64>,
    death_weights: Vec<f64>,
    independent_probabilities: Vec<f64>,
}

impl SelectionPressure {
    fn new(organisms: &[Organism], outputs: &[LifeOutput]) -> Self {
        let mut birth_rates: Vec<_> = organisms
            .iter()
            .zip(outputs)
            .map(|(o, output)| (RANK_PRESSURE * o.last_rank).exp() * output.actions.birth_weight)
            .collect();
        let reverse: Vec<_> = organisms
            .iter()
            .map(|o| (RANK_PRESSURE * (1.0 - o.last_rank)).exp())
            .collect();
        let mut death_weights = Vec::with_capacity(organisms.len());
        let mut independent_probabilities = Vec::with_capacity(organisms.len());
        if !organisms.is_empty() {
            let birth_mean = sum(birth_rates.iter().copied()) / organisms.len() as f64;
            let reverse_mean = sum(reverse.iter().copied()) / organisms.len() as f64;
            for rate in &mut birth_rates {
                *rate /= birth_mean;
            }
            for (reverse, output) in reverse.into_iter().zip(outputs) {
                let probability = output.actions.death_probability;
                // A bounded controller modulates, but cannot zero, compulsory risk.
                death_weights.push(reverse * (0.5 + probability));
                // Even a controller at zero cannot suppress the independent hazard.
                let probability =
                    BASELINE_DEATH_PROBABILITY + (1.0 - BASELINE_DEATH_PROBABILITY) * probability;
                // Scale the hazard, not the probability: valid at both endpoints.
                independent_probabilities.push(if probability == 1.0 {
                    1.0
                } else {
                    -((-probability).ln_1p() * (reverse / reverse_mean)).exp_m1()
                });
            }
        }
        Self {
            birth_rates,
            death_weights,
            independent_probabilities,
        }
    }
}

fn sample_victim(weights: &[f64], dead: &[bool], rng: &mut impl Rng) -> Option<usize> {
    let total = sum(weights
        .iter()
        .zip(dead)
        .filter_map(|(&w, &d)| (!d).then_some(w)));
    if total == 0.0 {
        return None;
    }
    let mut target = rng.gen::<f64>() * total;
    let mut last = None;
    for (row, (&weight, &is_dead)) in weights.iter().zip(dead).enumerate() {
        if is_dead {
            continue;
        }
        last = Some(row);
        if target < weight {
            return Some(row);
        }
        target -= weight;
    }
    // Floating point subtraction at the final cumulative boundary.
    last
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ScheduledEvent {
    time: f64,
    death: bool,
    id: u64,
    row: usize,
    ordinal: usize,
}

fn schedule(
    round: u64,
    organisms: &[Organism],
    outputs: &[LifeOutput],
    pressure: &SelectionPressure,
    seed: u64,
) -> Vec<ScheduledEvent> {
    let mut events = Vec::new();
    let root = seed ^ (round << 32);
    for (row, (organism, output)) in organisms.iter().zip(outputs).enumerate() {
        let actions = &output.actions;
        if stream_rng(root ^ DEATH_COIN, organism.id)
            .gen_bool(pressure.independent_probabilities[row])
        {
            events.push(ScheduledEvent {
                time: round as f64 + stream_rng(root ^ DEATH_TIME, organism.id).gen::<f64>(),
                death: true,
                id: organism.id,
                row,
                ordinal: 0,
            });
        }
        let mut rng = stream_rng(root ^ BIRTH_TIME, organism.id);
        let mut offset = actions.birth_phase;
        for ordinal in 0..MAX_BIRTH_ATTEMPTS {
            let uniform: f64 = rng.sample(Open01);
            offset += -uniform.ln() / pressure.birth_rates[row];
            if offset >= 1.0 {
                break;
            }
            let time = round as f64 + offset;
            if time >= round as f64 + 1.0 {
                break;
            }
            events.push(ScheduledEvent {
                time,
                death: false,
                id: organism.id,
                row,
                ordinal,
            });
        }
    }
    sort_events(&mut events);
    events
}

fn sort_events(events: &mut [ScheduledEvent]) {
    events.sort_by(|a, b| {
        a.time
            .total_cmp(&b.time)
            .then_with(|| b.death.cmp(&a.death))
            .then_with(|| a.id.cmp(&b.id))
            .then_with(|| a.ordinal.cmp(&b.ordinal))
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> EcologyConfig {
        EcologyConfig {
            max_population: 16,
            max_body_nodes: 8,
            memory_bytes: 65_536,
            window_bytes: 8192,
        }
    }

    fn founders(count: usize, cfg: &EcologyConfig) -> Ecology {
        Ecology::new(
            (0..count)
                .map(|id| {
                    EcologicalGenome::random(
                        &mut stream_rng(42, id as u64),
                        &mut stream_rng(43, id as u64),
                        1,
                        1,
                    )
                })
                .collect(),
            cfg,
        )
        .unwrap()
    }

    fn actions() -> LifeActions {
        LifeActions::from_values([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    }

    fn outputs(ecology: &Ecology, actions: LifeActions) -> Vec<LifeOutput> {
        ecology
            .organisms
            .iter()
            .map(|o| LifeOutput {
                state: vec![0.875; o.controller_state.len()],
                actions,
            })
            .collect()
    }

    fn complete(
        ecology: &mut Ecology,
        cfg: &EcologyConfig,
        advantages: &[f64],
        actions: LifeActions,
        seed: u64,
    ) -> RoundOutcome {
        let plan = ecology.prepare(cfg).unwrap();
        let selection = ecology.record_advantages(cfg, &plan, advantages).unwrap();
        let tick = outputs(ecology, actions);
        ecology.finish(cfg, plan, selection, &tick, seed).unwrap()
    }

    fn birth(row: usize, time: f64, ordinal: usize) -> ScheduledEvent {
        ScheduledEvent {
            time,
            death: false,
            id: row as u64,
            row,
            ordinal,
        }
    }

    fn death(row: usize, time: f64) -> ScheduledEvent {
        ScheduledEvent {
            death: true,
            ..birth(row, time, 0)
        }
    }

    fn apply(
        ecology: &mut Ecology,
        cfg: &EcologyConfig,
        tick: &[LifeOutput],
        seed: u64,
        mut events: Vec<ScheduledEvent>,
    ) -> RoundOutcome {
        sort_events(&mut events);
        let pressure = SelectionPressure::new(&ecology.organisms, tick);
        let mut outcome = RoundOutcome::new(ecology.round, ecology.organisms.len());
        ecology
            .apply_events(cfg, tick, &pressure, seed, &events, &mut outcome)
            .unwrap();
        assert_eq!(
            outcome.population_after,
            outcome.population_before + outcome.births
                - outcome.competitive_deaths
                - outcome.independent_deaths
        );
        assert!(outcome.population_after <= cfg.max_population);
        assert!(outcome
            .events
            .windows(2)
            .all(|pair| pair[0].time <= pair[1].time));
        outcome
    }

    #[test]
    fn average_ties_signed_zero_negative_extremes_and_singleton_are_fair() {
        assert_eq!(ranks(&[]), Vec::<f64>::new());
        assert_eq!(ranks(&[-100.0]), vec![0.5]);
        assert_eq!(ranks(&[0.0, -0.0, 0.0]), vec![0.5; 3]);
        assert_eq!(
            ranks(&[-3.0, -1.0, -1.0, -2.0]),
            vec![0.0, 5.0 / 6.0, 5.0 / 6.0, 1.0 / 3.0]
        );
        assert_eq!(ranks(&[-f64::MAX, f64::MAX]), vec![0.0, 1.0]);
    }

    #[test]
    fn every_resident_predicts_and_receives_current_advantage_sensors() {
        let cfg = config();
        let mut ecology = founders(3, &cfg);
        let mut quiet = actions();
        quiet.birth_phase = 1.0;
        ecology.organisms[0].last_rank = 0.0;
        ecology.organisms[2].last_rank = 1.0;
        let tick = outputs(&ecology, quiet);
        let pressure = SelectionPressure::new(&ecology.organisms, &tick);
        let seed = (0..100)
            .find(|&seed| schedule(0, &ecology.organisms, &tick, &pressure, seed).is_empty())
            .unwrap();
        complete(&mut ecology, &cfg, &[-2.0, 0.0, 2.0], quiet, seed);
        let plan = ecology.prepare(&cfg).unwrap();
        assert_eq!(plan.active_rows, vec![0, 1, 2]);
        let selection = ecology
            .record_advantages(&cfg, &plan, &[-f64::MAX, 0.0, f64::MAX])
            .unwrap();
        let sensors = ecology.sensors(&cfg);
        assert_eq!(sensors[0], [0.5, 0.5, 0.0, 0.0, 3.0 / 16.0, 0.0]);
        assert_eq!(sensors[1][2..4], [0.5, 0.5]);
        assert_eq!(sensors[2][2..4], [1.0, 1.0]);
        assert!(sensors
            .iter()
            .flatten()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let tick = outputs(&ecology, quiet);
        ecology.finish(&cfg, plan, selection, &tick, 8).unwrap();
        assert!(ecology
            .organisms
            .iter()
            .all(|o| o.controller_state == vec![0.875]));
    }

    #[test]
    fn predictive_rank_dominates_controller_extremes_and_every_victim_has_support() {
        let cfg = config();
        let mut ecology = founders(2, &cfg);
        let plan = ecology.prepare(&cfg).unwrap();
        ecology
            .record_advantages(&cfg, &plan, &[-10.0, -1.0])
            .unwrap();
        let mut tick = outputs(&ecology, actions());
        tick[0].actions.birth_weight = 1.5;
        tick[0].actions.death_probability = 0.0;
        tick[1].actions.birth_weight = 0.5;
        tick[1].actions.death_probability = 1.0;
        let pressure = SelectionPressure::new(&ecology.organisms, &tick);
        assert!(pressure.birth_rates[1] > 18.0 * pressure.birth_rates[0]);
        assert!(pressure.death_weights[0] > 18.0 * pressure.death_weights[1]);
        assert!((sum(pressure.birth_rates.iter().copied()) - 2.0).abs() < 1e-14);
        for poor in [0.0, 1.0] {
            for good in [0.0, 1.0] {
                tick[0].actions.death_probability = poor;
                tick[1].actions.death_probability = good;
                let pressure = SelectionPressure::new(&ecology.organisms, &tick);
                assert!(pressure
                    .death_weights
                    .iter()
                    .all(|w| *w > 0.0 && w.is_finite()));
                let mut counts = [0; 2];
                let mut rng = stream_rng(711, 0);
                for _ in 0..8192 {
                    counts[sample_victim(&pressure.death_weights, &[false, false], &mut rng)
                        .unwrap()] += 1;
                }
                assert!(counts[0] > 10 * counts[1]);
                assert!(
                    counts[1] > 10,
                    "even the protected incumbent must remain replaceable"
                );
            }
        }
    }

    #[test]
    fn better_predictors_have_more_actual_offspring_and_less_independent_mortality() {
        let cfg = config();
        let mut template = founders(2, &cfg);
        template.organisms[0].last_rank = 0.0;
        template.organisms[1].last_rank = 1.0;
        let mut controls = actions();
        controls.death_probability = 0.25;
        let tick = outputs(&template, controls);
        let pressure = SelectionPressure::new(&template.organisms, &tick);
        assert!(
            pressure.independent_probabilities[0] > 20.0 * pressure.independent_probabilities[1]
        );
        let mut births = [0; 2];
        let mut deaths = [0; 2];
        for seed in 0..2048 {
            let mut ecology = template.clone();
            let scheduled = schedule(0, &ecology.organisms, &tick, &pressure, seed);
            let outcome = apply(&mut ecology, &cfg, &tick, seed, scheduled);
            for event in outcome.events {
                if event.reason == "birth" {
                    births[event.parent_id.unwrap() as usize] += 1;
                } else if event.reason == "independent_death" {
                    deaths[event.organism_id as usize] += 1;
                }
            }
        }
        assert!(births[1] > 20 * births[0]);
        assert!(deaths[0] > 15 * deaths[1]);
    }

    #[test]
    fn tied_and_singleton_pressure_is_neutral_even_for_negative_advantages() {
        let cfg = config();
        for count in [0, 1, 4] {
            let mut ecology = founders(count, &cfg);
            let plan = ecology.prepare(&cfg).unwrap();
            ecology
                .record_advantages(&cfg, &plan, &vec![-9.0; count])
                .unwrap();
            let mut controls = actions();
            controls.death_probability = 0.3;
            let pressure = SelectionPressure::new(&ecology.organisms, &outputs(&ecology, controls));
            assert_eq!(pressure.birth_rates, vec![1.0; count]);
            assert!(pressure
                .independent_probabilities
                .iter()
                .all(|p| (*p - 0.3007).abs() < 1e-14));
            assert!(pressure.death_weights.windows(2).all(|w| w[0] == w[1]));
        }
    }

    #[test]
    fn negative_contributor_grows_freely_with_mutated_children_and_no_accuracy_admission() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        ecology.organisms[0].last_advantage = -100.0;
        let inherited = ecology.organisms[0].genome.clone();
        let mut controls = actions();
        controls.mutation_events = MAX_MUTATION_EVENTS;
        controls.structural_probability = 1.0;
        let tick = outputs(&ecology, controls);
        let outcome = apply(
            &mut ecology,
            &cfg,
            &tick,
            27,
            vec![birth(0, 0.25, 0), birth(0, 0.75, 1)],
        );
        assert_eq!((outcome.births, outcome.competitive_deaths), (2, 0));
        assert_eq!(ecology.organisms[0].genome, inherited);
        assert_eq!(ecology.organisms[0].offspring, 2);
        assert_eq!(ecology.organisms[0].last_birth, Some(0.75));
        for child in &ecology.organisms[1..] {
            assert_eq!(child.parent_id, Some(0));
            assert_ne!(child.genome, inherited);
            assert_eq!(child.controller_state, child.genome.life.initial_state());
            assert_eq!(child.offspring, 0);
            assert_eq!(child.last_birth, None);
        }
        assert!(outcome.events.iter().all(|e| e.reason == "birth"
            && e.predictive_advantage == -100.0
            && e.predictive_rank == 0.5
            && e.mutation.as_ref().unwrap().events == MAX_MUTATION_EVENTS as usize));
    }

    #[test]
    fn quota_one_allows_parent_replacement_and_child_first_trial() {
        let cfg = EcologyConfig {
            max_population: 1,
            ..config()
        };
        let mut ecology = founders(1, &cfg);
        let parent_genome = ecology.organisms[0].genome.clone();
        let tick = outputs(&ecology, actions());
        let outcome = apply(
            &mut ecology,
            &cfg,
            &tick,
            1,
            vec![birth(0, 0.25, 0), birth(0, 0.5, 1), death(0, 0.75)],
        );
        assert_eq!(
            (
                outcome.births,
                outcome.competitive_deaths,
                outcome.independent_deaths
            ),
            (1, 1, 0)
        );
        assert_eq!(outcome.events[0].reason, "competitive_death");
        assert_eq!(outcome.events[1].reason, "birth");
        assert_eq!(outcome.events[0].time, outcome.events[1].time);
        assert_eq!(ecology.organisms[0].id, 1);
        assert_eq!(ecology.organisms[0].parent_id, Some(0));
        assert_eq!(ecology.organisms[0].genome, parent_genome);
        ecology.round = 1;
        let plan = ecology.prepare(&cfg).unwrap();
        assert_eq!(plan.active_rows, vec![0]);
        let selection = ecology.record_advantages(&cfg, &plan, &[-1000.0]).unwrap();
        let mut quiet = actions();
        quiet.birth_phase = 1.0;
        let tick = outputs(&ecology, quiet);
        let pressure = SelectionPressure::new(&ecology.organisms, &tick);
        let seed = (0..100)
            .find(|&seed| schedule(1, &ecology.organisms, &tick, &pressure, seed).is_empty())
            .unwrap();
        ecology.finish(&cfg, plan, selection, &tick, seed).unwrap();
        assert_eq!(ecology.organisms[0].last_advantage, -1000.0);
    }

    #[test]
    fn full_quota_never_selects_newborns_as_victims_or_reproducers() {
        let cfg = EcologyConfig {
            max_population: 4,
            ..config()
        };
        let template = founders(4, &cfg);
        let tick = outputs(&template, actions());
        for seed in 0..64 {
            let mut ecology = template.clone();
            let events = (0..8)
                .flat_map(|ordinal| {
                    (0..4)
                        .map(move |row| birth(row, (ordinal * 4 + row + 1) as f64 / 40.0, ordinal))
                })
                .collect();
            let outcome = apply(&mut ecology, &cfg, &tick, seed, events);
            assert_eq!(outcome.births, outcome.competitive_deaths);
            let children: Vec<_> = outcome
                .events
                .iter()
                .filter(|e| e.reason == "birth")
                .map(|e| e.organism_id)
                .collect();
            assert!(!children.is_empty());
            assert!(children
                .iter()
                .all(|id| ecology.organisms.iter().any(|o| o.id == *id)));
            assert!(outcome
                .events
                .iter()
                .filter(|e| e.reason == "competitive_death")
                .all(|e| e.organism_id < 4));
            assert!(ecology
                .organisms
                .iter()
                .filter(|o| o.id >= 4)
                .all(|o| o.offspring == 0));
        }
    }

    #[test]
    fn chronological_independent_death_frees_vacancy_and_wins_birth_ties() {
        let cfg = EcologyConfig {
            max_population: 2,
            ..config()
        };
        let mut ecology = founders(2, &cfg);
        let tick = outputs(&ecology, actions());
        let outcome = apply(
            &mut ecology,
            &cfg,
            &tick,
            1,
            vec![
                birth(0, 0.25, 0),
                birth(1, 0.25, 0),
                death(0, 0.25),
                death(1, 0.75),
            ],
        );
        assert_eq!(
            (
                outcome.independent_deaths,
                outcome.births,
                outcome.competitive_deaths
            ),
            (2, 1, 0)
        );
        assert_eq!(ecology.organisms.len(), 1);
        assert_eq!(ecology.organisms[0].id, 2);
        assert_eq!(ecology.organisms[0].parent_id, Some(1));
        assert_eq!(
            outcome
                .events
                .iter()
                .map(|e| e.reason.as_str())
                .collect::<Vec<_>>(),
            vec!["independent_death", "birth", "independent_death"]
        );
    }

    #[test]
    fn maturity_and_cooldown_use_continuous_times_without_capacity_blocking() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        let mut controls = actions();
        controls.maturity = 0.25;
        controls.cooldown = 0.5;
        let tick = outputs(&ecology, controls);
        let outcome = apply(
            &mut ecology,
            &cfg,
            &tick,
            1,
            vec![
                birth(0, 0.125, 0),
                birth(0, 0.25, 1),
                birth(0, 0.5, 2),
                birth(0, 0.75, 3),
            ],
        );
        assert_eq!(
            (
                outcome.blocked_maturity,
                outcome.blocked_cooldown,
                outcome.births
            ),
            (1, 1, 2)
        );
        assert_eq!(ecology.organisms[0].last_birth, Some(0.75));
        assert_eq!(ecology.organisms[1].born_at, 0.25);
        assert_eq!(ecology.organisms[2].born_at, 0.75);
    }

    #[test]
    fn controller_state_persists_in_survivors_but_resets_in_newborns() {
        let cfg = config();
        let template = founders(1, &cfg);
        let tick = outputs(&template, actions());
        let pressure = SelectionPressure::new(&template.organisms, &tick);
        let seed = (0..100)
            .find(|&seed| {
                let events = schedule(0, &template.organisms, &tick, &pressure, seed);
                !events.is_empty() && events.iter().all(|e| !e.death)
            })
            .unwrap();
        let mut ecology = template;
        let outcome = complete(&mut ecology, &cfg, &[-1.0], actions(), seed);
        assert!(outcome.births > 0);
        assert_eq!(ecology.organisms[0].controller_state, vec![0.875]);
        for child in &ecology.organisms[1..] {
            assert_eq!(child.controller_state, child.genome.life.initial_state());
            assert_ne!(
                child.controller_state,
                ecology.organisms[0].controller_state
            );
        }
        let mut quiet = actions();
        quiet.birth_phase = 1.0;
        let count = ecology.organisms.len();
        complete(&mut ecology, &cfg, &vec![0.0; count], quiet, seed);
        assert!(ecology
            .organisms
            .iter()
            .all(|o| o.controller_state == vec![0.875]));
    }

    #[test]
    fn birth_stream_is_independent_of_death_and_mutation_draws() {
        let cfg = config();
        let ecology = founders(3, &cfg);
        let mut controls = actions();
        controls.birth_phase = 0.25;
        let first = outputs(&ecology, controls);
        controls.death_probability = 1.0;
        controls.mutation_events = MAX_MUTATION_EVENTS;
        let second = outputs(&ecology, controls);
        for seed in 0..32 {
            let births = |tick: &[LifeOutput]| {
                schedule(
                    0,
                    &ecology.organisms,
                    tick,
                    &SelectionPressure::new(&ecology.organisms, tick),
                    seed,
                )
                .into_iter()
                .filter(|e| !e.death)
                .collect::<Vec<_>>()
            };
            let before = births(&first);
            assert_eq!(before, births(&second));
            assert!(before.iter().all(|e| e.time > 0.25 && e.time < 1.0));
            assert!(before.len() <= ecology.organisms.len() * MAX_BIRTH_ATTEMPTS);
        }
        controls.birth_phase = 1.0;
        controls.death_probability = 0.0;
        let tick = outputs(&ecology, controls);
        assert!(schedule(
            0,
            &ecology.organisms,
            &tick,
            &SelectionPressure::new(&ecology.organisms, &tick),
            1
        )
        .iter()
        .all(|e| e.death));
    }

    #[test]
    fn zero_death_and_suppressed_births_cannot_make_a_stalled_guild_immortal() {
        let cfg = config();
        let mut ecology = founders(2, &cfg);
        ecology.organisms[0].last_rank = 0.0;
        ecology.organisms[1].last_rank = 1.0;
        let mut controls = actions();
        controls.birth_phase = 1.0;
        controls.maturity = f64::MAX;
        controls.cooldown = f64::MAX;
        let tick = outputs(&ecology, controls);
        let pressure = SelectionPressure::new(&ecology.organisms, &tick);
        assert!(pressure
            .independent_probabilities
            .iter()
            .all(|p| *p > 0.0 && *p < 1.0));
        assert!(
            pressure.independent_probabilities[0] > 50.0 * pressure.independent_probabilities[1]
        );
        let seed = (0..100_000)
            .find(|&seed| {
                schedule(0, &ecology.organisms, &tick, &pressure, seed)
                    .iter()
                    .any(|event| event.death && event.row == 0)
            })
            .unwrap();
        let outcome = complete(&mut ecology, &cfg, &[-1.0, 1.0], controls, seed);
        assert_eq!(outcome.births, 0);
        assert!(outcome.independent_deaths >= 1);
        assert!(ecology.organisms.iter().all(|o| o.id != 0));
        assert!(outcome.events.iter().any(|e| e.organism_id == 0
            && e.reason == "independent_death"
            && e.predictive_advantage == -1.0
            && e.predictive_rank == 0.0));

        let singleton = founders(1, &cfg);
        let pressure = SelectionPressure::new(&singleton.organisms, &outputs(&singleton, controls));
        assert!((pressure.independent_probabilities[0] - BASELINE_DEATH_PROBABILITY).abs() < 1e-15);
        controls.death_probability = 1.0;
        let pressure = SelectionPressure::new(&singleton.organisms, &outputs(&singleton, controls));
        assert_eq!(pressure.independent_probabilities, vec![1.0]);
    }

    #[test]
    fn serialized_resume_replays_events_mutations_and_controller_state_exactly() {
        let cfg = EcologyConfig {
            max_population: 6,
            ..config()
        };
        let mut uninterrupted = founders(4, &cfg);
        let mut controls = actions();
        controls.mutation_events = 4.5;
        controls.structural_probability = 0.25;
        controls.death_probability = 0.03;
        let advance = |ecology: &mut Ecology| {
            let advantages: Vec<_> = ecology
                .organisms
                .iter()
                .map(|o| (o.id % 7) as f64 - 3.0)
                .collect();
            complete(ecology, &cfg, &advantages, controls, 613)
        };
        for _ in 0..4 {
            advance(&mut uninterrupted);
        }
        uninterrupted.validate(&cfg).unwrap();
        let mut resumed: Ecology =
            serde_json::from_slice(&serde_json::to_vec(&uninterrupted).unwrap()).unwrap();
        for _ in 0..12 {
            let expected = advance(&mut uninterrupted);
            let actual = advance(&mut resumed);
            assert_eq!(
                serde_json::to_value(expected).unwrap(),
                serde_json::to_value(actual).unwrap()
            );
            assert_eq!(
                serde_json::to_value(&uninterrupted).unwrap(),
                serde_json::to_value(&resumed).unwrap()
            );
        }
    }

    #[test]
    fn empty_guild_stays_empty_without_reseeding() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        let mut controls = actions();
        controls.death_probability = 1.0;
        controls.birth_phase = 1.0;
        let outcome = complete(&mut ecology, &cfg, &[0.0], controls, 1);
        assert_eq!(outcome.independent_deaths, 1);
        for _ in 0..3 {
            let outcome = complete(&mut ecology, &cfg, &[], actions(), 1);
            assert_eq!(
                (outcome.active, outcome.births, outcome.population_after),
                (0, 0, 0)
            );
            assert_eq!(ecology.next_id, 1);
        }
    }

    #[test]
    fn incomplete_repeated_foreign_and_failed_receipts_are_rejected() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        let plan = ecology.prepare(&cfg).unwrap();
        assert!(ecology.validate(&cfg).is_err());
        assert!(ecology.prepare(&cfg).is_err());
        for invalid in [vec![], vec![f64::NAN], vec![f64::INFINITY], vec![0.0, 1.0]] {
            assert!(ecology.record_advantages(&cfg, &plan, &invalid).is_err());
        }
        let mut other = founders(1, &cfg);
        let other_plan = other.prepare(&cfg).unwrap();
        assert!(other.record_advantages(&cfg, &plan, &[0.0]).is_err());
        let selection = ecology.record_advantages(&cfg, &plan, &[0.0]).unwrap();
        assert!(ecology.record_advantages(&cfg, &plan, &[0.0]).is_err());
        assert!(ecology.finish(&cfg, plan, selection, &[], 0).is_err());
        assert!(ecology.validate(&cfg).is_err());
        assert!(ecology.prepare(&cfg).is_err());
        assert_eq!(ecology.round, 0);
        let selection = other.record_advantages(&cfg, &other_plan, &[0.0]).unwrap();
        let tick = outputs(&other, actions());
        other.finish(&cfg, other_plan, selection, &tick, 0).unwrap();
        other.validate(&cfg).unwrap();
    }

    #[test]
    fn changed_rows_residents_config_scores_and_controller_alignment_are_rejected() {
        let cfg = config();
        let mut ecology = founders(2, &cfg);
        let mut plan = ecology.prepare(&cfg).unwrap();
        plan.active_rows.swap(0, 1);
        assert!(ecology.record_advantages(&cfg, &plan, &[0.0, 1.0]).is_err());
        plan.active_rows.swap(0, 1);
        ecology.organisms.swap(0, 1);
        assert!(ecology.record_advantages(&cfg, &plan, &[0.0, 1.0]).is_err());
        ecology.organisms.swap(0, 1);
        let changed = EcologyConfig {
            window_bytes: cfg.window_bytes + 1,
            ..cfg.clone()
        };
        assert!(ecology
            .record_advantages(&changed, &plan, &[0.0, 1.0])
            .is_err());
        let selection = ecology.record_advantages(&cfg, &plan, &[0.0, 1.0]).unwrap();
        ecology.organisms[0].last_rank = 0.5;
        let tick = outputs(&ecology, actions());
        assert!(ecology.finish(&cfg, plan, selection, &tick, 0).is_err());
        for invalid in 0..3 {
            let mut ecology = founders(1, &cfg);
            let plan = ecology.prepare(&cfg).unwrap();
            let selection = ecology.record_advantages(&cfg, &plan, &[0.0]).unwrap();
            let mut tick = outputs(&ecology, actions());
            match invalid {
                0 => tick[0].state.clear(),
                1 => tick[0].state[0] = f32::NAN,
                _ => tick[0].actions.birth_weight = 0.0,
            }
            assert!(ecology.finish(&cfg, plan, selection, &tick, 0).is_err());
            assert!(ecology.validate(&cfg).is_err());
        }
    }

    #[test]
    fn checkpoint_validation_rejects_invalid_selection_provenance_state_and_time() {
        let cfg = config();
        let ecology = founders(2, &cfg);
        let corruptions: Vec<Box<dyn Fn(&mut Ecology)>> = vec![
            Box::new(|e| e.organisms[0].last_advantage = f64::NAN),
            Box::new(|e| e.organisms[0].last_rank = -1.0),
            Box::new(|e| e.organisms[0].last_rank = f64::INFINITY),
            Box::new(|e| e.organisms[0].controller_state[0] = f32::INFINITY),
            Box::new(|e| e.organisms[0].controller_state.clear()),
            Box::new(|e| e.organisms[1].id = 0),
            Box::new(|e| e.organisms[0].parent_id = Some(0)),
            Box::new(|e| e.organisms[0].born_at = 0.1),
            Box::new(|e| e.organisms[0].last_birth = Some(0.0)),
            Box::new(|e| e.round = u32::MAX as u64 + 1),
        ];
        for corrupt in corruptions {
            let mut invalid = ecology.clone();
            corrupt(&mut invalid);
            assert!(invalid.validate(&cfg).is_err());
        }
    }

    #[test]
    fn organism_id_exhaustion_fails_without_wrapping_or_committing() {
        let cfg = config();
        let template = founders(1, &cfg);
        let tick = outputs(&template, actions());
        let pressure = SelectionPressure::new(&template.organisms, &tick);
        let seed = (0..100)
            .find(|&seed| {
                let events = schedule(0, &template.organisms, &tick, &pressure, seed);
                !events.is_empty() && events.iter().all(|e| !e.death)
            })
            .unwrap();
        let mut ecology = template;
        ecology.next_id = u64::MAX;
        let plan = ecology.prepare(&cfg).unwrap();
        let selection = ecology.record_advantages(&cfg, &plan, &[0.0]).unwrap();
        assert!(ecology.finish(&cfg, plan, selection, &tick, seed).is_err());
        assert_eq!(ecology.next_id, u64::MAX);
        assert_eq!(ecology.round, 0);
        assert!(ecology.validate(&cfg).is_err());
    }
}
