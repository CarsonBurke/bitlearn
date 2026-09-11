//! Prediction-driven quota turnover; model execution belongs to CUDA.
use std::{
    collections::{HashSet, VecDeque},
    sync::Arc,
};

use anyhow::{ensure, Context, Result};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[cfg(test)]
use super::collective_life::LifeActions;
use super::collective_life::{
    EcologicalGenome, LifeOutput, MutationReport, MAX_MUTATION_EVENTS, SENSOR_COUNT,
};
use crate::rng::stream_rng;

const PARENT: u64 = 0x4543_0004;
const MUTATION: u64 = 0x4544_0000;
const COMPETITIVE_DEATH: u64 = 0x4545_0000;
const RANK_PRESSURE: f64 = 4.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EcologyConfig {
    pub max_population: usize,
    pub max_body_nodes: usize,
    pub memory_bytes: usize,
    pub window_bytes: usize,
    /// Independent evaluated contexts guaranteed before quota replacement.
    pub trial_contexts: usize,
}

impl EcologyConfig {
    pub fn validate(&self) -> Result<()> {
        ensure!(self.max_population > 0, "max_population must be positive");
        ensure!(self.window_bytes > 0, "window_bytes must be positive");
        ensure!(self.trial_contexts > 0, "trial_contexts must be positive");
        u64::try_from(self.trial_contexts)
            .ok()
            .and_then(|k| k.checked_add(1))
            .context("trial context period overflow")?;
        ensure!(
            self.max_body_nodes > 0
                && self.max_body_nodes
                    <= EcologicalGenome::max_body_nodes_for_memory(self.memory_bytes),
            "body/memory limits cannot accommodate the ecological genome"
        );
        self.max_population
            .checked_mul(2)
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
    pub evaluated_contexts: u64,
    /// Recent current-window percentile ranks, oldest first.
    pub rank_history: VecDeque<f64>,
}

impl Organism {
    pub fn selection_rank(&self) -> f64 {
        if self.rank_history.is_empty() {
            0.5
        } else {
            sum(self.rank_history.iter().copied()) / self.rank_history.len() as f64
        }
    }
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
    pub birth_credit: u64,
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
    birth_credit: u64,
}

/// Move-only receipt binding evaluated advantages/ranks to this round's residents.
#[derive(Debug)]
pub struct Selection {
    token: Arc<()>,
    round: u64,
    scores: Vec<(f64, f64)>,
    history: Vec<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LifeEvent {
    pub organism_id: u64,
    pub parent_id: Option<u64>,
    pub time: f64,
    pub predictive_advantage: f64,
    pub predictive_rank: f64,
    pub evaluated_contexts: u64,
    pub selection_rank: f64,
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
            evaluated_contexts: organism.evaluated_contexts,
            selection_rank: organism.selection_rank(),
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
    pub birth_opportunities: usize,
    pub deferred_births: usize,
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
            birth_opportunities: 0,
            deferred_births: 0,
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
                evaluated_contexts: 0,
                rank_history: VecDeque::new(),
            });
        }
        let ecology = Self {
            round: 0,
            next_id,
            organisms,
            birth_credit: 0,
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
        self.validate_population(cfg, self.round)
    }

    fn validate_population(&self, cfg: &EcologyConfig, boundary: u64) -> Result<()> {
        cfg.validate()?;
        ensure!(
            self.round <= u32::MAX as u64,
            "ecology round exceeds RNG namespace"
        );
        ensure!(
            self.birth_credit < cfg.trial_contexts as u64 + 1,
            "birth credit exceeds remainder bound"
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
                nonnegative(organism.born_at)
                    && organism.born_at.fract() == 0.0
                    && organism.born_at <= boundary as f64,
                "invalid organism birth boundary"
            );
            ensure!(
                organism.evaluated_contexts == boundary - organism.born_at as u64,
                "evaluation count disagrees with birth boundary"
            );
            ensure!(
                organism.rank_history.len()
                    == organism.evaluated_contexts.min(cfg.trial_contexts as u64) as usize
                    && organism
                        .rank_history
                        .iter()
                        .all(|rank| rank.is_finite() && (0.0..=1.0).contains(rank)),
                "invalid recent rank history"
            );
            ensure!(
                organism
                    .rank_history
                    .back()
                    .is_none_or(|&rank| rank == organism.last_rank)
                    && (organism.evaluated_contexts != 0
                        || (organism.last_rank == 0.5 && organism.last_advantage == 0.0)),
                "latest selection evidence disagrees with history"
            );
            ensure!(
                organism.last_birth.is_none_or(|time| time.is_finite()
                    && time.fract() == 0.0
                    && time > organism.born_at
                    && time <= boundary as f64),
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

    fn check_plan(&self, cfg: &EcologyConfig, plan: &RoundPlan, boundary: u64) -> Result<()> {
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
                && self.birth_credit == plan.birth_credit
                && plan
                    .residents
                    .iter()
                    .copied()
                    .eq(self.organisms.iter().map(|o| o.id)),
            "resident identity changed during round"
        );
        self.validate_population(cfg, boundary)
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
            birth_credit: self.birth_credit,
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
        self.check_plan(cfg, plan, self.round)?;
        ensure!(
            advantages.len() == plan.active_rows.len() && advantages.iter().all(|v| v.is_finite()),
            "advantages must be finite and aligned with prediction rows"
        );
        let ranks = ranks(advantages);
        let scores: Vec<_> = advantages.iter().copied().zip(ranks).collect();
        for (organism, &(advantage, rank)) in self.organisms.iter_mut().zip(&scores) {
            organism.last_advantage = advantage;
            organism.last_rank = rank;
            organism.evaluated_contexts += 1;
            if organism.rank_history.len() == cfg.trial_contexts {
                organism.rank_history.pop_front();
            }
            organism.rank_history.push_back(rank);
        }
        self.phase = Phase::Evaluated(Arc::clone(&plan.token));
        Ok(Selection {
            token: Arc::clone(&plan.token),
            round: self.round,
            scores,
            history: self
                .organisms
                .iter()
                .flat_map(|o| o.rank_history.iter().copied())
                .collect(),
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
                    o.selection_rank() as f32,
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
        self.check_plan(cfg, &plan, self.round + 1)?;
        ensure!(
            selection.scores.iter().copied().eq(self
                .organisms
                .iter()
                .map(|o| (o.last_advantage, o.last_rank))),
            "selection state changed after evaluation"
        );
        ensure!(
            selection.history.iter().copied().eq(self
                .organisms
                .iter()
                .flat_map(|o| o.rank_history.iter().copied())),
            "recent selection history changed after evaluation"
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
        let total = self.birth_credit as u128 + self.organisms.len() as u128;
        let period = cfg.trial_contexts as u128 + 1;
        let mut outcome = RoundOutcome::new(self.round, self.organisms.len());
        outcome.birth_opportunities = (total / period) as usize;
        self.birth_credit = (total % period) as u64;
        for (organism, output) in self.organisms.iter_mut().zip(outputs) {
            organism.controller_state.clone_from(&output.state);
        }
        self.apply_opportunities(cfg, outputs, seed, &mut outcome)?;
        ensure!(
            outcome
                .population_before
                .checked_add(outcome.births)
                .and_then(|n| n.checked_sub(outcome.competitive_deaths))
                == Some(outcome.population_after),
            "population ledger failed conservation"
        );
        ensure!(
            outcome.births + outcome.deferred_births == outcome.birth_opportunities,
            "birth opportunity ledger failed conservation"
        );
        self.validate_population(cfg, self.round + 1)?;
        self.round = self.round.checked_add(1).context("round overflow")?;
        self.phase = Phase::Idle;
        Ok(outcome)
    }

    fn apply_opportunities(
        &mut self,
        cfg: &EcologyConfig,
        outputs: &[LifeOutput],
        seed: u64,
        outcome: &mut RoundOutcome,
    ) -> Result<()> {
        if outcome.birth_opportunities == 0 {
            return Ok(());
        }
        if self.organisms.len() == cfg.max_population
            && !self
                .organisms
                .iter()
                .any(|o| o.evaluated_contexts >= cfg.trial_contexts as u64)
        {
            outcome.deferred_births = outcome.birth_opportunities;
            return Ok(());
        }
        self.organisms.reserve(outcome.birth_opportunities);
        outcome.events.reserve(outcome.birth_opportunities * 2);
        // Rows and weights are fixed for this batch; children never enter either lottery.
        let originals = self.organisms.len();
        let mut dead = vec![false; originals];
        let mut parent_weights = Vec::with_capacity(originals);
        let mut victim_weights = Vec::with_capacity(originals);
        for organism in &self.organisms {
            let rank = organism.selection_rank();
            parent_weights.push((RANK_PRESSURE * rank).exp());
            victim_weights.push(
                if organism.evaluated_contexts >= cfg.trial_contexts as u64 {
                    (RANK_PRESSURE * (1.0 - rank)).exp()
                } else {
                    0.0
                },
            );
        }
        let mut living = originals;
        let time = (self.round + 1) as f64;
        let root = seed ^ (self.round << 32);
        for ordinal in 0..outcome.birth_opportunities {
            // Decide admission before inheritance or mutation. A forfeited opportunity
            // never creates a child, spends an ID, or accumulates for a later burst.
            let victim = if living == cfg.max_population {
                let Some(victim) = sample_weighted(
                    &victim_weights,
                    &dead,
                    &mut stream_rng(root ^ COMPETITIVE_DEATH, ordinal as u64),
                ) else {
                    outcome.deferred_births += outcome.birth_opportunities - ordinal;
                    break;
                };
                Some(victim)
            } else {
                None
            };
            let Some(row) = sample_weighted(
                &parent_weights,
                &dead,
                &mut stream_rng(root ^ PARENT, ordinal as u64),
            ) else {
                outcome.deferred_births += outcome.birth_opportunities - ordinal;
                break;
            };
            let parent = &self.organisms[row];
            let actions = &outputs[row].actions;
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
                &mut stream_rng(root ^ MUTATION, ordinal as u64),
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
                born_at: time,
                last_birth: None,
                offspring: 0,
                last_advantage: 0.0,
                last_rank: 0.5,
                evaluated_contexts: 0,
                rank_history: VecDeque::new(),
            };
            if let Some(victim) = victim {
                outcome.events.push(LifeEvent::new(
                    &self.organisms[victim],
                    time,
                    "competitive_death",
                ));
                dead[victim] = true;
                living -= 1;
                outcome.competitive_deaths += 1;
            }
            let parent = &mut self.organisms[row];
            parent.last_birth = Some(time);
            parent.offspring = offspring;
            let mut record = LifeEvent::new(parent, time, "birth");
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

fn sample_weighted(weights: &[f64], dead: &[bool], rng: &mut impl Rng) -> Option<usize> {
    let total = sum(weights
        .iter()
        .zip(dead)
        .filter_map(|(&weight, &is_dead)| (!is_dead).then_some(weight)));
    if total == 0.0 {
        return None;
    }
    let mut target = rng.gen::<f64>() * total;
    let mut last = None;
    for (row, (&weight, &is_dead)) in weights.iter().zip(dead).enumerate() {
        if is_dead || weight == 0.0 {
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

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> EcologyConfig {
        EcologyConfig {
            max_population: 16,
            max_body_nodes: 8,
            memory_bytes: 65_536,
            window_bytes: 8192,
            trial_contexts: 4,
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
        LifeActions::from_values([0.0, 0.0])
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
        let outcome = ecology.finish(cfg, plan, selection, &tick, seed).unwrap();
        assert_eq!(
            outcome.population_after,
            outcome.population_before + outcome.births - outcome.competitive_deaths
        );
        assert_eq!(
            outcome.births + outcome.deferred_births,
            outcome.birth_opportunities
        );
        assert!(outcome.population_after <= cfg.max_population);
        assert!(ecology.birth_credit <= cfg.trial_contexts as u64);
        ecology.validate(cfg).unwrap();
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
    fn adverse_first_samples_cannot_remove_founders_until_the_exact_floor() {
        let cfg = EcologyConfig {
            max_population: 10,
            ..config()
        };
        let mut ecology = founders(10, &cfg);
        let advantages: Vec<_> = (0..10).map(|i| i as f64 - 100.0).collect();
        for round in 1..cfg.trial_contexts {
            let outcome = complete(&mut ecology, &cfg, &advantages, actions(), 17);
            assert_eq!(
                (outcome.birth_opportunities, outcome.deferred_births),
                (2, 2)
            );
            assert_eq!((outcome.births, outcome.competitive_deaths), (0, 0));
            assert!(ecology
                .organisms
                .iter()
                .enumerate()
                .all(|(i, o)| o.id == i as u64 && o.evaluated_contexts == round as u64));
        }
        let outcome = complete(&mut ecology, &cfg, &advantages, actions(), 17);
        assert_eq!((outcome.births, outcome.competitive_deaths), (2, 2));
        assert!(outcome
            .events
            .iter()
            .all(|e| e.evaluated_contexts == 4 && e.time == 4.0));
        assert_eq!(ecology.organisms.iter().filter(|o| o.id < 10).count(), 8);
        assert!(ecology
            .organisms
            .iter()
            .filter(|o| o.id >= 10)
            .all(|o| o.evaluated_contexts == 0 && o.rank_history.is_empty()));
    }

    #[test]
    fn trial_parents_reproduce_without_quality_admission_and_children_reset_state() {
        let cfg = EcologyConfig {
            trial_contexts: 8,
            ..config()
        };
        let mut ecology = founders(5, &cfg);
        let inherited: Vec<_> = ecology.organisms.iter().map(|o| o.genome.clone()).collect();
        let controls = LifeActions::from_values([MAX_MUTATION_EVENTS, 1.0]);
        complete(&mut ecology, &cfg, &[-100.0; 5], controls, 27);
        let outcome = complete(&mut ecology, &cfg, &[-100.0; 5], controls, 27);
        assert_eq!((outcome.births, outcome.competitive_deaths), (1, 0));
        let event = &outcome.events[0];
        assert_eq!((event.evaluated_contexts, event.selection_rank), (2, 0.5));
        assert_eq!(event.predictive_advantage, -100.0);
        assert_eq!(
            event.mutation.as_ref().unwrap().events,
            MAX_MUTATION_EVENTS as usize
        );
        let child = ecology.organisms.last().unwrap();
        let parent_id = child.parent_id.unwrap() as usize;
        assert_ne!(child.genome, inherited[parent_id]);
        assert_eq!(ecology.organisms[parent_id].genome, inherited[parent_id]);
        assert_eq!(ecology.organisms[parent_id].offspring, 1);
        assert_eq!(ecology.organisms[parent_id].controller_state, vec![0.875]);
        assert_eq!(child.controller_state, child.genome.life.initial_state());
        assert_eq!(
            (child.evaluated_contexts, child.offspring, child.last_birth),
            (0, 0, None)
        );
        assert_eq!(child.selection_rank(), 0.5);
    }

    #[test]
    fn no_mature_victim_defers_before_constructing_or_mutating_a_child() {
        let cfg = EcologyConfig {
            max_population: 10,
            ..config()
        };
        let mut ecology = founders(10, &cfg);
        // Constructing even one child would fail on the exhausted ID.
        ecology.next_id = u64::MAX;
        let genomes: Vec<_> = ecology.organisms.iter().map(|o| o.genome.clone()).collect();
        let outcome = complete(
            &mut ecology,
            &cfg,
            &[0.0; 10],
            LifeActions::from_values([MAX_MUTATION_EVENTS, 1.0]),
            1,
        );
        assert_eq!(
            (outcome.birth_opportunities, outcome.deferred_births),
            (2, 2)
        );
        assert_eq!(outcome.births, 0);
        assert!(outcome.events.is_empty());
        assert_eq!(ecology.next_id, u64::MAX);
        assert_eq!(ecology.birth_credit, 0);
        assert!(ecology
            .organisms
            .iter()
            .zip(genomes)
            .all(|(o, genome)| o.genome == genome && o.offspring == 0));
    }

    #[test]
    fn children_get_full_trials_and_never_parent_or_die_in_the_birth_round() {
        let cfg = EcologyConfig {
            max_population: 9,
            trial_contexts: 2,
            ..config()
        };
        let mut ecology = founders(7, &cfg);
        let mut total_births = 0;
        for round in 0..40 {
            let originals: HashSet<_> = ecology.organisms.iter().map(|o| o.id).collect();
            let advantages: Vec<_> = ecology
                .organisms
                .iter()
                .map(|o| if o.parent_id.is_some() { -1000.0 } else { 1.0 })
                .collect();
            let outcome = complete(&mut ecology, &cfg, &advantages, actions(), 19);
            total_births += outcome.births;
            let mut dead = HashSet::new();
            let mut paired_victim = None;
            for event in &outcome.events {
                assert_eq!(event.time, (round + 1) as f64);
                if event.reason == "competitive_death" {
                    assert!(originals.contains(&event.organism_id));
                    assert!(dead.insert(event.organism_id));
                    assert!(event.evaluated_contexts >= cfg.trial_contexts as u64);
                    paired_victim = Some(event.organism_id);
                } else {
                    let parent = event.parent_id.unwrap();
                    assert!(originals.contains(&parent));
                    assert!(!dead.contains(&parent) || paired_victim == Some(parent));
                    paired_victim = None;
                    assert!(ecology.organisms.iter().any(|o| o.id == event.organism_id
                        && o.evaluated_contexts == 0
                        && o.offspring == 0));
                }
            }
        }
        assert!(total_births > 40);
        assert_eq!(ecology.organisms.len(), cfg.max_population);
    }

    #[test]
    fn small_populations_accumulate_fractional_credit_and_allow_self_replacement() {
        let cfg = EcologyConfig {
            max_population: 1,
            ..config()
        };
        let mut ecology = founders(1, &cfg);
        let inherited = ecology.organisms[0].genome.clone();
        for round in 1..=4 {
            let outcome = complete(&mut ecology, &cfg, &[-1000.0], actions(), 11);
            assert_eq!(outcome.birth_opportunities, 0);
            assert_eq!(ecology.birth_credit, round);
            assert_eq!(ecology.organisms[0].id, 0);
        }
        let outcome = complete(&mut ecology, &cfg, &[-1000.0], actions(), 11);
        assert_eq!((outcome.births, outcome.competitive_deaths), (1, 1));
        assert_eq!(outcome.events[0].evaluated_contexts, 5);
        assert_eq!(ecology.birth_credit, 0);
        assert_eq!(ecology.organisms[0].id, 1);
        assert_eq!(ecology.organisms[0].parent_id, Some(0));
        assert_eq!(ecology.organisms[0].genome, inherited);
        for round in 1..=4 {
            complete(&mut ecology, &cfg, &[-1000.0], actions(), 11);
            assert_eq!(ecology.organisms[0].id, 1);
            assert_eq!(ecology.organisms[0].evaluated_contexts, round);
        }
    }

    #[test]
    fn deferred_whole_opportunities_never_bank_for_a_maturity_burst() {
        let cfg = EcologyConfig {
            max_population: 10,
            trial_contexts: 8,
            ..config()
        };
        let mut ecology = founders(10, &cfg);
        for round in 1..=8 {
            let outcome = complete(&mut ecology, &cfg, &[0.0; 10], actions(), 12);
            assert_eq!(outcome.birth_opportunities, 1);
            assert_eq!(ecology.birth_credit, round);
            if round < 8 {
                assert_eq!((outcome.births, outcome.deferred_births), (0, 1));
            } else {
                assert_eq!((outcome.births, outcome.deferred_births), (1, 0));
            }
        }
    }

    #[test]
    fn one_context_floor_permits_replacement_immediately_after_evaluation() {
        let cfg = EcologyConfig {
            max_population: 2,
            trial_contexts: 1,
            ..config()
        };
        let mut ecology = founders(2, &cfg);
        let outcome = complete(&mut ecology, &cfg, &[-1.0, 1.0], actions(), 3);
        assert_eq!((outcome.births, outcome.competitive_deaths), (1, 1));
        assert_eq!(outcome.events[0].evaluated_contexts, 1);
    }

    #[test]
    fn ancient_lucky_and_bad_evidence_age_out_of_sensors_and_actual_selection() {
        let cfg = EcologyConfig {
            max_population: 2,
            ..config()
        };
        let mut lucky = founders(2, &cfg);
        let mut unlucky = lucky.clone();
        complete(&mut lucky, &cfg, &[1.0, -1.0], actions(), 10);
        complete(&mut unlucky, &cfg, &[-1.0, 1.0], actions(), 10);
        for _ in 0..3 {
            complete(&mut lucky, &cfg, &[-1.0, 1.0], actions(), 10);
            complete(&mut unlucky, &cfg, &[-1.0, 1.0], actions(), 10);
        }
        assert_eq!(lucky.organisms[0].selection_rank(), 0.25);
        assert_eq!(unlucky.organisms[0].selection_rank(), 0.0);
        for seed in 0..32 {
            let mut a = lucky.clone();
            let mut b = unlucky.clone();
            let advance = |ecology: &mut Ecology| {
                let plan = ecology.prepare(&cfg).unwrap();
                let selection = ecology
                    .record_advantages(&cfg, &plan, &[-1.0, 1.0])
                    .unwrap();
                assert_eq!(ecology.sensors(&cfg)[0][3], 0.0);
                assert_eq!(ecology.sensors(&cfg)[1][3], 1.0);
                let tick = outputs(ecology, actions());
                ecology.finish(&cfg, plan, selection, &tick, seed).unwrap()
            };
            assert_eq!(
                serde_json::to_value(advance(&mut a)).unwrap(),
                serde_json::to_value(advance(&mut b)).unwrap()
            );
            assert_eq!(a.organisms, b.organisms);
        }
    }

    #[test]
    fn repeated_evidence_outweighs_latest_reversal_in_both_full_support_lotteries() {
        let cfg = EcologyConfig {
            max_population: 2,
            ..config()
        };
        let mut template = founders(2, &cfg);
        for _ in 0..4 {
            complete(&mut template, &cfg, &[-10.0, -1.0], actions(), 10);
        }
        let mut births = [0; 2];
        let mut deaths = [0; 2];
        for seed in 0..2048 {
            let mut ecology = template.clone();
            let outcome = complete(&mut ecology, &cfg, &[-1.0, -10.0], actions(), seed);
            assert_eq!((outcome.births, outcome.competitive_deaths), (1, 1));
            for event in outcome.events {
                let row = if event.reason == "birth" {
                    let row = event.parent_id.unwrap() as usize;
                    births[row] += 1;
                    row
                } else {
                    let row = event.organism_id as usize;
                    deaths[row] += 1;
                    row
                };
                assert_eq!(event.selection_rank, if row == 0 { 0.25 } else { 0.75 });
                assert_eq!(event.predictive_rank, if row == 0 { 1.0 } else { 0.0 });
            }
        }
        assert!(births[1] > 5 * births[0] && births[0] > 50);
        assert!(deaths[0] > 5 * deaths[1] && deaths[1] > 50);
    }

    #[test]
    fn tied_negative_evidence_is_neutral_in_actual_parent_and_victim_selection() {
        let cfg = EcologyConfig {
            max_population: 2,
            trial_contexts: 1,
            ..config()
        };
        let template = founders(2, &cfg);
        let mut births = [0; 2];
        let mut deaths = [0; 2];
        for seed in 0..1024 {
            let mut ecology = template.clone();
            let outcome = complete(&mut ecology, &cfg, &[-9.0; 2], actions(), seed);
            for event in outcome.events {
                assert_eq!(event.selection_rank, 0.5);
                if event.reason == "birth" {
                    births[event.parent_id.unwrap() as usize] += 1;
                } else {
                    deaths[event.organism_id as usize] += 1;
                }
            }
        }
        assert!(births
            .iter()
            .chain(&deaths)
            .all(|&count| (400..625).contains(&count)));
    }

    #[test]
    fn serialized_resume_replays_nonempty_history_credit_events_and_mutations_exactly() {
        let cfg = EcologyConfig {
            max_population: 6,
            ..config()
        };
        let mut uninterrupted = founders(4, &cfg);
        let controls = LifeActions::from_values([4.5, 0.25]);
        let advance = |ecology: &mut Ecology| {
            let advantages: Vec<_> = ecology
                .organisms
                .iter()
                .map(|o| (o.id % 7) as f64 - 3.0)
                .collect();
            complete(ecology, &cfg, &advantages, controls, 613)
        };
        advance(&mut uninterrupted);
        assert_eq!(uninterrupted.birth_credit, 4);
        assert!(uninterrupted
            .organisms
            .iter()
            .all(|o| !o.rank_history.is_empty()));
        let mut resumed: Ecology =
            serde_json::from_slice(&serde_json::to_vec(&uninterrupted).unwrap()).unwrap();
        resumed.validate(&cfg).unwrap();
        for _ in 0..20 {
            assert_eq!(
                serde_json::to_value(advance(&mut uninterrupted)).unwrap(),
                serde_json::to_value(advance(&mut resumed)).unwrap()
            );
            assert_eq!(
                serde_json::to_value(&uninterrupted).unwrap(),
                serde_json::to_value(&resumed).unwrap()
            );
        }
    }

    #[test]
    fn empty_guild_has_no_opportunities_or_reseeding() {
        let cfg = config();
        let mut ecology = founders(0, &cfg);
        for _ in 0..3 {
            let outcome = complete(&mut ecology, &cfg, &[], actions(), 1);
            assert_eq!(
                (
                    outcome.active,
                    outcome.birth_opportunities,
                    outcome.births,
                    outcome.population_after,
                    ecology.birth_credit
                ),
                (0, 0, 0, 0, 0)
            );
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
            assert_eq!(ecology.organisms[0].evaluated_contexts, 0);
        }
        let mut other = founders(1, &cfg);
        let other_plan = other.prepare(&cfg).unwrap();
        assert!(other.record_advantages(&cfg, &plan, &[0.0]).is_err());
        let selection = ecology.record_advantages(&cfg, &plan, &[0.0]).unwrap();
        assert!(ecology.record_advantages(&cfg, &plan, &[0.0]).is_err());
        assert_eq!(ecology.organisms[0].evaluated_contexts, 1);
        assert_eq!(ecology.organisms[0].rank_history, VecDeque::from([0.5]));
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
    fn changed_rows_residents_config_evidence_credit_and_outputs_are_rejected() {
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
            trial_contexts: cfg.trial_contexts + 1,
            ..cfg.clone()
        };
        assert!(ecology
            .record_advantages(&changed, &plan, &[0.0, 1.0])
            .is_err());
        for invalid in 0..7 {
            let mut ecology = founders(2, &cfg);
            complete(&mut ecology, &cfg, &[0.0, 1.0], actions(), 0);
            let plan = ecology.prepare(&cfg).unwrap();
            let selection = ecology.record_advantages(&cfg, &plan, &[0.0, 1.0]).unwrap();
            let mut tick = outputs(&ecology, actions());
            match invalid {
                0 => tick[0].state.clear(),
                1 => tick[0].state[0] = f32::NAN,
                2 => tick[0].actions.mutation_events = -1.0,
                3 => ecology.organisms[0].last_advantage = 1.0,
                4 => ecology.organisms[0].rank_history[0] = 0.5,
                5 => ecology.birth_credit = 0,
                _ => ecology.organisms[0].evaluated_contexts += 1,
            }
            assert!(ecology.finish(&cfg, plan, selection, &tick, 0).is_err());
            assert!(ecology.validate(&cfg).is_err());
        }
    }

    #[test]
    fn recovery_rejects_malformed_history_counts_credit_provenance_and_state() {
        let cfg = config();
        let mut ecology = founders(2, &cfg);
        complete(&mut ecology, &cfg, &[-1.0, 1.0], actions(), 0);
        let corruptions: Vec<Box<dyn Fn(&mut Ecology)>> = vec![
            Box::new(|e| e.organisms[0].last_advantage = f64::NAN),
            Box::new(|e| e.organisms[0].last_rank = -1.0),
            Box::new(|e| e.organisms[0].last_rank = 0.5),
            Box::new(|e| e.organisms[0].rank_history.clear()),
            Box::new(|e| e.organisms[0].rank_history.push_back(0.0)),
            Box::new(|e| e.organisms[0].rank_history[0] = f64::NAN),
            Box::new(|e| e.organisms[0].rank_history[0] = 1.1),
            Box::new(|e| e.organisms[0].evaluated_contexts = 0),
            Box::new(|e| e.organisms[0].evaluated_contexts = u64::MAX),
            Box::new(|e| e.birth_credit = 5),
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
        assert!(EcologyConfig {
            trial_contexts: 0,
            ..cfg.clone()
        }
        .validate()
        .is_err());
        assert!(EcologyConfig {
            trial_contexts: usize::MAX,
            ..cfg
        }
        .validate()
        .is_err());
    }

    #[test]
    fn organism_id_exhaustion_fails_without_wrapping_or_committing() {
        let cfg = EcologyConfig {
            trial_contexts: 1,
            ..config()
        };
        let mut ecology = founders(2, &cfg);
        ecology.next_id = u64::MAX;
        let plan = ecology.prepare(&cfg).unwrap();
        let selection = ecology.record_advantages(&cfg, &plan, &[0.0; 2]).unwrap();
        let tick = outputs(&ecology, actions());
        assert!(ecology.finish(&cfg, plan, selection, &tick, 1).is_err());
        assert_eq!(ecology.next_id, u64::MAX);
        assert_eq!(ecology.round, 0);
        assert!(ecology.validate(&cfg).is_err());
    }
}
