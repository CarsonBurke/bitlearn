//! Resource accounting and event scheduling; model execution belongs to CUDA.
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use anyhow::{ensure, Context, Result};
use rand::{distributions::Open01, Rng};
use serde::{Deserialize, Serialize};

#[cfg(test)]
use super::collective_life::LifeActions;
use super::collective_life::{
    EcologicalGenome, LifeOutput, MutationReport, MAX_BIRTH_ATTEMPTS, MAX_MUTATION_EVENTS,
    REFERENCE_WORK, SENSOR_COUNT,
};
use crate::rng::stream_rng;

const ACTIVITY: u64 = 0x4543_0001;
const DEATH_COIN: u64 = 0x4543_0002;
const DEATH_TIME: u64 = 0x4543_0003;
const BIRTH_TIME: u64 = 0x4543_0004;
const MUTATION: u64 = 0x4544_0000;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EcologyConfig {
    pub max_population: usize,
    pub max_body_nodes: usize,
    pub memory_bytes: usize,
    pub window_bytes: usize,
    pub resource_supply: f64,
    pub initial_reserve: f64,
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
        ensure!(
            nonnegative(self.resource_supply),
            "resource_supply must be finite and nonnegative"
        );
        ensure!(
            nonnegative(self.initial_reserve),
            "initial_reserve must be finite and nonnegative"
        );
        let per_byte = self
            .max_body_nodes
            .checked_mul(8)
            .and_then(|n| n.checked_add(256))
            .context("semantic work overflow")?;
        self.window_bytes
            .checked_mul(per_byte)
            .and_then(|n| n.checked_add(self.memory_bytes))
            .and_then(|n| n.checked_add(super::collective_life::MAX_LIFE_NODES))
            .context("semantic work overflow")?;
        self.memory_bytes
            .checked_add(8 * MAX_MUTATION_EVENTS as usize)
            .context("assembly bound overflow")?;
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
    pub balance: f64,
    pub born_at: f64,
    pub last_birth: Option<f64>,
    pub offspring: u64,
    pub controller_state: Vec<f32>,
    pub awake: bool,
    pub last_income: f64,
    pub last_cost: f64,
}

#[derive(Clone, Debug, Default)]
enum Phase {
    #[default]
    Idle,
    Prepared(Arc<()>),
    Funded(Arc<()>),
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

/// Move-only receipt. Public prediction rows refer to the post-starvation population.
#[derive(Debug)]
pub struct RoundPlan {
    pub active_rows: Vec<usize>,
    round: u64,
    token: Arc<()>,
    config: EcologyConfig,
    residents: Vec<(u64, f64)>,
    balance_before: f64,
    maintenance: f64,
    death_discarded: f64,
    starvation_deaths: usize,
    events: Vec<LifeEvent>,
}

/// Move-only receipt proving that this round's income step completed, even at zero income.
#[derive(Debug)]
pub struct Income {
    token: Arc<()>,
    round: u64,
    residents: Vec<(u64, f64)>,
    pub distributed: f64,
    pub unclaimed_supply: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LifeEvent {
    pub organism_id: u64,
    pub parent_id: Option<u64>,
    pub time: f64,
    pub reason: String,
    pub offered_budget: f64,
    pub construction: f64,
    pub endowment: f64,
    pub discarded: f64,
    pub mutation: Option<MutationReport>,
}

impl LifeEvent {
    fn new(organism: &Organism, time: f64, reason: &str) -> Self {
        Self {
            organism_id: organism.id,
            parent_id: organism.parent_id,
            time,
            reason: reason.into(),
            offered_budget: 0.0,
            construction: 0.0,
            endowment: 0.0,
            discarded: 0.0,
            mutation: None,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RoundOutcome {
    pub round: u64,
    pub active: usize,
    pub dormant: usize,
    pub births: usize,
    pub starvation_deaths: usize,
    pub programmed_deaths: usize,
    pub blocked_capacity: usize,
    pub blocked_funding: usize,
    pub blocked_maturity: usize,
    pub blocked_cooldown: usize,
    pub maintenance: f64,
    pub construction: f64,
    pub income: f64,
    pub unclaimed_supply: f64,
    pub death_discarded: f64,
    pub balance_before: f64,
    pub balance_after: f64,
    pub events: Vec<LifeEvent>,
}

pub fn awake_cost(genome: &EcologicalGenome, window_bytes: usize) -> f64 {
    (window_bytes as f64 * (256.0 + 8.0 * genome.predictor.node_count() as f64)
        + genome.memory_bytes() as f64
        + genome.life.nodes.len() as f64)
        / REFERENCE_WORK
}

pub fn dormant_cost(genome: &EcologicalGenome) -> f64 {
    (genome.memory_bytes() as f64 + genome.life.nodes.len() as f64) / REFERENCE_WORK
}

fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}

// Compensated aggregation keeps the ledger independent of long population sums.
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

fn ratio(value: f64, scale: f64) -> f32 {
    // Avoid overflow in value + scale at extreme but valid balances.
    if value > scale {
        (1.0 / (1.0 + scale / value)) as f32
    } else {
        (value / scale / (1.0 + value / scale)) as f32
    }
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
            let balance = cfg.initial_reserve * awake_cost(&genome, cfg.window_bytes);
            ensure!(nonnegative(balance), "founder reserve overflow");
            organisms.push(Organism {
                id: index as u64,
                parent_id: None,
                controller_state: genome.life.initial_state(),
                genome,
                balance,
                born_at: 0.0,
                last_birth: None,
                offspring: 0,
                awake: true,
                last_income: 0.0,
                last_cost: 0.0,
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
                nonnegative(organism.balance)
                    && nonnegative(organism.last_income)
                    && nonnegative(organism.last_cost),
                "invalid organism resources"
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
        ensure!(
            nonnegative(self.total_balance()),
            "aggregate balance overflow"
        );
        Ok(())
    }

    pub fn total_balance(&self) -> f64 {
        sum(self.organisms.iter().map(|o| o.balance))
    }

    fn residents(&self) -> Vec<(u64, f64)> {
        self.organisms.iter().map(|o| (o.id, o.balance)).collect()
    }

    fn check_plan(&self, cfg: &EcologyConfig, plan: &RoundPlan) -> Result<()> {
        ensure!(
            self.round == plan.round && *cfg == plan.config,
            "round/configuration mismatch"
        );
        ensure!(
            plan.active_rows.iter().copied().eq(self
                .organisms
                .iter()
                .enumerate()
                .filter_map(|(row, o)| o.awake.then_some(row))),
            "prediction rows changed during round"
        );
        ensure!(
            plan.residents
                .iter()
                .map(|(id, _)| *id)
                .eq(self.organisms.iter().map(|o| o.id)),
            "resident identity changed during round"
        );
        self.validate_population(cfg, self.round as f64)
    }

    pub fn prepare(&mut self, cfg: &EcologyConfig) -> Result<RoundPlan> {
        self.validate(cfg)?;
        ensure!(self.round < u32::MAX as u64, "round namespace exhausted");
        let token = Arc::new(());
        let balance_before = self.total_balance();
        let mut costs = Vec::with_capacity(self.organisms.len());
        let mut discarded = Vec::new();
        let mut events = Vec::new();
        self.organisms.retain_mut(|organism| {
            let awake = awake_cost(&organism.genome, cfg.window_bytes);
            let dormant = dormant_cost(&organism.genome);
            organism.awake &= organism.balance >= awake;
            let cost = if organism.awake { awake } else { dormant };
            if organism.balance < cost {
                let mut event = LifeEvent::new(organism, self.round as f64, "starvation");
                event.discarded = organism.balance;
                events.push(event);
                discarded.push(organism.balance);
                return false;
            }
            organism.balance -= cost;
            organism.last_cost = cost;
            organism.last_income = 0.0;
            costs.push(cost);
            true
        });
        events.sort_by_key(|event| event.organism_id);
        let plan = RoundPlan {
            active_rows: self
                .organisms
                .iter()
                .enumerate()
                .filter_map(|(i, o)| o.awake.then_some(i))
                .collect(),
            round: self.round,
            token: Arc::clone(&token),
            config: cfg.clone(),
            residents: self.residents(),
            balance_before,
            maintenance: sum(costs),
            death_discarded: sum(discarded),
            starvation_deaths: events.len(),
            events,
        };
        self.phase = Phase::Prepared(token);
        Ok(plan)
    }

    pub fn distribute_income(
        &mut self,
        cfg: &EcologyConfig,
        plan: &RoundPlan,
        credits: &[f64],
    ) -> Result<Income> {
        ensure!(
            matches!(&self.phase, Phase::Prepared(token) if Arc::ptr_eq(token, &plan.token)),
            "income requires this ecology's prepared round"
        );
        self.check_plan(cfg, plan)?;
        ensure!(
            self.residents() == plan.residents,
            "balances changed after preparation"
        );
        ensure!(
            credits.len() == plan.active_rows.len() && credits.iter().all(|v| v.is_finite()),
            "credits must be finite and aligned with awake prediction rows"
        );
        let maximum = credits.iter().copied().fold(0.0, f64::max);
        let denominator = if maximum > 0.0 {
            sum(credits.iter().map(|v| v.max(0.0) / maximum))
        } else {
            0.0
        };
        let mut remaining = cfg.resource_supply;
        let mut payments = Vec::with_capacity(credits.len());
        for (&row, &credit) in plan.active_rows.iter().zip(credits) {
            let payment = if denominator > 0.0 {
                (cfg.resource_supply * ((credit.max(0.0) / maximum) / denominator)).min(remaining)
            } else {
                0.0
            };
            ensure!(
                nonnegative(self.organisms[row].balance + payment),
                "income balance overflow"
            );
            remaining -= payment;
            payments.push(payment);
        }
        let distributed = sum(payments.iter().copied());
        ensure!(distributed.is_finite(), "aggregate income overflow");
        for (&row, payment) in plan.active_rows.iter().zip(payments) {
            self.organisms[row].balance += payment;
            self.organisms[row].last_income = payment;
        }
        self.phase = Phase::Funded(Arc::clone(&plan.token));
        Ok(Income {
            token: Arc::clone(&plan.token),
            round: self.round,
            residents: self.residents(),
            distributed,
            unclaimed_supply: (cfg.resource_supply - distributed).max(0.0),
        })
    }

    /// Read after income, before the CUDA tick. Age and time refer to this round's start.
    pub fn sensors(&self, cfg: &EcologyConfig) -> Vec<[f32; SENSOR_COUNT]> {
        self.organisms
            .iter()
            .map(|o| {
                let cost = awake_cost(&o.genome, cfg.window_bytes);
                let age = self.round as f64 - o.born_at;
                let since_birth = self.round as f64 - o.last_birth.unwrap_or(o.born_at);
                [
                    ratio(o.balance, cost),
                    ratio(age, 1.0),
                    ratio(since_birth, 1.0),
                    ratio(o.last_income, cost),
                    ratio(o.last_cost, cost),
                    (self.organisms.len() as f64 / cfg.max_population as f64) as f32,
                    ratio(o.offspring as f64, 1.0),
                    if o.awake { 1.0 } else { 0.0 },
                ]
            })
            .collect()
    }

    pub fn finish(
        &mut self,
        cfg: &EcologyConfig,
        plan: RoundPlan,
        income: Income,
        outputs: &[LifeOutput],
        seed: u64,
    ) -> Result<RoundOutcome> {
        ensure!(
            matches!(&self.phase, Phase::Funded(token) if Arc::ptr_eq(token, &plan.token))
                && Arc::ptr_eq(&income.token, &plan.token)
                && income.round == self.round,
            "finish requires this ecology's completed income step"
        );
        // A consumed, failed finish can never be retried or checkpointed. The runner
        // discards its staged clone, including on a later GPU/development failure.
        self.phase = Phase::Failed;
        self.check_plan(cfg, &plan)?;
        ensure!(
            nonnegative(income.distributed)
                && nonnegative(income.unclaimed_supply)
                && income.unclaimed_supply == (cfg.resource_supply - income.distributed).max(0.0)
                && income.distributed
                    == sum(plan
                        .active_rows
                        .iter()
                        .map(|&row| self.organisms[row].last_income)),
            "income receipt was changed"
        );
        ensure!(
            self.residents() == income.residents,
            "balances changed after income"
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
        let scheduled = schedule(self.round, &self.organisms, outputs, seed);
        let mut outcome = RoundOutcome {
            round: self.round,
            active: plan.active_rows.len(),
            dormant: self.organisms.len() - plan.active_rows.len(),
            births: 0,
            starvation_deaths: plan.starvation_deaths,
            programmed_deaths: 0,
            blocked_capacity: 0,
            blocked_funding: 0,
            blocked_maturity: 0,
            blocked_cooldown: 0,
            maintenance: plan.maintenance,
            construction: 0.0,
            income: income.distributed,
            unclaimed_supply: income.unclaimed_supply,
            death_discarded: plan.death_discarded,
            balance_before: plan.balance_before,
            balance_after: 0.0,
            events: plan.events,
        };
        for (organism, output) in self.organisms.iter_mut().zip(outputs) {
            organism.controller_state.clone_from(&output.state);
            organism.awake = stream_rng(seed ^ ACTIVITY ^ (self.round << 32), organism.id)
                .gen_bool(output.actions.activity);
        }
        self.apply_events(cfg, outputs, seed, &scheduled, &mut outcome)?;
        outcome.balance_after = self.total_balance();
        let expected = outcome.balance_before + outcome.income
            - outcome.maintenance
            - outcome.construction
            - outcome.death_discarded;
        let scale = outcome
            .balance_before
            .max(outcome.income)
            .max(outcome.maintenance)
            .max(outcome.construction)
            .max(outcome.death_discarded)
            .max(outcome.balance_after)
            .max(1.0);
        ensure!(
            expected.is_finite()
                && (outcome.balance_after - expected).abs() <= 128.0 * f64::EPSILON * scale,
            "resource ledger failed conservation"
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
        seed: u64,
        scheduled: &[ScheduledEvent],
        outcome: &mut RoundOutcome,
    ) -> Result<()> {
        // Append newborns, but keep original row indices stable until every event is done.
        let rows: HashMap<u64, usize> = self
            .organisms
            .iter()
            .enumerate()
            .map(|(i, o)| (o.id, i))
            .collect();
        let mut dead = HashSet::new();
        let mut construction = Vec::new();
        let mut discarded = vec![outcome.death_discarded];
        for event in scheduled {
            if dead.contains(&event.id) {
                continue;
            }
            let row = rows[&event.id];
            if event.death {
                let organism = &self.organisms[row];
                let mut record = LifeEvent::new(organism, event.time, "programmed_death");
                record.discarded = organism.balance;
                discarded.push(organism.balance);
                outcome.events.push(record);
                dead.insert(event.id);
                outcome.programmed_deaths += 1;
                continue;
            }
            let actions = &outputs[row].actions;
            let parent = &mut self.organisms[row];
            let mut record = LifeEvent::new(parent, event.time, "birth");
            if event.time - parent.born_at < actions.maturity {
                outcome.blocked_maturity += 1;
                record.reason = "immature".into();
                outcome.events.push(record);
                continue;
            }
            if parent
                .last_birth
                .is_some_and(|time| event.time - time < actions.cooldown)
            {
                outcome.blocked_cooldown += 1;
                record.reason = "cooldown".into();
                outcome.events.push(record);
                continue;
            }
            // NLL releases the parent borrow before checking the current living count.
            if self.organisms.len() - dead.len() >= cfg.max_population {
                outcome.blocked_capacity += 1;
                record.reason = "capacity".into();
                outcome.events.push(record);
                continue;
            }
            let parent = &mut self.organisms[row];
            let offered = actions.investment * parent.balance;
            record.offered_budget = offered;
            let assembly_bound =
                (cfg.memory_bytes as f64 + 8.0 * MAX_MUTATION_EVENTS) / REFERENCE_WORK;
            let minimum_work = cfg.window_bytes as f64 * 264.0 / REFERENCE_WORK;
            if offered < assembly_bound + minimum_work {
                outcome.blocked_funding += 1;
                record.reason = "funding_preflight".into();
                outcome.events.push(record);
                continue;
            }
            let mut child_genome = parent.genome.clone();
            let report = child_genome.mutate(
                &mut stream_rng(
                    seed ^ (MUTATION + event.ordinal as u64) ^ (self.round << 32),
                    parent.id,
                ),
                cfg.max_body_nodes,
                actions.mutation_events,
                actions.structural_probability,
            );
            child_genome.validate(cfg.max_body_nodes, cfg.memory_bytes)?;
            ensure!(
                report.events <= MAX_MUTATION_EVENTS as usize,
                "mutation event bound exceeded"
            );
            let assembly = (parent
                .genome
                .memory_bytes()
                .max(child_genome.memory_bytes()) as f64
                + 8.0 * report.events as f64)
                / REFERENCE_WORK;
            ensure!(
                assembly <= offered && assembly <= parent.balance,
                "assembly exceeds funded offer"
            );
            parent.balance -= assembly;
            construction.push(assembly);
            record.construction = assembly;
            record.mutation = Some(report);
            let endowment = offered - assembly;
            if endowment < awake_cost(&child_genome, cfg.window_bytes) {
                record.reason = "funding_endowment".into();
                outcome.blocked_funding += 1;
                outcome.events.push(record);
                continue;
            }
            let child_id = self.next_id;
            let next_id = self
                .next_id
                .checked_add(1)
                .context("organism ID space exhausted")?;
            let offspring = parent
                .offspring
                .checked_add(1)
                .context("offspring counter overflow")?;
            ensure!(
                endowment <= parent.balance,
                "endowment exceeds parent resources"
            );
            parent.balance -= endowment;
            parent.last_birth = Some(event.time);
            parent.offspring = offspring;
            let child = Organism {
                id: child_id,
                parent_id: Some(parent.id),
                controller_state: child_genome.life.initial_state(),
                genome: child_genome,
                balance: endowment,
                born_at: event.time,
                last_birth: None,
                offspring: 0,
                awake: true,
                last_income: 0.0,
                last_cost: 0.0,
            };
            record.organism_id = child_id;
            record.parent_id = child.parent_id;
            record.endowment = endowment;
            self.next_id = next_id;
            self.organisms.push(child);
            outcome.births += 1;
            outcome.events.push(record);
        }
        self.organisms
            .retain(|organism| !dead.contains(&organism.id));
        outcome.construction = sum(construction);
        outcome.death_discarded = sum(discarded);
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct ScheduledEvent {
    time: f64,
    death: bool,
    id: u64,
    ordinal: usize,
}

fn schedule(
    round: u64,
    organisms: &[Organism],
    outputs: &[LifeOutput],
    seed: u64,
) -> Vec<ScheduledEvent> {
    let mut events = Vec::new();
    for (organism, output) in organisms.iter().zip(outputs) {
        let actions = &output.actions;
        let root = seed ^ (round << 32);
        if stream_rng(root ^ DEATH_COIN, organism.id).gen_bool(actions.death_probability) {
            events.push(ScheduledEvent {
                time: round as f64 + stream_rng(root ^ DEATH_TIME, organism.id).gen::<f64>(),
                death: true,
                id: organism.id,
                ordinal: 0,
            });
        }
        if actions.birth_rate == 0.0 {
            continue;
        }
        let mut rng = stream_rng(root ^ BIRTH_TIME, organism.id);
        let mut offset = actions.birth_phase;
        for ordinal in 0..MAX_BIRTH_ATTEMPTS {
            let uniform: f64 = rng.sample(Open01);
            offset += -uniform.ln() / actions.birth_rate;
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
            resource_supply: 4.0,
            initial_reserve: 8.0,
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
        LifeActions::from_values([1.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    }

    fn outputs(ecology: &Ecology, actions: LifeActions) -> Vec<LifeOutput> {
        ecology
            .organisms
            .iter()
            .map(|o| LifeOutput {
                state: vec![0.875; o.controller_state.len()],
                actions: actions.clone(),
            })
            .collect()
    }

    fn complete(
        ecology: &mut Ecology,
        cfg: &EcologyConfig,
        credits: &[f64],
        actions: LifeActions,
        seed: u64,
    ) -> RoundOutcome {
        let plan = ecology.prepare(cfg).unwrap();
        let income = ecology.distribute_income(cfg, &plan, credits).unwrap();
        let outputs = outputs(ecology, actions);
        ecology.finish(cfg, plan, income, &outputs, seed).unwrap()
    }

    fn assert_conserved(outcome: &RoundOutcome) {
        let expected = outcome.balance_before + outcome.income
            - outcome.maintenance
            - outcome.construction
            - outcome.death_discarded;
        assert!(
            (outcome.balance_after - expected).abs() <= 1e-11 * outcome.balance_before.max(1.0)
        );
    }

    fn bare_outcome(ecology: &Ecology) -> RoundOutcome {
        RoundOutcome {
            round: ecology.round,
            active: 0,
            dormant: 0,
            births: 0,
            starvation_deaths: 0,
            programmed_deaths: 0,
            blocked_capacity: 0,
            blocked_funding: 0,
            blocked_maturity: 0,
            blocked_cooldown: 0,
            maintenance: 0.0,
            construction: 0.0,
            income: 0.0,
            unclaimed_supply: 0.0,
            death_discarded: 0.0,
            balance_before: ecology.total_balance(),
            balance_after: 0.0,
            events: Vec::new(),
        }
    }

    fn birth(id: u64, time: f64, ordinal: usize) -> ScheduledEvent {
        ScheduledEvent {
            time,
            death: false,
            id,
            ordinal,
        }
    }

    #[test]
    fn positive_aggregate_credit_only_and_negative_credit_survival() {
        let cfg = config();
        let mut ecology = founders(3, &cfg);
        let before: Vec<_> = ecology.organisms.iter().map(|o| o.balance).collect();
        let outcome = complete(&mut ecology, &cfg, &[-100.0, 1.0, 3.0], actions(), 9);
        assert_eq!(ecology.organisms.len(), 3);
        assert_eq!(outcome.income, 4.0);
        assert_eq!(outcome.unclaimed_supply, 0.0);
        assert_eq!(ecology.organisms[0].last_income, 0.0);
        assert_eq!(ecology.organisms[1].last_income, 1.0);
        assert_eq!(ecology.organisms[2].last_income, 3.0);
        assert_eq!(
            ecology.organisms[0].balance,
            before[0] - ecology.organisms[0].last_cost
        );
        assert_conserved(&outcome);
        let outcome = complete(&mut ecology, &cfg, &[-1.0, 0.0, -2.0], actions(), 9);
        assert_eq!(outcome.income, 0.0);
        assert_eq!(outcome.unclaimed_supply, cfg.resource_supply);
        assert_conserved(&outcome);
    }

    #[test]
    fn overflow_safe_positive_credit_normalization() {
        let cfg = config();
        let mut ecology = founders(2, &cfg);
        let outcome = complete(&mut ecology, &cfg, &[f64::MAX, f64::MAX], actions(), 4);
        assert_eq!(ecology.organisms[0].last_income, 2.0);
        assert_eq!(ecology.organisms[1].last_income, 2.0);
        assert_conserved(&outcome);
    }

    #[test]
    fn upkeep_fallback_dormancy_then_starvation_without_reseeding() {
        let cfg = config();
        let mut ecology = founders(2, &cfg);
        let dormant = dormant_cost(&ecology.organisms[0].genome);
        ecology.organisms[0].balance = dormant;
        ecology.organisms[1].balance = dormant / 2.0;
        let mut controls = actions();
        controls.activity = 0.0;
        let outcome = complete(&mut ecology, &cfg, &[], controls.clone(), 2);
        assert_eq!(outcome.starvation_deaths, 1);
        assert_eq!(outcome.active, 0);
        assert_eq!(outcome.dormant, 1);
        assert_eq!(outcome.income, 0.0);
        assert_eq!(ecology.organisms[0].balance, 0.0);
        assert!(!ecology.organisms[0].awake);
        assert_conserved(&outcome);
        let outcome = complete(&mut ecology, &cfg, &[], controls, 2);
        assert_eq!(outcome.starvation_deaths, 1);
        assert!(ecology.organisms.is_empty());
        assert_eq!(ecology.next_id, 2);
        assert_conserved(&outcome);
        let outcome = complete(&mut ecology, &cfg, &[], actions(), 2);
        assert_eq!(outcome.births, 0);
        assert!(ecology.organisms.is_empty());
    }

    #[test]
    fn activity_selects_next_round_and_sensors_report_paid_dormancy() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        let mut controls = actions();
        controls.activity = 0.0;
        complete(&mut ecology, &cfg, &[0.0], controls, 3);
        assert!(!ecology.organisms[0].awake);
        let plan = ecology.prepare(&cfg).unwrap();
        assert!(plan.active_rows.is_empty());
        let income = ecology.distribute_income(&cfg, &plan, &[]).unwrap();
        let sensors = ecology.sensors(&cfg);
        assert_eq!(sensors[0][7], 0.0);
        assert_eq!(sensors[0][3], 0.0);
        assert_eq!(sensors[0][1], 0.5);
        assert_eq!(
            ecology.organisms[0].last_cost,
            dormant_cost(&ecology.organisms[0].genome)
        );
        assert!(sensors
            .iter()
            .flatten()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let tick = outputs(&ecology, actions());
        ecology.finish(&cfg, plan, income, &tick, 3).unwrap();
        assert!(ecology.organisms[0].awake);
        assert_eq!(ecology.organisms[0].controller_state, vec![0.875]);
        let plan = ecology.prepare(&cfg).unwrap();
        assert_eq!(plan.active_rows, vec![0]);
    }

    #[test]
    fn funded_negative_contributor_reproduces_without_inherited_soma() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        ecology.organisms[0].balance = 100.0;
        let inherited = ecology.organisms[0].genome.clone();
        let mut controls = actions();
        controls.birth_rate = 64.0;
        let outcome = complete(&mut ecology, &cfg, &[-1.0], controls, 11);
        assert!(outcome.births > 0);
        assert_eq!(outcome.income, 0.0);
        assert_eq!(ecology.organisms[0].genome, inherited);
        assert_eq!(ecology.organisms[0].controller_state, vec![0.875]);
        for child in ecology.organisms.iter().skip(1) {
            assert_eq!(child.parent_id, Some(0));
            assert_eq!(child.genome, inherited);
            assert_eq!(child.controller_state, child.genome.life.initial_state());
            assert_ne!(
                child.controller_state,
                ecology.organisms[0].controller_state
            );
            assert!(child.awake);
            assert_eq!(child.last_income, 0.0);
            assert_eq!(child.last_cost, 0.0);
            assert_eq!(child.offspring, 0);
            assert!(child.last_birth.is_none());
            assert!(child.balance >= awake_cost(&child.genome, cfg.window_bytes));
        }
        assert_conserved(&outcome);
    }

    #[test]
    fn capacity_prevents_construction_without_eviction() {
        let mut cfg = config();
        cfg.max_population = 1;
        let mut ecology = founders(1, &cfg);
        ecology.organisms[0].balance = 100.0;
        let mut controls = actions();
        controls.birth_rate = 64.0;
        let outcome = complete(&mut ecology, &cfg, &[0.0], controls, 1);
        assert!(outcome.blocked_capacity > 0);
        assert_eq!(outcome.births, 0);
        assert_eq!(outcome.construction, 0.0);
        assert_eq!(ecology.organisms[0].id, 0);
        assert_eq!(ecology.next_id, 1);
        assert_conserved(&outcome);
    }

    #[test]
    fn underfunded_attempt_does_not_mutate_or_charge_assembly() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        ecology.organisms[0].balance = awake_cost(&ecology.organisms[0].genome, cfg.window_bytes);
        let mut controls = actions();
        controls.birth_rate = 64.0;
        controls.investment = 1.0;
        controls.mutation_events = 64.0;
        controls.structural_probability = 1.0;
        let inherited = ecology.organisms[0].genome.clone();
        let outcome = complete(&mut ecology, &cfg, &[0.0], controls, 1);
        assert!(outcome.blocked_funding > 0);
        assert_eq!(outcome.construction, 0.0);
        assert_eq!(outcome.births, 0);
        assert_eq!(ecology.organisms[0].genome, inherited);
        assert_conserved(&outcome);
    }

    #[test]
    fn constructed_but_underendowed_child_still_costs_assembly() {
        let cfg = config();
        let genome = EcologicalGenome::random(&mut stream_rng(1, 0), &mut stream_rng(2, 0), 8, 1);
        let mut ecology = Ecology::new(vec![genome], &cfg).unwrap();
        let offer =
            (cfg.memory_bytes as f64 + 8.0 * MAX_MUTATION_EVENTS + cfg.window_bytes as f64 * 264.0)
                / REFERENCE_WORK;
        ecology.organisms[0].balance = offer + 1e-12;
        let mut controls = actions();
        controls.investment = 1.0;
        let tick = outputs(&ecology, controls);
        let mut outcome = bare_outcome(&ecology);
        ecology
            .apply_events(&cfg, &tick, 1, &[birth(0, 0.5, 0)], &mut outcome)
            .unwrap();
        outcome.balance_after = ecology.total_balance();
        assert_eq!(outcome.births, 0);
        assert_eq!(outcome.blocked_funding, 1);
        assert!(outcome.construction > 0.0);
        assert_eq!(outcome.events[0].reason, "funding_endowment");
        assert_conserved(&outcome);
    }

    #[test]
    fn chronological_death_frees_capacity_but_dead_parent_cannot_reproduce() {
        let mut cfg = config();
        cfg.max_population = 2;
        let mut ecology = founders(2, &cfg);
        for organism in &mut ecology.organisms {
            organism.balance = 100.0;
        }
        let tick = outputs(&ecology, actions());
        let mut outcome = bare_outcome(&ecology);
        let mut events = vec![
            birth(0, 0.25, 0),
            birth(1, 0.25, 0),
            ScheduledEvent {
                time: 0.25,
                death: true,
                id: 0,
                ordinal: 0,
            },
        ];
        sort_events(&mut events);
        assert!(events[0].death);
        ecology
            .apply_events(&cfg, &tick, 1, &events, &mut outcome)
            .unwrap();
        outcome.balance_after = ecology.total_balance();
        assert_eq!(outcome.programmed_deaths, 1);
        assert_eq!(outcome.births, 1);
        assert_eq!(
            ecology.organisms.iter().map(|o| o.id).collect::<Vec<_>>(),
            vec![1, 2]
        );
        assert_eq!(ecology.organisms[1].parent_id, Some(1));
        assert_conserved(&outcome);
    }

    #[test]
    fn maturity_and_cooldown_use_actual_continuous_event_times() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        ecology.organisms[0].balance = 100.0;
        let mut controls = actions();
        controls.maturity = 0.25;
        controls.cooldown = 0.5;
        let tick = outputs(&ecology, controls);
        let mut outcome = bare_outcome(&ecology);
        ecology
            .apply_events(
                &cfg,
                &tick,
                1,
                &[
                    birth(0, 0.125, 0),
                    birth(0, 0.25, 1),
                    birth(0, 0.5, 2),
                    birth(0, 0.75, 3),
                ],
                &mut outcome,
            )
            .unwrap();
        outcome.balance_after = ecology.total_balance();
        assert_eq!(outcome.blocked_maturity, 1);
        assert_eq!(outcome.blocked_cooldown, 1);
        assert_eq!(outcome.births, 2);
        assert_eq!(ecology.organisms[0].last_birth, Some(0.75));
        assert_eq!(ecology.organisms[1].born_at, 0.25);
        assert_eq!(ecology.organisms[2].born_at, 0.75);
        assert_conserved(&outcome);
    }

    #[test]
    fn newborns_do_not_receive_parent_death_or_activity_actions() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        ecology.organisms[0].balance = 100.0;
        let mut controls = actions();
        controls.birth_rate = 64.0;
        controls.death_probability = 1.0;
        controls.activity = 0.0;
        let tick = outputs(&ecology, controls.clone());
        let seed = (0..1000)
            .find(|&seed| {
                schedule(0, &ecology.organisms, &tick, seed)
                    .first()
                    .is_some_and(|event| !event.death)
            })
            .unwrap();
        let outcome = complete(&mut ecology, &cfg, &[0.0], controls, seed);
        assert!(outcome.births > 0);
        assert_eq!(outcome.programmed_deaths, 1);
        assert_eq!(ecology.organisms.len(), outcome.births);
        assert!(ecology.organisms.iter().all(|child| child.id > 0
            && child.awake
            && child.offspring == 0
            && child.controller_state == child.genome.life.initial_state()));
        assert_conserved(&outcome);
    }

    #[test]
    fn birth_phase_rate_bound_and_rng_domains_are_independent() {
        let cfg = config();
        let ecology = founders(2, &cfg);
        let mut controls = actions();
        controls.birth_rate = 64.0;
        controls.birth_phase = 0.25;
        controls.death_probability = 1.0;
        let tick = outputs(&ecology, controls.clone());
        let events = schedule(0, &ecology.organisms, &tick, 10);
        let births: Vec<_> = events
            .iter()
            .filter(|e| !e.death)
            .map(|e| (e.id, e.time, e.ordinal))
            .collect();
        assert!(!births.is_empty());
        assert!(births
            .iter()
            .all(|(_, time, _)| *time > 0.25 && *time < 1.0));
        assert!(births.len() <= 2 * MAX_BIRTH_ATTEMPTS);
        controls.death_probability = 0.0;
        controls.activity = 0.0;
        controls.mutation_events = 64.0;
        let other = schedule(
            0,
            &ecology.organisms,
            &outputs(&ecology, controls.clone()),
            10,
        );
        assert_eq!(
            births,
            other
                .iter()
                .map(|e| (e.id, e.time, e.ordinal))
                .collect::<Vec<_>>()
        );
        let mut reversed = ecology.clone();
        reversed.organisms.reverse();
        let other = schedule(
            0,
            &reversed.organisms,
            &outputs(&reversed, controls.clone()),
            10,
        );
        assert_eq!(
            births,
            other
                .iter()
                .map(|e| (e.id, e.time, e.ordinal))
                .collect::<Vec<_>>()
        );
        controls.birth_phase = 1.0;
        assert!(schedule(0, &ecology.organisms, &outputs(&ecology, controls), 10).is_empty());
    }

    #[test]
    fn incomplete_repeated_foreign_and_failed_transactions_are_rejected() {
        let cfg = config();
        let mut ecology = founders(1, &cfg);
        let plan = ecology.prepare(&cfg).unwrap();
        assert!(ecology.validate(&cfg).is_err());
        assert!(ecology.prepare(&cfg).is_err());
        assert!(ecology.distribute_income(&cfg, &plan, &[]).is_err());
        assert!(ecology.distribute_income(&cfg, &plan, &[f64::NAN]).is_err());
        let mut other = founders(1, &cfg);
        let other_plan = other.prepare(&cfg).unwrap();
        assert!(other.distribute_income(&cfg, &plan, &[1.0]).is_err());
        let income = ecology.distribute_income(&cfg, &plan, &[0.0]).unwrap();
        assert!(ecology.distribute_income(&cfg, &plan, &[0.0]).is_err());
        assert!(ecology.finish(&cfg, plan, income, &[], 0).is_err());
        assert!(ecology.validate(&cfg).is_err());
        assert!(ecology.prepare(&cfg).is_err());
        assert_eq!(ecology.round, 0);
        let income = other.distribute_income(&cfg, &other_plan, &[0.0]).unwrap();
        let tick = outputs(&other, actions());
        other.finish(&cfg, other_plan, income, &tick, 0).unwrap();
        assert_eq!(other.round, 1);
        other.validate(&cfg).unwrap();
    }

    #[test]
    fn investment_transfers_only_offered_wealth_and_mutation_is_birth_local() {
        let cfg = config();
        let genome = EcologicalGenome::random(&mut stream_rng(42, 0), &mut stream_rng(43, 0), 2, 2);
        let mut ecology = Ecology::new(vec![genome], &cfg).unwrap();
        ecology.organisms[0].balance = 100.0;
        let inherited = ecology.organisms[0].genome.clone();
        let mut controls = actions();
        controls.investment = 0.25;
        controls.mutation_events = MAX_MUTATION_EVENTS;
        controls.structural_probability = 1.0;
        let tick = outputs(&ecology, controls);
        let mut outcome = bare_outcome(&ecology);
        ecology
            .apply_events(&cfg, &tick, 27, &[birth(0, 0.5, 0)], &mut outcome)
            .unwrap();
        outcome.balance_after = ecology.total_balance();
        assert_eq!(outcome.births, 1);
        assert_eq!(ecology.organisms[0].genome, inherited);
        assert_eq!(ecology.organisms[0].balance, 75.0);
        let child = &ecology.organisms[1];
        assert_ne!(child.genome, inherited);
        assert!(child.genome.predictor.node_count() != 2 || child.genome.life.nodes.len() != 2);
        assert_eq!(child.controller_state, child.genome.life.initial_state());
        let event = &outcome.events[0];
        assert_eq!(event.offered_budget, 25.0);
        assert_eq!(
            event.mutation.as_ref().unwrap().events,
            MAX_MUTATION_EVENTS as usize
        );
        assert_eq!(child.balance, 25.0 - event.construction);
        assert_conserved(&outcome);
    }

    #[test]
    fn checkpoint_validation_rejects_corrupt_resources_ids_state_and_time() {
        let cfg = config();
        let ecology = founders(2, &cfg);
        let encoded = serde_json::to_vec(&ecology).unwrap();
        let decoded: Ecology = serde_json::from_slice(&encoded).unwrap();
        decoded.validate(&cfg).unwrap();
        let corruptions: Vec<Box<dyn Fn(&mut Ecology)>> = vec![
            Box::new(|e| e.organisms[0].balance = -1.0),
            Box::new(|e| e.organisms[0].balance = f64::INFINITY),
            Box::new(|e| e.organisms[0].last_income = f64::NAN),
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
        let mut ecology = founders(1, &cfg);
        ecology.next_id = u64::MAX;
        ecology.organisms[0].balance = 100.0;
        let mut controls = actions();
        controls.birth_rate = 64.0;
        let plan = ecology.prepare(&cfg).unwrap();
        let income = ecology.distribute_income(&cfg, &plan, &[0.0]).unwrap();
        let tick = outputs(&ecology, controls);
        assert!(ecology.finish(&cfg, plan, income, &tick, 1).is_err());
        assert_eq!(ecology.next_id, u64::MAX);
        assert_eq!(ecology.round, 0);
        assert!(ecology.validate(&cfg).is_err());
    }
}
