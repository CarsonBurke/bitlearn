//! Generation metrics and reporting sinks.

use std::fs::OpenOptions;
use std::io::Write;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::chem::ChemProfile;
use crate::tb::TbLogger;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GenMetrics {
    pub generation: usize,
    pub best_score: f64,
    pub best_train_bpb: f64,
    pub median_train_bpb: f64,
    pub mean_train_bpb: f64,
    pub median_score: f64,
    pub best_val_bpb: Option<f64>,
    pub best_val_score: Option<f64>,
    pub gap_best_vs_unigram_train: f64,
    pub gap_best_vs_markov1_train: f64,
    /// Best raw bpb − position-wise bit-marginal oracle (selection quality; <0 beats prior).
    pub gap_best_vs_pos_marg_train: f64,
    pub median_gap_vs_pos_marg_train: f64,
    pub pos_marginal_train_bpb: f64,
    pub pos_marginal_val_bpb: f64,
    pub constant_train_bpb: f64,
    pub unigram_train_bpb: f64,
    pub markov1_train_bpb: f64,
    pub unigram_val_bpb: f64,
    pub markov1_val_bpb: f64,
    pub unigram_p1: f64,
    pub best_ops: usize,
    pub mean_ops: f64,
    pub best_compute: f64,
    /// Description rent the train best actually paid, in bpb — the model half
    /// of the two-part code, now inside `score`. See `fitness::description_rent`.
    pub best_description_bpb: f64,
    pub mean_description_bpb: f64,
    pub mean_genome_len: f64,
    pub max_genome_len: usize,
    pub min_genome_len: usize,
    pub birth_mean_mutation_rate: f64,
    pub birth_mean_l1_frac: f64,
    pub birth_frac_identical: f64,
    pub birth_mean_motor_drift: f64,
    pub birth_n: usize,
    pub birth_entropy_before: f64,
    pub birth_entropy_after: f64,
    /// Mean harness background mutation events per birth.
    pub birth_mean_mutation_events: f64,
    pub birth_content_before: f64,
    pub birth_content_after: f64,
    /// Mean cells the genome-level operators changed — the parent's own
    /// chemistry, plus crossover on the births where it fired. This is the
    /// quantity Eigen's error threshold bounds; `content_*` (mean |Δ|)
    /// conflates how many cells moved with how far, and hid a lethal mutation
    /// load for that reason.
    pub birth_cells_before: f64,
    /// Mean cells changed after the harness background.
    pub birth_cells_after: f64,
    /// Mean length change the genome-level operators made, in rungs
    /// (`log2(child/parent)`). Signed, so a drift shows its direction.
    pub birth_length_before: f64,
    /// The same after the harness length channel had its roll.
    pub birth_length_after: f64,
    /// Fraction of births that took a harness length step.
    pub birth_frac_length_step: f64,
    /// Mean fraction of its offered instructions the parent's replication
    /// program actually executed (1.0 = walked the whole phase).
    pub birth_chem_insn_frac: f64,
    /// Fraction of births whose replication phase stopped early because it
    /// could not afford the next word.
    ///
    /// Separates "the chemistry copied faithfully and changed nothing" from
    /// "the chemistry ran out of compute", which `birth_cells_before` alone
    /// reports identically. A rising number means replicators are reaching for
    /// tile ops they cannot pay for.
    pub birth_frac_chem_exhausted: f64,
    /// Fraction of sampled births whose child scores *differently* from its
    /// parent on a short train-prefix probe — the **expressed** mutation rate.
    ///
    /// This, not `birth_cells_before`/`_after`, is the quantity Eigen's error
    /// threshold bounds: a mutation on dead tape changes cells and changes
    /// nothing. It is a lower bound — a mutation expressed only outside the
    /// probe window reads as silent here.
    pub birth_expressed_frac: f64,
    /// Births the expressed-rate probe sampled (denominator of the fraction).
    pub birth_expressed_n: usize,
    /// Mean `cells_before` over births whose parent sits in the top decile of
    /// the gate — the quiet-replicator detector. A top decile breeding with
    /// materially less genome-level variation than the gate mean
    /// (`birth_cells_before`) is a lineage suppressing its own mutation load
    /// to make faithful copies of a champion. Under `--selection qd` there is
    /// no gate and parents come from the archive, so this measures the subset
    /// of archive draws that happen to rank in the batch's top decile — a
    /// looser signal, kept for continuity.
    pub birth_cells_before_top_decile: f64,
    /// Train window start, as a **codepoint** index into the rotating pool.
    /// Windows snap to codepoint starts so `BitSlice::as_str` stays valid for the
    /// categorical baselines; the organism still reads only bits.
    pub train_offset_cp: usize,
    /// Reproductive-weight decay length **in ranks**. Constant by construction —
    /// if this moves, the config changed, not the population.
    pub select_rank_tau: f64,
    /// Genomes in the exponential exploit gate. Systematic exploration may
    /// give ranks outside it descendants.
    pub select_pool: usize,
    /// Design-time marginal effective parent count of the complete
    /// exploit/exploration mixture.
    pub select_effective_n: f64,
    /// Design-time effective parent count of the gated exploit distribution.
    pub select_exploit_effective_n: f64,
    /// `exp(H)` over the generation's *actual* parent draws. `None` on the
    /// generation a run stops on, which never reaches birth.
    ///
    /// The one selection statistic worth watching. Its collapse to ~2 under the
    /// old score softmax is what this run's selection scheme exists to prevent,
    /// and it is measured the same way whichever scheme is running. Under rank
    /// selection it should track the mixture design value above. Its
    /// Miller-Madow correction is approximate for systematic (non-iid) draws.
    pub select_effective_n_realized: Option<f64>,
    /// Fraction of births assigned to full-support systematic exploration.
    /// Zero under QD, where archive-uniform selection remains its own law.
    pub select_explore_birth_frac: Option<f64>,
    /// Distinct replicating parents selected by exploration.
    pub select_explore_unique_pa: Option<usize>,
    /// Fraction of all births whose replicating parent came from below the
    /// exploit gate via exploration.
    pub select_below_gate_birth_frac: Option<f64>,
    /// Occupied MAP-Elites cells (`--selection qd` only) — the parent pool
    /// size under quality-diversity selection.
    pub qd_cells: Option<usize>,
    /// Occupied cells outside the exact-zero context bin: organisms whose
    /// prediction stream changes when lag-8-and-older sensor history is
    /// causally removed on the same fixed probe. Zero includes clocks and
    /// purely within-byte learners; the first persistent nonzero reading is
    /// the cross-byte discovery the mode exists to keep alive.
    pub qd_ctx_cells: Option<usize>,
    /// Fraction of this generation's candidate batch with nonzero context
    /// distance — the population-level version of the cell count above.
    /// Nonzero is still cheap for random tape that happens to consume old
    /// sensor slots; closing the score gap is the substantive readout.
    pub qd_ctx_nonzero_frac: Option<f64>,
    /// Best charged score standing in a `ctx > 0` cell. **The discovery
    /// readout**: this closing on `best_score` means a causally cross-byte
    /// predictor is becoming competitive. `None` when no such cell is occupied
    /// (or under `rank`).
    pub qd_ctx_best_score: Option<f64>,
    pub prog_mean_eff_len: Option<f64>,
    /// Mean cells read before ever written — the parameter-count complexity
    /// readout. See [`crate::pop::analytics::ProgramStats::mean_params`].
    pub prog_mean_params: Option<f64>,
    /// Executed ops that changed nothing because their destination dangled.
    pub prog_mean_null_frac: Option<f64>,
    /// Executed ops with at least one dangling operand — the measured price of
    /// position-independent addressing.
    pub prog_mean_dangling_frac: Option<f64>,
    /// Mean emission length in stream bits — the one decision the compute rent
    /// prices directly, and the readout for whether the population found byte
    /// alignment. See [`crate::pop::analytics::ProgramStats::mean_emit_bits`].
    pub prog_mean_emit_bits: Option<f64>,
    /// Mean sensor reach in stream bits.
    pub prog_mean_sensor_bits: Option<f64>,
    /// Gen-best emission length in stream bits.
    pub prog_best_emit_bits: Option<f64>,
    /// Fraction of the sample emitting a whole number of bytes per step.
    pub prog_frac_byte_aligned_emit: Option<f64>,
    pub prog_best_motor: Option<f64>,
    pub prog_frac_copy_at_predict: Option<f64>,
    pub prog_frac_sensor_to_motor_lerp: Option<f64>,
    pub eval_ms: u128,
    pub birth_ms: u128,
}

pub(super) fn append_metrics(path: &Path, m: &GenMetrics) -> anyhow::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    serde_json::to_writer(&mut f, m)?;
    f.write_all(b"\n")?;
    Ok(())
}

pub(super) fn log_chem_tb(tb: &mut TbLogger, step: i64, chem: &ChemProfile) {
    let _ = tb.add_scalar("chem/static_non_nop_frac", chem.static_non_nop_frac, step);
    let _ = tb.add_scalar(
        "chem/block_mac_cost_frac",
        chem.dynamic_block_mac_cost_frac,
        step,
    );
    let _ = tb.add_scalar(
        "chem/block_mac_optimal_fires",
        chem.block_mac_optimal_fires as f64,
        step,
    );
    let _ = tb.add_scalar(
        "chem/block_mac_suboptimal_fires",
        chem.block_mac_suboptimal_fires as f64,
        step,
    );
    let dyn_total: u64 = chem.dynamic_counts.iter().sum();
    let _ = tb.add_scalar("chem/dynamic_ops", dyn_total as f64, step);
    let _ = tb.add_scalar("chem/stalled_ops", chem.stalled_ops as f64, step);
    for (i, &c) in chem.dynamic_counts.iter().enumerate() {
        // Keep every named bin even at zero; only 8 and 14 are reserved.
        if c == 0 && matches!(i, 8 | 14) {
            continue;
        }
        let name = chem.opcode_names.get(i).map(|s| s.as_str()).unwrap_or("?");
        let _ = tb.add_scalar(&format!("chem/dyn/{name}"), c as f64, step);
    }
    for (i, &c) in chem
        .static_counts
        .iter()
        .enumerate()
        .filter(|(i, _)| !matches!(i, 8 | 14))
    {
        let name = chem.opcode_names.get(i).map(|s| s.as_str()).unwrap_or("?");
        let _ = tb.add_scalar(&format!("chem/static/{name}"), c as f64, step);
    }
}

pub(super) fn log_gen_tb(tb: &mut TbLogger, step: i64, m: &GenMetrics) {
    let pairs: Vec<(&str, f64)> = vec![
        ("fitness/best_score", m.best_score),
        ("fitness/best_train_bpb", m.best_train_bpb),
        ("fitness/median_train_bpb", m.median_train_bpb),
        ("fitness/mean_train_bpb", m.mean_train_bpb),
        ("fitness/median_score", m.median_score),
        (
            "fitness/gap_best_vs_unigram_train",
            m.gap_best_vs_unigram_train,
        ),
        (
            "fitness/gap_best_vs_markov1_train",
            m.gap_best_vs_markov1_train,
        ),
        (
            "fitness/gap_best_vs_pos_marg_train",
            m.gap_best_vs_pos_marg_train,
        ),
        (
            "fitness/median_gap_vs_pos_marg_train",
            m.median_gap_vs_pos_marg_train,
        ),
        ("compute/best_ops", m.best_ops as f64),
        ("compute/mean_ops", m.mean_ops),
        ("compute/best_compute", m.best_compute),
        ("compute/best_description_bpb", m.best_description_bpb),
        ("compute/mean_description_bpb", m.mean_description_bpb),
        ("genome/mean_len", m.mean_genome_len),
        ("genome/max_len", m.max_genome_len as f64),
        ("genome/min_len", m.min_genome_len as f64),
        ("wall/eval_ms", m.eval_ms as f64),
        ("baseline/unigram_train_bpb", m.unigram_train_bpb),
        ("baseline/markov1_train_bpb", m.markov1_train_bpb),
        ("baseline/pos_marginal_train_bpb", m.pos_marginal_train_bpb),
        ("baseline/pos_marginal_val_bpb", m.pos_marginal_val_bpb),
        ("select/rank_tau", m.select_rank_tau),
        ("select/pool", m.select_pool as f64),
        ("select/effective_n", m.select_effective_n),
        ("select/exploit_effective_n", m.select_exploit_effective_n),
    ];
    for (tag, v) in pairs {
        let _ = tb.add_scalar(tag, v, step);
    }
    if let Some(v) = m.select_effective_n_realized {
        let _ = tb.add_scalar("select/effective_n_realized", v, step);
    }
    if let Some(v) = m.select_explore_birth_frac {
        let _ = tb.add_scalar("select/explore_birth_frac", v, step);
    }
    if let Some(v) = m.select_explore_unique_pa {
        let _ = tb.add_scalar("select/explore_unique_pa", v as f64, step);
    }
    if let Some(v) = m.select_below_gate_birth_frac {
        let _ = tb.add_scalar("select/below_gate_birth_frac", v, step);
    }
    for (tag, v) in [
        ("qd/cells", m.qd_cells.map(|v| v as f64)),
        ("qd/ctx_cells", m.qd_ctx_cells.map(|v| v as f64)),
        ("qd/ctx_nonzero_frac", m.qd_ctx_nonzero_frac),
        ("qd/ctx_best_score", m.qd_ctx_best_score),
    ] {
        if let Some(v) = v {
            let _ = tb.add_scalar(tag, v, step);
        }
    }
    if let Some(v) = m.best_val_bpb {
        let _ = tb.add_scalar("fitness/best_val_bpb", v, step);
    }
    if let Some(v) = m.best_val_score {
        let _ = tb.add_scalar("fitness/best_val_score", v, step);
    }
    // Every optional program metric, not just the first one: these exist to
    // make a stalled run interpretable, and a metric that never reaches
    // TensorBoard cannot do that.
    for (tag, v) in [
        ("program/mean_eff_len", m.prog_mean_eff_len),
        ("program/mean_params", m.prog_mean_params),
        ("program/mean_null_frac", m.prog_mean_null_frac),
        ("program/mean_dangling_frac", m.prog_mean_dangling_frac),
        ("program/mean_emit_bits", m.prog_mean_emit_bits),
        ("program/mean_sensor_bits", m.prog_mean_sensor_bits),
        ("program/best_emit_bits", m.prog_best_emit_bits),
        (
            "program/frac_byte_aligned_emit",
            m.prog_frac_byte_aligned_emit,
        ),
        ("program/best_motor", m.prog_best_motor),
        ("program/frac_copy_at_predict", m.prog_frac_copy_at_predict),
        (
            "program/frac_sensor_to_motor_lerp",
            m.prog_frac_sensor_to_motor_lerp,
        ),
    ] {
        if let Some(v) = v {
            let _ = tb.add_scalar(tag, v, step);
        }
    }
    // Caller flushes once after birth tags (or immediately if no birth this gen).
}
