//! Constructive Boolean witnesses and frozen-program CUDA feedback interventions.
use std::path::PathBuf;
#[cfg(feature = "cuda")]
use std::{
    fs::{self, OpenOptions},
    io::Write,
};

#[cfg(feature = "cuda")]
use anyhow::Context;
use anyhow::{ensure, Result};
use clap::Args;
#[cfg(feature = "cuda")]
use rand::SeedableRng;
#[cfg(feature = "cuda")]
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};

use super::{fill_feedback, probability, transition_reference, Gate, Genome, Layout, State};
#[cfg(feature = "cuda")]
use super::{sample_genome, validate_genome, MODEL};

#[derive(Args, Clone, Debug)]
pub struct DiagnoseArgs {
    /// Optional integrity-checked champion; otherwise a corpus-blind random program.
    #[arg(long)]
    pub checkpoint: Option<PathBuf>,
    #[arg(long, default_value_t = 256)]
    pub gates: usize,
    #[arg(long, default_value_t = 128)]
    pub state_bits: usize,
    #[arg(long, default_value_t = 16)]
    pub prediction_bits: u32,
    #[arg(long, default_value_t = 1)]
    pub seed: u64,
    /// Raw-byte diagnostic source; never used for mutation. Omit for a disclosed synthetic probe.
    #[arg(long)]
    pub data: Option<PathBuf>,
    #[arg(long, default_value_t = 64)]
    pub window_bytes: usize,
    #[arg(long, default_value_t = 8)]
    pub windows: usize,
    /// Capture every transition through this many bits of the first window.
    #[arg(long, default_value_t = 512)]
    pub trace_bits: usize,
    /// New output file; existing reports are never overwritten.
    #[arg(long)]
    pub report: PathBuf,
    /// Optional standalone offline gate/memory viewer.
    #[arg(long)]
    pub html: Option<PathBuf>,
}

/// Executable constructions, never founders or evidence of evolved learning.
pub fn proof_report() -> Result<Value> {
    let mut witnesses = Vec::new();
    for (name, count) in [("NAND", 1), ("NOT", 1), ("AND", 2), ("OR", 3), ("XOR", 4)] {
        let layout = Layout {
            gates: count,
            state_bits: 2,
            prediction_bits: 1,
        };
        let base = layout.input_count() as u32;
        let zero = layout.state_bits as u32;
        let nand = |a, b| Gate {
            sources: [a, b, zero],
            table: 0x77,
        };
        let gates = match name {
            "NAND" => vec![nand(0, 1)],
            "NOT" => vec![nand(0, 0)],
            "AND" => vec![nand(0, 1), nand(base, base)],
            "OR" => vec![nand(0, 0), nand(1, 1), nand(base, base + 1)],
            _ => vec![
                nand(0, 1),
                nand(0, base),
                nand(1, base),
                nand(base + 1, base + 2),
            ],
        };
        let mut genome = Genome {
            gates,
            initial_state: vec![0, 0],
            next_state: vec![0, 1],
            outputs: vec![base + count as u32 - 1],
            initial_prediction: 0,
        };
        let mut cases = Vec::new();
        for a in 0..=1u8 {
            for b in 0..=1u8 {
                genome.initial_state = vec![a, b];
                let mut state = genome.initial();
                transition_reference(&layout, &genome, &mut state, false, false)?;
                let expected = match name {
                    "NAND" => 1 ^ (a & b),
                    "NOT" => 1 ^ a,
                    "AND" => a & b,
                    "OR" => a | b,
                    _ => a ^ b,
                };
                ensure!(
                    state.prediction == expected as u32,
                    "{name} construction failed"
                );
                ensure!(
                    state.bits == [a, b],
                    "logic fixture changed retained memory"
                );
                cases.push(json!({"a":a,"b":b,"output":state.prediction}));
            }
        }
        genome.initial_state.fill(0);
        witnesses.push(json!({"name":name,"layout":layout,"genome":genome,"cases":cases}));
    }
    let layout = Layout {
        gates: 1,
        state_bits: 1,
        prediction_bits: 2,
    };
    // Mux: old memory when invalid, revealed outcome when valid.
    let gate_wire = layout.input_count() as u32;
    let genome = Genome {
        gates: vec![Gate {
            sources: [0, 4, 3],
            table: 0xca,
        }],
        initial_state: vec![0],
        next_state: vec![gate_wire],
        outputs: vec![gate_wire, 0],
        initial_prediction: 1,
    };
    let mut state = genome.initial();
    let mut memory_cases = Vec::new();
    for (outcome, valid, expected_bits, expected_prediction) in [
        (true, true, 1, 1),
        (false, false, 1, 3),
        (false, true, 0, 2),
        (true, false, 0, 0),
    ] {
        let before = state.clone();
        let mut ports = vec![0; layout.port_count()];
        fill_feedback(&layout, &mut ports, before.prediction, outcome, valid);
        transition_reference(&layout, &genome, &mut state, outcome, valid)?;
        ensure!(
            state.bits == [expected_bits] && state.prediction == expected_prediction,
            "feedback/memory construction failed"
        );
        memory_cases.push(
            json!({"before":before,"outcome":outcome,"valid":valid,"ports":ports,"after":state}),
        );
    }
    let mut feedback_cases = Vec::new();
    for precision in [1, 2, 16, 31] {
        let layout = Layout {
            gates: 1,
            state_bits: 1,
            prediction_bits: precision,
        };
        let width = precision as usize;
        for q in [0, layout.prediction_mask() / 2, layout.prediction_mask()] {
            for outcome in [false, true] {
                for valid in [false, true] {
                    let mut ports = vec![0; layout.port_count()];
                    fill_feedback(&layout, &mut ports, q, outcome, valid);
                    let raw = ports[4 + width..]
                        .iter()
                        .enumerate()
                        .fold(0i64, |n, (bit, &value)| n | ((value as i64) << bit));
                    let residual = if raw & (1i64 << (precision + 1)) != 0 {
                        raw - (1i64 << (precision + 2))
                    } else {
                        raw
                    };
                    let expected = if valid {
                        (outcome as i64) * (1i64 << (precision + 1)) - (2 * q as i64 + 1)
                    } else {
                        0
                    };
                    ensure!(residual == expected, "feedback residual encoding failed");
                    ensure!(
                        ports[1] == 1 && ports[0] == 0 && ports[2] == valid as u8,
                        "feedback constants/valid failed"
                    );
                    if !valid {
                        ensure!(
                            ports.iter().enumerate().all(|(i, &v)| v == (i == 1) as u8),
                            "neutral feedback leaks information"
                        );
                    }
                    feedback_cases.push(json!({"precision":precision,"prediction":q,"outcome":outcome,"valid":valid,"ports":ports,"residual_numerator":residual}));
                }
            }
        }
    }
    let acquisition = acquisition_witness(|layout, genome, states, outcomes, valid| {
        let mut next = states.to_vec();
        for (i, state) in next.iter_mut().enumerate() {
            transition_reference(layout, genome, state, outcomes[i] != 0, valid[i] != 0)?;
        }
        Ok(next)
    })?;
    Ok(
        json!({"kind":"constructive_boolean_feedback_proof","logic":witnesses,"memory":{"layout":layout,"genome":genome,"cases":memory_cases},"feedback":feedback_cases,"acquisition":acquisition,
        "scope":"NAND is functionally complete: finite Boolean input/output mappings can be constructed with scalable gate count and depth. Writable bits extend this to finite-state transitions. These executable small witnesses are constructions, not evolved programs, learning results, or guarantees that fixed resources suffice.",
        "approximation":"Quantizing a continuous function on a compact domain gives arbitrarily fine finite approximations as input/output precision and circuit resources scale. This implementation restricts prediction precision to 1..31 bits and has finite memory/gates; it does not represent arbitrary real functions exactly.",
        "founders":"Only sample_genome creates evolutionary founders; none of these witnesses is inserted into evolution."}),
    )
}

/// A constructed two-bit saturating counter, not a supplied evolutionary seed.
fn acquisition_witness(
    mut transition: impl FnMut(&Layout, &Genome, &[State], &[u8], &[u8]) -> Result<Vec<State>>,
) -> Result<Value> {
    let layout = Layout {
        gates: 4,
        state_bits: 2,
        prediction_bits: 2,
    };
    let ports = layout.state_bits as u32;
    let first = layout.input_count() as u32;
    let sign = ports + 2 * layout.prediction_bits + 5;
    let routes = vec![first + 2, first + 3];
    let genome = Genome {
        gates: vec![
            Gate {
                sources: [0, 1, sign],
                table: 0x4d,
            },
            Gate {
                sources: [0, 1, sign],
                table: 0x8e,
            },
            Gate {
                sources: [0, first, ports + 2],
                table: 0xca,
            },
            Gate {
                sources: [1, first + 1, ports + 2],
                table: 0xca,
            },
        ],
        initial_state: vec![1, 0],
        initial_prediction: 1,
        next_state: routes.clone(),
        outputs: routes,
    };
    let mut states = vec![genome.initial(); 3];
    let mut frames = Vec::new();
    for bit in 0..17 {
        let (outcomes, valid, phase) = if bit < 8 {
            ([1, 0, 1], [1, 1, 0], "experience")
        } else if bit < 16 {
            ([0, 1, 0], [0, 0, 0], "retention_without_feedback")
        } else {
            ([0, 1, 0], [1, 1, 0], "one_opposite_reveal")
        };
        let next = transition(&layout, &genome, &states, &outcomes, &valid)?;
        ensure!(
            next.len() == 3,
            "construction transition omitted a condition"
        );
        let mut conditions = Vec::new();
        for i in 0..3 {
            let mut ports = vec![0; layout.port_count()];
            fill_feedback(
                &layout,
                &mut ports,
                states[i].prediction,
                outcomes[i] != 0,
                valid[i] != 0,
            );
            conditions.push(json!({"name":(["positive","negative","unexposed"][i]),"before":states[i],"after":next[i],"input":outcomes[i],"valid":valid[i] != 0,"ports":ports}));
        }
        frames.push(json!({"bit":bit,"phase":phase,"conditions":conditions}));
        states = next;
        if bit == 15 {
            ensure!(
                states[0]
                    == (State {
                        bits: vec![1, 1],
                        prediction: 3
                    })
                    && states[1]
                        == (State {
                            bits: vec![0, 0],
                            prediction: 0
                        })
                    && states[2] == genome.initial(),
                "constructed acquisition/retention failed"
            );
            let prior = probability(&layout, states[2].prediction);
            ensure!(
                -probability(&layout, states[0].prediction).log2() < -prior.log2()
                    && -(1.0 - probability(&layout, states[1].prediction)).log2()
                        < -(1.0 - prior).log2(),
                "constructed experience did not improve matched query prediction"
            );
        }
    }
    ensure!(
        states[0]
            == (State {
                bits: vec![0, 1],
                prediction: 2
            })
            && states[1]
                == (State {
                    bits: vec![1, 0],
                    prediction: 1
                }),
        "constructed update discarded rather than incrementally revised memory"
    );
    Ok(
        json!({"layout":layout,"genome":genome,"frames":frames,"interpretation":"Deliberately constructed 4-gate signed-error counter acquires a prediction, retains it with feedback absent, and updates it one step on reversal. This demonstrates a representable learning computation, not evolutionary discovery. The runtime supplies neither this counter nor its truth tables to founders."}),
    )
}

#[cfg(feature = "cuda")]
fn cuda_construction_report(proof: &Value) -> Result<Value> {
    let mut logic = Vec::new();
    for witness in proof["logic"]
        .as_array()
        .context("missing logic witnesses")?
    {
        let layout: Layout = serde_json::from_value(witness["layout"].clone())?;
        let genome: Genome = serde_json::from_value(witness["genome"].clone())?;
        let cases = witness["cases"].as_array().context("missing logic cases")?;
        let states: Vec<State> = cases
            .iter()
            .map(|case| State {
                bits: vec![
                    case["a"].as_u64().unwrap() as u8,
                    case["b"].as_u64().unwrap() as u8,
                ],
                prediction: genome.initial_prediction,
            })
            .collect();
        let mut engine = super::cuda::Engine::new(&layout)?;
        let next = engine.transition(
            &vec![genome.clone(); states.len()],
            &states,
            &vec![0; states.len()],
            &vec![0; states.len()],
        )?;
        for (i, after) in next.iter().enumerate() {
            ensure!(
                after.prediction as u64 == cases[i]["output"].as_u64().unwrap()
                    && after.bits == states[i].bits,
                "CUDA logic witness failed"
            );
        }
        logic.push(json!({"name":witness["name"],"before":states,"after":next,"execution_mode":engine.mode()}));
    }
    let layout = Layout {
        gates: 4,
        state_bits: 2,
        prediction_bits: 2,
    };
    let mut engine = super::cuda::Engine::new(&layout)?;
    let acquisition = acquisition_witness(|expected, genome, states, outcomes, valid| {
        ensure!(*expected == layout, "construction layout mismatch");
        engine.transition(&vec![genome.clone(); states.len()], states, outcomes, valid)
    })?;
    Ok(
        json!({"logic":logic,"acquisition":acquisition,"execution_mode":engine.mode(),"provenance":"Every construction state in this section is produced by CUDA Engine::transition. Constructions are diagnostic-only, never founders."}),
    )
}

#[cfg(feature = "cuda")]
fn inspection_gates(
    layout: &Layout,
    genome: &Genome,
    before: &State,
    after: &State,
    ports: &[u8],
) -> Result<Vec<u8>> {
    let mut wires = Vec::with_capacity(layout.wire_count());
    wires.extend_from_slice(&before.bits);
    wires.extend_from_slice(ports);
    for gate in &genome.gates {
        let index = wires[gate.sources[0] as usize]
            | (wires[gate.sources[1] as usize] << 1)
            | (wires[gate.sources[2] as usize] << 2);
        wires.push((gate.table >> index) & 1);
    }
    ensure!(
        genome
            .next_state
            .iter()
            .enumerate()
            .all(|(i, &source)| after.bits[i] == wires[source as usize]),
        "CUDA memory disagrees with inspected gate routing"
    );
    let prediction = genome
        .outputs
        .iter()
        .enumerate()
        .fold(0u32, |q, (bit, &source)| {
            q | ((wires[source as usize] as u32) << bit)
        });
    ensure!(
        after.prediction == prediction,
        "CUDA prediction disagrees with inspected gate routing"
    );
    Ok(wires[layout.input_count()..].to_vec())
}

#[cfg(feature = "cuda")]
pub fn run(args: DiagnoseArgs) -> Result<()> {
    use super::{cuda::Engine, ScoreRequest};
    use sha2::{Digest, Sha256};
    ensure!(!args.report.exists(), "report already exists");
    ensure!(
        args.html
            .as_ref()
            .is_none_or(|p| !p.exists() && p != &args.report),
        "HTML output exists or collides with report"
    );
    ensure!(
        args.window_bytes >= 2 && args.windows > 0 && args.trace_bits > 0,
        "diagnostics require window_bytes >= 2, windows > 0 and trace_bits > 0"
    );
    let (layout, genome) = if let Some(checkpoint) = &args.checkpoint {
        super::runner::load_champion(checkpoint)?
    } else {
        let layout = Layout {
            gates: args.gates,
            state_bits: args.state_bits,
            prediction_bits: args.prediction_bits,
        };
        layout.validate()?;
        let genome = sample_genome(&layout, &mut ChaCha8Rng::seed_from_u64(args.seed));
        (layout, genome)
    };
    validate_genome(&layout, &genome)?;
    let needed = args
        .window_bytes
        .checked_mul(args.windows)
        .context("diagnostic byte count overflow")?;
    let (bytes, source) = if let Some(path) = &args.data {
        let bytes = fs::read(path).with_context(|| format!("read {}", path.display()))?;
        let source = json!({"kind":"explicit_raw_bytes","path":fs::canonicalize(path)?,"sha256":format!("{:x}",Sha256::digest(&bytes))});
        (bytes, source)
    } else {
        let pattern = b"Boolean feedback probe: 00101101.\n";
        let bytes: Vec<u8> = pattern.iter().copied().cycle().take(needed).collect();
        let source = json!({"kind":"synthetic_diagnostic_only","pattern_utf8":std::str::from_utf8(pattern)?,"sha256":format!("{:x}",Sha256::digest(&bytes))});
        (bytes, source)
    };
    ensure!(
        bytes.len() >= needed,
        "source has fewer than {needed} requested diagnostic bytes"
    );
    let bits = args
        .window_bytes
        .checked_mul(8)
        .context("window bit count overflow")?;
    ensure!(
        args.trace_bits <= bits,
        "trace_bits exceeds the first window; increase window_bytes or reduce trace_bits"
    );
    ensure!(
        args.trace_bits
            .checked_mul(layout.wire_count() + layout.state_bits)
            .and_then(|n| n.checked_mul(3))
            .is_some_and(|n| n <= 16_000_000),
        "trace exceeds 16 million captured bits; reduce trace_bits or layout size"
    );
    let midpoint = (args.window_bytes / 2) * 8;
    let mut engine = Engine::new(&layout)?;
    let names = ["informative", "neutral_prefix", "opposite_prefix"];
    let genomes = vec![genome.clone(); 3];
    let mut rows = Vec::with_capacity(args.windows);
    for (window, input) in bytes[..needed].chunks_exact(args.window_bytes).enumerate() {
        let request = ScoreRequest {
            neutral_prefix_bits: 0,
            score_start_bit: midpoint,
            score_end_bit: bits,
            capture_terminal: true,
        };
        let mut opposite = input.to_vec();
        for byte in &mut opposite[..args.window_bytes / 2] {
            *byte = !*byte;
        }
        let informative = engine.score(std::slice::from_ref(&genome), input, input, &request)?;
        let neutral = engine.score(
            std::slice::from_ref(&genome),
            input,
            input,
            &ScoreRequest {
                neutral_prefix_bits: midpoint,
                ..request.clone()
            },
        )?;
        let opposite = engine.score(std::slice::from_ref(&genome), &opposite, input, &request)?;
        let denominator = (bits - midpoint) as f64 / 8.0;
        let bpb = [
            informative.loss_bits[0] / denominator,
            neutral.loss_bits[0] / denominator,
            opposite.loss_bits[0] / denominator,
        ];
        rows.push(json!({"window":window,"informative_bpb":bpb[0],"neutral_prefix_bpb":bpb[1],"opposite_prefix_bpb":bpb[2],"neutral_minus_informative":bpb[1]-bpb[0],"opposite_minus_informative":bpb[2]-bpb[0],"terminal":{"informative":informative.terminal.context("CUDA omitted informative terminal")?[0],"neutral_prefix":neutral.terminal.context("CUDA omitted neutral terminal")?[0],"opposite_prefix":opposite.terminal.context("CUDA omitted opposite terminal")?[0]}}));
    }
    let mut states = vec![genome.initial(); 3];
    let mut frames = Vec::with_capacity(args.trace_bits);
    for bit in 0..args.trace_bits {
        let target = (bytes[bit / 8] >> (7 - bit % 8)) & 1;
        let outcomes = [
            target,
            target,
            if bit < midpoint { 1 - target } else { target },
        ];
        let valid = [1, (bit >= midpoint) as u8, 1];
        let next = engine.transition(&genomes, &states, &outcomes, &valid)?;
        let mut conditions = Vec::with_capacity(3);
        for i in 0..3 {
            let mut ports = vec![0; layout.port_count()];
            fill_feedback(
                &layout,
                &mut ports,
                states[i].prediction,
                outcomes[i] != 0,
                valid[i] != 0,
            );
            let gates = inspection_gates(&layout, &genome, &states[i], &next[i], &ports)?;
            let p = probability(&layout, states[i].prediction);
            let error = if valid[i] != 0 {
                outcomes[i] as i64 * (1i64 << (layout.prediction_bits + 1))
                    - (2 * states[i].prediction as i64 + 1)
            } else {
                0
            };
            let changed = states[i]
                .bits
                .iter()
                .zip(&next[i].bits)
                .filter(|(a, b)| a != b)
                .count();
            conditions.push(json!({"name":names[i],"before":states[i],"after":next[i],"ports":ports,"gate_values":gates,"revealed_input":if valid[i] != 0 { Some(outcomes[i]) } else { None },"valid":valid[i] != 0,"probability":p,"error_numerator":error,"loss_bits":-(if target != 0 {p} else {1.0-p}).log2(),"changed_memory_bits":changed}));
        }
        frames.push(
            json!({"bit":bit,"target":target,"scored":bit >= midpoint,"conditions":conditions}),
        );
        states = next;
    }
    let mean = |key: &str| {
        rows.iter()
            .map(|row| row[key].as_f64().unwrap())
            .sum::<f64>()
            / rows.len() as f64
    };
    let causal = json!({"source":source,"window_bytes":args.window_bytes,"windows":args.windows,"prefix_bits":midpoint,"score_start_bit":midpoint,"score_end_bit":bits,"uniform_bpb":8.0,"mean_informative_bpb":mean("informative_bpb"),"mean_neutral_minus_informative":mean("neutral_minus_informative"),"mean_opposite_minus_informative":mean("opposite_minus_informative"),"rows":rows,"interpretation":"Each condition starts from the same inherited state. Only prefix feedback differs; suffix input, targets, timing and genome are identical. Neutral suppresses every feedback port except ONE. Opposite complements prefix input and computes self-consistent feedback from each condition's own prediction. Positive loss deltas show useful causal history dependence, not acquisition or evolved learning."});
    let proof = proof_report()?;
    let cuda_proof = cuda_construction_report(&proof)?;
    let trace = json!({"schema":5,"kind":"substrate_trace","layout":layout,"genome":genome,"frames":frames,"metadata":{
        "model":MODEL,"execution_mode":engine.mode(),"source_checkpoint":args.checkpoint,"seed":args.seed,
        "source":source,"prefix_bits":midpoint,"window_bits":bits,"proof":proof,"cuda_proof":cuda_proof,"causal":causal,
        "state_provenance":"Every before/after state comes from CUDA transition; gate_values are host-side combinational inspection of recorded old memory and exact feedback, checked against CUDA next-state/output routing. Browser does not simulate transitions.",
        "timing":"Score inherited/current prediction against target, reveal input with feedback from that same prediction, evaluate DAG, commit memory and prediction simultaneously. Bytes are MSB first; prediction and feedback vectors are LSB first.",
        "warning":"Constructive expressivity and causal sensitivity are not evolved learning. Synthetic probe bpb is not text-corpus performance. Trace captures the first window only; paired suffix metrics cover all requested fresh windows."
    }});
    if let Some(html) = &args.html {
        super::viewer::write_html(html, &trace)?;
    }
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.report)?;
    serde_json::to_writer(&mut file, &trace)?;
    file.write_all(b"\n")?;
    file.sync_all()?;
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"report":args.report,"html":args.html,"schema":5,"layout":trace["layout"],"frames":args.trace_bits,"causal":trace["metadata"]["causal"],"execution_mode":engine.mode()})
        )?
    );
    Ok(())
}

#[cfg(not(feature = "cuda"))]
pub fn run(_args: DiagnoseArgs) -> Result<()> {
    anyhow::bail!("substrate diagnostics require the CUDA feature and a CUDA device; there is no CPU inference fallback")
}
