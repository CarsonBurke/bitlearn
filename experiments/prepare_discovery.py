#!/usr/bin/env python3
"""Prepare a paired initialization intervention; run this utility through mlq.

The production CUDA-only evaluator is deliberately made unavailable. Its real
startup path must durably save generation zero, then fail at device creation.
This utility never evaluates an organism, supplies a learner, or opens test data.
"""

import argparse
import codecs
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys


# Pin the existing natural-text development experiment, not a synthetic curriculum.
CORPORA = {
    "train": (189932733, "dd0635faa187505b8fc9075a63535dec9a5817eee57f4328492b49487f71f8d7"),
    "development": (4008800, "40d3459d1b08709154bb0fa49c07a5dce33905abab2f1a6f97d31a4c4cdb4225"),
}
INHERITED_FIXED = {
    "pop": 16384,
    "window_bytes": 8192,
    "work_per_bit": 128,
    "memory_bytes": 65536,
    "seed": 1,
    "mutation_events": 2.0,
    "length_p": 0.02,
}
OVERRIDES = {
    "substrate": "graph",
    "ecology": "global",
    "protocol": "thin",
    "objective": "raw",
    "environment": "text",
    "graph_initial_nodes": 32,
    "generations": 10000,
    "development_every": 5,
    "diagnostics_every": 0,
    "diagnostic_pairs": 32,
    "checkpoint_seconds": 30,
    "patience": 0,
}
ARG_KEYS = set(INHERITED_FIXED) | set(OVERRIDES) | {
    "train", "development", "run_dir", "vm_initial_cells",
    "environment_lives", "improvement_delta",
}
RECOVERY_KEYS = {
    "schema", "args", "train", "development", "next_generation", "population",
    "founders", "champion", "environment_champion", "last_material_generation",
    "material_best", "metrics_len", "ancestry_len", "evaluated_bytes",
    "evaluator_wall_seconds", "elapsed_seconds",
}
CONTROL_INITIALIZATION = (
    "Production Graph::random, seed 1, stream 0, 16384 independent 32-node graphs; "
    "no seed program or inherited organism. q and initial h are f32 "
    "0.5 + U[-0.01,0.01); lambda is U[0,1); sources and output are random."
)
BROAD_INITIALIZATION = (
    "ALTERED INITIALIZATION SOURCE: authentic production Graph::random generation-zero "
    "checkpoint, then this utility expands only each q as "
    "f32(0.5 + 50 * (f32(q) - 0.5)), with no clamping. Topology, initial h, "
    "lambda, output, node count, founder identities and all other recovery fields "
    "match the control (except the required run_dir). No learner or seed program supplied."
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle, parse_constant=lambda value: reject_constant(value))


def reject_constant(value):
    raise ValueError(f"nonfinite JSON constant: {value}")


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def population_sha256(population):
    # Exactly compact, sorted-key, UTF-8 JSON of the complete population object,
    # without a trailing newline; encode one graph at a time to bound scratch space.
    digest = hashlib.sha256(b'{"genomes":[')
    for index, graph in enumerate(population["genomes"]):
        if index:
            digest.update(b",")
        digest.update(json.dumps(graph, sort_keys=True, separators=(",", ":"),
                                 allow_nan=False).encode("utf-8"))
    digest.update(b'],"substrate":"graph"}')
    return digest.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + ".discovery.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def verify_source(name, args, identity):
    require(set(identity) == {"path", "bytes", "sha256"}, f"wrong {name} identity schema")
    expected_size, expected_hash = CORPORA[name]
    require((identity["bytes"], identity["sha256"]) == (expected_size, expected_hash),
            f"{name} is not the pinned natural-text corpus")
    path = Path(identity["path"]).resolve(strict=True)
    require(path.is_file() and path.suffix.lower() not in {".jsonl", ".ndjson"},
            f"{name} must be an explicit raw UTF-8 file")
    require(Path(args[name]).resolve(strict=True) == path, f"{name} argument/identity mismatch")
    digest = hashlib.sha256()
    decoder = codecs.getincrementaldecoder("utf-8")("strict")
    size = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            size += len(block)
            digest.update(block)
            decoder.decode(block)
        decoder.decode(b"", final=True)
    require(size == expected_size and digest.hexdigest() == expected_hash,
            f"{name} source size/SHA256 mismatch")
    return {"path": str(path), "bytes": size, "sha256": expected_hash}


def f32(value):
    require(type(value) in (int, float) and math.isfinite(value), "invalid graph parameter")
    return struct.unpack("<f", struct.pack("<f", value))[0]


def verify_recovery(state, expected_args, identities, run_dir):
    require(set(state) == RECOVERY_KEYS and state["schema"] == 2, "wrong recovery schema")
    require(state["args"] == expected_args, "production CLI did not retain requested RunArgs")
    for name, identity in identities.items():
        require(state[name] == identity, f"fresh {name} identity mismatch")
    for key in ("next_generation", "last_material_generation", "metrics_len", "ancestry_len",
                "evaluated_bytes", "evaluator_wall_seconds", "elapsed_seconds"):
        require(state[key] == 0, f"checkpoint is not unevaluated generation zero: {key}")
    for key in ("champion", "environment_champion", "material_best"):
        require(state[key] is None, f"unexpected initial {key}")
    require(state["founders"] == list(range(expected_args["pop"])), "initial founder mismatch")
    require(not list(run_dir.glob("*champion*.json")), "unexpected champion artifact")
    for name in ("metrics.jsonl", "ancestry.jsonl"):
        require((run_dir / name).is_file() and (run_dir / name).stat().st_size == 0,
                f"missing or nonempty initial {name}")
    population = state["population"]
    require(set(population) == {"substrate", "genomes"} and population["substrate"] == "graph",
            "expected graph population")
    require(len(population["genomes"]) == expected_args["pop"], "wrong population size")
    n = expected_args["graph_initial_nodes"]
    for graph in population["genomes"]:
        require(set(graph) == {"nodes", "output", "next_id"}, "wrong graph schema")
        require(len(graph["nodes"]) == n and graph["next_id"] == n
                and type(graph["output"]) is int and 0 <= graph["output"] < n,
                "wrong initial graph size/output/allocator")
        for index, node in enumerate(graph["nodes"]):
            require(set(node) == {"id", "sources", "q", "lambda", "initial"}
                    and node["id"] == index, "wrong initial node schema/identity")
            require(len(node["sources"]) == 2, "wrong graph fan-in")
            for source in node["sources"]:
                valid = (isinstance(source, str) and source in {"PreviousInput", "Zero", "Half", "One"})
                if isinstance(source, dict):
                    valid = (set(source) == {"Node"} and type(source["Node"]) is int
                             and 0 <= source["Node"] < n)
                require(valid, "invalid initial graph source")
            require(len(node["q"]) == 4 and all(0.49 <= f32(q) <= 0.51 for q in node["q"]),
                    "production q initialization is not the expected narrow distribution")
            require(0.49 <= f32(node["initial"]) <= 0.51 and 0 <= f32(node["lambda"]) < 1,
                    "unexpected initial-state/retention distribution")
    manifest = load_json(run_dir / "manifest.json")
    require(manifest.get("schema") == 2 and manifest.get("args") == expected_args,
            "wrong initial manifest schema/args")
    require(all(manifest.get(name) == identity for name, identity in identities.items()),
            "manifest corpus mismatch")
    return manifest


def launch(binary, args, root, arm, identities):
    command = [str(binary), "emerge"]
    for key, value in args.items():
        command.extend(["--" + key.replace("_", "-"), str(value)])
    stdout_path = root / f"{arm}-launch.stdout"
    stderr_path = root / f"{arm}-launch.stderr"
    with stdout_path.open("xb") as stdout, stderr_path.open("xb") as stderr:
        completed = subprocess.run(command, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                                   stdout=stdout, stderr=stderr, timeout=120, check=False)
    error = stderr_path.read_text(encoding="utf-8", errors="replace")
    require(completed.returncode == 1
            and "graph CUDA unavailable: initializing graph CUDA device 0" in error
            and "CUDA_ERROR_NO_DEVICE" in error,
            f"{arm}: unexpected launch result {completed.returncode}; inspect {stderr_path}")
    state = load_json(Path(args["run_dir"]) / "latest.json")
    manifest = verify_recovery(state, args, identities, Path(args["run_dir"]))
    evidence = {
        "command": command,
        "environment_override": {"CUDA_VISIBLE_DEVICES": ""},
        "timeout_seconds": 120,
        "exit_code": completed.returncode,
        "stderr": str(stderr_path),
        "stdout": str(stdout_path),
        "expected_failure": error.strip(),
        "production_checkpoint_sha256": sha256_file(Path(args["run_dir"]) / "latest.json"),
    }
    return state, manifest, evidence


def prepare(options):
    binary = options.binary.resolve(strict=True)
    settings_path = options.settings_checkpoint.resolve(strict=True)
    require(binary.is_file() and os.access(binary, os.X_OK), "binary is not an executable file")
    root = options.output_root.absolute()
    require(not os.path.lexists(root), f"output root must not exist: {root}")
    binary_hash = sha256_file(binary)
    settings_hash = sha256_file(settings_path)
    settings = load_json(settings_path)
    require(settings.get("schema") == 2 and set(settings) == RECOVERY_KEYS,
            "settings must be a schema2 current recovery, not a manifest/champion")
    inherited = settings["args"]
    require(set(inherited) == ARG_KEYS, "settings RunArgs schema differs from this utility")
    require(inherited["substrate"] == "vm" and inherited["environment"] == "text",
            "settings must come from the existing VM/natural-text run")
    require(all(type(inherited[key]) is not bool and inherited[key] == value
                for key, value in INHERITED_FIXED.items()), "inherited matched-run knobs differ")
    identities = {name: verify_source(name, inherited, settings[name]) for name in CORPORA}
    require(identities["train"]["path"] != identities["development"]["path"], "overlapping splits")
    # No organism, founder, champion, fitness, or progress from settings is reused.
    del settings
    shared_args = {**inherited, **OVERRIDES,
                   **{name: identity["path"] for name, identity in identities.items()}}
    shared_args.pop("run_dir")
    root.mkdir(parents=True, exist_ok=False)
    root = root.resolve(strict=True)
    states, manifests, arms = {}, {}, {}
    for arm in ("control", "broad"):
        run_dir = root / arm
        require(not os.path.lexists(run_dir), f"run directory must not exist: {run_dir}")
        args = {**shared_args, "run_dir": str(run_dir)}
        states[arm], manifests[arm], arms[arm] = launch(binary, args, root, arm, identities)
    control, broad = states["control"], states["broad"]
    require(control["population"] == broad["population"], "independent initial populations differ")
    require(all(control[key] == broad[key] for key in RECOVERY_KEYS - {"args", "population"}),
            "paired initial recovery fields differ")
    initial_hash = population_sha256(control["population"])
    changed = 0
    q_min, q_max = 1.0, 0.0
    for original_graph, graph in zip(control["population"]["genomes"], broad["population"]["genomes"], strict=True):
        for original, node in zip(original_graph["nodes"], graph["nodes"], strict=True):
            expanded = [f32(0.5 + 50.0 * (f32(q) - 0.5)) for q in original["q"]]
            require(all(0.0 <= q <= 1.0 for q in expanded), "expanded q outside [0,1]; refusing to clamp")
            changed += sum(f32(before) != after for before, after in zip(original["q"], expanded, strict=True))
            q_min = min(q_min, *expanded)
            q_max = max(q_max, *expanded)
            node["q"] = expanded
            require(all(node[key] == original[key] for key in original if key != "q"),
                    "treatment changed a non-q node field")
        require(all(graph[key] == original_graph[key] for key in graph if key != "nodes"),
                "treatment changed a non-node graph field")
    require(changed > 0, "treatment changed no q values")
    require(all(control[key] == broad[key] for key in RECOVERY_KEYS - {"args", "population"}),
            "treatment changed recovery metadata")
    broad_hash = population_sha256(broad["population"])
    atomic_json(root / "broad" / "latest.json", broad)
    for arm, description in (("control", CONTROL_INITIALIZATION), ("broad", BROAD_INITIALIZATION)):
        population_hash = initial_hash if arm == "control" else broad_hash
        manifests[arm].update({
            "initialization": description,
            "initialization_source": ("production Graph::random, unchanged" if arm == "control"
                                      else "ALTERED: production Graph::random plus prepare_discovery.py q expansion"),
            "initial_population_sha256": population_hash,
            "production_initial_population_sha256": initial_hash,
            "initial_population_sha256_encoding": "compact sorted-key UTF-8 JSON of population, no newline",
        })
        atomic_json(root / arm / "manifest.json", manifests[arm])
        arms[arm].update({
            "checkpoint": str(root / arm / "latest.json"),
            "checkpoint_sha256": sha256_file(root / arm / "latest.json"),
            "manifest_sha256": sha256_file(root / arm / "manifest.json"),
            "initial_population_sha256": population_hash,
            "initialization": description,
        })
    require(sha256_file(binary) == binary_hash, "binary changed during setup")
    require(sha256_file(settings_path) == settings_hash, "settings checkpoint changed during setup")
    experiment = {
        "schema": 1,
        "purpose": "Test whether near-constant q initialization blocks construction of novel learning mechanisms; not a fixed-predictor benchmark.",
        "binary": {"path": str(binary), "sha256": binary_hash},
        "settings_checkpoint": {"path": str(settings_path), "sha256": settings_hash,
                                "usage": "RunArgs and corpus identities only; no inherited organisms"},
        "setup_utility": {"path": str(Path(__file__).resolve()), "sha256": sha256_file(Path(__file__))},
        "data": identities,
        "fixed_knobs": shared_args,
        "priors": [
            "General stateful soft-logic physics, not a supplied optimizer, neural learner, or seed program.",
            "Synchronous double-buffered updates, low fan-in (two sources per node), inherited retention lambda, and one designated output are imposed substrate priors.",
            "Initial state remains near 0.5 in both arms; only the q truth-table spread changes.",
            "Mutation distribution, population, data, work/memory budget and single RNG seed are matched; there is no curriculum change.",
            "VM is disposable: this experiment tests construction in the existing graph substrate, not VM superiority.",
        ],
        "treatment": {"field": "population.genomes[*].nodes[*].q[*]",
                      "formula": "f32(0.5 + 50 * (f32(q) - 0.5))",
                      "rounding": "struct.pack/unpack little-endian IEEE-754 binary32; decode production decimal q to binary32 before expanding",
                      "clamped": False, "changed_entries": changed,
                      "total_entries": INHERITED_FIXED["pop"] * OVERRIDES["graph_initial_nodes"] * 4,
                      "observed_broad_range": [q_min, q_max]},
        "paired_initial_populations_identical_before_treatment": True,
        "production_initial_population_sha256": initial_hash,
        "population_sha256_encoding": "compact sorted-key UTF-8 JSON of population, no newline",
        "arms": arms,
        "evaluation": "No model evaluation occurred: CUDA hidden, expected device error required, durable unevaluated generation zero verified. All subsequent diagnostic bpb is development, not untouched test.",
        "test": "Not opened or evaluated; only pinned train/development sources accessed.",
        "execution": "Setup must be queued by the caller; later production emerge-resume runs retain the existing sub-10-minute external caps. This utility does not launch evolution beyond the expected generation-zero device failure.",
    }
    atomic_json(root / "experiment.json", experiment)
    print(json.dumps({"output_root": str(root), "population": INHERITED_FIXED["pop"],
                      "nodes": OVERRIDES["graph_initial_nodes"], "next_generation": 0,
                      "changed_q_entries": changed, "control_population_sha256": initial_hash,
                      "broad_population_sha256": broad_hash}, separators=(",", ":")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--settings-checkpoint", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    options = parser.parse_args()
    try:
        prepare(options)
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as error:
        print(f"prepare_discovery: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
