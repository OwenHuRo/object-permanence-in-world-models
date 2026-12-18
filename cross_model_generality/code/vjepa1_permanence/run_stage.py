"""Run the approved Kubric protocol in dependency order on one GPU."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .features import exclusive_lock, save_json


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "outputs" / "vjepa1_permanence"


def manifest_rows(path):
    """Read scene and target identities recorded by the deterministic clip enumerator."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def verify_manifests(stage):
    """Reject unexpected split sizes, reused clips, or missing clean-validation targets."""
    sizes = (32, 16) if stage.name == "pilot" else (1210, 152)
    for name, size in zip(("train", "val"), sizes):
        records = manifest_rows(stage / f"{name}.csv")
        if len(records) != size or len({r["clip_id"] for r in records}) != size:
            raise ValueError(f"{stage.name} requires {size} unique {name} clips, got {len(records)}")
    if not manifest_rows(stage / "clean_val.csv"):
        raise ValueError("No persistently visible validation targets available.")


def verify_validation_labels(stage):
    """Require the original per-tubelet validation labels before any formal predictor updates."""
    if stage.name == "pilot":
        return
    reference_path = EXPERIMENT / "analysis" / "vjepa2_reference" / "validation_labels.npz"
    with np.load(reference_path) as reference, np.load(stage / "cache/val/labels.npz") as actual:
        for key in ("v", "valid"):
            np.testing.assert_array_equal(actual[key], reference[key], err_msg=key)


def execute(stage, label, arguments):
    """Record wall time and append the real console output of one reproducible command."""
    logs = stage / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", *map(str, arguments)]
    started = datetime.now(timezone.utc).isoformat()
    stamp = time.monotonic()
    print(f"{started} Starting {label}", flush=True)
    with (logs / f"{label}.log").open("a", encoding="utf-8") as stream:
        stream.write(f"\n{started} {command!r}\n")
        stream.flush()
        subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=True)
    print(f"Finished {label} in {time.monotonic() - stamp:.1f}s", flush=True)


def run(stage, microbatch):
    """Execute one stage under an experiment-wide lock to prevent competing GPU jobs."""
    verify_manifests(stage)
    train = ["-m", "vjepa1_permanence.training", "--stage", stage, "--microbatch", microbatch]
    execute(stage, "cache", [*train, "--action", "cache"])
    verify_validation_labels(stage)
    if stage.name == "formal":
        execute(stage, "fp32_targets", [*train, "--action", "targets"])
    execute(stage, "teacher", [*train, "--action", "teacher"])
    seeds = [0] if stage.name == "pilot" else [0, 1, 2]
    for seed in seeds:
        for mode in ("none", "vanilla", "perm", "perm_all"):
            execute(stage, f"{mode}_s{seed}", [*train, "--action", "run", "--mode", mode, "--seed", seed])
    execute(stage, "controls", ["-m", "vjepa1_permanence.controls",
                               "--stage", stage, "--microbatch", microbatch])
    execute(stage, "pairing", [EXPERIMENT / "analysis/verify_runs.py", "--stage", stage])
    execute(stage, "summary", [EXPERIMENT / "analysis/result_tables.py", "--stage", stage])
    execute(stage, "scene_sensitivity", [EXPERIMENT / "analysis/scene_sensitivity.py", "--stage", stage])
    execute(stage, "comparison", [EXPERIMENT / "analysis/comparison_table.py", "--stage", stage])
    save_json(stage / "stage_complete.json", {
        "stage": stage.name, "seeds": seeds, "microbatch": microbatch,
        "train_targets": len(manifest_rows(stage / "train.csv")),
        "val_targets": len(manifest_rows(stage / "val.csv")),
        "clean_targets": len(manifest_rows(stage / "clean_val.csv")),
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    })


def main():
    """Accept only the pilot and formal split manifests from the experiment directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("pilot", "formal"))
    parser.add_argument("--microbatch", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    stage = EXPERIMENT / args.stage
    with exclusive_lock(EXPERIMENT / ".gpu.lock"):
        run(stage, args.microbatch)


if __name__ == "__main__":
    main()
