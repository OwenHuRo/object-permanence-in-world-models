"""Verify identity, initialization, update counts and frozen labels across completed runs."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from result_tables import alignment, load_arrays


def ordered_signature(values):
    """Hash sample permutations using the trainer's little-endian integer representation."""
    return hashlib.sha256(values.astype("<i8").tobytes()).hexdigest()


def verify_seed(stage, seed):
    """Validate the frozen reference and three independently trained predictors in one seed block."""
    benchmark = None
    evidence = {}
    baseline_orders = None
    baseline_results = None
    for mode in ("none", "vanilla", "perm", "perm_all"):
        folder = stage / "runs" / f"{mode}_s{seed}"
        result = json.loads((folder / "results.json").read_text())
        settings = result["settings"]
        if settings["seed"] != seed or settings["mode"] != mode:
            raise ValueError(f"Saved settings do not match {folder}")
        order = load_arrays(folder / "orders.npz")
        if ordered_signature(order["indices"]) != settings["indices_sha256"]:
            raise ValueError(f"Training order digest differs in {folder}")
        validation = load_arrays(folder / "tokens.npz")
        actual_steps = result["training"]["steps"]
        expected_steps = 0 if mode == "none" else len(order["indices"]) * (len(order["clip_id"]) // 8)
        if actual_steps != expected_steps:
            raise ValueError(f"Update count {actual_steps} differs from expected {expected_steps}.")
        predictor_changed = result["training"]["predictor_sha256"] != settings["initial_predictor_sha256"]
        if predictor_changed != (mode != "none"):
            raise ValueError(f"Unexpected predictor parameter change in {folder}")
        invariants = {key: settings[key] for key in (
            "cache", "teacher_sha256", "initial_predictor_sha256", "logical_pair", "effective_batch",
            "microbatch", "indices_sha256", "source_sha256"
        )}
        invariants["fresh_training_order"] = result["fresh_fit"]["indices_sha256"]
        if benchmark is None:
            benchmark, baseline_orders, baseline_results = invariants, order, validation
        elif invariants != benchmark:
            raise ValueError(f"Training arms were not paired at seed {seed}: {mode}.")
        for key in ("indices", "clip_id"):
            np.testing.assert_array_equal(baseline_orders[key], order[key])
        alignment(baseline_results, validation)
        if not np.isfinite(validation["l1_future"]).all():
            raise ValueError(f"Non-finite future prediction error in {folder}")
        evidence[mode] = {"optimizer_steps": actual_steps, "predictor_changed": predictor_changed,
                          "predictor_sha256": result["training"]["predictor_sha256"]}
    return {"seed": seed, "initial_predictor_sha256": benchmark["initial_predictor_sha256"],
            "teacher_sha256": benchmark["teacher_sha256"], "training_indices_sha256": benchmark["indices_sha256"],
            "fresh_probe_training_indices_sha256": benchmark["fresh_training_order"], "arms": evidence}


def main():
    """Save an English reproducibility audit next to the per-stage summary tables."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    stage = parser.parse_args().stage.resolve()
    results = [verify_seed(stage, seed) for seed in ([0] if stage.name == "pilot" else [0, 1, 2])]
    for key in ("teacher_sha256", "initial_predictor_sha256"):
        if len({result[key] for result in results}) != 1:
            raise ValueError(f"Starting state differs between seeds: {key}")
    output = Path(__file__).resolve().parent / stage.name
    output.mkdir(exist_ok=True)
    target = output / "pairing_audit.json"
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps({"stage": stage.name, "seeds": results}, indent=2) + "\n")
    temporary.replace(target)
    print(f"Verified {len(results)} paired seed blocks.")


if __name__ == "__main__":
    main()
