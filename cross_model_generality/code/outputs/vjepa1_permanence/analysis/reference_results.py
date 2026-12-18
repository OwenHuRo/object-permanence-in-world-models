"""Rebuild V-JEPA 2 reference estimates from the team's pinned per-token artifacts."""

import argparse
from io import BytesIO
import json
from pathlib import Path
import subprocess

import numpy as np

from result_tables import forecast_values, metric_rows, paired_scores, write_table


TEAM_REVISION = "7a7d7a3eab0f1cc84d9b03a8d374d0f71c27ebb1"


def artifact(repository, run, name):
    """Read one artifact from the team's exact Git tree without changing the checkout."""
    path = f"{TEAM_REVISION}:vjepa_permanence/results/{run}/{name}"
    return subprocess.check_output(["git", "-C", str(repository), "show", path])


def main():
    """Reproduce the original method differences on its original 16-patch spatial grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--team-repo", type=Path, required=True)
    args = parser.parse_args()
    destination = Path(__file__).resolve().parent / "vjepa2_reference"
    destination.mkdir(exist_ok=True)
    runs = {}
    rows, pairs, quality = [], [], []
    for mode in ("none", "vanilla", "perm", "perm_all"):
        modes_seeds = [0] if mode == "none" else [0, 1, 2]
        for seed in modes_seeds:
            suffix = "" if seed == 0 else f"_s{seed}"
            directory = f"ft_{mode}_lam1.0{suffix}"
            with np.load(BytesIO(artifact(args.team_repo, directory, "tokens.npz"))) as data:
                run = dict(data)
            run["clip_id"] = np.arange(len(run["v"]))
            runs[mode, seed] = run
            summary = json.loads(artifact(args.team_repo, directory, "results.json"))
            for when in ("before", "after"):
                for subset, value in summary[when].items():
                    quality.append(dict(mode=mode, seed=seed, stage=when, subset=subset, latent_l1=value))
            for key in ("fresh_hit", "fresh_iou"):
                rows.extend(metric_rows(run, forecast_values(run, key), mode, seed, "val", key))
        for key in ("fresh_hit", "fresh_iou"):
            members = [forecast_values(runs[mode, s], key) for s in modes_seeds]
            for seed in modes_seeds:
                for field in ("valid", "v"):
                    np.testing.assert_array_equal(runs[mode, seed][field], runs["none", 0][field])
            rows.extend(metric_rows(runs[mode, 0], np.mean(members, axis=0), mode, "mean", "val", key))
    for mode in ("perm", "perm_all"):
        for key in ("fresh_hit", "fresh_iou"):
            deltas = []
            for seed in (0, 1, 2):
                delta = paired_scores(runs[mode, seed], runs["vanilla", seed], key)
                deltas.append(delta)
                pairs.extend(metric_rows(runs[mode, seed], delta, f"{mode} minus vanilla", seed, "val", key))
            pairs.extend(metric_rows(runs[mode, 0], np.mean(deltas, axis=0),
                                     f"{mode} minus vanilla", "mean", "val", key))
    write_table(destination / "metrics.csv", rows)
    write_table(destination / "paired_differences.csv", pairs)
    write_table(destination / "prediction_quality.csv", quality)
    np.savez_compressed(destination / "validation_labels.npz", v=runs["none", 0]["v"],
                        valid=runs["none", 0]["valid"])
    print(f"{TEAM_REVISION}: {len(runs)} result sets; {len(rows)} metric rows; {len(pairs)} contrast rows.")


if __name__ == "__main__":
    main()
