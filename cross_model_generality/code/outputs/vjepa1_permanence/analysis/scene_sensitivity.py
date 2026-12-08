"""Estimate the paired gain while keeping all target clips from a scene together."""

import argparse
import csv
from pathlib import Path

import numpy as np

from result_tables import alignment, load_arrays, paired_scores, visibility_groups, write_table


def resample_scenes(scores, mask, scene_names, draws=2000):
    """Return token-weighted gain and a paired percentile interval over validation scenes."""
    names, inverse = np.unique(scene_names, return_inverse=True)
    totals = np.bincount(inverse, weights=np.where(mask, scores, 0.).sum(axis=1), minlength=len(names))
    counts = np.bincount(inverse, weights=mask.sum(axis=1), minlength=len(names))
    sampled = np.random.default_rng(0).integers(len(names), size=(draws, len(names)))
    denominators = counts[sampled].sum(axis=1)
    kept = denominators > 0
    means = totals[sampled].sum(axis=1)[kept] / denominators[kept]
    return {"scenes_scored": int(np.count_nonzero(counts)), "tokens": int(counts.sum()),
            "difference": float(totals.sum() / counts.sum()),
            "ci_low": float(np.quantile(means, .025)), "ci_high": float(np.quantile(means, .975))}


def main():
    """Summarize the main method difference with a scene-clustered sensitivity interval."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    stage = parser.parse_args().stage.resolve()
    with (stage / "val.csv").open(newline="") as stream:
        scene_by_id = {row["clip_id"]: row["scene"] for row in csv.DictReader(stream)}
    seeds = [0] if stage.name == "pilot" else [0, 1, 2]
    reference = load_arrays(stage / "runs/vanilla_s0/tokens.npz")
    scenes = np.asarray([scene_by_id[name] for name in reference["clip_id"]])
    groups = visibility_groups(reference["v"], reference["valid"])
    rows = []
    for key in ("fresh_hit", "fresh_hit_native", "fresh_iou", "l1_future"):
        differences = []
        for seed in seeds:
            perm = load_arrays(stage / f"runs/perm_s{seed}/tokens.npz")
            vanilla = load_arrays(stage / f"runs/vanilla_s{seed}/tokens.npz")
            differences.append(paired_scores(perm, vanilla, key)[alignment(reference, perm)])
        for subset in ("hidden", "strict", "visible"):
            row = resample_scenes(np.mean(differences, axis=0), groups[subset], scenes)
            rows.append(dict(contrast="perm minus vanilla", seed_count=len(seeds),
                             group=subset, metric=key, **row))
    write_table(Path(__file__).resolve().parent / stage.name / "paired_by_scene.csv", rows)


if __name__ == "__main__":
    main()
