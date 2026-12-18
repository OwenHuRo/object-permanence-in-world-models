"""Summarize aligned V-JEPA forecasts and bootstrap paired clip-level differences."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


RUN_METRICS = (
    "fresh_hit", "fresh_hit_native", "fresh_iou", "teacher_hit", "teacher_iou", "l1_future"
)
MODES = ("none", "vanilla", "perm", "perm_all")


def visibility_groups(visibility, valid):
    """Return future-token masks, preserving occlusion age across the context boundary."""
    if visibility.shape != valid.shape or visibility.ndim != 2 or visibility.shape[1] != 8:
        raise ValueError("Expected aligned [clip, 8] visibility and validity.")
    hidden = (visibility < .2) & valid
    ages = np.full(visibility.shape, -1, dtype=np.int32)
    for t in range(8):
        previous = ages[:, t - 1] if t else -1
        ages[:, t] = np.where(hidden[:, t], previous + 1, -1)
    groups = {
        "all": np.ones_like(valid[:, 4:], dtype=bool),
        "visible": (visibility[:, 4:] > .8) & valid[:, 4:],
        "hidden": hidden[:, 4:],
        "strict": (visibility[:, 4:] < .05) & valid[:, 4:],
    }
    for age in np.unique(ages[:, 4:]):
        if age >= 0:
            groups[f"age_{age}"] = ages[:, 4:] == age
    return groups


def forecast_values(run, key):
    """Select four future tubelets from a future-only or full-length value array."""
    values = run[key]
    if values.ndim != 2 or values.shape[1] not in (4, 8):
        raise ValueError(f"Unexpected {key} shape {values.shape}")
    return values[:, -4:].astype(np.float64)


def alignment(reference, candidate):
    """Return the permutation aligning clip identities and verify identical labels."""
    ids = reference["clip_id"].tolist()
    other_ids = candidate["clip_id"].tolist()
    lookup = {name: i for i, name in enumerate(other_ids)}
    if len(set(ids)) != len(ids) or len(lookup) != len(other_ids) or set(ids) != set(lookup):
        raise ValueError("Evaluation clip identities are duplicated or differ.")
    order = np.array([lookup[name] for name in ids], dtype=int)
    for key in ("v", "valid"):
        if not np.array_equal(reference[key], candidate[key][order]):
            raise ValueError(f"Evaluation labels differ for {key}.")
    return order


def paired_scores(regularized, vanilla, key):
    """Compute regularized minus vanilla, aligned by clip and future tubelet."""
    return forecast_values(regularized, key) - forecast_values(vanilla, key)[alignment(regularized, vanilla)]


def paired_bootstrap(values, mask, repetitions=2000, seed=0):
    """Estimate a token mean and its percentile interval by resampling whole clips."""
    if values.shape != mask.shape or not np.isfinite(values[mask]).all():
        raise ValueError("Nonfinite or misaligned metric on scored tokens.")
    if not mask.any():
        return None, None, None
    sums = np.where(mask, values, 0).sum(axis=1, dtype=np.float64)
    counts = mask.sum(axis=1)
    draws = np.random.default_rng(seed).integers(len(sums), size=(repetitions, len(sums)))
    draw_counts = counts[draws].sum(axis=1)
    estimates = sums[draws].sum(axis=1)[draw_counts > 0] / draw_counts[draw_counts > 0]
    lower, upper = np.quantile(estimates, [.025, .975])
    return float(sums.sum() / counts.sum()), float(lower), float(upper)


def metric_rows(run, values, mode, seed, split, key):
    """Summarize one aligned score in each prespecified valid visibility group."""
    for name, mask in visibility_groups(run["v"], run["valid"]).items():
        mean, low, high = paired_bootstrap(values, mask)
        yield dict(split=split, mode=mode, seed=seed, metric=key, group=name,
                   clips=int(mask.any(axis=1).sum()), tokens=int(mask.sum()),
                   estimate=mean, ci_low=low, ci_high=high)


def load_arrays(path):
    """Load numeric and fixed-width string arrays without pickle deserialization."""
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def summarize_runs(stage, seeds, split, filename):
    """Write individual-run means and contrasts paired within seed and across common clips."""
    runs = {}
    rows = []
    differences = []
    for seed in seeds:
        for mode in MODES:
            path = stage / "runs" / f"{mode}_s{seed}" / filename
            if not path.exists() and mode == "none" and seed != seeds[0]:
                continue
            run = load_arrays(path)
            runs[mode, seed] = run
            for key in RUN_METRICS:
                rows.extend(metric_rows(run, forecast_values(run, key), mode, seed, split, key))
    reference = runs["vanilla", seeds[0]]
    for mode in ("perm", "perm_all"):
        for key in RUN_METRICS:
            all_seeds = []
            for seed in seeds:
                regularized = runs[mode, seed]
                delta = paired_scores(regularized, runs["vanilla", seed], key)
                delta = delta[alignment(reference, regularized)]
                differences.extend(metric_rows(reference, delta, f"{mode} minus vanilla", seed, split, key))
                all_seeds.append(delta)
            differences.extend(metric_rows(reference, np.mean(all_seeds, axis=0),
                                           f"{mode} minus vanilla", "mean", split, key))
    for mode in MODES:
        present = [runs[mode, seed] for seed in seeds if (mode, seed) in runs]
        for key in RUN_METRICS:
            aligned = [forecast_values(run, key)[alignment(reference, run)] for run in present]
            rows.extend(metric_rows(reference, np.mean(aligned, axis=0), mode, "mean", split, key))
    return rows, differences


def write_table(path, rows):
    """Replace a CSV after all rows have been written successfully."""
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def main():
    """Produce separate pilot or formal tables from verified complete runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    args = parser.parse_args()
    stage = args.stage.resolve()
    seeds = [0] if stage.name == "pilot" else [0, 1, 2]
    rows, differences = summarize_runs(stage, seeds, "val", "tokens.npz")
    with (stage / "clean_val.csv").open(encoding="utf-8-sig") as stream:
        has_clean = next(csv.DictReader(stream), None) is not None
    if has_clean:
        clean_rows, clean_differences = summarize_runs(stage, seeds, "clean_val", "clean_tokens.npz")
        rows.extend(clean_rows)
        differences.extend(clean_differences)
    controls = load_arrays(stage / "controls" / "tokens.npz")
    reference = load_arrays(stage / "runs" / "vanilla_s0" / "tokens.npz")
    alignment(reference, controls)
    for key in sorted(set(controls) - {"clip_id", "v", "valid"}):
        source, metric = key.split("_", 1)
        rows.extend(metric_rows(controls, forecast_values(controls, key), source, "control", "val", metric))
    destination = Path(__file__).resolve().parent / stage.name
    destination.mkdir(exist_ok=True)
    write_table(destination / "metrics.csv", rows)
    write_table(destination / "paired_differences.csv", differences)
    print(json.dumps([row for row in differences if row["split"] == "val"
                      and row["mode"] == "perm minus vanilla" and row["seed"] == "mean"
                      and row["metric"] == "fresh_hit" and row["group"] in ("hidden", "strict")]))


if __name__ == "__main__":
    main()
