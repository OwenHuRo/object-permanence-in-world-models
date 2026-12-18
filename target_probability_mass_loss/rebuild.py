"""Rebuild the V-JEPA 1 loss comparison from matched per-time fresh-probe scores."""

import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
COHORTS = {
    "validation": ("Hidden Move", 236, 68),
    "holdout": ("Hidden Move", 2471, 620),
    "test": ("Hidden Move", 296, 76),
    "clean": ("Clean", 356, 89),
}
METHODS = ("Perm-all", "Rank 0.1", "Mass 0.1")
SWEEP = ("Mass 0.3", "Mass 1.0")


def load_cohort(archive, cohort):
    """Verify unique clip and forecast-horizon pairs and return scores by method, seed and time."""
    group, n, scenes = COHORTS[cohort]
    scene = archive[f"{cohort}_scene"]
    clips = archive[f"{cohort}_clip_id"]
    horizons = archive[f"{cohort}_horizon_frames"]
    methods = METHODS + SWEEP if cohort in ("validation", "clean") else METHODS
    np.testing.assert_array_equal(archive[f"{cohort}_methods"], methods)
    if len(set(zip(clips, horizons, strict=True))) != n or len(np.unique(scene)) != scenes:
        raise ValueError(f"Unexpected cohort size or repeated observation in {cohort}")
    if not np.isin(horizons, [4, 8, 12, 16]).all() or len(scene) != n or len(clips) != n:
        raise ValueError(f"Invalid time index in {cohort}")
    base = dict(split="validation" if cohort == "clean" else cohort, group=group, times=n, scenes=scenes)
    scores = {}
    for metric in ("hit", "iou"):
        values = archive[f"{cohort}_{metric}"].astype(np.float64)
        if values.shape != (len(methods), 3, n) or not ((values >= 0) & (values <= 1)).all():
            raise ValueError(f"Invalid {cohort} {metric} scores")
        if metric == "hit" and not np.isin(values, [0, 1]).all():
            raise ValueError(f"Expected binary hits in {cohort}")
        scores[metric] = dict(zip(methods, values, strict=True))
    return base, scene, scores


def statistics(values):
    """Pool times within each seed and give the three fits equal weight."""
    means = values.mean(axis=1)
    return dict(seed_0=means[0], seed_1=means[1], seed_2=means[2],
                mean=means.mean(), sample_sd=means.std(ddof=1))


def paired_intervals(scene, differences):
    """Resample scenes jointly across fits and contrasts, retaining all times in each sampled scene."""
    _, indices, counts = np.unique(scene, return_inverse=True, return_counts=True)
    totals = np.column_stack([np.bincount(indices, weights=delta.mean(axis=0)) for delta in differences])
    rng = np.random.default_rng(20261214)
    probabilities = np.full(len(counts), 1 / len(counts))
    draws = np.empty((20_000, len(differences)))
    for start in range(0, len(draws), 1000):
        block = draws[start:start + 1000]
        weights = rng.multinomial(len(counts), probabilities, size=len(block)).astype(float)
        block[:] = (weights @ totals) / (weights @ counts)[:, None]
    return np.percentile(draws, [2.5, 97.5], axis=0).T


def tables(base, scene, scores):
    """Build levels and signed differences, with separate comparisons for the validation sweep."""
    levels, contrasts, differences = [], [], []
    for metric, methods in scores.items():
        for name, matrix in methods.items():
            levels.append(dict(**base, method=name, metric=metric, **statistics(matrix)))
        pairs = [(name, "Perm-all") for name in methods if name != "Perm-all"]
        pairs.append(("Mass 0.1", "Rank 0.1"))
        if "Mass 0.3" in methods:
            pairs.extend([("Mass 0.3", "Mass 0.1"), ("Mass 1.0", "Mass 0.1"), ("Mass 1.0", "Mass 0.3")])
        for name, reference in pairs:
            delta = methods[name] - methods[reference]
            differences.append(delta)
            contrasts.append(dict(**base, method=name, reference=reference, metric=metric, **statistics(delta)))
    for row, (low, high) in zip(contrasts, paired_intervals(scene, differences), strict=True):
        row.update(low=low, high=high)
    return levels, contrasts


def format_field(value):
    """Keep counts and labels intact and round fractions to twelve places without negative zero."""
    if not isinstance(value, np.floating):
        return value
    rounded = round(float(value), 12)
    return f"{rounded or 0.0:.12f}"


def write_csv(path, rows):
    """Write a table with the same column order on every platform."""
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: format_field(value) for key, value in row.items()})


def plot_effects(contrasts, path):
    """Plot paired Hit changes in percentage points and the validation-only weight sweep."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    navy, teal, orange, gray = "#172D43", "#0E796C", "#BD4D1A", "#465B72"
    hits = {(r["split"], r["group"], r["method"]): r for r in contrasts
            if r["metric"] == "hit" and r["reference"] == "Perm-all"}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.4, 4.25))
    fig.subplots_adjust(left=0.115, right=0.97, top=0.72, bottom=0.23, wspace=0.29)
    fig.text(0.022, 0.91, "Target mass loss on the original V-JEPA 1 predictor", size=16, color=navy, weight="bold")
    fig.text(0.022, 0.837, "Change in Hit relative to Perm-all, in percentage points   /   Three paired seeds",
             color=gray, size=10)
    for ax in (left, right):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, labelsize=9, colors=gray)
        ax.set_axisbelow(True)
    left.set_title("Moving targets under occlusion   ·   weight 0.1", loc="left", color=navy, weight="bold", size=11)
    left.set(xlim=(-1.55, 4.55), ylim=(-0.5, 2.5), yticks=[2, 1, 0], yticklabels=["Validation", "Holdout", "Test"])
    left.grid(axis="x", color="#E2E7EC")
    left.axvline(0, color=gray, lw=1)
    for y, split in zip((2, 1, 0), ("validation", "holdout", "test")):
        row = hits[split, "Hidden Move", "Mass 0.1"]
        low, mean, high = (100 * row[key] for key in ("low", "mean", "high"))
        left.errorbar(mean, y, xerr=[[mean - low], [high - mean]], color=teal, fmt="o", capsize=4, lw=2)
        left.text(mean, y + 0.2, f"{mean:+.2f}", color=teal, size=10, weight="bold", ha="center")
    right.set_title("Weight sweep   ·   validation only", loc="left", color=navy, weight="bold", size=11)
    right.set(ylim=(-3.3, 3.8), xlim=(-0.22, 3.3), xticks=range(4), xticklabels=["0", "0.1", "0.3", "1.0"])
    right.grid(axis="y", color="#E2E7EC")
    right.axhline(0, color=gray, lw=1)
    for group, color, offset in (("Hidden Move", orange, 0.31), ("Clean", navy, -0.61)):
        series = [0] + [100 * hits["validation", group, f"Mass {w}"]["mean"] for w in ("0.1", "0.3", "1.0")]
        right.plot(range(4), series, "o-", lw=2, color=color)
        for x in (1, 2, 3):
            right.text(x, series[x] + offset, f"{series[x]:+.2f}", color=color, ha="center", size=9)
    fig.text(0.115, 0.066, "Bars show paired 95% scene bootstrap intervals.", color=gray, size=9)
    fig.text(0.598, 0.066, "Hidden Move", color=orange, size=9, weight="bold")
    fig.text(0.716, 0.066, "Continuously visible", color=navy, size=9, weight="bold")
    fig.savefig(path, dpi=165, facecolor="white")
    plt.close(fig)


def main():
    """Recreate the figure and both CSV files without model weights, training data or a GPU."""
    levels, contrasts = [], []
    with np.load(ROOT / "data" / "scores.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["seeds"], [0, 1, 2])
        for cohort in COHORTS:
            summary, paired = tables(*load_cohort(archive, cohort))
            levels.extend(summary)
            contrasts.extend(paired)
    results = ROOT / "results"
    results.mkdir(exist_ok=True)
    write_csv(results / "summary.csv", levels)
    write_csv(results / "paired.csv", contrasts)
    plot_effects(contrasts, results / "effects.png")
    print(f"Rebuilt {len(levels)} estimates and {len(contrasts)} paired comparisons.")


if __name__ == "__main__":
    main()
