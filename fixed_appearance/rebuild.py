"""Recompute paired Hit and IoU estimates from the aligned V-JEPA runs."""

import csv
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
SUPPORT = {"validation": (236, 68), "holdout": (2471, 620), "clean": (356, 89)}
METHODS = ("Perm-all", "Fixed", "Mass 0.3", "Fixed + Mass 0.3")
CONTRASTS = ((1, 0), (3, 2), (2, 0), (3, 0), (3, 1))


def check_cohort(data, split):
    """Require the same identified target times for every model, method and seed."""
    clips = data[f"{split}_clip_id"]
    scenes = data[f"{split}_scene"]
    steps = data[f"{split}_horizon_frames"]
    times, n_scenes = SUPPORT[split]
    assert len(clips) == len(steps) == len(scenes) == times
    assert len(set(scenes)) == n_scenes and len(set(zip(clips, steps))) == times
    assert set(steps) == {4, 8, 12, 16}
    assert all(clip.startswith(scene + "_") for clip, scene in zip(clips, scenes))
    return scenes


def intervals(scenes, deltas):
    """Resample whole scenes, preserving all times and all fitted seeds for each contrast."""
    _, group, counts = np.unique(scenes, return_inverse=True, return_counts=True)
    totals = np.column_stack([np.bincount(group, weights=diff.mean(axis=0)) for diff in deltas])
    rng = np.random.default_rng(20261214)
    probabilities = np.full(len(counts), 1 / len(counts))
    draws = np.empty((20_000, len(deltas)))
    for start in range(0, len(draws), 1000):
        block = draws[start:start + 1000]
        weights = rng.multinomial(len(counts), probabilities, size=len(block)).astype(float)
        block[:] = (weights @ totals) / (weights @ counts)[:, None]
    return np.percentile(draws, [2.5, 97.5], axis=0).T


def estimates(matrix):
    """Average over times within each seed and report rates or differences as fractions."""
    rates = matrix.mean(axis=1)
    return dict(mean=rates.mean(), seed_0=rates[0], seed_1=rates[1], seed_2=rates[2])


def summarize(data):
    """Compare fitted models only within their own split, backbone and metric."""
    assert tuple(data["methods"]) == METHODS
    assert tuple(data["models"]) == ("V-JEPA 1", "V-JEPA 2")
    assert tuple(data["seeds"]) == (0, 1, 2)
    summary, paired = [], []
    for split in SUPPORT:
        scenes = check_cohort(data, split)
        for metric in ("hit", "iou"):
            scores = data[f"{split}_{metric}"].astype(float)
            assert scores.shape == (2, len(METHODS), 3, len(scenes))
            assert ((scores >= 0) & (scores <= 1)).all()
            if metric == "hit":
                assert np.isin(scores, [0, 1]).all()
            for model, values in zip(data["models"], scores, strict=True):
                row = dict(model=model, split=split, metric=metric, times=len(scenes), scenes=len(set(scenes)))
                for method, matrix in zip(METHODS, values, strict=True):
                    summary.append(dict(**row, method=method, **estimates(matrix)))
                deltas = [values[a] - values[b] for a, b in CONTRASTS]
                limits = intervals(scenes, deltas)
                for (a, b), delta, (low, high) in zip(CONTRASTS, deltas, limits, strict=True):
                    paired.append(dict(**row, method=METHODS[a], reference=METHODS[b],
                                       **estimates(delta), low=low, high=high))
    return summary, paired


def save(name, rows):
    """Write one deterministic CSV with unrounded rates for the reported comparisons."""
    path = ROOT / "results" / name
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def plot_effects(rows):
    """Plot the paired effect of adding Fixed with and without Mass on Hidden Move Hit."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.2, 3.7))
    keys = ((1, 0, "#216b86", "Perm-all"), (3, 2, "#b25124", "Perm-all + Mass"))
    for a, b, color, label in keys:
        subset = [r for r in rows if r["metric"] == "hit" and r["split"] != "clean"
                  and r["method"] == METHODS[a] and r["reference"] == METHODS[b]]
        values = np.array([[r["mean"], r["low"], r["high"]] for r in subset]) * 100
        offset = .13 if a == 1 else -.13
        positions = np.array([3.35, 2.35, 1, 0]) + offset
        mean, low, high = values.T
        ax.errorbar(mean, positions, xerr=[mean - low, high - mean], fmt="o", markersize=5,
                    capsize=3, color=color, label=label, linewidth=1.6)
    ax.set_yticks([3.35, 2.35, 1, 0], ["Validation   /   V-JEPA 1", "Validation   /   V-JEPA 2",
                                     "Holdout   /   V-JEPA 1", "Holdout   /   V-JEPA 2"])
    ax.axvline(0, color="#535b65", linewidth=1, zorder=0)
    ax.axhline(1.68, color="#dde1e5", linewidth=1, zorder=0)
    ax.grid(axis="x", color="#e6e9ed", linewidth=.7)
    ax.set_axisbelow(True)
    ax.set(xlim=(-5.6, 5.6), ylim=(-.6, 3.95), xlabel="Change in Hidden Move Hit with Fixed (percentage points)")
    ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False, ncol=2)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7)
    fig.tight_layout()
    fig.savefig(ROOT / "results/fixed_effect.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    """Rebuild the tables without any training data or model checkpoints."""
    with np.load(ROOT / "data/cross_model.npz", allow_pickle=False) as archive:
        summary, paired = summarize(archive)
    save("summary.csv", summary)
    save("paired.csv", paired)
    plot_effects(paired)


if __name__ == "__main__":
    main()
