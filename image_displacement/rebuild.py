"""Rebuild the displacement tables from the archived target centers and Hit decisions."""

import csv
import gzip
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
COHORTS = ("Validation", "Holdout", "Test")
BANDS = ("[0,2)", "[2,4)", "[4,inf)")


def observations():
    """Recover displacements in 16-grid cells from history-only anchors and future target centers."""
    with gzip.open(HERE / "data/centers.csv.gz", "rt", encoding="utf-8", newline="") as stream:
        table = list(csv.DictReader(stream))
    keys = set()
    for row in table:
        key = row["model"], row["split"], row["clip_id"], row["horizon"]
        assert key not in keys and row["horizon"] in {"4", "8", "12", "16"}
        keys.add(key)
        assert 1 <= int(row["last_clear"]) <= 4
        row["shift"] = math.hypot(float(row["future_x"]) - float(row["anchor_x"]),
                                  float(row["future_y"]) - float(row["anchor_y"]))
        assert math.isfinite(row["shift"])
        row["band"] = BANDS[(row["shift"] >= 2) + (row["shift"] >= 4)]
    assert len(keys) == 3831
    return table


def aggregate(table, metrics, group_fields):
    """Average seeds within target time, then average scored times within each group."""
    groups = {}
    for row in table:
        name = tuple(row[key] for key in group_fields)
        groups.setdefault(name, []).append(row)
    summary = []
    for name, group in groups.items():
        result = dict(zip(group_fields, name))
        result.update(times=len(group), scenes=len({row["scene"] for row in group}))
        for metric in metrics:
            fields = [metric] if metric == "copy" else [f"{metric}_{k}" for k in range(3)]
            if fields[0] in group[0]:
                hits = [int(row[f]) for row in group for f in fields]
                assert all(h in (0, 1) for h in hits)
                result[f"{metric}_pct"] = round(100 * sum(hits) / len(hits), 4)
        summary.append(result)
    return summary


def stratify(observations):
    """Keep pooled and moving-only estimates separate, with fixed-horizon checks on the moving subset."""
    views = []
    for row in observations:
        band = row["band"]
        views.append(dict(row, subset="All", step="All", band=band))
        if row["motion"] == "Move":
            views.append(dict(row, subset="Move", step="All", band=band))
            views.append(dict(row, subset="Move", step=str(row["horizon"]), band=band))
    results = aggregate(views, ["copy", "vanilla", "perm", "perm_all"], ["model", "split", "subset", "step", "band"])
    return sorted(results, key=lambda r: (r["model"], list(COHORTS).index(r["split"]), r["subset"],
                                          0 if r["step"] == "All" else int(r["step"]), BANDS.index(r["band"])))


def save(name, results):
    """Write percentages with the denominator and scene count for each nonempty group."""
    path = HERE / "results" / name
    path.parent.mkdir(exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)


def plot_horizons(rows):
    """Plot holdout moving-target rates by horizon in raw frames."""
    import matplotlib.pyplot as plt

    selected = {(r["step"], r["band"]): r for r in rows if r["model"] == "V-JEPA 1"
                and r["split"] == "Holdout" and r["subset"] == "Move" and r["step"] != "All"}
    steps = [4, 8, 12, 16]
    fig, ax = plt.subplots(figsize=(7.5, 3.65))
    labels = ("Under 2 cells", "2 to under 4", "4 or more")
    colors = ("#176285", "#127d6c", "#b25124")
    for band, label, color, marker in zip(BANDS, labels, colors, ("o", "s", "^"), strict=True):
        points = [selected[str(step), band] for step in steps]
        rates = [row["perm_all_pct"] for row in points]
        ax.plot(steps, rates, color=color, linewidth=2, marker=marker, markersize=6)
        ax.text(16.5, rates[-1], label, va="center", color=color, weight="bold", fontsize=10)
    ax.set(xlim=(3.2, 21.2), ylim=(0, 62), xticks=steps, xlabel="Raw frames after the last input",
           ylabel="Hidden Move Hit (%)")
    ax.set_title("V-JEPA 1 Perm-all on the Kubric holdout", loc="left", fontsize=13, pad=10)
    ax.grid(axis="y", color="#e2e6e9", linewidth=.75)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=6)
    fig.tight_layout()
    fig.savefig(HERE / "results/horizons.png", dpi=180, facecolor="white")
    plt.close(fig)


def main():
    """Report all groups and recheck moving targets at fixed forecast horizon and hidden age."""
    data = observations()
    summary = stratify(data)
    save("by_shift.csv", summary)
    plot_horizons(summary)
    moving = [row for row in data if row["motion"] == "Move"]
    detail = aggregate(moving, ["copy", "vanilla", "perm", "perm_all"],
                       ["model", "split", "horizon", "age", "band"])
    detail.sort(key=lambda r: (r["model"], COHORTS.index(r["split"]), int(r["horizon"]),
                               int(r["age"]), BANDS.index(r["band"])))
    save("by_horizon_and_age.csv", detail)


if __name__ == "__main__":
    main()
