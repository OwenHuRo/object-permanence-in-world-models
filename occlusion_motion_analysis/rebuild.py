"""Rebuild the Kubric motion, age and visibility tables from archived target-time scores."""

import csv
import gzip
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
METHODS = ("enc", "pred", "copy", "vanilla", "perm", "perm_all", "chance")
MOTIONS = ("Mixed", "Still", "Move")
SPLITS = {"Train": (1210, 733), "Validation": (152, 100), "Holdout": (1160, 720), "Test": (133, 84)}


def read_table(name):
    """Read an input CSV, decompressing the per-forecast table on the fly."""
    opener = gzip.open if name.endswith(".gz") else open
    with opener(DATA / name, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_table(name, records):
    """Write rates as fractions, keeping unsupported values blank."""
    with (RESULTS / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def classify(row):
    """Apply 3D translation rules in diameters and diameters/s, then the five human reviews."""
    if not row["anchor"]:
        return "Review"
    distance = float(row["max_disp_d"])
    speed = float(row["peak_speed_dps"])
    if distance <= 0.05 and speed <= 0.20:
        return "Still"
    if distance > 0.05 and (speed > 0.20 or distance > 0.10):
        return "Move"
    return row["human_decision"] or "Review"


def check_splits():
    """Check clip counts and pairwise disjointness of V-JEPA 1 scene sets."""
    clips = read_table("clips.csv")
    scenes = {}
    for split, expected in SPLITS.items():
        selected = [row for row in clips if row["split"] == split]
        scenes[split] = {row["scene"] for row in selected}
        if (len(selected), len(scenes[split])) != expected:
            raise ValueError(f"Unexpected size for {split}")
    if any(a & b for a, b in combinations(scenes.values(), 2)):
        raise ValueError("Scene overlap across splits")
    index = {row["clip_id"]: row for row in clips}
    if len(index) != len(clips) or len(clips) != sum(n for n, _ in SPLITS.values()):
        raise ValueError("Nonunique or unexpected manifest entries")
    return index


def load_forecasts():
    """Verify each pair against its clip, physical movement and raw-frame forecast horizon."""
    clips = check_splits()
    cohorts = defaultdict(list)
    seen = set()
    for row in read_table("forecasts.csv.gz"):
        clip = clips[row["clip_id"]]
        key = row["model"], row["clip_id"], row["right"]
        horizon = int(row["right"]) - int(clip["start"]) - 14
        valid = (
            row["scene"] == clip["scene"] and row["split"] == clip["split"]
            and int(row["left"]) + 2 == int(row["right"])
            and horizon in (4, 8, 12, 16) and horizon == int(row["horizon"])
            and 0 <= np.float32(row["v"]) < np.float32(0.2)
            and row["prefix_motion"] == classify(row)
        )
        if not valid or key in seen:
            raise ValueError(f"Inconsistent or duplicate forecast {key}")
        seen.add(key)
        cohorts[row["model"], row["split"]].append(row)
    counts = {key: len(rows) for key, rows in cohorts.items()}
    if counts != {("V-JEPA 1", "Validation"): 279, ("V-JEPA 2", "Validation"): 279,
                  ("V-JEPA 1", "Holdout"): 2937, ("V-JEPA 1", "Test"): 336}:
        raise ValueError(f"Unexpected coverage {counts}")
    return cohorts


def group_rows(rows, view, stratum):
    """Create post-hoc motion groups, including unresolved labels only in Mixed."""
    groups = defaultdict(list)
    for row in rows:
        if stratum == "Strict" and np.float32(row["v"]) >= np.float32(0.05):
            continue
        if view == "complete_event" and row["association"] != "complete":
            continue
        state = row["event_motion"] if view == "complete_event" else row["prefix_motion"]
        for group in ("Mixed", state):
            groups[group, "All"].append(row)
            groups[group, row["age"]].append(row)
    return groups


def means(rows, method, metric):
    """Average target times within each available run, leaving single-run controls unreplicated."""
    if not rows or (method == "chance" and metric == "iou"):
        return []
    keys = [f"{method}_{metric}_{s}" for s in range(3)]
    return [float(np.mean([float(row[key]) for row in rows])) for key in keys if rows[0].get(key)]


def profile(rows, metadata):
    """Count horizons and summarize per-seed Hit and IoU for all seven methods."""
    support = dict(times=len(rows), scenes=len({r["scene"] for r in rows}))
    for h in ("4", "8", "12", "16"):
        support[f"horizon_{h}"] = sum(r["horizon"] == h for r in rows)
    for method in METHODS:
        record = dict(**metadata, **support, method=method)
        for metric in ("hit", "iou"):
            values = means(rows, method, metric)
            record[metric] = float(np.mean(values)) if values else None
            for seed in range(3):
                record[f"{metric}_s{seed}"] = values[seed] if len(values) == 3 else None
        yield record


def matched_changes(rows, metadata):
    """Compare age zero with later ages inside the same sampled episode and native event."""
    events = defaultdict(dict)
    for row in rows:
        if row["event_id"]:
            events[row["sampled_episode"], row["event_id"]][row["age"]] = row
    for later in ("1", "2", "3"):
        pairs = [event for event in events.values() if "0" in event and later in event]
        if not pairs:
            continue
        first = [event["0"] for event in pairs]
        last = [event[later] for event in pairs]
        for method in METHODS:
            before = np.mean(means(first, method, "hit"))
            after = np.mean(means(last, method, "hit"))
            yield dict(**metadata, earlier_age=0, later_age=later, pairs=len(pairs),
                       scenes=len({r["scene"] for r in first}), method=method,
                       earlier_hit=before, later_hit=after, change=after - before)


def motion_tables(cohorts):
    """Keep datasets, visibility thresholds and overlapping event definitions separate."""
    profiles, matched = [], []
    for (model, split), rows in cohorts.items():
        views = ["prefix"] if split == "Validation" else ["prefix", "complete_event"]
        ages = ["All", *map(str, range(6 if model == "V-JEPA 2" else 7))]
        for view, stratum in product(views, ("Hidden", "Strict")):
            groups = group_rows(rows, view, stratum)
            for group in MOTIONS:
                info = dict(model=model, split=split, view=view, stratum=stratum, group=group)
                for age in ages:
                    profiles.extend(profile(groups[group, age], dict(**info, age=age)))
                if split != "Validation":
                    matched.extend(matched_changes(groups[group, "All"], info))
    return profiles, matched


def visibility_effects():
    """Resample whole scenes for paired differences of seed-averaged validation Hit rates."""
    records = read_table("visibility.csv")
    groups = defaultdict(list)
    for row in records:
        subset = "zero_visibility" if float(row["visibility"]) == 0 else "hidden_nonzero"
        groups[row["model"], subset].append(row)
    for (model, subset), rows in groups.items():
        scenes, index = np.unique([row["scene"] for row in rows], return_inverse=True)
        counts = np.bincount(index)
        draws = np.random.default_rng(0).integers(0, len(scenes), (10000, len(scenes)))
        hits = {}
        for method in ("vanilla", "perm", "perm_all"):
            hits[method] = np.mean([[float(r[f"{method}_s{s}"]) for s in range(3)] for r in rows], axis=1)
        for arm, reference in (("perm", "vanilla"), ("perm_all", "perm")):
            delta = hits[arm] - hits[reference]
            totals = np.bincount(index, weights=delta)
            samples = totals[draws].sum(axis=1) / counts[draws].sum(axis=1)
            low, high = np.quantile(samples, (0.025, 0.975))
            yield dict(model=model, subset=subset, times=len(rows), scenes=len(scenes), arm=arm,
                       reference=reference, arm_hit=hits[arm].mean(), reference_hit=hits[reference].mean(),
                       change=delta.mean(), low=low, high=high)


def draw_profiles(profiles):
    """Show age-specific Hit with sample counts and hollow symbols for sparse groups."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    colors = {"Mixed": "#57697F", "Still": "#0E796C", "Move": "#C14B19"}
    panels = [("V-JEPA 2", "Validation", 6), ("V-JEPA 1", "Holdout", 7)]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.3))
    fig.subplots_adjust(left=0.068, right=0.98, bottom=0.32, top=0.78, wspace=0.24)
    fig.text(0.025, 0.926, "Hidden-object Hit by occlusion age", size=17, weight="bold", color="#152C46")
    fig.text(0.025, 0.863, "Perm-all   /   Mean across three seeds   /   Counts below each panel are target times.",
             size=10, color="#44566B")
    for ax, (model, split, width) in zip(axes, panels):
        panel = [r for r in profiles if r["model"] == model and r["split"] == split
                 and r["method"] == "perm_all" and r["view"] == "prefix"
                 and r["stratum"] == "Hidden" and r["age"] != "All"]
        ax.set_title(f"{model}   ·   {split}", loc="left", fontsize=12, weight="bold", color="#172D43")
        ax.set(xlim=(-0.3, width - 0.7), ylim=(-0.025, 1.04), xticks=range(width), yticks=np.arange(0, 1.01, 0.25))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DFE5EC")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors="#49596D", labelsize=9)
        for line, (group, color) in enumerate(colors.items()):
            series = [r for r in panel if r["group"] == group]
            y = [r["hit"] if r["times"] else np.nan for r in series]
            ax.plot(range(width), y, color=color, lw=2, ls="--" if group == "Mixed" else "-")
            label_y = -0.24 - 0.09 * line
            ax.text(-0.017, label_y, group, transform=ax.transAxes, color=color, ha="right",
                    va="center", fontsize=9, weight="bold")
            for age, row in enumerate(series):
                count = row["times"]
                if count:
                    ax.scatter(age, y[age], color=color if count >= 10 else "white", edgecolor=color,
                               linewidth=1.4, s=31, zorder=3)
                ax.text(age, label_y, str(count), transform=ax.get_xaxis_transform(),
                        fontsize=9, color=color, va="center", ha="center")
    fig.text(0.025, 0.025, "Age 0 is the first sampled hidden pair. Open markers indicate fewer than 10 observations. "
             "A missing point means no observations.", fontsize=9, color="#44566B")
    fig.savefig(RESULTS / "age.png", dpi=165, facecolor="white")
    plt.close(fig)


def main():
    """Rebuild the three tables and the figure without fitting or loading a model."""
    profiles, matched = motion_tables(load_forecasts())
    RESULTS.mkdir(exist_ok=True)
    write_table("by_age.csv", profiles)
    write_table("matched.csv", matched)
    write_table("visibility_effects.csv", list(visibility_effects()))
    draw_profiles(profiles)
    print(f"Wrote {len(profiles)} age rows and {len(matched)} within-event comparisons to {RESULTS}")


if __name__ == "__main__":
    main()
