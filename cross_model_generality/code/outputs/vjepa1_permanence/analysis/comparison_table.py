"""Produce a compact side-by-side table for first- and second-generation predictors."""

import argparse
import csv
from pathlib import Path

import numpy as np

from result_tables import MODES, write_table


def read_table(path):
    """Read the English, headered table without changing its numeric precision."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def summarize_generation(directory, generation, evaluation):
    """Select per-seed mean metrics and preserve missing quality measures as blank cells."""
    metrics = read_table(directory / "metrics.csv")
    lookup = {(r["mode"], r["split"], r["metric"], r["group"]): r["estimate"]
              for r in metrics if r["seed"] == "mean"}
    paired = read_table(directory / "paired_differences.csv")
    contrasts = {(r["mode"], r["split"], r["metric"], r["group"]): r
                 for r in paired if r["seed"] == "mean"}
    reference_losses = []
    if generation == "V-JEPA 2":
        reference_losses = read_table(directory / "prediction_quality.csv")
    rows = []
    for mode in MODES:
        hidden_delta = contrasts.get((f"{mode} minus vanilla", "val", "fresh_hit", "hidden"), {})
        row = {"model": generation, "evaluation": evaluation, "predictor": mode,
               "readout_seeds": len({r["seed"] for r in metrics
                                     if r["mode"] == mode and r["seed"] != "mean"})}
        for subset in ("visible", "hidden", "strict"):
            for metric in ("hit", "iou"):
                row[f"{subset}_{metric}"] = lookup[mode, "val", "fresh_" + metric, subset]
        row["native_hidden_hit"] = lookup.get((mode, "val", "fresh_hit_native", "hidden"),
                                               row["hidden_hit"])
        row["visible_feature_l1"] = lookup.get((mode, "val", "l1_future", "visible"))
        if reference_losses:
            row["visible_feature_l1"] = np.mean([float(r["latent_l1"]) for r in reference_losses
                                                 if r["mode"] == mode and r["stage"] == "after"
                                                 and r["subset"] == "visible"])
        row["clean_feature_l1"] = lookup.get((mode, "clean_val", "l1_future", "visible"))
        row["hidden_hit_gain_vs_vanilla"] = hidden_delta.get("estimate")
        row["paired_clip_ci_low"] = hidden_delta.get("ci_low")
        row["paired_clip_ci_high"] = hidden_delta.get("ci_high")
        rows.append(row)
    return rows


def main():
    """Write the main research table after both methods have complete paired estimates."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    stage = parser.parse_args().stage.resolve()
    base = Path(__file__).resolve().parent
    generation_one = summarize_generation(base / stage.name, "V-JEPA", stage.name)
    rows = generation_one
    if stage.name == "formal":
        rows += summarize_generation(base / "vjepa2_reference", "V-JEPA 2", "team reference")
    write_table(base / stage.name / "comparison.csv", rows)


if __name__ == "__main__":
    main()
