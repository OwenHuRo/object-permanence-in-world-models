"""Rebuild Table 4 and per-seed JSON statistics from the published forecast scores."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


SHARED = Path(__file__).resolve().parent
MODELS = {
    "vjepa1_permanence": ("V-JEPA 1 ViT-L/16", 4, "l1_future"),
    "dino_foresight_permanence": ("DINO-Foresight lowres", 1, "smooth_l1_future"),
}
MODES = ("none", "vanilla", "perm", "perm_all")
SCORES = ("visible_hit", "hidden_hit", "strict_hit", "visible_iou", "hidden_iou", "strict_iou")
LOSSES = ("val_prediction_loss", "clean_prediction_loss")


def read_manifest(split):
    """Return the ordered target IDs for the requested public manifest."""
    with (SHARED / "manifests" / f"{split}.csv").open(newline="") as source:
        return [row["clip_id"] for row in csv.DictReader(source)]


def summarize_tokens(path, horizon_count, loss_key, prefix, expected_ids):
    """Aggregate only future slots; count targets at the published visibility thresholds."""
    with np.load(path, allow_pickle=False) as data:
        if data["clip_id"].tolist() != expected_ids:
            raise ValueError(f"Manifest order differs for {path}")
        visibility = data["v"][:, -horizon_count:]
        valid = data["valid"][:, -horizon_count:]
        groups = {"visible": valid & (visibility > .8), "hidden": valid & (visibility < .2),
                  "strict": valid & (visibility < .05)}
        scores = {}
        for metric in ("hit", "iou"):
            values = data[f"{prefix}_{metric}"][:, -horizon_count:]
            if values.shape != valid.shape or not np.isfinite(values).all():
                raise ValueError(f"Invalid {metric} data in {path}")
            for group, mask in groups.items():
                scores[f"{group}_{metric}"] = float(values[mask].mean(dtype=np.float64))
        counts = {group: int(mask.sum()) for group, mask in groups.items()}
        losses = {}
        if loss_key:
            loss = data[loss_key]
            if loss.shape != valid.shape or not np.isfinite(loss).all():
                raise ValueError(f"Invalid loss in {path}")
            losses["all"] = float(loss.mean(dtype=np.float64))
            losses.update({k: float(loss[mask].mean(dtype=np.float64)) for k, mask in groups.items()})
    return scores, counts, losses


def clean_loss(path, loss_key, horizon_count, expected_ids):
    """Average native feature loss across all future slots of continuously visible targets."""
    with np.load(path, allow_pickle=False) as data:
        if data["clip_id"].tolist() != expected_ids:
            raise ValueError(f"Clean manifest order differs for {path}")
        target_visibility = data["v"][:, -horizon_count:]
        valid = data["valid"][:, -horizon_count:]
        loss = data[loss_key]
        if loss.shape != valid.shape or not (valid & (target_visibility > .8)).all() or not np.isfinite(loss).all():
            raise ValueError(f"Invalid clean set or loss in {path}")
        return float(loss.mean(dtype=np.float64))


def write_csv(path, rows):
    """Write reproducible English CSVs with a stable header and Unix line endings."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run_folder(results, mode, seed):
    """Use the team's ft_* naming convention, omitting the suffix for seed zero."""
    suffix = f"_s{seed}" if seed else ""
    return results / f"ft_{mode}_lam1.0{suffix}"


def update_result(path, record, scores, counts, before, after, clean):
    """Expose report-compatible fresh-probe means and the separate clean-cohort loss."""
    labels = {"visible": "visible", "hidden_all": "hidden", "hidden_strict": "strict"}
    record["fresh_probe"] = {
        metric: {key: [scores[f"{group}_{metric}"], counts[group]] for key, group in labels.items()}
        for metric in ("hit", "iou")
    }
    record["before"] = before
    record["after"] = after
    record["clean_prediction_loss"] = clean
    path.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize_model(directory, model, horizon_count, loss_key):
    """Build per-seed and mean tables for one protocol, preserving each model's denominator."""
    results = SHARED.parent / directory / "results"
    ids = read_manifest("val")
    clean_ids = read_manifest("clean_val")
    individual = []
    summary = []
    for mode in (*MODES, "copy"):
        rows = []
        seeds = (None,) if mode == "copy" else range(3)
        for seed in seeds:
            if mode == "copy":
                scores, counts, _ = summarize_tokens(results / "controls/tokens.npz", horizon_count, None, "copy", ids)
                loss, clean = None, None
            else:
                folder = run_folder(results, mode, seed)
                record = json.loads((folder / "results.json").read_text())
                if record["args"]["mode"] != mode or record["args"]["seed"] != seed:
                    raise ValueError(f"Wrong run metadata: {folder}")
                for name, digest in record["source_artifact_sha256"].items():
                    if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digest:
                        raise ValueError(f"Hash mismatch: {folder / name}")
                scores, counts, after = summarize_tokens(folder / "tokens.npz", horizon_count, loss_key, "fresh", ids)
                clean = clean_loss(folder / "clean_tokens.npz", loss_key, horizon_count, clean_ids)
                _, _, frozen = summarize_tokens(run_folder(results, "none", seed) / "tokens.npz",
                                                 horizon_count, loss_key, "fresh", ids)
                update_result(folder / "results.json", record, scores, counts, frozen, after, clean)
                loss = after["all"]
            metadata = {"model": model, "predictor": mode,
                        "lambda": 1 if mode in ("perm", "perm_all") else (None if mode == "copy" else 0),
                        "visible_targets": counts["visible"], "hidden_targets": counts["hidden"],
                        "strict_targets": counts["strict"], "native_loss": loss_key}
            row = {**metadata, "seed": seed, **scores, "val_prediction_loss": loss, "clean_prediction_loss": clean}
            rows.append(row)
            individual.append(row)
        averages = {**metadata, "seeds": 0 if mode == "copy" else len(rows)}
        for key in (*SCORES, *LOSSES):
            values = [row[key] for row in rows if row[key] is not None]
            averages[key] = float(np.mean(values)) if values else None
            averages[key + "_sd"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
        summary.append(averages)
    write_csv(results / "table4_seeds.csv", individual)
    write_csv(results / "table4_summary.csv", summary)
    return summary


def main():
    """Rebuild both model summaries and the combined table from the repository root or any directory."""
    combined = []
    for directory, (model, horizon_count, loss_key) in MODELS.items():
        combined.extend(summarize_model(directory, model, horizon_count, loss_key))
    write_csv(SHARED / "table4_summary.csv", combined)


if __name__ == "__main__":
    main()
