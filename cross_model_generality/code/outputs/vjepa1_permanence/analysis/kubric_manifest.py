"""Build exact clip manifests and audit selection against Aman's ordered validation labels."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import random

import numpy as np

from kubric_archive import COMPACT

ANALYSIS = Path(__file__).resolve().parent
EXPERIMENT = ANALYSIS.parent
FIELDS = ["split", "clip_id", "scene", "variant", "instance_id", "object_index", "start", "frames",
          "path", "future_visible", "future_hidden", "future_strict"]
FRAME_OFFSETS = np.arange(0, 32, 2)


def first_window(masks, visibility, areas, clean=False):
    """Select the first qualifying 16-frame stride-two clip using Aman's original 16-grid size gate."""
    for start in range(len(visibility) - 31):
        frames = start + FRAME_OFFSETS
        fractions = visibility[frames].reshape(8, 2).mean(axis=1)
        valid = (areas[frames] > 0).reshape(8, 2).all(axis=1)
        initial_occupancy = masks[frames[:2]].sum() / (2 * 8 * 8)
        if not valid[0] or fractions[0] < 0.8 or initial_occupancy < 2:
            continue
        hidden = valid & (fractions < 0.2)
        native_interval = slice(start, int(frames[-1]) + 1)
        accepted = ((areas[native_interval] > 0) & (visibility[native_interval] > 0.8)).all() if clean else hidden[1:].any()
        if accepted:
            return start, frames, fractions, valid
    return None


def make_row(split, path, variant, instance, target, window):
    """Describe the raw target, chosen native frames and future strata in one traceable manifest row."""
    start, frames, visibility, valid = window
    future = visibility[4:]
    present = valid[4:]
    return {"split": split, "clip_id": f"{path.stem}_{variant}_obj{instance:03d}_s{start:02d}",
            "scene": path.stem, "variant": variant, "instance_id": instance, "object_index": target,
            "start": start, "frames": " ".join(str(value) for value in frames), "path": str(path),
            "future_visible": int(np.count_nonzero(present & (future > 0.8))),
            "future_hidden": int(np.count_nonzero(present & (future < 0.2))),
            "future_strict": int(np.count_nonzero(present & (future < 0.05)))}


def scene_clips(path, split):
    """Enumerate all reference targets in order and one sustained-visible validation target per scene."""
    rows = []
    controls = []
    with np.load(path, allow_pickle=False) as data:
        masks = np.unpackbits(data["amodal"], axis=-1, count=128)
        fractions = data["vis"]
        areas = data["area"]
        candidates = data["is_candidate"]
        variant = str(data["variant"].item())
        for target, raw_id in enumerate(data["ids"]):
            instance = int(raw_id)
            if candidates[target]:
                window = first_window(masks[target], fractions[target], areas[target])
                if window is not None:
                    row = make_row(split, path, variant, instance, target, window)
                    rows.append((row, window[2], window[3]))
            if split == "val":
                clean = first_window(masks[target], fractions[target], areas[target], clean=True)
                if clean is not None:
                    controls.append(make_row("clean_val", path, variant, instance, target, clean))
    return rows, min(controls, key=lambda row: (row["instance_id"], row["start"]), default=None)


def enumerate_split(split, intervals):
    """Require a terminal status for every original scene and produce ordered target and control rows."""
    rows = []
    clean = []
    status = Counter()
    for lower, upper in intervals:
        for scene_id in range(lower, upper):
            name = f"kubcon_v10_scn{scene_id:05d}"
            path = COMPACT / split / f"{name}.npz"
            if path.exists():
                clips, control = scene_clips(path, split)
                rows.extend(clips)
                if control is not None:
                    clean.append(control)
                status["with_compact_file"] += 1
            elif path.with_suffix(".empty").exists():
                status["no_candidate"] += 1
            else:
                raise FileNotFoundError(f"Unfinished scene: {path}")
    return rows, clean, dict(status)


def write_csv(path, rows):
    """Atomically write a reproducible, ordered UTF-8 manifest and a stable header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f".{os.getpid()}.part")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def write_audit(name, report):
    """Write the English split evidence beside the generating data-analysis code."""
    path = ANALYSIS / f"kubric_{name}_audit.json"
    temporary = path.with_suffix(f".{os.getpid()}.part")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def pilot_sample(rows, count):
    """Select a fixed seed-zero sample covering all three future strata and two clips without hidden futures."""
    pool = list(rows)
    random.Random(0).shuffle(pool)
    selected = []
    for field, positive, need in [("future_hidden", False, 2), ("future_hidden", True, 1),
                                  ("future_visible", True, 1), ("future_strict", True, 1)]:
        matching = [row for row in pool if bool(row[field]) == positive and row not in selected]
        already = sum(bool(row[field]) == positive for row in selected)
        selected.extend(matching[:max(need - already, 0)])
    selected += [row for row in pool if row not in selected][:count - len(selected)]
    if len(selected) != count:
        raise ValueError(f"Only {len(selected)} pilot rows for a requested {count}")
    return selected


def summarize(rows):
    """Count clips, scenes and future strata for a particular manifest."""
    return {"clips": len(rows), "scenes": len({row["scene"] for row in rows}),
            **{field: sum(row[field] for row in rows) for field in ("future_visible", "future_hidden", "future_strict")},
            "clips_without_hidden_future": sum(row["future_hidden"] == 0 for row in rows)}


def build_pilot():
    """Build seed-zero pilot manifests from predetermined first 80 train and first 80 validation scenes."""
    folder = EXPERIMENT / "pilot"
    train_all, _, _ = enumerate_split("train", [(0, 80)])
    val_all, clean, _ = enumerate_split("val", [(3600, 3680)])
    train = pilot_sample([item[0] for item in train_all], 32)
    val = pilot_sample([item[0] for item in val_all], 16)
    validation_scenes = {row["scene"] for row in val}
    clean = [row for row in clean if row["scene"] in validation_scenes]
    random.Random(0).shuffle(clean)
    rows_by_name = {"train": train, "val": val, "clean_val": clean[:16]}
    for name, rows in rows_by_name.items():
        write_csv(folder / f"{name}.csv", rows)
    report = {name: summarize(rows) for name, rows in rows_by_name.items()}
    write_audit("pilot", report)
    print(json.dumps(report), flush=True)


def build_validation(reference):
    """Require exact scene-order equality of all eight visibility/validity tokens before publishing validation."""
    clips, clean, status = enumerate_split("val", [(3600, 3800)])
    rows = [item[0] for item in clips]
    validation_scenes = {row["scene"] for row in rows}
    clean = [row for row in clean if row["scene"] in validation_scenes]
    v = np.stack([item[1] for item in clips])
    valid = np.stack([item[2] for item in clips])
    with np.load(reference, allow_pickle=False) as expected:
        v_match = np.array_equal(v, expected["v"])
        valid_match = np.array_equal(valid, expected["valid"])
    report = {**summarize(rows), **status, "visibility_exact_order_match": v_match,
              "validity_exact_order_match": valid_match, "sustained_visible_control": summarize(clean)}
    write_audit("validation", report)
    print(json.dumps(report), flush=True)
    if (len(rows), report["future_visible"], report["future_hidden"], report["future_strict"]) != (152, 148, 279, 146):
        raise ValueError("Validation target counts disagree with the published cohort; see the audit")
    if not v_match or not valid_match:
        raise ValueError("Ordered validation arrays disagree with the published cohort; see the audit")
    write_csv(EXPERIMENT / "formal/val.csv", rows)
    write_csv(EXPERIMENT / "formal/clean_val.csv", clean)


def build_training():
    """Publish the full reconstructed train cohort only after verifying the published clip count."""
    clips, _, status = enumerate_split("train", [(0, 1000), (3000, 3600)])
    rows = [item[0] for item in clips]
    report = {**summarize(rows), **status, "team_reported_compact_files": 1582,
              "compact_file_difference": status["with_compact_file"] - 1582,
              "identity_status": "Rebuilt from reference rules. Individual team training IDs were not published."}
    write_audit("training", report)
    print(json.dumps(report), flush=True)
    if len(rows) != 1210:
        raise ValueError("Training target count differs from 1210; see the audit")
    write_csv(EXPERIMENT / "formal/train.csv", rows)


def main():
    """Generate the requested independently verifiable pilot, validation or training manifests."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "validation", "training"])
    parser.add_argument("--reference", type=Path, default=ANALYSIS / "vjepa2_reference/validation_labels.npz")
    args = parser.parse_args()
    if args.stage == "pilot":
        build_pilot()
    elif args.stage == "validation":
        build_validation(args.reference)
    else:
        build_training()


if __name__ == "__main__":
    main()
