"""Audit compact ZIP array signatures, selected IDs, scene splits and mask-only validation baselines."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import zipfile

import numpy as np
import torch

from kubric_data import ClipDataset, read_manifest
from kubric_manifest import EXPERIMENT, write_audit

REFERENCE_COMMIT = "7a7d7a3eab0f1cc84d9b03a8d374d0f71c27ebb1"


def reference_arrays(repository):
    """Read the original validation token evidence from the pinned local Git object."""
    name = f"{REFERENCE_COMMIT}:vjepa_permanence/results/exp_probe_vitl_tokens.npz"
    source = subprocess.check_output(["git", "-C", str(repository), "show", name])
    with np.load(io.BytesIO(source), allow_pickle=False) as arrays:
        return {field: arrays[field] for field in ["v", "valid", "copy_hit", "copy_iou", "chance_hit"]}


def mask_only_baselines(sample):
    """Compute reference copy/oracle and chance values directly from the returned common-grid masks."""
    soft_masks = sample["y16"].numpy()
    masks = sample["y64"].numpy()
    fractions = sample["v"].numpy()
    valid = sample["valid"].numpy()
    hit = np.zeros(8, dtype=np.float32)
    iou = np.zeros(8, dtype=np.float32)
    last = None
    for t in range(8):
        if valid[t] and fractions[t] > 0.8:
            last = t
        if last is not None:
            iou[t] = np.count_nonzero(masks[t] & masks[last]) / max(np.count_nonzero(masks[t] | masks[last]), 1)
            hit[t] = soft_masks[t].flat[soft_masks[last].argmax()] > 0.25
    return {"v": fractions, "valid": valid, "copy_hit": hit, "copy_iou": iou,
            "chance_hit": (soft_masks > 0.25).mean(axis=(-2, -1)).astype(np.float32)}


def audit_validation(repository):
    """Require exact per-row equality on two label sequences and three independent spatial statistics."""
    expected = reference_arrays(repository)
    comparisons = {key: [] for key in expected}
    torch.set_num_threads(1)
    for item in ClipDataset(EXPERIMENT / "formal/val.csv"):
        baseline = mask_only_baselines(item)
        for key in comparisons:
            comparisons[key].append(baseline[key])
    result = {key: bool(np.array_equal(np.stack(values), expected[key])) for key, values in comparisons.items()}
    report = {"reference_commit": REFERENCE_COMMIT, "shape": list(expected["v"].shape), "exact_matches": result}
    write_audit("spatial", report)
    if not all(result.values()):
        raise ValueError(f"Validation spatial label audit failed: {result}")
    print(json.dumps(report))


def compact_signature(paths):
    """Fingerprint ordered scene names and all original NumPy array member names, lengths and CRC32 values."""
    digest = hashlib.sha256()
    for path in sorted(set(paths)):
        with zipfile.ZipFile(path) as archive:
            for entry in archive.infolist():
                line = f"{path.name}\t{entry.filename}\t{entry.file_size}\t{entry.CRC:08x}\n"
                digest.update(line.encode())
    return digest.hexdigest()


def audit_cohort():
    """Record manifest hashes and compact signatures, asserting object ID uniqueness and split containment."""
    report = {}
    membership = {}
    for mode in ["pilot", "formal"]:
        membership[mode] = {}
        report[mode] = {}
        for name in ["train", "val", "clean_val"]:
            path = EXPERIMENT / mode / f"{name}.csv"
            rows = read_manifest(path)
            ids = {row["clip_id"] for row in rows}
            scenes = {row["scene"] for row in rows}
            if len(rows) != len(ids):
                raise ValueError(f"Duplicate clip IDs in {path}")
            membership[mode][name] = (ids, scenes)
            report[mode][name] = {"clips": len(ids), "scenes": len(scenes),
                                  "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                  "compact_members_signature": compact_signature(Path(row["path"]) for row in rows)}
        if membership[mode]["train"][1] & membership[mode]["val"][1]:
            raise ValueError(f"Training/validation scene overlap for {mode}")
        if not membership[mode]["clean_val"][1] <= membership[mode]["val"][1]:
            raise ValueError(f"Sustained-visible control has a scene outside {mode} validation")
    for name in membership["pilot"]:
        if not membership["pilot"][name][0] <= membership["formal"][name][0]:
            raise ValueError(f"Some pilot {name} clip is outside the full cohort")
    write_audit("cohort", report)
    print(json.dumps(report))


def main():
    """Run an independent spatial-label check, or freeze the completed cohort's content signatures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["validation", "cohort"])
    parser.add_argument("--reference-repo", type=Path)
    args = parser.parse_args()
    if args.stage == "validation":
        if args.reference_repo is None:
            parser.error("validation requires --reference-repo")
        audit_validation(args.reference_repo)
    else:
        audit_cohort()


if __name__ == "__main__":
    main()
