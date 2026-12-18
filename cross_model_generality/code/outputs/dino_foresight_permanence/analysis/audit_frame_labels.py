"""Independently reconstruct every formal DINO frame label from the accepted Kubric manifests."""

import csv
import hashlib
import json
import os
import platform
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d


OUTPUT = Path(__file__).resolve().parent
CACHE = OUTPUT.parent / "formal" / "cache"
MANIFESTS = OUTPUT.parents[1] / "vjepa1_permanence" / "formal"
EXPECTED_CLIPS = {"train": 1210, "val": 152, "clean_val": 89}
JEPA_FRAME_POSITIONS = [1, 3, 5, 7, 9]
LABEL_FIELDS = ("clip_id", "frame_numbers", "v", "valid", "y", "y16", "y64")


def sha256(path):
    """Return the SHA-256 of the exact on-disk file bytes."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def reference_labels(row):
    """Pool raw single-frame amodal masks in CPU PyTorch at the right endpoints of JEPA frame pairs."""
    sequence = np.array([int(frame) for frame in row["frames"].split()], dtype=np.int64)
    frames = sequence[JEPA_FRAME_POSITIONS]
    if not np.array_equal(frames, int(row["start"]) + np.array([2, 6, 10, 14, 18])):
        raise ValueError(f"Invalid JEPA-DINO frame correspondence for {row['clip_id']}")
    obj = int(row["object_index"])
    with np.load(row["path"], allow_pickle=False) as scene:
        if int(scene["ids"][obj]) != int(row["instance_id"]) or str(scene["variant"].item()) != row["variant"]:
            raise ValueError(f"Incorrect compact object or camera variant for {row['clip_id']}")
        binary = np.unpackbits(scene["amodal"][obj], axis=-1)
        masks = torch.as_tensor(binary[frames], dtype=torch.float32, device="cpu")
        visibility = scene["vis"][obj, frames]
        valid = scene["area"][obj, frames] > 0
    if tuple(masks.shape) != (5, 128, 128):
        raise ValueError(f"Unexpected compact mask geometry for {row['clip_id']}")
    return {
        "clip_id": row["clip_id"], "frame_numbers": frames, "v": visibility, "valid": valid,
        "y": adaptive_avg_pool2d(masks, (16, 32)).numpy(),
        "y16": adaptive_avg_pool2d(masks, (16, 16)).numpy(),
        "y64": (adaptive_avg_pool2d(masks, (64, 64)) > 0.5).numpy(),
    }


def audit_split(split):
    """Verify identities, byte provenance and every cached label for one complete formal split."""
    manifest = MANIFESTS / f"{split}.csv"
    with manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != EXPECTED_CLIPS[split] or len({row["clip_id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected formal cohort size or repeated identity in {split}")
    directory = CACHE / split
    metadata = json.loads((directory / "labels.json").read_text(encoding="utf-8"))
    manifest_hash = sha256(manifest)
    archive_hash = sha256(directory / "labels.npz")
    compact_hashes = {name: sha256(name) for name in sorted({row["path"] for row in rows})}
    inputs_match = {
        "manifest": manifest_hash == metadata["settings"]["manifest_sha256"],
        "labels": archive_hash == metadata["labels_sha256"],
        "all_compact_archives": compact_hashes == metadata["settings"]["compact_files_sha256"],
    }
    with np.load(directory / "labels.npz", allow_pickle=False) as archive:
        labels = dict(archive)
    if set(labels) != set(LABEL_FIELDS) or any(len(array) != len(rows) for array in labels.values()):
        raise ValueError(f"Unexpected number of label rows or label fields in {split}")
    mismatches = dict.fromkeys(LABEL_FIELDS, 0)
    minimum_query_visibility = 1.0
    query_under_threshold = 0
    empty_queries = 0
    for index, row in enumerate(rows):
        reference = reference_labels(row)
        for key, value in reference.items():
            mismatches[key] += int(not np.array_equal(labels[key][index], value))
        initial_visibility = float(reference["v"][0])
        minimum_query_visibility = min(minimum_query_visibility, initial_visibility)
        query_under_threshold += int(initial_visibility <= 0.8)
        empty_queries += int(not reference["y"][0].any())
    return {
        "passed": all(inputs_match.values()) and not any(mismatches.values()),
        "clips_checked": len(rows), "frames_checked": 5 * len(rows),
        "distinct_compact_archives_checked": len(compact_hashes),
        "input_fingerprint_matches": inputs_match, "mismatched_clip_rows_by_field": mismatches,
        "minimum_initial_visibility_fraction": minimum_query_visibility,
        "initial_frames_at_or_below_0_8_visibility": query_under_threshold,
        "initial_frames_with_empty_amodal_query": empty_queries,
        "manifest_sha256": manifest_hash, "cached_labels_sha256": archive_hash,
        "compact_archive_hash_inventory": str((directory / "labels.json").relative_to(OUTPUT.parents[2])),
        "compact_archive_hash_inventory_file_sha256": sha256(directory / "labels.json"),
    }


def save_report(report):
    """Atomically publish the JSON audit beside this analysis script once every split has finished."""
    destination = OUTPUT / "frame_label_reconstruction_audit.json"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=OUTPUT, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)
    return destination


def main():
    """Reconstruct the full accepted dataset on CPU and exit unsuccessfully on any disagreement."""
    torch.set_num_threads(1)
    splits = {split: audit_split(split) for split in EXPECTED_CLIPS}
    report = {
        "passed": all(result["passed"] for result in splits.values()),
        "scope": "All manifest rows and all five sampled single frames. Each target clip is counted independently.",
        "protocol": "Select zero-based JEPA manifest positions [1, 3, 5, 7, 9]. Decode compact amodal masks to 128x128. Apply CPU PyTorch adaptive average pooling over the full image at 16x32, 16x16, and 64x64. Threshold only the 64x64 masks at strictly greater than 0.5. Use original frame visibility and positive amodal area for validity.",
        "comparison": "Exact array equality for each field in every clip, including complete masks. Verify the manifest, cached archive and all referenced compact archives against SHA-256 values recorded at label generation.",
        "script_sha256": sha256(__file__), "python_version": platform.python_version(),
        "torch_version": torch.__version__, "numpy_version": np.__version__, "device": "cpu",
        "clips_checked": sum(result["clips_checked"] for result in splits.values()),
        "frames_checked": sum(result["frames_checked"] for result in splits.values()), "splits": splits,
    }
    path = save_report(report)
    print(f"Passed={report['passed']}, clips={report['clips_checked']}, frames={report['frames_checked']}, report={path}")
    if not report["passed"]:
        raise ValueError(f"Label reconstruction audit failed. See {path}")


if __name__ == "__main__":
    main()
