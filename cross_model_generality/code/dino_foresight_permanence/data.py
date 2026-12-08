"""Cache official framewise PCA features and whole-image Kubric labels for the formal cohorts."""

import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from vjepa1_permanence.features import exclusive_lock, file_digest, json_digest, save_arrays, save_json


ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "outputs/vjepa1_permanence/formal"
STAGE = ROOT / "outputs/dino_foresight_permanence/formal"
SPLIT_COUNTS = {"train": 1210, "val": 152, "clean_val": 89}
OFFSETS = np.array([2, 6, 10, 14, 18], dtype=np.int64)
FEATURE_SHAPE = (5, 16, 32, 1152)
LABEL_SPECS = {
    "y": ((5, 16, 32), np.float32),
    "y16": ((5, 16, 16), np.float32),
    "y64": ((5, 64, 64), np.bool_),
    "v": ((5,), np.float32),
    "valid": ((5,), np.bool_),
    "frame_numbers": ((5,), np.int64),
    "clip_id": ((), "<U128"),
}


@lru_cache(maxsize=4096)
def _digest_version(path, inode, size, mtime_ns, ctime_ns):
    """Hash bytes once per Linux file identity and modification state within this process."""
    return file_digest(path)


def content_digest(path):
    """Return a SHA-256 bound to the file's current bytes and reject concurrent modification."""
    path = Path(path)
    before = path.stat()
    key = (before.st_ino, before.st_size, before.st_mtime_ns, before.st_ctime_ns)
    digest = _digest_version(path, *key)
    after = path.stat()
    if (after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != key:
        raise OSError(f"Data changed during verification: {path}")
    return digest


def read_rows(split):
    """Read the full accepted manifest and validate ordered identities and source frame indices."""
    if split not in SPLIT_COUNTS:
        raise ValueError(f"Unknown formal split: {split}")
    with (MANIFESTS / f"{split}.csv").open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    identifiers = [row["clip_id"] for row in rows]
    if len(set(identifiers)) != len(rows) or len(rows) != SPLIT_COUNTS[split]:
        raise ValueError(f"Unexpected clip count or repeated identity in {split}")
    for row in rows:
        start = int(row["start"])
        expected = f"{row['scene']}_{row['variant']}_obj{int(row['instance_id']):03d}_s{start:02d}"
        frames = [int(value) for value in row["frames"].split()]
        if row["split"] != split or row["clip_id"] != expected or len(expected) > 128:
            raise ValueError(f"Invalid manifest identity: {row}")
        if Path(row["path"]).stem != row["scene"] or frames != list(range(start, start + 32, 2)):
            raise ValueError(f"Invalid scene or first-generation frame mapping: {expected}")
    return rows


def label_settings(split, rows):
    """Identify the accepted CSV, individual compact archives and single-frame spatial convention."""
    paths = sorted({row["path"] for row in rows})
    return {
        "manifest": str(MANIFESTS / f"{split}.csv"),
        "manifest_sha256": content_digest(MANIFESTS / f"{split}.csv"),
        "compact_files_sha256": {path: content_digest(path) for path in paths},
        "frame_offsets": OFFSETS.tolist(),
        "protocol": "kubric-single-frame-128-amodal-whole-image-area-v1",
        "reader_sha256": content_digest(__file__),
    }


def soft_occupancy(masks, height, width):
    """Average compact 128-square binary masks in normalized image cells, preserving XY orientation."""
    cells = masks.reshape(len(masks), height, 128 // height, width, 128 // width)
    return cells.mean(axis=(2, 4), dtype=np.float32)


def read_clip_labels(row):
    """Select the actual frame's amodal mask, native amodal area and compact visible fraction."""
    frames = int(row["start"]) + OFFSETS
    target = int(row["object_index"])
    with np.load(row["path"], allow_pickle=False) as scene:
        if target < 0 or int(scene["ids"][target]) != int(row["instance_id"]):
            raise ValueError(f"Compact target identity differs for {row['clip_id']}")
        if str(scene["variant"].item()) != row["variant"] or int(scene["mask_width"]) != 128:
            raise ValueError(f"Compact view or mask resolution differs for {row['clip_id']}")
        packed = scene["amodal"][target, frames]
        masks = np.unpackbits(packed, axis=-1, count=128)
        area = scene["area"][target, frames]
        fractions = scene["vis"][target, frames]
    if masks.shape != (5, 128, 128) or area.shape != (5,) or fractions.shape != (5,):
        raise ValueError(f"Invalid compact annotation dimensions for {row['clip_id']}")
    if not np.isfinite(fractions).all() or np.any((fractions < 0) | (fractions > 1) | (area < 0)):
        raise ValueError(f"Invalid area or visible fraction for {row['clip_id']}")
    return {
        "y": soft_occupancy(masks, 16, 32),
        "y16": soft_occupancy(masks, 16, 16),
        "y64": soft_occupancy(masks, 64, 64) > 0.5,
        "v": fractions, "valid": area > 0, "clip_id": row["clip_id"], "frame_numbers": frames,
    }


def label_audit(labels, rows):
    """Summarize the labels and actual scene and clip denominators at the sole forecast horizon."""
    valid = labels["valid"][:, -1]
    visibility = labels["v"][:, -1]
    scenes = np.asarray([row["scene"] for row in rows])
    groups = {"all": np.ones_like(valid), "valid": valid, "visible": valid & (visibility > 0.8),
              "hidden": valid & (visibility < 0.2), "strict": valid & (visibility < 0.05)}
    canonical = labels["y"].reshape(len(rows), 5, 16, 16, 2).mean(-1)
    if not np.array_equal(canonical, labels["y16"]):
        raise ValueError("Averaging adjacent native X cells fails to recover the canonical grid")
    query_empty = labels["y"][:, 0].sum((-1, -2)) == 0
    return {
        "frame_offsets": OFFSETS.tolist(), "last_observed_offset": 14, "forecast_horizon_raw_frames": 4,
        "forecast_offset": 18, "source_jepa_tubelet_zero_based": [0, 1, 2, 3, 4],
        "source_jepa_pair_offsets": [[int(right - 2), int(right)] for right in OFFSETS],
        "label_geometry": "Whole-image normalized XY, no crop. 128x128 amodal area pooling to 16x32 and 16x16; 64x64 pooled fraction > 0.5.",
        "forecast_counts": {name: {"clips": int(group.sum()), "scenes": int(len(np.unique(scenes[group])))}
                            for name, group in groups.items()},
        "all_frames_valid_visible": int(np.count_nonzero(labels["valid"] & (labels["v"] > 0.8))),
        "initial_frame_invalid": int((~labels["valid"][:, 0]).sum()),
        "initial_frame_empty_query": int(query_empty.sum()),
        "initial_frame_visibility_at_or_below_0_8": int((labels["v"][:, 0] <= 0.8).sum()),
        "valid_forecast_empty_y64": int((valid & ~labels["y64"][:, -1].any((-2, -1))).sum()),
        "valid_forecast_without_hit_eligible_cell": int((valid & (labels["y16"][:, -1].max((-2, -1)) <= 0.25)).sum()),
    }


def verify_labels(directory, rows, settings):
    """Verify file hashes, shapes, clip identities, absolute frame numbers and the scored denominators."""
    metadata = json.loads((directory / "labels.json").read_text())
    if metadata["settings"] != settings or metadata["labels_sha256"] != content_digest(directory / "labels.npz"):
        raise ValueError(f"Label content or inputs have changed at {directory}")
    with np.load(directory / "labels.npz", allow_pickle=False) as archive:
        labels = dict(archive)
    for key, (shape, dtype) in LABEL_SPECS.items():
        if labels[key].shape != (len(rows), *shape) or labels[key].dtype != np.dtype(dtype):
            raise ValueError(f"Incorrect cached array for {key} at {directory}")
    frames = np.array([int(row["start"]) for row in rows])[:, None] + OFFSETS
    ids = [row["clip_id"] for row in rows]
    if not np.array_equal(labels["clip_id"], ids) or not np.array_equal(labels["frame_numbers"], frames):
        raise ValueError(f"Cached label order or frame numbering differs from manifest: {directory}")
    if metadata["clip_id_sha256"] != json_digest(ids) or metadata["audit"] != label_audit(labels, rows):
        raise ValueError(f"Cached label audit no longer matches {directory}")
    return labels, metadata


def prepare_split_labels(split):
    """Publish all ordered labels from compact archives or verify the matching completed result."""
    directory = STAGE / "cache" / split
    rows = read_rows(split)
    settings = label_settings(split, rows)
    with exclusive_lock(directory / ".labels.lock"):
        if not (directory / "labels.json").exists():
            labels = {key: np.empty((len(rows), *shape), dtype=dtype)
                      for key, (shape, dtype) in LABEL_SPECS.items()}
            for index, row in enumerate(rows):
                for key, value in read_clip_labels(row).items():
                    labels[key][index] = value
            audit = label_audit(labels, rows)
            if split == "clean_val" and audit["all_frames_valid_visible"] != 5 * len(rows):
                raise ValueError("A sustained-visible clip has a missing or occluded selected frame")
            save_arrays(directory / "labels.npz", **labels)
            save_json(directory / "labels.json", {
                "settings": settings, "audit": audit, "clip_id_sha256": json_digest(labels["clip_id"].tolist()),
                "labels_sha256": content_digest(directory / "labels.npz"),
            })
        return verify_labels(directory, rows, settings)


def prepare_labels():
    """Build the complete CPU annotation component of all official caches and report scoring counts."""
    for split in SPLIT_COUNTS:
        _, metadata = prepare_split_labels(split)
        print(split, json.dumps(metadata["audit"]), flush=True)


def read_rgb(path, frames):
    """Load selected original 256-square uint8 frames from the identified compact scene."""
    with np.load(path, allow_pickle=False) as scene:
        rgb = scene["rgb"][frames]
    if rgb.dtype != np.uint8 or rgb.shape != (5, 256, 256, 3):
        raise ValueError(f"Unexpected compact RGB format for {path}")
    return torch.from_numpy(rgb)


def encode_images(encoder, rgb):
    """Use the frozen encoder with images as a batch and require finite, unrounded FP32 PCA tokens."""
    features = encoder.encode(rgb)
    if features.shape != (len(rgb), *FEATURE_SHAPE[1:]) or features.dtype != torch.float32:
        raise ValueError(f"Unexpected encoder output shape {features.shape} or dtype {features.dtype}")
    if not features.is_cuda or not torch.isfinite(features).all():
        raise ValueError("Encoder must return finite CUDA FP32 PCA features")
    return features


def order_audit(encoder, rgb, separate):
    """Test the first formal sample against reversed frames and separate past/future encoder calls."""
    forward = encode_images(encoder, rgb)
    reversed_back = encode_images(encoder, rgb.flip(0)).flip(0)
    torch.testing.assert_close(reversed_back, forward, atol=2e-4, rtol=1e-4)
    torch.testing.assert_close(separate, forward, atol=2e-4, rtol=1e-4)
    return {"reversed_max_absolute_error": (reversed_back - forward).abs().max().item(),
            "separate_context_and_future_max_absolute_error": (separate - forward).abs().max().item(),
            "absolute_tolerance": 2e-4, "relative_tolerance": 1e-4}


def array_digest(array):
    """Hash contiguous raw FP32 bytes without copying a feature chunk into Python memory."""
    return hashlib.sha256(memoryview(array).cast("B")).hexdigest()


def open_progress(directory, count, settings):
    """Open the unpublished array and verify committed prefix chunks following an interruption."""
    path = directory / "progress.json"
    progress = json.loads(path.read_text()) if path.exists() else {"settings": settings, "chunks": []}
    if progress["settings"] != settings:
        raise ValueError(f"Partial feature cache belongs to different inputs at {directory}")
    array = np.lib.format.open_memmap(
        directory / "full.npy", mode="r+" if path.exists() else "w+", shape=(count, *FEATURE_SHAPE), dtype=np.float32
    )
    if array.shape != (count, *FEATURE_SHAPE) or array.dtype != np.float32:
        raise ValueError(f"Partial feature cache shape or dtype differs at {directory}")
    done = 0
    for chunk in progress["chunks"]:
        stop = chunk["stop"]
        if not done < stop <= count or chunk["sha256"] != array_digest(array[done:stop]):
            raise ValueError(f"Committed feature rows are corrupt at {directory} index {done}")
        done = stop
    return array, progress, done


def cache_settings(encoder, label_metadata):
    """Bind the framewise features to exact labels, input archives and immutable model assets."""
    identity = json.loads(json.dumps(encoder.cache_identity, sort_keys=True, allow_nan=False))
    if not isinstance(identity, dict) or not identity:
        raise ValueError("A nonempty encoder.cache_identity dictionary is required")
    return {
        "protocol": "kubric-official-lowres-five-independent-fp32-images-v1",
        "encoder": identity, "label_settings_sha256": json_digest(label_metadata["settings"]),
        "clip_id_sha256": label_metadata["clip_id_sha256"], "labels_sha256": label_metadata["labels_sha256"],
        "reader_sha256": content_digest(__file__),
    }


@torch.inference_mode()
def build_split_cache(encoder, split):
    """Cache the whole formal cohort in manifest order, keeping all future RGB outside context calls."""
    labels, label_metadata = prepare_split_labels(split)
    settings = cache_settings(encoder, label_metadata)
    directory = STAGE / "cache" / split
    rows = read_rows(split)
    with exclusive_lock(directory / ".features.lock"):
        if (directory / "metadata.json").exists():
            if load_cache(split)["metadata"]["settings"] != settings:
                raise ValueError(f"Completed feature cache belongs to different model assets at {directory}")
            return
        array, progress, start = open_progress(directory, len(rows), settings)
        for index in range(start, len(rows)):
            rgb = read_rgb(rows[index]["path"], labels["frame_numbers"][index])
            features = torch.cat((encode_images(encoder, rgb[:4]), encode_images(encoder, rgb[4:])))
            if index == 0 and split == "train":
                progress["order_audit"] = order_audit(encoder, rgb, features)
            array[index] = features.cpu().numpy()
            stop = index + 1
            if stop % 32 == 0 or stop == len(rows):
                chunk = array[start:stop]
                array.flush()
                with (directory / "full.npy").open("rb") as stream:
                    os.fsync(stream.fileno())
                progress["chunks"].append({"stop": stop, "sha256": array_digest(chunk),
                                           "min": float(chunk.min()), "max": float(chunk.max())})
                save_json(directory / "progress.json", progress)
                start = stop
                print(f"Formal DINO cache {split}: {stop}/{len(rows)}", flush=True)
        chunks = progress["chunks"]
        metadata = {
            "settings": settings, "count": len(rows), "shape": list(array.shape), "dtype": str(array.dtype),
            "clip_id_sha256": label_metadata["clip_id_sha256"], "labels_sha256": label_metadata["labels_sha256"],
            "full_sha256": content_digest(directory / "full.npy"), "label_audit": label_metadata["audit"],
            "features_min": min(chunk["min"] for chunk in chunks), "features_max": max(chunk["max"] for chunk in chunks),
            "order_audit": progress.get("order_audit"), "observed_frame_batch": 4, "future_frame_batch": 1,
            "process_peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
            "process_peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
        }
        save_json(directory / "metadata.json", metadata)
        (directory / "progress.json").unlink(missing_ok=True)


def build_caches(encoder):
    """Build or verify all three frozen-feature caches using the official pretrained encoder."""
    for split in SPLIT_COUNTS:
        build_split_cache(encoder, split)


def load_cache(split):
    """Return a verified read-only FP32 feature memmap, ordered label arrays and provenance."""
    rows = read_rows(split)
    directory = STAGE / "cache" / split
    metadata = json.loads((directory / "metadata.json").read_text())
    labels, label_metadata = verify_labels(directory, rows, label_settings(split, rows))
    settings = metadata["settings"]
    if (settings["label_settings_sha256"] != json_digest(label_metadata["settings"])
            or settings["reader_sha256"] != content_digest(__file__)
            or metadata["labels_sha256"] != label_metadata["labels_sha256"]
            or metadata["clip_id_sha256"] != label_metadata["clip_id_sha256"]):
        raise ValueError(f"Feature and label provenance differ at {directory}")
    full_path = directory / "full.npy"
    if metadata["full_sha256"] != content_digest(full_path):
        raise ValueError(f"Feature content has changed at {full_path}")
    array = np.load(full_path, mmap_mode="r", allow_pickle=False)
    if array.shape != (len(rows), *FEATURE_SHAPE) or array.dtype != np.float32:
        raise ValueError(f"Unexpected DINO feature shape or dtype at {full_path}")
    return {"full": array, "labels": labels, "metadata": metadata}


if __name__ == "__main__":
    prepare_labels()
