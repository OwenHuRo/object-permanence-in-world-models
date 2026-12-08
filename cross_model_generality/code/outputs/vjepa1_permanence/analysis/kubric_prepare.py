"""Reconstruct Aman's per-scene compact Kubric arrays and an optional sustained-visible control."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import io
import json
import os
from pathlib import Path
import re
import tempfile

import cv2
import numpy as np
from PIL import Image

from kubric_archive import COMPACT, cache_directory, index_scenes, read_members

ARCHIVES = {"train_0000_0999": (0, 1000), "train_3000_3599": (3000, 3600), "val_3600_3799": (3600, 3800)}


def select_instances(metadata, controls):
    """Return the team's candidate indices, then high-visibility noncandidate control indices for validation."""
    candidates = []
    others = []
    for index, instance in enumerate(metadata["instances"]):
        visibility = np.asarray(instance["visibility"], dtype=float)
        if visibility[:8].max() > 150 and visibility[8:].min() < 0.2 * visibility[:8].max():
            candidates.append(index)
        elif visibility.min() > 150:
            others.append((float(visibility.min()), index))
    additional = [index for _, index in sorted(others, reverse=True)[:2]] if controls else []
    return candidates, additional


def rgb_frames(payload, count):
    """Decode team MP4 color frames with OpenCV's RGB order and 256-pixel area resize."""
    with tempfile.NamedTemporaryFile(suffix=".mp4") as video:
        video.write(payload)
        video.flush()
        capture = cv2.VideoCapture(video.name, cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
        frames = []
        try:
            for _ in range(count):
                ok, frame = capture.read()
                if not ok:
                    raise ValueError(f"RGB MP4 ended at frame {len(frames)} of {count}")
                frames.append(cv2.resize(frame[:, :, ::-1], (256, 256), interpolation=cv2.INTER_AREA))
        finally:
            capture.release()
    return np.stack(frames)


def png_array(payload):
    """Decode the original PNG labels without changing palette indices or the image orientation."""
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image)


def masks_for_object(segmentations, payloads, keys, instance_id):
    """Calculate raw area, true visible fraction and nearest-neighbor amodal masks per native frame."""
    amodal = []
    area = []
    fractions = []
    for segmentation, key in zip(segmentations, keys):
        original = png_array(payloads[key]) > 0
        size = original.sum()
        areas_visible = np.count_nonzero((segmentation == instance_id) & original)
        amodal.append(cv2.resize(original.astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST))
        area.append(size)
        fractions.append(areas_visible / max(size, 1))
    return np.stack(amodal).astype(bool), np.asarray(area, dtype=np.int32), np.asarray(fractions, dtype=np.float32)


def prepare_scene(scene, members, source, etag, pool, destination):
    """Build one atomic scene file, preserving the original archive's first scene-root JSON variant."""
    output = destination / f"{scene}.npz"
    empty_marker = destination / f"{scene}.empty"
    if output.exists() or empty_marker.exists():
        return "cached"
    metadata_name = next(key for key in members if "/" not in key and key.endswith(".json"))
    metadata = json.loads(read_members(source, etag, [members[metadata_name]], pool)[metadata_name])
    count = metadata["scene"]["num_frames"]
    del metadata["scene"]
    candidates, extras = select_instances(metadata, destination.name == "val")
    del metadata
    variant = re.search(r"p\d+_v\d+", metadata_name).group()
    prefix = f"frames_{variant}/"
    chosen = [index for index in candidates + extras if f"{prefix}divided_segmentation_{index:03d}_00000.png" in members]
    if not chosen:
        empty_marker.touch()
        return "empty"
    rgb_key = metadata_name[:-5] + "_rgb.mp4"
    seg_keys = [f"{prefix}segmentation_{frame:05d}.png" for frame in range(count)]
    keys_by_object = [[f"{prefix}divided_segmentation_{index:03d}_{frame:05d}.png" for frame in range(count)] for index in chosen]
    keys = [rgb_key] + seg_keys + [key for object_keys in keys_by_object for key in object_keys]
    payloads = read_members(source, etag, [members[key] for key in keys], pool)
    rgb = rgb_frames(payloads[rgb_key], count)
    segmentations = [png_array(payloads[key]) for key in seg_keys]
    annotations = [masks_for_object(segmentations, payloads, keys, index + 1) for index, keys in zip(chosen, keys_by_object)]
    temporary = output.with_suffix(f".{os.getpid()}.tmp.npz")
    with temporary.open("wb") as stream:
        np.savez(stream, rgb=rgb, amodal=np.packbits(np.stack([item[0] for item in annotations]), axis=-1),
                 vis=np.stack([item[2] for item in annotations]), area=np.stack([item[1] for item in annotations]),
                 ids=np.asarray(chosen) + 1, is_candidate=np.isin(chosen, candidates), variant=variant,
                 rgb_crc32=members[rgb_key].crc, metadata_crc32=members[metadata_name].crc, mask_width=128)
    temporary.replace(output)
    return "prepared"


def prepare_archive(archive, lower, upper, scene_workers, range_workers):
    """Process scenes in increasing scene order with independent request and scene worker pools."""
    index, source, etag = cache_directory(archive)
    destination = COMPACT / archive.split("_")[0]
    destination.mkdir(parents=True, exist_ok=True)
    grouped = index_scenes(index, lower, upper)
    if len(grouped) != upper - lower:
        raise ValueError(f"Number of indexed scenes {len(grouped)} differs from required {upper - lower}")
    status = Counter()
    errors = []
    with ThreadPoolExecutor(range_workers) as io_pool, ThreadPoolExecutor(scene_workers) as scene_pool:
        jobs = {scene_pool.submit(prepare_scene, scene, members, source, etag, io_pool, destination): scene
                for scene, members in sorted(grouped.items())}
        for job in as_completed(jobs):
            try:
                status[job.result()] += 1
            except Exception as exc:
                errors.append((jobs[job], repr(exc)))
                print("ERROR", jobs[job], repr(exc), flush=True)
            if (sum(status.values()) + len(errors)) % 10 == 0:
                print(archive, lower, upper, dict(status), "errors", len(errors), flush=True)
    if errors:
        raise RuntimeError(f"{len(errors)} scene(s) failed, first: {errors[0]}")
    print("COMPLETE", archive, lower, upper, dict(status), flush=True)


def main():
    """Rebuild the chosen interval and skip only completely committed scene outputs on a retry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", choices=ARCHIVES)
    parser.add_argument("--lower", type=int)
    parser.add_argument("--upper", type=int)
    parser.add_argument("--scene-workers", type=int, default=8)
    parser.add_argument("--range-workers", type=int, default=40)
    args = parser.parse_args()
    lower, upper = ARCHIVES[args.archive]
    cv2.setNumThreads(1)
    prepare_archive(args.archive, args.lower if args.lower is not None else lower,
                    args.upper if args.upper is not None else upper, args.scene_workers, args.range_workers)


if __name__ == "__main__":
    main()
