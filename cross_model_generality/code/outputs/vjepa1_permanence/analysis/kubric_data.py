"""Read a fixed V-JEPA permanence clip manifest and construct native and common-grid labels."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def read_manifest(path):
    """Read the ordered CSV, whose frame numbers are zero-based and whose scene paths are explicit."""
    with Path(path).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def tubelet_labels(masks, visibility, area, frames):
    """Form eight two-frame tubelets with 14/16 soft occupancy, 64 binary masks, visibility and validity."""
    paired_mask = torch.from_numpy(masks[frames].astype(np.float32)).reshape(8, 2, 128, 128).mean(1)
    occupancy = F.adaptive_avg_pool2d(paired_mask, 14)
    common_occupancy = F.adaptive_avg_pool2d(paired_mask, 16)
    binary_mask = F.adaptive_avg_pool2d(paired_mask, 64) > 0.5
    fractions = torch.from_numpy(visibility[frames].reshape(8, 2)).mean(1)
    valid = torch.from_numpy((area[frames] > 0).reshape(8, 2)).all(1)
    return {"y": occupancy, "y16": common_occupancy, "y64": binary_mask, "v": fractions, "valid": valid}


class ClipDataset(torch.utils.data.Dataset):
    """Dataset of ordered manifest rows with RGB and labels for the exact same 16 raw frames."""

    def __init__(self, manifest_path):
        """Load one fixed manifest rather than selecting targets afresh in a training worker."""
        self.manifest_path = Path(manifest_path)
        self.rows = read_manifest(manifest_path)

    def __len__(self):
        """Return the number of target clips in this manifest."""
        return len(self.rows)

    def __getitem__(self, index):
        """Return time-major uint8 RGB, three amodal grids, float visibility, boolean validity and clip ID."""
        row = self.rows[index]
        frames = np.asarray([int(value) for value in row["frames"].split()], dtype=np.int64)
        target = int(row["object_index"])
        with np.load(row["path"], allow_pickle=False) as scene:
            if int(scene["ids"][target]) != int(row["instance_id"]):
                raise ValueError(f"Instance identity changed for {row['clip_id']}")
            masks = np.unpackbits(scene["amodal"][target], axis=-1, count=128)
            labels = tubelet_labels(masks, scene["vis"][target], scene["area"][target], frames)
            rgb = torch.from_numpy(scene["rgb"][frames])
        return {**labels, "rgb": rgb, "clip_id": row["clip_id"]}
