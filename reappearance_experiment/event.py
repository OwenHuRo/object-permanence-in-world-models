"""Shared data and frame conventions for the single Kubric reappearance experiment."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


PROJECT = Path(__file__).resolve().parents[1]
SCENE = "kubcon_v10_scn03670"
OBJECT = 19
DATA = Path.home() / "datasets/tcow/kubric_random/val" / SCENE / "frames_p0_v0"
OUTPUT = PROJECT / "outputs/scn03670_obj19_wan_vace"
WEIGHTS = PROJECT / "models/Wan2.1-VACE-1.3B"
SAM = PROJECT / "models/SAM2.1-small"
SIZE = (384, 288)
FRAMES = 36
MODEL_FRAMES = 37
FPS = 12
SEED = 42
STEPS = 20
BLOCK = 14
PROMPT = "A continuous video of the same scene."


def read_rgb(path):
    """Read an RGB image and close its file immediately."""
    with Image.open(path) as image:
        return image.convert("RGB")


def rgb(frame):
    """Return an original 480 by 360 observation, indexed from zero."""
    return read_rgb(DATA / f"rgba_{frame:05d}.png")


def resized_truth(frame):
    """Resize a real observation to the uncropped model field of view."""
    return rgb(frame).resize(SIZE, Image.Resampling.LANCZOS)


def generated(cutoff, frame):
    """Read a forecast by its last observed frame and its target frame."""
    return read_rgb(frame_path(run_dir(cutoff), frame))


def truth_mask(frame, amodal=False):
    """Return a boolean mask for object 19 in native image coordinates."""
    prefix = f"divided_segmentation_{OBJECT:03d}" if amodal else "segmentation"
    with Image.open(DATA / f"{prefix}_{frame:05d}.png") as image:
        if amodal:
            return np.asarray(image.convert("RGB")).any(axis=-1)
        return np.asarray(image) == OBJECT + 1


def make_conditions(cutoff, read=rgb):
    """Read only frames 0..cutoff; gray future and padding have white generation masks."""
    if cutoff not in range(9, 35):
        raise ValueError(f"Unexpected last observed frame {cutoff}")
    observed = [read(frame).resize(SIZE, Image.Resampling.LANCZOS) for frame in range(cutoff + 1)]
    remaining = MODEL_FRAMES - len(observed)
    blank = Image.new("RGB", SIZE, (128, 128, 128))
    known = Image.new("RGB", SIZE, "black")
    unknown = Image.new("RGB", SIZE, "white")
    return observed + [blank] * remaining, [known] * len(observed) + [unknown] * remaining


def run_dir(cutoff):
    """Locate one forecast by its last permitted real frame."""
    return OUTPUT / "forecasts" / f"after_{cutoff:02d}"


def expected_frames(cutoff):
    """Return the archived future frame indices for an anchor or a rolling prediction."""
    return list(range(cutoff + 1, FRAMES)) if cutoff in (9, 17) else [cutoff + 1]


def frame_path(directory, frame):
    """Name a lossless frame or a mask in a time-indexed directory."""
    return directory / f"{frame:03d}.png"


def write_json(path, value):
    """Publish metadata after serialization succeeds."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def conditions_digest(images, masks):
    """Hash the ordered RGB content and conditioning masks supplied to Wan."""
    digest = hashlib.sha256()
    for image, mask in zip(images, masks, strict=True):
        digest.update(image.tobytes())
        digest.update(mask.tobytes())
    return digest.hexdigest()


def forecast_settings():
    """Return the frozen checkpoint and sampling settings that determine a cached forecast."""
    revision_file = WEIGHTS / ".cache/huggingface/download/model_index.json.metadata"
    return {
        "checkpoint": "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
        "revision": revision_file.read_text().splitlines()[0], "width_height": list(SIZE),
        "prompt": PROMPT, "negative_prompt": "", "seed": SEED, "guidance": 5.0,
        "conditioning_scale": 1.0, "scheduler": "UniPCMultistepScheduler", "steps": STEPS,
        "block_zero_based": BLOCK, "step_zero_based": STEPS // 2, "canvas_frames": MODEL_FRAMES,
    }
