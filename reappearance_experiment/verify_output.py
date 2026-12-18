"""Check the saved event artifacts, forecast boundaries, masks and time axes."""
import json
import sys
from importlib.metadata import version
from pathlib import Path

import imageio_ffmpeg
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from event import (
    FPS, FRAMES, MODEL_FRAMES, OUTPUT, SIZE, expected_frames, frame_path,
    conditions_digest, forecast_settings, make_conditions, rgb, run_dir, truth_mask, write_json,
)


def require(condition, message):
    """Stop verification at the first failed contract."""
    if not condition:
        raise ValueError(message)


def check_conditioning(cutoff):
    """Validate prefix reads and future masks, then return the digest of the checked inputs."""
    reads = []

    def guarded_rgb(frame):
        """Reject access to any source frame newer than the permitted prefix."""
        require(frame <= cutoff, f"Leakage at cutoff {cutoff}, frame {frame}")
        reads.append(frame)
        return rgb(frame)

    images, masks = make_conditions(cutoff, guarded_rgb)
    require(reads == list(range(cutoff + 1)), "Missing or duplicated real context")
    require(len(images) == len(masks) == MODEL_FRAMES, "Incorrect conditioning duration")
    for index, mask in enumerate(masks):
        require(np.all(np.asarray(mask) == (255 if index > cutoff else 0)), "Incorrect conditioning mask")
        if index > cutoff:
            require(np.all(np.asarray(images[index]) == 128), "Withheld input contains source pixels")
    return conditions_digest(images, masks)


def check_forecast(cutoff):
    """Validate the complete native forecast, solver metadata and archived future indices."""
    folder = run_dir(cutoff)
    record = json.loads((folder / "run.json").read_text())
    require(all(record.get(k) == v for k, v in forecast_settings().items()), "Different sampling settings")
    require(record["input_sha256"] == check_conditioning(cutoff), "Input digest mismatch")
    indices = expected_frames(cutoff)
    require(record["observed_frames"] == list(range(cutoff + 1)), "Recorded input boundaries differ")
    require(record["archived_frames"] == indices, "Incorrect forecast indices")
    require(sorted(int(path.stem) for path in folder.glob("*.png")) == indices, "Missing/extra forecast PNG")
    for index in indices:
        with Image.open(frame_path(folder, index)) as image:
            require(image.size == SIZE and image.mode == "RGB", "Invalid raw forecast")
            image.verify()
    tensors = load_file(str(folder / "features.safetensors"))
    shape_by_key = {"final_latent": [1, 16, 10, 36, 48], "dit_tokens": [10, 18, 24, 1536]}
    for name, expected in shape_by_key.items():
        tensor = tensors[name]
        require(list(tensor.shape) == record["shapes"][name] == expected, f"Wrong {name} axes")
        require(torch.isfinite(tensor).all().item() and tensor.amin() < tensor.amax(), f"Invalid {name} values")


def check_masks(folder, indices):
    """Verify the shape and binary encoding of the original tracker outputs."""
    active = []
    for frame in indices:
        with Image.open(frame_path(folder, frame)) as image:
            require(image.size == SIZE, "Misaligned mask")
            pixels = np.asarray(image)
            require(np.logical_or(pixels == 0, pixels == 255).all(), "Nonbinary tracker mask")
            if pixels.any():
                active.append(frame)
    return active


def check_movie(path, count):
    """Decode the full-scene 2-by-2 movie and verify its dimensions, frame rate and length."""
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        header = next(reader)
        require(tuple(header["size"]) == (2 * SIZE[0], 2 * SIZE[1]), "Wrong movie layout")
        require(abs(header["fps"] - FPS) < 0.01, "Wrong movie frame rate")
        actual = sum(1 for _ in reader)
    finally:
        reader.close()
    require(count == actual, f"{path.name} has {actual} frames, expected {count}")
    return actual


def main():
    """Run the technical precheck and preserve the evidence for the user's final review."""
    require(Path(sys.prefix).name == "occluded_wm", "Use the project Conda environment occluded_wm")
    torch.set_num_threads(3)
    for cutoff in range(9, 35):
        check_forecast(cutoff)
    for cutoff in (9, 17):
        checks = json.loads((run_dir(cutoff) / "withheld_future_check.json").read_text())
        require(len(checks) == 5 and all(checks.values()), "Failed withheld-future replay")
    counts = {"synchronized.mp4": check_movie(OUTPUT / "synchronized.mp4", FRAMES)}
    with Image.open(OUTPUT / "reappearance_controls.png") as image:
        require(image.mode == "RGB" and image.size == (1020, 1020), "Wrong crop sheet layout")
        image.verify()
    control = json.loads((OUTPUT / "vae_control/control.json").read_text())
    require(len(control["visibility_native"]) == FRAMES, "Incomplete GT control")
    for frame in range(FRAMES):
        with Image.open(frame_path(OUTPUT / "vae_control", frame)) as image:
            require(image.size == SIZE, "Invalid VAE reconstruction")
            image.verify()
    require(int(truth_mask(18).sum()) == 14 and int(truth_mask(24).sum()) == 426, "Unexpected GT target")
    sam_folder = OUTPUT / "sam_masks"
    readout = json.loads((sam_folder / "readout.json").read_text())
    require(readout["query_frame"] == 0 and readout["object_index"] == 19, "Wrong query")
    require(readout["input"] == "visible GT mask, once" and readout["propagation"] == "forward", "Wrong tracking direction")
    for frame, branch in ((10, "b_after_09"), (18, "a_after_17")):
        same = frame_path(sam_folder / "rolling", frame).read_bytes() == frame_path(sam_folder / branch, frame).read_bytes()
        require(same, "Mismatch at shared forecast and readout")
    active = {}
    for name in ("real", "a_after_17", "b_after_09", "rolling"):
        indices = range(10, FRAMES) if name == "rolling" else range(FRAMES)
        active[name] = check_masks(OUTPUT / "sam_masks" / name, indices)
    summary = {
        "environment": sys.prefix, "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("torch", "diffusers", "transformers", "imageio-ffmpeg")},
        "technical_precheck": "passed", "forecasts": 26, "rolling_prediction_frames": list(range(10, FRAMES)),
        "open_loop_anchors": [9, 17], "independent_blocked_future_replays": [9, 17],
        "fps": FPS, "decoded_video_frames": counts, "nonempty_sam_mask_frames": active,
        "note": "Nonempty only indicates a tracker output. It does not verify the identity of that object.",
    }
    write_json(OUTPUT / "verification.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
