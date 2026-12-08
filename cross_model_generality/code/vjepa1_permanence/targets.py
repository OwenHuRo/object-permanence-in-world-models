"""Generate the formal latent L1 target in full FP32 from sixteen original RGB frames."""

import json
import os
from contextlib import contextmanager

import numpy as np
import torch
from torch.nn import functional
from torch.utils.data import DataLoader, Subset

from .features import cache_settings, exclusive_lock, file_digest, import_dataset, load_cache, save_json


TARGET_PROTOCOL = "fp32-online-full16-future4-layernorm-ieee-v1"


@contextmanager
def full_precision(device):
    """Use FP32 matmul and cuDNN without TF32 or autocast, then restore process settings."""
    matmul = torch.backends.cuda.matmul.allow_tf32
    convolution = torch.backends.cudnn.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(torch.device(device).type, enabled=False):
            yield
    finally:
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = convolution


def target_settings(frozen):
    """Bind the full-precision target to its data order, encoder, preprocessing, and precision code."""
    return {"protocol": TARGET_PROTOCOL, "source_sha256": file_digest(__file__),
            "encoder_cache": frozen["settings"], "clip_id_sha256": frozen["clip_id_sha256"],
            "count": frozen["count"], "dtype": "float32", "autocast": False,
            "matmul_tf32": False, "cudnn_tf32": False, "layer_norm_epsilon": 1e-5}


def open_targets(directory, frozen):
    """Require the matching completed FP32 target cache and verify its array contents."""
    path = directory / "target_fp32.npy"
    metadata = json.loads((directory / "target_fp32.json").read_text())
    if metadata["settings"] != target_settings(frozen):
        raise ValueError(f"Full-precision target provenance mismatch at {directory}")
    targets = np.load(path, mmap_mode="r", allow_pickle=False)
    if targets.shape != (frozen["count"], 4, 14, 14, 1024) or targets.dtype != np.float32:
        raise ValueError(f"Wrong format for full-precision targets at {path}")
    if file_digest(path) != metadata["array_sha256"]:
        raise ValueError(f"Full-precision target digest mismatch at {path}")
    return targets, metadata


@torch.inference_mode()
def cache_targets(model, stage, split, *, batch_size, device):
    """Extract full-clip FP32 future targets, checkpointing verified clip-order prefixes atomically."""
    if stage.name != "formal":
        raise ValueError("The full-precision target cache belongs to the formal stage")
    directory = stage / "cache" / split
    with exclusive_lock(directory / ".target_lock"):
        cache = load_cache(stage, split, require_targets=False)
        frozen = cache["metadata"]
        if frozen["settings"] != cache_settings(stage, split, model):
            raise ValueError(f"Unexpected encoder checkpoint, source or manifest for {split}")
        if (directory / "target_fp32.json").exists():
            open_targets(directory, frozen)
            return
        if any(p.dtype != torch.float32 for p in model.encoder.parameters() if p.is_floating_point()):
            raise TypeError("Every floating-point target encoder parameter must be FP32")
        model.encoder.requires_grad_(False).eval()
        settings = target_settings(frozen)
        count = frozen["count"]
        progress = directory / "target_progress.json"
        partial = directory / "target_fp32.partial.npy"
        destination = directory / "target_fp32.npy"
        state = json.loads(progress.read_text()) if progress.exists() else {"settings": settings, "done": 0}
        if state["settings"] != settings:
            raise ValueError(f"Partial FP32 targets have different inputs at {directory}")
        offset = state["done"]
        if offset == count and destination.exists() and not partial.exists():
            destination.replace(partial)
        shape = (count, 4, 14, 14, 1024)
        array = np.lib.format.open_memmap(partial, mode="r+" if offset else "w+", shape=shape, dtype=np.float32)
        if array.dtype != np.float32 or array.shape != shape or not 0 <= offset <= count:
            raise ValueError(f"Invalid partial FP32 target cache at {partial}")
        data = import_dataset(stage)(stage / f"{split}.csv")
        if len(data) != count:
            raise ValueError(f"Clip count changed for {split}")
        loader = DataLoader(Subset(data, range(offset, count)), batch_size=batch_size, shuffle=False, num_workers=0)
        with full_precision(device):
            for batch in loader:
                end = offset + len(batch["rgb"])
                if not np.array_equal(cache["labels"]["clip_id"][offset:end], batch["clip_id"]):
                    raise ValueError(f"Clip ID order differs at {split} index {offset}")
                full = model.encode_full(batch["rgb"])
                if full.dtype != torch.float32:
                    raise TypeError("The independent full-clip encoder emitted reduced-precision features")
                future = functional.layer_norm(full[:, 4:], (full.shape[-1],))
                if not torch.isfinite(future).all():
                    raise FloatingPointError(f"Nonfinite FP32 target in {split} after clip {offset}")
                array[offset:end] = future.cpu().numpy()
                offset = end
                if offset % 32 < len(batch["rgb"]) or offset == count:
                    array.flush()
                    save_json(progress, {"settings": settings, "done": offset})
                    print(f"FP32 targets {split}: {offset}/{count}", flush=True)
        array.flush()
        del array
        with partial.open("rb") as stream:
            os.fsync(stream.fileno())
        digest = file_digest(partial)
        partial.replace(destination)
        save_json(directory / "target_fp32.json", {"settings": settings, "array_sha256": digest})
        progress.unlink(missing_ok=True)
