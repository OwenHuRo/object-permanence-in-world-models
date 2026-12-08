"""Store frozen representations and labels with clip identity and checkpoint provenance."""

import fcntl
import hashlib
import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader, Subset

from .probes import read_tensor


LABEL_SPECS = {
    "y": ((8, 14, 14), np.float32),
    "y16": ((8, 16, 16), np.float32),
    "y64": ((8, 64, 64), np.bool_),
    "v": ((8,), np.float32),
    "valid": ((8,), np.bool_),
    "clip_id": ((), "<U128"),
}
CACHE_PROTOCOL = "vjepa1-16f-native14-online-encoder-bf16-v1"


def file_digest(path):
    """Return the file's SHA-256 without loading large files into memory."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def json_digest(value):
    """Hash a canonical UTF-8 JSON representation of settings and fingerprints."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


@contextmanager
def exclusive_lock(path):
    """Serialize cooperating writers with a Linux lock released even on process exit."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


@contextmanager
def atomic_writer(path):
    """Publish a binary file by replacing its destination after successful serialization."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def save_json(path, data):
    """Atomically serialize metadata while rejecting non-finite scientific values."""
    with atomic_writer(path) as stream:
        stream.write(json.dumps(data, indent=2, allow_nan=False).encode())


def save_tensor_state(path, state):
    """Atomically publish PyTorch model, optimizer or probe state."""
    with atomic_writer(path) as stream:
        torch.save(state, stream)


def save_arrays(path, **arrays):
    """Atomically publish plain NumPy arrays readable with allow_pickle disabled."""
    if any(np.asarray(value).dtype.hasobject for value in arrays.values()):
        raise TypeError("Object arrays cannot be included in experiment archives")
    with atomic_writer(path) as stream:
        np.savez(stream, **arrays)


def import_dataset(stage):
    """Load the original-split clip reader located beside the experiment's analysis tables."""
    analysis = (Path(stage).parent / "analysis").resolve()
    sys.path.insert(0, str(analysis))
    try:
        from kubric_data import ClipDataset
        return ClipDataset
    finally:
        sys.path.pop(0)


def cache_settings(stage, split, model):
    """Bind the frozen cache to its manifest, preprocessing and original pretrained checkpoint."""
    return {
        "protocol": CACHE_PROTOCOL, "split": split,
        "manifest_sha256": file_digest(stage / f"{split}.csv"),
        "reader_sha256": file_digest(stage.parent / "analysis" / "kubric_data.py"),
        "encoder_wrapper_sha256": file_digest(Path(__file__).with_name("model.py")),
        "checkpoint_sha256": model.checkpoint_sha256, "source_commit": model.source_commit,
    }


def create_cache_maps(directory, count, resume):
    """Open bounded on-disk arrays for frozen features and all evaluation labels."""
    specifications = {"full": ((8, 14, 14, 1024), np.float16),
                      "context": ((4, 14, 14, 1024), np.float16), **LABEL_SPECS}
    maps = {}
    for key, (shape, dtype) in specifications.items():
        path = directory / f"{key}.npy"
        if resume:
            array = np.lib.format.open_memmap(path, mode="r+")
            if array.shape != (count, *shape) or array.dtype != np.dtype(dtype):
                raise ValueError(f"Invalid partial feature cache at {path}")
        else:
            array = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=(count, *shape))
        maps[key] = array
    return maps


@torch.no_grad()
def cache_split(model, stage, split, *, batch_size, device):
    """Encode true past and independent full clips, resuming a verified prefix after interruption."""
    directory = stage / "cache" / split
    settings = cache_settings(stage, split, model)
    completion = directory / "metadata.json"
    progress = directory / "progress.json"
    with exclusive_lock(directory / ".lock"):
        if completion.exists():
            stored = json.loads(completion.read_text())
            if stored["settings"] != settings:
                raise ValueError(f"Existing {split} cache belongs to different inputs: {completion}")
            load_cache(stage, split, require_targets=False)
            return
        dataset = import_dataset(stage)(stage / f"{split}.csv")
        if not len(dataset):
            raise ValueError(f"Empty {split} clip manifest")
        state = json.loads(progress.read_text()) if progress.exists() else {"done": 0, "settings": settings}
        if state["settings"] != settings:
            raise ValueError(f"Partial cache belongs to different inputs: {progress}")
        offset = state["done"]
        arrays = create_cache_maps(directory, len(dataset), resume=progress.exists())
        remaining = Subset(dataset, range(offset, len(dataset)))
        loader = DataLoader(remaining, batch_size=batch_size, shuffle=False, num_workers=0)
        for batch in loader:
            count = len(batch["rgb"])
            selection = slice(offset, offset + count)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
                context = model.encode_context(batch["rgb"][:, :8])
                complete_video = model.encode_full(batch["rgb"])
            arrays["context"][selection] = context.detach().half().cpu().numpy()
            arrays["full"][selection] = complete_video.detach().half().cpu().numpy()
            for key in LABEL_SPECS:
                values = np.asarray(batch[key])
                if key == "clip_id" and max(map(len, values)) > 128:
                    raise ValueError("A clip ID exceeds the cache's lossless Unicode width")
                arrays[key][selection] = values
            offset += count
            if offset % 32 < count or offset == len(dataset):
                for array in arrays.values():
                    array.flush()
                save_json(progress, {"settings": settings, "done": offset})
                print(f"Encoder cache {split}: {offset}/{len(dataset)}", flush=True)
        labels = {key: arrays[key] for key in LABEL_SPECS}
        if len(np.unique(labels["clip_id"])) != len(dataset):
            raise ValueError(f"Duplicate sample identity in {split} manifest")
        save_arrays(directory / "labels.npz", **labels)
        identity = json_digest(labels["clip_id"].tolist())
        save_json(completion, {"settings": settings, "count": len(dataset), "clip_id_sha256": identity})
        for key in LABEL_SPECS:
            (directory / f"{key}.npy").unlink()
        progress.unlink(missing_ok=True)


def load_cache(stage, split, *, require_targets=None):
    """Load verified frozen memory maps and clip labels for a single manifest."""
    stage = Path(stage)
    directory = stage / "cache" / split
    metadata = json.loads((directory / "metadata.json").read_text())
    settings = metadata["settings"]
    if (settings["manifest_sha256"] != file_digest(stage / f"{split}.csv") or
        settings["reader_sha256"] != file_digest(stage.parent / "analysis" / "kubric_data.py") or
        settings["protocol"] != CACHE_PROTOCOL):
        raise ValueError(f"Cache no longer matches its manifest or label reader: {directory}")
    with np.load(directory / "labels.npz", allow_pickle=False) as saved:
        labels = dict(saved)
    if json_digest(labels["clip_id"].tolist()) != metadata["clip_id_sha256"]:
        raise ValueError(f"Clip ID order changed in {directory}")
    full = np.load(directory / "full.npy", mmap_mode="r")
    context = np.load(directory / "context.npy", mmap_mode="r")
    count = metadata["count"]
    if full.shape != (count, 8, 14, 14, 1024) or context.shape != (count, 4, 14, 14, 1024):
        raise ValueError(f"Unexpected encoder feature shapes in {directory}")
    for key, (shape, dtype) in LABEL_SPECS.items():
        if labels[key].shape != (count, *shape) or labels[key].dtype != np.dtype(dtype):
            raise ValueError(f"Unexpected label shape or dtype for {key} in {directory}")
    result = {"full": full, "context": context, "labels": labels, "metadata": metadata,
              "formal_target_required": stage.name == "formal"}
    if require_targets or (require_targets is None and result["formal_target_required"]):
        from .targets import open_targets
        result["target_fp32"], result["target_metadata"] = open_targets(directory, metadata)
    return result


def prediction_target(cache, indices, device):
    """Read the formal FP32 target directly, or reproduce the technical pilot's rounded-feature target."""
    if "target_fp32" in cache:
        return read_tensor(cache["target_fp32"], indices, device)
    if cache.get("formal_target_required"):
        raise ValueError("Formal L1 computation requires the completed independent FP32 target cache")
    full = read_tensor(cache["full"], (indices, slice(4, None)), device).float()
    return functional.layer_norm(full, (full.shape[-1],))


class ForecastFeatures:
    """Present cached observed features and forecast futures as one eight-tubelet source."""

    def __init__(self, context, future):
        """Bind two model feature sources with matching sample and patch order."""
        self.context = context
        self.future = future
        self.shape = (len(context), context.shape[1] + future.shape[1], *context.shape[2:])

    def __getitem__(self, indices):
        """Read clip slices or batch indices without copying the full cached dataset."""
        return np.concatenate((self.context[indices], self.future[indices]), axis=-4)


@torch.no_grad()
def forecast_cache(model, cache, directory, *, batch_size, device):
    """Cache forecast features in temporary disk storage and record latent L1 for every future tubelet."""
    inputs = cache["context"]
    forecasts = np.lib.format.open_memmap(directory / "future.npy", mode="w+", shape=inputs.shape, dtype=np.float16)
    losses = np.empty(inputs.shape[:2], dtype=np.float32)
    model.predictor.eval()
    for start in range(0, len(inputs), batch_size):
        selection = slice(start, start + batch_size)
        context = read_tensor(inputs, selection, device).float()
        with torch.autocast(torch.device(device).type, dtype=torch.bfloat16, enabled=torch.device(device).type == "cuda"):
            predicted = model.forecast(context)
        target = prediction_target(cache, selection, device)
        scores = (predicted.float() - target).abs().mean((-3, -2, -1))
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite latent prediction error")
        losses[selection] = scores.cpu().numpy()
        forecasts[selection] = predicted.half().cpu().numpy()
    forecasts.flush()
    return ForecastFeatures(inputs, forecasts), losses
