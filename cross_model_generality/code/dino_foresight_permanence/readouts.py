"""Fit visible-only DINO readouts and measure held-out forecasts and spatial controls."""

import json
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional

from vjepa1_permanence import probes
from vjepa1_permanence.features import (
    ForecastFeatures,
    exclusive_lock,
    file_digest,
    save_arrays,
    save_json,
    save_tensor_state,
)
from vjepa1_permanence.training import state_digest

from .data import load_cache


STAGE = Path(__file__).resolve().parents[1] / "outputs/dino_foresight_permanence/formal"
DEVICE = torch.device("cuda")
FORECAST_BATCH_SIZE = 2
PROBE_BATCH_SIZE = 32
METADATA_KEYS = ("clip_id", "v", "valid", "frame_numbers")


def cache_identity(cache):
    """Identify ordered sample labels, exact FP32 features and the frame and encoder protocol."""
    metadata = cache["metadata"]
    return {key: metadata[key] for key in ("settings", "clip_id_sha256", "full_sha256", "labels_sha256")}


def restore_probe(state, dimension, expected_digest):
    """Restore a frozen query probe on CUDA and verify its calibrated parameter fingerprint."""
    probe = probes.QueryProbe(dimension).to(DEVICE)
    probe.load_state_dict(state, strict=True)
    if state_digest(probe) != expected_digest:
        raise ValueError("Saved probe differs from its recorded weights or threshold")
    return probe.requires_grad_(False).eval()


def score_visible_teacher(teacher, validation):
    """Evaluate teacher quality on valid visible frames of held-out validation clips."""
    labels = validation["labels"]
    visible = (labels["v"] > 0.8) & labels["valid"]
    if not visible.any():
        raise ValueError("Visible validation frames are required for teacher verification")
    scores = probes.evaluate_probe(teacher, validation["full"], labels, device=DEVICE)
    means = {key: float(np.mean(value[visible], dtype=np.float64)) for key, value in scores.items()}
    return {"validation_visible_count": int(visible.sum()), "validation_visible": means}


def build_teacher():
    """Fit or verify the six-epoch visible-only encoder teacher on the complete training manifest."""
    train = load_cache("train")
    validation = load_cache("val")
    settings = {
        "train": cache_identity(train), "val": cache_identity(validation), "epochs": 6,
        "seed": 0, "batch_size": PROBE_BATCH_SIZE, "readout_sha256": file_digest(probes.__file__),
        "training_source": "true single-frame frozen DINO features", "visibility": "valid and v > 0.8",
    }
    location = STAGE / "teacher.pt"
    with exclusive_lock(STAGE / ".teacher.lock"):
        if location.exists():
            saved = torch.load(location, map_location="cpu", weights_only=True)
            if saved["settings"] != settings:
                raise ValueError(f"Teacher inputs or settings differ at {location}")
            teacher = restore_probe(saved["state"], train["full"].shape[-1], saved["fit"]["state_sha256"])
            save_json(STAGE / "teacher.json", {"settings": settings, "fit": saved["fit"]})
            return teacher
        teacher, fit = probes.fit_probe(train["full"], train["labels"], epochs=6, seed=0,
                                        device=DEVICE, batch_size=PROBE_BATCH_SIZE)
        fit.update(score_visible_teacher(teacher, validation))
        fit["visible_frames"] = fit["visible_tubelets"]
        fit["state_sha256"] = state_digest(teacher)
        save_tensor_state(location, {"settings": settings, "fit": fit, "state": teacher.state_dict()})
        save_json(STAGE / "teacher.json", {"settings": settings, "fit": fit})
    return teacher


@torch.inference_mode()
def predict_last(model, observed):
    """Forecast one future feature grid from exactly four observed frames in evaluation mode."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predicted = model(observed).float()
    if predicted.shape != observed[:, :1].shape:
        raise ValueError(f"Unexpected forecast shape {tuple(predicted.shape)}")
    if not torch.isfinite(predicted).all():
        raise FloatingPointError("Nonfinite DINO forecast features")
    return predicted


@torch.inference_mode()
def write_future(model, cache, directory):
    """Store each predicted FP32 target grid and the native mean SmoothL1 at that frame."""
    features = cache["full"]
    count = len(features)
    shape = (count, 1, *features.shape[2:])
    forecasts = np.lib.format.open_memmap(directory / "future.npy", mode="w+", shape=shape, dtype=np.float32)
    errors = np.empty((count, 1), dtype=np.float32)
    for start in range(0, count, FORECAST_BATCH_SIZE):
        batch = slice(start, min(start + FORECAST_BATCH_SIZE, count))
        observed = probes.read_tensor(features, (batch, slice(0, 4)), DEVICE)
        predicted = predict_last(model, observed)
        target = probes.read_tensor(features, (batch, slice(4, 5)), DEVICE)
        loss = functional.smooth_l1_loss(predicted, target, reduction="none", beta=model.beta).mean((-3, -2, -1))
        if not torch.isfinite(loss).all():
            raise FloatingPointError("Nonfinite DINO native SmoothL1 error")
        errors[batch] = loss.cpu().numpy()
        forecasts[batch] = predicted.cpu().numpy()
    forecasts.flush()
    save_arrays(directory / "losses.npz", smooth_l1_future=errors)
    return forecasts, errors


def read_frozen_future(model, cache, split, model_sha256):
    """Reuse the identical pretrained forecasts across seeds after checking provenance and files."""
    directory = STAGE / "cache" / "frozen_forecasts" / split
    signature = {
        "input": cache_identity(cache), "predictor_sha256": model_sha256,
        "source_sha256": file_digest(__file__), "batch_size": FORECAST_BATCH_SIZE,
        "beta": float(model.beta), "autocast": "bfloat16", "output_dtype": "float32",
    }
    marker = directory / "complete.json"
    with exclusive_lock(directory / ".lock"):
        if marker.exists():
            saved = json.loads(marker.read_text())
            if saved["settings"] != signature:
                raise ValueError(f"Frozen forecast cache has different inputs at {marker}")
            for key, digest in saved["files"].items():
                if file_digest(directory / key) != digest:
                    raise ValueError(f"Frozen forecast file failed validation at {directory / key}")
            future = np.load(directory / "future.npy", mmap_mode="r", allow_pickle=False)
            with np.load(directory / "losses.npz", allow_pickle=False) as archive:
                errors = archive["smooth_l1_future"]
            return future, errors
        future, errors = write_future(model, cache, directory)
        files = {name: file_digest(directory / name) for name in ("future.npy", "losses.npz")}
        save_json(marker, {"settings": signature, "files": files})
        return future, errors


@contextmanager
def forecast_source(model, cache, split, directory, frozen, model_sha256):
    """Yield four true past features concatenated with one forecast and its separate target score."""
    if frozen:
        future, errors = read_frozen_future(model, cache, split, model_sha256)
        yield ForecastFeatures(cache["full"][:, :4], future), errors
    else:
        with tempfile.TemporaryDirectory(prefix=f"forecast-{split}-", dir=directory) as temporary:
            future, errors = write_future(model, cache, Path(temporary))
            yield ForecastFeatures(cache["full"][:, :4], future), errors


def fit_fresh(model, teacher, train, directory, seed, frozen, model_sha256):
    """Fit or verify the independent ten-epoch train-visible probe for one predictor and seed."""
    settings = {
        "cache": cache_identity(train), "teacher_sha256": state_digest(teacher),
        "predictor_sha256": model_sha256, "seed": seed, "epochs": 10, "batch_size": PROBE_BATCH_SIZE,
        "readout_sha256": file_digest(probes.__file__), "source_sha256": file_digest(__file__),
        "training_source": "four observed features followed by one predicted feature",
        "visibility": "valid and v > 0.8",
    }
    location = directory / "probes.pt"
    if location.exists():
        saved = torch.load(location, map_location="cpu", weights_only=True)
        if saved["settings"] != settings:
            raise ValueError(f"Fresh probe inputs or settings differ at {location}")
        fresh = restore_probe(saved["pred"], train["full"].shape[-1], saved["fit"]["state_sha256"])
        return fresh, saved["fit"]
    with forecast_source(model, train, "train", directory, frozen, model_sha256) as (source, _):
        fresh, fit = probes.fit_probe(source, train["labels"], epochs=10, seed=seed, device=DEVICE,
                                      batch_size=PROBE_BATCH_SIZE)
    fit["visible_frames"] = fit["visible_tubelets"]
    fit["state_sha256"] = state_digest(fresh)
    save_tensor_state(location, {"settings": settings, "fit": fit,
                                 "pred": fresh.state_dict(), "enc": teacher.state_dict()})
    return fresh, fit


def evaluate_arm(model, teacher, directory, seed):
    """Refit a visible-only probe and save all five readout scores and the single future error."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.eval()
    frozen = directory.name == f"none_s{seed}"
    model_sha256 = state_digest(model)
    train = load_cache("train")
    fresh, fit = fit_fresh(model, teacher, train, directory, seed, frozen, model_sha256)
    for split, filename in (("val", "tokens.npz"), ("clean_val", "clean_tokens.npz")):
        cache = load_cache(split)
        labels = cache["labels"]
        tokens = {key: labels[key] for key in METADATA_KEYS}
        with forecast_source(model, cache, split, directory, frozen, model_sha256) as (source, errors):
            tokens["smooth_l1_future"] = errors
            for name, probe in (("fresh", fresh), ("teacher", teacher)):
                scores = probes.evaluate_probe(probe, source, labels, device=DEVICE)
                tokens.update({f"{name}_{key}": value for key, value in scores.items()})
        save_arrays(directory / filename, **tokens)
    return fit


def observed_mask_controls(labels):
    """Score chance and the latest valid v>0.8 amodal mask available strictly before the forecast."""
    occupied = labels["y16"]
    dense = labels["y64"]
    available = (labels["v"][:, :4] > 0.8) & labels["valid"][:, :4]
    latest = np.where(available, np.arange(4), -1).max(axis=1)
    count = len(latest)
    copy_hit = np.zeros((count, 1), dtype=np.float32)
    copy_iou = np.zeros_like(copy_hit)
    for clip in np.flatnonzero(latest >= 0):
        source = latest[clip]
        peak = np.argmax(occupied[clip, source])
        copy_hit[clip, 0] = occupied[clip, 4].flat[peak] > 0.25
        union = np.count_nonzero(dense[clip, source] | dense[clip, 4])
        copy_iou[clip, 0] = np.count_nonzero(dense[clip, source] & dense[clip, 4]) / max(union, 1)
    chance = (occupied[:, 4:] > 0.25).mean(axis=(-1, -2), dtype=np.float32)
    return {"copy_hit": copy_hit, "copy_iou": copy_iou, "copy_source_slot": latest,
            "chance_hit": chance}


@torch.inference_mode()
def shuffled_history_scores(model, fresh, cache):
    """Shuffle the first three history slots, keep the last and original query, and score the forecast."""
    features = cache["full"]
    labels = cache["labels"]
    count = len(features)
    alternatives = np.array([[0, 2, 1, 3], [1, 0, 2, 3], [1, 2, 0, 3],
                             [2, 0, 1, 3], [2, 1, 0, 3]])
    permutations = alternatives[np.random.default_rng(0).integers(len(alternatives), size=count)]
    collected = {key: [] for key in ("hit", "iou")}
    for start in range(0, count, FORECAST_BATCH_SIZE):
        batch = slice(start, min(start + FORECAST_BATCH_SIZE, count))
        observed = probes.read_tensor(features, (batch, slice(0, 4)), DEVICE)
        native = probes.read_tensor(labels["y"], batch, DEVICE)
        query = probes.query_vec(observed[:, 0], native[:, 0])
        order = torch.as_tensor(permutations[batch], device=DEVICE)
        shuffled = observed[torch.arange(len(order), device=DEVICE)[:, None], order]
        logits = fresh(predict_last(model, shuffled), query)
        shared = probes.read_tensor(labels["y16"], (batch, slice(4, 5)), DEVICE)
        dense = probes.read_tensor(labels["y64"], (batch, slice(4, 5)), DEVICE)
        scores = probes.spatial_metrics(logits, native[:, 4:5], shared, dense)
        for key in collected:
            collected[key].append(scores[key].cpu().numpy())
    return {**{f"shuffled_history_{key}": np.concatenate(values) for key, values in collected.items()},
            "shuffled_observed_slots": permutations}


def build_controls(model, teacher):
    """Score the fixed forecast and spatial controls on all held-out target clips in manifest order."""
    model.eval()
    cache = load_cache("val")
    labels = cache["labels"]
    probe_path = STAGE / "runs/none_s0/probes.pt"
    saved = torch.load(probe_path, weights_only=True, map_location="cpu")
    if (saved["settings"]["predictor_sha256"] != state_digest(model)
            or saved["settings"]["teacher_sha256"] != state_digest(teacher)):
        raise ValueError("Controls require the frozen predictor and teacher used in none_s0")
    fresh = restore_probe(saved["pred"], cache["full"].shape[-1], saved["fit"]["state_sha256"])
    tokens = {key: labels[key] for key in METADATA_KEYS}
    tokens.update(observed_mask_controls(labels))
    encoder = probes.evaluate_probe(teacher, cache["full"], labels, device=DEVICE)
    for key in ("hit", "iou"):
        tokens[f"encoder_{key}"] = encoder[key][:, 4:5]
    tokens.update(shuffled_history_scores(model, fresh, cache))
    destination = STAGE / "controls"
    save_arrays(destination / "tokens.npz", **tokens)
    save_json(destination / "settings.json", {
        "val": cache_identity(cache), "probe_file_sha256": file_digest(probe_path),
        "encoder": "teacher applied to the true target frame from the frozen framewise encoder",
        "copy": "use latest observed slot with valid amodal mask and visibility > 0.8; otherwise zero",
        "chance": "fraction of shared-grid cells with target occupancy > 0.25",
        "shuffled_history": "seed 0 uniform nonidentity order of first three observations per clip; "
                            "retain latest observation, original first-frame query and none_s0 fresh probe",
        "tokens_sha256": file_digest(destination / "tokens.npz"),
    })
