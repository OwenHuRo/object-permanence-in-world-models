"""Run the paired V-JEPA predictor experiment on prepared Kubric clip manifests."""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import torch

from .features import (
    cache_settings, cache_split, exclusive_lock, file_digest, forecast_cache, json_digest, load_cache, prediction_target,
    save_arrays, save_json, save_tensor_state,
)
from .probes import QueryProbe, evaluate_probe, fit_probe, query_vec, read_tensor, segmentation_loss
from .targets import cache_targets


PUBLISHED_PILOT_SOURCE = {
    "training.py": "efd91e5c131cddc9ead02dde4bead12e20973307a2a538ec3e33cecc56e156c5",
    "features.py": "f1a63d0b3036cd5e96355c3a38bb979cad38eb8dc625a99a7e83d87d92447fc9",
    "probes.py": "63307a5872a096d479f901988fdb14972e4118abe5796624df9ab3101db25025",
    "model.py": "e82e46359313f2378383a186d8b53ba15b27ed5e903182510fd9e36231002809",
}


def epoch_orders(count, epochs, seed):
    """Draw a complete reproducible permutation per epoch, preserving the recorded dropped tail."""
    generator = torch.Generator().manual_seed(seed)
    return np.stack([torch.randperm(count, generator=generator).numpy() for _ in range(epochs)])


def partial_objective(latent, permanence, selected, pair_count):
    """Return one physical microbatch's share of the effective batch of four logical two-clip pairs."""
    objective = latent.sum() / (8 * latent.shape[1])
    if permanence is not None:
        objective = objective + (permanence * selected).sum() / (4 * max(1, pair_count))
    return objective


def state_digest(module):
    """Fingerprint all named parameters and buffers of a fitted or initialized module."""
    digest = hashlib.sha256()
    for key, tensor in module.state_dict().items():
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def new_model():
    """Build the strict, frozen-encoder wrapper from the pinned official checkpoint."""
    from .model import VJEPA1
    return VJEPA1(device="cuda")


def available_splits(stage):
    """Return the two required splits and the optional continuously visible evaluation split."""
    splits = ["train", "val"]
    if (stage / "clean_val.csv").exists():
        splits.append("clean_val")
    return splits


def make_teacher(stage, epochs, device):
    """Fit the one visible-only encoder teacher and bind it to the shared training cache."""
    train = load_cache(stage, "train")
    settings = teacher_settings(train, epochs)
    location = stage / "teacher.pt"
    with exclusive_lock(stage / ".teacher.lock"):
        if location.exists():
            saved = torch.load(location, map_location="cpu", weights_only=True)
            if saved["settings"] != settings:
                raise ValueError(f"Teacher belongs to different features or settings: {location}")
            return
        teacher, metadata = fit_probe(train["full"], train["labels"], epochs=epochs, seed=0, device=device)
        validation = load_cache(stage, "val")
        metrics = evaluate_probe(teacher, validation["full"], validation["labels"], device=device)
        visible = (validation["labels"]["v"] > 0.8) & validation["labels"]["valid"]
        metadata["validation_visible_count"] = int(visible.sum())
        metadata["validation_visible"] = {key: selected_mean(value, visible) for key, value in metrics.items()}
        metadata["state_sha256"] = state_digest(teacher)
        save_json(stage / "teacher.json", {"settings": settings, "fit": metadata})
        save_tensor_state(location, {"settings": settings, "fit": metadata, "state": teacher.state_dict()})


def teacher_settings(train_cache, epochs):
    """Identify shared training features, visible-probe implementation and optimization schedule."""
    return {"cache": train_cache["metadata"], "epochs": epochs, "seed": 0, "batch_size": 32,
            "readout_sha256": file_digest(Path(__file__).with_name("probes.py"))}


def load_teacher(stage, train_cache, epochs, device):
    """Load and freeze the shared encoder probe after verifying its training provenance."""
    saved = torch.load(stage / "teacher.pt", map_location="cpu", weights_only=True)
    if saved["settings"] != teacher_settings(train_cache, epochs):
        raise ValueError("Teacher has different training samples, features or epochs")
    teacher = QueryProbe(train_cache["full"].shape[-1]).to(device)
    teacher.load_state_dict(saved["state"], strict=True)
    teacher.requires_grad_(False).eval()
    if state_digest(teacher) != saved["fit"]["state_sha256"]:
        raise ValueError("Encoder probe integrity check failed")
    return teacher


def selected_future(labels, indices, mode):
    """Select hidden or all valid future tubelets within a logical pair of train clips."""
    valid = labels["valid"][indices, 4:]
    if mode == "perm":
        return valid & (labels["v"][indices, 4:] < 0.2)
    return valid


def microbatch_loss(model, teacher, train, indices, selected, pair_count, mode, device):
    """Forecast exclusively from past tokens and evaluate losses against independent supervision."""
    context = read_tensor(train["context"], indices, device).float()
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        predicted = model.forecast(context)
    predicted = predicted.float()
    target = prediction_target(train, indices, device)
    latent = (predicted - target).abs().mean((-3, -2, -1))
    if mode == "vanilla":
        return partial_objective(latent, None, None, 0)
    native = read_tensor(train["labels"]["y"], indices, device)
    query = query_vec(context[:, 0], native[:, 0])
    scores = teacher.raw_logits(predicted, query)
    location = segmentation_loss(scores, native[:, 4:], torch.tensor(50., device=device))
    selection = torch.as_tensor(selected, device=device)
    return partial_objective(latent, location, selection, pair_count)


def optimizer_step(model, teacher, train, indices, mode, microbatch, device, optimizer, schedule):
    """Accumulate four equally weighted logical pairs and make one clipped AdamW update."""
    optimizer.zero_grad(set_to_none=True)
    accumulated = torch.zeros((), device=device)
    for start in range(0, 8, 2):
        pair = indices[start:start + 2]
        selected = selected_future(train["labels"], pair, mode)
        count = int(selected.sum())
        for offset in range(0, 2, microbatch):
            part = slice(offset, offset + microbatch)
            loss = microbatch_loss(model, teacher, train, pair[part], selected[part], count, mode, device)
            loss.backward()
            accumulated += loss.detach()
    if not torch.isfinite(accumulated):
        raise FloatingPointError("Nonfinite effective-batch training loss")
    torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    schedule.step()
    return float(accumulated)


def train_predictor(model, teacher, train, directory, settings, orders, device):
    """Train the predictor with epoch-boundary resumption or restore its completed paired run."""
    checkpoint = directory / "predictor.pt"
    if checkpoint.exists():
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if payload["settings_digest"] != json_digest(settings):
            raise ValueError(f"Predictor checkpoint settings mismatch at {checkpoint}")
        model.predictor.load_state_dict(payload["state"])
        return payload["training"]
    if settings["mode"] == "none":
        return {"steps": 0, "epoch_losses": [], "predictor_sha256": settings["initial_predictor_sha256"]}
    steps_per_epoch = orders.shape[1] // 8
    if steps_per_epoch == 0:
        raise ValueError("A training stage requires at least eight clips")
    torch.manual_seed(settings["seed"])
    parameters = [parameter for parameter in model.predictor.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-5, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-5, total_steps=len(orders) * steps_per_epoch,
                                                    pct_start=0.1)
    progress = directory / "training_progress.pt"
    epoch_losses = []
    if progress.exists():
        state = torch.load(progress, map_location="cpu", weights_only=True)
        if state["settings_digest"] != json_digest(settings):
            raise ValueError("Unfinished run has incompatible settings")
        model.predictor.load_state_dict(state["predictor"])
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        epoch_losses = state["epoch_losses"]
        del state
    model.predictor.train()
    for epoch in range(len(epoch_losses), len(orders)):
        step_losses = []
        used = orders[epoch, :steps_per_epoch * 8].reshape(-1, 8)
        for step, indices in enumerate(used, start=1):
            loss = optimizer_step(model, teacher, train, indices, settings["mode"], settings["microbatch"],
                                  device, optimizer, schedule)
            step_losses.append(loss)
            if step % 25 == 0 or step == steps_per_epoch:
                print(f'{settings["mode"]} seed {settings["seed"]}, epoch {epoch + 1}, '
                      f'step {step}/{steps_per_epoch}, loss {loss:.4f}', flush=True)
        epoch_losses.append(float(np.mean(step_losses)))
        save_tensor_state(progress, {"settings_digest": json_digest(settings), "predictor": model.predictor.state_dict(),
                                     "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                                     "rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state(device)
                                     if device.type == "cuda" else None, "epoch_losses": epoch_losses})
    model.predictor.eval()
    training = {"steps": len(orders) * steps_per_epoch, "epoch_losses": epoch_losses,
                "predictor_sha256": state_digest(model.predictor)}
    save_tensor_state(checkpoint, {"settings_digest": json_digest(settings),
                                   "state": model.predictor.state_dict(), "training": training})
    progress.unlink(missing_ok=True)
    return training


def selected_mean(values, selection):
    """Represent an unsupported group by null and otherwise return its arithmetic mean."""
    return float(values[selection].mean(dtype=np.float64)) if selection.any() else None


def report_tokens(tokens):
    """Summarize hits, dense IoU and feature errors on the future half of each validation clip."""
    visibility = tokens["v"][:, 4:]
    valid = tokens["valid"][:, 4:]
    selections = {"all": np.ones_like(valid), "visible": valid & (visibility > 0.8),
                  "hidden": valid & (visibility < 0.2), "strict": valid & (visibility < 0.05)}
    summary = {}
    for group, selection in selections.items():
        row = {"count": int(selection.sum()), "l1": selected_mean(tokens["l1_future"], selection)}
        for probe in ("fresh", "teacher"):
            for metric in ("hit", "hit_native", "iou"):
                name = f"{probe}_{metric}"
                row[name] = selected_mean(tokens[name][:, 4:], selection)
        summary[group] = row
    return summary


def evaluate_split(model, teacher, fresh, cache, directory, split, microbatch, device):
    """Publish per-clip future L1 and both complete eight-tubelet readouts in manifest order."""
    labels = cache["labels"]
    tokens = {key: labels[key] for key in ("v", "valid", "clip_id")}
    with tempfile.TemporaryDirectory(prefix="forecast-", dir=directory) as temporary:
        source, tokens["l1_future"] = forecast_cache(model, cache, Path(temporary), device=device,
                                                      batch_size=microbatch)
        for name, probe in (("fresh", fresh), ("teacher", teacher)):
            metrics = evaluate_probe(probe, source, labels, device=device)
            tokens.update({f"{name}_{key}": values for key, values in metrics.items()})
    filename = "tokens.npz" if split == "val" else "clean_tokens.npz"
    save_arrays(directory / filename, **tokens)
    return report_tokens(tokens)


def readout_after_training(model, teacher, train, directory, settings, device):
    """Refit the train-visible forecast probe from its paired seed or load its verified checkpoint."""
    location = directory / "probes.pt"
    if location.exists():
        saved = torch.load(location, map_location="cpu", weights_only=True)
        if saved["settings_digest"] != json_digest(settings):
            raise ValueError("Fresh probe settings mismatch")
        fresh = QueryProbe(train["full"].shape[-1]).to(device)
        fresh.load_state_dict(saved["pred"])
        return fresh.requires_grad_(False).eval(), saved["fit"]
    with tempfile.TemporaryDirectory(prefix="train-forecast-", dir=directory) as temporary:
        source, _ = forecast_cache(model, train, Path(temporary), batch_size=settings["microbatch"], device=device)
        fresh, fit = fit_probe(source, train["labels"], epochs=settings["probe_epochs"],
                               seed=settings["seed"], device=device)
    fit["state_sha256"] = state_digest(fresh)
    save_tensor_state(location, {"settings_digest": json_digest(settings), "pred": fresh.state_dict(),
                                 "enc": teacher.state_dict(), "fit": fit})
    return fresh, fit


def run_arm(stage, mode, seed, microbatch, epochs, teacher_epochs, probe_epochs, device):
    """Run a paired predictor arm, independent forecast probe and both validation reports."""
    directory = stage / "runs" / f"{mode}_s{seed}"
    with exclusive_lock(directory / ".lock"):
        train = load_cache(stage, "train")
        model = new_model()
        model.encoder.requires_grad_(False).eval().to("cpu")
        model.predictor.train(mode != "none")
        teacher = load_teacher(stage, train, teacher_epochs, device)
        orders = epoch_orders(len(train["labels"]["v"]), epochs, seed)
        splits = available_splits(stage)
        caches = {split: train if split == "train" else load_cache(stage, split) for split in splits}
        metadata = {split: cache["metadata"] for split, cache in caches.items()}
        for split, record in metadata.items():
            if record["settings"] != cache_settings(stage, split, model):
                raise ValueError(f"Official checkpoint or data mismatch in cached {split} features")
        settings = {
            "mode": mode, "seed": seed, "epochs": epochs, "teacher_epochs": teacher_epochs, "probe_epochs": probe_epochs,
            "microbatch": microbatch, "logical_pair": 2, "effective_batch": 8, "drop_last": True,
            "lr": 3e-5, "weight_decay": 0.04, "onecycle_pct_start": 0.1, "clip_grad_norm": 1.,
            "location_lambda": 1. if mode in ("perm", "perm_all") else 0., "location_positive_weight": 50.,
            "indices_sha256": hashlib.sha256(orders.astype("<i8").tobytes()).hexdigest(),
            "cache": metadata, "teacher_sha256": state_digest(teacher), "initial_predictor_sha256": state_digest(model.predictor),
            "source_sha256": {name: file_digest(Path(__file__).with_name(name)) for name in
                              ("training.py", "features.py", "probes.py", "model.py", "targets.py")},
        }
        if stage.name == "formal":
            settings["target_caches"] = {split: cache["target_metadata"] for split, cache in caches.items()}
        completion = directory / "results.json"
        if completion.exists():
            previous = json.loads(completion.read_text())
            expected = settings.copy()
            if stage.name == "pilot" and previous["settings"]["source_sha256"] == PUBLISHED_PILOT_SOURCE:
                expected["source_sha256"] = PUBLISHED_PILOT_SOURCE
                print("Verifying published technical pilot with BF16 encoder-derived L1 targets.", flush=True)
            if previous["settings"] != expected:
                raise ValueError(f"Completed run has incompatible settings: {completion}")
            for name, digest in previous["artifacts"].items():
                if file_digest(directory / name) != digest:
                    raise ValueError(f"Run output integrity check failed: {directory / name}")
            return
        save_json(directory / "settings.json", settings)
        save_arrays(directory / "orders.npz", indices=orders, clip_id=train["labels"]["clip_id"])
        training = train_predictor(model, teacher, train, directory, settings, orders, device)
        if state_digest(teacher) != settings["teacher_sha256"]:
            raise RuntimeError("Frozen teacher changed during predictor training")
        fresh, fit = readout_after_training(model, teacher, train, directory, settings, device)
        summaries = {}
        for split in splits[1:]:
            summaries[split] = evaluate_split(model, teacher, fresh, caches[split], directory, split, microbatch, device)
        files = ["orders.npz", "probes.pt", "tokens.npz"]
        if mode != "none":
            files.append("predictor.pt")
        if "clean_val" in splits:
            files.append("clean_tokens.npz")
        save_json(completion, {"settings": settings, "training": training, "fresh_fit": fit,
                               "evaluation": summaries, "artifacts": {name: file_digest(directory / name) for name in files}})
        print(f"Completed {directory}", flush=True)


def main():
    """Execute one manifest-bound GPU stage with pilot and formal schedules kept distinct."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--action", choices=("cache", "targets", "teacher", "run"), required=True)
    parser.add_argument("--mode", choices=("none", "vanilla", "perm", "perm_all"), default="none")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    parser.add_argument("--microbatch", type=int, choices=(1, 2), default=2)
    parser.add_argument("--split", choices=("train", "val", "clean_val"))
    options = parser.parse_args()
    stage = options.stage.resolve()
    if stage.name not in ("pilot", "formal"):
        parser.error("--stage must end in pilot or formal")
    if options.split and options.action not in ("cache", "targets"):
        parser.error("--split applies only to cache construction")
    if not torch.cuda.is_available():
        parser.error("These experiment stages require CUDA")
    device = torch.device("cuda")
    formal = stage.name == "formal"
    teacher_epochs, epochs, probe_epochs = (6, 4, 10) if formal else (2, 1, 2)
    if options.action == "targets" and not formal:
        parser.error("--action targets applies only to the formal stage")
    if options.action in ("cache", "targets"):
        model = new_model()
        model.encoder.requires_grad_(False).eval()
        for split in [options.split] if options.split else available_splits(stage):
            extract = cache_split if options.action == "cache" else cache_targets
            extract(model, stage, split, batch_size=options.microbatch, device=device)
    elif options.action == "teacher":
        make_teacher(stage, teacher_epochs, device)
    else:
        run_arm(stage, options.mode, options.seed, options.microbatch, epochs, teacher_epochs, probe_epochs, device)


if __name__ == "__main__":
    main()
