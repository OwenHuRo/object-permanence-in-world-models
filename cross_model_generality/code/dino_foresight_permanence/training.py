"""Run paired full-predictor updates on the predetermined Kubric formal cohort."""

import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional

from vjepa1_permanence.features import file_digest, json_digest, save_arrays, save_json, save_tensor_state
from vjepa1_permanence.probes import query_vec, read_tensor, segmentation_loss
from vjepa1_permanence.training import epoch_orders, partial_objective, state_digest

from .data import load_cache
from .model import ROOT, STAGE, Predictor
from .readouts import cache_identity, evaluate_arm


def memory_record():
    """Return process peak allocated and reserved CUDA memory in MiB."""
    return {"allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
            "reserved_mib": torch.cuda.max_memory_reserved() / 2**20}


@torch.no_grad()
def verify_boundary(model, train):
    """Compare official masking, future corruption and the reduced-memory forecast on a formal clip."""
    full = read_tensor(train["full"], slice(0, 1), "cuda")
    reference = model.official_masked_output(full)
    corrupted = full.clone()
    corrupted[:, -1].fill_(9876.)
    changed_target = model.official_masked_output(corrupted)
    isolated = model(full[:, :4])
    torch.testing.assert_close(reference, changed_target, atol=0, rtol=0)
    torch.testing.assert_close(reference, isolated, atol=.0005, rtol=.0001)
    model.enable_sdpa()
    accelerated = model(full[:, :4])
    torch.testing.assert_close(reference, accelerated, atol=.002, rtol=.0005)
    return dict(clip=str(train["labels"]["clip_id"][0]), actual_frames=train["labels"]["frame_numbers"][0].tolist(),
                masked_future_change_max=float((reference - changed_target).abs().max()),
                observed_only_max=float((reference - isolated).abs().max()),
                sdpa_fp32_max=float((reference - accelerated).abs().max()),
                sdpa_fp32_mean=float((reference - accelerated).abs().mean()),
                strict_state_loading=True, official_pca_arrays_exact=True)


def update_loss(model, teacher, train, indices, mode, selected, pair_count, audit):
    """Compute one microbatch's contributions to the native loss and its two-clip location objective."""
    cache = train["full"]
    labels = train["labels"]
    context = read_tensor(cache, (indices, slice(0, 4)), "cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predicted = model(context)
    predicted = predicted.float()
    target = read_tensor(cache, (indices, slice(4, 5)), "cuda")
    latent = functional.smooth_l1_loss(predicted, target, beta=model.beta, reduction="none").mean((-3, -2, -1))
    native_loss = partial_objective(latent, None, None, 0)
    if audit is not None:
        audit["native_loss"] += float(native_loss.detach())
    if mode == "vanilla" or not selected.any():
        return native_loss
    occupancy = read_tensor(labels["y"], indices, "cuda")
    query = query_vec(context[:, 0], occupancy[:, 0])
    scores = teacher.raw_logits(predicted, query)
    location = segmentation_loss(scores, occupancy[:, 4:], predicted.new_tensor(50.))
    objective = partial_objective(latent, location, torch.as_tensor(selected, device="cuda"), pair_count)
    if audit is not None:
        audit["weighted_location_loss"] += float((objective - native_loss).detach())
        if audit["location_gradient_at_prediction_norm"] is None:
            gradient, = torch.autograd.grad(objective - native_loss, predicted, retain_graph=True)
            audit["location_gradient_at_prediction_norm"] = float(torch.linalg.vector_norm(gradient))
    return objective


def optimizer_update(model, teacher, train, indices, mode, optimizer, schedule, microbatch, audit):
    """Accumulate the four logical pairs before clipping finite gradients and updating AdamW."""
    optimizer.zero_grad(set_to_none=True)
    total = torch.zeros((), device="cuda")
    labels = train["labels"]
    for pair in indices.reshape(4, 2):
        selected = labels["valid"][pair, 4:].copy()
        if mode == "perm":
            selected &= labels["v"][pair, 4:] < .2
        pair_count = int(selected.sum())
        for start in range(0, 2, microbatch):
            part = slice(start, start + microbatch)
            loss = update_loss(model, teacher, train, pair[part], mode, selected[part], pair_count, audit)
            loss.backward()
            total += loss.detach()
    if not torch.isfinite(total):
        raise FloatingPointError("Nonfinite training objective")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    schedule.step()
    return float(total), float(norm)


def fit_predictor(model, teacher, train, orders, directory, config):
    """Fit four epochs with epoch-boundary recovery and save a measured first-update audit."""
    signature = json_digest(config)
    final = directory / "predictor.pt"
    if final.exists():
        completed = torch.load(final, weights_only=True, map_location="cpu", mmap=True)
        if completed["signature"] != signature:
            raise ValueError("Predictor configuration differs from saved state")
        model.load_state_dict(completed["state"], strict=True)
        return completed["training"]
    torch.manual_seed(config["seed"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=.04, fused=True)
    steps_per_epoch = orders.shape[1] // 8
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-5, total_steps=len(orders) * steps_per_epoch,
                                                    pct_start=.1)
    history = []
    first = None
    peak = {"allocated_mib": 0., "reserved_mib": 0.}
    progress = directory / "progress.pt"
    if progress.exists():
        saved = torch.load(progress, weights_only=True, map_location="cpu", mmap=True)
        if saved["signature"] != signature:
            raise ValueError("Partial checkpoint configuration differs from current run")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        torch.set_rng_state(saved["cpu_rng"])
        torch.cuda.set_rng_state(saved["gpu_rng"])
        history, first, peak = saved["history"], saved["first"], saved["peak"]
        del saved
    model.train()
    for epoch in range(len(history), len(orders)):
        losses = []
        batches = orders[epoch, :steps_per_epoch * 8].reshape(-1, 8)
        start_time = time.monotonic()
        for step, batch in enumerate(batches, 1):
            audit = None
            if first is None:
                valid = train["labels"]["valid"][batch, 4]
                hidden = valid & (train["labels"]["v"][batch, 4] < .2)
                selected = {"vanilla": 0, "perm": int(hidden.sum()), "perm_all": int(valid.sum())}
                audit = dict(native_loss=0., weighted_location_loss=0., hidden_count=int(hidden.sum()),
                             selected_count=selected[config["mode"]], location_gradient_at_prediction_norm=None)
            loss, norm = optimizer_update(model, teacher, train, batch, config["mode"], optimizer,
                                          schedule, config["microbatch"], audit)
            losses.append(loss)
            if first is None:
                if not norm > 0 or any(param.grad is not None for param in teacher.parameters()):
                    raise RuntimeError("Invalid first-update predictor or frozen teacher gradients")
                if audit["selected_count"] and not (audit["weighted_location_loss"] > 0
                        and audit["location_gradient_at_prediction_norm"] > 0):
                    raise RuntimeError("Selected location supervision failed to reach the predicted feature")
                first = dict(loss=loss, grad_norm=norm, **memory_record(), indices=batch.tolist(),
                             microbatch=config["microbatch"], accumulation_steps=config["accumulation_steps"],
                             teacher_has_grad=False, frozen_encoder_cached=True, **audit)
                save_json(directory / "first_update.json", first)
            if step == 1 or step % 10 == 0 or step == len(batches):
                print(f'{directory.name} epoch {epoch+1}/4 step {step}/{len(batches)} '
                      f'loss {loss:.5f} elapsed {time.monotonic()-start_time:.1f}s', flush=True)
        history.append(float(np.mean(losses)))
        peak = {key: max(value, peak[key]) for key, value in memory_record().items()}
        if epoch + 1 < len(orders):
            save_tensor_state(progress, dict(signature=signature, model=model.state_dict(),
                                             optimizer=optimizer.state_dict(), schedule=schedule.state_dict(),
                                             cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state(),
                                             history=history, first=first, peak=peak))
    training = dict(steps=len(history) * steps_per_epoch, first_update=first, epoch_losses=history,
                    peak_allocated_mib=peak["allocated_mib"], peak_reserved_mib=peak["reserved_mib"])
    save_tensor_state(final, dict(signature=signature, state=model.state_dict(), training=training))
    progress.unlink(missing_ok=True)
    return training


def run_arm(mode, seed, teacher, microbatch=1):
    """Train or restore a paired predictor, then evaluate independent visible-trained readouts."""
    directory = STAGE / "runs" / f"{mode}_s{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    train = load_cache("train")
    model = Predictor()
    orders = epoch_orders(len(train["full"]), 4, seed)
    initial = state_digest(model)
    config = dict(mode=mode, seed=seed, initial_sha256=initial, teacher_sha256=state_digest(teacher),
                  order_sha256=hashlib.sha256(orders.astype("<i8").tobytes()).hexdigest(),
                  microbatch=microbatch, accumulation_steps=8 // microbatch, effective_batch=8,
                  logical_pair=2, epochs=4, drop_last=True, lr=3e-5, weight_decay=.04,
                  schedule="OneCycleLR pct_start=0.1", gradient_clip=1., location_weight=float(mode.startswith("perm")),
                  position_positive_weight=50., beta=model.beta, predictor_precision="autocast bfloat16",
                  native_target_precision="float32", train_cache=cache_identity(train),
                  implementation={name: file_digest(ROOT / name) for name in (
                      "dino_foresight_permanence/model.py", "dino_foresight_permanence/training.py",
                      "dino_foresight_permanence/readouts.py", "vjepa1_permanence/features.py",
                      "vjepa1_permanence/training.py", "vjepa1_permanence/probes.py")})
    complete = directory / "complete.json"
    if complete.exists():
        saved = json.loads(complete.read_text())
        if any(saved[k] != v for k, v in config.items()):
            raise ValueError(f"Completed run settings mismatch at {directory}")
        if any(file_digest(directory / k) != v for k, v in saved["artifacts"].items()):
            raise ValueError(f"Completed run files changed at {directory}")
        return
    save_json(directory / "config.json", config)
    save_arrays(directory / "order.npz", order=orders)
    if mode == "none" and seed == 0:
        save_json(STAGE / "boundary.json", verify_boundary(model, train))
    model.enable_sdpa()
    torch.cuda.reset_peak_memory_stats()
    if mode == "none":
        model.requires_grad_(False)
        training = dict(steps=0, first_update=None, epoch_losses=[], peak_allocated_mib=0., peak_reserved_mib=0.)
    else:
        training = fit_predictor(model, teacher, train, orders, directory, config)
    model.eval()
    final = state_digest(model)
    if (initial == final) != (mode == "none"):
        raise ValueError("Unexpected predictor change for training arm")
    fresh_fit = evaluate_arm(model, teacher, directory, seed)
    if state_digest(teacher) != config["teacher_sha256"]:
        raise ValueError("Teacher changed during the predictor or readout fit")
    peak = memory_record()
    files = ["config.json", "order.npz", "probes.pt", "tokens.npz", "clean_tokens.npz"]
    if mode != "none":
        files.extend(["predictor.pt", "first_update.json"])
    save_json(complete, {**config, **training, "final_sha256": final, "fresh_fit": fresh_fit,
                         "peak_allocated_mib": max(training["peak_allocated_mib"], peak["allocated_mib"]),
                         "peak_reserved_mib": max(training["peak_reserved_mib"], peak["reserved_mib"]),
                         "artifacts": {name: file_digest(directory / name) for name in files}})
    print(f"Completed {directory.name}", flush=True)
