"""Exercise the official predictor on real train clips and profile both update objectives."""

import argparse
import gc
import platform
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as functional
from torch.utils.data import default_collate

from .features import import_dataset, save_json
from .model import MODEL_DIR, VJEPA1, prepare_pixels, time_indices
from .probes import fit_probe, query_vec, segmentation_loss


DEFAULT_STAGE = MODEL_DIR.parents[1] / "outputs" / "vjepa1_permanence" / "pilot"


def sample_training_pair(stage):
    """Select two real training clips with at least one valid hidden future tubelet each."""
    dataset = import_dataset(stage)(stage / "train.csv")
    selected = []
    for item in dataset:
        if ((item["v"][4:] < 0.2) & item["valid"][4:]).any():
            selected.append(item)
        if len(selected) == 2:
            return default_collate(selected)
    raise ValueError("The manifest needs two real clips with a hidden future for the hardware test.")


def maximum_delta(left, right):
    """Return the largest absolute difference between two tensors."""
    return float((left.float() - right.float()).abs().max())


class BoundaryHooks:
    """Inspect the exact tensors reaching the first attention block and the predictor."""

    def __init__(self, model):
        """Attach hooks for a single past-only forecast through the official implementation."""
        self.model = model
        self.results = {}
        self.handles = [
            model.encoder.patch_embed.register_forward_hook(self.patch_projection),
            model.encoder.blocks[0].register_forward_pre_hook(self.first_attention, with_kwargs=True),
            model.predictor.register_forward_pre_hook(self.prediction_inputs, with_kwargs=True),
        ]

    def patch_projection(self, module, args, output):
        """Record zero future pixels and independently reconstruct positioned observed patches."""
        pixels = args[0]
        self.results["padded_pixel_shape"] = list(pixels.shape)
        self.results["padded_future_nonzero"] = int(torch.count_nonzero(pixels[:, :, 8:]))
        self.expected = output.clone()
        self.expected += self.model.encoder.pos_embed

    def first_attention(self, module, args, kwargs):
        """Ensure the very first attention block receives only 784 ordered past patches."""
        ids = kwargs["mask"]
        expected = time_indices(len(ids), 0, 4, ids.device)
        self.results["encoder_past_ids_exact"] = torch.equal(ids, expected)
        self.results["first_block_shape"] = list(args[0].shape)
        self.results["first_block_past_patch_error"] = maximum_delta(args[0], self.expected[:, :784])

    def prediction_inputs(self, module, args, kwargs):
        """Check that the predictor receives no target and two ascending disjoint masks."""
        context, target, context_ids, future_ids = args
        self.results["predictor_context_shape"] = list(context.shape)
        self.results["predictor_target_is_none"] = target is None
        self.results["predictor_mask_index"] = int(kwargs["mask_index"])
        self.results["predictor_context_ids_exact"] = torch.equal(
            context_ids, time_indices(len(context), 0, 4, context.device))
        self.results["predictor_future_ids_exact"] = torch.equal(
            future_ids, time_indices(len(context), 4, 8, context.device))

    def remove(self):
        """Remove the capture hooks before the perturbation checks run."""
        for handle in self.handles:
            handle.remove()


@torch.no_grad()
def check_boundary(model, rgb):
    """Test future replacement, past sensitivity, mask order, tubelet isolation and padding."""
    clip = rgb[:1]
    hooks = BoundaryHooks(model)
    try:
        context = model.encode_context(clip[:, :8])
        forecast = model.forecast(context)
    finally:
        hooks.remove()
    results = dict(hooks.results)
    del hooks
    changed_future = clip.clone()
    changed_future[:, 8:] = 255 - clip[:, 8:]
    changed_past = clip.clone()
    changed_past[:, :8] = 255 - clip[:, :8]
    alternate_context = model.encode_context(changed_future[:, :8])
    alternate_forecast = model.forecast(alternate_context)
    different_context = model.encode_context(changed_past[:, :8])
    full = model.encode_full(clip)
    alternate_full = model.encode_full(changed_future)
    past_pixels = prepare_pixels(clip[:, :8], 8, model.device)
    random_fill = torch.rand_like(past_pixels)
    context_ids = time_indices(1, 0, 4, model.device)
    future_ids = time_indices(1, 4, 8, model.device)
    alternate_padding = model.encoder(torch.cat((past_pixels, random_fill), dim=2), masks=context_ids)
    permuted = model.predictor(context.flatten(1, 3), None, context_ids, future_ids.flip(1), mask_index=0)
    independent = model.encode_single(clip)
    alternate_single = model.encode_single(changed_future)
    results.update(
        replaced_future_context_error=maximum_delta(context, alternate_context),
        replaced_future_forecast_error=maximum_delta(forecast, alternate_forecast),
        changed_past_context_delta=maximum_delta(context, different_context),
        changed_past_forecast_delta=maximum_delta(forecast, model.forecast(different_context)),
        full_encoder_future_target_delta=maximum_delta(full[:, 4:], alternate_full[:, 4:]),
        leaky_full_encoder_past_delta=maximum_delta(full[:, :4], alternate_full[:, :4]),
        changed_placeholder_context_error=maximum_delta(context.flatten(1, 3), alternate_padding),
        reversed_target_order_max_error=maximum_delta(forecast.flatten(1, 3), permuted.flip(1)),
        independent_past_tubelet_error=maximum_delta(independent[:, :4], alternate_single[:, :4]),
        independent_future_tubelet_delta=maximum_delta(independent[:, 4:], alternate_single[:, 4:]),
        native_full_shape=list(full.shape), native_forecast_shape=list(forecast.shape),
        source_commit=model.source_commit, checkpoint_sha256=model.checkpoint_sha256,
    )
    zero_keys = ["first_block_past_patch_error", "padded_future_nonzero", "replaced_future_context_error",
                 "replaced_future_forecast_error", "changed_placeholder_context_error", "independent_past_tubelet_error"]
    positive_keys = ["changed_past_context_delta", "changed_past_forecast_delta", "full_encoder_future_target_delta",
                     "leaky_full_encoder_past_delta", "independent_future_tubelet_delta"]
    true_keys = ["encoder_past_ids_exact", "predictor_context_ids_exact", "predictor_future_ids_exact",
                 "predictor_target_is_none"]
    assert all(results[key] == 0 for key in zero_keys), results
    assert all(results[key] > 1e-4 for key in positive_keys), results
    assert all(results[key] for key in true_keys), results
    assert results["predictor_mask_index"] == 0 and results["first_block_shape"] == [1, 784, 1024], results
    assert results["reversed_target_order_max_error"] < 1e-3, results
    return results


def fitted_hardware_readout(model, batch):
    """Fit a disposable visible-only readout on the two real diagnostic training clips."""
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        full = model.encode_full(batch["rgb"]).half().cpu().numpy()
    labels = {key: batch[key].numpy() for key in ("v", "valid", "y", "y64")}
    teacher, metadata = fit_probe(full, labels, epochs=2, seed=0, device="cuda", batch_size=2)
    teacher.zero_grad(set_to_none=True)
    return teacher, metadata


def training_step(model, teacher, optimizer, batch, microbatch, mode):
    """Measure one complete on-the-fly encoder, predictor, backward and AdamW update."""
    rgb = batch["rgb"][:microbatch]
    occupancy = batch["y"][:microbatch].to(model.device)
    hidden = ((batch["v"][:microbatch, 4:] < 0.2) & batch["valid"][:microbatch, 4:]).to(model.device)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    started = time.perf_counter()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        context = model.encode_context(rgb[:, :8])
        full_target = model.encode_full(rgb)[:, 4:]
        predicted = model.forecast(context)
    target = functional.layer_norm(full_target.float(), (full_target.shape[-1],))
    latent = functional.l1_loss(predicted.float(), target)
    loss = latent
    auxiliary = None
    if mode == "perm":
        query = query_vec(context[:, 0], occupancy[:, 0])
        raw = teacher.raw_logits(predicted.float(), query)
        per_token = segmentation_loss(raw, occupancy[:, 4:], torch.tensor(50., device=model.device))
        auxiliary = per_token[hidden].mean()
        loss = loss + auxiliary
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.predictor.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    return {
        "wall_seconds": elapsed, "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "loss": float(loss.detach()),
        "latent_l1": float(latent.detach()), "auxiliary": float(auxiliary.detach()) if auxiliary is not None else None,
        "hidden_tubelets": int(hidden.sum()), "gradient_norm_before_clip": float(grad_norm),
        "optimizer_parameter_states": len(optimizer.state),
    }


def profile_trial(model, teacher, batch, mode, microbatch, steps):
    """Measure first-step state allocation and sustained updates from the same initialization."""
    torch.cuda.empty_cache()
    optimizer = torch.optim.AdamW(model.predictor.parameters(), lr=3e-5, weight_decay=0.04)
    predictor_before = model.predictor.predictor_proj.weight.detach().clone()
    encoder_versions = [parameter._version for parameter in model.encoder.parameters()]
    readout_versions = [parameter._version for parameter in teacher.parameters()]
    records = [training_step(model, teacher, optimizer, batch, microbatch, mode) for _ in range(steps)]
    only_predictor_grads = all(p.grad is None for p in list(model.encoder.parameters()) + list(teacher.parameters()))
    encoder_unchanged = encoder_versions == [parameter._version for parameter in model.encoder.parameters()]
    readout_unchanged = readout_versions == [parameter._version for parameter in teacher.parameters()]
    updated = maximum_delta(predictor_before, model.predictor.predictor_proj.weight)
    assert only_predictor_grads and encoder_unchanged and readout_unchanged and updated > 0
    assert all(result["optimizer_parameter_states"] > 0 for result in records)
    assert np.isfinite([result["loss"] for result in records]).all()
    model.predictor.zero_grad(set_to_none=True)
    return {"mode": mode, "microbatch": microbatch, "steps": records, "predictor_update_max": updated,
            "only_predictor_gradients": only_predictor_grads, "encoder_unchanged": encoder_unchanged,
            "frozen_readout_unchanged": readout_unchanged}


def main():
    """Write standalone input-boundary and first-generation hardware measurements."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=DEFAULT_STAGE)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    if args.steps < 3:
        parser.error("At least three consecutive optimizer steps are required.")
    torch.manual_seed(0)
    batch = sample_training_pair(args.stage)
    model = VJEPA1("cuda")
    boundary = check_boundary(model, batch["rgb"])
    save_json(args.stage / "hardware_boundary.json", boundary)
    print("Verified past-only forecast boundary", flush=True)
    teacher, fit = fitted_hardware_readout(model, batch)
    initial = {name: value.detach().cpu().clone() for name, value in model.predictor.state_dict().items()}
    device = torch.cuda.get_device_properties(0)
    trials = []
    report = {
        "hardware": device.name, "capacity_bytes": device.total_memory, "torch": str(torch.__version__),
        "cuda": torch.version.cuda, "python": platform.python_version(), "clip_ids": batch["clip_id"],
        "source_commit": model.source_commit, "checkpoint_sha256": model.checkpoint_sha256,
        "encoder_parameter_count": sum(p.numel() for p in model.encoder.parameters()),
        "predictor_parameter_count": sum(p.numel() for p in model.predictor.parameters()),
        "dtype": "float32 parameters and BF16 CUDA autocast", "auxiliary_coefficient": 1.0,
        "readout_fit": fit, "trials": trials,
    }
    for size in (1, 2):
        for mode in ("vanilla", "perm"):
            model.predictor.load_state_dict(initial)
            model.predictor.train()
            gc.collect()
            try:
                trial = profile_trial(model, teacher, batch, mode, size, args.steps)
            except torch.OutOfMemoryError as error:
                trial = {"mode": mode, "microbatch": size, "out_of_memory": str(error)}
            trials.append(trial)
            save_json(args.stage / "hardware_profile.json", report)
            print(f"Completed {mode} microbatch={size}: {trial}", flush=True)
    if any("out_of_memory" in trial for trial in trials if trial["microbatch"] == 1):
        raise RuntimeError("Microbatch one exceeded available memory.")


if __name__ == "__main__":
    main()
