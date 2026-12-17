"""Compute spatial supervision on both V-JEPA grids and fit V-JEPA 1 from formal caches."""

import argparse
from pathlib import Path

import torch
from torch.nn import functional as F


def target_support(occupancy, valid):
    """Find hittable cells and valid future maps with at least one positive and one negative."""
    positive = occupancy.flatten(-2) > 0.25
    eligible = valid & positive.any(-1) & (~positive).any(-1)
    return positive, eligible


def spatial_penalty(scores, positive, objective):
    """Return penalties on the 16-cell evaluation grid for 14- or 16-cell native logits."""
    if scores.shape[:-2] != positive.shape[:-1] or positive.shape[-1] != 256:
        raise ValueError("Expected matching target times and 256 evaluation cells")
    if scores.shape[-2:] == (14, 14):
        maps = scores.float().reshape(-1, 1, 14, 14)
        logits = F.interpolate(maps, size=(16, 16), mode="bilinear", align_corners=False).reshape_as(positive)
    elif scores.shape[-2:] == (16, 16):
        logits = scores.float().flatten(-2)
    else:
        raise ValueError("Expected 14 x 14 or 16 x 16 scores")
    if objective == "rank":
        best = logits.masked_fill(~positive, -1e4).amax(-1)
        rival = logits.masked_fill(positive, -1e4).amax(-1)
        return F.softplus(rival - best)
    if objective != "mass":
        raise ValueError(f"Unknown objective {objective}")
    support = positive | ~positive.any(-1, keepdim=True)
    target = logits.masked_fill(~support, -torch.inf)
    return logits.logsumexp(-1) - target.logsumexp(-1)


def mass_loss(scores, occupancy, valid):
    """Average over eligible future maps in one logical batch, including all eight V-JEPA 2 clips."""
    positive, eligible = target_support(occupancy, valid)
    penalties = spatial_penalty(scores, positive, "mass")
    return (penalties * eligible).sum() / eligible.sum().clamp_min(1)


def accumulate_gradients(model, teacher, train, batch, device, objective, weight):
    """Backpropagate four two-clip Perm-all terms with one auxiliary denominator across eight clips."""
    from vjepa1_permanence import training

    context = training.read_tensor(train["context"], batch, device).float()
    labels = {key: training.read_tensor(train["labels"][key], batch, device) for key in ("valid", "y", "y16")}
    query = training.query_vec(context[:, 0], labels["y"][:, 0])
    valid = labels["valid"][:, 4:]
    positive, eligible = target_support(labels["y16"][:, 4:], valid)
    denominator = eligible.sum().clamp_min(1)
    total = torch.zeros((), device=device)
    for start in range(0, 8, 2):
        pair = slice(start, start + 2)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            forecast = model.forecast(context[pair]).float()
        target = training.prediction_target(train, batch[pair], device)
        latent = (forecast - target).abs().mean((-3, -2, -1))
        scores = teacher.raw_logits(forecast, query[pair])
        location = training.segmentation_loss(scores, labels["y"][pair, 4:], scores.new_tensor(50.0))
        baseline = training.partial_objective(latent, location, valid[pair], int(valid[pair].sum()))
        penalties = spatial_penalty(scores, positive[pair], objective)
        contribution = (penalties * eligible[pair]).sum() / denominator
        loss = baseline + weight * contribution
        loss.backward()
        total += loss.detach()
    return float(total)


def fit_predictor(model, teacher, train, orders, settings, device):
    """Train only the predictor for four epochs, dropping the last two clips of each permutation."""
    torch.manual_seed(settings["seed"])
    model.predictor.train()
    parameters = [p for p in model.predictor.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=3e-5, weight_decay=0.04)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 3e-5, total_steps=604, pct_start=0.1)
    losses = []
    for epoch, order in enumerate(orders, start=1):
        for batch in order[:1208].reshape(151, 8):
            optimizer.zero_grad(set_to_none=True)
            loss = accumulate_gradients(model, teacher, train, batch, device, settings["objective"], settings["weight"])
            torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            optimizer.step()
            schedule.step()
            losses.append(loss)
        print(f"Epoch {epoch} mean loss {sum(losses[-151:]) / 151:.6f}", flush=True)
    model.predictor.eval().zero_grad(set_to_none=True)
    return losses


def run(stage, objective, weight, seed):
    """Use the cross-model formal caches, fit a fresh probe and score validation and clean clips."""
    from vjepa1_permanence import training

    device = torch.device("cuda")
    directory = stage / "mass_runs" / f"{objective}_w{weight:g}_s{seed}"
    if directory.exists():
        raise FileExistsError(f"Choose a clean output location before repeating {directory}")
    caches = {split: training.load_cache(stage, split) for split in ("train", "val", "clean_val")}
    train = caches["train"]
    if len(train["context"]) != 1210:
        raise ValueError("The formal training schedule requires 1,210 clips")
    model = training.new_model()
    model.encoder.requires_grad_(False).eval().to("cpu")
    for split, cache in caches.items():
        if cache["metadata"]["settings"] != training.cache_settings(stage, split, model):
            raise ValueError(f"Frozen cache mismatch for {split}")
    teacher = training.load_teacher(stage, train, 6, device)
    settings = {
        "mode": "perm_all", "objective": objective, "weight": weight, "seed": seed,
        "microbatch": 2, "epochs": 4, "probe_epochs": 10, "teacher_epochs": 6,
        "teacher_sha256": training.state_digest(teacher), "loss_sha256": training.file_digest(__file__),
        "clip_ids": {name: cache["metadata"]["clip_id_sha256"] for name, cache in caches.items()},
    }
    directory.mkdir(parents=True)
    training.save_json(directory / "settings.json", settings)
    orders = training.epoch_orders(1210, 4, seed)
    training.save_arrays(directory / "orders.npz", indices=orders, clip_id=train["labels"]["clip_id"])
    losses = fit_predictor(model, teacher, train, orders, settings, device)
    if training.state_digest(teacher) != settings["teacher_sha256"]:
        raise RuntimeError("Teacher changed during fine-tuning")
    training.save_tensor_state(directory / "predictor.pt", {
        "settings_digest": training.json_digest(settings), "state": model.predictor.state_dict(),
        "training": {"steps": len(losses), "losses": losses},
    })
    fresh, fit = training.readout_after_training(model, teacher, train, directory, settings, device)
    reports = {}
    for split in ("val", "clean_val"):
        reports[split] = training.evaluate_split(model, teacher, fresh, caches[split], directory, split, 2, device)
    training.save_json(directory / "results.json", {"settings": settings, "fresh_fit": fit, "evaluation": reports})
    print(f"Saved results in {directory}")


def check_loss():
    """Check support, numerical values and gradients on CPU without data, weights or the training package."""
    scores = torch.linspace(-2, 2, 4 * 14 * 14).reshape(1, 4, 14, 14).requires_grad_()
    occupancy = torch.zeros(1, 4, 16, 16)
    occupancy[:, 0, 0, :3] = torch.tensor([0.25, 0.5, 1.0])
    occupancy[:, 2] = 1.0
    occupancy[:, 3, 0, 0] = 1.0
    positive, eligible = target_support(occupancy, torch.tensor([[True, True, True, False]]))
    torch.testing.assert_close(eligible, torch.tensor([[True, False, False, False]]))
    logits = F.interpolate(scores[:, :1], size=16, mode="bilinear", align_corners=False).flatten()
    expected = {
        "mass": -logits.softmax(0)[1:3].sum().log(),
        "rank": F.softplus(logits[-1] - logits[2]),
    }
    for objective, reference in expected.items():
        loss = (spatial_penalty(scores, positive, objective) * eligible).sum()
        torch.testing.assert_close(loss, reference)
        gradient = torch.autograd.grad(loss, scores)[0]
        expected_gradient = torch.autograd.grad(reference, scores, retain_graph=True)[0]
        torch.testing.assert_close(gradient, expected_gradient)
    native = torch.linspace(-2, 2, 4 * 256).reshape(1, 4, 16, 16).requires_grad_()
    loss = mass_loss(native, occupancy, torch.tensor([[True, True, True, False]]))
    reference = -native[0, 0].flatten().softmax(0)[1:3].sum().log()
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(torch.autograd.grad(loss, native)[0], torch.autograd.grad(reference, native)[0])
    empty = mass_loss(native, occupancy, torch.zeros_like(eligible))
    assert empty.item() == 0 and torch.autograd.grad(empty, native)[0].count_nonzero() == 0
    print("Mass and Rank checks passed on the V-JEPA 1 grid. Native V-JEPA 2 Mass also passed.")


def main():
    """Run a CPU sanity check or one paired formal fit with the selected auxiliary weight."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--stage", type=Path)
    parser.add_argument("--objective", choices=("mass", "rank"), default="mass")
    parser.add_argument("--weight", type=float, choices=(0, 0.1, 0.3, 1), default=0.1)
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), default=0)
    options = parser.parse_args()
    if options.check:
        check_loss()
        return
    if options.stage is None or options.stage.resolve().name != "formal":
        parser.error("--stage must point to the prepared V-JEPA 1 formal directory")
    if options.objective == "rank" and options.weight != 0.1:
        parser.error("Rank was evaluated at weight 0.1 only")
    if not torch.cuda.is_available():
        parser.error("Training requires CUDA")
    run(options.stage.resolve(), options.objective, options.weight, options.seed)


if __name__ == "__main__":
    main()
