"""Fit and evaluate Aman’s visible-only query-conditioned readout on native V-JEPA tokens."""

import hashlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional


class QueryProbe(nn.Module):
    """Score a patch using a query-conditioned rank-128 linear readout."""

    def __init__(self, dimension=1024, rank=128):
        """Initialize the similarity, bilinear and per-patch terms as in the team probe."""
        super().__init__()
        self.U = nn.Linear(dimension, rank, bias=False)
        self.V = nn.Linear(dimension, rank, bias=False)
        nn.init.normal_(self.U.weight, std=0.02)
        nn.init.normal_(self.V.weight, std=0.02)
        self.w = nn.Linear(dimension, 1)
        nn.init.zeros_(self.w.weight)
        nn.init.constant_(self.w.bias, -3.)
        self.a = nn.Parameter(torch.tensor(10.))
        self.ln = nn.LayerNorm(dimension, elementwise_affine=False)
        self.register_buffer("thr", torch.zeros(()))

    def raw_logits(self, features, query):
        """Return uncalibrated log odds for native patches of each tubelet."""
        patches = self.ln(features.float())
        target = self.ln(query.float())[:, None, None, None]
        similarity = (patches * target).mean(-1)
        bilinear = (self.U(patches) * self.V(target)).sum(-1)
        return self.a * similarity + bilinear + self.w(patches).squeeze(-1)

    def forward(self, features, query):
        """Return logits centered at the training-calibrated decision threshold."""
        return self.raw_logits(features, query) - self.thr


def query_vec(first_features, first_mask):
    """Average the initial tubelet patch features using the starting target's soft occupancy."""
    weights = first_mask / first_mask.sum((-2, -1), keepdim=True).clamp_min(1e-6)
    return (first_features.float() * weights.unsqueeze(-1)).sum((1, 2))


def segmentation_loss(raw_logits, occupancy, positive_weight):
    """Compute weighted patch BCE plus smoothed soft Dice for each tubelet."""
    bce = functional.binary_cross_entropy_with_logits(
        raw_logits, occupancy, pos_weight=positive_weight, reduction="none"
    ).mean((-2, -1))
    probability = raw_logits.sigmoid()
    intersection = (probability * occupancy).sum((-2, -1))
    total = probability.sum((-2, -1)) + occupancy.sum((-2, -1))
    return bce + 1. - (2. * intersection + 1.) / (total + 1.)


def resize_maps(logits, size):
    """Bilinearly map the last two dimensions onto a common square evaluation grid."""
    images = logits.float().reshape(-1, 1, *logits.shape[-2:])
    resized = functional.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
    return resized.reshape(*logits.shape[:-2], size, size)


def patch_hit(logits, occupancy):
    """Give one hit when the peak-scoring patch has target occupancy above 0.25."""
    peak = logits.flatten(-2).argmax(-1, keepdim=True)
    return (occupancy.flatten(-2).gather(-1, peak).squeeze(-1) > 0.25).float()


def mask_iou(predicted, actual):
    """Compute per-map amodal IoU with an empty union contributing zero."""
    intersection = (predicted & actual).sum((-2, -1))
    union = (predicted | actual).sum((-2, -1))
    return intersection.float() / union.clamp_min(1)


def spatial_metrics(logits, native, shared, dense):
    """Measure peak hits at native and reference resolution and calibrated IoU at 64 pixels."""
    return {
        "hit_native": patch_hit(logits, native),
        "hit": patch_hit(resize_maps(logits, 16), shared),
        "iou": mask_iou(resize_maps(logits, 64) > 0, dense.bool()),
    }


def read_tensor(array, indices, device):
    """Gather selected clips from a memory-mapped or ordinary array into device storage."""
    values = np.asarray(array[indices])
    if not values.flags.writeable:
        values = values.copy()
    return torch.as_tensor(values).to(device)


@torch.no_grad()
def evaluate_probe(probe, features, labels, *, device, batch_size=16):
    """Return native hit, common-grid hit, and amodal IoU as clip-by-tubelet arrays."""
    probe.eval()
    metrics = {key: [] for key in ("hit", "hit_native", "iou")}
    for start in range(0, len(labels["v"]), batch_size):
        indices = slice(start, start + batch_size)
        patches = read_tensor(features, indices, device)
        native = read_tensor(labels["y"], indices, device)
        logits = probe(patches, query_vec(patches[:, 0], native[:, 0]))
        batch_metrics = spatial_metrics(logits, native, read_tensor(labels["y16"], indices, device),
                                        read_tensor(labels["y64"], indices, device))
        for key, values in batch_metrics.items():
            metrics[key].append(values.cpu().numpy())
    return {key: np.concatenate(parts) for key, parts in metrics.items()}


def calibration_count(count):
    """Replicate the original 800-clip loop whose last untrimmed 64-clip batch ends at 832."""
    limit = min(count, 800)
    return min(count, ((limit + 63) // 64) * 64)


@torch.no_grad()
def calibrate(probe, features, labels, visible, device, batch_size=16):
    """Select the first maximum-IoU threshold on the original visible training prefix."""
    probe.eval()
    count = calibration_count(len(visible))
    thresholds = torch.linspace(-8., 8., 65, device=device)
    iou_sums = torch.zeros_like(thresholds, dtype=torch.float64)
    foreground = torch.zeros_like(thresholds, dtype=torch.float64)
    for start in range(0, count, batch_size):
        indices = slice(start, min(start + batch_size, count))
        selected = read_tensor(visible, indices, device)
        if not selected.any():
            continue
        patches = read_tensor(features, indices, device)
        native = read_tensor(labels["y"], indices, device)
        logits = probe.raw_logits(patches, query_vec(patches[:, 0], native[:, 0]))
        visible_scores = resize_maps(logits[selected], 64)
        actual = read_tensor(labels["y64"], indices, device)[selected].bool()
        for offset in range(0, len(thresholds), 4):
            group = slice(offset, offset + 4)
            masks = visible_scores.unsqueeze(0) > thresholds[group, None, None, None]
            iou_sums[group] += mask_iou(masks, actual).sum(-1, dtype=torch.float64)
            foreground[group] += masks.flatten(-2).any(-1).sum(-1)
    best = int(iou_sums.argmax())
    probe.thr.copy_(thresholds[best])
    tubelets = int(visible[:count].sum())
    return {"threshold": float(probe.thr), "calibration_clips": count,
            "calibration_visible_tubelets": tubelets, "calibration_iou": float(iou_sums[best]) / tubelets,
            "calibration_nonempty_fraction": float(foreground[best]) / tubelets}


def fit_probe(features, labels, *, epochs, seed, device, batch_size=32):
    """Fit a fresh probe only on valid train tubelets with visibility strictly greater than 0.8."""
    visible = (labels["v"] > 0.8) & labels["valid"]
    if not visible[:calibration_count(len(visible))].any():
        raise ValueError("Visible training and calibration tubelets are required")
    positives = float(labels["y"][visible].sum(dtype=np.float64))
    patch_count = int(visible.sum()) * int(np.prod(labels["y"].shape[-2:]))
    positive_weight = float(np.clip((patch_count - positives) / max(positives, 1.), 1., 50.))
    torch.manual_seed(seed)
    generator = np.random.RandomState(seed)
    probe = QueryProbe(features.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=1e-4)
    count = len(visible)
    batch_count = (count + batch_size - 1) // batch_size
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs * batch_count)
    weight = torch.tensor(positive_weight, device=device)
    epoch_losses = []
    orders = hashlib.sha256()
    for epoch in range(epochs):
        order = generator.permutation(count)
        orders.update(order.astype("<i8").tobytes())
        total = 0.
        for start in range(0, count, batch_size):
            indices = np.sort(order[start:start + batch_size])
            patches = read_tensor(features, indices, device)
            native = read_tensor(labels["y"], indices, device)
            selected = read_tensor(visible, indices, device)
            scores = probe.raw_logits(patches, query_vec(patches[:, 0], native[:, 0]))
            per_token = segmentation_loss(scores, native, weight)
            loss = (per_token * selected).sum() / selected.sum().clamp_min(1)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite visible-probe loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += float(loss.detach())
        epoch_losses.append(total / batch_count)
        print(f"Probe epoch {epoch + 1}/{epochs}, loss {epoch_losses[-1]:.4f}", flush=True)
    metadata = calibrate(probe, features, labels, visible, device)
    metadata.update(seed=seed, epochs=epochs, batch_size=batch_size, lr=1e-3, weight_decay=1e-4,
                    visible_tubelets=int(visible.sum()), positive_weight=positive_weight, rank=128,
                    indices_sha256=orders.hexdigest(), epoch_losses=epoch_losses)
    return probe.requires_grad_(False).eval(), metadata
