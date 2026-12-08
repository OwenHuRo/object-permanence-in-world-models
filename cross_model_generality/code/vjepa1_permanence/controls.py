"""Compute the frozen encoder, single-tubelet, shuffled, copy and chance controls."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader


ROOT = Path(__file__).resolve().parents[1]


def label_controls(labels):
    """Score Aman's last-visible-mask oracle and random-patch hit on every tubelet."""
    occupied = labels["y16"]
    reference = labels["y64"]
    visibility = labels["v"]
    copy_iou = np.zeros(visibility.shape, dtype=np.float32)
    copy_hit = np.zeros_like(copy_iou)
    for clip in range(len(visibility)):
        last = None
        for t in range(visibility.shape[1]):
            if visibility[clip, t] > .8 and labels["valid"][clip, t]:
                last = t
            if last is not None:
                patch = np.argmax(occupied[clip, last])
                copy_hit[clip, t] = occupied[clip, t].flat[patch] > .25
                previous_mask, current_mask = reference[clip, last], reference[clip, t]
                union = np.count_nonzero(previous_mask | current_mask)
                copy_iou[clip, t] = np.count_nonzero(previous_mask & current_mask) / max(union, 1)
    return {"copy_hit": copy_hit, "copy_iou": copy_iou,
            "chance_hit": (occupied > .25).mean(axis=(-1, -2))}


def manifest_hash(path):
    """Hash the actual ordered manifest underlying a cached control."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def permutation_schedule(count):
    """Draw one tubelet permutation per logical cache batch of eight clips, as in Aman."""
    generator = torch.Generator().manual_seed(0)
    return [torch.randperm(8, generator=generator) for _ in range((count + 7) // 8)]


def shuffled_features(model, rgb, permutation):
    """Encode shuffled tubelets and invert their ordering before fitting the readout."""
    blocks = rgb.unflatten(1, (8, 2))
    shuffled = blocks[:, permutation].flatten(1, 2)
    return model.encode_full(shuffled)[:, torch.argsort(permutation)]


@torch.inference_mode()
def source_cache(stage, split, source, model, dataset_type, batch_size):
    """Extract a fixed control in order and only publish complete feature arrays."""
    cache_dir = stage / "controls" / "features"
    cache_dir.mkdir(parents=True, exist_ok=True)
    manifest = stage / f"{split}.csv"
    destination = cache_dir / f"{split}_{source}.npy"
    signature = destination.with_suffix(".json")
    identity = {"manifest": manifest_hash(manifest), "source": source, "version": 1,
                "checkpoint": "vitl16.pth.tar", "source_commit": "51c59d5"}
    if signature.exists() and destination.exists() and json.loads(signature.read_text()) == identity:
        return np.load(destination, mmap_mode="r")
    dataset = dataset_type(manifest)
    batches = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    schedule = permutation_schedule(len(dataset))
    partial = destination.with_suffix(".tmp.npy")
    features = np.lib.format.open_memmap(
        partial, mode="w+", dtype=np.float16, shape=(len(dataset), 8, 14, 14, 1024)
    )
    ids = []
    start = 0
    for batch in batches:
        rgb = batch["rgb"]
        end = start + len(rgb)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            if source == "single":
                result = model.encode_single(rgb)
            else:
                result = shuffled_features(model, rgb, schedule[start // 8])
        features[start:end] = result.to(device="cpu", dtype=torch.float16).numpy()
        ids.extend(batch["clip_id"])
        start = end
    with np.load(stage / "cache" / split / "labels.npz") as labels:
        if not np.array_equal(ids, labels["clip_id"]):
            raise ValueError(f"Clip order differs from shared labels in {split}.")
    features.flush()
    del features
    partial.replace(destination)
    signature.write_text(json.dumps(identity, indent=2) + "\n")
    return np.load(destination, mmap_mode="r")


def load_labels(stage, split):
    """Read the shared native, canonical and 64-pixel labels for one split."""
    with np.load(stage / "cache" / split / "labels.npz") as labels:
        return dict(labels)


def main():
    """Fit visible-only readouts for each frozen source and save per-token controls."""
    from vjepa1_permanence.features import load_cache
    from vjepa1_permanence.training import load_teacher
    from vjepa1_permanence.model import VJEPA1
    from vjepa1_permanence.probes import fit_probe, evaluate_probe

    sys.path.insert(0, str(ROOT / "outputs/vjepa1_permanence/analysis"))
    from kubric_data import ClipDataset

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=Path)
    parser.add_argument("--microbatch", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    stage = args.stage.resolve()
    destination = stage / "controls"
    destination.mkdir(exist_ok=True)
    labels_train, labels_val = (load_labels(stage, split) for split in ("train", "val"))
    tokens = {key: labels_val[key] for key in ("clip_id", "v", "valid")}
    tokens.update(label_controls(labels_val))
    model = VJEPA1()
    device = torch.device("cuda")
    for source in ("encoder", "single", "shuffled"):
        print(f"Frozen control: {source}", flush=True)
        epochs = 6 if stage.name == "formal" else 2
        if source == "encoder":
            val = np.load(stage / "cache/val/full.npy", mmap_mode="r")
            probe = load_teacher(stage, load_cache(stage, "train"), epochs, device)
        else:
            train, val = (source_cache(stage, split, source, model, ClipDataset, args.microbatch)
                          for split in ("train", "val"))
            probe, metadata = fit_probe(train, labels_train, epochs=epochs, seed=0, device=device)
            torch.save({"state_dict": probe.state_dict(), "metadata": metadata}, destination / f"{source}_probe.pt")
        scores = evaluate_probe(probe, val, labels_val, device=device)
        for metric, values in scores.items():
            tokens[f"{source}_{metric}"] = values
    partial = destination / "tokens.partial.npz"
    np.savez_compressed(partial, **tokens)
    partial.replace(destination / "tokens.npz")


if __name__ == "__main__":
    main()
