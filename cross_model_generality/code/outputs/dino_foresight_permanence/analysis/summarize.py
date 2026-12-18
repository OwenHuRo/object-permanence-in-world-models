"""Audit the full DINO-Foresight experiment and compare paired effects with accepted V-JEPA forecasts."""

import csv
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


ANALYSIS = Path(__file__).resolve().parent
STAGE = ANALYSIS.parent / "formal"
TABLES = ANALYSIS / "formal"
JEPA = ANALYSIS.parents[1] / "vjepa1_permanence"
sys.path.insert(0, str(JEPA / "analysis"))
from result_tables import MODES, alignment, load_arrays, write_table
from scene_sensitivity import resample_scenes


SEEDS = (0, 1, 2)
SPLITS = {"val": "tokens.npz", "clean_val": "clean_tokens.npz"}
READOUT_METRICS = ("fresh_hit", "fresh_hit_native", "fresh_iou",
                   "teacher_hit", "teacher_hit_native", "teacher_iou")
OFFSETS = np.array([2, 6, 10, 14, 18])
EXPECTED = {"train": (1210, 1189, 535, 345, 211),
            "val": (152, 149, 60, 38, 32), "clean_val": (89, 89, 0, 0, 89)}


@dataclass(frozen=True)
class Protocol:
    """Specify which raw-frame targets a model contributes to a paired effect."""

    model: str
    label: str
    raw_frames: str
    native_error: str
    timesteps: int
    futures: int
    selected: int

    def targets(self, array):
        """Select forecast columns from a full timeline or a future-only matrix."""
        return array[:, -self.futures:][:, :self.selected]


DINO = Protocol("DINO-Foresight lowres", "single-frame forecast", "s+18", "smooth_l1_future", 5, 1, 1)
JEPA_ALL = Protocol("V-JEPA 1", "four future tubelets", "s+(16,18) (20,22) (24,26) (28,30)", "l1_future", 8, 4, 4)
JEPA_FIRST = Protocol("V-JEPA 1", "first future tubelet", "s+(16,18)", "l1_future", 8, 4, 1)
PROTOCOLS = (DINO, JEPA_ALL, JEPA_FIRST)


def read_table(path):
    """Read an English UTF-8 CSV using the first row as field names."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def file_hash(path):
    """Return the SHA-256 digest without loading the entire file into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, payload):
    """Publish a strictly finite JSON report after it is completely serialized."""
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def labels_from_manifest(rows):
    """Reconstruct DINO single-frame and JEPA two-frame labels directly from original compact arrays."""
    ids = np.array([row["clip_id"] for row in rows])
    if len(np.unique(ids)) != len(rows):
        raise ValueError("Duplicate manifest clip identifiers.")
    dino = {"clip_id": ids, "frame_numbers": [], "v": [], "valid": []}
    jepa = {"clip_id": ids, "v": [], "valid": []}
    for row in rows:
        start = int(row["start"])
        target = int(row["object_index"])
        frames = np.fromstring(row["frames"], dtype=int, sep=" ")
        np.testing.assert_array_equal(frames, start + np.arange(0, 32, 2))
        with np.load(row["path"], allow_pickle=False) as raw:
            if int(raw["ids"][target]) != int(row["instance_id"]):
                raise ValueError(f"Compact target identity differs for {row['clip_id']}")
            visibility = raw["vis"][target]
            valid = raw["area"][target] > 0
        dino["frame_numbers"].append(start + OFFSETS)
        dino["v"].append(visibility[start + OFFSETS])
        dino["valid"].append(valid[start + OFFSETS])
        jepa["v"].append(visibility[frames].reshape(8, 2).mean(axis=1))
        jepa["valid"].append(valid[frames].reshape(8, 2).all(axis=1))
    return [{key: np.asarray(value) for key, value in labels.items()} for labels in (dino, jepa)]


def visibility_groups(labels, protocol):
    """Return validity and visibility strata at the forecast times covered by this protocol."""
    valid = protocol.targets(labels["valid"])
    visibility = protocol.targets(labels["v"])
    return {"valid": valid, "hidden": valid & (visibility < .2),
            "strict": valid & (visibility < .05), "visible": valid & (visibility > .8)}


def cohort_evidence():
    """Verify formal manifest targets, split membership, and the number of scored targets and scenes."""
    labels, scenes, manifests, counts = {}, {}, {}, []
    for split, expected in EXPECTED.items():
        path = JEPA / "formal" / f"{split}.csv"
        rows = read_table(path)
        manifests[split] = {"clips": len(rows), "file": str(path), "sha256": file_hash(path)}
        labels[DINO, split], labels[JEPA_ALL, split] = labels_from_manifest(rows)
        labels[JEPA_FIRST, split] = labels[JEPA_ALL, split]
        first_visibility = labels[DINO, split]["v"][:, 0]
        low = int(np.count_nonzero(first_visibility <= .8))
        if low != {"train": 78, "val": 10, "clean_val": 0}[split]:
            raise ValueError(f"Unexpected first-frame query visibility count for {split}: {low}")
        manifests[split]["first_query_visibility_at_or_below_0_8"] = low
        cached = STAGE / "cache" / split / "labels.npz"
        with np.load(cached, allow_pickle=False) as archive:
            for key, original in labels[DINO, split].items():
                np.testing.assert_array_equal(original, archive[key])
            empty_queries = int(np.count_nonzero(archive["y"][:, 0].sum((-2, -1)) == 0))
            if empty_queries:
                raise ValueError(f"Empty initial query mask in {split}")
        manifests[split]["empty_query_masks"] = empty_queries
        scenes[split] = np.array([row["scene"] for row in rows])
        for protocol in PROTOCOLS:
            groups = visibility_groups(labels[protocol, split], protocol)
            if protocol == DINO:
                actual = (len(rows), *(int(groups[k].sum()) for k in ("valid", "hidden", "strict", "visible")))
                if actual != expected:
                    raise ValueError(f"Unexpected DINO compact counts on {split}: {actual}")
            for group, mask in groups.items():
                selected = mask.any(axis=1)
                counts.append(dict(model=protocol.model, protocol=protocol.label,
                                   raw_target_frames=protocol.raw_frames, split=split, group=group,
                                   manifest_clips=len(rows), manifest_scenes=len(set(scenes[split])),
                                   scored_clips=int(selected.sum()), scored_scenes=len(set(scenes[split][selected])),
                                   scored_targets=int(mask.sum())))
    if set(scenes["train"]) & (set(scenes["val"]) | set(scenes["clean_val"])):
        raise ValueError("Training and evaluation scenes overlap.")
    if not set(scenes["clean_val"]).issubset(scenes["val"]):
        raise ValueError("Clean validation includes unexpected scenes.")
    return labels, scenes, counts, manifests


def check_values(values, key, shape):
    """Require finite scores of the declared shape and within the metric's mathematical domain."""
    if values.shape != shape or not np.isfinite(values).all():
        raise ValueError(f"Invalid shape or nonfinite {key}: {values.shape}, expected {shape}")
    if np.any(values < 0):
        raise ValueError(f"Negative {key}")
    if ("hit" in key or "iou" in key) and np.any(values > 1):
        raise ValueError(f"{key} must lie in [0,1].")
    if "hit" in key and key != "chance_hit" and np.any((values != 0) & (values != 1)):
        raise ValueError(f"{key} must be binary.")


def align_run(path, labels, protocol):
    """Align per-target scores to compact manifest order and check saved labels, times and metric arrays."""
    run = load_arrays(path)
    order = alignment(labels, run)
    if run["valid"].dtype != np.bool_:
        raise ValueError(f"Validity must be Boolean in {path}")
    if protocol == DINO:
        if not np.issubdtype(run["frame_numbers"].dtype, np.integer):
            raise ValueError(f"Raw frame numbers must be integers in {path}")
        np.testing.assert_array_equal(labels["frame_numbers"], run["frame_numbers"][order])
    metrics = {}
    for key in (*READOUT_METRICS, protocol.native_error):
        width = protocol.futures if key == protocol.native_error else protocol.timesteps
        values = run[key][order]
        check_values(values, key, (len(order), width))
        metrics[key] = protocol.targets(values).astype(np.float64)
    return metrics


def verify_artifacts(folder, record, mode):
    """Rehash every recorded artifact and require the complete set of scores, readouts and trained weights."""
    hashes = record["artifacts"]
    required = {"probes.pt", "tokens.npz", "clean_tokens.npz", "config.json", "order.npz"}
    if mode != "none":
        required.update(("predictor.pt", "first_update.json"))
    if not required.issubset(hashes):
        raise ValueError(f"Missing archived files for {folder}: {required - set(hashes)}")
    for name, expected in hashes.items():
        path = (folder / name).resolve()
        if not path.is_relative_to(folder.resolve()) or file_hash(path) != expected:
            raise ValueError(f"Artifact SHA-256 mismatch in {folder}, {name}")
    probes = torch.load(folder / "probes.pt", weights_only=True, map_location="cpu", mmap=True)
    if (state_hash(probes["pred"]) != record["fresh_fit"]["state_sha256"]
            or state_hash(probes["enc"]) != record["teacher_sha256"]
            or probes["fit"] != record["fresh_fit"]):
        raise ValueError(f"Archived probe weights or fit do not match the run in {folder}")
    if mode != "none":
        weights = torch.load(folder / "predictor.pt", weights_only=True, map_location="cpu", mmap=True)
        if state_hash(weights["state"]) != record["final_sha256"]:
            raise ValueError(f"Archived predictor weights disagree with the final state in {folder}")
    return hashes


def state_hash(state):
    """Fingerprint archived named CPU tensors using the training code's order and byte conventions."""
    digest = hashlib.sha256()
    for name, tensor in state.items():
        digest.update(name.encode("utf-8"))
        digest.update(tensor.contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_run_record(folder, mode, seed):
    """Check run identity, predictor updates, first-update numerics, VRAM peaks, and file hashes."""
    record = json.loads((folder / "complete.json").read_text(encoding="utf-8"))
    if (record["mode"], record["seed"]) != (mode, seed):
        raise ValueError(f"Incorrect run identity in {folder}")
    changed = record["final_sha256"] != record["initial_sha256"]
    if changed != (mode != "none") or record["steps"] != (604 if changed else 0):
        raise ValueError(f"Unexpected parameter change or optimizer step count in {folder}")
    batching = (record["microbatch"], record["accumulation_steps"], record["effective_batch"])
    if batching != (1, 8, 8):
        raise ValueError(f"Unexpected microbatch/accumulation/effective batch {batching} in {folder}")
    first = record["first_update"]
    if changed:
        if first != json.loads((folder / "first_update.json").read_text()):
            raise ValueError(f"First-update record disagrees with the archived run in {folder}")
        if first["teacher_has_grad"] or not first["frozen_encoder_cached"]:
            raise ValueError(f"Unexpected first-update encoder or teacher behavior in {folder}")
        values = [first[key] for key in ("loss", "grad_norm", "allocated_mib", "reserved_mib")]
        if not np.isfinite(values).all() or min(values) <= 0 or values[3] < values[2]:
            raise ValueError(f"Invalid first-update evidence in {folder}")
    elif first is not None:
        raise ValueError(f"A frozen run reports a predictor update in {folder}")
    peaks = [record[key] for key in ("peak_allocated_mib", "peak_reserved_mib")]
    if not np.isfinite(peaks).all() or not 0 < peaks[0] <= peaks[1]:
        raise ValueError(f"Invalid CUDA memory peaks in {folder}")
    hashes = verify_artifacts(folder, record, mode)
    config = json.loads((folder / "config.json").read_text())
    if any(record[key] != value for key, value in config.items()):
        raise ValueError(f"Full config differs from completion record in {folder}")
    coverage = verify_order(folder, seed, record)
    digests = {"order_sha256": record["order_sha256"],
               "fresh_indices_sha256": record["fresh_fit"]["indices_sha256"],
               "initial_sha256": record["initial_sha256"], "teacher_sha256": record["teacher_sha256"]}
    for digest in (record["final_sha256"], *digests.values()):
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"Invalid provenance digest in {folder}")
    return dict(mode=mode, seed=seed, steps=record["steps"], predictor_changed=changed,
                final_sha256=record["final_sha256"], **digests, microbatch=batching[0],
                accumulation_steps=batching[1], effective_batch=batching[2], first_update=first,
                peak_allocated_mib=peaks[0], peak_reserved_mib=peaks[1], artifacts=hashes,
                predictor_training_coverage=coverage)


def verify_order(folder, seed, record):
    """Verify all four permutations, the first update and actual distinct clips used after dropping tails."""
    manifest_ids = np.asarray([row["clip_id"] for row in read_table(JEPA / "formal/train.csv")])
    order = load_arrays(folder / "order.npz")["order"]
    expected = load_arrays(JEPA / f"formal/runs/vanilla_s{seed}/orders.npz")
    np.testing.assert_array_equal(expected["clip_id"], manifest_ids)
    np.testing.assert_array_equal(order, expected["indices"])
    digest = hashlib.sha256(order.astype("<i8").tobytes()).hexdigest()
    if digest != record["order_sha256"] or order.shape != (4, len(manifest_ids)):
        raise ValueError(f"Archived order shape or integer digest differs in {folder}")
    for epoch in order:
        np.testing.assert_array_equal(np.sort(epoch), np.arange(len(manifest_ids)))
    if record["mode"] == "none":
        return {"unique_clips_used": 0, "presentations": 0, "clips_used_per_epoch": []}
    used = order[:, :order.shape[1] // 8 * 8]
    np.testing.assert_array_equal(record["first_update"]["indices"], used[0, :8])
    return {"unique_clips_used": len(np.unique(manifest_ids[used])), "presentations": int(used.size),
            "clips_used_per_epoch": [len(np.unique(epoch)) for epoch in used],
            "dropped_clip_ids_per_epoch": manifest_ids[order[:, used.shape[1]:]].tolist()}


def verify_training():
    """Require shared initialization and teacher, plus paired predictor and fresh-probe orders within seed."""
    records = []
    for seed in SEEDS:
        block = [verify_run_record(STAGE / "runs" / f"{mode}_s{seed}", mode, seed) for mode in MODES]
        for key in ("order_sha256", "fresh_indices_sha256"):
            if len({item[key] for item in block}) != 1:
                raise ValueError(f"Run arms differ in their seed {seed} {key}")
        records.extend(block)
    for key in ("initial_sha256", "teacher_sha256"):
        if len({item[key] for item in records}) != 1:
            raise ValueError(f"Starting {key} differs between runs.")
    for key in ("order_sha256", "fresh_indices_sha256"):
        if len({item[key] for item in records}) != len(SEEDS):
            raise ValueError(f"A seed was duplicated for {key}")
    shared_keys = ("initial_sha256", "teacher_sha256", "train_cache", "effective_batch", "microbatch",
                   "accumulation_steps", "logical_pair", "epochs", "drop_last", "lr", "weight_decay",
                   "schedule", "gradient_clip", "position_positive_weight", "beta", "predictor_precision",
                   "native_target_precision")
    reference = json.loads((STAGE / "runs/vanilla_s0/config.json").read_text())
    feature_metadata = json.loads((STAGE / "cache/train/metadata.json").read_text())
    if any(reference["train_cache"][k] != feature_metadata[k] for k in reference["train_cache"]):
        raise ValueError("Predictor training provenance differs from the preserved train cache.")
    for record in records:
        folder = STAGE / "runs" / f"{record['mode']}_s{record['seed']}"
        config = json.loads((folder / "config.json").read_text())
        if any(config[key] != reference[key] for key in shared_keys):
            raise ValueError(f"Non-treatment predictor settings differ in {folder}")
        if config["location_weight"] != float(record["mode"].startswith("perm")):
            raise ValueError(f"Incorrect location supervision weight in {folder}")
    return records


def metric_rows(protocol, split, mode, seed, key, scores, groups, scenes):
    """Estimate target means and 95% percentile intervals by resampling entire validation scenes."""
    for group, mask in groups.items():
        if mask.any() and (split != "clean_val" or group == "visible"):
            result = resample_scenes(scores, mask, scenes, draws=2000)
            yield dict(model=protocol.model, protocol=protocol.label, raw_target_frames=protocol.raw_frames,
                       split=split, mode=mode, seed=seed, group=group, metric=key,
                       scored_targets=result["tokens"], scored_clips=int(mask.any(axis=1).sum()),
                       scored_scenes=result["scenes_scored"], estimate=result["difference"],
                       scene_ci_low=result["ci_low"], scene_ci_high=result["ci_high"])


def evaluate_seeds(protocol, split, mode, key, matrices, groups, scenes):
    """Keep three seed-specific means and average matched targets across fixed seeds before bootstrapping."""
    values = [*matrices, np.mean(matrices, axis=0)]
    for seed, matrix in zip((*SEEDS, "mean"), values, strict=True):
        yield from metric_rows(protocol, split, mode, seed, key, matrix, groups, scenes)


def summarize_protocol(protocol, split, labels, scenes):
    """Calculate arm scores and regularized-minus-vanilla effects with matched seed and target identity."""
    stage = STAGE if protocol == DINO else JEPA / "formal"
    scores = {}
    groups = visibility_groups(labels, protocol)
    metrics, differences = [], []
    for mode in MODES:
        for seed in SEEDS:
            path = stage / "runs" / f"{mode}_s{seed}" / SPLITS[split]
            scores[mode, seed] = align_run(path, labels, protocol)
        if mode == "none" and protocol == DINO:
            for seed in SEEDS[1:]:
                for key in ("teacher_hit", "teacher_hit_native", "teacher_iou", protocol.native_error):
                    np.testing.assert_array_equal(scores[mode, 0][key], scores[mode, seed][key])
        for key in scores[mode, 0]:
            values = [scores[mode, seed][key] for seed in SEEDS]
            metrics.extend(evaluate_seeds(protocol, split, mode, key, values, groups, scenes))
            if mode in ("perm", "perm_all"):
                deltas = [scores[mode, seed][key] - scores["vanilla", seed][key] for seed in SEEDS]
                differences.extend(evaluate_seeds(protocol, split, mode, key, deltas, groups, scenes))
    return metrics, differences


def control_table(labels, scenes):
    """Compare controls to the matched frozen predictor on the seed-zero validation frame and probe."""
    tokens = load_arrays(STAGE / "controls/tokens.npz")
    ids = tokens["clip_id"].tolist()
    lookup = {name: i for i, name in enumerate(ids)}
    if len(lookup) != len(ids) or set(ids) != set(labels["clip_id"]):
        raise ValueError("Control clip identities differ from validation.")
    order = np.array([lookup[name] for name in labels["clip_id"]])
    for key in ("v", "valid", "frame_numbers"):
        if key in tokens:
            np.testing.assert_array_equal(labels[key], tokens[key][order])
    groups = visibility_groups(labels, DINO)
    history_visible = labels["valid"][:, :4] & (labels["v"][:, :4] > .8)
    latest = np.where(history_visible, np.arange(4), -1).max(axis=1)
    np.testing.assert_array_equal(tokens["copy_source_slot"][order], latest)
    shuffles = tokens["shuffled_observed_slots"][order]
    original = np.broadcast_to(np.arange(4), (len(order), 4))
    np.testing.assert_array_equal(np.sort(shuffles, axis=1), original)
    np.testing.assert_array_equal(shuffles[:, -1], original[:, -1])
    if np.any((shuffles == original).all(axis=1)):
        raise ValueError("Temporal control includes an unshuffled history.")
    settings = json.loads((STAGE / "controls/settings.json").read_text())
    if (settings["tokens_sha256"] != file_hash(STAGE / "controls/tokens.npz")
            or settings["probe_file_sha256"] != file_hash(STAGE / "runs/none_s0/probes.pt")):
        raise ValueError("Archived control scores or source probe hash differs.")
    rows = []
    keys = ("chance_hit", "copy_hit", "copy_iou", "encoder_hit", "encoder_iou",
            "shuffled_history_hit", "shuffled_history_iou")
    for key in keys:
        values = tokens[key][order]
        if values.ndim != 2 or values.shape[1] not in (1, 5):
            raise ValueError(f"Incorrect shape for control {key}: {values.shape}")
        check_values(values, key, (len(order), values.shape[1]))
        source, metric = key.rsplit("_", 1)
        rows.extend(metric_rows(DINO, "val", source, 0, metric, DINO.targets(values), groups, scenes))
    frozen = align_run(STAGE / "runs/none_s0/tokens.npz", labels, DINO)
    for metric in ("hit", "iou"):
        baseline = frozen[f"fresh_{metric}"]
        shuffled = DINO.targets(tokens[f"shuffled_history_{metric}"][order])
        rows.extend(metric_rows(DINO, "val", "frozen_ordered_history", 0, metric, baseline, groups, scenes))
        rows.extend(metric_rows(DINO, "val", "shuffled_minus_ordered_history", 0, metric,
                                shuffled - baseline, groups, scenes))
    return rows


def metric_index(rows):
    """Index pooled and single-seed scores by protocol, split, arm, seed, stratum, and metric."""
    return {(row["protocol"], row["split"], row["mode"], row["seed"], row["group"], row["metric"]): row
            for row in rows}


def comparison_tables(metrics, differences, protocols=PROTOCOLS):
    """Produce a compact per-arm comparison and a table of within-model paired treatment effects."""
    scores = metric_index(metrics)
    comparisons, effects = [], []
    for protocol in protocols:
        for mode in MODES:
            row = dict(model=protocol.model, protocol=protocol.label, raw_target_frames=protocol.raw_frames,
                       last_observed_raw_frame="s+14", mode=mode, seeds=3, native_error=protocol.native_error)
            for group in ("hidden", "strict", "visible"):
                for metric in ("fresh_hit", "fresh_iou"):
                    row[f"{group}_{metric}"] = scores[protocol.label, "val", mode, "mean", group, metric]["estimate"]
            for split in SPLITS:
                field = f"{split}_visible_native_error"
                row[field] = scores[protocol.label, split, mode, "mean", "visible", protocol.native_error]["estimate"]
            comparisons.append(row)
        for item in differences:
            if item["protocol"] != protocol.label or item["group"] == "valid":
                continue
            key = item["metric"]
            if key not in ("fresh_hit", "fresh_iou", protocol.native_error):
                continue
            if key == protocol.native_error and item["group"] != "visible":
                continue
            if item["split"] == "clean_val" and key != protocol.native_error:
                continue
            split, mode, seed, group = (item[k] for k in ("split", "mode", "seed", "group"))
            baseline = scores[protocol.label, split, "vanilla", seed, group, key]["estimate"]
            treatment = scores[protocol.label, split, mode, seed, group, key]["estimate"]
            np.testing.assert_allclose(item["estimate"], treatment - baseline, atol=1e-12, rtol=0)
            effects.append(dict(model=protocol.model, protocol=protocol.label, raw_target_frames=protocol.raw_frames,
                                last_observed_raw_frame="s+14", contrast=f"{mode} minus vanilla", seed=seed,
                                split=split, group=group, metric=key, vanilla=baseline, treatment=treatment,
                                difference=item["estimate"], scene_ci_low=item["scene_ci_low"],
                                scene_ci_high=item["scene_ci_high"], scored_targets=item["scored_targets"],
                                scored_clips=item["scored_clips"], scored_scenes=item["scored_scenes"]))
    return comparisons, effects


def verify_reference(comparisons):
    """Require recomputed full-horizon V-JEPA scores to reproduce the accepted comparison."""
    accepted = {row["predictor"]: row for row in read_table(JEPA / "analysis/formal/comparison.csv")
                if row["model"] == "V-JEPA"}
    for row in comparisons:
        if row["protocol"] == JEPA_ALL.label:
            fields = {f"{g}_fresh_{m}": f"{g}_{m}" for g in ("visible", "strict", "hidden") for m in ("hit", "iou")}
            fields.update(val_visible_native_error="visible_feature_l1", clean_val_visible_native_error="clean_feature_l1")
            for key, historic in fields.items():
                np.testing.assert_allclose(row[key], float(accepted[row["mode"]][historic]), atol=1e-10, rtol=0)


def verify_runtime(records, labels, environment):
    """Verify archived target isolation, visible-only teacher and readout fits, hardware and batch evidence."""
    boundary = json.loads((STAGE / "boundary.json").read_text())
    teacher = json.loads((STAGE / "teacher.json").read_text())
    visible_train = labels[DINO, "train"]["valid"] & (labels[DINO, "train"]["v"] > .8)
    if boundary["masked_future_change_max"] != 0 or not boundary["strict_state_loading"]:
        raise ValueError("Official predictor target isolation or checkpoint loading failed.")
    if not (0 <= boundary["observed_only_max"] < .0005 and 0 <= boundary["sdpa_fp32_max"] < .002):
        raise ValueError("Observed-only or accelerated predictor differs from the official interface.")
    if not boundary["official_pca_arrays_exact"]:
        raise ValueError("Official PCA compatibility check failed.")
    if "5070 Ti" not in environment["gpu"] or Path(environment["executable"]).parent.parent.name != "occluded_wm":
        raise ValueError("Formal GPU or environment identity differs.")
    if (teacher["fit"]["state_sha256"] != records[0]["teacher_sha256"]
            or teacher["fit"]["visible_frames"] != int(visible_train.sum())
            or teacher["fit"]["epochs"] != 6):
        raise ValueError("Frozen teacher signature, train-visible count or epoch total differs.")
    for record in records:
        folder = STAGE / "runs" / f"{record['mode']}_s{record['seed']}"
        fit = json.loads((folder / "complete.json").read_text())["fresh_fit"]
        if (fit["visible_frames"] != int(visible_train.sum()) or fit["epochs"] != 10
                or fit["seed"] != record["seed"] or not np.isfinite(fit["epoch_losses"]).all()):
            raise ValueError(f"Invalid fresh visible-only fit in {folder}")
        if record["first_update"] is not None:
            verify_first_objective(record, labels[DINO, "train"])
    snapshot = torch.load(STAGE / "teacher.pt", weights_only=True, map_location="cpu", mmap=True)
    if snapshot["fit"] != teacher["fit"] or state_hash(snapshot["state"]) != teacher["fit"]["state_sha256"]:
        raise ValueError("The frozen teacher checkpoint differs from its archived parameters or fit.")
    return {"boundary": boundary, "teacher_fit": teacher["fit"], "teacher_file_sha256": file_hash(STAGE / "teacher.pt"),
            "train_visible_readout_frames": int(visible_train.sum()), **feature_audit()}


def verify_first_objective(record, labels):
    """Recheck first-update selected counts and the native and location contributions against compact labels."""
    first = record["first_update"]
    indices = first["indices"]
    valid = labels["valid"][indices, -1]
    hidden = valid & (labels["v"][indices, -1] < .2)
    selected = {"vanilla": 0, "perm": int(hidden.sum()), "perm_all": int(valid.sum())}[record["mode"]]
    if (selected, int(hidden.sum())) != (first["selected_count"], first["hidden_count"]):
        raise ValueError("First-update location selection does not agree with the forecast labels.")
    native, location = first["native_loss"], first["weighted_location_loss"]
    gradient = first["location_gradient_at_prediction_norm"]
    np.testing.assert_allclose(first["loss"], native + location, atol=1e-6, rtol=1e-5)
    if not np.isfinite(native) or native <= 0:
        raise ValueError("Invalid native first-update contribution.")
    if selected:
        if not np.isfinite([location, gradient]).all() or min(location, gradient) <= 0:
            raise ValueError("First-update location supervision lacks a finite nonzero contribution.")
    elif location != 0 or gradient is not None:
        raise ValueError("An unsupervised first update reports location supervision.")


def feature_audit():
    """Verify framewise encoding tolerances and the independent all-frame mask reconstruction audit."""
    cache = json.loads((STAGE / "cache/train/metadata.json").read_text())
    measured = cache["order_audit"]
    differences = [measured["reversed_max_absolute_error"], measured["separate_context_and_future_max_absolute_error"]]
    if not np.isfinite(differences).all() or min(differences) < 0 or max(differences) > measured["absolute_tolerance"]:
        raise ValueError("Framewise encoder history-order or separate-future checks failed.")
    path = ANALYSIS / "frame_label_reconstruction_audit.json"
    reconstruction = json.loads(path.read_text())
    if (not reconstruction["passed"] or reconstruction["clips_checked"] != 1451
            or reconstruction["frames_checked"] != 7255
            or file_hash(ANALYSIS / "audit_frame_labels.py") != reconstruction["script_sha256"]):
        raise ValueError("Independent all-frame mask reconstruction audit does not match the formal cohort.")
    for split in EXPECTED:
        split_report = reconstruction["splits"][split]
        if (not split_report["passed"] or not all(split_report["input_fingerprint_matches"].values())
                or any(split_report["mismatched_clip_rows_by_field"].values())
                or file_hash(STAGE / "cache" / split / "labels.npz") != split_report["cached_labels_sha256"]):
            raise ValueError(f"Independent mask reconstruction or input digest differs on {split}")
    return {"encoder_order_audit": measured, "frame_label_reconstruction_audit": reconstruction,
            "frame_label_reconstruction_audit_sha256": file_hash(path)}


def matched_horizon_membership(labels):
    """Count targets shared across or unique to single-frame and first-tubelet visibility groups."""
    single = visibility_groups(labels[DINO, "val"], DINO)
    paired = visibility_groups(labels[JEPA_FIRST, "val"], JEPA_FIRST)
    return {key: {"both": int((mask & paired[key]).sum()), "dino_only": int((mask & ~paired[key]).sum()),
                  "jepa_only": int((~mask & paired[key]).sum())} for key, mask in single.items()}


def resource_table(records, environment):
    """Expose actual per-arm update counts, data coverage and CUDA memory peaks in MiB."""
    for record in records:
        first = record["first_update"] or {}
        yield dict(mode=record["mode"], seed=record["seed"], gpu=environment["gpu"],
                   gpu_total_mib=environment["gpu_total_mib"], microbatch=record["microbatch"],
                   accumulation_steps=record["accumulation_steps"], effective_batch=record["effective_batch"],
                   optimizer_steps=record["steps"], unique_predictor_training_clips=record["predictor_training_coverage"]["unique_clips_used"],
                   first_update_loss=first.get("loss"), first_update_grad_norm=first.get("grad_norm"),
                   first_update_peak_allocated_mib=first.get("allocated_mib"), first_update_peak_reserved_mib=first.get("reserved_mib"),
                   run_peak_allocated_mib=record["peak_allocated_mib"], run_peak_reserved_mib=record["peak_reserved_mib"])


def main():
    """Audit complete runs before publishing paired formal tables, control results, and technical evidence."""
    labels, scenes, counts, manifests = cohort_evidence()
    records = verify_training()
    environment = STAGE / "environment.json"
    environment_details = json.loads(environment.read_text(encoding="utf-8"))
    runtime_audit = verify_runtime(records, labels, environment_details)
    metrics, differences = [], []
    for protocol in PROTOCOLS:
        for split in SPLITS:
            rows, contrasts = summarize_protocol(protocol, split, labels[protocol, split], scenes[split])
            metrics.extend(rows)
            differences.extend(contrasts)
    controls = control_table(labels[DINO, "val"], scenes["val"])
    comparisons, effects = comparison_tables(metrics, differences)
    verify_reference(comparisons)
    audit = dict(status="passed", model=DINO.model, manifests=manifests, completed_runs=len(records),
                 records=records, controls_sha256=file_hash(STAGE / "controls/tokens.npz"),
                 environment=environment_details, environment_sha256=file_hash(environment),
                 **runtime_audit, first_horizon_visibility_membership=matched_horizon_membership(labels),
                 raw_offsets_relative_to_clip_start=OFFSETS.tolist(), last_observed_offset=14,
                 dino_horizon_raw_frames=4, jepa_first_future_raw_offsets=[16, 18],
                 validity="DINO uses positive amodal area at target. JEPA requires positive area in both frames.",
                 visibility="Single-frame visible fraction for DINO and mean fraction of two frames for JEPA.",
                 groups="All strata require valid targets. Hidden <0.2, strict <0.05, visible >0.8. Strict is a subset of hidden.",
                 query_selection="Clip selection uses first-tubelet mean visibility from the JEPA manifest. "
                                 "At DINO's first single frame, 78 train and 10 validation query targets have "
                                 "visibility at or below 0.8. Their amodal query masks are nonempty.",
                 bootstrap="Percentile 95% CI, 2000 full-scene resamples, RNG seed 0, target-weighted. "
                           "The three fixed paired seeds are averaged at each target before resampling.",
                 native_error="DINO uses native SmoothL1. V-JEPA uses latent L1. Compare changes within model and horizon.",
                 controls="Chance is the fraction of common-grid cells with occupancy above 0.25. Mask copying uses the "
                          "latest valid visible observed mask. DINO encodes frames separately. Its target-frame encoder "
                          "readout is a diagnostic that uses future RGB. The shuffled predictor uses the seed-zero frozen "
                          "predictor and fresh probe, permutes the first three observations, and retains the latest "
                          "observation and original query.",
                 checks=["Compact target IDs, timestamps, visibility and validity", "Disjoint train and validation scenes",
                         "Matched forecast targets and metric ranges", "Four arms at each of three paired seeds",
                         "Artifact hashes and update evidence", "Shared initialization, teacher and within-seed orders",
                         "Full-horizon V-JEPA pooled means reproduce the accepted comparison"])
    TABLES.mkdir(parents=True, exist_ok=True)
    paired_rows = [{"contrast": f"{row['mode']} minus vanilla", **row} for row in differences]
    for name, rows in (("cohort_counts", counts), ("metrics", metrics), ("paired_by_scene", paired_rows),
                       ("controls", controls), ("comparison", comparisons), ("cross_model_effects", effects),
                       ("run_resources", list(resource_table(records, environment_details)))):
        write_table(TABLES / f"{name}.csv", rows)
    write_json(TABLES / "technical_audit.json", audit)
    print(f"Verified {len(records)} DINO-Foresight runs. Formal tables: {TABLES}", flush=True)


if __name__ == "__main__":
    main()
