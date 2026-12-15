"""Constant-velocity baseline for hidden-target localization on TCOW Kubric Random.

Copy carries the last visible amodal mask forward unchanged. This baseline slides that mask
along the image-plane velocity of its centroid, fitted over the last two or three visible tokens.
It is scored on exactly the target times, token grid and metrics of `forecasts.csv.gz`, so its
rates can sit next to Copy, Vanilla, Perm and Perm-all in the same rows.

Labels follow vjepa_permanence/code/common.py: a clip is 16 raw frames at stride 2 from `start`,
grouped into 8 tokens of two frames. A token's soft occupancy is the mean of its two 128 x 128
amodal masks, pooled to 16 x 16 for Hit (argmax cell has > 25% target occupancy) and to 64 x 64
(> 0.5) for IoU. A token is visible when v > 0.8 and the target is in frame in both frames.

With zero velocity the prediction is exactly Copy, and the script checks that it reproduces the
archived Copy Hit and IoU before writing anything.

Masks are not stored in the repository. `fetch` reads only the segmentation PNGs it needs from
the public TCOW zips with HTTP range requests (no videos) into --cache, outside the repository.

    python occlusion_motion_analysis/constant_velocity.py fetch --split Validation
    python occlusion_motion_analysis/constant_velocity.py score --split Validation
"""

import argparse
import csv
import gzip
import io
import json
import struct
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA, RESULTS = ROOT / "data", ROOT / "results"
BUCKET = "https://tri-ml-public.s3.amazonaws.com/datasets/tcow"
ZIPS = {"Validation": ["val_3600_3799"], "Test": ["test_3800_3999"],
        "Holdout": ["train_1000_1999", "train_2000_2999"]}
COHORTS = {"Validation": ["V-JEPA 2", "V-JEPA 1"], "Holdout": ["V-JEPA 1"], "Test": ["V-JEPA 1"]}
NF, TUB, NT, GRID = 16, 2, 8, 16
TUNED = ("vanilla", "perm", "perm_all")
SESSION = requests.Session()
SESSION.mount("https://", requests.adapters.HTTPAdapter(pool_connections=32, pool_maxsize=32, max_retries=5))


# ---------------------------------------------------------------- remote zip access
def get_range(url, start, end):
    """Bytes start..end inclusive."""
    reply = SESSION.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=300)
    reply.raise_for_status()
    return reply.content


def central_directory(url, keep):
    """Read the (ZIP64) central directory and return {name: (local offset, size, method)} for kept names."""
    size = int(SESSION.head(url, timeout=60).headers["Content-Length"])
    tail = get_range(url, size - 65536, size - 1)
    eocd = tail.rfind(b"PK\x05\x06")
    cd_size, cd_offset = struct.unpack("<II", tail[eocd + 12:eocd + 20])
    locator = tail.rfind(b"PK\x06\x07", 0, eocd)
    if locator >= 0:
        record = get_range(url, *(lambda o: (o, o + 55))(struct.unpack("<Q", tail[locator + 8:locator + 16])[0]))
        cd_size, cd_offset = struct.unpack("<QQ", record[40:56])
    blob = get_range(url, cd_offset, cd_offset + cd_size - 1)
    entries, pos = {}, 0
    while pos + 46 <= len(blob) and blob[pos:pos + 4] == b"PK\x01\x02":
        method, = struct.unpack("<H", blob[pos + 10:pos + 12])
        csize, usize, nlen, xlen, clen = struct.unpack("<IIHHH", blob[pos + 20:pos + 34])
        offset, = struct.unpack("<I", blob[pos + 42:pos + 46])
        name = blob[pos + 46:pos + 46 + nlen].decode()
        if keep(name):
            extra = blob[pos + 46 + nlen:pos + 46 + nlen + xlen]
            x = 0
            while x + 4 <= len(extra):
                tag, length = struct.unpack("<HH", extra[x:x + 4])
                if tag == 1:
                    fields, f = extra[x + 4:x + 4 + length], 0
                    if usize == 0xFFFFFFFF:
                        f += 8
                    if csize == 0xFFFFFFFF:
                        csize, = struct.unpack("<Q", fields[f:f + 8]); f += 8
                    if offset == 0xFFFFFFFF:
                        offset, = struct.unpack("<Q", fields[f:f + 8])
                x += 4 + length
            entries[name] = (offset, csize, method)
        pos += 46 + nlen + xlen + clen
    return entries


def member(url, entry):
    """Fetch and inflate one member with a single range request."""
    offset, csize, method = entry
    raw = get_range(url, offset, offset + 30 + 1024 + csize)
    nlen, xlen = struct.unpack("<HH", raw[26:30])
    data = raw[30 + nlen + xlen:30 + nlen + xlen + csize]
    return data if method == 0 else zlib.decompressobj(-15).decompress(data)


def png(url, entry):
    return np.array(Image.open(io.BytesIO(member(url, entry))))


# ---------------------------------------------------------------- inputs
def read_csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def clips_for(split):
    """Clips that have at least one scored target time in this split."""
    scored = {row["clip_id"] for row in read_csv(DATA / "forecasts.csv.gz") if row["split"] == split}
    return [row for row in read_csv(DATA / "clips.csv") if row["split"] == split and row["clip_id"] in scored]


def frames_of(clip):
    return int(clip["start"]) + np.arange(0, NF * TUB, 2)


def nearest128(mask):
    """Downsample like cv2.resize(..., INTER_NEAREST), which prep_kubric.py used: source index floor(i * scale)."""
    h, w = mask.shape
    rows = np.minimum((np.arange(128) * (h / 128)).astype(int), h - 1)
    cols = np.minimum((np.arange(128) * (w / 128)).astype(int), w - 1)
    return mask[rows][:, cols]


def fetch_clip(url, entries, clip, out):
    """Store amodal masks (128 x 128), visible fraction and full-resolution area for the 16 sampled frames."""
    dst = out / f"{clip['clip_id']}.npz"
    if dst.exists() and int(np.load(dst).get("resize", 0)) == 1:
        return "skip"
    scene, index = clip["scene"], int(clip["instance_id"]) - 1   # instance_id is the segmentation value
    prefix = next(n.rsplit("/", 2)[0] for n in entries if f"/{scene}/frames_p0_v0/" in n)
    amodal, vis, area = [], [], []
    for t in frames_of(clip):
        seg = png(url, entries[f"{prefix}/frames_p0_v0/segmentation_{t:05d}.png"])
        mask = png(url, entries[f"{prefix}/frames_p0_v0/divided_segmentation_{index:03d}_{t:05d}.png"]) > 0
        if mask.ndim == 3:
            mask = mask.any(-1)
        seg = seg[..., 0] if seg.ndim == 3 else seg
        pixels = int(mask.sum())
        area.append(pixels)
        vis.append(float(((seg == index + 1) & mask).sum()) / pixels if pixels else 0.0)
        amodal.append(nearest128(mask))
    np.savez_compressed(dst, resize=1, instance_id=int(clip["instance_id"]), amodal=np.stack(amodal), vis=np.float32(vis), area=np.int32(area))
    return "ok"


def fetch(split, cache, workers):
    clips = clips_for(split)
    out = cache / split
    out.mkdir(parents=True, exist_ok=True)
    scenes = {c["scene"] for c in clips}
    by_zip = defaultdict(list)
    for name in ZIPS[split]:
        lo, hi = (int(x) for x in name.split("_")[1:])
        by_zip[name] = [c for c in clips if lo <= int(c["scene"][-5:]) <= hi]
    stats = defaultdict(int)
    for name, todo in by_zip.items():
        url = f"{BUCKET}/{name}.zip"
        index_file = cache / f"{name}.index.json"
        if index_file.exists():
            entries = json.loads(index_file.read_text())
        else:
            print(f"reading central directory of {name}.zip", flush=True)
            entries = central_directory(url, lambda n: "segmentation_" in n and any(f"/{s}/" in n for s in scenes))
            index_file.write_text(json.dumps(entries))
        print(f"{name}: {len(todo)} clips, {len(entries)} indexed members", flush=True)
        with ThreadPoolExecutor(workers) as pool:
            for k, status in enumerate(pool.map(lambda c: fetch_clip(url, entries, c, out), todo)):
                stats[status] += 1
                if k % 50 == 0:
                    print(f"  {k}/{len(todo)} {dict(stats)}", flush=True)
    print("done", dict(stats))


# ---------------------------------------------------------------- labels and predictions
def pool(x, size):
    """Mean-pool (..., 128, 128) to (..., size, size)."""
    f = 128 // size
    return x.reshape(*x.shape[:-2], size, f, size, f).mean((-3, -1))


def tokens(record):
    """Per-token soft amodal mask (NT,128,128), v (NT,) and validity (NT,), as in common.tokens_from_masks."""
    a = record["amodal"].astype(np.float32).reshape(NT, TUB, 128, 128).mean(1)
    v = record["vis"].reshape(NT, TUB).mean(1)
    valid = (record["area"] > 0).reshape(NT, TUB).all(1)
    return a, v, valid


def centroid(mask):
    total = mask.sum()
    ys, xs = np.indices(mask.shape)
    return np.array([(ys * mask).sum() / total, (xs * mask).sum() / total])


def shift(mask, dy, dx):
    """Translate by whole pixels with zero fill."""
    out = np.zeros_like(mask)
    h, w = mask.shape
    if abs(dy) >= h or abs(dx) >= w:
        return out
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        mask[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def predict(a, v, valid, t, history):
    """Mask at token t from the visible tokens before or at t; history=0 is Copy."""
    anchors = [s for s in range(t + 1) if v[s] > 0.8 and valid[s]]
    if not anchors:
        return None
    last = anchors[-1]
    used = anchors[-history:] if history else [last]
    if len(used) < 2:
        return a[last]
    times = np.array(used, float)
    centers = np.stack([centroid(a[s]) for s in used])
    velocity = np.polyfit(times, centers, 1)[0]          # pixels per token, (dy, dx)
    dy, dx = np.rint(velocity * (t - last)).astype(int)
    return shift(a[last], int(dy), int(dx))


def score(prediction, a_t):
    """Hit on the 16 x 16 grid and IoU on 64 x 64, as hit16 / iou64 and copy_forward."""
    if prediction is None:
        return 0.0, 0.0
    y = pool(a_t, GRID)
    hit = float(y.flat[int(np.argmax(pool(prediction, GRID)))] > 0.25)
    p64, y64 = pool(prediction, 64) > 0.5, pool(a_t, 64) > 0.5
    return hit, float((p64 & y64).sum() / max((p64 | y64).sum(), 1))


# ---------------------------------------------------------------- scoring
def hidden_run_length(v, valid, t):
    """Length in tokens of the hidden run containing t within the clip (truncated at the clip edges)."""
    hidden = (v < 0.2) & valid
    lo = hi = t
    while lo > 0 and hidden[lo - 1]:
        lo -= 1
    while hi < NT - 1 and hidden[hi + 1]:
        hi += 1
    return hi - lo + 1, lo == 0 or hi == NT - 1


def evaluate(split, cache, histories):
    clips = {c["clip_id"]: c for c in clips_for(split)}
    rows = [r for r in read_csv(DATA / "forecasts.csv.gz") if r["split"] == split]
    labels, missing = {}, []
    for clip_id, clip in clips.items():
        path = cache / split / f"{clip_id}.npz"
        if path.exists():
            labels[clip_id] = tokens(np.load(path))
        else:
            missing.append(clip_id)
    if missing:
        raise SystemExit(f"{len(missing)} of {len(clips)} clips lack masks in {cache / split}; run fetch first")
    scored, mismatches = [], 0
    for row in rows:
        a, v, valid = labels[row["clip_id"]]
        t = (int(row["left"]) - int(clips[row["clip_id"]]["start"])) // 4
        record = dict(row, token=t)
        for h in (0, *histories):
            name = "copy_re" if h == 0 else f"cv{h}"
            record[f"{name}_hit"], record[f"{name}_iou"] = score(predict(a, v, valid, t, h), a[t])
        mismatches += record["copy_re_hit"] != float(row["copy_hit_0"])
        record["run"], record["truncated"] = hidden_run_length(v, valid, t)
        scored.append(record)
    return scored, mismatches


def tuned(rows, method, metric):
    """Seed-averaged rate for a tuned method: mean over times within a seed, then over seeds."""
    return float(np.mean([np.mean([float(r[f"{method}_{metric}_{s}"]) for r in rows]) for s in range(3)]))


def summarize(scored, histories):
    methods = ["copy", *[f"cv{h}" for h in histories], *TUNED]
    out = []
    keys = defaultdict(list)
    for r in scored:
        for group in ("Mixed", r["prefix_motion"]):
            for by, value in (("all", "All"), ("age", r["age"]), ("run_tokens", str(r["run"]))):
                keys[r["model"], group, by, value].append(r)
    for (model, group, by, value), rows in sorted(keys.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2],
                                                                                  int(kv[0][3]) if kv[0][3].isdigit() else -1)):
        record = dict(model=model, split=rows[0]["split"], group=group, by=by, value=value, times=len(rows))
        for m in methods:
            for metric in ("hit", "iou"):
                if m in TUNED:
                    record[f"{m}_{metric}"] = tuned(rows, m, metric)
                else:
                    key = f"copy_{metric}_0" if m == "copy" else f"{m}_{metric}"
                    record[f"{m}_{metric}"] = float(np.mean([float(r[key]) for r in rows]))
        out.append(record)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["fetch", "score"])
    ap.add_argument("--split", default="Validation", choices=list(ZIPS))
    ap.add_argument("--cache", type=Path, default=Path.home() / "datasets/tcow/kubric_random/cv_masks")
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    histories = (2, 3)
    if a.action == "fetch":
        fetch(a.split, a.cache, a.workers)
        return
    scored, mismatches = evaluate(a.split, a.cache, histories)
    print(f"{len(scored)} target times; recomputed Copy Hit differs from the archive on {mismatches}")
    if mismatches:
        raise SystemExit("Labels do not reproduce the archived Copy baseline; not writing results")
    table = summarize(scored, histories)
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"constant_velocity_{a.split.lower()}.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)
    for r in table:
        if r["by"] == "all":
            print(f"{r['model']:9s} {r['group']:6s} n={r['times']:5d}  copy {r['copy_hit']:.2%}  "
                  + "  ".join(f"cv{h} {r[f'cv{h}_hit']:.2%}" for h in histories)
                  + f"  vanilla {r['vanilla_hit']:.2%}  perm {r['perm_hit']:.2%}  perm_all {r['perm_all_hit']:.2%}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
