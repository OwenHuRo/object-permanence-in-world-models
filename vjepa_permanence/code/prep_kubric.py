"""Pull a compact subset of TCOW's Kubric Random data straight out of the remote zips.

Per video we keep only: RGB (resized to 256x256), and for "occlusion candidate"
objects their amodal (x-ray) masks and per-frame visibility fraction.
Output: <out>/<vid>.npz with
  rgb   uint8 (T,256,256,3)
  amodal bool (K,T,128,128)   amodal masks of candidate objects
  vis   float32 (K,T)         visible_pixels / amodal_pixels
  ids   int (K,)              instance ids (seg value)
  area  int32 (K,T)           amodal pixel area at 480x360 (0 = out of frame)
Usage: python prep_kubric.py --zip URL --out DIR --max N --workers 16
"""
import argparse, io, json, os, re, struct, sys, zlib, collections, tempfile
from concurrent.futures import ThreadPoolExecutor
import numpy as np, requests, cv2
from PIL import Image
from remotezip import RemoteZip

S = requests.Session()
S.mount("https://", requests.adapters.HTTPAdapter(pool_connections=64, pool_maxsize=64, max_retries=5))


def fetch(url, zi):
    """Fetch and decompress one member using a single range request."""
    start = zi.header_offset
    end = start + 30 + len(zi.filename.encode()) + 1024 + zi.compress_size
    for attempt in range(5):
        try:
            r = S.get(url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
            b = r.content
            n, e = struct.unpack("<HH", b[26:30])
            data = b[30 + n + e: 30 + n + e + zi.compress_size]
            if zi.compress_type == 0:
                return data
            return zlib.decompressobj(-15).decompress(data)
        except Exception as ex:  # noqa
            err = ex
    raise err


def png(url, zi):
    return np.array(Image.open(io.BytesIO(fetch(url, zi))))


def process(url, vid, members, out):
    dst = os.path.join(out, vid.split("/")[-1] + ".npz")
    if os.path.exists(dst):
        return "skip"
    m = {zi.filename[len(vid) + 1:]: zi for zi in members}
    jkey = [k for k in m if k.endswith(".json") and "/" not in k][0]
    meta = json.loads(fetch(url, m[jkey]))
    T = meta["scene"]["num_frames"]
    pfx = jkey[: -len(".json")]
    fdir = "frames_" + re.search(r"(p\d+_v\d+)", jkey).group(1)
    # candidates: well visible early, strongly hidden later (visibility = visible px count)
    cands = []
    for i, inst in enumerate(meta["instances"]):
        v = np.array(inst["visibility"], dtype=float)
        if v[:8].max() > 150 and v[8:].min() < 0.2 * v[:8].max():
            cands.append(i)
    if not cands:
        return "nocand"
    # rgb from mp4
    raw = fetch(url, m[pfx.split("/")[-1] + "_rgb.mp4"])
    with tempfile.NamedTemporaryFile(suffix=".mp4") as f:
        f.write(raw); f.flush()
        cap = cv2.VideoCapture(f.name); frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(cv2.resize(fr[:, :, ::-1], (256, 256), interpolation=cv2.INTER_AREA))
    rgb = np.stack(frames)[:T]
    seg = np.stack([png(url, m[f"{fdir}/segmentation_{t:05d}.png"]) for t in range(T)])  # (T,H,W) visible ids
    amod, vis, ids, areas = [], [], [], []
    for i in cands:
        key0 = f"{fdir}/divided_segmentation_{i:03d}_00000.png"
        if key0 not in m:
            continue
        a = np.stack([png(url, m[f"{fdir}/divided_segmentation_{i:03d}_{t:05d}.png"]) for t in range(T)]) > 0
        sid = i + 1
        visible = (seg == sid) & a
        area = a.reshape(T, -1).sum(1)
        vf = visible.reshape(T, -1).sum(1) / np.maximum(area, 1)
        vf[area == 0] = 0.0
        a128 = np.stack([cv2.resize(x.astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST) for x in a]).astype(bool)
        amod.append(a128); vis.append(vf.astype(np.float32)); ids.append(sid); areas.append(area.astype(np.int32))
    if not amod:
        return "nocand"
    tmp = dst[:-4] + ".tmp.npz"
    np.savez_compressed(tmp, rgb=rgb, amodal=np.stack(amod), vis=np.stack(vis), ids=np.array(ids), area=np.stack(areas))
    os.replace(tmp, dst)
    return "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip"); ap.add_argument("--out"); ap.add_argument("--max", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with RemoteZip(a.zip) as z:
        il = z.infolist()
    groups = collections.defaultdict(list)
    for zi in il:
        parts = zi.filename.split("/")
        if len(parts) >= 3 and parts[1].startswith("kubcon"):
            groups["/".join(parts[:2])].append(zi)
    vids = sorted(groups)[: a.max]
    print(len(vids), "videos", flush=True)
    stats = collections.Counter()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(process, a.zip, v, groups[v], a.out): v for v in vids}
        for k, f in enumerate(futs):
            try:
                stats[f.result()] += 1
            except Exception as e:  # noqa
                stats["err"] += 1; print("ERR", futs[f], repr(e), flush=True)
            if k % 20 == 0:
                print(k, dict(stats), flush=True)
    print("done", dict(stats))


if __name__ == "__main__":
    main()
