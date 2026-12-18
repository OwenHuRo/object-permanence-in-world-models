"""Fetch the Kubric scene metadata that prep_kubric.py drops: per-frame 3D object trajectories and the camera.

For every prepared video in $ROOT/data/kubric/<split>/<vid>.npz this reads only the scene's metadata JSON from the
official TCOW zip (one HTTP range request per scene) and writes $ROOT/data/kubric_meta/<split>/<vid>.npz:
  fps        int         frame rate (12)
  cam_pos    (T,3)       camera position, world frame (the camera moves in most scenes)
  cam_quat   (T,4)       camera-to-world rotation, (w,x,y,z), Blender camera axes (x right, y up, looks down -z)
  K          (3,3)       intrinsics in Kubric's convention (u = K p_cam, divided by its third entry; u,v in [0,1])
  pos        (I,T,3)     object centre, world frame, metres; I = all instances, indexed like metadata["instances"]
  vel        (I,T,3)     object velocity from the simulator, world frame, m/s
  img        (I,T,2)     projected centre in normalised image coordinates (u right, v down)
  diam       (I,)        object axis diameter, metres
The prepared npz stores ids = instance index + 1, so object k of a clip is instance ids[k] - 1 here.
Usage: python vel_meta.py --splits train,val [--workers 16]
"""
import argparse, collections, glob, json, os, re
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from remotezip import RemoteZip
from prep_kubric import fetch

ZIPS = "https://tri-ml-public.s3.amazonaws.com/datasets/tcow"
# scene-number ranges of the official zips (inclusive); scenes 1000-2999 (the holdout) are not in a public zip
RANGES = [(0, 999, "train_0000_0999"), (3000, 3599, "train_3000_3599"),
          (3600, 3799, "val_3600_3799"), (3800, 3999, "test_3800_3999")]


def zip_for(vid):
    n = int(re.search(r"scn(\d+)", vid).group(1))
    for lo, hi, name in RANGES:
        if lo <= n <= hi:
            return f"{ZIPS}/{name}.zip"
    raise ValueError(vid)


def compact(meta):
    inst = meta["instances"]
    return dict(fps=np.int32(meta["scene"]["frame_rate"]),
                cam_pos=np.array(meta["camera"]["positions"], np.float32),
                cam_quat=np.array(meta["camera"]["quaternions"], np.float32),
                K=np.array(meta["camera"]["K"], np.float32),
                pos=np.array([i["positions"] for i in inst], np.float32),
                vel=np.array([i["velocities"] for i in inst], np.float32),
                img=np.array([i["image_positions"] for i in inst], np.float32),
                diam=np.array([i.get("axis_diameter", np.nan) for i in inst], np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--root", default=os.environ.get("ROOT", "."))
    ap.add_argument("--workers", type=int, default=16)
    a = ap.parse_args()
    for split in a.splits.split(","):
        vids = sorted(os.path.basename(f)[:-4] for f in glob.glob(f"{a.root}/data/kubric/{split}/*.npz")
                      if not f.endswith(".tmp.npz"))
        out = f"{a.root}/data/kubric_meta/{split}"
        os.makedirs(out, exist_ok=True)
        todo = [v for v in vids if not os.path.exists(f"{out}/{v}.npz")]
        print(f"{split}: {len(vids)} videos, {len(todo)} to fetch", flush=True)
        byzip = collections.defaultdict(list)
        for v in todo:
            byzip[zip_for(v)].append(v)
        for url, vs in byzip.items():
            with RemoteZip(url) as z:
                il = {zi.filename: zi for zi in z.infolist()}
            # the scene JSON sits directly in the scene folder, as prep_kubric.py reads it
            want = {}
            for name, zi in il.items():
                parts = name.split("/")
                if len(parts) == 3 and parts[2].endswith(".json") and parts[1] in vs and parts[1] not in want:
                    want[parts[1]] = zi

            def one(v):
                if v not in want:
                    return "missing"
                np.savez(f"{out}/{v}.npz", **compact(json.loads(fetch(url, want[v]))))
                return "ok"

            with ThreadPoolExecutor(a.workers) as ex:
                stats = collections.Counter(ex.map(one, vs))
            print(f"  {os.path.basename(url)}: {dict(stats)}", flush=True)


if __name__ == "__main__":
    main()
