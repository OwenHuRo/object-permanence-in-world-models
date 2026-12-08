"""Loader for TCOW's real-world Rubric benchmark (Office, Cup Games, DAVIS/YT-VOS).

Annotation semantics (checked visually):
  *_<f>_query.png     target visible at frame f (the query)
  *_<f>_occl.png      target fully hidden at frame f; mask = the occluder
  *_<f>_contoccl.png  target hidden inside a container; mask = the container
  *_<f>_cont.png      container mask (target inside)
  *_<f>_snitch.png    target visible again (reappearance) at frame f
"""
import glob, os, re
import numpy as np, cv2
from PIL import Image

KIND = re.compile(r"_(\d+)_(query|occl|contoccl|cont|snitch)\.png$")


def read_mask(p):
    a = np.array(Image.open(p))
    a = a.max(-1) if a.ndim == 3 else a
    return a > 40


def list_videos(root):
    vids = []
    # mp4-based (office, cup games)
    for mp4 in sorted(glob.glob(f"{root}/**/*.mp4", recursive=True)):
        base = mp4[:-4]
        anns = []
        for p in glob.glob(base + "_*.png"):
            m = KIND.search(p[len(base):])
            if m and not re.search(r"_\d+_", os.path.basename(p)[len(os.path.basename(base)):].replace(m.group(0), "")):
                anns.append((int(m.group(1)), m.group(2), p))
        if any(k == "query" for _, k, _ in anns):
            vids.append(dict(name=os.path.relpath(base, root), src=mp4, kind="mp4", anns=sorted(anns)))
    # jpg-folder based (davis / ytvos): 00012.jpg + 00012_query.png
    for d in sorted(set(os.path.dirname(p) for p in glob.glob(f"{root}/**/*.jpg", recursive=True))):
        anns = []
        for p in glob.glob(d + "/*.png"):
            m = re.match(r"(\d+)_(query|occl|contoccl|cont|snitch)\.png$", os.path.basename(p))
            if m:
                anns.append((int(m.group(1)), m.group(2), p))
        if any(k == "query" for _, k, _ in anns):
            vids.append(dict(name=os.path.relpath(d, root), src=d, kind="jpg", anns=sorted(anns)))
    return vids


def read_frames(v, idx, size=256):
    out = []
    if v["kind"] == "mp4":
        cap = cv2.VideoCapture(v["src"])
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(i, n - 1)); ok, fr = cap.read()
            out.append(cv2.resize(fr[:, :, ::-1], (size, size), interpolation=cv2.INTER_AREA))
    else:
        files = sorted(glob.glob(v["src"] + "/*.jpg"))
        for i in idx:
            fr = cv2.imread(files[min(i, len(files) - 1)])
            out.append(cv2.resize(fr[:, :, ::-1], (size, size), interpolation=cv2.INTER_AREA))
    return np.stack(out)


def num_frames(v):
    if v["kind"] == "mp4":
        return int(cv2.VideoCapture(v["src"]).get(cv2.CAP_PROP_FRAME_COUNT))
    return len(glob.glob(v["src"] + "/*.jpg"))
