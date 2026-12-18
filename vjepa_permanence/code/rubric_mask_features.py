"""Per-keyframe Rubric mask features, to join with real.json records on (video, frame).
Run where the Rubric data lives (EC2: ~/perm/data/rubric; laptop: ~/datasets/tcow/rubric):
  python rubric_mask_features.py --rubric ~/datasets/tcow/rubric --out ../../results/perm_vs_vanilla_per_video/mask_feats.json
Imports rubric.py from this folder (which needs cv2). No GPU, no model."""
import argparse, json, numpy as np, rubric

ap = argparse.ArgumentParser(); ap.add_argument("--rubric", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
out = []
for v in rubric.list_videos(a.rubric):
    q = [x for x in v["anns"] if x[1] == "query"][0]; qm = rubric.read_mask(q[2])
    ys, xs = np.nonzero(qm); qc = (ys.mean() / qm.shape[0], xs.mean() / qm.shape[1]) if len(ys) else (np.nan, np.nan)
    hidden = [x for x in v["anns"] if x[0] > q[0] and x[1] in ("occl", "contoccl", "cont")]
    snitch = [x[0] for x in v["anns"] if x[0] > q[0] and x[1] == "snitch"]
    for fr, kind, p in hidden:
        m = rubric.read_mask(p)
        if m.shape != qm.shape: continue
        nxt = [s for s in snitch if s > fr]
        out.append(dict(video=v["name"], frame=fr, kind=kind,
            object_area=float(qm.mean()),                                   # target size at query frame (fraction of image)
            occluder_area=float(m.mean()),
            frac_footprint_covered=float((qm & m).sum() / max(qm.sum(), 1)),  # share of the query-frame object footprint under the occluder
            occluder_centroid_shift=float(np.hypot(*(np.array(np.nonzero(m)).mean(1) / np.array(m.shape) - qc))) if m.any() else None,  # how far the occluder sits from where the target started
            frames_since_query=fr - q[0],
            frames_until_reappear=(min(nxt) - fr) if nxt else None,
            n_frames=rubric.num_frames(v)))
json.dump(out, open(a.out, "w"), indent=1); print(len(out), "keyframes")
