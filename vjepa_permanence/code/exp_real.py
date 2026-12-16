"""Exp 2: zero-shot sim->real evaluation of Kubric-trained permanence probes on TCOW's Rubric videos.

For each video: 16 frames spanning [query frame, last annotated frame]; token 0 holds the query mask.
Metrics per annotated keyframe:
  hidden (occl / contoccl / cont): HIT = probe's argmax patch lies inside the occluder/container mask;
                                   MASS = fraction of predicted probability mass inside that mask.
                                   CHANCE = occluder area fraction (a random patch hitting it).
  reappear (snitch):               IoU of thresholded probe map with the target mask (64x64).
Baselines: copy-forward of the query mask (its centroid / its mask).
"""
import argparse, json, os
import numpy as np, torch, torch.nn.functional as F
from common import *
import rubric


def ds(mask, n):
    return F.adaptive_avg_pool2d(torch.as_tensor(mask, dtype=torch.float32)[None, None], n)[0, 0]


@torch.no_grad()
def run(model, probes, vids, sources, ft_pred=None):
    rec = []
    for v in vids:
        anns = v["anns"]
        q = [a for a in anns if a[1] == "query"][0]
        later = [a for a in anns if a[0] > q[0] and a[1] != "query"]
        if not later:
            continue
        f0, f1 = q[0], max(a[0] for a in later)
        idx = np.round(np.linspace(f0, f1, NF)).astype(int)
        rgb = torch.as_tensor(rubric.read_frames(v, idx))[None]
        feats = {}
        feats["enc"] = model.encode(rgb)
        B = 1
        feats["single"] = model.encode(rgb.view(NT, TUB, *rgb.shape[2:])).view(1, NT, GRID, GRID, -1)
        enc_ctx, pred = model.predict_noleak(rgb)
        feats["pred"] = torch.cat([enc_ctx, pred], 1)
        y0 = ds(rubric.read_mask(q[2]), GRID).to(DEV)[None]
        for s in sources:
            h = feats[s if s in feats else "enc"]
            qv = query_vec(h[:, 0], y0)
            logit = probes[s](h, qv)[0]                                    # (NT,16,16)
            for fr, kind, p in later:
                t = int(np.argmin(np.abs(idx - fr))) // TUB
                m = rubric.read_mask(p)
                r = dict(video=v["name"], frame=fr, kind=kind, token=t, source=s, future=t >= CTX)
                if kind == "snitch":
                    y64 = ds(m, 64) > 0.5
                    r["iou"] = float(iou64(logit[t][None], y64[None].to(DEV))[0])
                    r["iou_copy"] = float(((ds(rubric.read_mask(q[2]), 64) > 0.5) & y64).sum() /
                                          max(((ds(rubric.read_mask(q[2]), 64) > 0.5) | y64).sum(), 1))
                else:
                    mm = ds(m, GRID).to(DEV)
                    pr = torch.sigmoid(logit[t].float())
                    am = int(torch.argmax(logit[t]))
                    r["hit"] = float(mm.flatten()[am] > 0.3)
                    r["mass"] = float((pr * (mm > 0.3)).sum() / pr.sum().clamp_min(1e-6))
                    r["chance"] = float((mm > 0.3).float().mean())
                    yq = ds(rubric.read_mask(q[2]), GRID)
                    cy, cx = np.unravel_index(int(torch.argmax(yq)), yq.shape)
                    r["hit_copy"] = float(mm[cy, cx] > 0.3)
                rec.append(r)
    return rec


def summarize(rec):
    out = {}
    for s in sorted(set(r["source"] for r in rec)):
        R = [r for r in rec if r["source"] == s]
        hid = [r for r in R if "hit" in r]; rea = [r for r in R if "iou" in r]
        out[s] = dict(n_hidden=len(hid), hit=np.mean([r["hit"] for r in hid]), mass=np.mean([r["mass"] for r in hid]),
                      chance=np.mean([r["chance"] for r in hid]), hit_copy=np.mean([r["hit_copy"] for r in hid]),
                      n_reappear=len(rea), iou=np.mean([r["iou"] for r in rea]) if rea else None,
                      iou_copy=np.mean([r["iou_copy"] for r in rea]) if rea else None)
        out[s] = {k: (float(x) if x is not None else None) for k, x in out[s].items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--probes", default=f"{ROOT}/results/exp_probe_vitl_probes.pt")
    ap.add_argument("--predictor", default=None, help="optional fine-tuned predictor state_dict")
    ap.add_argument("--out", default=f"{ROOT}/results/exp_real_vitl.json")
    ap.add_argument("--rubric", default=f"{ROOT}/data/rubric", help="TCOW Rubric root")
    ap.add_argument("--max_videos", type=int, default=None, help="first N videos only (smoke tests)")
    a = ap.parse_args()
    model = VJEPA(a.model)
    if a.predictor:
        model.m.predictor.load_state_dict(torch.load(a.predictor, map_location=DEV))
    sd = torch.load(a.probes, map_location=DEV)
    probes = {}
    for s, st in sd.items():
        p = QueryProbe(model.dim).to(DEV); p.load_state_dict(st); p.eval(); probes[s] = p
    vids = rubric.list_videos(a.rubric)[: a.max_videos]
    print(len(vids), "videos", flush=True)
    sources = [s for s in ["enc", "pred", "single"] if s in probes]
    rec = run(model, probes, vids, sources)
    res = dict(summary=summarize(rec), records=rec)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["summary"], indent=1))


if __name__ == "__main__":
    main()
