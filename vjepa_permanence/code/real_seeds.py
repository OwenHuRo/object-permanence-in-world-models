"""Aggregate Rubric real-video results over seeds: per-mode mean +- sd of pred hidden hit,
and paired (video-level) bootstrap CI of seed-averaged differences between modes.
Usage: python real_seeds.py <dir with exp_real_ft_*.json and exp_real_frozen.json>"""
import json, sys, glob, os
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "../results/colab"
MODES = ["vanilla", "perm", "perm_all"]


def load(f):
    rec = json.load(open(f))["records"]
    return {(r["video"], r["frame"], r["token"]): r for r in rec if r["source"] == "pred" and "hit" in r}


runs = {m: {} for m in MODES}
for m in MODES:
    for s, suf in [(0, ""), (1, "_s1"), (2, "_s2")]:
        f = f"{D}/exp_real_ft_{m}_lam1.0{suf}.json"
        if os.path.exists(f):
            runs[m][s] = load(f)
frozen = load(f"{D}/exp_real_frozen.json")
keys = sorted(frozen)
vids = sorted(set(k[0] for k in keys))
copy = np.mean([frozen[k]["hit_copy"] for k in keys])
print(f"n_hidden={len(keys)} videos={len(vids)} frozen={np.mean([frozen[k]['hit'] for k in keys]):.3f} copy={copy:.3f}")


def seedavg(m):
    return {k: np.mean([runs[m][s][k]["hit"] for s in runs[m]]) for k in keys}


avg = {}
for m in MODES:
    per = [np.mean([runs[m][s][k]["hit"] for k in keys]) for s in sorted(runs[m])]
    avg[m] = seedavg(m)
    print(f"{m:9s} seeds={sorted(runs[m])} hits={[round(x, 3) for x in per]} mean={np.mean(per):.3f} sd={np.std(per, ddof=1) if len(per) > 1 else 0:.3f}")

rng = np.random.default_rng(0)
byv = {v: [k for k in keys if k[0] == v] for v in vids}


def boot(a, b, B=10000):
    d = {v: np.array([a[k] - b[k] for k in byv[v]]) for v in vids}
    est = np.mean(np.concatenate(list(d.values())))
    bs = []
    for _ in range(B):
        sv = rng.choice(vids, len(vids))
        x = np.concatenate([d[v] for v in sv]); bs.append(x.mean())
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


fz = {k: frozen[k]["hit"] for k in keys}
for a, b in [("perm", "vanilla"), ("perm_all", "vanilla"), ("perm_all", "perm"), ("vanilla", None), ("perm", None)]:
    e, lo, hi = boot(avg[a], avg[b] if b else fz)
    print(f"{a} - {b or 'frozen'}: {e:+.3f} [{lo:+.3f}, {hi:+.3f}]")


# ---- full table rows (seed-mean point estimates, video-bootstrap CIs on seed-averaged values)
def allrec(f, src):
    return [r for r in json.load(open(f))["records"] if r["source"] == src]


def ci_of(recs_list, key):
    """recs_list: list (seeds) of record lists with identical keys; seed-average per record, bootstrap videos."""
    idx = {}
    for recs in recs_list:
        for r in recs:
            if key in r:
                idx.setdefault((r["video"], r["frame"], r["token"]), []).append(r[key])
    vs = sorted(set(k[0] for k in idx)); per = {v: [np.mean(x) for k, x in idx.items() if k[0] == v] for v in vs}
    allv = np.concatenate([per[v] for v in vs]); bs = []
    for _ in range(5000):
        sv = rng.choice(vs, len(vs)); bs.append(np.concatenate([per[v] for v in sv]).mean())
    kf = len(set((k[0], k[1]) for k in idx))
    return allv.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(idx), kf


ff = f"{D}/exp_real_frozen.json"
rows = [("enc", [allrec(ff, "enc")]), ("single", [allrec(ff, "single")]), ("pred-frozen", [allrec(ff, "pred")])]
for m in MODES:
    fs = [f"{D}/exp_real_ft_{m}_lam1.0{s}.json" for s in ["", "_s1", "_s2"]]
    rows.append((m, [allrec(f, "pred") for f in fs if os.path.exists(f)]))
for name, rl in rows:
    h = ci_of(rl, "hit"); i = ci_of(rl, "iou")
    print(f"ROW {name:12s} hit {h[0]:.3f} [{h[1]:.2f},{h[2]:.2f}] n={h[3]} kf={h[4]} | iou {i[0]:.3f} [{i[1]:.2f},{i[2]:.2f}] n={i[3]} kf={i[4]}")
e = allrec(ff, "enc")
print("COPY hit", np.mean([r["hit_copy"] for r in e if "hit" in r]), "iou", np.mean([r["iou_copy"] for r in e if "iou" in r]),
      "chance", np.mean([r["chance"] for r in e if "hit" in r]))
