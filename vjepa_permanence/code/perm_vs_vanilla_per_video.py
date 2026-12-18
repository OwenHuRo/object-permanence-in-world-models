"""Where does Perm lose to Vanilla on Rubric? Per-keyframe / per-video analysis of the lambda-sweep real.json files.

Reads results/perm_lambda_sweep/ft_sweep_*/real.json ("pred" readout, hidden keyframes) and, if present,
the Rubric mask features written by rubric_mask_features.py. Prints every number in
results/perm_vs_vanilla_per_video/README.md and writes per_video.csv next to it. Needs numpy and scipy only.
  python perm_vs_vanilla_per_video.py [--sweep results/perm_lambda_sweep] [--mask_feats results/perm_vs_vanilla_per_video/mask_feats.json]
"""
import argparse, collections, csv, json, os
import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(f"{HERE}/../..")
PERM = [(f"perm_lam{l}", s) for l in ("0.1", "0.3", "1") for s in (0, 1)]
VAN = [("vanilla_lam0", 0), ("vanilla_lam0", 1)]


def group(v):
    top = v.split("/")[0]
    return "cup games" if top == "dmpt_cgt" else "DAVIS/YT-VOS" if top in ("davis_2017", "ytvos_2019") else "Office"


def sp(a, b):
    r, p = stats.spearmanr(a, b)
    return f"rho {r:+.2f} p {p:.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default=f"{REPO}/results/perm_lambda_sweep")
    ap.add_argument("--mask_feats", default=f"{REPO}/results/perm_vs_vanilla_per_video/mask_feats.json")
    ap.add_argument("--out_csv", default=f"{REPO}/results/perm_vs_vanilla_per_video/per_video.csv")
    a = ap.parse_args()

    recs = {k: json.load(open(f"{a.sweep}/ft_sweep_{k[0]}_s{k[1]}/real.json"))["records"] for k in PERM + VAN}
    # the shared teacher ("enc" readout on frozen encoder features) is identical in every run
    enc = {k: [(r.get("hit"), r.get("mass")) for r in v if r["source"] == "enc"] for k, v in recs.items()}
    print("enc readout identical across runs:", all(e == enc[VAN[0]] for e in enc.values()))
    idx = [i for i, r in enumerate(recs[VAN[0]]) if r["source"] == "pred" and "hit" in r]
    K = [recs[VAN[0]][i] for i in idx]
    hit = {k: np.array([recs[k][i]["hit"] for i in idx]) for k in recs}
    mass = {k: np.array([recs[k][i]["mass"] for i in idx]) for k in recs}
    vids = np.array([r["video"] for r in K]); V = sorted(set(vids))
    pv = lambda x: np.array([x[vids == v].mean() for v in V])
    print(f"{len(K)} hidden keyframes in {len(V)} videos")

    # 1. noise
    van = np.mean([hit[k] for k in VAN], 0); per = np.mean([hit[k] for k in PERM], 0)
    print(f"hit vanilla {van.mean():.3f} perm {per.mean():.3f} | mass vanilla "
          f"{np.mean([mass[k] for k in VAN]):.3f} perm {np.mean([mass[k] for k in PERM]):.3f}")
    print(f"keyframe hit disagreement vanilla s0 vs s1: {(hit[VAN[0]] != hit[VAN[1]]).mean():.2f}")
    for k in PERM:
        print(f"  {k} vs vanilla s{k[1]}: {(hit[k] != hit[('vanilla_lam0', k[1])]).mean():.2f}")
    d = {s: np.mean([hit[k] for k in PERM if k[1] == s], 0) - hit[VAN[s]] for s in (0, 1)}
    m = {s: np.mean([mass[k] for k in PERM if k[1] == s], 0) - mass[VAN[s]] for s in (0, 1)}
    D0, D1, M0, M1 = pv(d[0]), pv(d[1]), pv(m[0]), pv(m[1])
    print("per-video |van s1 - van s0| hit %.2f, |perm - van| hit %.2f"
          % (np.abs(pv(hit[VAN[1]] - hit[VAN[0]])).mean(), np.abs(pv(per - van)).mean()))
    print("per-video seed agreement: dhit r %.2f p %.2f, dmass r %.2f p %.4f"
          % (*stats.pearsonr(D0, D1), *stats.pearsonr(M0, M1)))
    worse = (D0 < 0) & (D1 < 0)
    rng = np.random.default_rng(0)
    null = [((D0 < 0) & (D1[rng.permutation(len(V))] < 0)).sum() for _ in range(2000)]
    print(f"worse in both seeds: {worse.sum()} of {len(V)} (shuffled pairing mean {np.mean(null):.1f}, "
          f"95th pct {np.percentile(null, 95):.0f}); better in both: {((D0 > 0) & (D1 > 0)).sum()}")
    for j in np.argsort(D0 + D1):
        if worse[j]:
            print(f"  {V[j]:38s} dhit {D0[j]:+.2f} / {D1[j]:+.2f}  dmass {M0[j]:+.3f} / {M1[j]:+.3f}")

    # 2. features vs dmass (keyframe level, seeds averaged)
    dm = (m[0] + m[1]) / 2
    vanm = np.mean([mass[k] for k in VAN], 0)
    nh = collections.Counter(vids)
    fr = collections.defaultdict(list)
    for r in K:
        fr[r["video"]].append(r["frame"])
    span = np.array([max(fr[v]) - min(fr[v]) for v in vids])
    num = {"hidden keyframes per video": np.array([nh[v] for v in vids]), "hidden span (frames)": span,
           "copy-forward hit (static proxy)": np.array([r["hit_copy"] for r in K]),
           "occluder area": np.array([r["chance"] for r in K]), "vanilla mass": vanm}
    cat = {"future": np.array([r["future"] for r in K]), "kind": np.array([r["kind"] for r in K]),
           "source": np.array([group(v) for v in vids])}
    mf = None
    if os.path.exists(a.mask_feats):
        mf = {(x["video"], x["frame"], x["kind"]): x for x in json.load(open(a.mask_feats))}
        M = [mf.get((r["video"], r["frame"], r["kind"])) for r in K]
        print(f"mask features matched {sum(x is not None for x in M)} of {len(K)} keyframes")
        g = lambda f: np.array([np.nan if x is None or x[f] is None else x[f] for x in M], float)
        for f in ["object_area", "frac_footprint_covered", "occluder_centroid_shift", "frames_since_query",
                  "frames_until_reappear"]:
            num[f] = g(f)
        fc = num["frac_footprint_covered"]
        cat["fraction hidden"] = np.where(fc == 0, "none", np.where(fc >= 0.99, "full", "partial"))
    print("\nnumeric features vs dmass (keyframe Spearman; video-bootstrap 95% CI; video-level Spearman; tertiles)")
    for n, x in num.items():
        ok = ~np.isnan(x.astype(float)); xs, ds, vs = x[ok].astype(float), dm[ok], vids[ok]
        U = sorted(set(vs)); where = {u: np.where(vs == u)[0] for u in U}
        bs = []
        for _ in range(2000):
            s = np.concatenate([where[u] for u in rng.choice(U, len(U))])
            bs.append(stats.spearmanr(xs[s], ds[s])[0])
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        xv = np.array([xs[vs == u].mean() for u in U]); dv = np.array([ds[vs == u].mean() for u in U])
        line = f"  {n:34s} n {ok.sum()} ({len(U)} videos)  {sp(xs, ds)}  CI [{lo:+.2f},{hi:+.2f}]  video {sp(xv, dv)}"
        if len(np.unique(xs)) > 6:
            b = np.digitize(xs, np.quantile(xs, [1 / 3, 2 / 3]))
            line += "  tertiles " + " | ".join(f"{len(set(vs[b == i]))} ({(b == i).sum()}) {ds[b == i].mean():+.3f}"
                                              for i in range(3) if (b == i).any())
        print(line)
    print("categorical features vs dmass: videos (keyframes) mean dmass; Kruskal-Wallis")
    for n, x in cat.items():
        us = sorted(set(x.tolist()))
        parts = " | ".join(f"{u}: {len(set(vids[x == u]))} ({(x == u).sum()}) {dm[x == u].mean():+.3f}" for u in us)
        print(f"  {n:16s} {parts}  p {stats.kruskal(*[dm[x == u] for u in us]).pvalue:.2f}")
    # split-seed regression-to-the-mean check
    print("dmass s1 vs vanilla s0 mass (per video): %s; dmass s0 vs vanilla s1: %s"
          % (sp(M1, pv(mass[VAN[0]])), sp(M0, pv(mass[VAN[1]]))))
    # joint OLS on dmass
    X = np.column_stack([np.ones(len(dm)), cat["future"], num["occluder area"], num["copy-forward hit (static proxy)"],
                         np.log(span + 1), cat["source"] == "DAVIS/YT-VOS", cat["source"] == "cup games", vanm])
    names = ["const", "future", "occluder area", "copy-forward hit", "log span", "DAVIS/YT-VOS", "cup games", "vanilla mass"]
    beta = np.linalg.lstsq(X, dm, rcond=None)[0]; e = dm - X @ beta
    se = np.sqrt(np.diag(e @ e / (len(dm) - X.shape[1]) * np.linalg.inv(X.T @ X)))
    print("OLS dmass: " + ", ".join(f"{n} t={b / s:+.1f}" for n, b, s in zip(names, beta, se)))

    os.makedirs(os.path.dirname(a.out_csv), exist_ok=True)
    with open(a.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["video", "source", "n_hidden_keyframes", "dhit_s0", "dhit_s1", "dmass_s0", "dmass_s1",
                    "vanilla_hit", "perm_hit", "vanilla_mass", "perm_mass"])
        pm = np.mean([mass[k] for k in PERM], 0)
        for j, v in enumerate(V):
            s = vids == v
            w.writerow([v, group(v), int(s.sum())] + [f"{x:.4f}" for x in
                       (D0[j], D1[j], M0[j], M1[j], van[s].mean(), per[s].mean(), vanm[s].mean(), pm[s].mean())])
    print("wrote", a.out_csv)


if __name__ == "__main__":
    main()
