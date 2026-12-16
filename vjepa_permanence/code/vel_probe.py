"""Velocity probe, step 3: is the hidden object's motion linearly decodable from predictor features, beyond what its
position and its last-seen state already give?

Inputs: feats_<name>_<split>.npz from vel_extract.py (one per predictor) and data/kubric_meta from vel_meta.py.
NumPy + Matplotlib only, so it runs on a laptop once the pooled features are copied down.

Rows are hidden future tokens (visible fraction < 0.2, in frame) of each target clip. Targets per token (camera axes
of that token, Blender convention x right, y up, z towards the viewer; token = 2 frames 2 raw frames apart):
  vel_obj   the object's own velocity (simulator, world frame) rotated into the camera frame, m/s  [primary]
  vel_app   apparent 3D velocity relative to the moving camera (includes ego-motion), m/s
  vel_img   image-plane velocity of the projected centre, image widths/heights per s (clipped to +-1)
  cam_vel   the camera's own velocity in camera axes (ego-motion control)
  pos_cam   object centre in camera axes (reference: is position decodable?)
"Last seen" is the last context token the predictor saw with visible fraction >= 0.2.

For each predictor and pooling this reports, on Kubric val (fit on train, ridge alpha by scene-grouped CV):
  r2          R^2 of ridge(features) -> target
  partial     1 - SSE(full)/SSE(control): the control is a linear model on oracle ground truth (position now and at
              last sight, last-seen velocities, mean velocity since last sight, camera velocity now and then);
              "full" adds ridge(features) with the control partialled out of both target and features
              (Frisch-Waugh). > 0 means the features carry motion beyond that.
  partial_ctx same, with the context-encoder readout (cross-fitted) added to the control: motion beyond what a
              probe on the last visible encoder token gives
  shuffled    R^2 after fitting on permuted train targets (should be <= 0)
Baselines: copy (last-seen object velocity, held constant in the world frame), ctx (ridge on the encoder token at
last sight). Subsets: all, moving, still, changed (velocity changed by > --changed m/s since last sight), and by
occlusion age. CIs: 2.5/97.5% over 1000 scene bootstrap draws, seeds averaged inside each draw.
Usage: python vel_probe.py [--runs none,sweep_vanilla_lam0_s0,...]   (default: every feats_*_val.npz found)
"""
import argparse, collections, glob, json, os, re
import numpy as np

TARGETS = ["vel_obj", "vel_app", "vel_img", "cam_vel", "pos_cam"]
POOLS = ["pred_gt", "pred_probe", "pred_mean"]
ALPHAS = np.logspace(-1, 5, 13)
MODE_ORDER = ["Frozen", "Vanilla", "Perm", "Perm-all"]


def mode_of(name):
    if name == "none":
        return "Frozen"
    if "vanilla" in name:
        return "Vanilla"
    if "perm_all" in name:
        return "Perm-all"
    if "perm" in name:
        return "Perm"
    return name


# ---------------------------------------------------------------- geometry
def qrot(q):
    """(...,4) quaternion (w,x,y,z) -> (...,3,3) rotation."""
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def token_states(m, inst, frames):
    """Per temporal token (pairs of sampled frames) -> dict of (NT, k) arrays for one target object."""
    fa, fb = frames[0::2], frames[1::2]
    dt = (fb - fa) / float(m["fps"])
    R = qrot(m["cam_quat"].astype(np.float64))                        # (T,3,3) camera -> world
    c, p, vw, im = m["cam_pos"], m["pos"][inst], m["vel"][inst], m["img"][inst]
    to_cam = lambda f, x: np.einsum("tji,tj->ti", R[f], x)            # R^T x
    pa, pb = to_cam(fa, p[fa] - c[fa]), to_cam(fb, p[fb] - c[fb])
    vmid = (vw[fa] + vw[fb]) / 2
    return dict(pos_cam=(pa + pb) / 2, vel_app=(pb - pa) / dt[:, None], vel_obj=to_cam(fa, vmid),
                vel_img=(im[fb] - im[fa]) / dt[:, None], cam_vel=to_cam(fa, c[fb] - c[fa]) / dt[:, None],
                vel_world=vmid, R=R[fa], speed=np.linalg.norm(vmid, axis=-1),
                diam=np.full(len(fa), float(m["diam"][inst])))


def occlusion_age(v, valid, thr=0.2):
    age = np.full(len(v), -1); onset = None
    for t in range(len(v)):
        if v[t] < thr and valid[t]:
            onset = t if onset is None else onset; age[t] = t - onset
        else:
            onset = None
    return age


def build_rows(F, meta_dir, ctx, fit_on):
    """Rows for one split. F: loaded feats npz of any run (clip list is identical across runs)."""
    cache = {}
    rows = collections.defaultdict(list)
    N, NT = F["v"].shape
    tok_dt = None
    for n in range(N):
        vid = str(F["vid"][n])
        if vid not in cache:
            cache[vid] = dict(np.load(f"{meta_dir}/{vid}.npz"))
        m = cache[vid]
        st = token_states(m, int(F["inst"][n]), F["frames"][n])
        tok_dt = 4.0 / float(m["fps"])
        v, valid = F["v"][n], F["valid"][n]
        seen = [t for t in range(ctx) if v[t] >= 0.2 and valid[t]]
        tau = seen[-1]
        age = occlusion_age(v, valid)
        for t in range(ctx, NT):
            hidden = v[t] < 0.2 and valid[t]
            keep = {"hidden": hidden, "visible": v[t] > 0.8 and valid[t], "future": valid[t]}[fit_on]
            if not (keep or hidden):
                continue
            gap = (t - tau) * tok_dt
            for k in TARGETS:
                rows[k].append(st[k][t])
            copy = st["R"][t].T @ st["vel_world"][tau]                  # world velocity held constant, camera at t
            ctrl = np.concatenate([st["pos_cam"][t], st["pos_cam"][tau], st["vel_obj"][tau], st["vel_app"][tau],
                                   (st["pos_cam"][t] - st["pos_cam"][tau]) / gap, st["cam_vel"][t], st["cam_vel"][tau],
                                   [gap]])
            rows["copy_vel_obj"].append(copy); rows["ctrl"].append(ctrl)
            rows["clip"].append(n); rows["tok"].append(t - ctx); rows["tau"].append(tau)
            sc = re.search(r"scn(\d+)", vid); rows["scene"].append(sc.group(1) if sc else vid)
            rows["hidden"].append(hidden); rows["fit"].append(keep); rows["age"].append(age[t])
            rows["speed"].append(st["speed"][t])
            rows["dv"].append(np.linalg.norm(st["vel_world"][t] - st["vel_world"][tau]))
    out = {k: np.array(x) for k, x in rows.items()}
    out["vel_img"] = np.clip(out["vel_img"], -1.0, 1.0)   # heavy tail near the image border/camera; 1/s is above the 99th pct
    return out


# ---------------------------------------------------------------- ridge
class Ridge:
    def __init__(self, X, Y, alpha):
        self.mx, self.sx = X.mean(0), X.std(0) + 1e-6; self.my = Y.mean(0)
        Xs = (X - self.mx) / self.sx
        U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
        self.W = Vt.T @ ((s / (s ** 2 + alpha))[:, None] * (U.T @ (Y - self.my)))

    def __call__(self, X):
        return ((X - self.mx) / self.sx) @ self.W + self.my


def group_folds(groups, k=5, seed=0):
    u = np.unique(groups); rng = np.random.RandomState(seed); rng.shuffle(u)
    return [np.isin(groups, part) for part in np.array_split(u, k)]


def cv_alpha(X, Y, groups, alphas=ALPHAS):
    """Scene-grouped CV over alphas (one SVD per fold)."""
    err = np.zeros(len(alphas))
    for te in group_folds(groups):
        tr = ~te
        mx, sx, my = X[tr].mean(0), X[tr].std(0) + 1e-6, Y[tr].mean(0)
        U, s, Vt = np.linalg.svd((X[tr] - mx) / sx, full_matrices=False)
        UtY = U.T @ (Y[tr] - my); Xte = ((X[te] - mx) / sx) @ Vt.T
        for i, al in enumerate(alphas):
            err[i] += (((Xte * (s / (s ** 2 + al))) @ UtY + my - Y[te]) ** 2).sum()
    return alphas[int(np.argmin(err))]


def fit_predict(Xtr, Ytr, gtr, Xte):
    return Ridge(Xtr, Ytr, cv_alpha(Xtr, Ytr, gtr))(Xte)


def partial_out(Xtr, Xte, Ztr, Zte):
    """Remove the part of the features that is linear in the control (fit on train). Returns (Xtr_res, Xte_res)."""
    f_tr, f_te = ols(Ztr, Xtr, Zte)
    return Xtr - f_tr, Xte - f_te


def crossfit(Xtr, Ytr, gtr, Xte):
    """Out-of-fold predictions on train, full-train fit on test (for stacking a readout into a control)."""
    oof = np.zeros_like(Ytr, dtype=np.float64)
    for te in group_folds(gtr, seed=1):
        oof[te] = fit_predict(Xtr[~te], Ytr[~te], gtr[~te], Xtr[te])
    return oof, fit_predict(Xtr, Ytr, gtr, Xte)


def ols(Ztr, Ytr, Zte, ridge=1e-3):
    return Ridge(Ztr, Ytr, ridge)(Ztr), Ridge(Ztr, Ytr, ridge)(Zte)


# ---------------------------------------------------------------- metrics
def r2(y, yhat):
    return 1 - ((y - yhat) ** 2).sum() / max(((y - y.mean(0)) ** 2).sum(), 1e-12)


def resid_gain(r, rhat):
    return 1 - ((r - rhat) ** 2).sum() / max((r ** 2).sum(), 1e-12)


def bootstrap(fn, scenes, n=1000, seed=0):
    """fn(row_mask_or_index) -> scalar; resample scenes with replacement."""
    rng = np.random.RandomState(seed); u, inv = np.unique(scenes, return_inverse=True)
    by = [np.where(inv == i)[0] for i in range(len(u))]
    out = []
    for _ in range(n):
        idx = np.concatenate([by[i] for i in rng.randint(0, len(u), len(u))])
        out.append(fn(idx))
    return [float(np.nanpercentile(out, 2.5)), float(np.nanpercentile(out, 97.5))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("ROOT", "."))
    ap.add_argument("--runs", default=None, help="comma-separated feature names (default: all found)")
    ap.add_argument("--fit_on", default="hidden", choices=["hidden", "visible", "future"],
                    help="train rows: hidden future tokens (default), visible ones (transfer), or all valid future ones")
    ap.add_argument("--moving", type=float, default=0.2, help="m/s: moving if object speed at the token exceeds this")
    ap.add_argument("--changed", type=float, default=0.5, help="m/s: velocity change since last sight for 'changed'")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fdir = f"{a.root}/results/velocity_probe"
    out = a.out or f"{fdir}/report"
    os.makedirs(out, exist_ok=True)
    names = a.runs.split(",") if a.runs else sorted(re.sub(r"^feats_|_val\.npz$", "", os.path.basename(f))
                                                    for f in glob.glob(f"{fdir}/feats_*_val.npz"))
    names = [n for n in names if os.path.exists(f"{fdir}/feats_{n}_train.npz")]
    if not names:
        raise SystemExit(f"no feats_<name>_train/_val.npz pairs in {fdir}")
    feats = {n: {s: np.load(f"{fdir}/feats_{n}_{s}.npz") for s in ("train", "val")} for n in names}
    ref = feats[names[0]]
    for n in names[1:]:                                    # every run must cover the same clips in the same order
        for s in ("train", "val"):
            assert (feats[n][s]["vid"] == ref[s]["vid"]).all() and (feats[n][s]["frames"] == ref[s]["frames"]).all(), n
    ctx = ref["train"]["ctx_gt"].shape[1]
    R = {s: build_rows(ref[s], f"{a.root}/data/kubric_meta/{s}", ctx, a.fit_on if s == "train" else "hidden")
         for s in ("train", "val")}
    tr, va = R["train"], R["val"]
    trm = tr["fit"].astype(bool); vam = va["hidden"].astype(bool)
    gtr = tr["scene"][trm]; sva = va["scene"][vam]
    print(f"rows: train {trm.sum()} ({a.fit_on}), val hidden {vam.sum()}; runs: {', '.join(names)}", flush=True)
    subsets = {"all": np.ones(vam.sum(), bool), "moving": va["speed"][vam] > a.moving,
               "still": va["speed"][vam] <= a.moving, "changed": va["dv"][vam] > a.changed}
    for age in range(0, 3):
        subsets[f"age{age}"] = va["age"][vam] == age
    subsets["age3+"] = va["age"][vam] >= 3

    def feat(F, key, R_, mask):
        X = F[key][R_["clip"], R_["tok"]] if key.startswith("pred") else F[key][R_["clip"], R_["tau"]]
        return X.astype(np.float64)[mask]

    res = {"args": vars(a), "rows": {"train": int(trm.sum()), "val": int(vam.sum())},
           "subset_n": {k: int(m.sum()) for k, m in subsets.items()}, "runs": {}, "baselines": {}}
    preds = collections.defaultdict(dict)                       # (target, source) -> name -> per-row arrays

    # baselines: copy-forward velocity, context-encoder readout, oracle control alone
    for tgt in TARGETS:
        Ytr, Yva = tr[tgt][trm], va[tgt][vam]
        Xc_tr, Xc_va = feat(ref["train"], "ctx_gt", tr, trm), feat(ref["val"], "ctx_gt", va, vam)
        oof, ctx_hat = crossfit(Xc_tr, Ytr, gtr, Xc_va)
        ctrl_tr, ctrl_va = ols(tr["ctrl"][trm], Ytr, va["ctrl"][vam])
        ctrlx_tr, ctrlx_va = ols(np.c_[tr["ctrl"][trm], oof], Ytr, np.c_[va["ctrl"][vam], ctx_hat])
        preds[tgt]["_ctrl"] = (ctrl_tr, ctrl_va); preds[tgt]["_ctrlx"] = (ctrlx_tr, ctrlx_va)
        preds[tgt]["_Z"] = (tr["ctrl"][trm], va["ctrl"][vam], np.c_[tr["ctrl"][trm], oof], np.c_[va["ctrl"][vam], ctx_hat])
        preds[tgt]["_ctx"] = ctx_hat
        b = {"ctx_r2": {k: r2(Yva[m], ctx_hat[m]) for k, m in subsets.items() if m.sum() > 3},
             "control_r2": {k: r2(Yva[m], ctrl_va[m]) for k, m in subsets.items() if m.sum() > 3}}
        if tgt == "vel_obj":
            cp = va["copy_vel_obj"][vam]
            b["copy_r2"] = {k: r2(Yva[m], cp[m]) for k, m in subsets.items() if m.sum() > 3}
        res["baselines"][tgt] = b
        nan = float("nan")
        print(f"[baseline] {tgt}: ctx R2 {b['ctx_r2'].get('all', nan):.3f}  control R2 {b['control_r2'].get('all', nan):.3f}"
              + (f"  copy R2 {b['copy_r2'].get('all', nan):.3f}" if "copy_r2" in b else ""), flush=True)

    rng = np.random.RandomState(0)
    for n in names:
        res["runs"][n] = {"mode": mode_of(n)}
        for pool in POOLS:
            if pool not in feats[n]["train"].files:
                continue
            Xtr, Xva = feat(feats[n]["train"], pool, tr, trm), feat(feats[n]["val"], pool, va, vam)
            for tgt in TARGETS:
                Ytr, Yva = tr[tgt][trm], va[tgt][vam]
                al = cv_alpha(Xtr, Ytr, gtr); mdl = Ridge(Xtr, Ytr, al); yhat = mdl(Xva)
                ctrl_tr, ctrl_va = preds[tgt]["_ctrl"]; ctrlx_tr, ctrlx_va = preds[tgt]["_ctrlx"]
                Ztr, Zva, Zxtr, Zxva = preds[tgt]["_Z"]
                # Frisch-Waugh: residualise both the target and the features on the control, then ridge
                Xr_tr, Xr_va = partial_out(Xtr, Xva, Ztr, Zva)
                rhat = fit_predict(Xr_tr, Ytr - ctrl_tr, gtr, Xr_va)
                Xr_tr, Xr_va = partial_out(Xtr, Xva, Zxtr, Zxva)
                rhatx = fit_predict(Xr_tr, Ytr - ctrlx_tr, gtr, Xr_va)
                shuf = Ridge(Xtr, Ytr[rng.permutation(len(Ytr))], al)(Xva)
                preds[(tgt, pool)][n] = dict(yhat=yhat, full=ctrl_va + rhat, fullx=ctrlx_va + rhatx)
                d = {"alpha": float(al)}
                for k, m in subsets.items():
                    if m.sum() <= 3:
                        continue
                    d[k] = {"r2": r2(Yva[m], yhat[m]),
                            "partial": resid_gain(Yva[m] - ctrl_va[m], rhat[m]),
                            "partial_ctx": resid_gain(Yva[m] - ctrlx_va[m], rhatx[m]),
                            "shuffled": r2(Yva[m], shuf[m])}
                res["runs"][n][f"{pool}/{tgt}"] = d
            al_ = res["runs"][n][f"{pool}/vel_obj"].get("all")
            if al_:
                print(f"{n:28s} {pool:10s} vel_obj R2 {al_['r2']:.3f} partial {al_['partial']:.3f} "
                      f"partial_ctx {al_['partial_ctx']:.3f}", flush=True)

    # per mode: seed means with scene-bootstrap CIs, and paired differences vs Vanilla
    modes = collections.defaultdict(list)
    for n in names:
        modes[mode_of(n)].append(n)
    summary = []
    for (tgt, pool), by_run in [(k, v) for k, v in preds.items() if isinstance(k, tuple)]:
        Yva = va[tgt][vam]; ctrl_va = preds[tgt]["_ctrl"][1]; ctrlx_va = preds[tgt]["_ctrlx"][1]
        metric = {"r2": lambda p, idx: r2(Yva[idx], p["yhat"][idx]),
                  "partial": lambda p, idx: resid_gain(Yva[idx] - ctrl_va[idx], p["full"][idx] - ctrl_va[idx]),
                  "partial_ctx": lambda p, idx: resid_gain(Yva[idx] - ctrlx_va[idx], p["fullx"][idx] - ctrlx_va[idx])}
        for sub, m in subsets.items():
            if m.sum() <= 3:
                continue
            sidx = np.where(m)[0]
            for mode in MODE_ORDER + sorted(set(modes) - set(MODE_ORDER)):
                runs = [r for r in modes.get(mode, []) if r in by_run]
                if not runs:
                    continue
                row = dict(target=tgt, pool=pool, subset=sub, mode=mode, seeds=len(runs), n=int(m.sum()))
                for mk, fn in metric.items():
                    val = lambda idx: float(np.mean([fn(by_run[r], idx) for r in runs]))
                    row[mk] = val(sidx)
                    if a.boot and sub in ("all", "moving", "changed") and pool != "pred_mean":
                        row[mk + "_ci"] = bootstrap(lambda ii: val(sidx[ii]), sva[sidx], a.boot)
                        base = [r for r in modes.get("Vanilla", []) if r in by_run]
                        if mode != "Vanilla" and base:
                            dfn = lambda ii: val(sidx[ii]) - float(np.mean([fn(by_run[r], sidx[ii]) for r in base]))
                            row[mk + "_minus_vanilla"] = dfn(np.arange(len(sidx)))
                            row[mk + "_minus_vanilla_ci"] = bootstrap(dfn, sva[sidx], a.boot)
                summary.append(row)
    res["summary"] = summary
    json.dump(res, open(f"{out}/results.json", "w"), indent=1, default=float)
    write_tables(summary, res, out)
    plot(summary, res, out)
    print(f"wrote {out}/results.json, summary.csv, summary.md, velocity_probe.png", flush=True)


def write_tables(summary, res, out):
    keys = ["target", "pool", "subset", "mode", "seeds", "n", "r2", "partial", "partial_ctx", "r2_ci", "partial_ci",
            "partial_minus_vanilla", "partial_minus_vanilla_ci"]
    fmt = lambda x: (f"[{x[0]:.3f}, {x[1]:.3f}]" if isinstance(x, list) else f"{x:.3f}" if isinstance(x, float) else str(x))
    with open(f"{out}/summary.csv", "w") as f:
        f.write(",".join(keys) + "\n")
        for r in summary:
            f.write(",".join('"' + fmt(r[k]) + '"' if k in r else "" for k in keys) + "\n")
    lines = ["# Velocity probe on hidden Kubric val tokens", "",
             f"Rows: {res['rows']['train']} train ({res['args']['fit_on']} future tokens), {res['rows']['val']} val hidden tokens. "
             f"Subset sizes: " + ", ".join(f"{k} {v}" for k, v in res["subset_n"].items()) + ".", ""]
    for tgt in ("vel_obj", "vel_app", "cam_vel", "pos_cam"):
        b = res["baselines"][tgt]
        lines += [f"## {tgt}", "", "Baselines (R², all / moving / changed): context encoder "
                  + " / ".join(fmt(b["ctx_r2"].get(s, float("nan"))) for s in ("all", "moving", "changed"))
                  + "; oracle control " + " / ".join(fmt(b["control_r2"].get(s, float("nan"))) for s in ("all", "moving", "changed"))
                  + ("; copy last-seen velocity " + " / ".join(fmt(b["copy_r2"].get(s, float("nan"))) for s in ("all", "moving", "changed"))
                     if "copy_r2" in b else "") + ".", "",
                  "| pool | subset | mode | seeds | R² | partial R² over control [95% CI] | partial over control + ctx | partial − Vanilla [95% CI] |",
                  "|---|---|---|---:|---:|---:|---:|---:|"]
        for r in summary:
            if r["target"] != tgt or r["subset"] not in ("all", "moving", "changed") or r["pool"] == "pred_mean":
                continue
            lines.append(f"| {r['pool']} | {r['subset']} | {r['mode']} | {r['seeds']} | {fmt(r['r2'])} | {fmt(r['partial'])} "
                         f"{fmt(r['partial_ci']) if 'partial_ci' in r else ''} | {fmt(r['partial_ctx'])} | "
                         + (f"{r['partial_minus_vanilla']:+.3f} {fmt(r['partial_minus_vanilla_ci'])}" if "partial_minus_vanilla" in r else "")
                         + " |")
        lines.append("")
    open(f"{out}/summary.md", "w").write("\n".join(lines))


def plot(summary, res, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ages = ["age0", "age1", "age2", "age3+"]
    colors = {"Frozen": "#9aa0a6", "Vanilla": "#4c78a8", "Perm": "#f2a541", "Perm-all": "#d1495b"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (metric, title) in zip(axes, [("r2", "R² of object velocity"), ("partial", "Partial R² beyond position + last-seen state"),
                                          ("partial_ctx", "… and beyond the context-encoder readout")]):
        for mode, col in colors.items():
            ys = [next((r[metric] for r in summary if r["target"] == "vel_obj" and r["pool"] == "pred_gt" and r["subset"] == s
                        and r["mode"] == mode), np.nan) for s in ages]
            if not np.all(np.isnan(ys)):
                ax.plot(range(len(ages)), ys, "o-", color=col, label=mode)
        if metric == "r2":
            ctx = [res["baselines"]["vel_obj"]["ctx_r2"].get(s, np.nan) for s in ages]
            cp = [res["baselines"]["vel_obj"]["copy_r2"].get(s, np.nan) for s in ages]
            ax.plot(range(len(ages)), ctx, "k--", label="context encoder")
            ax.plot(range(len(ages)), cp, "k:", label="copy last-seen velocity")
        ax.axhline(0, color="#ccc", lw=0.8)
        lo, hi = ax.get_ylim(); ax.set_ylim(max(lo, -0.5), max(hi, 0.1))     # copy-forward R² can be far below 0
        ax.set_xticks(range(len(ages))); ax.set_xticklabels(["0", "1", "2", "3+"]); ax.set_xlabel("occlusion age (tokens)")
        ax.set_title(title, fontsize=10)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Hidden Kubric val tokens, predictor features pooled at the target (seed means)", fontsize=10)
    fig.tight_layout(); fig.savefig(f"{out}/velocity_probe.png", dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
