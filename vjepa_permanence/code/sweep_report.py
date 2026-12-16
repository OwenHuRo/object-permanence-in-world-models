"""Summarize a lambda sweep (sweep_lambda.py): loss curves per lambda and a Kubric vs. real-video table.

Usage: python sweep_report.py [--results $ROOT/results] [--prefix sweep] [--smooth 50]
Writes to <results>/<prefix>_report/:
  runs.csv          one row per run (mode, lambda, seed) with Kubric and Rubric metrics and final val losses
  summary.csv/.md   mean ± sd over seeds per (mode, lambda)
  losses_<mode>.png train L_pred, raw L_perm and lambda*L_perm over steps (mean over seeds), val points overlaid
  hits_vs_lambda.png Kubric vs. real-video hidden hit against lambda
Metrics: Kubric = fresh probe on the fine-tuned predictor, hidden future tokens (hit / strict hit / IoU).
         Rubric = probe on predictor features, hidden keyframes (hit = argmax inside occluder/container; mass).
"""
import argparse, csv, glob, json, os, re
import numpy as np

ROOT = os.environ.get("ROOT", "/insomnia001/depts/edu/users/au2327/permanence")
# Categorical hues in fixed order (one per lambda, by sorted lambda), from the dataviz reference palette.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TAG = re.compile(r"ft_(?P<prefix>.+?)_(?P<mode>vanilla|perm_all|perm)_lam(?P<lam>[0-9.e+-]+)_s(?P<seed>\d+)$")


def read_csv(p):
    if not os.path.exists(p):
        return []
    with open(p) as f:
        return [{k: (float(v) if k not in ("mode",) and v not in ("", None) else v) for k, v in r.items()}
                for r in csv.DictReader(f)]


def load_runs(res, prefix):
    runs = []
    for d in sorted(glob.glob(f"{res}/ft_{prefix}_*")):
        m = TAG.match(os.path.basename(d))
        if not m or m["prefix"] != prefix:
            continue
        r = dict(dir=d, tag=os.path.basename(d)[3:], mode=m["mode"], lam=float(m["lam"]), seed=int(m["seed"]),
                 train=read_csv(f"{d}/train_log.csv"), val=read_csv(f"{d}/val_log.csv"))
        if os.path.exists(f"{d}/results.json"):
            k = json.load(open(f"{d}/results.json"))
            fp, tp = k["fresh_probe"], k["teacher_probe"]
            r.update(kub_hit=fp["hit"]["hidden_all"][0], kub_hit_strict=fp["hit"]["hidden_strict"][0],
                     kub_iou=fp["iou"]["hidden_all"][0], kub_hit_teacher=tp["hit"]["hidden_all"][0],
                     kub_n=fp["hit"]["hidden_all"][1], val_lpred=k["after"]["all"],
                     val_lperm_hid=k["after"].get("perm_hid"), val_lperm_all=k["after"].get("perm_all"))
        if os.path.exists(f"{d}/real.json"):
            s = json.load(open(f"{d}/real.json"))["summary"].get("pred", {})
            r.update(real_hit=s.get("hit"), real_mass=s.get("mass"), real_iou=s.get("iou"),
                     real_hit_copy=s.get("hit_copy"), real_chance=s.get("chance"), real_n=s.get("n_hidden"))
        runs.append(r)
    return runs


METRICS = ["kub_hit", "kub_hit_strict", "kub_iou", "kub_hit_teacher", "real_hit", "real_mass", "real_iou",
           "val_lpred", "val_lperm_hid", "val_lperm_all"]


def groups(runs):
    """(mode, lam) -> runs. The shared lambda=0 vanilla runs are listed under every swept mode."""
    modes = sorted({r["mode"] for r in runs if r["mode"] != "vanilla"}) or ["vanilla"]
    g = {}
    for r in runs:
        for m in (modes if r["mode"] == "vanilla" else [r["mode"]]):
            g.setdefault((m, r["lam"]), []).append(r)
    return dict(sorted(g.items())), modes


def ms(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None, None, 0
    return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0), len(xs)


def tables(runs, out):
    with open(f"{out}/runs.csv", "w", newline="") as f:
        cols = ["tag", "mode", "lam", "seed"] + METRICS + ["kub_n", "real_n", "real_hit_copy", "real_chance"]
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader()
        for r in runs:
            w.writerow({k: r.get(k) for k in cols})
    g, _ = groups(runs)
    rows = []
    for (m, lam), rs in g.items():
        row = dict(mode=m, lam=lam, seeds=",".join(str(r["seed"]) for r in sorted(rs, key=lambda r: r["seed"])))
        for k in METRICS:
            row[k], row[k + "_sd"], row[k + "_n"] = ms([r.get(k) for r in rs])
        rows.append(row)
    with open(f"{out}/summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0].keys()) if rows else ["mode"]); w.writeheader(); w.writerows(rows)

    fmt = lambda r, k: "–" if r[k] is None else (f"{r[k]:.3f} ± {r[k + '_sd']:.3f}" if r[k + "_n"] > 1 else f"{r[k]:.3f}")
    ref = next((r for r in runs if r.get("real_hit_copy") is not None), None)
    lines = ["| mode | λ | seeds | Kubric hidden hit | Kubric strict hit | Rubric hidden hit | Rubric mass | Kubric val L_pred |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['mode']} | {r['lam']:g} | {r['seeds']} | {fmt(r, 'kub_hit')} | {fmt(r, 'kub_hit_strict')} | "
                     f"{fmt(r, 'real_hit')} | {fmt(r, 'real_mass')} | {fmt(r, 'val_lpred')} |")
    if ref:
        lines.append(f"\nRubric reference: copy-forward hit {ref['real_hit_copy']:.3f}, chance {ref['real_chance']:.3f} "
                     f"({ref['real_n']:.0f} hidden keyframes).")
    lines.append("\nKubric: fresh probe on the fine-tuned predictor, hidden future tokens. "
                 "Rubric: probe on predictor features, hidden keyframes. λ = 0 is plain predictor fine-tuning. Mean ± sd over seeds.")
    md = "\n".join(lines)
    open(f"{out}/summary.md", "w").write(md + "\n")
    return md


def smooth(y, w):
    if w <= 1 or len(y) < 2:
        return np.asarray(y)
    k = np.ones(min(w, len(y))) / min(w, len(y))
    num = np.convolve(y, k, mode="full")[: len(y)]
    den = np.convolve(np.ones(len(y)), k, mode="full")[: len(y)]
    return num / den                                              # trailing mean, no edge droop


def style(ax, title, ylabel):
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel("optimizer step", color=INK2, fontsize=9); ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=INK2, labelsize=8)


def plot_losses(runs, out, w):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    g, modes = groups(runs)
    lams = sorted({lam for _, lam in g})
    color = {lam: SERIES[i % len(SERIES)] for i, lam in enumerate(lams)}
    panels = [("lpred", "Prediction loss L_pred (train)", "L1"),
              ("lperm_raw", "Permanence loss, raw (train)", "BCE + Dice"),
              ("lperm_weighted", "Permanence loss × λ (train)", "λ · (BCE + Dice)")]
    paths = []
    for mode in modes:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
        for lam in lams:
            rs = [r for r in g.get((mode, lam), []) if r["train"]]
            if not rs:
                continue
            for ax, (k, title, yl) in zip(axes, panels):
                # lambda=0 runs log the raw loss of the mode's token set, so the raw panel compares like with like
                key = k if not (k == "lperm_raw" and lam == 0) else ("lperm_hid" if mode == "perm" else "lperm_all")
                n = min(len(r["train"]) for r in rs)
                Y = np.stack([smooth([row[key] for row in r["train"][:n]], w) for r in rs])
                x = np.array([row["step"] for row in rs[0]["train"][:n]])
                ax.plot(x, Y.mean(0), color=color[lam], lw=2, label=f"λ = {lam:g} ({len(rs)} seed{'s' * (len(rs) > 1)})")
                if len(rs) > 1:
                    ax.fill_between(x, Y.min(0), Y.max(0), color=color[lam], alpha=0.15, lw=0)
                vk = {"lperm_raw": key}.get(k, k)
                V = [(row["step"], row[vk]) for r in rs for row in r["val"] if row.get(vk) is not None]
                if V:
                    vx = sorted({s for s, _ in V})
                    vy = [np.mean([v for s, v in V if s == sx]) for sx in vx]
                    ax.plot(vx, vy, ls="none", marker="o", ms=8, mfc=color[lam], mec="white", mew=2)
        for ax, (k, title, yl) in zip(axes, panels):
            style(ax, title, yl)
        h, l = axes[0].get_legend_handles_labels()
        if h:
            fig.legend(h, l, loc="outside upper right", ncol=len(h), frameon=False, fontsize=9)
        fig.suptitle(f"λ sweep, mode = {mode}: line = train ({w}-step trailing mean over seeds, band = seed range); "
                     f"dots = Kubric val", x=0.01, ha="left", fontsize=10, color=INK2)
        p = f"{out}/losses_{mode}.png"; fig.savefig(p, dpi=150); plt.close(fig); paths.append(p)
    return paths


def plot_hits(runs, out):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    g, modes = groups(runs)
    lams = sorted({lam for _, lam in g})
    pos = {lam: i for i, lam in enumerate(lams)}                   # evenly spaced categories: lambdas are not linear
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), constrained_layout=True, sharey=False)
    for ax, (k, title) in zip(axes, [("kub_hit", "Kubric val: hidden hit"), ("real_hit", "Rubric (real): hidden hit")]):
        for i, mode in enumerate(modes):
            pts = [(pos[lam], *ms([r.get(k) for r in g[(m, lam)]])[:2], [r.get(k) for r in g[(m, lam)]])
                   for (m, lam) in g if m == mode]
            pts = [p for p in pts if p[1] is not None]
            if not pts:
                continue
            off = (i - (len(modes) - 1) / 2) * 0.08
            x = np.array([p[0] for p in pts]) + off
            ax.errorbar(x, [p[1] for p in pts], yerr=[p[2] for p in pts], color=SERIES[i], lw=2, marker="o", ms=8,
                        mec="white", mew=2, capsize=0, label=mode)
            for xi, p in zip(x, pts):
                ax.plot([xi] * len([v for v in p[3] if v is not None]), [v for v in p[3] if v is not None], ls="none",
                        marker="o", ms=4, mfc="none", mec=SERIES[i], alpha=0.6)
        ref = next((r for r in runs if r.get("real_hit_copy") is not None), None)
        if k == "real_hit" and ref:
            ax.axhline(ref["real_hit_copy"], color=INK2, ls="--", lw=1)
            ax.annotate("copy-forward", (len(lams) - 1, ref["real_hit_copy"]), color=INK2, fontsize=8,
                        ha="right", va="bottom")
        style(ax, title, "hit rate"); ax.set_xlabel("λ (permanence-loss weight)", color=INK2, fontsize=9)
        ax.set_xticks(range(len(lams)), [f"{l:g}" for l in lams])
    if len(modes) > 1:
        axes[0].legend(frameon=False, fontsize=9)
    p = f"{out}/hits_vs_lambda.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=f"{ROOT}/results")
    ap.add_argument("--prefix", default="sweep")
    ap.add_argument("--smooth", type=int, default=50, help="trailing-mean window in steps for the train curves")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    runs = load_runs(a.results, a.prefix)
    if not runs:
        raise SystemExit(f"no runs matching {a.results}/ft_{a.prefix}_*")
    out = a.out or f"{a.results}/{a.prefix}_report"
    os.makedirs(out, exist_ok=True)
    print(f"{len(runs)} runs:", ", ".join(r["tag"] for r in runs))
    print(tables(runs, out))
    for p in plot_losses(runs, out, a.smooth) + [plot_hits(runs, out)]:
        print("wrote", p)


if __name__ == "__main__":
    main()
