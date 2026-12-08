"""Report figures + tables from the per-token result files (runs locally, CPU only).
Usage: python figs.py [results_dir]   -> writes results/figs/*.pdf|png and results/figs/tables.md"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
OUT = os.path.join(R, "figs"); os.makedirs(OUT, exist_ok=True)
CTX = 4
INK, INK2, GRID_C, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID_C, "grid.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})


def masks(v, valid, t0=CTX):
    fut = np.zeros_like(valid); fut[:, t0:] = True
    return {"visible": (v > 0.8) & valid & fut, "hidden": (v < 0.2) & valid & fut,
            "strictly hidden": (v < 0.05) & valid & fut}


def boot(x, m, n=2000, seed=0):
    """Clip-level bootstrap of the token mean of x over mask m. Returns mean, lo, hi."""
    rng = np.random.default_rng(seed); N = len(x)
    s = (x * m).sum(1); c = m.sum(1)
    idx = rng.integers(0, N, (n, N))
    bs = s[idx].sum(1) / np.maximum(c[idx].sum(1), 1)
    return s.sum() / max(c.sum(), 1), *np.percentile(bs, [2.5, 97.5])


def ages(v, valid, thr=0.2):
    a = np.full(v.shape, -1)
    for i in range(len(v)):
        on = None
        for t in range(v.shape[1]):
            if v[i, t] < thr and valid[i, t]:
                on = t if on is None else on; a[i, t] = t - on
            else:
                on = None
    return a


# ------------------------------------------------------------------ fine-tune comparison
FT = [("none", "No fine-tune"), ("vanilla", "Vanilla (L_pred)"), ("perm", "Ours (+perm, hidden)"),
      ("perm_all", "Ablation (+perm, all)")]
probe = np.load(f"{R}/exp_probe_vitl_tokens.npz")
M = masks(probe["v"], probe["valid"])
rows = {}
for mode, name in FT:
    runs = sorted(glob.glob(f"{R}/ft_{mode}_lam1.0*/tokens.npz"))
    runs = [r for r in runs if os.path.basename(os.path.dirname(r)) in
            (f"ft_{mode}_lam1.0", f"ft_{mode}_lam1.0_s1", f"ft_{mode}_lam1.0_s2")]
    if not runs:
        continue
    per = {k: [] for k in M}
    for r in runs:
        d = np.load(r)
        for k, m in M.items():
            per[k].append(boot(d["fresh_hit"], m))
    rows[name] = {k: (np.mean([p[0] for p in x]), np.min([p[1] for p in x]), np.max([p[2] for p in x]),
                      [p[0] for p in x]) for k, x in per.items()}
ref = {"Copy last mask": {k: boot(probe["copy_hit"], m) for k, m in M.items()},
       "Frozen encoder": {k: boot(probe["enc_hit"], m) for k, m in M.items()},
       "Chance": {k: boot(probe["chance_hit"], m) for k, m in M.items()}}

fig, ax = plt.subplots(figsize=(6.2, 3.3))
cats = list(M); W = 0.8 / len(rows); x = np.arange(len(cats))
for i, (name, r) in enumerate(rows.items()):
    mu = [r[c][0] for c in cats]; lo = [r[c][0] - r[c][1] for c in cats]; hi = [r[c][2] - r[c][0] for c in cats]
    ax.bar(x + (i - (len(rows) - 1) / 2) * W, mu, W * 0.92, color=SERIES[i], label=name,
           yerr=[lo, hi], error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    for j, c in enumerate(cats):                      # individual seeds as dots
        for s in r[c][3]:
            ax.plot(x[j] + (i - (len(rows) - 1) / 2) * W, s, "o", ms=2.5, color=INK, zorder=3)
for (name, r), ls in zip(list(ref.items())[:2], ["--", ":"]):
    for j, c in enumerate(cats):
        ax.hlines(r[c][0], x[j] - 0.42, x[j] + 0.42, colors=INK2, linestyles=ls, lw=1,
                  label=name if j == 0 else None)
ax.set_xticks(x, [f"{c}\n(n={int(M[c].sum())} tokens)" for c in cats])
ax.set_ylabel("hit rate (argmax patch on object)")
ax.set_title("Future tokens: probe re-fit on each predictor's features", color=INK, fontsize=9, loc="left")
ax.legend(ncol=3, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.28))
ax.set_ylim(0, 1.0)
fig.tight_layout(); fig.savefig(f"{OUT}/finetune_hit.pdf"); fig.savefig(f"{OUT}/finetune_hit.png", dpi=200)

# ------------------------------------------------------------------ hit vs occlusion age
A = ages(probe["v"], probe["valid"]); fut = np.zeros_like(A, bool); fut[:, CTX:] = True
COL = {"Frozen encoder": SERIES[0], "Encoder, single chunk": "#6a4ce2", "Predictor (frozen)": "#ee7fac",
       "Copy last mask": INK2, "Predictor + perm (ours)": SERIES[2]}
BAND = {"Frozen encoder", "Predictor + perm (ours)"}
curves = [("Frozen encoder", probe["enc_hit"]), ("Encoder, single chunk", probe["single_hit"]),
          ("Predictor (frozen)", probe["pred_hit"]), ("Copy last mask", probe["copy_hit"])]
for mode, name in [("perm", "Predictor + perm (ours)")]:
    f = f"{R}/ft_{mode}_lam1.0/tokens.npz"
    if os.path.exists(f):
        curves.append((name, np.load(f)["fresh_hit"]))
fig, ax = plt.subplots(figsize=(4.6, 3.0))
amax = 4
for i, (name, h) in enumerate(curves):
    mu, lo, hi = zip(*[boot(h, (A == a) & fut) for a in range(amax + 1)])
    c = COL[name]
    ax.plot(range(amax + 1), mu, marker="o", lw=2, ms=4, color=c, ls="--" if name == "Copy last mask" else "-", label=name)
    if name in BAND:
        ax.fill_between(range(amax + 1), lo, hi, color=c, alpha=0.15, lw=0)
ch = [boot(probe["chance_hit"], (A == a) & fut)[0] for a in range(amax + 1)]
ax.plot(range(amax + 1), ch, color=AXIS, lw=1, label="Chance")
ax.set_xlabel("tokens since occlusion onset (1 token = 2 frames)"); ax.set_ylabel("hit rate, hidden future tokens")
ax.set_xticks(range(amax + 1))
ax.legend(fontsize=7, loc="upper right"); ax.set_ylim(0, None)
fig.tight_layout(); fig.savefig(f"{OUT}/hit_vs_age.pdf"); fig.savefig(f"{OUT}/hit_vs_age.png", dpi=200)

# ------------------------------------------------------------------ tables
L = ["## Fine-tune comparison (fresh probe, future tokens, hit; mean over seeds, 95% clip-bootstrap CI)", "",
     "| Predictor | seeds | " + " | ".join(cats) + " |", "|---|---|" + "---|" * len(cats)]
for name, r in rows.items():
    L.append(f"| {name} | {len(r[cats[0]][3])} | " + " | ".join(f"{r[c][0]:.3f} [{r[c][1]:.3f}, {r[c][2]:.3f}]" for c in cats) + " |")
for name, r in ref.items():
    L.append(f"| *{name}* | – | " + " | ".join(f"{r[c][0]:.3f} [{r[c][1]:.3f}, {r[c][2]:.3f}]" for c in cats) + " |")
L += ["", "## Frozen V-JEPA 2 probes (future tokens, hit)", "", "| Readout | " + " | ".join(cats) + " |",
      "|---|" + "---|" * len(cats)]
for k in ["enc", "single", "shuf", "pred", "enc_probe_on_pred", "copy", "chance"]:
    L.append(f"| {k} | " + " | ".join("{:.3f} [{:.3f}, {:.3f}]".format(*boot(probe[f'{k}_hit'], M[c])) for c in cats) + " |")
for f in sorted(glob.glob(f"{R}/ft_*/results.json")):
    r = json.load(open(f)); L.append(f"\n- {os.path.basename(os.path.dirname(f))}: L_pred val before {r['before']['all']:.4f} -> after {r['after']['all']:.4f}")
reals = sorted(glob.glob(f"{R}/exp_real*.json"))
if reals:
    L += ["", "## Real videos (TCOW rubric; hidden-snitch hit / mass, copy-forward and chance)", ""]
    for f in reals:
        s = json.load(open(f))["summary"]
        L.append(f"- {os.path.basename(f)}: " + "; ".join(
            f"{k}: hit {v['hit']:.3f}, iou {v['iou']:.3f} (copy {v['hit_copy']:.3f}, chance {v['chance']:.3f}, n {int(v['n_hidden'])})"
            for k, v in s.items()))
open(f"{OUT}/tables.md", "w").write("\n".join(L) + "\n")
print("\n".join(L))
