"""Cross-model figure: fresh-probe hit on hidden future targets for V-JEPA 2 (ours) and for H. Hu's
V-JEPA 1 and DINO-Foresight replications (results/cross_model/table4_summary.csv from branch
experiment/kubric-cross-model-generality). CPU only.
Usage: python figs_xmodel.py [results_dir]"""
import csv, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
CTX = 4
INK, INK2, GRID_C, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
plt.rcParams.update({"font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID_C, "grid.linewidth": 0.6,
                     "legend.frameon": False, "pdf.fonttype": 42})
MODES = [("none", "No fine-tune"), ("vanilla", "Vanilla"), ("perm", "Ours (hidden)"), ("perm_all", "Perm-all")]

# V-JEPA 2: per-seed hidden hit from our token files
p = np.load(f"{R}/exp_probe_vitl_tokens.npz")
fut = np.zeros_like(p["valid"]); fut[:, CTX:] = True
hid = (p["v"] < 0.2) & p["valid"] & fut
def hit(f):
    return (np.load(f)["fresh_hit"] * hid).sum() / hid.sum()
vj2 = {}
for m, _ in MODES:
    runs = [f"{R}/ft_{m}_lam1.0{s}/tokens.npz" for s in ["", "_s1", "_s2"]]
    xs = [hit(f) for f in runs if os.path.exists(f)]
    vj2[m] = (np.mean(xs), np.std(xs, ddof=1) if len(xs) > 1 else 0.0, xs)
data = {"V-JEPA 2\n(ours)": (vj2, 0.115)}
rows = list(csv.DictReader(open(f"{R}/cross_model/table4_summary.csv")))
for model, label in [("V-JEPA 1 ViT-L/16", "V-JEPA 1"), ("DINO-Foresight lowres", "DINO-Foresight\n(1 frame)")]:
    d = {r["predictor"]: r for r in rows if r["model"] == model}
    data[label] = ({m: (float(d[m]["hidden_hit"]), float(d[m]["hidden_hit_sd"]), []) for m, _ in MODES},
                   float(d["copy"]["hidden_hit"]))

fig, ax = plt.subplots(figsize=(4.6, 2.9))
x = np.arange(len(data)); W = 0.2
for i, (m, name) in enumerate(MODES):
    off = (i - 1.5) * W
    mu = [v[0][m][0] for v in data.values()]; sd = [v[0][m][1] for v in data.values()]
    ax.bar(x + off, mu, W * 0.9, color=SERIES[i], label=name, yerr=sd,
           error_kw=dict(ecolor=INK2, lw=0.8, capsize=2))
    for j, v in enumerate(data.values()):
        for s in v[0][m][2]:
            ax.plot(x[j] + off, s, "o", ms=2.2, color=INK, zorder=3)
for j, v in enumerate(data.values()):
    ax.hlines(v[1], x[j] - 0.45, x[j] + 0.45, colors=INK2, linestyles="--", lw=1,
              label="Copy last mask" if j == 0 else None)
ax.set_xticks(x, list(data))
ax.set_ylabel("hit rate, hidden future targets")
ax.set_ylim(0, 0.45)
ax.legend(ncol=3, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2))
fig.tight_layout()
os.makedirs(f"{R}/figs", exist_ok=True)
fig.savefig(f"{R}/figs/xmodel_hit.pdf"); fig.savefig(f"{R}/figs/xmodel_hit.png", dpi=200)
print({k: {m: round(v[0][m][0], 3) for m, _ in MODES} for k, v in data.items()})
