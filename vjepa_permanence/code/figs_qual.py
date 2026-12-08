"""Qualitative figure: real vs Wan-VACE continuation, amodal target outline overlaid (CPU only).
Usage: python figs_qual.py [results_dir] [video ids...]"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
IDS = sys.argv[2:] or ["000", "001"]
VDIR = os.environ.get("VDIR", f"{R}/gen_videos")
FR = [8, 16, 20, 24, 28, 32]          # context is frames 0..16
NCTXF = 17

fig, axes = plt.subplots(2 * len(IDS), len(FR), figsize=(1.15 * len(FR), 1.2 * 2 * len(IDS)))
for i, vid in enumerate(IDS):
    d = np.load(f"{VDIR}/{vid}.npz")
    am = d["amodal"].repeat(2, 1).repeat(2, 2)
    for r, (key, name) in enumerate([("real", "real"), ("gen", "generated")]):
        for c, t in enumerate(FR):
            ax = axes[2 * i + r, c]
            ax.imshow(d[key][t]); ax.contour(am[t], levels=[0.5], colors=["#00e0b0"], linewidths=0.9)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(t >= NCTXF); s.set_color("#f47230"); s.set_linewidth(1.5)
            if 2 * i + r == 0:
                ax.set_title(f"t={t}" + (" (ctx)" if t < NCTXF else ""), fontsize=7, color="#666666")
            if c == 0:
                ax.set_ylabel(name, fontsize=7, color="#666666")
            if r == 0:
                ax.text(3, 250, f"v={d['vis'][t]:.2f}", color="white", fontsize=5.5, va="bottom")
fig.subplots_adjust(wspace=0.04, hspace=0.06, left=0.06, right=0.995, top=0.95, bottom=0.01)
os.makedirs(f"{R}/figs", exist_ok=True)
fig.savefig(f"{R}/figs/gen_qual.pdf"); fig.savefig(f"{R}/figs/gen_qual.png", dpi=220)
print("saved")
