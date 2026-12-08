"""Compact worked-example figure from H. Hu's Kubric 03670 Wan-VACE reappearance experiment
(branch experiment/wan-reappearance-03670, reappearance_experiment/). Re-crops his
reappearance_controls.png (rows: frames 0,9,17,18,21,24,35; columns: real, GT, VAE recon, SAM, A1, A2, B)
and overlays the amodal GT outline from his GT column.
Usage: python figs_owen.py [results_dir]"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "results")
img = np.asarray(Image.open(f"{R}/owen_03670/reappearance_controls.png").convert("RGB"))
H, W = img.shape[:2]; N = 7
FRAMES = [0, 9, 17, 18, 21, 24, 35]
COLS = {"real": 0, "gt": 1, "vae": 2, "A1": 4, "A2": 5, "B": 6}


def cell(r, c, pad=3):
    y0, y1 = round(r * H / N) + pad, round((r + 1) * H / N) - pad
    x0, x1 = round(c * W / N) + pad, round((c + 1) * W / N) - pad
    return img[y0:y1, x0:x1]


SHOW_F = [18, 21, 24, 35]
SHOW_C = [("real", "real"), ("vae", "VAE recon."), ("A1", "A1: saw 0–17"), ("A2", "A2: saw 0–$t{-}1$"),
          ("B", "B: saw 0–9")]
fig, axes = plt.subplots(len(SHOW_C), len(SHOW_F), figsize=(0.62 * len(SHOW_F) + 0.5, 0.62 * len(SHOW_C) + 0.2))
for j, f in enumerate(SHOW_F):
    r = FRAMES.index(f)
    gt = cell(r, COLS["gt"]).mean(-1) > 40          # amodal (visible white + hidden gray)
    for i, (k, name) in enumerate(SHOW_C):
        ax = axes[i, j]
        ax.imshow(cell(r, COLS[k])); ax.contour(gt, levels=[0.5], colors=["#00e0b0"], linewidths=0.6)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if i == 0:
            ax.set_title(f"t={f}", fontsize=6, color="#666666", pad=2)
        if j == 0:
            ax.set_ylabel(name, fontsize=5.5, color="#666666", rotation=0, ha="right", va="center", labelpad=2)
fig.subplots_adjust(wspace=0.03, hspace=0.03, left=0.2, right=0.995, top=0.94, bottom=0.005)
os.makedirs(f"{R}/figs", exist_ok=True)
fig.savefig(f"{R}/figs/owen_03670.pdf"); fig.savefig(f"{R}/figs/owen_03670.png", dpi=250)
print("saved")
