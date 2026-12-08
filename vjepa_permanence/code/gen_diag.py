"""Diagnose Wan-VACE continuation quality on a few val clips; saves real vs generated frames."""
import glob, numpy as np, torch
from common import ROOT, DEV
from exp_gen import Wan

wan = Wan()
files = sorted(f for f in glob.glob(f"{ROOT}/data/kubric/val/*.npz") if not f.endswith(".tmp.npz"))[:4]
out = {}
for fi, f in enumerate(files):
    rgb = np.load(f)["rgb"][:33][None]
    z0 = wan.encode(rgb); cond = wan.condition(rgb)
    zg, acts = wan.continue_video(z0, cond, steps=30, seed=fi)
    out[f"gen_{fi}"] = wan.decode(zg)[0].numpy()[::4]
    out[f"real_{fi}"] = rgb[0][::4]
    print(fi, "latent mse future", float(((zg - z0)[:, :, 5:] ** 2).mean()), "acts", tuple(acts.shape), flush=True)
np.savez_compressed(f"{ROOT}/results/gen_diag_vace.npz", **out)
