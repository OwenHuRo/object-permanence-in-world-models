"""Velocity probe, step 2: pooled predictor features for every Kubric target clip, one predictor at a time.

For each clip of kubric_items(split) (the same clips exp_finetune.py trains and evaluates on), the encoder sees the
CTX context tokens only and the predictor forecasts tokens CTX..NT-1 (predict_noleak, no future leak). Each token's
16x16xD feature map is pooled to one D-vector per target object in three ways:
  gt     weighted by the target's amodal occupancy at that token (uses the true location, so it leaks position;
         the probe script controls for that)
  probe  softmax over the run's fresh location probe (probes.pt "pred"), queried with the token-0 target feature:
         the model's own belief about where the object is, no ground truth at hidden times
  mean   plain spatial mean (no location at all)
Context tokens are also pooled with the amodal occupancy (encoder features the predictor could copy from).
Writes $ROOT/results/velocity_probe/feats_<name>_<split>.npz:
  pred_gt, pred_probe, pred_mean  (N, NT-CTX, D) float16    ctx_gt (N, CTX, D) float16
  vid (N,) str, obj (N,) object index in the prepared npz, inst (N,) metadata instance index, frames (N, NF),
  v (N, NT) visible fraction, valid (N, NT)
Usage:
  python vel_extract.py --name none                                    # frozen pre-trained predictor
  python vel_extract.py --name sweep_vanilla_lam0_s0 --run_dir $ROOT/results/ft_sweep_vanilla_lam0_s0
"""
import argparse, os, time
import numpy as np, torch
from common import *


@torch.no_grad()
def pool(h, w):
    """h (B,T,G,G,D), w (B,T,G,G) non-negative weights -> (B,T,D) weighted mean."""
    w = w / w.flatten(2).sum(-1).clamp_min(1e-6)[..., None, None]
    return (h.float() * w[..., None]).sum((2, 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="label for the output file, e.g. sweep_perm_all_lam1_s0 or none")
    ap.add_argument("--run_dir", default=None, help="ft_<tag> directory with predictor.pt and probes.pt (omit: frozen predictor)")
    ap.add_argument("--probes", default=None, help="location probe file (default: <run_dir>/probes.pt)")
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_items", type=int, default=None, help="smoke tests")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    out_dir = f"{ROOT}/results/velocity_probe"
    os.makedirs(out_dir, exist_ok=True)

    model = VJEPA(a.model)
    if a.run_dir:
        model.m.predictor.load_state_dict(torch.load(f"{a.run_dir}/predictor.pt", map_location=DEV))
    model.m.predictor.eval()
    probe_file = a.probes or (f"{a.run_dir}/probes.pt" if a.run_dir else None)
    probe = None
    if probe_file and os.path.exists(probe_file):
        probe = QueryProbe(model.dim).to(DEV)
        probe.load_state_dict(torch.load(probe_file, map_location=DEV)["pred"]); probe.eval()
    print(f"{a.name}: predictor={'fine-tuned ' + a.run_dir if a.run_dir else 'frozen'}, probe={probe_file if probe else 'none'}",
          flush=True)

    for split in a.splits.split(","):
        dst = f"{out_dir}/feats_{a.name}_{split}.npz"
        if os.path.exists(dst):
            print(f"  {dst} exists, skipping", flush=True); continue
        ds = KubricClips(split, a.max_items)
        N, D, H = len(ds), model.dim, NT - CTX
        buf = {k: np.zeros((N, H, D), np.float16) for k in ("pred_gt", "pred_probe", "pred_mean")}
        buf["ctx_gt"] = np.zeros((N, CTX, D), np.float16)
        v = np.zeros((N, NT), np.float32); valid = np.zeros((N, NT), bool)
        dl = torch.utils.data.DataLoader(ds, batch_size=a.bs, shuffle=False, num_workers=a.workers)
        i = 0; t0 = time.time()
        for b in dl:
            with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
                enc, pred = model.predict_noleak(b["rgb"])
            enc, pred = enc.float(), pred.float()
            y = b["y"].to(DEV).float(); n = y.shape[0]
            buf["ctx_gt"][i:i + n] = pool(enc, y[:, :CTX]).half().cpu().numpy()
            buf["pred_gt"][i:i + n] = pool(pred, y[:, CTX:]).half().cpu().numpy()
            buf["pred_mean"][i:i + n] = pred.mean((2, 3)).half().cpu().numpy()
            if probe is not None:
                q = query_vec(enc[:, 0], y[:, 0])
                w = torch.softmax(probe(pred, q).flatten(2), -1).view_as(y[:, CTX:])
                buf["pred_probe"][i:i + n] = pool(pred, w).half().cpu().numpy()
            v[i:i + n] = b["v"].numpy(); valid[i:i + n] = b["valid"].numpy()
            i += n
            if (i // a.bs) % 25 == 0:
                print(f"  {split} {i}/{N} {time.time() - t0:.0f}s", flush=True)
        items = ds.items
        ids = {f: np.load(f)["ids"] for f in sorted({f for f, _, _ in items})}
        meta = dict(vid=np.array([os.path.basename(f)[:-4] for f, _, _ in items]),
                    obj=np.array([k for _, k, _ in items]),
                    inst=np.array([int(ids[f][k]) - 1 for f, k, _ in items]),
                    frames=np.stack([fr for _, _, fr in items]), v=v, valid=valid)
        if probe is None:
            del buf["pred_probe"]
        np.savez(dst, **buf, **meta)
        print(f"  wrote {dst} ({N} clips, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
