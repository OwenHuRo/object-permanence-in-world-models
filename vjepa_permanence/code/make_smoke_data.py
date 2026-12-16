"""Build a tiny synthetic setup for CPU smoke tests of the fine-tune / real-eval / sweep pipeline (no downloads).

Creates under $ROOT:
  models/vjepa2-tiny/              randomly initialised V-JEPA 2 with a 2-layer, 64-dim encoder
  data/kubric/{train,val}/*.npz    synthetic clips in prep_kubric.py's format: a square slides behind a wall
  data/rubric/smoke/*.mp4 + masks  synthetic "real" videos with query / occl / snitch annotations
  results/smoke_probes.pt          untrained QueryProbe weights as the frozen teacher ({"enc", "pred"})
The numbers it produces mean nothing; it only checks that every script runs end to end.

  export ROOT=/tmp/perm_smoke && python make_smoke_data.py
  python sweep_lambda.py --lams 0,0.3 --seeds 0,1 --probes $ROOT/results/smoke_probes.pt \
      --ft_args "--model $ROOT/models/vjepa2-tiny --epochs 2 --bs 2 --workers 0 --probe_epochs 1 --log_every 1" \
      --real_args "--model $ROOT/models/vjepa2-tiny"
  python sweep_report.py --smooth 2
"""
import argparse, os
import numpy as np, cv2, torch

ROOT = os.environ.get("ROOT", "/tmp/perm_smoke")
T, S = 36, 256


def scene(rng):
    """Square of side 48 px moving left->right across a wall at x in [112, 176); returns rgb, amodal, vis, area."""
    rgb = np.full((T, S, S, 3), 60, np.uint8)
    amodal = np.zeros((1, T, 128, 128), bool); vis = np.zeros((1, T), np.float32); area = np.zeros((1, T), np.int32)
    col = rng.integers(120, 255, 3); y0 = int(rng.integers(40, 160)); x0 = int(rng.integers(0, 20)); sp = rng.uniform(5.5, 7)
    for t in range(T):
        x = int(x0 + sp * t)
        full = np.zeros((S, S), bool); full[y0:y0 + 48, max(x, 0):min(x + 48, S)] = True
        wall = np.zeros((S, S), bool); wall[:, 112:176] = True
        seen = full & ~wall
        rgb[t][seen] = col; rgb[t][wall] = (200, 200, 200)
        a = full.sum()
        vis[0, t] = seen.sum() / max(a, 1); area[0, t] = a
        amodal[0, t] = cv2.resize(full.astype(np.uint8), (128, 128), interpolation=cv2.INTER_NEAREST).astype(bool)
    return rgb, amodal, vis, area


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=8); ap.add_argument("--n_val", type=int, default=4)
    ap.add_argument("--n_real", type=int, default=2)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    for split, n in [("train", a.n_train), ("val", a.n_val)]:
        os.makedirs(f"{ROOT}/data/kubric/{split}", exist_ok=True)
        for i in range(n):
            rgb, am, vis, area = scene(rng)
            np.savez_compressed(f"{ROOT}/data/kubric/{split}/smoke_{i:03d}.npz", rgb=rgb, amodal=am, vis=vis, ids=np.array([1]), area=area)

    d = f"{ROOT}/data/rubric/smoke"; os.makedirs(d, exist_ok=True)
    for i in range(a.n_real):
        rgb, am, vis, area = scene(rng)
        w = cv2.VideoWriter(f"{d}/vid{i}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 12, (S, S))
        for fr in rgb:
            w.write(fr[:, :, ::-1])
        w.release()
        full = lambda t: cv2.resize(am[0, t].astype(np.uint8) * 255, (S, S), interpolation=cv2.INTER_NEAREST)
        hid = int(np.argmin(vis[0] + (area[0] == 0)))
        wall = np.zeros((S, S), np.uint8); wall[:, 112:176] = 255
        cv2.imwrite(f"{d}/vid{i}_0_query.png", full(0))
        cv2.imwrite(f"{d}/vid{i}_{hid}_occl.png", wall)
        cv2.imwrite(f"{d}/vid{i}_{T - 1}_snitch.png", full(T - 1))

    from transformers import VJEPA2Config, VJEPA2Model
    cfg = VJEPA2Config(hidden_size=64, num_hidden_layers=2, num_attention_heads=2, pred_hidden_size=32,
                       pred_num_hidden_layers=2, pred_num_attention_heads=2, num_pooler_layers=1, frames_per_clip=16)
    torch.manual_seed(0)
    VJEPA2Model(cfg).save_pretrained(f"{ROOT}/models/vjepa2-tiny")
    from common import QueryProbe
    os.makedirs(f"{ROOT}/results", exist_ok=True)
    sd = QueryProbe(cfg.hidden_size).state_dict()
    torch.save({"enc": sd, "pred": sd}, f"{ROOT}/results/smoke_probes.pt")
    print("smoke setup in", ROOT)


if __name__ == "__main__":
    main()
