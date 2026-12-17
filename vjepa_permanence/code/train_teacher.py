"""Train the frozen teacher probe (the "enc" QueryProbe that the permanence loss uses) on augmented Kubric clips.

The teacher used so far comes out of exp_probe.py, which caches four feature sources (enc, pred, single, shuf) for the
probing study. The permanence loss only needs the encoder probe, so this script caches encoder features only, for
`--views` versions of every train clip (view 0 as is, the rest flipped / cropped / colour-jittered: AugKubricClips in
common.py), and fits the probe with exp_probe.py's train_probe + calibrate, unchanged.

It scores the probe on UNaugmented Kubric val (so the numbers compare with exp_probe_vitl.json's "enc" probe) and
writes:
  <out>             {"enc": state_dict}, the format exp_finetune.py --probes and exp_real.py --probes load
  <out>.json        Kubric val metrics (all / future tokens) and the copy-forward baseline, plus the settings

  python train_teacher.py --views 4 --cache $SCRATCH/teacher_aug_cache --out $ROOT/results/teacher_aug_probes.pt
Then check it on real video before any fine-tune (the "enc" row is this probe on the frozen encoder):
  python exp_real.py --probes $ROOT/results/teacher_aug_probes.pt --out $ROOT/results/teacher_aug_real.json
"""
import argparse, json, os, time
import numpy as np, torch
from common import *
from exp_probe import train_probe, evaluate, summ, copy_forward


@torch.no_grad()
def build_enc_cache(model, ds, cache_dir, bs, workers):
    """Encoder features (N,NT,16,16,D) fp16 as a memmap plus labels; written to *.tmp and renamed when complete."""
    os.makedirs(cache_dir, exist_ok=True)
    N, D = len(ds), model.dim
    mm = np.lib.format.open_memmap(f"{cache_dir}/enc.tmp.npy", mode="w+", dtype=np.float16, shape=(N, NT, GRID, GRID, D))
    lab = dict(y=np.zeros((N, NT, GRID, GRID), np.float32), y64=np.zeros((N, NT, 64, 64), bool),
               v=np.zeros((N, NT), np.float32), valid=np.zeros((N, NT), bool))
    i, t0 = 0, time.time()
    for b in torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=workers, shuffle=False):
        n = b["rgb"].shape[0]
        mm[i:i + n] = model.encode(b["rgb"]).to(torch.float16).cpu().numpy()
        for k in lab:
            lab[k][i:i + n] = b[k].numpy()
        i += n
        if (i // bs) % 20 == 0 or i == N:
            print(f"  cache {cache_dir}: {i}/{N}  {time.time() - t0:.0f}s", flush=True)
    mm.flush(); del mm
    os.replace(f"{cache_dir}/enc.tmp.npy", f"{cache_dir}/enc.npy")
    np.savez(f"{cache_dir}/labels.npz", **lab)


def load(cache_dir):
    return np.load(f"{cache_dir}/enc.npy", mmap_mode="r"), dict(np.load(f"{cache_dir}/labels.npz"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--views", type=int, default=4, help="versions of each train clip: 1 unaugmented + views-1 augmented")
    ap.add_argument("--cache", default=os.path.join(os.environ.get("SCRATCH", f"{ROOT}/scratch"), "teacher_aug_cache"),
                    help="feature cache; about 4 MB per view (≈8 GB for 490 clips x 4 views); local NVMe on AWS")
    ap.add_argument("--out", default=f"{ROOT}/results/teacher_aug_probes.pt")
    ap.add_argument("--epochs", type=int, default=6, help="probe epochs (exp_probe.py's default)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_train", type=int, default=None, help="clips (before views); smoke tests")
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--no_flip", action="store_true"); ap.add_argument("--no_crop", action="store_true")
    ap.add_argument("--crop_min", type=float, default=0.6, help="smallest crop side, as a fraction of the frame")
    ap.add_argument("--jitter", type=float, default=0.3, help="brightness / contrast / saturation range (+-)")
    ap.add_argument("--hue", type=float, default=0.05, help="hue shift range (+-, fraction of the hue circle)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    aug = dict(p_flip=0.0 if a.no_flip else 0.5, crop=None if a.no_crop else (a.crop_min, 1.0), jitter=a.jitter, hue=a.hue)
    # the cache depends on these settings: keep one cache directory per setting
    key = f"v{a.views}_s{a.seed}_mt{a.max_train}_" + "_".join(f"{k}{v}" for k, v in aug.items()).replace(" ", "")
    tr = AugKubricClips("train", a.views, a.max_train, seed=a.seed, **aug); va = KubricClips("val", a.max_val)
    print(f"train {len(tr.items)} clips x {a.views} views = {len(tr)}, val {len(va)}  aug {aug}", flush=True)
    model = VJEPA(a.model)
    dirs = {"train": f"{a.cache}/train_{key}", "val": f"{a.cache}/val_mv{a.max_val}"}
    for name, ds in [("train", tr), ("val", va)]:
        if not os.path.exists(f"{dirs[name]}/labels.npz"):
            build_enc_cache(model, ds, dirs[name], a.bs, a.workers)
    del model; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    Ftr, Ltr = load(dirs["train"]); Fva, Lva = load(dirs["val"])
    print("probe enc", flush=True)
    probe = train_probe(Ftr, Ltr, Ftr.shape[-1], a.epochs)
    fut = set(range(CTX, NT))
    m = evaluate(probe, Fva, Lva); cf, _ = copy_forward(Lva)
    res = dict(args=vars(a), n_train_clips=len(tr.items), n_train_views=len(tr), n_val=len(va),
               enc={"all": summ(m, Lva), "future": summ(m, Lva, fut)},
               copy_forward={"all": summ(cf, Lva), "future": summ(cf, Lva, fut)})
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"enc": probe.state_dict()}, a.out)
    json.dump(res, open(os.path.splitext(a.out)[0] + ".json", "w"), indent=1)
    for k in ["enc", "copy_forward"]:
        r = res[k]["all"]
        print(f"{k:13s} Kubric val: visible iou {r['iou']['visible'][0]}  hidden iou {r['iou']['hidden_all'][0]}  "
              f"hidden hit {r['hit']['hidden_all'][0]}", flush=True)
    print("wrote", a.out, flush=True)


if __name__ == "__main__":
    main()
