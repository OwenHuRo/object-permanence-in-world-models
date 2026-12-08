"""Exp 1: amodal permanence probes on V-JEPA 2 (Kubric train -> Kubric val).

Feature sources per clip (16 frames -> 8 temporal tokens x 16x16 patches):
  enc    encoder on the full clip (sees the occluded frames)
  pred   tokens 0..CTX-1: encoder on the context frames only; tokens CTX..: predictor forecast
  single encoder run on each 2-frame tubelet alone (input-only control, no temporal context)
  shuf   encoder on temporally shuffled tubelets, then un-shuffled (order control)
A query-conditioned linear probe is fit per source on VISIBLE tokens (v>0.8) of train clips,
then evaluated as amodal IoU on HIDDEN tokens (v<0.2, in frame) of val clips, binned by occlusion age.
Baseline: copy the last visible amodal mask forward.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from common import *

SOURCES = ["enc", "pred", "single", "shuf"]


@torch.no_grad()
def extract(model, rgb, gen):
    B = rgb.shape[0]
    out = {}
    # pred: encoder on context frames only (no leakage), predictor forecasts the rest
    enc_ctx, pred = model.predict_noleak(rgb)
    out["pred"] = torch.cat([enc_ctx, pred], 1)
    out["enc"] = model.encode(rgb)
    # single: each tubelet alone
    tub = rgb.view(B * NT, TUB, *rgb.shape[2:])
    out["single"] = model.encode(tub).view(B, NT, GRID, GRID, -1)
    # shuf: permute tubelets, encode, invert permutation
    perm = torch.randperm(NT, generator=gen)
    sh = rgb.view(B, NT, TUB, *rgb.shape[2:])[:, perm].reshape(rgb.shape)
    e = model.encode(sh)
    inv = torch.argsort(perm)
    out["shuf"] = e[:, inv]
    return {k: v.to(torch.float16) for k, v in out.items()}


def build_cache(model, ds, cache_dir, bs):
    os.makedirs(cache_dir, exist_ok=True)
    N = len(ds); D = model.dim
    mm = {s: np.lib.format.open_memmap(f"{cache_dir}/{s}.npy", mode="w+", dtype=np.float16,
                                        shape=(N, NT, GRID, GRID, D)) for s in SOURCES}
    lab = dict(y=np.zeros((N, NT, GRID, GRID), np.float32), y64=np.zeros((N, NT, 64, 64), bool),
               v=np.zeros((N, NT), np.float32), valid=np.zeros((N, NT), bool))
    dl = torch.utils.data.DataLoader(ds, batch_size=bs, num_workers=6, shuffle=False)
    gen = torch.Generator().manual_seed(0)
    i = 0; t0 = time.time()
    for b in dl:
        f = extract(model, b["rgb"], gen)
        n = b["rgb"].shape[0]
        for s in SOURCES:
            mm[s][i:i + n] = f[s].cpu().numpy()
        for k in lab:
            lab[k][i:i + n] = b[k].numpy()
        i += n
        if (i // bs) % 20 == 0:
            print(f"  cache {i}/{N} {time.time()-t0:.0f}s", flush=True)
    for s in SOURCES:
        mm[s].flush()
    np.savez(f"{cache_dir}/labels.npz", **lab)


def load_cache(cache_dir):
    lab = dict(np.load(f"{cache_dir}/labels.npz"))
    feats = {s: np.load(f"{cache_dir}/{s}.npy", mmap_mode="r") for s in SOURCES}
    return feats, lab


def train_probe(F_, lab, D, epochs, bs=32, lr=1e-3, wd=1e-4, token_mask=None, dice=1.0):
    """Fit on visible tokens with class-balanced BCE + soft Dice (objects cover few patches, so plain BCE
    collapses to 'predict nothing'), then calibrate the decision threshold on train visible tokens."""
    probe = QueryProbe(D).to(DEV)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    N = len(lab["v"])
    vm = (lab["v"] > 0.8) & lab["valid"]
    pos = float((lab["y"] * vm[..., None, None]).sum()); tot_px = float(vm.sum()) * GRID * GRID
    pw = torch.tensor(min(max((tot_px - pos) / max(pos, 1.0), 1.0), 50.0), device=DEV)
    print(f"    pos_weight {pw.item():.1f}", flush=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * ((N + bs - 1) // bs))
    for ep in range(epochs):
        perm = np.random.permutation(N); tot = 0
        for j in range(0, N, bs):
            idx = np.sort(perm[j:j + bs])
            h = torch.as_tensor(F_[idx]).to(DEV)
            y = torch.as_tensor(lab["y"][idx]).to(DEV); v = torch.as_tensor(lab["v"][idx]).to(DEV)
            valid = torch.as_tensor(lab["valid"][idx]).to(DEV)
            q = query_vec(h[:, 0], y[:, 0])
            logit = probe(h, q)
            m = (v > 0.8) & valid
            if token_mask is not None:
                m = m & token_mask.to(DEV)
            loss = F.binary_cross_entropy_with_logits(logit, y, reduction="none", pos_weight=pw).mean((-1, -2))
            pr = torch.sigmoid(logit)
            dl = 1 - (2 * (pr * y).sum((-1, -2)) + 1) / (pr.sum((-1, -2)) + y.sum((-1, -2)) + 1)
            loss = ((loss + dice * dl) * m).sum() / m.sum().clamp_min(1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        print(f"    ep {ep} loss {tot / ((N + bs - 1) // bs):.4f}", flush=True)
    calibrate(probe, F_, lab, token_mask)
    return probe


@torch.no_grad()
def calibrate(probe, F_, lab, token_mask=None, n_max=800, bs=64):
    """Pick the logit threshold maximising mean IoU on visible train tokens; stored in probe.thr."""
    probe.eval(); probe.thr.zero_()
    N = min(len(lab["v"]), n_max); grid = torch.linspace(-8, 8, 65, device=DEV)
    acc = torch.zeros(len(grid), device=DEV); cnt = 0
    for j in range(0, N, bs):
        h = torch.as_tensor(F_[j:j + bs]).to(DEV); y = torch.as_tensor(lab["y"][j:j + bs]).to(DEV)
        y64 = torch.as_tensor(lab["y64"][j:j + bs]).to(DEV)
        m = torch.as_tensor((lab["v"][j:j + bs] > 0.8) & lab["valid"][j:j + bs]).to(DEV)
        if token_mask is not None:
            m = m & token_mask.to(DEV)
        lg = probe(h, query_vec(h[:, 0], y[:, 0]))
        for i, t in enumerate(grid):
            acc[i] += (iou64(lg - t, y64) * m).sum()
        cnt += int(m.sum())
    best = grid[int(torch.argmax(acc))]
    probe.thr.fill_(float(best))
    print(f"    threshold {best.item():+.2f}  train-visible IoU {acc.max().item() / max(cnt, 1):.3f}", flush=True)


@torch.no_grad()
def evaluate(probe, F_, lab, q_src=None, bs=64):
    """Returns per-token metrics {iou, hit} each (N,NT). q_src: features to build the query from (default F_)."""
    N, T_ = lab["v"].shape; ious = np.zeros((N, T_), np.float32); hits = np.zeros((N, T_), np.float32)
    for j in range(0, N, bs):
        h = torch.as_tensor(F_[j:j + bs]).to(DEV)
        hq = h if q_src is None else torch.as_tensor(q_src[j:j + bs]).to(DEV)
        y = torch.as_tensor(lab["y"][j:j + bs]).to(DEV)
        q = query_vec(hq[:, 0], y[:, 0])
        lg = probe(h, q)
        ious[j:j + bs] = iou64(lg, torch.as_tensor(lab["y64"][j:j + bs]).to(DEV)).cpu().numpy()
        hits[j:j + bs] = hit16(lg, y).cpu().numpy()
    return {"iou": ious, "hit": hits}


def copy_forward(lab):
    """Copy the last visible (v>0.8) amodal mask forward. Also: chance hit rate (object area fraction)."""
    N, T_ = lab["v"].shape; ious = np.zeros((N, T_), np.float32); hits = np.zeros((N, T_), np.float32)
    for n in range(N):
        last = None; lasty = None
        for t in range(T_):
            if lab["v"][n, t] > 0.8 and lab["valid"][n, t]:
                last = lab["y64"][n, t]; lasty = lab["y"][n, t]
            if last is not None:
                a, b = last, lab["y64"][n, t]
                ious[n, t] = (a & b).sum() / max((a | b).sum(), 1)
                hits[n, t] = float(lab["y"][n, t].flat[int(np.argmax(lasty))] > 0.25)
    chance = (lab["y"] > 0.25).mean((-1, -2)).astype(np.float32)
    return {"iou": ious, "hit": hits}, {"iou": chance * 0, "hit": chance}


def summ(m, lab, tokens=None):
    return {k: summarize(x, lab, tokens) for k, x in m.items()}


def summarize(ious, lab, tokens=None):
    """Mean IoU on visible tokens and on hidden tokens by occlusion age."""
    res = {"visible": [], "by_age": {}}
    for n in range(len(lab["v"])):
        v = torch.as_tensor(lab["v"][n]); valid = torch.as_tensor(lab["valid"][n])
        age = occlusion_age(v, valid)
        for t in range(len(v)):
            if tokens is not None and t not in tokens:
                continue
            if v[t] > 0.8 and valid[t]:
                res["visible"].append(float(ious[n, t]))
            if age[t] >= 0:
                res["by_age"].setdefault(int(age[t]), []).append(float(ious[n, t]))
    strict = [float(ious[n, t]) for n in range(len(lab["v"])) for t in range(lab["v"].shape[1])
              if (tokens is None or t in tokens) and lab["v"][n, t] < 0.05 and lab["valid"][n, t]]
    out = {"visible": [float(np.mean(res["visible"])) if res["visible"] else None, len(res["visible"])],
           "hidden_strict": [float(np.mean(strict)) if strict else None, len(strict)]}
    allh = sum(res["by_age"].values(), [])
    out["hidden_all"] = [float(np.mean(allh)) if allh else None, len(allh)]
    out["by_age"] = {k: [float(np.mean(x)), len(x)] for k, x in sorted(res["by_age"].items())}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--cache", default="/local/au2327/cache")
    ap.add_argument("--out", default=f"{ROOT}/results/exp_probe_vitl.json")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_train", type=int, default=None)
    ap.add_argument("--max_val", type=int, default=None)
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    model = VJEPA(a.model)
    tr = KubricClips("train", a.max_train); va = KubricClips("val", a.max_val)
    print("items train", len(tr), "val", len(va), flush=True)
    for name, ds in [("train", tr), ("val", va)]:
        if not os.path.exists(f"{a.cache}/{name}/labels.npz"):
            build_cache(model, ds, f"{a.cache}/{name}", a.bs)
    Ftr, Ltr = load_cache(f"{a.cache}/train"); Fva, Lva = load_cache(f"{a.cache}/val")
    D = model.dim
    results = {"model": a.model, "n_train": len(Ltr["v"]), "n_val": len(Lva["v"]), "ctx": CTX}
    fut = set(range(CTX, NT))
    cf, ch = copy_forward(Lva)
    results["copy_forward"] = {"all": summ(cf, Lva), "future": summ(cf, Lva, fut)}
    results["chance"] = {"all": summ(ch, Lva), "future": summ(ch, Lva, fut)}
    probes = {}; tok = {"v": Lva["v"], "valid": Lva["valid"]}
    tok.update({f"copy_{k}": x for k, x in cf.items()}); tok.update({f"chance_{k}": x for k, x in ch.items()})
    for s in SOURCES:
        print("probe", s, flush=True)
        probes[s] = train_probe(Ftr[s], Ltr, D, a.epochs)
        m = evaluate(probes[s], Fva[s], Lva)
        results[s] = {"all": summ(m, Lva), "future": summ(m, Lva, fut)}
        tok.update({f"{s}_{k}": x for k, x in m.items()})
        print(s, "visible", results[s]["all"]["iou"]["visible"], "hidden iou", results[s]["all"]["iou"]["hidden_all"],
              "hit", results[s]["all"]["hit"]["hidden_all"], flush=True)
    # transfer: encoder-trained probe applied to predictor outputs (the "teacher" view used in the repair)
    m = evaluate(probes["enc"], Fva["pred"], Lva)
    results["enc_probe_on_pred"] = {"all": summ(m, Lva), "future": summ(m, Lva, fut)}
    tok.update({f"enc_probe_on_pred_{k}": x for k, x in m.items()})
    np.savez(a.out.replace(".json", "_tokens.npz"), **tok)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(results, open(a.out, "w"), indent=1)
    torch.save({s: p.state_dict() for s, p in probes.items()}, a.out.replace(".json", "_probes.pt"))
    for k, v in results.items():
        if isinstance(v, dict):
            print(f"{k:18s} future-hidden iou {v['future']['iou']['hidden_all']}  hit {v['future']['hit']['hidden_all']}")


if __name__ == "__main__":
    main()
