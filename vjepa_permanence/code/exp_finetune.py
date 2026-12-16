"""Exp 3: predictor-only fine-tuning on Kubric occlusion clips.

  vanilla  : L = L_pred                            (TINP-style predictor-only synthetic curriculum baseline)
  perm     : L = L_pred + lam * sum_{hidden t} BCE(g_E(z_hat_t), m_t)   (ours: frozen encoder-probe teacher)
  perm_all : permanence term on all future tokens (ablation)

L_pred = L1(predictor(enc(context)), LN(enc(full clip)))[future tokens], encoder frozen (as in V-JEPA 2).
After training we (i) report L_pred on val split by visible / hidden future tokens, and
(ii) re-fit a FRESH probe on the new predictor's features (train) and report hidden IoU on val,
so gains cannot come from the predictor merely fitting the teacher probe.
"""
import argparse, csv, json, os, time, copy
import numpy as np, torch, torch.nn.functional as F
from common import *
from exp_probe import train_probe, evaluate, summ


WORKERS = 6


def batches(ds, bs, shuffle, workers=None):
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=WORKERS if workers is None else workers,
                                       drop_last=shuffle)


def step_losses(model, b, teacher, mode, both=False):
    """Returns (L_pred per token (B,NT-CTX), L_perm used for `mode`, hidden mask, visible mask).
    With both=True, the second item is a dict {"hid": L_perm on hidden tokens, "all": L_perm on all valid
    future tokens}, so the sweep can log both variants whatever the training mode."""
    rgb = b["rgb"]
    with torch.no_grad():
        target = model.encode(rgb)[:, CTX:].float()                      # (B,NT-CTX,G,G,D)
        target = F.layer_norm(target, (target.shape[-1],))               # V-JEPA targets are layer-normed
    with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
        enc_ctx, pred = model.predict_noleak(rgb, grad=True)
    pred = pred.float()
    lp = (pred - target).abs().mean((-1, -2, -3))                         # (B,NT-CTX)
    y = b["y"].to(DEV); v = b["v"].to(DEV); valid = b["valid"].to(DEV)
    q = query_vec(enc_ctx[:, 0].float(), y[:, 0])
    logit = teacher(pred, q) + teacher.thr                                # raw logits (B,NT-CTX,G,G)
    yt = y[:, CTX:]                                                       # same balanced loss the probe was fit with
    bce = F.binary_cross_entropy_with_logits(logit, yt, reduction="none", pos_weight=torch.tensor(50.0, device=DEV)).mean((-1, -2))
    pr = torch.sigmoid(logit)
    bce = bce + 1 - (2 * (pr * yt).sum((-1, -2)) + 1) / (pr.sum((-1, -2)) + yt.sum((-1, -2)) + 1)
    hid = (v[:, CTX:] < 0.2) & valid[:, CTX:]
    vis = (v[:, CTX:] > 0.8) & valid[:, CTX:]
    lperm = {k: (bce * m).sum() / m.sum().clamp_min(1) for k, m in (("hid", hid), ("all", valid[:, CTX:]))}
    if both:
        return lp, lperm, hid, vis
    return lp, lperm["hid" if mode == "perm" else "all"], hid, vis


@torch.no_grad()
def eval_pred_loss(model, ds, teacher, bs):
    model.m.predictor.eval()
    tot = dict(all=[], hidden=[], visible=[], perm_hid=[], perm_all=[])
    for b in batches(ds, bs, False):
        lp, lperm, hid, vis = step_losses(model, b, teacher, "vanilla", both=True)
        tot["all"].append(lp.mean().item())
        tot["hidden"] += lp[hid].tolist(); tot["visible"] += lp[vis].tolist()
        tot["perm_hid"].append(lperm["hid"].item()); tot["perm_all"].append(lperm["all"].item())
    return {k: float(np.mean(x)) if x else None for k, x in tot.items()}


class CSVLog:
    """Append-only CSV with a fixed header; flushed every row so a crashed run keeps its curve."""

    def __init__(self, path, fields):
        self.f = open(path, "w", newline=""); self.fields = fields
        self.w = csv.DictWriter(self.f, fields); self.w.writeheader(); self.f.flush()

    def row(self, **r):
        self.w.writerow({k: (f"{x:.6g}" if isinstance(x, float) else x) for k, x in r.items()}); self.f.flush()


@torch.no_grad()
def pred_feats(model, ds, bs):
    N = len(ds); Fm = np.zeros((N, NT, GRID, GRID, model.dim), np.float16)
    lab = dict(y=np.zeros((N, NT, GRID, GRID), np.float32), y64=np.zeros((N, NT, 64, 64), bool),
               v=np.zeros((N, NT), np.float32), valid=np.zeros((N, NT), bool))
    i = 0
    for b in batches(ds, bs, False):
        with torch.autocast(DEV.type, dtype=torch.bfloat16, enabled=DEV.type == "cuda"):
            e, p = model.predict_noleak(b["rgb"])
        n = e.shape[0]
        Fm[i:i + n] = torch.cat([e, p], 1).half().cpu().numpy()
        for k in lab:
            lab[k][i:i + n] = b[k].numpy()
        i += n
    return Fm, lab


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["none", "vanilla", "perm", "perm_all"], default="perm")
    ap.add_argument("--model", default="facebook/vjepa2-vitl-fpc64-256")
    ap.add_argument("--probes", default=f"{ROOT}/results/exp_probe_vitl_probes.pt")
    ap.add_argument("--lam", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--max_val", type=int, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step (bs is the effective batch)")
    ap.add_argument("--max_train", type=int, default=None, help="subsample train clips (smoke tests)")
    ap.add_argument("--probe_epochs", type=int, default=10, help="epochs for the fresh probe fit after training")
    ap.add_argument("--workers", type=int, default=6, help="DataLoader workers")
    ap.add_argument("--log_every", type=int, default=50, help="print every N steps (the CSV logs every step)")
    a = ap.parse_args()
    global WORKERS
    WORKERS = a.workers
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    tag = a.tag or (f"{a.mode}_lam{a.lam}" + (f"_s{a.seed}" if a.seed else ""))
    out = f"{ROOT}/results/ft_{tag}"
    os.makedirs(out, exist_ok=True)
    model = VJEPA(a.model, dtype=torch.float32)
    for p in model.m.encoder.parameters():
        p.requires_grad_(False)
    teacher = QueryProbe(model.dim).to(DEV)
    teacher.load_state_dict(torch.load(a.probes, map_location=DEV)["enc"]); teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    tr = KubricClips("train", a.max_train, seed=0); va = KubricClips("val", a.max_val)
    print("train", len(tr), "val", len(va), "predictor params",
          sum(p.numel() for p in model.m.predictor.parameters()) / 1e6, "M", flush=True)
    res = dict(args=vars(a), before=eval_pred_loss(model, va, teacher, a.bs // a.accum))
    print("before", res["before"], flush=True)
    # Loss curves. lperm_hid / lperm_all are the raw (unweighted) permanence losses on hidden / all future
    # tokens; lperm_raw is the one this mode trains on and lperm_weighted = lam * lperm_raw is what enters the
    # loss (0 for vanilla). Logged in every mode, so a lam=0 run still shows how the teacher loss drifts.
    lam_eff = a.lam if a.mode in ("perm", "perm_all") else 0.0
    fields = ["step", "epoch", "lr", "mode", "lam", "seed", "lpred", "lperm_raw", "lperm_weighted", "lperm_hid", "lperm_all",
              "loss_total", "grad_norm", "elapsed_s"]
    tlog = CSVLog(f"{out}/train_log.csv", fields)
    vlog = CSVLog(f"{out}/val_log.csv", ["step", "epoch", "mode", "lam", "seed", "lpred", "lpred_hidden", "lpred_visible",
                                         "lperm_raw", "lperm_weighted", "lperm_hid", "lperm_all"])
    pkey = "perm_hid" if a.mode == "perm" else "perm_all"

    def vrow(step, ep, r):
        vlog.row(step=step, epoch=ep, mode=a.mode, lam=a.lam, seed=a.seed, lpred=r["all"], lpred_hidden=r["hidden"],
                 lpred_visible=r["visible"], lperm_raw=r[pkey], lperm_weighted=lam_eff * r[pkey],
                 lperm_hid=r["perm_hid"], lperm_all=r["perm_all"])

    vrow(0, -1, res["before"])
    if a.mode != "none":
        opt = torch.optim.AdamW(model.m.predictor.parameters(), lr=a.lr, weight_decay=0.04)
        steps = a.epochs * (len(tr) // a.bs)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
        it = 0; t0 = time.time()
        for ep in range(a.epochs):
            model.m.predictor.train()
            for b in batches(tr, a.bs, True):
                opt.zero_grad()
                mb = a.bs // a.accum
                acc = dict(lpred=0.0, lperm_hid=0.0, lperm_all=0.0)
                for k in range(a.accum):                                  # same effective batch, less memory
                    bk = {kk: x[k * mb:(k + 1) * mb] for kk, x in b.items()}
                    lp, lps, _, _ = step_losses(model, bk, teacher, a.mode, both=True)
                    lperm = lps["hid" if a.mode == "perm" else "all"]
                    loss = lp.mean() + lam_eff * lperm
                    (loss / a.accum).backward()
                    acc["lpred"] += lp.mean().item() / a.accum
                    acc["lperm_hid"] += lps["hid"].item() / a.accum; acc["lperm_all"] += lps["all"].item() / a.accum
                gn = torch.nn.utils.clip_grad_norm_(model.m.predictor.parameters(), 1.0)
                lr_now = sched.get_last_lr()[0]
                opt.step(); sched.step(); it += 1
                raw = acc["lperm_hid" if a.mode == "perm" else "lperm_all"]
                tlog.row(step=it, epoch=ep, lr=lr_now, mode=a.mode, lam=a.lam, seed=a.seed, lpred=acc["lpred"], lperm_raw=raw,
                         lperm_weighted=lam_eff * raw, lperm_hid=acc["lperm_hid"], lperm_all=acc["lperm_all"],
                         loss_total=acc["lpred"] + lam_eff * raw, grad_norm=float(gn), elapsed_s=time.time() - t0)
                if it % a.log_every == 0:
                    print(f"ep {ep} it {it}/{steps} lpred {acc['lpred']:.4f} lperm {raw:.4f} "
                          f"{time.time()-t0:.0f}s", flush=True)
            res[f"val_ep{ep}"] = eval_pred_loss(model, va, teacher, a.bs // a.accum)
            vrow(it, ep, res[f"val_ep{ep}"])
            print("val", ep, res[f"val_ep{ep}"], flush=True)
        torch.save(model.m.predictor.state_dict(), f"{out}/predictor.pt")
    res["after"] = eval_pred_loss(model, va, teacher, a.bs // a.accum)
    # permanence of the (fine-tuned) predictor: teacher probe + freshly fit probe
    model.m.predictor.eval()
    Ftr, Ltr = pred_feats(model, tr, a.bs // a.accum); Fva, Lva = pred_feats(model, va, a.bs // a.accum)
    fut = set(range(CTX, NT))
    mt = evaluate(teacher, Fva, Lva)
    res["teacher_probe"] = summ(mt, Lva, fut)
    fresh = train_probe(Ftr, Ltr, model.dim, epochs=a.probe_epochs)
    mf = evaluate(fresh, Fva, Lva)
    res["fresh_probe"] = summ(mf, Lva, fut)
    np.savez(f"{out}/tokens.npz", v=Lva["v"], valid=Lva["valid"], **{f"teacher_{k}": x for k, x in mt.items()},
             **{f"fresh_{k}": x for k, x in mf.items()})
    torch.save({"pred": fresh.state_dict(), "enc": teacher.state_dict()}, f"{out}/probes.pt")
    json.dump(res, open(f"{out}/results.json", "w"), indent=1)
    print(json.dumps({k: res[k] for k in ["before", "after"]}, indent=1))
    for k in ["teacher_probe", "fresh_probe"]:
        print(k, "hidden iou", res[k]["iou"]["hidden_all"], "hit", res[k]["hit"]["hidden_all"])


if __name__ == "__main__":
    main()
