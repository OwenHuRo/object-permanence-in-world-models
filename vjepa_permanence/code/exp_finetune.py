"""Exp 3: predictor-only fine-tuning on Kubric occlusion clips.

  vanilla  : L = L_pred                            (TINP-style predictor-only synthetic curriculum baseline)
  perm     : L = L_pred + lam * sum_{hidden t} BCE(g_E(z_hat_t), m_t)   (ours: frozen encoder-probe teacher)
  perm_all : permanence term on all future tokens (ablation)

L_pred = L1(predictor(enc(context)), LN(enc(full clip)))[future tokens], encoder frozen (as in V-JEPA 2).
After training we (i) report L_pred on val split by visible / hidden future tokens, and
(ii) re-fit a FRESH probe on the new predictor's features (train) and report hidden IoU on val,
so gains cannot come from the predictor merely fitting the teacher probe.
"""
import argparse, json, os, time, copy
import numpy as np, torch, torch.nn.functional as F
from common import *
from exp_probe import train_probe, evaluate, summ


def batches(ds, bs, shuffle, workers=6):
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, drop_last=shuffle)


def step_losses(model, b, teacher, mode):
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
    m = hid if mode == "perm" else valid[:, CTX:]
    lperm = (bce * m).sum() / m.sum().clamp_min(1)
    return lp, lperm, hid, vis


@torch.no_grad()
def eval_pred_loss(model, ds, teacher, bs):
    model.m.predictor.eval()
    tot = dict(all=[], hidden=[], visible=[])
    for b in batches(ds, bs, False):
        lp, _, hid, vis = step_losses(model, b, teacher, "vanilla")
        tot["all"].append(lp.mean().item())
        tot["hidden"] += lp[hid].tolist(); tot["visible"] += lp[vis].tolist()
    return {k: float(np.mean(x)) for k, x in tot.items()}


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
    a = ap.parse_args()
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
    tr = KubricClips("train"); va = KubricClips("val", a.max_val)
    print("train", len(tr), "val", len(va), "predictor params",
          sum(p.numel() for p in model.m.predictor.parameters()) / 1e6, "M", flush=True)
    res = dict(args=vars(a), before=eval_pred_loss(model, va, teacher, a.bs // a.accum))
    print("before", res["before"], flush=True)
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
                for k in range(a.accum):                                  # same effective batch, less memory
                    bk = {kk: x[k * mb:(k + 1) * mb] for kk, x in b.items()}
                    lp, lperm, _, _ = step_losses(model, bk, teacher, a.mode)
                    loss = lp.mean() + (a.lam * lperm if a.mode in ("perm", "perm_all") else 0.0)
                    (loss / a.accum).backward()
                torch.nn.utils.clip_grad_norm_(model.m.predictor.parameters(), 1.0)
                opt.step(); sched.step(); it += 1
                if it % 50 == 0:
                    print(f"ep {ep} it {it}/{steps} lpred {lp.mean().item():.4f} lperm {lperm.item():.4f} "
                          f"{time.time()-t0:.0f}s", flush=True)
            res[f"val_ep{ep}"] = eval_pred_loss(model, va, teacher, a.bs // a.accum)
            print("val", ep, res[f"val_ep{ep}"], flush=True)
        torch.save(model.m.predictor.state_dict(), f"{out}/predictor.pt")
    res["after"] = eval_pred_loss(model, va, teacher, a.bs // a.accum)
    # permanence of the (fine-tuned) predictor: teacher probe + freshly fit probe
    model.m.predictor.eval()
    Ftr, Ltr = pred_feats(model, tr, a.bs // a.accum); Fva, Lva = pred_feats(model, va, a.bs // a.accum)
    fut = set(range(CTX, NT))
    mt = evaluate(teacher, Fva, Lva)
    res["teacher_probe"] = summ(mt, Lva, fut)
    fresh = train_probe(Ftr, Ltr, model.dim, epochs=10)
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
