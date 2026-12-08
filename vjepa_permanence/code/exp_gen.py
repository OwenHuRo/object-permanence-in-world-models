"""Exp 4: knows vs shows in a video DIFFUSION world model (Wan2.1-VACE-1.3B, video extension).

Clip: 33 consecutive Kubric frames (12 fps, 2.75 s), upsampled to 480x480 -> 9 latent frames x 30x30 tokens
(activations average-pooled to the 16x16 probe grid).
Latent j covers frames {0} (j=0) or {4j-3..4j}. Context = latents 0..4 (frames 0..16), future = 5..8.

KNOWS (internal):
  real : noise the REAL clip latents to sigma, one DiT forward, hook block outputs (Invisible-Hand protocol).
  gen  : continue the video from the context (VACE conditioning on context frames, future masked);
         hook block outputs at the step closest to sigma=0.5.
  (T2V with replacement conditioning was tried first and ignored the context entirely: hard scene cut.)
  A query-conditioned linear probe (same as for V-JEPA) is fit on visible latents of train clips and
  evaluated as amodal IoU on hidden latents of val clips, binned by occlusion age.
SHOWS (output):
  decode the generated continuation and read it with the SAME frozen V-JEPA-2 encoder probe used on real
  video (exp_probe 'enc'); compare to that reader on the real clip. Gap = knows - shows.
"""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from common import *
from exp_probe import train_probe, evaluate, summ, copy_forward

REPO = "Wan-AI/Wan2.1-VACE-1.3B-diffusers"
NL, LCTX, NFR = 9, 5, 33
NCTXF = 17          # context frames 0..16 <-> latents 0..4
RES = 480           # Wan is trained at ~480p; 256 is out of distribution
LAYERS_REAL = [10, 20, 28]
SIGMAS_REAL = [0.3, 0.6]
LAYER_GEN = 20


def latent_frames(j):
    return [0] if j == 0 else list(range(4 * j - 3, 4 * j + 1))


def latent_labels(d, k, s):
    """Per-latent amodal targets for object k, clip start s."""
    a = torch.as_tensor(d["amodal"][k][s:s + NFR]).float()
    vis = torch.as_tensor(d["vis"][k][s:s + NFR]); area = torch.as_tensor(d["area"][k][s:s + NFR] > 0)
    y, y64, v, valid = [], [], [], []
    for j in range(NL):
        fr = latent_frames(j)
        aj = a[fr].mean(0)
        y.append(F.adaptive_avg_pool2d(aj[None, None], GRID)[0, 0]); y64.append(F.adaptive_avg_pool2d(aj[None, None], 64)[0, 0] > 0.5)
        v.append(vis[fr].mean()); valid.append(area[fr].all())
    return torch.stack(y), torch.stack(y64), torch.stack(v), torch.stack(valid)


def gen_items(split):
    out = []
    for f, k, frames in kubric_items(split):
        s = int(min(frames[0], 3))
        d = np.load(f)
        if d["vis"].shape[1] < s + NFR:
            continue
        y, y64, v, valid = latent_labels(d, k, s)
        if v[0] > 0.8 and valid[0] and y[0].sum() >= MIN_TOK and ((v < 0.2) & valid)[1:].any():
            out.append((f, k, s))
    return out


class Wan:
    """Wan2.1-VACE-1.3B used as a video-continuation world model.
    Context frames 0..16 are given as VACE conditioning (future frames gray + mask=generate), so the
    future is never visible to the model. Runs at RES x RES; activations are pooled to the 16x16 probe grid."""

    def __init__(self):
        from diffusers import AutoencoderKLWan, WanVACEPipeline
        vae = AutoencoderKLWan.from_pretrained(REPO, subfolder="vae", torch_dtype=torch.float32)
        self.pipe = WanVACEPipeline.from_pretrained(REPO, vae=vae, text_encoder=None, tokenizer=None,
                                                    torch_dtype=torch.bfloat16).to(DEV)
        self.vae, self.tr = self.pipe.vae.eval(), self.pipe.transformer.eval()
        txt_path = f"{ROOT}/results/wan_empty_prompt.pt"     # empty-prompt UMT5 embedding (same encoder as T2V)
        if os.path.exists(txt_path):
            self.txt = torch.load(txt_path, map_location=DEV).to(torch.bfloat16)
        else:
            from transformers import AutoTokenizer, UMT5EncoderModel
            tok = AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer")
            te = UMT5EncoderModel.from_pretrained(REPO, subfolder="text_encoder", torch_dtype=torch.bfloat16).to(DEV).eval()
            ids = tok([""], padding="max_length", max_length=512, truncation=True, add_special_tokens=True,
                      return_attention_mask=True, return_tensors="pt")
            L = int(ids.attention_mask.sum())
            with torch.no_grad():
                e = te(ids.input_ids.to(DEV), ids.attention_mask.to(DEV)).last_hidden_state[:, :L]
            self.txt = torch.cat([e, e.new_zeros(1, 512 - L, e.shape[-1])], 1)
            torch.save(self.txt.cpu(), txt_path)
            del te; torch.cuda.empty_cache()
        c = self.vae.config
        self.mean = torch.tensor(c.latents_mean).view(1, -1, 1, 1, 1).to(DEV)
        self.std = torch.tensor(c.latents_std).view(1, -1, 1, 1, 1).to(DEV)
        self.dim = self.tr.config.num_attention_heads * self.tr.config.attention_head_dim
        self.cscale = torch.ones(len(self.tr.config.vace_layers), device=DEV, dtype=torch.bfloat16)
        self.tg = RES // 16                                   # token grid side (VAE x8, patch x2)
        self.acts = {}
        for l in set(LAYERS_REAL + [LAYER_GEN]):
            self.tr.blocks[l].register_forward_hook(self._hook(l))
        self.record = False

    def _hook(self, l):
        def h(mod, inp, out):
            if self.record:
                o = out[0] if isinstance(out, tuple) else out
                self.acts[l] = o.detach()
        return h

    @staticmethod
    def up(rgb):  # (B,T,256,256,3) uint8 -> (B,T,RES,RES,3) uint8
        x = torch.as_tensor(rgb).permute(0, 1, 4, 2, 3).float()
        B, T = x.shape[:2]
        x = F.interpolate(x.flatten(0, 1), size=RES, mode="bilinear", align_corners=False)
        return x.round().clamp(0, 255).byte().view(B, T, 3, RES, RES).permute(0, 1, 3, 4, 2)

    @torch.no_grad()
    def encode(self, rgb):  # (1,T,256,256,3) uint8 -> normalised latents (1,16,NL,RES/8,RES/8)
        x = self.up(rgb).float().to(DEV).div(127.5).sub(1).permute(0, 4, 1, 2, 3)
        z = self.vae.encode(x).latent_dist.mode()
        return (z - self.mean) / self.std

    @torch.no_grad()
    def decode(self, z):  # -> (1,T,256,256,3) uint8
        x = self.vae.decode(z * self.std + self.mean, return_dict=False)[0]          # (1,3,T,RES,RES)
        x = ((x.clamp(-1, 1) + 1) * 127.5).permute(0, 2, 1, 3, 4)[0]                 # (T,3,RES,RES)
        x = F.interpolate(x, size=256, mode="bilinear", align_corners=False)
        return x.round().clamp(0, 255).byte().permute(0, 2, 3, 1)[None].cpu()

    @torch.no_grad()
    def condition(self, rgb):
        """VACE conditioning from the CONTEXT frames only (frames >= NCTXF replaced by gray, mask=1)."""
        from PIL import Image
        v = self.up(rgb)[0].numpy()
        frames, masks = [], []
        for t in range(NFR):
            ctx = t < NCTXF
            frames.append(Image.fromarray(v[t] if ctx else np.full_like(v[t], 127)))
            masks.append(Image.fromarray(np.full_like(v[t], 0 if ctx else 255)))
        p = self.pipe
        vid, msk, refs = p.preprocess_conditions(frames, masks, None, 1, RES, RES, NFR, torch.float32, DEV)
        cl = p.prepare_video_latents(vid, msk, refs, None, DEV)
        m = p.prepare_masks(msk, refs, None)
        return torch.cat([cl, m], 1).to(torch.bfloat16)

    @torch.no_grad()
    def velocity(self, x, sigma, cond, layers=None):
        self.record = layers is not None; self.acts = {}
        B = x.shape[0]
        v = self.tr(hidden_states=x.to(torch.bfloat16), timestep=torch.full((B,), sigma * 1000.0, device=DEV),
                    encoder_hidden_states=self.txt.expand(B, -1, -1), control_hidden_states=cond,
                    control_hidden_states_scale=self.cscale, return_dict=False)[0].float()
        self.record = False
        acts = {}
        for l in (layers or []):
            a = self.acts[l].float().view(B * NL, self.tg, self.tg, -1).permute(0, 3, 1, 2)
            a = F.adaptive_avg_pool2d(a, GRID).permute(0, 2, 3, 1)
            acts[l] = a.reshape(B, NL, GRID, GRID, -1)
        return v, acts

    @torch.no_grad()
    def continue_video(self, z0, cond, steps=30, shift=3.0, seed=0):
        g = torch.Generator(device=DEV).manual_seed(seed)
        x = torch.randn(z0.shape, generator=g, device=DEV)
        s = torch.linspace(1, 0, steps + 1, device=DEV)
        s = shift * s / (1 + (shift - 1) * s)
        rec_i = int(torch.argmin((s[:-1] - 0.5).abs())); acts = None
        for i in range(steps):
            si, sn = float(s[i]), float(s[i + 1])
            v, a = self.velocity(x, si, cond, [LAYER_GEN] if i == rec_i else None)
            if i == rec_i:
                acts = a[LAYER_GEN]
            x = x + (sn - si) * v
        x[:, :, :LCTX] = z0[:, :, :LCTX]                    # paste the real context back for decoding
        return x, acts


KEYS = ["real_l10_s0.6", "real_l20_s0.3", "real_l20_s0.6", "real_l28_s0.6", "gen"]


def select_items(a):
    import random
    splits = {"train": gen_items("train"), "val": gen_items("val")}
    for sp, mx in [("train", a.max_train), ("val", a.max_val)]:
        random.Random(0).shuffle(splits[sp])
        if mx: splits[sp] = splits[sp][:mx]
    return splits


def extract(a):
    """Shard a.shard of a.nshards: DiT activations (+ generated val videos) -> {cache}/<split>_s<shard>_*."""
    wan = Wan()
    splits = select_items(a)
    for sp, items in splits.items():
        items = items[a.shard::a.nshards]
        N = len(items); pre = f"{a.cache}/{sp}_s{a.shard}"
        if os.path.exists(f"{pre}_done"):
            continue                                            # resumable after preemption
        feats = {k: np.lib.format.open_memmap(f"{pre}_{k}.npy", mode="w+", dtype=np.float16,
                                              shape=(N, NL, GRID, GRID, wan.dim)) for k in KEYS}
        lab = dict(y=np.zeros((N, NL, GRID, GRID), np.float32), y64=np.zeros((N, NL, 64, 64), bool),
                   v=np.zeros((N, NL), np.float32), valid=np.zeros((N, NL), bool))
        vids = np.lib.format.open_memmap(f"{pre}_vid.npy", mode="w+", dtype=np.uint8,
                                         shape=(N, NFR, 256, 256, 3)) if sp == "val" else None
        t0 = time.time()
        for n, (f, k, s) in enumerate(items):
            d = np.load(f)
            rgb = d["rgb"][s:s + NFR][None]
            y, y64, v, valid = latent_labels(d, k, s)
            for kk, val in zip(["y", "y64", "v", "valid"], [y, y64, v, valid]):
                lab[kk][n] = val.numpy()
            z0 = wan.encode(rgb); cond = wan.condition(rgb)
            g = torch.Generator(device=DEV).manual_seed(1000 * a.shard + n)
            eps = torch.randn(z0.shape, generator=g, device=DEV)
            for sg in sorted(set(float(x.split("_s")[1]) for x in KEYS if x.startswith("real"))):
                _, acts = wan.velocity((1 - sg) * z0 + sg * eps, sg, cond, LAYERS_REAL)
                for l in LAYERS_REAL:
                    if f"real_l{l}_s{sg}" in feats:
                        feats[f"real_l{l}_s{sg}"][n] = acts[l][0].half().cpu().numpy()
            zg, ag = wan.continue_video(z0, cond, steps=a.steps, seed=1000 * a.shard + n)
            feats["gen"][n] = ag[0].half().cpu().numpy()
            if vids is not None:
                vids[n] = wan.decode(zg)[0].numpy()
            print(f"  {sp} {n + 1}/{N} {time.time()-t0:.0f}s", flush=True)
        for m in feats.values():
            m.flush()
        if vids is not None:
            vids.flush()
        np.savez(f"{pre}_lab.npz", **lab)
        json.dump([(f, int(k), int(s)) for f, k, s in items], open(f"{pre}_items.json", "w"))
        open(f"{pre}_done", "w").close()


def load_split(a, sp):
    feats = {k: [] for k in KEYS}; lab = {}; items = []; vids = []
    for i in range(a.nshards):
        pre = f"{a.cache}/{sp}_s{i}"
        for k in KEYS:
            feats[k].append(np.load(f"{pre}_{k}.npy", mmap_mode="r"))
        for kk, x in np.load(f"{pre}_lab.npz").items():
            lab.setdefault(kk, []).append(x)
        items += json.load(open(f"{pre}_items.json"))
        if sp == "val":
            vids.append(np.load(f"{pre}_vid.npy", mmap_mode="r"))
    lab = {k: np.concatenate(v) for k, v in lab.items()}
    keep = np.where(lab["y"][:, 0].sum((1, 2)) >= MIN_TOK)[0]          # same size filter as exp_probe
    print(sp, "items", len(lab["v"]), "kept (size filter)", len(keep), flush=True)
    feats = {k: np.concatenate(v)[keep] for k, v in feats.items()}
    lab = {k: x[keep] for k, x in lab.items()}
    items = [items[i] for i in keep]
    vids = np.concatenate(vids)[keep] if vids else None
    return feats, lab, items, vids


def analyze(a):
    Ftr, Ltr, _, _ = load_split(a, "train")
    Fva, Lva, items, vids = load_split(a, "val")
    dim = Ftr["gen"].shape[-1]
    res = {"n_train": len(Ltr["v"]), "n_val": len(Lva["v"]), "steps": a.steps, "model": REPO, "res": RES}
    fut = set(range(LCTX, NL))
    # ---- KNOWS: probes on DiT activations
    tok = {"v": Lva["v"], "valid": Lva["valid"]}
    for k in KEYS:
        print("probe", k, flush=True)
        p = train_probe(Ftr[k], Ltr, dim, epochs=10)
        m = evaluate(p, Fva[k], Lva)
        res[f"knows_{k}"] = {"all": summ(m, Lva), "future": summ(m, Lva, fut)}
        tok.update({f"knows_{k}_{kk}": x for kk, x in m.items()})
        print(k, "visible", res[f"knows_{k}"]["all"]["iou"]["visible"], "future-hidden",
              res[f"knows_{k}"]["future"]["iou"]["hidden_all"], res[f"knows_{k}"]["future"]["hit"]["hidden_all"], flush=True)
    cf, ch = copy_forward(Lva)
    res["latent_copy_forward"] = {"all": summ(cf, Lva), "future": summ(cf, Lva, fut)}
    res["latent_chance"] = {"all": summ(ch, Lva), "future": summ(ch, Lva, fut)}
    # ---- SHOWS: read generated vs real video with the frozen V-JEPA encoder probe
    vj = VJEPA()
    probe = QueryProbe(vj.dim).to(DEV); probe.load_state_dict(torch.load(a.vj_probes, map_location=DEV)["enc"]); probe.eval()
    vframes = np.arange(0, 32, 2)                      # V-JEPA clip inside the 33 frames
    shows = {"gen": {"iou": [], "hit": []}, "real": {"iou": [], "hit": []}}
    vlab = dict(y=[], y64=[], v=[], valid=[])
    for n, (f, k, s) in enumerate(items):
        d = np.load(f)
        y, y64, v, valid = tokens_from_masks(d["amodal"][k], d["vis"][k], d["area"][k], s + vframes)
        for kk, val in zip(vlab, [y, y64, v, valid]):
            vlab[kk].append(val.numpy())
        for name, vid in [("real", d["rgb"][s + vframes]), ("gen", vids[n][vframes])]:
            with torch.no_grad():
                h = vj.encode(torch.as_tensor(np.ascontiguousarray(vid))[None])
                q = query_vec(h[:, 0].float(), y[None, 0].to(DEV))
                lg = probe(h, q)
                shows[name]["iou"].append(iou64(lg, y64[None].to(DEV))[0].cpu().numpy())
                shows[name]["hit"].append(hit16(lg, y[None].to(DEV))[0].cpu().numpy())
    vlab = {k: np.stack(x) for k, x in vlab.items()}
    vfut = set(range(CTX, NT))
    for name in shows:
        m = {k: np.stack(x) for k, x in shows[name].items()}
        res[f"shows_{name}"] = {"all": summ(m, vlab), "future": summ(m, vlab, vfut)}
    cf, ch = copy_forward(vlab)
    res["shows_copy_forward"] = {"all": summ(cf, vlab), "future": summ(cf, vlab, vfut)}
    res["shows_chance"] = {"all": summ(ch, vlab), "future": summ(ch, vlab, vfut)}
    tok.update({"shows_v": vlab["v"], "shows_valid": vlab["valid"]})
    for name in shows:
        tok.update({f"shows_{name}_{k}": np.stack(x) for k, x in shows[name].items()})
    np.savez(a.out.replace(".json", "_tokens.npz"), **tok)
    vdir = a.out.replace(".json", "_videos"); os.makedirs(vdir, exist_ok=True)
    for n in range(min(a.save_videos, len(items))):
        f, k, s = items[n]; d = np.load(f)
        np.savez_compressed(f"{vdir}/{n:03d}.npz", gen=vids[n], real=d["rgb"][s:s + NFR],
                            amodal=d["amodal"][k][s:s + NFR], vis=d["vis"][k][s:s + NFR])
    json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res.items():
        if isinstance(v, dict):
            print(f"{k:22s} future-hidden iou {v['future']['iou']['hidden_all']}  hit {v['future']['hit']['hidden_all']}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["extract", "analyze"], default="extract")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--vj_probes", default=f"{ROOT}/results/exp_probe_vitl_probes.pt")
    ap.add_argument("--cache", default=f"{ROOT}/results/gencache")
    ap.add_argument("--out", default=f"{ROOT}/results/exp_gen_wan.json")
    ap.add_argument("--max_train", type=int, default=300)
    ap.add_argument("--max_val", type=int, default=150)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--save_videos", type=int, default=12)
    a = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0)
    os.makedirs(a.cache, exist_ok=True)
    extract(a) if a.phase == "extract" else analyze(a)


if __name__ == "__main__":
    main()
