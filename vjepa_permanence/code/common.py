"""Shared pieces: V-JEPA 2 wrapper, Kubric clip dataset, query-conditioned probe, metrics."""
import glob, os, random
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

ROOT = os.environ.get("ROOT", "/insomnia001/depts/edu/users/au2327/permanence")
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
NF, TUB, GRID = 16, 2, 16          # frames per clip, tubelet, spatial tokens per side
NT = NF // TUB                      # temporal tokens (8)
CTX = 4                             # context tokens given to the predictor (first half)
MIN_TOK = 2.0                       # min target size at token 0, in 16x16 patches (smaller is unlocalizable)


# ---------------------------------------------------------------- model
class VJEPA:
    def __init__(self, name="facebook/vjepa2-vitl-fpc64-256", dtype=torch.bfloat16):
        from transformers import AutoModel
        if DEV.type != "cuda":
            dtype = torch.float32
        self.m = AutoModel.from_pretrained(name, torch_dtype=dtype).to(DEV).eval()
        self.dtype = dtype
        self.dim = self.m.config.hidden_size

    @staticmethod
    def norm(rgb):  # rgb uint8 (B,T,H,W,3) -> (B,T,3,H,W) float normalised
        x = torch.as_tensor(rgb).float().div(255).permute(0, 1, 4, 2, 3)
        B, T = x.shape[:2]
        x = ((x.flatten(0, 1) - MEAN) / STD).view(B, T, 3, *x.shape[-2:])
        return x

    def encode(self, rgb):
        """(B,T,H,W,3) uint8 -> (B, T/2, 16, 16, D) encoder features."""
        x = self.norm(rgb).to(DEV).to(self.dtype)
        h = self.m.get_vision_features(pixel_values_videos=x) if hasattr(self.m, "get_vision_features") \
            else self.m(pixel_values_videos=x, skip_predictor=True).last_hidden_state
        B = h.shape[0]
        return h.view(B, -1, GRID, GRID, h.shape[-1])

    def predict_noleak(self, rgb, ctx=CTX, grad=False):
        """Encoder sees ONLY the first `ctx` tokens' frames; predictor forecasts tokens ctx..NT-1.
        (VJEPA2Model.forward runs the encoder on the whole clip, which would leak the future.)
        Returns (enc_ctx (B,ctx,16,16,D), pred (B,NT-ctx,16,16,D))."""
        x = self.norm(rgb).to(DEV).to(self.dtype)
        B = x.shape[0]; P = GRID * GRID; nt = x.shape[1] // TUB
        with torch.no_grad():
            enc_ctx = self.m.encoder(pixel_values_videos=x[:, : ctx * TUB]).last_hidden_state
        full = torch.zeros(B, nt * P, enc_ctx.shape[-1], device=DEV, dtype=enc_ctx.dtype)
        full[:, : ctx * P] = enc_ctx
        cm = [torch.arange(0, ctx * P, device=DEV).unsqueeze(0).repeat(B, 1)]
        tm = [torch.arange(ctx * P, nt * P, device=DEV).unsqueeze(0).repeat(B, 1)]
        with torch.set_grad_enabled(grad):
            po = self.m.predictor(encoder_hidden_states=full, context_mask=cm, target_mask=tm)
        pred = po.last_hidden_state
        if pred.shape[1] == nt * P:          # some versions return context+target
            pred = pred[:, ctx * P:]
        return enc_ctx.view(B, ctx, GRID, GRID, -1), pred.reshape(B, nt - ctx, GRID, GRID, -1)

    def predict(self, rgb, ctx=CTX, grad=False):
        """Predictor forecast of future tokens from the first `ctx` temporal tokens.
        Returns (enc (B,NT,16,16,D), pred (B,NT-ctx,16,16,D))."""
        x = self.norm(rgb).to(DEV).to(self.dtype)
        B = x.shape[0]; P = GRID * GRID
        nt = x.shape[1] // TUB
        cm = [torch.arange(0, ctx * P, device=DEV).unsqueeze(0).repeat(B, 1)]
        tm = [torch.arange(ctx * P, nt * P, device=DEV).unsqueeze(0).repeat(B, 1)]
        with torch.set_grad_enabled(grad):
            o = self.m(pixel_values_videos=x, context_mask=cm, target_mask=tm)
        enc = o.last_hidden_state.view(B, nt, GRID, GRID, -1)
        pred = o.predictor_output.last_hidden_state.view(B, nt - ctx, GRID, GRID, -1)
        return enc, pred


# ---------------------------------------------------------------- data
def tokens_from_masks(amodal, vis, area, frames):
    """amodal (T,128,128) bool, vis/area (T,) for selected frames -> per-token targets.
    Returns y (NT,16,16) soft occupancy, y64 (NT,64,64) bool, v (NT,), valid (NT,)."""
    a = torch.as_tensor(amodal[frames]).float()               # (NF,128,128)
    a = a.view(NT, TUB, 128, 128).mean(1)                     # average the 2 frames of a tubelet
    y = F.adaptive_avg_pool2d(a.unsqueeze(1), GRID).squeeze(1)
    y64 = F.adaptive_avg_pool2d(a.unsqueeze(1), 64).squeeze(1) > 0.5
    v = torch.as_tensor(vis[frames]).view(NT, TUB).mean(1)
    valid = torch.as_tensor(area[frames] > 0).view(NT, TUB).all(1)
    return y, y64, v, valid


def kubric_items(split):
    """Enumerate (file, obj, frames) targets: visible (v>0.8) at token 0, hidden (v<0.2, in frame) later.
    Clips are 16 frames at stride 2 (12 -> 6 fps, ~2.7 s); the start offset (0..4) is chosen per target."""
    files = sorted(f for f in glob.glob(f"{ROOT}/data/kubric/{split}/*.npz") if not f.endswith(".tmp.npz"))
    items = []
    for f in files:
        d = np.load(f)
        T = d["vis"].shape[1]
        for k in range(len(d["ids"])):
            for s in range(0, T - 2 * NF + 1):
                frames = s + np.arange(0, NF * 2, 2)
                y, y64, v, valid = tokens_from_masks(d["amodal"][k], d["vis"][k], d["area"][k], frames)
                if v[0] < 0.8 or not valid[0] or y[0].sum() < MIN_TOK:
                    continue
                if ((v < 0.2) & valid)[1:].any():
                    items.append((f, k, frames)); break
    return items


class KubricClips(torch.utils.data.Dataset):
    def __init__(self, split, max_items=None, seed=0):
        self.items = kubric_items(split)
        if max_items:
            random.Random(seed).shuffle(self.items); self.items = self.items[:max_items]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        f, k, frames = self.items[i]
        d = np.load(f)
        rgb = d["rgb"][frames]
        y, y64, v, valid = tokens_from_masks(d["amodal"][k], d["vis"][k], d["area"][k], frames)
        return dict(rgb=torch.as_tensor(rgb), y=y, y64=y64, v=v, valid=valid)


# ---------------------------------------------------------------- probe
class QueryProbe(nn.Module):
    """Query-conditioned linear probe. For patch feature h and query vector q
    (mean feature over the target's mask at token 0), with LN = LayerNorm without affine:
        logit = a * <LN(h), LN(q)>/D + LN(h)^T U V^T LN(q) + w^T LN(h) + b      (linear in h for a fixed query).
    The explicit similarity term (a init 10) gives a working starting point; U,V learn a low-rank correction."""

    def __init__(self, d, rank=128):
        super().__init__()
        self.U = nn.Linear(d, rank, bias=False); self.V = nn.Linear(d, rank, bias=False)
        nn.init.normal_(self.U.weight, std=0.02); nn.init.normal_(self.V.weight, std=0.02)
        self.w = nn.Linear(d, 1); nn.init.zeros_(self.w.weight); nn.init.constant_(self.w.bias, -3.0)
        self.a = nn.Parameter(torch.tensor(10.0))
        self.ln = nn.LayerNorm(d, elementwise_affine=False)
        self.register_buffer("thr", torch.zeros(()))          # calibrated decision threshold (logit), set after training

    def forward(self, h, q):  # h (B,T,G,G,D), q (B,D) -> logits (B,T,G,G), decision boundary at 0
        h = self.ln(h.float()); q = self.ln(q.float())
        qq = q[:, None, None, None]
        sim = (h * qq).sum(-1) / h.shape[-1]
        return self.a * sim + (self.U(h) * self.V(qq)).sum(-1) + self.w(h).squeeze(-1) - self.thr


def query_vec(enc0, y0):
    """enc0 (B,G,G,D) features at token 0, y0 (B,G,G) soft mask -> (B,D)."""
    w = y0 / y0.flatten(1).sum(1).clamp_min(1e-6)[:, None, None]
    return (enc0.float() * w[..., None]).sum((1, 2))


def iou64(logits, y64):
    """logits (...,16,16), y64 (...,64,64) bool -> IoU per map."""
    p = F.interpolate(logits.flatten(0, -3).unsqueeze(1).float(), size=64, mode="bilinear", align_corners=False)
    p = (p.squeeze(1) > 0).view(y64.shape)
    inter = (p & y64).flatten(-2).sum(-1).float(); union = (p | y64).flatten(-2).sum(-1).float()
    return inter / union.clamp_min(1)


def hit16(logits, y, thr=0.25):
    """logits (...,16,16), y (...,16,16) soft occupancy -> 1 if the argmax patch lies on the object."""
    am = logits.flatten(-2).argmax(-1, keepdim=True)
    return ((y.flatten(-2) > thr).gather(-1, am)).squeeze(-1).float()


def occlusion_age(v, valid, thr=0.2):
    """Per token: tokens since occlusion onset (first hidden token after a visible one); -1 if not hidden."""
    age = torch.full_like(v, -1, dtype=torch.long)
    onset = None
    for t in range(len(v)):
        hidden = bool(v[t] < thr and valid[t])
        if hidden:
            if onset is None:
                onset = t
            age[t] = t - onset
        else:
            onset = None
    return age
