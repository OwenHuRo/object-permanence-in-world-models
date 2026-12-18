"""Load the released low-resolution DINO-Foresight encoder, projection and masked predictor."""

import argparse
from functools import lru_cache
from pathlib import Path
import pickle
import subprocess
import sys
import zipfile

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision import transforms

from vjepa1_permanence.features import file_digest


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "models/DINO-Foresight"
STAGE = ROOT / "outputs/dino_foresight_permanence/formal"
SOURCE_REV = "3ccd0f75ce08a8b43109a5c5d423823aee0e0f61"
ENCODER_REV = "7764ea0f912e53c92e82eb78a2a1631e92725fc8"
WEIGHTS_REV = "9174a31e86c0ccd4df68c8c51f92ccce3313657a"
WEIGHTS = "e96021094decee440144a56047ac8757905cc5f5f2889b52971094f2fb3cab11"
PCA = "16e897a6f09223192d26684418a157acbe08c9a74c56569707d63b7f15766f2e"
OFFICIAL_LAYERS = [2, 5, 8, 11]
sys.path[:0] = [str(ASSETS / subdir) for subdir in ("source/src", "dinov2", "dependencies")]


class StoredPCA:
    """Hold fitted PCA arrays without installing the original training library."""


class PCAReader(pickle.Unpickler):
    """Read the PCA data container and NumPy reconstruction types in the verified artifact."""

    def find_class(self, module, name):
        """Resolve the exact globals used by the published PCA state."""
        if (module, name) == ("sklearn.decomposition._pca", "PCA"):
            return StoredPCA
        allowed = {("numpy.core.multiarray", "_reconstruct"), ("numpy", "ndarray"),
                   ("_codecs", "encode"), ("numpy", "dtype"), ("numpy.core.multiarray", "scalar")}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unexpected PCA type {module}.{name}")
        return super().find_class(module, name)


@lru_cache(maxsize=1)
def official_state():
    """Validate both release files, source revisions and every fixed PCA tensor."""
    for directory, revision in (("source", SOURCE_REV), ("dinov2", ENCODER_REV)):
        path = ASSETS / directory
        actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(path), "diff", "HEAD", "--name-only"], text=True)
        if actual != revision or dirty.strip():
            raise ValueError(f"Unexpected source version at {path}")
    model_file = ASSETS / "dinof_lowres.ckpt"
    pca_file = ASSETS / "pca_1152.pth"
    if file_digest(model_file) != WEIGHTS or file_digest(pca_file) != PCA:
        raise ValueError("Release asset SHA-256 mismatch")
    with torch.serialization.safe_globals([argparse.Namespace]):
        checkpoint = torch.load(model_file, weights_only=True, map_location="cpu", mmap=True)
    state = checkpoint["state_dict"]
    args = checkpoint["hyper_parameters"]["args"]
    with zipfile.ZipFile(pca_file) as archive:
        member, = [name for name in archive.namelist() if name.endswith("/data.pkl")]
        with archive.open(member) as stream:
            pca = PCAReader(stream).load()
    fitted = pca["pca_model"]
    for key, array in (("pca_mean", fitted.mean_), ("pca_components", fitted.components_),
                       ("mean", pca["mean"]), ("std", pca["std"])):
        np.testing.assert_array_equal(state[key].numpy(), array)
    required = dict(img_size=(224, 448), sequence_length=5, dinov2_variant="vitb14_reg",
                    d_layers=OFFICIAL_LAYERS, loss_type="SmoothL1", beta_smoothl1=.1,
                    masking="simple_replace", train_mask_mode="full_mask", output_activation="none",
                    single_step_sample_train=True, crop_feats=False, seperable_attention=True)
    if any(getattr(args, key) != value for key, value in required.items()):
        raise ValueError("Unsupported low-resolution release configuration")
    return state, args


class FrameEncoder(nn.Module):
    """Extract registered DINOv2 single-frame features in the official 1,152-D PCA space."""

    def __init__(self):
        """Strictly restore the released frozen encoder and preprocessing tensors."""
        super().__init__()
        from dinov2.hub.backbones import dinov2_vitb14_reg
        state, _ = official_state()
        self.encoder = dinov2_vitb14_reg(pretrained=False)
        self.encoder.load_state_dict({k.removeprefix("dino_v2."): v for k, v in state.items()
                                      if k.startswith("dino_v2.")}, strict=True)
        for key in ("pca_components", "pca_mean", "mean", "std"):
            self.register_buffer(key, state[key])
        self.transform = transforms.Compose([
            transforms.Resize((224, 448)), transforms.ToTensor(),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225))])
        self.cache_identity = dict(weights_sha256=WEIGHTS, pca_sha256=PCA, source=SOURCE_REV,
                                   dinov2=ENCODER_REV, release=WEIGHTS_REV, layers=OFFICIAL_LAYERS,
                                   preprocessing="PIL RGB resize 224x448 bilinear, ToTensor, ImageNet",
                                   source_file_sha256=file_digest(Path(__file__)), precision="float32")
        self.requires_grad_(False).eval().cuda()

    @torch.no_grad()
    def encode(self, rgb):
        """Encode uint8 RGB frames in THWC order into independent 16 by 32 PCA maps."""
        images = torch.stack([self.transform(Image.fromarray(np.asarray(frame))) for frame in rgb]).cuda()
        patches = torch.cat(self.encoder.get_intermediate_layers(images, n=OFFICIAL_LAYERS), dim=-1)
        centered = (patches - self.mean) / self.std - self.pca_mean
        return (centered @ self.pca_components.T).reshape(-1, 16, 32, 1152)


def omit_attention_weights(module, inputs, kwargs):
    """Enable PyTorch SDPA on official MHA layers whose diagnostic maps are discarded."""
    return inputs, {**kwargs, "need_weights": False}


class Predictor(nn.Module):
    """Forecast one future PCA map from exactly four observed PCA maps."""

    def __init__(self):
        """Restore every trainable released predictor tensor, including the replacement token."""
        super().__init__()
        from attention_masked import MaskTransformer
        state, args = official_state()
        self.beta = args.beta_smoothl1
        self.embed = nn.Linear(1152, args.hidden_dim)
        self.replace_vector = nn.Parameter(torch.zeros_like(state["replace_vector"]))
        self.maskvit = MaskTransformer(shape=(5, 16, 32), embedding_dim=1152, hidden_dim=args.hidden_dim,
                                       depth=args.layers, heads=args.heads, mlp_dim=args.hidden_dim * 4,
                                       dropout=args.dropout, use_fc_bias=args.use_fc_bias,
                                       seperable_attention=True, seperable_window_size=args.seperable_window_size,
                                       use_first_last=args.use_first_last)
        self.maskvit.fc_in = nn.Identity()
        selected = {k: v for k, v in state.items() if k.startswith(("maskvit.", "embed.")) or k == "replace_vector"}
        self.load_state_dict(selected, strict=True)
        self.attention_hooks = []
        self.cuda().eval()

    def enable_sdpa(self):
        """Discard unused attention weights to reduce the activation footprint."""
        if not self.attention_hooks:
            self.attention_hooks = [m.register_forward_pre_hook(omit_attention_weights, with_kwargs=True)
                                    for m in self.modules() if isinstance(m, nn.MultiheadAttention)]

    def forward(self, context):
        """Accept observed B,4,16,32,1152 features and return the fifth frame on the same grid."""
        if context.shape[1:] != (4, 16, 32, 1152):
            raise ValueError(f"Unexpected context shape {tuple(context.shape)}")
        future = self.replace_vector.expand(len(context), 1, 16, 32, -1)
        tokens = torch.cat((self.embed(context), future), dim=1)
        output, = self.maskvit(tokens)
        return output.reshape(len(context), 5, 16, 32, 1152)[:, -1:]

    def official_masked_output(self, full):
        """Evaluate the upstream full-mask operation on supplied five-frame features for parity."""
        mask = torch.zeros_like(full[..., :1], dtype=torch.bool)
        mask[:, -1] = True
        inputs = torch.where(mask, self.replace_vector.expand_as(full), self.embed(full))
        output, = self.maskvit(inputs)
        return output.reshape_as(full)[:, -1:]
