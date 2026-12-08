"""Official first-generation V-JEPA ViT-L/16 with separate past and target paths."""

import hashlib
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as functional
from torch import nn


MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "V-JEPA1"
SOURCE_COMMIT = "51c59d518fc63c08464af6de585f78ac0c7ed4d5"
CHECKPOINT_SHA256 = "0cd3bfce97d04891a31eac70d573ef94f423d858a6b0dc0b3ddf5f8d00b33fe4"
CHECKPOINT_BYTES = 5_143_105_394
SPATIAL_GRID = 14
DIMENSION = 1024
CONTEXT_TUBELETS = 4
CLIP_TUBELETS = 8


def time_indices(batch_size, start, stop, device):
    """Return ascending native token IDs for a half-open interval of tubelets."""
    spatial_tokens = SPATIAL_GRID ** 2
    indices = torch.arange(start * spatial_tokens, stop * spatial_tokens, device=device)
    return indices.expand(batch_size, -1)


def prepare_pixels(rgb, expected_frames, device):
    """Resize the complete 256-square field to 224 and return normalized B,C,T,H,W."""
    pixels = torch.as_tensor(rgb)
    if pixels.dtype != torch.uint8:
        raise TypeError("V-JEPA expects uint8 RGB.")
    if pixels.ndim != 5 or tuple(pixels.shape[1:]) != (expected_frames, 256, 256, 3):
        raise ValueError(f"Expected RGB shape [B, {expected_frames}, 256, 256, 3].")
    batch_size = pixels.shape[0]
    planes = pixels.to(device).permute(0, 1, 4, 2, 3).reshape(-1, 3, 256, 256).float()
    planes = functional.interpolate(planes, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
    mean = planes.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = planes.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    normalized = (planes.div_(255.0) - mean) / std
    return normalized.view(batch_size, expected_frames, 3, 224, 224).transpose(1, 2).contiguous()


def build_backbones(source):
    """Instantiate Meta's pinned encoder and learned-mask predictor on the meta device."""
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != SOURCE_COMMIT:
        raise ValueError(f"Unexpected V-JEPA checkout at {commit}.")
    sys.path.insert(0, str(source))
    try:
        from src.models import predictor, vision_transformer
    finally:
        sys.path.pop(0)
    for module in (vision_transformer, predictor):
        if not Path(module.__file__).resolve().is_relative_to(source.resolve()):
            raise ImportError(f"V-JEPA module collision: {module.__file__}")
    grid = dict(img_size=224, patch_size=16, num_frames=16, tubelet_size=2, uniform_power=True)
    with torch.device("meta"):
        encoder = vision_transformer.vit_large(**grid)
        forecaster = predictor.vit_predictor(
            **grid, embed_dim=DIMENSION, predictor_embed_dim=384, depth=12,
            num_heads=16, use_mask_tokens=True, num_mask_tokens=2, zero_init_mask_tokens=True,
        )
    return encoder, forecaster


def load_backbone(backbone, weights, device):
    """Strictly load the DDP-wrapped checkpoint tensors into a bare Meta backbone."""
    prefix = "module.backbone."
    if not all(name.startswith(prefix) for name in weights):
        raise ValueError("Unexpected key prefix in the V-JEPA checkpoint.")
    tensors = {name.removeprefix(prefix): tensor for name, tensor in weights.items()}
    backbone.load_state_dict(tensors, strict=True, assign=True)
    return backbone.to(device).eval()


class VJEPA1(nn.Module):
    """Frozen online V-JEPA encoder and differentiable pretrained predictor."""

    source_commit = SOURCE_COMMIT
    checkpoint_sha256 = CHECKPOINT_SHA256
    dim = DIMENSION

    def __init__(self, device="cuda"):
        """Load verified Meta weights into the online encoder and predictor on device."""
        super().__init__()
        self.device = torch.device(device)
        checkpoint_path = MODEL_DIR / "vitl16.pth.tar"
        if checkpoint_path.stat().st_size != CHECKPOINT_BYTES:
            raise ValueError("V-JEPA checkpoint length mismatch.")
        with checkpoint_path.open("rb") as checkpoint_file:
            if hashlib.file_digest(checkpoint_file, "sha256").hexdigest() != self.checkpoint_sha256:
                raise ValueError("V-JEPA checkpoint SHA-256 mismatch.")
        checkpoint = torch.load(checkpoint_path, weights_only=True, map_location="cpu", mmap=True)
        encoder, predictor = build_backbones(MODEL_DIR / "jepa")
        self.encoder = load_backbone(encoder, checkpoint["encoder"], self.device).requires_grad_(False)
        self.predictor = load_backbone(predictor, checkpoint["predictor"], self.device)
        self.encoder.eval()
        if self.predictor.num_mask_tokens != 2:
            raise ValueError("Both official predictor mask tokens are required.")

    @torch.no_grad()
    def encode_full(self, rgb):
        """Encode all sixteen source frames to frozen B,8,14,14,1024 target features."""
        pixels = prepare_pixels(rgb, 16, self.device)
        encoded = self.encoder(pixels)
        return encoded.reshape(len(pixels), CLIP_TUBELETS, SPATIAL_GRID, SPATIAL_GRID, DIMENSION)

    def _encode_observations(self, rgb, count):
        """Encode observed tubelets only, preserving the official 16-frame position grid."""
        pixels = prepare_pixels(rgb, count * 2, self.device)
        padded = functional.pad(pixels, (0, 0, 0, 0, 0, 16 - count * 2))
        observed = time_indices(len(pixels), 0, count, self.device)
        encoded = self.encoder(padded, masks=observed)
        return encoded.reshape(len(pixels), count, SPATIAL_GRID, SPATIAL_GRID, DIMENSION)

    @torch.no_grad()
    def encode_context(self, rgb):
        """Encode exactly the eight observed frames into B,4,14,14,1024 context features."""
        return self._encode_observations(rgb, CONTEXT_TUBELETS)

    @torch.no_grad()
    def encode_single(self, rgb):
        """Encode each pair independently at native tubelet position zero, in clip order."""
        pixels = torch.as_tensor(rgb)
        if pixels.ndim != 5 or pixels.shape[1] != 16:
            raise ValueError("The single-tubelet control requires a sixteen-frame clip.")
        independent = [self._encode_observations(pair, 1) for pair in pixels.split(2, dim=1)]
        return torch.cat(independent, dim=1)

    def forecast(self, context):
        """Predict B,4,14,14,1024 future features from four observed temporal token grids."""
        if context.ndim != 5 or tuple(context.shape[1:]) != (4, SPATIAL_GRID, SPATIAL_GRID, DIMENSION):
            raise ValueError("Expected four native context token grids.")
        batch_size = len(context)
        context_ids = time_indices(batch_size, 0, CONTEXT_TUBELETS, context.device)
        future_ids = time_indices(batch_size, CONTEXT_TUBELETS, CLIP_TUBELETS, context.device)
        predicted = self.predictor(context.reshape(batch_size, -1, DIMENSION), None, context_ids, future_ids, mask_index=0)
        return predicted.reshape(batch_size, CONTEXT_TUBELETS, SPATIAL_GRID, SPATIAL_GRID, DIMENSION)
