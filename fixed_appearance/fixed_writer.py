"""A fixed-anchor appearance residual for four-step V-JEPA forecasts."""

import torch
from torch import nn
from torch.nn import functional as F


class FixedWriter(nn.Module):
    """Write initial appearance at history-estimated locations after the predictor projection."""

    def __init__(self, teacher, grid_size):
        """Copy a fitted 1024-D QueryProbe and cache patch centers in native grid coordinates."""
        super().__init__()
        if grid_size not in (14, 16):
            raise ValueError("Expected a 14 or 16 cell square grid")
        self.grid_size = grid_size
        state = teacher.state_dict()
        for name in ("a", "V.weight", "U.weight", "w.weight", "w.bias", "thr"):
            self.register_buffer(name.replace(".", "_"), state[name].detach().cpu().clone())
        axis = torch.arange(grid_size, dtype=torch.float32) + 0.5
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        centers = torch.stack((x, y), dim=-1).reshape(-1, 2)
        self.register_buffer("centers", centers)
        squared = (centers[:, None] - centers[None]).square().sum(-1)
        radii = 1.5 * torch.arange(1, 4, dtype=torch.float32)
        self.register_buffer("penalty", squared[:, None] / (2 * radii[:, None].square()))
        self.content = nn.Linear(1024, 1)
        self.gate = nn.Linear(1024, 1, bias=False)
        nn.init.zeros_(self.content.weight)
        nn.init.zeros_(self.content.bias)
        nn.init.zeros_(self.gate.weight)

    def similarity(self, patches):
        """Compare every H1 patch with all four historical grids using frozen probe scores."""
        query = patches[:, 0]
        keys = patches.flatten(1, 2)
        direct = (query @ keys.transpose(1, 2)) * (self.a / 1024)
        bilinear = F.linear(query, self.V_weight) @ F.linear(keys, self.U_weight).transpose(1, 2)
        bias = F.linear(keys, self.w_weight, self.w_bias).transpose(1, 2)
        cells = self.grid_size ** 2
        return (direct + bilinear + bias).reshape(len(keys), cells, 4, cells)

    def anchors(self, scores):
        """Update one position per source using peak confidence and spatial concentration."""
        reference = scores[:, :, :1] - self.penalty
        later = scores[:, :, 1:] - self.penalty
        initial = reference.softmax(-1) @ self.centers
        attention = later.softmax(-1)
        matched = attention @ self.centers
        positions = self.centers[:, None] + (matched - initial)
        variance = (attention @ self.centers.square().sum(-1)) - matched.square().sum(-1)
        self_score = scores[:, :, 0].diagonal(dim1=-2, dim2=-1)
        floor = torch.maximum(self.thr, self_score - 5)
        confidence = (later.amax(-1) - floor[..., None]).sigmoid() / (1 + variance.clamp_min(0) / 2)
        anchor = self.centers.expand(len(scores), -1, -1)
        for step in range(3):
            anchor = anchor + confidence[:, :, step, None] * (positions[:, :, step] - anchor)
        return anchor, (self_score - self.thr).sigmoid()

    @torch.no_grad()
    def memory(self, history):
        """Return H1 vectors and fixed Gaussian weights for each destination and source patch."""
        with torch.autocast(history.device.type, enabled=False):
            patches = F.layer_norm(history.float().flatten(2, 3), (1024,))
            anchor, reliability = self.anchors(self.similarity(patches))
            distance = (anchor[:, None] - self.centers[:, None]).square().sum(-1)
            weight = (-distance / (2 * 0.65**2)).exp() * reliability[:, None]
            weight = weight / (0.5 + weight.sum(-1, keepdim=True))
            return patches[:, 0], weight[:, None].expand(-1, 4, -1, -1).flatten(1, 2)

    def forward(self, history, forecast):
        """Add a gated residual to B × 4 × G × G × 1024 projected future features."""
        if history.shape != forecast.shape or history.shape[1:] != (4, self.grid_size, self.grid_size, 1024):
            raise ValueError("Expected matching history and forecast tensors with four time steps")
        identity, weights = self.memory(history)
        centered = identity - identity.mean(1, keepdim=True)
        appearance = F.layer_norm(centered, (1024,))
        gain = 0.5 * self.content(identity).float().tanh()
        gate = 2 * self.gate(F.layer_norm(forecast.flatten(1, 3), (1024,))).float().sigmoid()
        signal = (weights @ (gain * appearance)).float()
        return forecast + (gate * signal).reshape_as(forecast)


def check_writer():
    """Check zero initialization, fixed spatial weights and gradients on both native grids."""
    torch.manual_seed(0)
    probe = nn.Module()
    probe.U = nn.Linear(1024, 128, bias=False)
    probe.V = nn.Linear(1024, 128, bias=False)
    probe.w = nn.Linear(1024, 1)
    probe.register_buffer("a", torch.tensor(10.0))
    probe.register_buffer("thr", torch.tensor(0.0))
    for grid in (14, 16):
        writer = FixedWriter(probe, grid)
        assert sum(p.numel() for p in writer.parameters()) == 2049
        history = torch.randn(1, 4, grid, grid, 1024)
        forecast = torch.randn_like(history, requires_grad=True)
        result = writer(history, forecast)
        torch.testing.assert_close(result, forecast, rtol=0, atol=0)
        result.square().mean().backward()
        assert writer.content.weight.grad.norm() > 0
        assert all(p.grad is None for p in probe.parameters())
        with torch.no_grad():
            writer.content.weight.normal_(0, 0.01)
            writer.gate.weight.normal_(0, 0.01)
        _, weights = writer.memory(history)
        slices = weights.reshape(1, 4, grid**2, grid**2)
        torch.testing.assert_close(slices, slices[:, :1].expand_as(slices))
        assert (weights >= 0).all() and (weights.sum(-1) <= 1.00001).all()
        updated = writer(history, forecast)
        assert (updated - forecast).abs().max() > 0
        updated.square().mean().backward()
        assert writer.gate.weight.grad.norm() > 0
        print(f"FixedWriter passed on {grid} x {grid}")


if __name__ == "__main__":
    check_writer()
