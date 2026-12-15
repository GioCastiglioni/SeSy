# Re-implementation of the SeaMo encoder (Li et al. 2026, Information Fusion 125:103334;
# github.com/danfenghong/Information_Fusion_SeaMo, models_pretrain_seamo.py / models_feature_seamo.py), with the
# parameter names of its backbone checkpoint SeaMo.pth.
"""SeaMo encoder: ViT-B/8 pretrained at 128 px with a masked-image objective on SSL4EO-S12 (S2 L2A, 12 bands, and
S1 GRD) in four seasons. Each modality has its own patch projection and both share the fixed 2D sin-cos positions
(no modality embedding); as in pretraining, the S2 and S1 tokens of one date go through the transformer together.
The season-aware blocks of SeaMo belong to its MAE decoders, which the backbone checkpoint does not contain."""

import logging

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sesy.models.gfm.base import GFMEncoder, load_matching

PATCH = 8
PRETRAIN_SIZE = 128
WIDTH, DEPTH, HEADS = 768, 12, 16
S2_BANDS = ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"]
S1_BANDS = ["VV", "VH"]
PROJ_KEYS = {"optical": "channel_12", "sar": "channel2"}
CHANNELS = {"optical": len(S2_BANDS), "sar": len(S1_BANDS)}


def sincos_2d(dim: int, grid: int) -> torch.Tensor:
    """MAE 2D sin-cos positions [1, grid * grid, dim] (width coordinate first, as SeaMo)."""
    def one_d(d, pos):
        omega = 1.0 / 10000 ** (np.arange(d // 2, dtype=np.float64) / (d / 2.0))
        out = np.einsum("m,d->md", pos.reshape(-1), omega)
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)

    gw, gh = np.meshgrid(np.arange(grid, dtype=np.float64), np.arange(grid, dtype=np.float64))
    emb = np.concatenate([one_d(dim // 2, gw), one_d(dim // 2, gh)], axis=1)
    return torch.from_numpy(emb).float().unsqueeze(0)


class Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.to_qkv = nn.Linear(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        q, k, v = self.to_qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class PatchEmbed(nn.Module):
    def __init__(self, sensors, dim: int):
        super().__init__()
        self.proj_dict = nn.ModuleDict({PROJ_KEYS[s]: nn.Conv2d(CHANNELS[s], dim, PATCH, PATCH) for s in sensors})

    def forward(self, x, sensor: str):
        return self.proj_dict[PROJ_KEYS[sensor]](x).flatten(2).transpose(1, 2)


class SeaMo(GFMEncoder):
    """Single-date SeaMo. features: tokens after blocks `output_layers` as [B, D, H/8, W/8], the S2 and S1 tokens of
    a position averaged (as TerraMind here); no final norm, as the original forward; pooled: mean of the last ones.
    Other input sizes interpolate the positions bilinearly, as models_feature_seamo.py."""

    patch_size = PATCH

    def __init__(self, input_bands: dict, input_size: int = PRETRAIN_SIZE, weights: str | None = None,
                 output_layers: list | None = (3, 5, 7, 11), neck_scales: list | None = (4, 2, 1, 0.5),
                 dim: int = WIDTH, depth: int = DEPTH, num_heads: int = HEADS):
        super().__init__(input_bands, input_size, weights)
        for s, bands in self.input_bands.items():
            expected = {"optical": S2_BANDS, "sar": S1_BANDS}.get(s)
            if expected is None:
                raise ValueError(f"SeaMo reads optical and sar only, got sensor {s!r}")
            if bands != expected:
                raise ValueError(f"SeaMo needs {s} bands {expected} in this order, got {bands}")
        if not self.input_bands:
            raise ValueError("input_bands must contain optical and/or sar")
        if input_size % PATCH:
            raise ValueError(f"input_size must be a multiple of {PATCH}, got {input_size}")
        output_layers = list(output_layers)
        if output_layers != sorted(set(output_layers)) or output_layers[0] < 0 or output_layers[-1] != depth - 1:
            raise ValueError(f"output_layers must be increasing and end at the last block {depth - 1}, got {output_layers}")
        self.width, self.depth, self.output_layers = dim, depth, output_layers
        self.output_dims = [dim] * len(output_layers)
        self.neck_scales = list(neck_scales) if neck_scales is not None else None
        self.patch_embed = PatchEmbed([s for s in ("optical", "sar") if s in self.input_bands], dim)
        self.register_buffer("pos_embed", sincos_2d(dim, PRETRAIN_SIZE // PATCH))  # fixed, as in SeaMo
        self.blocks = nn.ModuleList([Block(dim, num_heads) for _ in range(depth)])
        self.init_weights()

    def _positions(self, grid: int) -> torch.Tensor:
        pos = self.pos_embed
        g = int(round(pos.shape[1] ** 0.5))
        if grid == g:
            return pos
        pos = pos.reshape(1, g, g, -1).permute(0, 3, 1, 2)
        pos = F.interpolate(pos, size=(grid, grid), mode="bilinear")
        return pos.permute(0, 2, 3, 1).reshape(1, grid * grid, -1)

    def _encode(self, x: dict, layers) -> tuple:
        frames = self.single_date(x)
        names = [s for s in ("optical", "sar") if s in frames]  # pretraining order: S2 tokens, then S1
        if not names:
            raise ValueError("x['frames'] has no optical or sar input")
        h, w = frames[names[0]].shape[-2:]
        if h != w or h % PATCH:
            raise ValueError(f"SeaMo needs square images with a side multiple of {PATCH}, got {h}x{w}")
        pos = self._positions(h // PATCH)
        tokens = []
        for s in names:
            if frames[s].shape[1] != CHANNELS[s]:
                raise ValueError(f"{s} has {frames[s].shape[1]} channels, SeaMo needs {CHANNELS[s]}")
            tokens.append(self.patch_embed(frames[s], s) + pos)
        t = torch.cat(tokens, dim=1)
        out = []
        for i, block in enumerate(self.blocks):
            t = block(t)
            if i in layers:
                out.append(torch.stack(t.chunk(len(names), dim=1), dim=1).mean(dim=1))
        return out, h // PATCH

    def features(self, x: dict) -> list:
        out, g = self._encode(x, self.output_layers)
        return [o.permute(0, 2, 1).reshape(o.shape[0], -1, g, g).contiguous() for o in out]

    def pooled(self, x: dict) -> torch.Tensor:
        out, _ = self._encode(x, [self.depth - 1])
        return out[-1].mean(dim=1)

    def load_pretrained(self, path: str, logger=None) -> dict:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        ckpt = ckpt.get("model", ckpt)
        own = set(self.state_dict())
        state = {k: v for k, v in ckpt.items() if k in own}
        skipped = sorted(k for k in ckpt if k not in own)
        (logger or logging.getLogger(__name__)).info(
            f"SeaMo: skipped {len(skipped)} checkpoint tensors (final norm, unused in the original forward, and "
            f"absent sensors): {skipped}")
        return load_matching(self, state, path, logger)
