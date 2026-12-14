"""Position and identity embeddings added to the season tokens."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def sincos_2d(h: int, w: int, dim: int, temperature: float = 10000.0) -> torch.Tensor:
    """Fixed 2-D sin-cos code [1, dim, h, w] (MoCo-v3); channels are [sin(r), cos(r), sin(c), cos(c)]."""
    if dim % 4:
        raise ValueError(f"2-D sin-cos positions need dim divisible by 4, got {dim}")
    q = dim // 4
    omega = 1.0 / temperature ** (torch.arange(q, dtype=torch.float32) / q)
    r, c = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32),
                          indexing="ij")
    out_r = r.flatten()[:, None] * omega[None]
    out_c = c.flatten()[:, None] * omega[None]
    emb = torch.cat([out_r.sin(), out_r.cos(), out_c.sin(), out_c.cos()], dim=1)
    return emb.view(h, w, dim).permute(2, 0, 1).unsqueeze(0)


class SinCosPosition2D(nn.Module):
    """Sin-cos code built on a reference grid and bicubically resized to the actual grid."""

    def __init__(self, dim: int, ref_grid: tuple[int, int]):
        super().__init__()
        self.dim = dim
        self.ref_grid = (int(ref_grid[0]), int(ref_grid[1]))
        self.register_buffer("ref", sincos_2d(*self.ref_grid, dim), persistent=False)

    def forward(self, h: int, w: int) -> torch.Tensor:
        """[h * w, dim], row-major like `Tensor.flatten(2)` of a [.., h, w] map."""
        pe = self.ref
        if (h, w) != self.ref_grid:
            pe = F.interpolate(pe, size=(h, w), mode="bicubic", align_corners=False)
        return pe.flatten(2)[0].transpose(0, 1)


class LearnedEmbedding(nn.Module):
    """A table of `n` learned vectors (sensor or season identity), trunc-normal std 0.02."""

    def __init__(self, n: int, dim: int, std: float = 0.02):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(n, dim))
        nn.init.trunc_normal_(self.weight, std=std)

    def forward(self, idx=None) -> torch.Tensor:
        return self.weight if idx is None else self.weight[idx]
