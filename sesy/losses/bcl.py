"""Pixel-level balanced supervised contrastive term (PL-BCL) and its projection head.

For an anchor a with label y_a and a pool Pi (sampled pixels and class prototypes), with Pi_j the members of
class j and P(a) = Pi_{y_a}:

    l(a) = -1/|P(a)| sum_{p in P(a)} log( exp(a.p / tau) / sum_j 1/|Pi_j| sum_{q in Pi_j} exp(a.q / tau) )

The class-averaged denominator is a log-sum-exp over the pool with offsets -log|Pi_{y_q}|, so it goes through
sesy.utils.softmax.log_softmax (no Softmax Collapse or Cancellation).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from sesy.utils.softmax import log_softmax


class BCLProj(nn.Module):
    """1x1 conv -> GroupNorm(hidden / 16 groups) -> ReLU -> 1x1 conv -> L2 normalisation (PL-BCL)."""

    def __init__(self, in_channels: int, hidden_dim: int = 512, out_dim: int = 128):
        super().__init__()
        self.in_layer = nn.Conv2d(in_channels, hidden_dim, kernel_size=1)
        self.norm = nn.GroupNorm(hidden_dim // 16, hidden_dim)
        self.act = nn.ReLU()
        self.out = nn.Conv2d(hidden_dim, out_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.out(self.act(self.norm(self.in_layer(x)))), dim=1)


def sample_pixels(z: torch.Tensor, target: torch.Tensor, n: int, ignore_index: int, num_classes: int):
    """Up to `n` pixels drawn uniformly without replacement among the labelled pixels of z [B, D, H, W]
    (target [B, H, W]): features [m, D] and labels [m]."""
    t = target.reshape(-1)
    ok = (t != ignore_index) & (t >= 0) & (t < num_classes)
    idx = ok.nonzero().squeeze(1)
    idx = idx[torch.randperm(idx.numel(), device=idx.device)[:n]]
    H, W = z.shape[-2:]
    b, p = idx // (H * W), idx % (H * W)
    return z.flatten(2)[b, :, p], t[idx]


def balanced_supcon(anchors: torch.Tensor, anchor_labels: torch.Tensor, pool: torch.Tensor,
                    pool_labels: torch.Tensor, num_classes: int, tau: float) -> torch.Tensor:
    """Mean of l(a) over the anchors with at least one positive in the pool."""
    s = anchors.float() @ pool.float().T / tau
    counts = torch.bincount(pool_labels, minlength=num_classes).float()
    lsm = log_softmax(s - counts.log()[pool_labels][None], dim=1)
    pos = (anchor_labels[:, None] == pool_labels[None, :]).float()
    n_pos = pos.sum(1)
    keep = (n_pos > 0).float()
    loss = -((lsm * pos).sum(1) / n_pos.clamp(min=1) + counts[anchor_labels].clamp(min=1).log())
    return (loss * keep).sum() / keep.sum().clamp(min=1)
