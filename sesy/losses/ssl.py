"""Label-free pretraining of the temporal aggregator and the decoder on top of a frozen GFM, at pixel level.

Views of a sample: x0, its full series; its seasons, x0 aggregated over the dates of one season only (the GFM maps of
x0 are reused); and, for SeSy, an augmented view of its season composites. A pixel's positive is the same location
in the other view; its negatives are the other sampled pixels of the batch, except those of the same sample closer
than `exclude_radius` pixels (likely the same field). Terms are symmetric InfoNCE. Labels are never read.

CMC (Tian et al., 2020; full graph): every pair of seasons, which rewards only what two seasons share.
SeSy (CoMM, Dufumier et al., 2025): x0 against each season, and x0 against the composites view (all seasons
together), which can also reward what only the seasons together carry.
VADeR (Pinheiro et al., 2020): no seasons; two augmented views of x0 (crop, flips, noise and a random subset of its
dates each), MoCo-style: keys from a momentum copy of the decoder, negatives from a queue of keys of earlier batches.

sesy.run recomputes the BatchNorm statistics on full series at the end of pretraining and saves the decoder.
"""

from __future__ import annotations

import copy
from itertools import chain, combinations

import torch
import torch.nn as nn
import torch.nn.functional as F

from sesy.constants import N_SLOTS
from sesy.losses.bcl import BCLProj
from sesy.models.sesy import season_masks
from sesy.utils.softmax import cross_entropy

MASKED = -1e4  # logit of an excluded negative (|logit| <= 1 / tau otherwise)


def frame_size(x: dict) -> tuple[int, int]:
    return tuple(next(iter(x["frames"].values())).shape[-2:])


def season_presence(season: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[B, N_SLOTS]: whether each sample has a valid date in each season."""
    return ((season[:, :, None] == torch.arange(N_SLOTS, device=season.device)) & valid[:, :, None]).any(1)


def to_grid(rc: torch.Tensor, size) -> torch.Tensor:
    """Pixel (row, col) -> grid_sample coordinates (x, y) in [-1, 1] (align_corners=False)."""
    H, W = size
    return torch.stack([(rc[..., 1].float() + 0.5) / W * 2 - 1, (rc[..., 0].float() + 0.5) / H * 2 - 1], -1)


def gather(feats: torch.Tensor, rc: torch.Tensor, size) -> torch.Tensor:
    """Features [B, C, h, w] read bilinearly at the pixels rc [B, n, 2] of a size-(H, W) frame -> [B * n, C]
    (the values F.interpolate to (H, W) would give there)."""
    g = to_grid(rc, size)[:, :, None].to(feats.dtype)
    out = F.grid_sample(feats, g, mode="bilinear", padding_mode="border", align_corners=False)  # [B, C, n, 1]
    return out[..., 0].permute(0, 2, 1).reshape(-1, feats.shape[1])


def info_nce(q: torch.Tensor, k: torch.Tensor, sample: torch.Tensor, rc: torch.Tensor, tau: float,
             radius: float) -> torch.Tensor:
    """Symmetric InfoNCE: q[i] and k[i] are positives; pairs of one sample closer than `radius` are not negatives."""
    logits = q.float() @ k.float().T / tau
    d2 = (rc[:, None].float() - rc[None].float()).pow(2).sum(-1)
    near = (sample[:, None] == sample[None]) & (d2 < radius ** 2)
    near.fill_diagonal_(False)
    logits = logits.masked_fill(near, MASKED)
    labels = torch.arange(len(q), device=q.device)
    return 0.5 * (cross_entropy(logits, labels) + cross_entropy(logits.T, labels))


class _PixelSSL(nn.Module):
    def __init__(self, decoder: nn.Module, n_anchors: int = 1024, tau: float = 0.1, hidden_dim: int = 512,
                 out_dim: int = 128, exclude_radius: float = 4.0, views=None):
        super().__init__()
        self.decoder = decoder
        self.proj = BCLProj(decoder.head.conv_seg.in_channels, hidden_dim, out_dim)
        self.n_anchors, self.tau, self.radius = int(n_anchors), float(tau), float(exclude_radius)
        self.views = views

    def locations(self, B: int, size, device) -> tuple[torch.Tensor, torch.Tensor]:
        """n_anchors // B distinct pixels per sample: rc [B, n, 2] and the sample of each, flattened [B * n]."""
        H, W = size
        n = max(min(self.n_anchors // B, H * W), 1)
        idx = torch.rand(B, H * W, device=device).argsort(1)[:, :n]
        rc = torch.stack([idx // W, idx % W], -1)
        return rc, torch.arange(B, device=device).repeat_interleave(n)

    def project(self, v: torch.Tensor) -> torch.Tensor:
        return self.proj(v[:, :, None, None]).flatten(1)

    def term(self, q, k, sample, rc, keep=None):
        if keep is not None:
            q, k, sample, rc = q[keep], k[keep], sample[keep], rc[keep]
        return info_nce(q, k, sample, rc, self.tau, self.radius) if len(q) > 1 else None

    def season_views(self, x: dict):
        grids, valid, time, season = self.decoder.per_date_features(x)
        fs = self.decoder.decode_masked(grids, valid, time, season, season_masks(), [N_SLOTS])
        return grids, valid, time, season, fs, season_presence(season, valid)


class CMCObjective(_PixelSSL):
    def forward(self, x: dict, target=None) -> dict:
        size = frame_size(x)
        _, valid, _, _, fs, present = self.season_views(x)
        B = valid.shape[0]
        rc, sample = self.locations(B, size, valid.device)
        z = [self.project(gather(fs[k * B:(k + 1) * B], rc, size)) for k in range(N_SLOTS)]
        flat = rc.reshape(-1, 2)
        terms = [self.term(z[i], z[j], sample, flat, present[sample, i] & present[sample, j])
                 for i, j in combinations(range(N_SLOTS), 2)]
        terms = [t for t in terms if t is not None]
        loss = torch.stack(terms).mean() if terms else fs.sum() * 0.0
        return {"loss": loss, "nce": loss.detach(), "terms": torch.tensor(float(len(terms)))}


class SeSySSLObjective(_PixelSSL):
    def forward(self, x: dict, target=None) -> dict:
        if "composites" not in x:
            raise KeyError(f"{type(self).__name__} needs the season composites of each sample (dataset.composites)")
        size = frame_size(x)
        grids, valid, time, season, fs, present = self.season_views(x)
        f0 = self.decoder.decode_grids(grids, valid, time)
        B = valid.shape[0]
        rc, sample = self.locations(B, size, valid.device)
        flat = rc.reshape(-1, 2)
        z0 = self.project(gather(f0, rc, size))
        terms = [self.term(z0, self.project(gather(fs[k * B:(k + 1) * B], rc, size)), sample, flat, present[sample, k])
                 for k in range(N_SLOTS)]

        H, W = size
        index = torch.arange(H * W, device=valid.device).view(1, H, W).expand(B, H, W).contiguous()
        xc, where = self.views(x["composites"], index) if self.views is not None else (x["composites"], index)
        fc = self.decoder.decode_features(xc)
        rc_c, sample_c = self.locations(B, size, valid.device)
        src = torch.gather(where.reshape(B, -1), 1, rc_c[..., 0] * W + rc_c[..., 1])  # x0 pixel behind each one
        rc_0 = torch.stack([src // W, src % W], -1)
        terms.append(self.term(self.project(gather(f0, rc_0, size)), self.project(gather(fc, rc_c, size)),
                               sample_c, rc_0.reshape(-1, 2)))
        terms = [t for t in terms if t is not None]
        loss = torch.stack(terms).mean()
        return {"loss": loss, "nce": loss.detach(), "terms": torch.tensor(float(len(terms)))}


def drop_dates(x: dict, keep: float) -> dict:
    """x with a random `keep` fraction (at least one) of each sample's valid dates; the others get slot -1, so the
    GFM skips them. Paired sensors: a date is kept or dropped for all of them."""
    slots = x["slot"]
    shapes = {tuple(v.shape) for v in slots.values()}
    if len(shapes) != 1:
        raise ValueError(f"drop_dates needs paired sensors (one T for all), got {shapes}")
    valid = torch.stack([v >= 0 for v in slots.values()]).any(0)
    n = valid.sum(1)
    k = torch.minimum((n.float() * keep).round().long().clamp(min=1), n)
    rank = torch.rand(valid.shape, device=valid.device).masked_fill(~valid, 2.0).argsort(1).argsort(1)
    kept = valid & (rank < k[:, None])
    return dict(x, slot={s: v.masked_fill(~kept, -1) for s, v in slots.items()})


def matches(w1: torch.Tensor, w2: torch.Tensor, n: int):
    """Index maps of two views [B, H, W] (source pixel of each output pixel) -> n pixels per sample of view 1 whose
    source pixel is also in view 2: (rc1, rc2) [B, n, 2] and keep [B, n] (False: padding, the views overlap less)."""
    B, H, W = w1.shape
    inv2 = torch.full((B, H * W), -1, dtype=torch.long, device=w1.device)
    inv2.scatter_(1, w2.reshape(B, -1).long(), torch.arange(H * W, device=w1.device).expand(B, -1).contiguous())
    in2 = torch.gather(inv2, 1, w1.reshape(B, -1).long())
    top, p1 = torch.rand(B, H * W, device=w1.device).masked_fill(in2 < 0, -1.0).topk(min(n, H * W), dim=1)
    p2 = torch.gather(in2, 1, p1).clamp(min=0)
    return torch.stack([p1 // W, p1 % W], -1), torch.stack([p2 // W, p2 % W], -1), top >= 0


class VADeRObjective(_PixelSSL):
    """VADeR on the decoder. Queries: n_anchors pixels of view 1 (decoder, projector); positive: the same scene pixel
    in view 2 through the momentum copies; negatives: the queue only (other images, as in the paper). One-directional
    InfoNCE, as MoCo."""

    ONLINE = ("aggregator", "neck", "head")

    def __init__(self, decoder: nn.Module, views, n_anchors: int = 1024, tau: float = 0.07, hidden_dim: int = 512,
                 out_dim: int = 128, keep_dates: float = 0.5, queue_size: int = 65536, momentum: float = 0.999):
        if views is None:
            raise ValueError("VADeR needs augmented views")
        super().__init__(decoder, n_anchors, tau, hidden_dim, out_dim, 0.0, views)
        if not 0 < keep_dates <= 1 or not 0 <= momentum < 1:
            raise ValueError(f"keep_dates must be in (0, 1] and momentum in [0, 1), got {keep_dates}, {momentum}")
        self.keep_dates, self.momentum = float(keep_dates), float(momentum)
        self.key = nn.ModuleDict({n: copy.deepcopy(getattr(decoder, n)) for n in self.ONLINE})
        self.key_proj = copy.deepcopy(self.proj)
        for p in chain(self.key.parameters(), self.key_proj.parameters()):
            p.requires_grad_(False)
        self.register_buffer("queue", F.normalize(torch.randn(int(queue_size), int(out_dim)), dim=1))
        self.register_buffer("queue_ptr", torch.zeros((), dtype=torch.long))

    @torch.no_grad()
    def momentum_update(self) -> None:
        online = [getattr(self.decoder, n) for n in self.ONLINE] + [self.proj]
        target = [self.key[n] for n in self.ONLINE] + [self.key_proj]
        for a, b in zip(online, target):
            for pa, pb in zip(a.parameters(), b.parameters()):
                pb.mul_(self.momentum).add_(pa.detach(), alpha=1 - self.momentum)

    @torch.no_grad()
    def keys(self, x: dict, rc: torch.Tensor, size) -> torch.Tensor:
        grids, valid, time, _ = self.decoder.per_date_features(x)
        f = self.key["head"].features(self.key["neck"](self.key["aggregator"](grids, valid, time)))
        return self.key_proj(gather(f, rc, size)[:, :, None, None]).flatten(1)

    @torch.no_grad()
    def enqueue(self, k: torch.Tensor) -> None:
        K = self.queue.shape[0]
        k = k[-K:]
        idx = (self.queue_ptr + torch.arange(len(k), device=k.device)) % K
        self.queue[idx] = k.to(self.queue.dtype)
        self.queue_ptr.copy_((self.queue_ptr + len(k)) % K)

    def forward(self, x: dict, target=None) -> dict:
        size = frame_size(x)
        H, W = size
        B = x["lat"].shape[0]
        index = torch.arange(H * W, device=x["lat"].device).view(1, H, W).expand(B, H, W).contiguous()
        x1, w1 = self.views(drop_dates(x, self.keep_dates), index)
        x2, w2 = self.views(drop_dates(x, self.keep_dates), index)
        rc1, rc2, keep = matches(w1, w2, max(self.n_anchors // B, 1))
        keep = keep.reshape(-1)
        q = self.project(gather(self.decoder.decode_features(x1), rc1, size))
        training = self.training and torch.is_grad_enabled()
        if training:
            self.momentum_update()
        k = self.keys(x2, rc2, size)
        q, k = q[keep].float(), k[keep].float()
        if not len(q):
            return {"loss": q.sum() * 0.0, "nce": q.new_zeros(()), "terms": torch.tensor(0.0)}
        logits = torch.cat([(q * k).sum(1, keepdim=True), q @ self.queue.clone().T], 1) / self.tau
        loss = cross_entropy(logits, torch.zeros(len(q), dtype=torch.long, device=q.device))
        if training:
            self.enqueue(k)
        return {"loss": loss, "nce": loss.detach(), "terms": torch.tensor(1.0)}
