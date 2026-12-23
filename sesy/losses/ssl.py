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
SeSy-MoCo: CoMM with the seasons as modalities over the two VADeR views: x' against x'', and each full view against
every season of the other view (the full series, the one used downstream, is the query), keys from the momentum copy.
CMC-MoCo: CMC with the keys and negatives of MoCo (a momentum copy and a queue of earlier keys per season), as the
memory bank of the original CMC; views and pairs of seasons as in CMC.

sesy.run recomputes the BatchNorm statistics on full series at the end of pretraining and saves the decoder.
"""

from __future__ import annotations

import copy
from itertools import chain, combinations, permutations
from types import SimpleNamespace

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
    NEEDS_VIEWS = True

    def __init__(self, decoder: nn.Module, views=None, n_anchors: int = 1024, tau: float = 0.07, hidden_dim: int = 512,
                 out_dim: int = 128, keep_dates: float = 0.5, queue_size: int = 65536, momentum: float = 0.999):
        if views is None and self.NEEDS_VIEWS:
            raise ValueError(f"{type(self).__name__} needs augmented views")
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
    def key_seasons(self, grids, valid, time, season) -> torch.Tensor:
        """decode_masked through the momentum copies (it only reads aggregator, neck and head)."""
        key = SimpleNamespace(aggregator=self.key["aggregator"], neck=self.key["neck"], head=self.key["head"])
        return type(self.decoder).decode_masked(key, grids, valid, time, season, season_masks(), [N_SLOTS])

    @torch.no_grad()
    def keys(self, x: dict, rc: torch.Tensor, size) -> torch.Tensor:
        grids, valid, time, _ = self.decoder.per_date_features(x)
        f = self.key["head"].features(self.key["neck"](self.key["aggregator"](grids, valid, time)))
        return self.key_proj(gather(f, rc, size)[:, :, None, None]).flatten(1)

    def moco_term(self, q: torch.Tensor, k: torch.Tensor, keep: torch.Tensor, queue=None):
        """InfoNCE of the queries q against their keys k (positives) and the queue (negatives), over the rows `keep`."""
        q, k = q[keep].float(), k[keep].float()
        if not len(q):
            return None
        queue = self.queue if queue is None else queue
        logits = torch.cat([(q * k).sum(1, keepdim=True), q @ queue.clone().T], 1) / self.tau
        return cross_entropy(logits, torch.zeros(len(q), dtype=torch.long, device=q.device))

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


class SeSyMoCoObjective(VADeRObjective):
    """SeSy with MoCo: CoMM with the seasons as modalities over the two views x', x'' of VADeR.
    L = 1/5 [1/2 (L(x', x'') + L(x'', x')) + 1/2 sum_s (L(x', x''_s) + L(x'', x'_s))], x_s: x restricted to the dates of
    season s (its GFM maps are reused). In general L = full_weight * L_full + (1 - full_weight) * mean_s L_s, with
    L_full = 1/2 (L(x', x'') + L(x'', x')) and L_s = 1/2 (L(x', x''_s) + L(x'', x'_s)): full_weight 0.2 gives the CoMM
    weights above, 1 the full-view term only (a symmetric VADeR; the seasons are not decoded). L(a, b): queries of the full view a through the decoder, keys of the same scene
    pixels of b through the momentum copies. Only the full views are queries, so the gradient reaches the full series
    (the downstream input), which has to tell each season of the other view apart from those of other pixels.
    Negatives: a queue of full-view keys, and one queue per season for the season keys (as CMC-MoCo)."""

    def __init__(self, decoder: nn.Module, views=None, n_anchors: int = 1024, tau: float = 0.07, hidden_dim: int = 512,
                 out_dim: int = 128, keep_dates: float = 0.5, queue_size: int = 65536, momentum: float = 0.999,
                 full_weight: float = 0.2):
        super().__init__(decoder, views, n_anchors, tau, hidden_dim, out_dim, keep_dates, queue_size, momentum)
        if not 0 <= full_weight <= 1:
            raise ValueError(f"full_weight must be in [0, 1], got {full_weight}")
        self.full_weight = float(full_weight)
        self.register_buffer("season_queue", F.normalize(torch.randn(N_SLOTS, int(queue_size), int(out_dim)), dim=-1))
        self.register_buffer("season_queue_ptr", torch.zeros(N_SLOTS, dtype=torch.long))

    @torch.no_grad()
    def keys_from(self, grids, valid, time, rc, size) -> torch.Tensor:
        f = self.key["head"].features(self.key["neck"](self.key["aggregator"](grids, valid, time)))
        return self.key_proj(gather(f, rc, size)[:, :, None, None]).flatten(1)

    @torch.no_grad()
    def season_keys(self, grids, valid, time, season, rc, size) -> list[torch.Tensor]:
        B = valid.shape[0]
        f = self.key_seasons(grids, valid, time, season)
        return [self.key_proj(gather(f[s * B:(s + 1) * B], rc, size)[:, :, None, None]).flatten(1)
                for s in range(N_SLOTS)]

    @torch.no_grad()
    def enqueue_season(self, k: torch.Tensor, s: int) -> None:
        K = self.season_queue.shape[1]
        k = k[-K:]
        idx = (self.season_queue_ptr[s] + torch.arange(len(k), device=k.device)) % K
        self.season_queue[s, idx] = k.to(self.season_queue.dtype)
        self.season_queue_ptr[s] = (self.season_queue_ptr[s] + len(k)) % K

    def forward(self, x: dict, target=None) -> dict:
        size = frame_size(x)
        H, W = size
        B = x["lat"].shape[0]
        index = torch.arange(H * W, device=x["lat"].device).view(1, H, W).expand(B, H, W).contiguous()
        x1, w1 = self.views(drop_dates(x, self.keep_dates), index)
        x2, w2 = self.views(drop_dates(x, self.keep_dates), index)
        n = max(self.n_anchors // B, 1)
        rc1, rc2, keep = matches(w1, w2, n)
        keep = keep.reshape(-1)
        sample = torch.arange(B, device=keep.device).repeat_interleave(rc1.shape[1])

        g1, v1, t1, s1 = self.decoder.per_date_features(x1)
        g2, v2, t2, s2 = self.decoder.per_date_features(x2)
        q1 = self.project(gather(self.decoder.decode_grids(g1, v1, t1), rc1, size))
        q2 = self.project(gather(self.decoder.decode_grids(g2, v2, t2), rc2, size))
        p1, p2 = season_presence(s1, v1), season_presence(s2, v2)

        training = self.training and torch.is_grad_enabled()
        if training:
            self.momentum_update()
        k1 = self.keys_from(g1, v1, t1, rc1, size)
        k2 = self.keys_from(g2, v2, t2, rc2, size)
        full = [t for t in (self.moco_term(q1, k2, keep), self.moco_term(q2, k1, keep)) if t is not None]
        seasonal = []
        with_seasons = self.full_weight < 1
        if with_seasons:
            ks1 = self.season_keys(g1, v1, t1, s1, rc1, size)
            ks2 = self.season_keys(g2, v2, t2, s2, rc2, size)
            for s in range(N_SLOTS):
                seasonal.append(self.moco_term(q1, ks2[s], keep & p2[sample, s], self.season_queue[s]))
                seasonal.append(self.moco_term(q2, ks1[s], keep & p1[sample, s], self.season_queue[s]))
            seasonal = [t for t in seasonal if t is not None]
        parts = [(self.full_weight, full), (1 - self.full_weight, seasonal)]
        parts = [(w, torch.stack(ts).mean()) for w, ts in parts if ts and w > 0]
        if not parts:
            return {"loss": q1.sum() * 0.0, "nce": q1.new_zeros(()), "terms": torch.tensor(0.0)}
        loss = sum(w * t for w, t in parts) / sum(w for w, _ in parts)
        if training:
            self.enqueue(torch.cat([k1[keep], k2[keep]]).float())
            if with_seasons:
                for s in range(N_SLOTS):
                    self.enqueue_season(torch.cat([ks1[s][keep & p1[sample, s]],
                                                   ks2[s][keep & p2[sample, s]]]).float(), s)
        return {"loss": loss, "nce": loss.detach(), "terms": torch.tensor(float(len(full) + len(seasonal)))}


class CMCMoCoObjective(VADeRObjective):
    """CMC with MoCo: every ordered pair of seasons (s, t) of the pixels of x0, as CMCObjective. x0 is augmented once
    as a view of VADeR (a random `keep_dates` of its dates; crop, flips and noise with `views`) and its seasons share
    it (the original CMC augments the image before splitting it into views). The seasons reuse the GFM maps of x0. Query: season s through the decoder; positive: the
    same pixel in season t through the momentum copies; negatives: a queue of earlier keys of season t (one queue per
    season, as the memory bank per view of CMC). Both directions of a pair are terms of their own."""

    NEEDS_VIEWS = False

    def __init__(self, decoder: nn.Module, views=None, n_anchors: int = 1024, tau: float = 0.07, hidden_dim: int = 512,
                 out_dim: int = 128, keep_dates: float = 0.5, queue_size: int = 65536, momentum: float = 0.999):
        super().__init__(decoder, views, n_anchors, tau, hidden_dim, out_dim, keep_dates, queue_size, momentum)
        self.register_buffer("queue", F.normalize(torch.randn(N_SLOTS, int(queue_size), int(out_dim)), dim=-1))
        self.register_buffer("queue_ptr", torch.zeros(N_SLOTS, dtype=torch.long))

    @torch.no_grad()
    def enqueue_season(self, k: torch.Tensor, t: int) -> None:
        K = self.queue.shape[1]
        k = k[-K:]
        idx = (self.queue_ptr[t] + torch.arange(len(k), device=k.device)) % K
        self.queue[t, idx] = k.to(self.queue.dtype)
        self.queue_ptr[t] = (self.queue_ptr[t] + len(k)) % K

    def forward(self, x: dict, target=None) -> dict:
        size = frame_size(x)
        if self.keep_dates < 1:
            x = drop_dates(x, self.keep_dates)
        if self.views is not None:
            H, W = size
            B = x["lat"].shape[0]
            x, _ = self.views(x, torch.arange(H * W, device=x["lat"].device).view(1, H, W).expand(B, H, W).contiguous())
        grids, valid, time, season, fs, present = self.season_views(x)
        B = valid.shape[0]
        rc, sample = self.locations(B, size, valid.device)
        training = self.training and torch.is_grad_enabled()
        if training:
            self.momentum_update()
        fk = self.key_seasons(grids, valid, time, season)
        q = [self.project(gather(fs[s * B:(s + 1) * B], rc, size)) for s in range(N_SLOTS)]
        with torch.no_grad():
            k = [self.key_proj(gather(fk[s * B:(s + 1) * B], rc, size)[:, :, None, None]).flatten(1)
                 for s in range(N_SLOTS)]
        terms = [self.moco_term(q[s], k[t], present[sample, s] & present[sample, t], self.queue[t])
                 for s, t in permutations(range(N_SLOTS), 2)]
        terms = [t for t in terms if t is not None]
        loss = torch.stack(terms).mean() if terms else fs.sum() * 0.0
        if training:
            for t in range(N_SLOTS):
                self.enqueue_season(k[t][present[sample, t]].float(), t)
        return {"loss": loss, "nce": loss.detach(), "terms": torch.tensor(float(len(terms)))}
