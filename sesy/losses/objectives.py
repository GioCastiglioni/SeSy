"""Training objectives. Each holds the decoder (`decoder(x) -> logits`, `decoder.decode_features(x, masks)`) and its
own heads, and `forward(x, target)` returns {"loss": ..., and detached terms for the log}.

ce:     lamb * CE(x0), x0 the batch as it comes (no augmentation).
plbcl:  lamb * CE(x0) + mu * BCL, PL-BCL: two augmented views x1, x2; anchors from x1, the context half from x1
        (disjoint from the anchors) and half from x2, plus one prototype per class.
sesy:   lamb * CE(x0) + mu * mean_m BCL_m over the masks m = S, A, W, P, full: anchors from x0 (the segmented
        view, all seasons), split evenly across the masks; the context of mask m from one augmented view x1 seen
        through mask m (only samples with data in a season of m), plus the prototypes.
plbcl_series: x0 a full series carrying its season composites (dataset.composites); lamb * CE(x0) + mu * BCL with
        anchors from x0 and the context half from each of two augmented views of the composites.
sesy_series: same input; lamb * CE(x0) + mu * mean_m BCL_m over m = S, A, W, P, full: anchors from x0 split across
        the masks; the context of a season from x0 aggregated over that season's dates (reusing its GFM maps), the
        context of the full mask from the augmented composites.
Prototypes are h(w_c), w_c the classifier weights of class c (the ignored class has none); pixel embeddings are
g(F) with F the UperNet features bilinearly upsampled to the target size, as in PL-BCL.
"""

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm

from sesy.constants import N_SLOTS
from sesy.losses.bcl import BCLProj, balanced_supcon, sample_pixels
from sesy.models.sesy import season_masks
from sesy.utils.softmax import cross_entropy


@contextmanager
def frozen_bn_stats(module: nn.Module):
    """BatchNorm layers keep normalising with batch statistics but do not update their running ones."""
    bns = [m for m in module.modules() if isinstance(m, _BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.momentum = 0.0
    try:
        yield
    finally:
        for m, v in zip(bns, saved):
            m.momentum = v


class CrossEntropyLoss(nn.Module):
    """Cross entropy averaged over non-ignored targets (weighted like torch's 'mean'); 0 instead of NaN when every
    target is ignored. Uses sesy.utils.softmax.cross_entropy (no Softmax Collapse at high-confidence targets)."""

    def __init__(self, ignore_index: int = -100, label_smoothing: float = 0.0, weight: list | None = None):
        super().__init__()
        self.ignore_index = int(ignore_index)
        self.label_smoothing = float(label_smoothing)
        self.register_buffer("weight", torch.tensor(weight, dtype=torch.float) if weight is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return cross_entropy(logits.float(), target, weight=self.weight, ignore_index=self.ignore_index,
                             reduction="mean", label_smoothing=self.label_smoothing)


class CEObjective(nn.Module):
    def __init__(self, decoder: nn.Module, ignore_index: int, lamb: float = 1.0, label_smoothing: float = 0.0,
                 weight: list | None = None):
        super().__init__()
        self.decoder = decoder
        self.ce = CrossEntropyLoss(ignore_index, label_smoothing, weight)
        self.ignore_index = int(ignore_index)
        self.lamb = float(lamb)

    def segmentation_loss(self, x: dict, target: torch.Tensor) -> torch.Tensor:
        return self.ce(self.decoder(x, output_size=target.shape[-2:]), target)

    def forward(self, x: dict, target: torch.Tensor) -> dict:
        ce = self.segmentation_loss(x, target)
        return {"loss": self.lamb * ce, "ce": ce.detach()}


class StandardisedMSE(nn.Module):
    """MSE between channel 0 of the output and the target standardised with (mean, std); non-finite targets are
    left out (0 when none is left)."""

    def __init__(self, mean: float = 0.0, std: float = 1.0):
        super().__init__()
        self.mean, self.std = float(mean), float(std)

    def forward(self, out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        y = (target.float() - self.mean) / self.std
        valid = torch.isfinite(y)
        err = (out[:, 0].float() - y)[valid]
        return (err ** 2).mean() if err.numel() else out.sum() * 0


class RegressionObjective(nn.Module):
    """Per-pixel regression: the 1-channel head predicts the standardised target."""

    def __init__(self, decoder: nn.Module, target_mean: float = 0.0, target_std: float = 1.0, lamb: float = 1.0):
        super().__init__()
        self.decoder = decoder
        self.ce = StandardisedMSE(target_mean, target_std)  # named ce: the trainer scores validation with net.ce
        self.lamb = float(lamb)

    def forward(self, x: dict, target: torch.Tensor) -> dict:
        mse = self.ce(self.decoder(x, output_size=target.shape[-2:]), target)
        return {"loss": self.lamb * mse, "mse": mse.detach()}


class _BCLObjective(CEObjective):
    def __init__(self, decoder: nn.Module, ignore_index: int, num_classes: int, views, lamb: float = 1.0,
                 mu: float = 0.3, tau: float = 0.1, hidden_dim: int = 512, out_dim: int = 128,
                 n_anchors: int = 1024, n_context: int = 4096, label_smoothing: float = 0.0,
                 weight: list | None = None):
        super().__init__(decoder, ignore_index, lamb, label_smoothing, weight)
        channels = decoder.head.conv_seg.in_channels
        self.views = views
        self.views_mlp = BCLProj(channels, hidden_dim, out_dim)
        self.prot_mlp = BCLProj(channels, hidden_dim, out_dim)
        self.num_classes = int(num_classes)
        self.mu, self.tau = float(mu), float(tau)
        self.n_anchors, self.n_context = int(n_anchors), int(n_context)
        self.register_buffer("proto_labels", torch.tensor(
            [c for c in range(self.num_classes) if c != self.ignore_index]), persistent=False)

    def embed(self, feats: torch.Tensor, size) -> torch.Tensor:
        return self.views_mlp(F.interpolate(feats, size=tuple(size), mode="bilinear", align_corners=False))

    def prototypes(self) -> torch.Tensor:
        w = self.decoder.head.conv_seg.weight[self.proto_labels]
        return self.prot_mlp(w).flatten(1)

    def sample(self, z: torch.Tensor, target: torch.Tensor, n: int):
        return sample_pixels(z, target, n, self.ignore_index, self.num_classes)

    def bcl(self, anchors, anchor_labels, context, context_labels) -> torch.Tensor:
        pool = torch.cat([context.float(), self.prototypes().float()])
        labels = torch.cat([context_labels, self.proto_labels])
        return balanced_supcon(anchors, anchor_labels, pool, labels, self.num_classes, self.tau)


class PLBCLObjective(_BCLObjective):
    def forward(self, x: dict, target: torch.Tensor) -> dict:
        ce = self.segmentation_loss(x, target)
        x1, t1 = self.views(x, target)
        x2, t2 = self.views(x, target)
        size = target.shape[-2:]
        z1 = self.embed(self.decoder.decode_features(x1), size)
        z2 = self.embed(self.decoder.decode_features(x2), size)
        half = self.n_context // 2
        f1, l1 = self.sample(z1, t1, self.n_anchors + half)
        f2, l2 = self.sample(z2, t2, self.n_context - half)
        a = self.n_anchors
        bcl = self.bcl(f1[:a], l1[:a], torch.cat([f1[a:], f2]), torch.cat([l1[a:], l2]))
        return {"loss": self.lamb * ce + self.mu * bcl, "ce": ce.detach(), "bcl": bcl.detach()}


class SeSyObjective(_BCLObjective):
    """n_anchors pixels of x0 split evenly across the five masks (205, 205, 205, 205, 204 for 1024); each mask term
    has its own context of n_context pixels. The masked passes of x1 do not update the decoder's BatchNorm running
    statistics (evaluation only sees x0-like inputs), and its single-season masks and its full mask are decoded
    with separate batch statistics."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.masks = torch.cat([season_masks(), torch.ones(1, N_SLOTS, dtype=torch.bool)])

    def forward(self, x: dict, target: torch.Tensor) -> dict:
        size = target.shape[-2:]
        B = target.shape[0]
        f0 = self.decoder.decode_features(x)
        logits = F.interpolate(self.decoder.head.classify(f0), size=size, mode="bilinear", align_corners=False)
        ce = self.ce(logits, target)
        anchors, anchor_labels = self.sample(self.embed(f0, size), target, self.n_anchors)
        x1, t1 = self.views(x, target)
        K = self.masks.shape[0]
        with frozen_bn_stats(self.decoder):
            z1 = self.embed(self.decoder.decode_features(x1, masks=self.masks, bn_groups=[K - 1, 1]), size)
        seasons = torch.arange(N_SLOTS, device=t1.device)
        present = torch.stack([(sl[:, :, None] == seasons).any(1) for sl in x1["slot"].values()]).any(0)
        n = anchors.shape[0]
        terms, start = [], 0
        for k in range(K):
            m = n // K + int(k < n % K)
            a, al = anchors[start:start + m], anchor_labels[start:start + m]
            start += m
            keep = (present & self.masks[k].to(present.device)).any(1)
            tk = torch.where(keep[:, None, None], t1, torch.full_like(t1, self.ignore_index))
            context, context_labels = self.sample(z1[k * B:(k + 1) * B], tk, self.n_context)
            if al.numel() and context_labels.numel():
                terms.append(self.bcl(a, al, context, context_labels))
        bcl = torch.stack(terms).mean() if terms else z1.sum() * 0.0
        return {"loss": self.lamb * ce + self.mu * bcl, "ce": ce.detach(), "bcl": bcl.detach()}


class SeriesPLBCLObjective(_BCLObjective):
    """CE on the series x0 and n_anchors anchors from it; context: n_context // 2 pixels of each of two augmented
    views (`second_view` gives the input of the second one). The views do not update the decoder's BatchNorm running
    statistics (evaluation sees series only)."""

    def second_view(self, x: dict) -> dict:
        return x["composites"]

    def forward(self, x: dict, target: torch.Tensor) -> dict:
        if "composites" not in x:
            raise KeyError(f"{type(self).__name__} needs the season composites of each sample (dataset.composites)")
        size = target.shape[-2:]
        f0 = self.decoder.decode_features(x)
        logits = F.interpolate(self.decoder.head.classify(f0), size=size, mode="bilinear", align_corners=False)
        ce = self.ce(logits, target)
        anchors, anchor_labels = self.sample(self.embed(f0, size), target, self.n_anchors)
        x1, t1 = self.views(x["composites"], target)
        x2, t2 = self.views(self.second_view(x), target)
        with frozen_bn_stats(self.decoder):
            z1 = self.embed(self.decoder.decode_features(x1), size)
            z2 = self.embed(self.decoder.decode_features(x2), size)
        half = self.n_context // 2
        c1, l1 = self.sample(z1, t1, half)
        c2, l2 = self.sample(z2, t2, self.n_context - half)
        bcl = self.bcl(anchors, anchor_labels, torch.cat([c1, c2]), torch.cat([l1, l2]))
        return {"loss": self.lamb * ce + self.mu * bcl, "ce": ce.detach(), "bcl": bcl.detach()}


class SeriesSeSyObjective(_BCLObjective):
    """SeSy on a series x0 that carries its season composites. CE on x0; n_anchors anchors from x0, split evenly across
    the masks S, A, W, P and full. Context of a season: n_context pixels of x0 aggregated over that season's dates only
    (the GFM maps of x0 are reused, no augmentation; samples without that season are left out). Context of the full
    mask: n_context pixels of an augmented view of the composites, all seasons aggregated. Plus the prototypes. The
    context passes do not update the BatchNorm running statistics; the four seasons share their batch statistics."""

    def __init__(self, *args, augment_composites: bool = True, **kwargs):
        super().__init__(*args, **kwargs)
        self.augment_composites = bool(augment_composites)

    def forward(self, x: dict, target: torch.Tensor) -> dict:
        if "composites" not in x:
            raise KeyError(f"{type(self).__name__} needs the season composites of each sample (dataset.composites)")
        size = target.shape[-2:]
        B = target.shape[0]
        grids, valid, time, season = self.decoder.per_date_features(x)
        f0 = self.decoder.decode_grids(grids, valid, time)
        logits = F.interpolate(self.decoder.head.classify(f0), size=size, mode="bilinear", align_corners=False)
        ce = self.ce(logits, target)
        anchors, anchor_labels = self.sample(self.embed(f0, size), target, self.n_anchors)
        xc, tc = self.views(x["composites"], target) if self.augment_composites else (x["composites"], target)
        with frozen_bn_stats(self.decoder):
            zs = self.embed(self.decoder.decode_masked(grids, valid, time, season, season_masks(), [N_SLOTS]), size)
            zc = self.embed(self.decoder.decode_features(xc), size)
        present = ((season[:, :, None] == torch.arange(N_SLOTS, device=season.device)) & valid[:, :, None]).any(1)
        K = N_SLOTS + 1
        n = anchors.shape[0]
        terms, start = [], 0
        for k in range(K):
            m = n // K + int(k < n % K)
            a, al = anchors[start:start + m], anchor_labels[start:start + m]
            start += m
            if k < N_SLOTS:
                tk = torch.where(present[:, k, None, None], target, torch.full_like(target, self.ignore_index))
                context, context_labels = self.sample(zs[k * B:(k + 1) * B], tk, self.n_context)
            else:
                context, context_labels = self.sample(zc, tc, self.n_context)
            if al.numel() and context_labels.numel():
                terms.append(self.bcl(a, al, context, context_labels))
        bcl = torch.stack(terms).mean() if terms else zs.sum() * 0.0
        return {"loss": self.lamb * ce + self.mu * bcl, "ce": ce.detach(), "bcl": bcl.detach()}
