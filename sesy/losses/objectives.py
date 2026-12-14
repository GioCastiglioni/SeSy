"""Training objectives. Each holds the decoder (`decoder(x) -> logits`, `decoder.decode_features(x, masks)`) and its
own heads, and `forward(x, target)` returns {"loss": ..., and detached terms for the log}.

ce:     lamb * CE(x0), x0 the batch as it comes (no augmentation).
plbcl:  lamb * CE(x0) + mu * BCL, PL-BCL: two augmented views x1, x2; anchors from x1, the context half from x1
        (disjoint from the anchors) and half from x2, plus one prototype per class.
sesy:   lamb * CE(x0) + mu * mean_k BCL_k: anchors of season k from x1 seen through the season-k mask (only
        samples with data in season k), the context from x2 seen through the full mask, plus the prototypes
        (cross-view only).
Prototypes are h(w_c), w_c the classifier weights of class c (the ignored class has none); pixel embeddings are
g(F) with F the UperNet features bilinearly upsampled to the target size, as in PL-BCL.
"""

from contextlib import contextmanager

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm

from sesy.constants import N_SLOTS, SEASON_ABBR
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
    """The season-masked pass does not update the decoder's BatchNorm running statistics: evaluation only sees
    all seasons, and the single-season features follow another distribution."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.masks = season_masks()

    def forward(self, x: dict, target: torch.Tensor) -> dict:
        ce = self.segmentation_loss(x, target)
        x1, t1 = self.views(x, target)
        x2, t2 = self.views(x, target)
        size = target.shape[-2:]
        B = target.shape[0]
        z2 = self.embed(self.decoder.decode_features(x2), size)
        context, context_labels = self.sample(z2, t2, self.n_context)
        with frozen_bn_stats(self.decoder):
            z1 = self.embed(self.decoder.decode_features(x1, masks=self.masks), size)
        seasons = torch.arange(N_SLOTS, device=t1.device)
        present = torch.stack([(sl[:, :, None] == seasons).any(1) for sl in x1["slot"].values()]).any(0)
        terms = {}
        for k, name in enumerate(SEASON_ABBR):
            tk = torch.where(present[:, k, None, None], t1, torch.full_like(t1, self.ignore_index))
            anchors, labels = self.sample(z1[k * B:(k + 1) * B], tk, self.n_anchors)
            if labels.numel():
                terms[name] = self.bcl(anchors, labels, context, context_labels)
        bcl = torch.stack(list(terms.values())).mean() if terms else z1.sum() * 0.0
        return {"loss": self.lamb * ce + self.mu * bcl, "ce": ce.detach(), "bcl": bcl.detach()}
