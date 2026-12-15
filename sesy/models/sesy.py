"""SeSy encoder: a mono-temporal GFM encodes each season (S2 and S1 of that season together), a ViT fuses the
seasons kept by a mask, and the ViT layers form the dense pyramid.

Season masks are BoolTensor [K, 4] over (S, A, W, P). `forward(x, masks)` returns, per pyramid layer, the maps of
every mask stacked mask-major: [K * B, 4 * D, h, w], the D channels of season u at [u * D, (u + 1) * D) and zero
where the season is not kept by the mask or has no data. Masks keeping the same number of seasons share one ViT
call.
"""

import logging

import torch
import torch.nn as nn

from sesy.constants import N_SLOTS, SEASON_ABBR
from sesy.decoders.per_date import split_dates
from sesy.models.embeddings import LearnedEmbedding, SinCosPosition2D
from sesy.models.fusion import FusionTransformer

NECK_SCALES = (4.0, 2.0, 1.0, 0.5)

log = logging.getLogger(__name__)


def season_masks(seasons=None) -> torch.Tensor:
    """One mask per season (default all four, in S, A, W, P order): BoolTensor [K, 4]."""
    idx = [SEASON_ABBR.index(s) if isinstance(s, str) else int(s) for s in (seasons or SEASON_ABBR)]
    m = torch.zeros(len(idx), N_SLOTS, dtype=torch.bool)
    m[torch.arange(len(idx)), torch.tensor(idx)] = True
    return m


class SeSyEncoder(nn.Module):
    """gfm: an instantiated single-date GFM (sesy.models.gfm). Its last feature level goes through a 1x1 conv to the
    ViT width, plus 2-D sin-cos positions and a learned season embedding.

    finetune_gfm=False: the GFM is frozen, runs in eval mode under no_grad and is kept outside parameters() and
    state_dict() (rebuilt from its weights). finetune_gfm=True: the GFM is a submodule; `freeze` freezes and
    unfreezes it (staged fine-tuning). The fusion, converter and embeddings always train."""

    group_names = SEASON_ABBR

    def __init__(self, gfm: nn.Module, input_bands: dict, input_size: int, fusion: dict,
                 pyramid_layers: list[int] | None = None, encode_chunk: int | None = None,
                 finetune_gfm: bool = False):
        super().__init__()
        self.finetune_gfm = bool(finetune_gfm)
        gfm.requires_grad_(False)
        if self.finetune_gfm:
            self.gfm_net = gfm
        else:
            self._gfm = [gfm]
        gfm.eval()
        self.input_bands = {s: list(b) for s, b in input_bands.items()}
        self.input_size = int(input_size)
        self.encode_chunk = int(encode_chunk) if encode_chunk else None
        self.fusion = FusionTransformer(**dict(fusion))
        D = self.width = self.fusion.width
        self.converter = nn.Conv2d(int(gfm.output_dims[-1]), D, kernel_size=1)
        g = self.input_size // int(gfm.patch_size)
        self.pos = SinCosPosition2D(D, (g, g))
        self.season_embed = LearnedEmbedding(N_SLOTS, D)
        layers = list(pyramid_layers) if pyramid_layers else self.fusion.default_layers(len(NECK_SCALES))
        if any(not 0 <= i < self.fusion.depth for i in layers):
            raise ValueError(f"pyramid_layers {layers} out of range for depth {self.fusion.depth}")
        self.pyramid_layers = [int(i) for i in layers]
        self.output_dims = [N_SLOTS * D] * len(self.pyramid_layers)
        self.neck_scales = [NECK_SCALES[int(len(NECK_SCALES) * i / len(layers))] for i in range(len(layers))]
        n = sum(p.numel() for p in gfm.parameters())
        where = "fine-tuned" if self.finetune_gfm else "frozen, outside the state dict"
        log.info(f"SeSy encoder: {type(gfm).__name__} ({n / 1e6:.1f}M parameters, {where}), "
                 f"fusion {self.fusion.depth} x {D}, pyramid layers {self.pyramid_layers}")

    @property
    def gfm(self) -> nn.Module:
        return self.gfm_net if self.finetune_gfm else self._gfm[0]

    @property
    def gfm_trainable(self) -> bool:
        return self.finetune_gfm and any(p.requires_grad for p in self.gfm.parameters())

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse)
        if not self.finetune_gfm:
            self.gfm._apply(fn, recurse)
        return self

    def freeze(self, frozen: bool = True) -> None:
        """Freezes (or unfreezes, if finetune_gfm) the GFM only."""
        if self.finetune_gfm:
            self.gfm.requires_grad_(not frozen)
        self.train(self.training)

    def train(self, mode: bool = True):
        super().train(mode)
        self.gfm.train(mode and self.gfm_trainable)
        return self

    def full_mask(self) -> torch.Tensor:
        return torch.ones(1, N_SLOTS, dtype=torch.bool)

    def _gfm_features(self, sub_x: dict) -> torch.Tensor:
        n = sub_x["lat"].shape[0]
        k = self.encode_chunk or n
        parts = []
        with torch.set_grad_enabled(torch.is_grad_enabled() and self.gfm_trainable):
            for i in range(0, n, k):
                sl = slice(i, i + k)
                chunk = {"frames": {s: f[sl] for s, f in sub_x["frames"].items()}}
                parts.append(self.gfm.features(chunk)[-1])
        return torch.cat(parts)

    def encode(self, x: dict):
        """Season tokens [B, 4, L, D], their presence [B, 4] and the grid (h, w)."""
        calls, _, valid, _ = split_dates(x, "paired")
        if not calls:
            raise ValueError("no season has data in this batch")
        sub_x, b, t = calls[0]
        slots = torch.stack([x["slot"][s] for s in sub_x["frames"]]).amax(0)
        season = slots[b, t]
        feats = self._gfm_features(sub_x)
        tok = self.converter(feats)
        h, w = tok.shape[-2:]
        tok = tok.flatten(2).transpose(1, 2)
        tok = tok + (self.pos(h, w)[None] + self.season_embed.weight[season][:, None]).to(tok.dtype)
        B = valid.shape[0]
        j = b * N_SLOTS + season
        counts = torch.bincount(j, minlength=B * N_SLOTS)
        sums = tok.new_zeros(B * N_SLOTS, *tok.shape[1:]).index_add(0, j, tok)
        tokens = sums / counts.clamp(min=1).to(tok.dtype)[:, None, None]
        return tokens.view(B, N_SLOTS, h * w, -1), (counts > 0).view(B, N_SLOTS), (h, w)

    def forward(self, x: dict, masks=None, out: str = "features") -> list:
        if out != "features":
            raise ValueError("the SeSy encoder only returns dense features")
        masks = self.full_mask() if masks is None else torch.as_tensor(masks).detach().to("cpu", torch.bool)
        if masks.dim() != 2 or masks.shape[1] != N_SLOTS or not bool(masks.any(1).all()):
            raise ValueError(f"masks must be [K, {N_SLOTS}] with at least one season each, got {tuple(masks.shape)}")
        tokens, present, (h, w) = self.encode(x)
        B, U, L, D = tokens.shape
        K = masks.shape[0]
        out_maps = [tokens.new_zeros(K, B, U, L, D) for _ in self.pyramid_layers]
        by_size = {}
        for k in range(K):
            by_size.setdefault(int(masks[k].sum()), []).append(k)
        for nu, ks in sorted(by_size.items()):
            units = torch.stack([masks[k].nonzero().squeeze(1) for k in ks]).to(tokens.device)  # [m, nu]
            m = len(ks)
            seq = tokens[:, units].transpose(0, 1).reshape(m * B, nu * L, D)
            keep = present[:, units].transpose(0, 1)  # [m, B, nu]
            kpm = (~keep).repeat_interleave(L, dim=-1).reshape(m * B, nu * L)
            _, layers = self.fusion(seq, kpm, self.pyramid_layers)
            ks_t = torch.tensor(ks, device=tokens.device)
            wts = keep[..., None, None].to(tokens.dtype)
            for o, f in zip(out_maps, layers):
                f = f[:, 1:].reshape(m, B, nu, L, D).to(o.dtype) * wts
                o[ks_t[:, None, None], torch.arange(B, device=o.device)[None, :, None], units[:, None, :]] = f
        return [o.view(K * B, U, h, w, D).permute(0, 1, 4, 2, 3).reshape(K * B, U * D, h, w) for o in out_maps]
