"""Tiny models and inputs shared by the tests (random weights, CPU)."""

import torch

from sesy.decoders.per_date import PerDateDecoder
from sesy.decoders.upernet import UperNet
from sesy.models.gfm.terramind import S1_BANDS, S2_BANDS, TerraMind
from sesy.models.sesy import SeSyEncoder

BANDS = {"optical": S2_BANDS, "sar": S1_BANDS}
K = 6  # classes; the last one is the ignored class
IGNORE = K - 1


def tiny_gfm(size: int = 32) -> TerraMind:
    torch.manual_seed(0)
    return TerraMind(BANDS, input_size=size, dim=32, depth=4, num_heads=2, output_layers=[0, 1, 2, 3])


def tiny_vit(size: int = 32, finetune: bool = False, groups=None) -> UperNet:
    enc = SeSyEncoder(tiny_gfm(size), BANDS, size, {"preset": "vit_t", "width": 32, "depth": 4, "heads": 2},
                      finetune_gfm=finetune)
    return UperNet(enc, num_classes=K, channels=16, finetune=finetune, groups=groups, in_proj=24)


def tiny_ltae(size: int = 32, finetune: bool = False) -> PerDateDecoder:
    return PerDateDecoder(tiny_gfm(size), num_classes=K, finetune=finetune, channels=16, ltae_n_head=4,
                          positional_encoding="normal", reference_date="2018-09-01")


def make_x(B: int = 2, size: int = 32, slots=None, seed: int = 0) -> dict:
    """Season composites: frames [B, C, 4, H, W] in slot order; slots {sensor: [B, 4]} (-1 = empty season)."""
    g = torch.Generator().manual_seed(seed)
    slots = slots or {s: torch.arange(4).repeat(B, 1) for s in BANDS}
    x = {"frames": {}, "slot": {}, "doy": {}, "days": {}, "band_mask": {}, "lat": torch.zeros(B), "lon": torch.zeros(B)}
    for s, bands in BANDS.items():
        sl = slots[s]
        f = torch.randn(B, len(bands), 4, size, size, generator=g)
        x["frames"][s] = f * (sl >= 0)[:, None, :, None, None]
        x["slot"][s] = sl
        x["doy"][s] = torch.tensor([0.55, 0.8, 0.05, 0.3]).repeat(B, 1)
        x["days"][s] = torch.tensor([17730.0, 17820.0, 17910.0, 18000.0]).repeat(B, 1)
    return x


def make_target(B: int = 2, size: int = 32, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    t = torch.randint(0, K, (B, size, size), generator=g)
    t[:, :3] = IGNORE
    return t
