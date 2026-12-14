"""Sliding-window evaluation of segmentation images larger than the encoder input."""

import torch
import torch.nn as nn

from sesy.engine.evaluator import Evaluator, tile_origins


def test_tile_origins():
    assert tile_origins(512, 224) == [0, 144, 288]
    assert tile_origins(224, 120) == [0, 104]
    assert tile_origins(512, 120) == [0, 98, 196, 294, 392]
    assert tile_origins(224, 224) == [0] and tile_origins(100, 224) == [0]


class LocalNet(nn.Module):
    """Per-pixel logits (1x1 conv), so tiling must reproduce the whole-image output; records input sizes."""

    def __init__(self, k=3):
        super().__init__()
        self.conv = nn.Conv2d(2, k, 1)
        self.seen = []

    def forward(self, x):
        f = x["frames"]["sar"][:, :, 0]
        self.seen.append(tuple(f.shape[-2:]))
        return self.conv(f)


def batches(n=2, B=2, H=40):
    g = torch.Generator().manual_seed(0)
    out = []
    for _ in range(n):
        out.append({"image": {"sar": torch.randn(B, 2, 1, H, H, generator=g)},
                    "metadata": {"sar": {"slot": torch.zeros(B, 1, dtype=torch.long)}},
                    "target": torch.randint(0, 3, (B, H, H), generator=g)})
    return out


def test_sliding_matches_whole_for_a_local_model():
    net = LocalNet()
    loader = batches()
    whole = Evaluator("segmentation", 3, precision="fp32").evaluate(net, loader, "cpu", criterion=nn.CrossEntropyLoss())
    assert set(net.seen) == {(40, 40)}
    net.seen.clear()
    tiled = Evaluator("segmentation", 3, precision="fp32", tile_size=16).evaluate(net, loader, "cpu",
                                                                                criterion=nn.CrossEntropyLoss())
    assert set(net.seen) == {(16, 16)} and len(net.seen) == 2 * 9  # 3 x 3 tiles per batch
    assert tiled["mIoU"] == whole["mIoU"] and abs(tiled["loss"] - whole["loss"]) < 1e-6


def test_overlaps_are_averaged():
    class PositionNet(nn.Module):
        def forward(self, x):
            f = x["frames"]["sar"][:, :1, 0]
            return torch.cat([f, -f], 1) + 1.0  # the merged map must equal this plus 1 everywhere

    ev = Evaluator("segmentation", 2, precision="fp32", tile_size=16)
    x = {"frames": {"sar": torch.randn(1, 2, 1, 40, 40)}}
    out = ev._forward(PositionNet(), x)
    torch.testing.assert_close(out, torch.cat([x["frames"]["sar"][:, :1, 0], -x["frames"]["sar"][:, :1, 0]], 1) + 1.0)


def test_no_tiling_for_small_images_or_classification():
    net = LocalNet()
    x = {"frames": {"sar": torch.randn(1, 2, 1, 16, 16)}}
    Evaluator("segmentation", 3, tile_size=16)._forward(net, x)
    Evaluator("classification", 3, tile_size=8)._forward(nn.Identity(), x)
    assert net.seen == [(16, 16)]
