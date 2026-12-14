"""Shared pieces of the reference-model evaluation: date pairing, PASTIS orbit modes, the encoder base class."""

import os
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from sesy.data.preprocessing import PairNearestDates
from sesy.models.gfm.base import GFMEncoder, load_matching

DATA_ROOT = Path(os.environ.get("SESY_DATA", Path.home() / "workspace" / "datasets"))
PASTIS = DATA_ROOT / "geobench2" / "pastis"


def test_pair_nearest_dates_follows_the_optical_dates():
    s = {"image": {"optical": torch.zeros(2, 3, 4, 4), "sar": torch.arange(5.).view(1, 5, 1, 1).expand(2, 5, 4, 4).clone()},
         "metadata": {"optical": {"epoch_days": torch.tensor([10, 20, 30])},
                      "sar": {"epoch_days": torch.tensor([1, 9, 18, 26, 40])}}}
    PairNearestDates()(s)
    assert s["image"]["sar"][0, :, 0, 0].tolist() == [1.0, 2.0, 3.0]
    assert s["metadata"]["sar"]["epoch_days"].tolist() == [9, 18, 26]
    assert s["image"]["sar"].shape[1] == s["image"]["optical"].shape[1]


class _Tiny(GFMEncoder):
    def __init__(self, weights=None):
        super().__init__({"optical": ["B2", "B3"]}, 8, weights)
        self.conv = nn.Conv2d(2, 4, 1)
        self.output_dims, self.neck_scales, self.width = [4], [1], 4
        self.init_weights()

    def load_pretrained(self, path, logger=None):
        return load_matching(self, torch.load(path), path, logger)

    def features(self, x):
        return [self.conv(self.single_date(x)["optical"])]

    def pooled(self, x):
        return self.features(x)[0].mean((2, 3))


def test_base_interface_and_weight_loading(tmp_path):
    ref = _Tiny()
    path = tmp_path / "w.pt"
    torch.save({**ref.state_dict(), "extra": torch.zeros(1)}, path)
    m = _Tiny(str(path))
    assert m.weights_loaded and torch.equal(m.conv.weight, ref.conv.weight)
    x = {"frames": {"optical": torch.randn(3, 2, 1, 8, 8)}}
    assert m(x, out="pooled").shape == (1, 3, 4)
    assert m(x)[0].shape == (3, 4, 8, 8)
    with pytest.raises(ValueError):
        m({"frames": {"optical": torch.randn(3, 2, 2, 8, 8)}})
    with pytest.raises(FileNotFoundError):
        _Tiny(str(tmp_path / "missing.pt"))
    m.freeze(True)
    assert not any(p.requires_grad for p in m.parameters())


@pytest.mark.skipif(not PASTIS.is_dir(), reason="GEO-Bench-2 PASTIS not on disk")
@pytest.mark.parametrize("mode", ["merge", "separate", "asc"])
def test_pastis_orbit_modes(mode):
    from tests.test_geobench2 import build
    sensors = ["optical", "sar", "sar_desc"] if mode == "separate" else ["optical", "sar"]
    s = build("gb2_pastis", "val", DATA_ROOT, sensors=sensors, sar_orbit_mode=mode)[0]
    asc = build("gb2_pastis", "val", DATA_ROOT, sensors=["sar"], sar_orbit_mode="asc")[0]["image"]["sar"]
    if mode == "merge":
        assert s["image"]["sar"].shape[1] > asc.shape[1]
    else:
        assert torch.equal(s["image"]["sar"], asc)
    if mode == "separate":
        d = s["image"]["sar_desc"]
        assert d.shape[0] == 2 and len(s["metadata"]["sar_desc"]["epoch_days"]) == d.shape[1]
    days = s["metadata"]["sar"]["epoch_days"]
    assert torch.all(days[1:] >= days[:-1])
