"""16-bit data path: int16 / float16 samples, deferred normalisation and its interaction with the ops."""

import copy
from pathlib import Path

import pytest
import torch
from omegaconf import OmegaConf

from sesy.constants import SSL4EO_BANDS, SSL4EO_MEAN, SSL4EO_STD
from sesy.data import preprocessing as P
from sesy.data.batch import to_model_input
from sesy.data.collate import collate_sits

H = 20
DATASET = {"sensors": ["optical", "sar"], "img_size": H, "bands": SSL4EO_BANDS,
           "data_mean": SSL4EO_MEAN, "data_std": SSL4EO_STD}
EPOCH = [18500, 18600, 18700, 18800]  # one frame per season (northern hemisphere)


def raw_sample(seed=0, T=4, dtype16=True, epoch=None):
    g = torch.Generator().manual_seed(seed)
    opt = torch.randint(0, 17000, (12, T, H, H), generator=g, dtype=torch.int16)
    sar = (torch.randn(2, T, H, H, generator=g) * 4 - 15).to(torch.float16)
    epoch = torch.tensor((epoch or EPOCH)[:T], dtype=torch.long)
    if not dtype16:
        opt, sar = opt.float(), sar.float()
    return {"image": {"optical": opt, "sar": sar},
            "metadata": {"optical": {"epoch_days": epoch.clone()}, "sar": {"epoch_days": epoch.clone()},
                         "lat_deg": torch.tensor(45.0), "lon_deg": torch.tensor(5.0)}}


def pre(ops, bands=None, size=16):
    enc = {"input_bands": bands or SSL4EO_BANDS, "input_size": size}
    return P.Preprocessor(ops, dataset_cfg=DATASET, encoder_cfg=enc, split="val")


def chain(on_device, extra=(), mode="cyclic"):
    return [P.AssignSeasons(mode=mode), P.CenterCropNoTarget(), P.BandFilter(),
            P.NormalizeMeanStd(on_device=on_device), *extra]


def test_deferred_equals_cpu_normalisation():
    bands = {"optical": ["B4", "B3", "B2"], "sar": ["VH", "VV"]}  # encoder order differs from the data order
    dev, cpu = pre(chain(True), bands), pre(chain(False), bands)
    samples = [raw_sample(i) for i in range(3)]
    a = collate_sits([dev(copy.deepcopy(s)) for s in samples])
    b = collate_sits([cpu(copy.deepcopy(s)) for s in samples])
    assert a["image"]["optical"].dtype == torch.int16 and a["image"]["sar"].dtype == torch.float16
    assert b["image"]["optical"].dtype == torch.float32
    assert a["metadata"]["optical"]["norm_mean"].shape == (3, 3)
    xa, xb = to_model_input(a, "cpu"), to_model_input(b, "cpu")
    for s in ("optical", "sar"):
        assert xa["frames"][s].dtype == torch.float32
        torch.testing.assert_close(xa["frames"][s], xb["frames"][s], rtol=1e-5, atol=1e-5)
    assert "norm_mean" not in xa
    # statistics follow the encoder band order
    torch.testing.assert_close(a["metadata"]["optical"]["norm_mean"][0],
                               torch.tensor([SSL4EO_MEAN["optical"][3], SSL4EO_MEAN["optical"][2],
                                             SSL4EO_MEAN["optical"][1]]))


def test_int16_survives_crop_filter_collate_exactly():
    bands = {"optical": ["B3", "B8", "B12"], "sar": ["VV", "VH"]}
    p = pre([P.AssignSeasons(), P.RandomCropNoTarget(), P.BandFilter(), P.NormalizeMeanStd(on_device=True)], bands)
    raw = [raw_sample(i) for i in range(2)]
    batch = collate_sits([p(copy.deepcopy(s)) for s in raw])
    idx = [SSL4EO_BANDS["optical"].index(b) for b in bands["optical"]]
    out = batch["image"]["optical"]
    assert out.dtype == torch.int16 and out.shape == (2, 3, 4, 16, 16)
    for i, s in enumerate(raw):  # the crop window is unknown: every output frame is a slice of the input
        full = s["image"]["optical"][idx]
        found = any(torch.equal(out[i], full[..., a:a + 16, c:c + 16]) for a in range(5) for c in range(5))
        assert found
    assert batch["image"]["sar"].dtype == torch.float16


def test_band_padding_with_deferred_stats_gives_zero():
    enc = {"optical": SSL4EO_BANDS["optical"] + ["B10"], "sar": SSL4EO_BANDS["sar"]}
    for order in ("pad_first", "pad_last"):
        norm = P.NormalizeMeanStd(on_device=True)
        ops = [P.AssignSeasons(), P.CenterCropNoTarget()]
        ops += [P.BandPadding(), norm] if order == "pad_first" else [norm, P.BandPadding()]
        p = pre(ops, enc)
        batch = collate_sits([p(raw_sample(i)) for i in range(2)])
        assert batch["image"]["optical"].dtype == torch.int16
        assert batch["image"]["optical"].shape[1] == 13
        mean, std = batch["metadata"]["optical"]["norm_mean"], batch["metadata"]["optical"]["norm_std"]
        assert (mean[:, 12] == 0).all() and (std[:, 12] == 1).all()
        assert not batch["metadata"]["optical"]["band_mask"][:, 12].any()
        assert batch["metadata"]["optical"]["band_mask"][:, :12].all()
        frames = to_model_input(batch, "cpu")["frames"]["optical"]
        assert (frames[:, 12] == 0).all() and frames[:, :12].abs().max() > 0.1


def test_padded_bands_with_nonzero_fill_match_cpu():
    enc = {"optical": SSL4EO_BANDS["optical"] + ["B10"], "sar": SSL4EO_BANDS["sar"]}
    outs = []
    for on_device in (True, False):
        p = pre([P.AssignSeasons(), P.CenterCropNoTarget(), P.NormalizeMeanStd(on_device=on_device),
                 P.BandPadding(fill_value=0.0)], enc)
        outs.append(to_model_input(collate_sits([p(raw_sample(0))]), "cpu")["frames"])
    for s in ("optical", "sar"):
        torch.testing.assert_close(outs[0][s], outs[1][s], rtol=1e-5, atol=1e-5)


def test_frame_ops_keep_dtype_and_stats():
    base = [P.AssignSeasons(), P.CenterCropNoTarget(), P.BandFilter(), P.NormalizeMeanStd(on_device=True)]
    s = pre(base + [P.TemporalSubsample(n=2)])(raw_sample(0))
    assert s["image"]["optical"].dtype == torch.int16 and s["image"]["optical"].shape[1] == 2
    assert s["metadata"]["optical"]["norm_mean"].shape == (12,)
    # 4 frames == C is not an issue: stats are per-sample, never sliced as per-frame keys
    ds = {**DATASET, "bands": {"optical": SSL4EO_BANDS["optical"][:4], "sar": SSL4EO_BANDS["sar"]},
          "data_mean": {"optical": SSL4EO_MEAN["optical"][:4], "sar": SSL4EO_MEAN["sar"]},
          "data_std": {"optical": SSL4EO_STD["optical"][:4], "sar": SSL4EO_STD["sar"]}}
    q = P.Preprocessor([P.AssignSeasons(), P.NormalizeMeanStd(on_device=True), P.FrameSelect(1, eval="first"),
                        P.TemporalSubsample(n=3)], dataset_cfg=ds, encoder_cfg={"input_size": H}, split="val")
    raw = raw_sample(0)
    raw["image"]["optical"] = raw["image"]["optical"][:4]
    out = q(raw)
    assert out["metadata"]["optical"]["norm_mean"].shape == (4,) and out["image"]["optical"].shape[1] == 3


@pytest.mark.parametrize("reducer", ["median", "mean"])
def test_seasonal_composite_int16(reducer):
    epoch = [18480, 18490, 18620, 18700]  # two summer frames, winter, spring: autumn is empty
    reducers = {"optical": reducer, "sar": reducer}
    outs = []
    for on_device, dtype16 in ((True, True), (False, False)):
        p = pre(chain(on_device, [P.SeasonalComposite(reducers=reducers)], mode="nearest"))
        s = p(raw_sample(1, epoch=epoch, dtype16=dtype16))
        outs.append((s, to_model_input(collate_sits([s]), "cpu")))
    (sa, xa), (sb, xb) = outs
    assert sa["image"]["optical"].dtype == torch.int16 and sa["image"]["sar"].dtype == torch.float16
    slot = sa["metadata"]["optical"]["slot"]
    assert slot.tolist() == sb["metadata"]["optical"]["slot"].tolist() and (slot < 0).any()
    for s, tol in (("optical", 0.5 / 1000), ("sar", 5e-3)):  # int16 rounding of the median / mean, fp16 for SAR
        torch.testing.assert_close(xa["frames"][s], xb["frames"][s], rtol=0, atol=max(tol, 1e-4) * 2)
    empty = int((slot < 0).nonzero()[0])
    assert xa["frames"]["optical"][:, :, empty].abs().max() < 1e-3


def test_collate_padding_of_deferred_batches():
    p = pre([P.AssignSeasons(mode="nearest"), P.CenterCropNoTarget(), P.BandFilter(), P.NormalizeMeanStd(on_device=True)])
    short, long = p(raw_sample(0, T=2)), p(raw_sample(1, T=4))
    batch = collate_sits([short, long])
    assert batch["image"]["optical"].dtype == torch.int16 and batch["image"]["optical"].shape[2] == 4
    assert batch["metadata"]["optical"]["norm_std"].shape == (2, 12)
    x = to_model_input(batch, "cpu")
    assert (x["frames"]["optical"][0, :, 2:] == 0).all() and (x["frames"]["sar"][0, :, 2:] == 0).all()
    assert (x["slot"]["optical"][0, 2:] == -1).all()
    assert x["frames"]["optical"][0, :, :2].abs().max() > 0.1
    # a sample without stats (e.g. missing sensor) in the batch gets neutral ones, not an error
    odd = raw_sample(2)
    odd["image"].pop("sar")
    odd["metadata"].pop("sar")
    b2 = collate_sits([p(raw_sample(0)), p(odd)])
    assert b2["metadata"]["sar"]["norm_mean"].shape == (2, 2)
    assert (b2["metadata"]["sar"]["norm_std"][1] == 1).all()


def test_float32_batches_unchanged_without_stats():
    batch = collate_sits([raw_sample(i, dtype16=False) for i in range(2)])
    x = to_model_input(batch, "cpu")
    torch.testing.assert_close(x["frames"]["optical"], batch["image"]["optical"])
    b16 = collate_sits([raw_sample(i) for i in range(2)])  # no normalisation op at all: converted, not scaled
    assert to_model_input(b16, "cpu")["frames"]["optical"].dtype == torch.float32


def _small_pipeline(on_device):
    ds = {"sensors": ["optical", "sar"], "img_size": H, "bands": SSL4EO_BANDS,
          "data_mean": SSL4EO_MEAN, "data_std": SSL4EO_STD}
    enc = {"input_bands": {"optical": ["B4", "B3", "B2"], "sar": ["VV", "VH"]}, "input_size": 16}
    return P.Preprocessor([P.AssignSeasons(), P.CenterCropNoTarget(), P.BandFilter(),
                           P.NormalizeMeanStd(on_device=on_device)], dataset_cfg=ds, encoder_cfg=enc, split="val")
