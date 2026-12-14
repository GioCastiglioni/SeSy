from pathlib import Path

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from sesy.constants import SSL4EO_BANDS
from sesy.data import preprocessing as P
from sesy.data import seasons as S
from sesy.data.batch import to_model_input
from sesy.data.collate import collate_sits

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def ed(date: str) -> int:
    return int(S.epoch_days_from_datetime64(np.datetime64(date)))


def sample(opt_dates=("2020-11-16", "2021-03-04", "2021-05-18", "2021-08-08"),
           sar_dates=("2020-11-27", "2021-02-26", "2021-05-26", "2021-08-30"), lat=42.66, hw=8, dem=False,
           bands=("B2", "B3", "B4"), seed=0):
    g = torch.Generator().manual_seed(seed)
    to = torch.tensor([ed(d) for d in opt_dates])
    s = {"image": {"optical": torch.randn(len(bands), len(to), hw, hw, generator=g)},
         "metadata": {"lat_deg": torch.tensor(lat), "lon_deg": torch.tensor(1.0),
                      "optical": {"epoch_days": to, "cloud_frac": torch.linspace(0.0, 0.3, len(to))}},
         "target": torch.randint(0, 3, (hw, hw), generator=g)}
    if sar_dates is not None:
        ts = torch.tensor([ed(d) for d in sar_dates])
        s["image"]["sar"] = torch.randn(2, len(ts), hw, hw, generator=g)
        s["metadata"]["sar"] = {"epoch_days": ts}
    if dem:
        s["image"]["dem"] = torch.randn(2, 1, hw, hw, generator=g)
    return s


DATASET = {"bands": {"optical": ["B2", "B3", "B4"], "sar": ["VV", "VH"]}, "img_size": 8, "ignore_index": 255,
           "data_mean": {"optical": [10.0, 20.0, 30.0], "sar": [-10.0, -20.0]},
           "data_std": {"optical": [1.0, 2.0, 3.0], "sar": [2.0, 4.0]}}
ENCODER = {"input_bands": {"optical": ["B2", "B3", "B4"], "sar": ["VV", "VH"]}, "input_size": 6}


def chain(*ops, split="train", dataset=DATASET, encoder=ENCODER, **kw):
    return P.Preprocessor(ops=[{"_target_": f"sesy.data.preprocessing.{o}"} if isinstance(o, str) else o
                               for o in ops], dataset_cfg=dataset, encoder_cfg=encoder, split=split, **kw)




def test_doy_is_added_from_epoch_days():
    out = chain("NormalizeMeanStd")(sample())
    for s in ("optical", "sar"):
        m = out["metadata"][s]
        torch.testing.assert_close(m["doy"], S.doy_from_epoch_days(m["epoch_days"]))
        assert m["doy"].dtype == torch.float32
    s = sample()
    P.AssignSeasons(mode="nearest")(s)  # standalone op also fills it in
    assert "doy" in s["metadata"]["optical"]


def test_band_filter_orders_bands_and_stats():
    enc = {"input_bands": {"optical": ["B4", "B2"], "sar": ["VH"]}, "input_size": 8}
    pre = chain("BandFilter", "NormalizeMeanStd", encoder=enc)
    x = sample()
    ref = x["image"]["optical"].clone()
    out = pre(x)
    assert out["image"]["optical"].shape[0] == 2 and out["image"]["sar"].shape[0] == 1
    torch.testing.assert_close(out["image"]["optical"][0], (ref[2] - 30.0) / 3.0)
    torch.testing.assert_close(out["image"]["optical"][1], (ref[0] - 10.0) / 1.0)
    assert pre.meta["data_bands"]["optical"] == ["B4", "B2"]
    with pytest.raises(ValueError):
        chain("BandFilter", encoder={"input_bands": {"optical": ["B12"]}})


def test_band_filter_drops_sensor_the_encoder_lacks():
    enc = {"input_bands": {"optical": ["B2", "B3", "B4"]}, "input_size": 8}
    out = chain("BandFilter", "NormalizeMeanStd", encoder=enc)(sample())
    assert set(out["image"]) == {"optical"} and "sar" not in out["metadata"]


def test_band_padding_pads_data_and_statistics_consistently():
    enc = {"input_bands": {"optical": ["B1", "B2", "B4", "B12"], "sar": ["VV", "VH"]}, "input_size": 8}
    pre = chain("BandPadding", "NormalizeMeanStd", encoder=enc)
    x = sample()
    ref = x["image"]["optical"].clone()
    out = pre(x)["image"]["optical"]
    assert out.shape[0] == 4
    assert (out[0] == 0).all() and (out[3] == 0).all()  # padded bands are 0 after normalisation
    torch.testing.assert_close(out[1], (ref[0] - 10.0) / 1.0)
    torch.testing.assert_close(out[2], (ref[2] - 30.0) / 3.0)
    assert pre.meta["data_bands"]["optical"] == ["B1", "B2", "B4", "B12"]


def test_band_padding_with_missing_encoder_sensor_does_not_crash():
    enc = {"input_bands": {"optical": ["B2", "B3", "B4"], "sar": ["VV", "VH"], "dem": ["h", "s"]}, "input_size": 8}
    out = chain("BandPadding", "NormalizeMeanStd", encoder=enc)(sample())
    assert set(out["image"]) == {"optical", "sar"}


def test_normalize_requires_stats_except_for_static_layers():
    # dataset without stats for sar: a dated sensor fails loudly
    ds = {k: v for k, v in DATASET.items()}
    ds["data_mean"], ds["data_std"] = {"optical": [10.0, 20.0, 30.0]}, {"optical": [1.0, 2.0, 3.0]}
    with pytest.raises(KeyError):
        chain("NormalizeMeanStd", dataset=ds)(sample())
    # a static layer (no metadata entry) is passed through untouched
    x = sample(dem=True)
    dem = x["image"]["dem"].clone()
    out = chain("NormalizeMeanStd")(x)
    torch.testing.assert_close(out["image"]["dem"], dem)
    assert out["image"]["optical"].mean().abs() < 25  # normalised
    explicit = P.NormalizeMeanStd(mean={"optical": [1.0] * 3}, std={"optical": [2.0] * 3})
    y = {"image": {"optical": torch.full((3, 1, 2, 2), 5.0)}, "metadata": {}}
    assert explicit(y)["image"]["optical"].eq(2.0).all()


def test_stats_follow_the_normalisation():
    pre = chain("NormalizeMeanStd")
    assert pre.meta["data_mean"]["optical"] == [0.0] * 3 and pre.meta["data_std"]["sar"] == [1.0, 1.0]




def test_crops_share_window_and_slice_target():
    torch.manual_seed(0)
    x = sample(hw=10)
    x["image"]["optical"][:] = torch.arange(100.0).view(1, 1, 10, 10)
    x["image"]["sar"][:] = torch.arange(100.0).view(1, 1, 10, 10)
    x["target"] = torch.arange(100).view(10, 10)
    out = chain("RandomCrop", dataset={**DATASET, "img_size": 10})(x)
    o, s, t = out["image"]["optical"], out["image"]["sar"], out["target"]
    assert o.shape[-2:] == (6, 6) and t.shape == (6, 6)
    assert (o[0, 0] == t).all() and (s[0, 0] == t).all()
    c = chain("CenterCropNoTarget", dataset={**DATASET, "img_size": 10})(sample(hw=10))
    assert c["image"]["optical"].shape[-2:] == (6, 6) and c["target"].shape == (10, 10)
    with pytest.raises(ValueError):
        chain("RandomCropNoTarget")(sample(hw=4))
    padded = P.CenterCrop(size=6, pad_if_needed=True)
    padded.setup({"data_mean": {"optical": [7.0] * 3}, "ignore_index": 255})
    y = padded({"image": {"optical": torch.ones(3, 1, 4, 4)}, "metadata": {}, "target": torch.zeros(4, 4, dtype=torch.long)})
    assert y["image"]["optical"].shape == (3, 1, 6, 6) and y["image"]["optical"][0, 0, 0, 0] == 7.0
    assert y["target"][0, 0] == 255 and y["target"][1, 1] == 0


def test_resize_bilinear_images_nearest_targets():
    pre = chain("ResizeToEncoder")
    x = sample(hw=8)
    out = pre(x)
    assert out["image"]["optical"].shape == (3, 4, 6, 6) and out["target"].shape == (6, 6)
    assert out["target"].dtype == torch.long and set(out["target"].unique().tolist()) <= {0, 1, 2}
    f = {"image": {"optical": torch.zeros(1, 1, 4, 4)}, "metadata": {}, "target": torch.tensor(3)}
    assert P.Resize(size=8)(f)["target"].dim() == 0  # cls targets untouched
    assert P.Resize(size=8, resize_target=False)(sample(hw=4))["target"].shape == (4, 4)




def test_assign_seasons_cyclic_s2_and_anchored_s1():
    out = P.AssignSeasons(mode="cyclic")(sample())
    assert out["metadata"]["optical"]["slot"].tolist() == [1, 2, 3, 0]  # the SSL4EO collision case
    assert out["metadata"]["sar"]["slot"].tolist() == [1, 2, 3, 0]
    assert out["metadata"]["optical"]["slot"].dtype == torch.long


def test_assign_seasons_sar_anchor_fallback_and_far_frames():
    # S1 frame 1 is 90 d from every S2 frame: falls back to the nearest centre; frame 0 stays anchored
    far = ("2020-11-27", "2021-01-15", "2021-05-26", "2021-08-30")
    out = P.AssignSeasons(mode="cyclic", anchor_max_days=10)(sample(sar_dates=far))
    nearest = S.assign_nearest(S.season_days([ed(d) for d in far], 42.66), S.season_centers())[0]
    assert out["metadata"]["sar"]["slot"][1].item() == nearest[1]
    out = P.AssignSeasons(mode="cyclic", sar_mode="nearest")(sample(sar_dates=("2021-01-15",) * 4))
    assert out["metadata"]["sar"]["slot"].tolist() == [2, 2, 2, 2]
    out = P.AssignSeasons(mode="cyclic", sar_mode="anchor")(sample(sar_dates=None))
    assert "sar" not in out["metadata"]


def test_assign_seasons_hemisphere_and_scheme():
    dates = ("2020-01-11", "2020-04-10", "2020-07-09", "2020-10-12")
    north = P.AssignSeasons(mode="nearest")(sample(dates, None, lat=30.0))["metadata"]["optical"]["slot"]
    south = P.AssignSeasons(mode="nearest")(sample(dates, None, lat=-30.0))["metadata"]["optical"]["slot"]
    assert north.tolist() == [2, 3, 0, 1] and south.tolist() == [0, 1, 2, 3]
    off = P.AssignSeasons(mode="nearest", hemisphere_aware=False)(sample(dates, None, lat=-30.0))
    assert off["metadata"]["optical"]["slot"].tolist() == [2, 3, 0, 1]
    ssl = P.AssignSeasons(mode="nearest", scheme="ssl4eo_reference")(sample(("2021-03-25", "2021-12-30"), None, lat=10.0))
    assert ssl["metadata"]["optical"]["slot"].tolist() == [3, 2]


def test_assign_seasons_modes_and_limits():
    with pytest.raises(ValueError):
        P.AssignSeasons(mode="anchor")
    three = sample(("2020-11-16", "2021-03-04", "2021-08-08"), None)
    with pytest.raises(ValueError, match="cyclic"):
        P.AssignSeasons(mode="cyclic")(three)
    out = P.AssignSeasons(mode="cyclic", cyclic_fallback="nearest")(three)
    assert out["metadata"]["optical"]["slot"].tolist() == [1, 3, 0]
    cut = P.AssignSeasons(mode="cyclic", max_center_distance_days=40)(sample())
    assert cut["metadata"]["optical"]["slot"].tolist() == [1, -1, 3, 0]  # distances 32, 48, 33, 23
    with pytest.raises(KeyError):
        P.AssignSeasons(mode="nearest")({"image": {"optical": torch.zeros(1, 1, 2, 2)},
                                        "metadata": {"optical": {"epoch_days": torch.tensor([1])}}})


def test_season_scheme_comes_from_seasons_cfg_unless_overridden():
    ssl = {"scheme": "ssl4eo_reference", "hemisphere_aware": False}
    pre = chain({"_target_": "sesy.data.preprocessing.AssignSeasons", "mode": "nearest"}, seasons_cfg=ssl)
    assert pre.ops[0].scheme == "ssl4eo_reference" and pre.ops[0].hemisphere_aware is False
    pre = chain({"_target_": "sesy.data.preprocessing.AssignSeasons", "mode": "nearest",
                 "scheme": "meteorological"}, seasons_cfg=ssl)
    assert pre.ops[0].scheme == "meteorological"


def test_seasonal_composite_one_frame_per_slot():
    dates = ("2020-07-01", "2020-07-30", "2020-10-10", "2021-01-10", "2021-01-20", "2021-01-25")
    x = sample(dates, ("2020-07-05", "2020-07-25", "2021-01-12"), lat=45.0)
    x["image"]["optical"][:] = torch.tensor([1.0, 3.0, 10.0, 2.0, 4.0, 9.0]).view(1, 6, 1, 1)
    x["image"]["sar"][:] = torch.tensor([-10.0, -20.0, 5.0]).view(1, 3, 1, 1)
    x = P.AssignSeasons(mode="nearest", sar_mode="nearest")(x)
    x = P.SeasonalComposite()(x)
    o, s = x["image"]["optical"], x["image"]["sar"]
    assert o.shape[1] == 4 and s.shape[1] == 4
    m = x["metadata"]["optical"]
    assert m["slot"].tolist() == [0, 1, 2, -1] and m["epoch_days"][3] == 0
    assert o[0, :, 0, 0].tolist() == [2.0, 10.0, 4.0, 0.0]  # medians: [1,3]->2, 10, [2,4,9]->4, empty
    assert s[0, :, 0, 0].tolist() == [-15.0, 0.0, 5.0, 0.0]
    assert x["metadata"]["sar"]["slot"].tolist() == [0, -1, 2, -1]
    # empty slot gets its centre as doy, composite doy is the circular mean
    np.testing.assert_allclose(m["doy"][3].item(), S.slot_center_doy(3, 45.0), rtol=1e-6)
    d = S.doy_from_epoch_days(torch.tensor([ed(dates[0]), ed(dates[1])])).numpy()
    np.testing.assert_allclose(m["doy"][0].item(), S.circular_mean_doy(d), rtol=1e-5)
    assert m["cloud_frac"].shape == (4,)


def test_seasonal_composite_reducers_and_static_layer():
    x = sample(("2020-07-01", "2020-07-30"), None, lat=45.0, dem=True)
    x["image"]["optical"][:] = torch.tensor([1.0, 7.0]).view(1, 2, 1, 1)
    x["metadata"]["optical"]["cloud_frac"] = torch.tensor([0.5, 0.1])
    dem = x["image"]["dem"].clone()
    P.AssignSeasons(mode="nearest")(x)
    out = P.SeasonalComposite(reducers={"optical": "least_cloudy"})(x)
    assert out["image"]["optical"][0, 0, 0, 0] == 7.0
    torch.testing.assert_close(out["image"]["dem"], dem)
    with pytest.raises(ValueError):
        P.SeasonalComposite(reducers={"optical": "mode"})
    with pytest.raises(KeyError):
        P.SeasonalComposite()(sample(dem=False))


def test_median_is_a_true_median():
    x = torch.tensor([1.0, 2.0, 100.0, 5.0]).view(1, 4, 1, 1)
    assert P._median(x).item() == 3.5


def test_frame_select_keeps_metadata_aligned():
    dates = [f"2020-{m:02d}-10" for m in (6, 7, 8, 9, 10, 11)]
    x = sample(dates, None, lat=45.0)
    x["image"]["optical"][:] = torch.arange(6.0).view(1, 6, 1, 1)
    P.AssignSeasons(mode="nearest")(x)
    slots = x["metadata"]["optical"]["slot"].tolist()
    assert slots == [0, 0, 0, 1, 1, 1]  # Sep 10 is nearer to the Oct 16 centre than to Jul 16
    out = P.FrameSelect(max_per_slot=1, eval="evenly")(x)
    kept = out["image"]["optical"][0, :, 0, 0].long().tolist()
    assert kept == [1, 4]  # the middle frame of each slot
    m = out["metadata"]["optical"]
    assert out["image"]["optical"].shape[1] == len(m["slot"]) == len(m["epoch_days"]) == len(m["doy"]) == len(m["cloud_frac"]) == 2
    assert m["epoch_days"].tolist() == [ed(dates[k]) for k in kept]
    assert m["slot"].tolist() == [0, 1]
    # train mode draws random frames, always sorted and one per slot
    pre = chain({"_target_": "sesy.data.preprocessing.FrameSelect", "max_per_slot": 2, "train": "random"})
    y = sample(dates, None, lat=45.0)
    P.AssignSeasons(mode="nearest")(y)
    out = pre.ops[0](y)
    e = out["metadata"]["optical"]["epoch_days"]
    assert len(e) == 4 and (e[1:] > e[:-1]).all()
    assert out["metadata"]["optical"]["slot"].tolist() == [0, 0, 1, 1]


def test_frame_select_drops_unassigned_frames():
    x = sample(("2020-07-01", "2020-12-01"), None, lat=45.0)
    P.AssignSeasons(mode="nearest", max_center_distance_days=20)(x)
    assert x["metadata"]["optical"]["slot"].tolist() == [0, -1]
    out = P.FrameSelect(max_per_slot=1)(x)
    assert out["image"]["optical"].shape[1] == 1 and (out["metadata"]["optical"]["slot"] >= 0).all()


def test_temporal_subsample():
    x = sample([f"2020-{m:02d}-10" for m in range(1, 11)], None)
    x["image"]["optical"][:] = torch.arange(10.0).view(1, 10, 1, 1)
    out = P.TemporalSubsample(n=4)(x)
    assert out["image"]["optical"][0, :, 0, 0].long().tolist() == [0, 3, 6, 9]
    assert len(out["metadata"]["optical"]["epoch_days"]) == len(out["metadata"]["optical"]["cloud_frac"]) == 4
    mid = P.TemporalSubsample(n=1)(sample([f"2020-{m:02d}-10" for m in range(1, 6)], None))
    assert mid["image"]["optical"].shape[1] == 1 and mid["metadata"]["optical"]["epoch_days"].item() == ed("2020-03-10")
    short = P.TemporalSubsample(n=6)(sample())
    assert short["image"]["optical"].shape[1] == 4 and short["image"]["sar"].shape[1] == 4
    rnd = P.TemporalSubsample(n=2, mode="random", sensors=["sar"])(sample())
    assert rnd["image"]["sar"].shape[1] == 2 and rnd["image"]["optical"].shape[1] == 4
    with pytest.raises(ValueError):
        P.TemporalSubsample(n=2, mode="best")
