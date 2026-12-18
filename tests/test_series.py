import copy

import pytest
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sesy.data.batch import to_model_input
from sesy.data.collate import collate_sits
from sesy.data.datasets.series import WithComposites
from sesy.data.preprocessing import PairNearestDates
from sesy.losses.objectives import SeriesPLBCLObjective, SeriesSeSyObjective, frozen_bn_stats
from sesy.models.sesy import season_masks
from sesy.run import composites_config
from tests.helpers import BANDS, IGNORE, K, make_target, make_x, tiny_ltae
from tests.test_configs import cfg_for


def make_series(B=2, T=7, size=32, n_valid=(7, 3), seed=0):
    """Paired series: T dates per sensor, sample b has its first n_valid[b] dates (the rest padded)."""
    g = torch.Generator().manual_seed(seed)
    days = 17775.0 + torch.arange(T).float() * 40
    x = {"frames": {}, "slot": {}, "doy": {}, "days": {}, "band_mask": {}, "lat": torch.zeros(B), "lon": torch.zeros(B)}
    valid = torch.arange(T)[None] < torch.tensor(n_valid)[:, None]
    for s, bands in BANDS.items():
        f = torch.randn(B, len(bands), T, size, size, generator=g)
        x["frames"][s] = f * valid[:, None, :, None, None]
        x["slot"][s] = torch.where(valid, (torch.arange(T) % 4).repeat(B, 1), torch.full((B, T), -1))
        x["doy"][s] = torch.where(valid, ((days % 365) / 365).repeat(B, 1), torch.zeros(B, T))
        x["days"][s] = torch.where(valid, days.repeat(B, 1), torch.zeros(B, T))
    return x


def test_paired_frames_take_the_season_of_their_s2_date():
    sample = {"image": {"optical": torch.zeros(1, 3, 2, 2), "sar": torch.zeros(1, 4, 2, 2)},
              "metadata": {"optical": {"epoch_days": torch.tensor([10, 50, 90]), "slot": torch.tensor([1, 1, 2])},
                           "sar": {"epoch_days": torch.tensor([12, 48, 95, 200]), "slot": torch.tensor([1, 2, 2, 3])}}}
    out = PairNearestDates("optical")(sample)
    assert out["metadata"]["sar"]["epoch_days"].tolist() == [12, 48, 95]
    assert out["metadata"]["sar"]["slot"].tolist() == [1, 1, 2]


def _sample(i, t_series=5):
    g = torch.Generator().manual_seed(i)
    target = torch.randint(0, K, (8, 8), generator=g)
    def part(T):
        return {"image": {s: torch.randn(len(b), T, 8, 8, generator=g) for s, b in BANDS.items()},
                "metadata": {s: {"slot": torch.arange(T) % 4, "epoch_days": 17775 + 30 * torch.arange(T)}
                             for s in BANDS} | {"lat_deg": torch.tensor(0.0), "lon_deg": torch.tensor(0.0)},
                "target": target.clone()}
    return part(t_series), part(4)


def test_with_composites_pairs_samples_and_collates():
    pairs = [_sample(i, t_series=5 + i) for i in range(3)]
    ds = WithComposites([p[0] for p in copy.deepcopy(pairs)], [p[1] for p in copy.deepcopy(pairs)])
    batch = collate_sits([ds[i] for i in range(3)])
    assert batch["image"]["optical"].shape[2] == 7 and batch["composites"]["image"]["optical"].shape[2] == 4
    assert "target" not in batch["composites"]
    x = to_model_input(batch)
    assert x["composites"]["frames"]["sar"].shape[:3] == (3, len(BANDS["sar"]), 4)
    bad = copy.deepcopy(pairs)
    bad[1][1]["target"] = (bad[1][1]["target"] + 1) % K
    with pytest.raises(ValueError, match="targets differ"):
        WithComposites([p[0] for p in bad], [p[1] for p in bad])[1]


@pytest.mark.parametrize("cls,kw", [(SeriesPLBCLObjective, {}), (SeriesSeSyObjective, {}),
                                    (SeriesSeSyObjective, {"augment_composites": False})])
def test_series_objectives_train_and_keep_bn_stats_of_the_series(cls, kw):
    torch.manual_seed(0)
    views = instantiate({"_target_": "sesy.data.views.SegViews"})
    obj = cls(tiny_ltae(), ignore_index=IGNORE, num_classes=K, views=views, n_anchors=64, n_context=128, **kw).train()
    x = make_series(B=2, T=7, n_valid=(7, 5))
    x["composites"] = make_x(B=2)
    target = make_target(B=2)
    ref = copy.deepcopy(obj.decoder).train()
    torch.manual_seed(1)  # same L-TAE dropout draws for x0 in both
    with torch.no_grad():
        ref.decode_features(x)
    torch.manual_seed(1)
    out = obj(x, target)
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and out["bcl"] > 0
    assert obj.decoder.aggregator.ltae[0].in_norm.weight.grad is not None
    bn = [m for m in obj.decoder.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    bn_ref = [m for m in ref.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    for a, b in zip(bn, bn_ref):
        assert torch.allclose(a.running_mean, b.running_mean, atol=1e-6)
    with pytest.raises(KeyError, match="composites"):
        obj({k: v for k, v in x.items() if k != "composites"}, target)


def test_series_configs_compose():
    cfg = cfg_for("dataset=gb2_pastis_series", "temporal=series", "loss=sesy_series")
    plain = OmegaConf.to_container(cfg, resolve=True)
    assert plain["loss"]["_target_"].endswith("SeriesSeSyObjective")
    assert plain["loss"]["augment_composites"] is True
    assert plain["loss"]["n_anchors"] == 1024 and plain["loss"]["n_context"] == 4096 and plain["loss"]["tau"] == 0.1
    assert [op["_target_"].rsplit(".", 1)[1] for op in plain["temporal"]["ops"]] == ["AssignSeasons", "PairNearestDates"]
    comp = composites_config(cfg)
    assert comp.dataset._target_.endswith("SeasonComposites") and "composites" not in comp.dataset
    assert comp.dataset.cache_root.endswith("geobench2/pastis_composites")
    assert [op["_target_"].rsplit(".", 1)[1] for op in comp.temporal.ops] == ["AssignSeasons", "SeasonalComposite"]
    assert "composites" in cfg.dataset
    plbcl = cfg_for("dataset=gb2_pastis_series", "temporal=series", "loss=plbcl_series")
    assert plbcl.loss._target_.endswith("SeriesPLBCLObjective")


def test_decode_grids_matches_decode_features():
    dec = tiny_ltae().eval()
    x = make_series(B=2, T=7, n_valid=(7, 4))
    with torch.no_grad():
        grids, valid, time, _ = dec.per_date_features(x)
        assert torch.allclose(dec.decode_grids(grids, valid, time), dec.decode_features(x), atol=1e-6)
        # a subset of the dates taken from the maps equals encoding that subset of the input
        idx = torch.tensor([[0, 3, 5, 6], [1, 2, 0, 0]])
        keep = torch.tensor([[True, True, True, False], [True, True, False, False]])
        rows = torch.arange(2)[:, None]
        sub = [g[rows, idx] * keep.view(2, 4, 1, 1, 1) for g in grids]
        sub_time = torch.where(keep, time[rows, idx], torch.zeros(2, 4))
        xs = {k: v for k, v in x.items() if k not in ("frames", "slot", "doy", "days")}
        xs["frames"] = {s: x["frames"][s][rows, :, idx].permute(0, 2, 1, 3, 4) * keep[:, None, :, None, None]
                        for s in x["frames"]}
        xs["slot"] = {s: torch.where(keep, x["slot"][s][rows, idx], torch.full_like(idx, -1)) for s in x["slot"]}
        xs["doy"] = {s: torch.where(keep, x["doy"][s][rows, idx], torch.zeros(2, 4)) for s in x["doy"]}
        xs["days"] = {s: torch.where(keep, x["days"][s][rows, idx], torch.zeros(2, 4)) for s in x["days"]}
        assert torch.allclose(dec.decode_grids(sub, keep, sub_time), dec.decode_features(xs), atol=1e-5)


def test_sesy_series_season_views_are_the_series_masked_by_season():
    """decode_masked on the GFM maps of x0 equals decode_features(x0, masks): the season views need no GFM pass."""
    dec = tiny_ltae().train()
    x = make_series(B=2, T=8, n_valid=(8, 6))
    grids, valid, time, season = dec.per_date_features(x)
    a, b = copy.deepcopy(dec), copy.deepcopy(dec)
    with torch.no_grad(), frozen_bn_stats(a), frozen_bn_stats(b):
        torch.manual_seed(2)
        ref = a.decode_features(x, masks=season_masks(), bn_groups=[4])
        torch.manual_seed(2)
        out = b.decode_masked(grids, valid, time, season, season_masks(), [4])
    assert out.shape[0] == 4 * 2 and torch.allclose(out, ref, atol=1e-5)
