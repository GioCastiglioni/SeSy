import pytest
import torch

from sesy.data.batch import to_model_input
from sesy.data.collate import collate_sits
from sesy.data.seasons import doy_from_epoch_days


def sample(t_opt=3, t_sar=2, hw=4, lat=10.0, target=None, slots=True, sar=True, dem=False):
    s = {"image": {"optical": torch.randn(3, t_opt, hw, hw)},
         "metadata": {"lat_deg": torch.tensor(lat), "lon_deg": torch.tensor(-lat),
                      "optical": {"epoch_days": torch.arange(t_opt) * 90 + 18000}}}
    if slots:
        s["metadata"]["optical"]["slot"] = torch.arange(t_opt) % 4
    s["metadata"]["optical"]["cloud_frac"] = torch.rand(t_opt)
    if sar:
        s["image"]["sar"] = torch.randn(2, t_sar, hw, hw)
        s["metadata"]["sar"] = {"epoch_days": torch.arange(t_sar) * 90 + 18005}
    if dem:
        s["image"]["dem"] = torch.randn(2, 1, hw, hw)
    if target is not None:
        s["target"] = target
    return s


def test_padding_valid_and_pad_values():
    b = collate_sits([sample(3, 2), sample(2, 4)])
    opt, m = b["image"]["optical"], b["metadata"]["optical"]
    assert opt.shape == (2, 3, 3, 4, 4) and b["image"]["sar"].shape == (2, 2, 4, 4, 4)
    assert m["valid"].tolist() == [[True, True, True], [True, True, False]]
    assert m["slot"].tolist() == [[0, 1, 2], [0, 1, -1]]
    assert m["epoch_days"][1].tolist() == [18000, 18090, 0]
    assert m["doy"][1, 2] == 0 and m["cloud_frac"][1, 2] == 0
    assert (opt[1, :, 2] == 0).all()
    assert b["metadata"]["sar"]["valid"].sum().item() == 6
    assert b["metadata"]["lat_deg"].shape == (2,) and b["metadata"]["lon_deg"].tolist() == [-10.0, -10.0]


def test_doy_added_from_epoch_days_and_valid_mask_in_model_input():
    b = collate_sits([sample(3, 2), sample(2, 2)])
    d = b["metadata"]["optical"]["doy"]
    torch.testing.assert_close(d[0], doy_from_epoch_days(torch.arange(3) * 90 + 18000))
    x = to_model_input(b)
    assert x["frames"]["optical"].shape == (2, 3, 3, 4, 4)
    assert x["slot"]["optical"].tolist() == [[0, 1, 2], [0, 1, -1]]
    assert x["lat"].tolist() == [10.0, 10.0]


def test_targets_stack_and_mismatch():
    seg = collate_sits([sample(target=torch.zeros(4, 4, dtype=torch.long)) for _ in range(3)])["target"]
    assert seg.shape == (3, 4, 4)
    assert collate_sits([sample(target=torch.tensor(1)), sample(target=torch.tensor(0))])["target"].tolist() == [1, 0]
    assert collate_sits([sample(target=torch.zeros(5)) for _ in range(2)])["target"].shape == (2, 5)
    with pytest.raises(KeyError):
        collate_sits([sample(target=torch.tensor(1)), sample()])


def test_missing_sensor_in_some_samples():
    b = collate_sits([sample(sar=False), sample()])
    assert b["image"]["sar"].shape[0] == 2
    assert b["metadata"]["sar"]["valid"].tolist() == [[False, False], [True, True]]
    assert (b["image"]["sar"][0] == 0).all()


def test_static_and_extra_sensor_keys():
    batch = [sample(dem=True), sample(dem=True)]
    for s in batch:
        s["image"]["sar_desc"] = torch.randn(2, 2, 4, 4)
        s["metadata"]["sar_desc"] = {"epoch_days": torch.tensor([18010, 18100])}
    b = collate_sits(batch)
    assert b["image"]["dem"].shape == (2, 2, 1, 4, 4)
    assert "dem" not in b["metadata"]
    assert b["metadata"]["sar_desc"]["valid"].all() and b["metadata"]["sar_desc"]["doy"].shape == (2, 2)
    assert set(b["image"]) == {"optical", "sar", "sar_desc", "dem"}
    x = to_model_input(b)
    assert x["slot"]["dem"].tolist() == [[-1], [-1]] and x["frames"]["dem"].shape == (2, 2, 1, 4, 4)


def test_shape_errors_and_empty():
    with pytest.raises(ValueError):
        collate_sits([])
    bad = sample()
    bad["image"]["optical"] = torch.randn(3, 3, 5, 5)
    with pytest.raises(ValueError):
        collate_sits([sample(), bad])
    bad = sample()
    bad["metadata"]["optical"]["slot"] = torch.zeros(2, dtype=torch.long)
    with pytest.raises(ValueError):
        collate_sits([sample(), bad])
    with pytest.raises(KeyError):
        s = sample()
        del s["metadata"]["lat_deg"]
        collate_sits([s, sample()])


def test_sensors_argument_restricts_and_orders():
    b = collate_sits([sample()], sensors=["sar"])
    assert list(b["image"]) == ["sar"]


def test_extra_metadata_keys_stack():
    a, c = sample(), sample()
    a["metadata"]["tile_id"], c["metadata"]["tile_id"] = 3, 4
    a["fold"], c["fold"] = torch.tensor(1), torch.tensor(2)
    b = collate_sits([a, c])
    assert b["metadata"]["tile_id"].tolist() == [3, 4] and b["fold"].tolist() == [1, 2]
