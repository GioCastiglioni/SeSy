import os

import numpy as np
import pytest
import torch

from sesy.constants import DAYS_PER_YEAR
from sesy.data import seasons as S


def ed(date: str) -> int:
    return int(S.epoch_days_from_datetime64(np.datetime64(date)))


def test_doy_is_calendar_correct():
    days = np.array([ed("2020-01-01"), ed("2020-03-01"), ed("2021-03-01"), ed("2020-12-31"), ed("1969-12-31")])
    np.testing.assert_array_equal(S.day_of_year0(days), [0, 60, 59, 365, 364])
    doy = S.doy_from_epoch_days(days)
    assert isinstance(doy, np.ndarray)
    np.testing.assert_allclose(doy, np.array([0, 60, 59, 365, 364]) / DAYS_PER_YEAR)
    assert (doy >= 0).all() and (doy < 1).all()
    t = S.doy_from_epoch_days(torch.tensor(days))
    assert isinstance(t, torch.Tensor) and t.dtype == torch.float32
    np.testing.assert_allclose(t.numpy(), doy, rtol=1e-6)


def test_epoch_days_from_datetime64_floors():
    t = np.array(["2020-11-16T02:30:01", "1970-01-01T00:00:00", "1969-12-31T23:00:00"], dtype="datetime64[ns]")
    np.testing.assert_array_equal(S.epoch_days_from_datetime64(t), [ed("2020-11-16"), 0, -1])


def test_season_centers():
    np.testing.assert_array_equal(S.season_centers("meteorological"), [196, 288, 14, 104])
    np.testing.assert_array_equal(S.season_centers("ssl4eo_reference"), [171, 264, 354, 78])
    custom = {"summer": "07-01", "autumn": 280, "winter": "01-01", "spring": 100}
    np.testing.assert_array_equal(S.season_centers(centers=custom), [181, 280, 0, 100])
    np.testing.assert_array_equal(S.season_centers(centers=[1, 2, 3, 4]), [1, 2, 3, 4])
    with pytest.raises(ValueError):
        S.season_centers("nope")
    with pytest.raises(ValueError):
        S.season_centers(centers=[1, 2, 3])


def test_hemisphere_shift_and_distance():
    days = np.array([[10.0, 200.0], [10.0, 200.0]])
    out = S.hemisphere_shift(days, np.array([45.0, -45.0]))
    np.testing.assert_allclose(out[0], [10, 200])
    np.testing.assert_allclose(out[1], [(10 + DAYS_PER_YEAR / 2) % DAYS_PER_YEAR, (200 + DAYS_PER_YEAR / 2) % DAYS_PER_YEAR])
    np.testing.assert_allclose(S.hemisphere_shift(days, -1.0, hemisphere_aware=False), days)
    np.testing.assert_allclose(S.circular_day_distance(1, 364), 2.25)
    np.testing.assert_allclose(S.circular_day_distance(100, 10), 90)


def test_assign_nearest_and_hemisphere():
    c = S.season_centers()
    north = S.season_days([ed("2020-07-16"), ed("2021-01-15"), ed("2020-10-16"), ed("2020-04-15")], 40.0)
    np.testing.assert_array_equal(S.assign_nearest(north, c)[0], [0, 2, 1, 3])
    south = S.season_days([ed("2020-07-16"), ed("2021-01-15")], -40.0)
    np.testing.assert_array_equal(S.assign_nearest(south, c)[0], [2, 0])


def test_assign_cyclic_fixes_collisions():
    # Sample 0080717 of the SSL4EO val split (lat 42.66): nearest puts Mar 4 and May 18 in spring.
    dates = [ed("2020-11-16"), ed("2021-03-04"), ed("2021-05-18"), ed("2021-08-08")]
    days = S.season_days(dates, 42.66)
    c = S.season_centers()
    np.testing.assert_array_equal(S.assign_nearest(days, c)[0], [1, 3, 3, 0])
    slot, dist, k = S.assign_cyclic(days, c)
    np.testing.assert_array_equal(slot, [1, 2, 3, 0])
    assert int(k) == 1
    np.testing.assert_allclose(dist, [32, 48, 33, 23])
    # Sample 0060573 (lat -30.64): Jan/Apr/Jul/Oct are summer/autumn/winter/spring in the south.
    south = S.season_days([ed("2020-01-11"), ed("2020-04-10"), ed("2020-07-09"), ed("2020-10-12")], -30.64)
    np.testing.assert_array_equal(S.assign_cyclic(south, c)[0], [0, 1, 2, 3])
    with pytest.raises(ValueError):
        S.assign_cyclic(days[:3], c)


def test_assign_cyclic_vectorised_matches_rows():
    rng = np.random.default_rng(0)
    start = rng.integers(ed("2019-12-01"), ed("2020-12-01"), size=200)
    gaps = rng.integers(60, 120, size=(200, 3))
    dates = np.concatenate([start[:, None], start[:, None] + np.cumsum(gaps, 1)], 1)
    lat = rng.uniform(-60, 60, size=200)
    slot, dist = S.assign_seasons(dates, lat, mode="cyclic")
    assert (np.sort(slot, 1) == np.arange(4)).all()
    np.testing.assert_array_equal((slot - slot[:, :1]) % 4, np.tile(np.arange(4), (200, 1)))
    for i in range(0, 200, 37):
        row_slot, row_dist = S.assign_seasons(dates[i], lat[i], mode="cyclic")
        np.testing.assert_array_equal(row_slot, slot[i])
        np.testing.assert_allclose(row_dist, dist[i])
    far, _ = S.assign_seasons(dates, lat, mode="cyclic", max_center_distance_days=20)
    np.testing.assert_array_equal(far, np.where(dist > 20, -1, slot))


def test_assign_anchor():
    ref = np.array([100, 190, 280, 370])
    ref_slot = np.array([3, 0, 1, 2])
    # 330 is 40 d from 370 (slot 2) and 50 d from 280: the nearest reference frame wins
    np.testing.assert_array_equal(S.assign_anchor([104, 180, 330, 371], ref, ref_slot, 45), [3, 0, 2, 2])
    # beyond max_days of every reference frame: -1 (AssignSeasons then falls back to the nearest centre)
    np.testing.assert_array_equal(S.assign_anchor([104, 235, 430], ref, ref_slot, 45), [3, 0, -1])
    np.testing.assert_array_equal(S.assign_anchor([235], ref, ref_slot, 44), [-1])
    np.testing.assert_array_equal(S.assign_anchor([5], [], [], 45), [-1])


def test_circular_mean_and_centres():
    m = float(S.circular_mean_doy(np.array([0.95, 0.05])))
    assert min(m, 1 - m) < 1e-9
    np.testing.assert_allclose(S.circular_mean_doy(np.array([0.2, 0.3])), 0.25)
    np.testing.assert_allclose(S.slot_center_doy(0, 10.0), 196 / DAYS_PER_YEAR)
    np.testing.assert_allclose(S.slot_center_doy(0, -10.0), ((196 + DAYS_PER_YEAR / 2) % DAYS_PER_YEAR) / DAYS_PER_YEAR)
    np.testing.assert_allclose(S.slot_center_doy(np.array([2, -1]), 10.0, scheme="ssl4eo_reference"), [354 / DAYS_PER_YEAR, 0])
    d = S.slot_center_distance(np.array([196.0, 10.0]), np.array([0, -1]), S.season_centers())
    assert d[0] == 0 and np.isnan(d[1])


META_DIR = os.environ.get("SESY_SSL4EO_META")


@pytest.mark.skipif(not META_DIR or not os.path.exists(os.path.join(META_DIR or "", "val_metadata.parquet")),
                    reason="set SESY_SSL4EO_META to the folder with the SSL4EO v1.1 metadata parquets")
@pytest.mark.parametrize("split", ["val", "train"])
def test_real_ssl4eo_metadata(split):
    pd = pytest.importorskip("pandas")
    path = os.path.join(META_DIR, f"{split}_metadata.parquet")
    if not os.path.exists(path):
        pytest.skip(f"{path} absent")
    cols = ["center_lat"] + [f"S2_time_{i}" for i in range(4)] + [f"S1_time_{i}" for i in range(4)]
    df = pd.read_parquet(path, columns=cols)
    s2 = np.stack([S.epoch_days_from_datetime64(df[f"S2_time_{i}"].values) for i in range(4)], -1)
    s1 = np.stack([S.epoch_days_from_datetime64(df[f"S1_time_{i}"].values) for i in range(4)], -1)
    lat = df["center_lat"].values
    slot, dist = S.assign_seasons(s2, lat, mode="cyclic")
    assert (np.sort(slot, 1) == np.arange(4)).all(), "cyclic assignment must give 4 distinct slots per row"
    assert 20 <= np.median(dist) <= 28
    assert 38 <= np.percentile(dist, 90) <= 48
    assert 0.03 <= (dist > DAYS_PER_YEAR / 8).mean() <= 0.08
    nearest, _ = S.assign_seasons(s2, lat, mode="nearest")
    collide = (np.sort(nearest, 1)[:, 1:] == np.sort(nearest, 1)[:, :-1]).any(1).mean()
    assert 0.10 <= collide <= 0.20
    anchored = np.stack([S.assign_anchor(s1[i], s2[i], slot[i], 45) for i in range(min(len(df), 2000))])
    assert (anchored == slot[: len(anchored)]).all(1).mean() > 0.999
