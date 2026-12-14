"""Downstream dataset helpers: date parsing and frame selection."""

import datetime as dt

import numpy as np
import pytest

from sesy.data.datasets import base
from sesy.data.datasets.base import epoch_days


def days(s: str) -> int:
    return (dt.date.fromisoformat(s) - dt.date(1970, 1, 1)).days


def test_epoch_days_formats():
    assert epoch_days("1970-01-01") == 0
    ref = days("2016-08-12")
    for v in ("2016-08-12", "2016/08/12", "20160812", 20160812, "2016-08-12T10:30:00", "2016-08-12 00:00:00",
              np.datetime64("2016-08-12"), dt.date(2016, 8, 12), dt.datetime(2016, 8, 12, 23)):
        assert epoch_days(v) == ref, v
    import pandas as pd

    assert epoch_days(pd.Timestamp("2016-08-12")) == ref
    assert ref != days("2016-12-08")  # a day-first parse
    for bad in ("12/08/2016", "08-12-2016", "2016", None, np.datetime64("NaT")):
        with pytest.raises(ValueError):
            epoch_days(bad)


def test_select_frames():
    tr = base.SITSDataset.__new__(base.SITSDataset)
    tr.max_frames, tr.split = 4, "train"
    for _ in range(5):
        idx = tr.select_frames(10)
        assert len(idx) == 4 and np.all(np.diff(idx) > 0) and idx.min() >= 0 and idx.max() < 10
    assert tr.select_frames(3).tolist() == [0, 1, 2]
    tr.split = "val"
    assert tr.select_frames(10).tolist() == [0, 3, 6, 9] == tr.select_frames(10).tolist()
    tr.max_frames = None
    assert tr.select_frames(7).tolist() == list(range(7))
