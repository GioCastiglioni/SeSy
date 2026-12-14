"""SeasonComposites: the reader of tools/composite_cache.py caches."""

import numpy as np
import pytest
import torch

from sesy.data.datasets.base import epoch_days_array
from sesy.data.datasets.composites import SeasonComposites

BASE = dict(root_path="/nowhere", dataset_name="tiny", classes=["a", "b"], num_classes=2, ignore_index=-1,
            img_size=4, bands={"optical": ["B2", "B3"], "sar": ["VV", "VH"]}, distribution=[0.5, 0.5],
            data_mean={"optical": [0, 0], "sar": [0, 0]}, data_std={"optical": [1, 1], "sar": [1, 1]},
            sensors=["optical", "sar"])


def make_cache(root, with_days=True):
    n = 2
    for s, c in (("optical", 2), ("sar", 2)):
        x = np.arange(n * c * 4 * 16, dtype=np.float32).reshape(n, c, 4, 4, 4)
        np.save(root / f"train_{s}.npy", x)
        np.save(root / f"train_slot_{s}.npy", np.array([[0, 1, -1, 3], [0, -1, -1, -1]], np.int8))
        if with_days:
            np.save(root / f"train_days_{s}.npy", np.array([[17380, 17470, 0, 17290], [17375, 0, 0, 0]], np.int64))
    np.save(root / "train_target.npy", np.zeros((n, 4, 4), np.uint8))
    np.savez(root / "train_meta.npz", lat=np.array([7.0, 7.0], np.float32), lon=np.array([30.0, 30.0], np.float32))


def test_reads_stored_days_and_ignores_reader_options(tmp_path):
    make_cache(tmp_path)
    ds = SeasonComposites(cache_root=str(tmp_path), split="train", sar_orbit_mode="merge", **BASE)
    s = ds[0]
    assert s["image"]["optical"].shape == (2, 3, 4, 4)
    assert torch.equal(s["image"]["optical"][:, 2], torch.from_numpy(np.load(tmp_path / "train_optical.npy")[0][:, 3]))
    assert s["metadata"]["sar"]["epoch_days"].tolist() == [17380, 17470, 17290]
    assert ds[1]["image"]["sar"].shape[1] == 1


def test_slot_center_for_caches_without_days(tmp_path):
    make_cache(tmp_path, with_days=False)
    centers = ["2019-07-16", "2018-10-16", "2019-01-15", "2019-04-15"]
    ds = SeasonComposites(cache_root=str(tmp_path), split="train", slot_center=centers, **BASE)
    expected = epoch_days_array([int(d.replace("-", "")) for d in centers])
    assert ds[0]["metadata"]["optical"]["epoch_days"].tolist() == [expected[0], expected[1], expected[3]]
    with pytest.raises(ValueError):
        SeasonComposites(cache_root=str(tmp_path), split="train", **BASE)
