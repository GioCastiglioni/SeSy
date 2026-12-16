"""Label-scarce subsets: the selection, the subset files of tools/label_subset.py and subset.<split>=<file>."""

import importlib.util
import json
import os

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

import sesy.run as run
from sesy.data.datasets.subset import LabelSubset, class_counts, load_subset, select_subset, subset_spec

TOOL = os.path.join(os.path.dirname(__file__), "..", "tools", "label_subset.py")


def long_tailed_counts(N=400, seed=0):
    rng = np.random.default_rng(seed)
    freq = np.array([0.4, 0.25, 0.15, 0.1, 0.07, 0.03])
    counts = np.zeros((N, len(freq)))
    for i in range(N):
        k = rng.integers(1, 4)
        cls = rng.choice(len(freq), k, replace=False, p=freq)
        counts[i, cls] = rng.integers(1, 200, k)
    return counts


def targets(N=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randint(0, 4, (5, 5), generator=g) for _ in range(N)]


def write_subset(tmp_path, ts, fraction=0.25, seed=0):
    counts = np.stack([class_counts(t, 4) for t in ts])
    idx, stats = select_subset(counts, fraction, seed, draws=50)
    path = tmp_path / "subset.json"
    path.write_text(json.dumps(subset_spec(counts, idx, stats, dataset="tiny")))
    return path, idx


def test_class_counts_leave_out_ignore_index_and_other_values():
    assert class_counts(torch.tensor([[0, 1, 1], [2, 5, -1]]), 3, ignore_index=2).tolist() == [1, 2, 0]


def test_selection_keeps_size_and_classes_and_beats_the_median_draw():
    counts = long_tailed_counts()
    idx, st = select_subset(counts, 0.1, seed=0, draws=400, min_samples=2)
    assert len(idx) == st["n"] == 40 and len(np.unique(idx)) == 40 and np.all(np.diff(idx) > 0)
    assert min(st["samples_per_class"]) >= 2
    assert st["worst_ratio"] <= st["random_median_worst_ratio"]
    q, p = counts[idx].sum(0) / counts[idx].sum(), counts.sum(0) / counts.sum()
    assert np.isclose(np.exp(np.abs(np.log(q / p)).max()), st["worst_ratio"])


def test_selection_is_reproducible_per_seed():
    counts = long_tailed_counts()
    a, _ = select_subset(counts, 0.1, seed=0, draws=200)
    b, _ = select_subset(counts, 0.1, seed=0, draws=200)
    c, _ = select_subset(counts, 0.1, seed=1, draws=200)
    assert np.array_equal(a, b) and not np.array_equal(a, c)


def test_selection_fails_when_no_draw_has_every_class():
    counts = long_tailed_counts()
    counts[:, 5] = 0
    counts[0, 5] = 10
    with pytest.raises(RuntimeError, match="every class"):
        select_subset(counts, 0.1, seed=0, draws=50, min_samples=2)


def test_subset_file_only_serves_the_split_it_was_drawn_from(tmp_path):
    ts = targets()
    path, idx = write_subset(tmp_path, ts)
    raw = [{"target": t} for t in ts]
    assert load_subset(str(path), raw, 4, None) == idx.tolist()
    with pytest.raises(ValueError, match="the split has"):
        load_subset(str(path), raw[:-1], 4, None)
    with pytest.raises(ValueError, match="other class counts"):
        load_subset(str(path), raw[::-1], 4, None)


def test_build_dataset_keeps_only_the_subset_of_its_split(tmp_path, monkeypatch):
    ts = targets()
    path, idx = write_subset(tmp_path, ts)
    raw = [{"target": t, "i": i} for i, t in enumerate(ts)]
    monkeypatch.setattr(run, "instantiate", lambda *a, **k: raw)
    monkeypatch.setattr(run, "build_preprocessor", lambda cfg, split: None)
    monkeypatch.setattr(run, "_with_transform", lambda ds, pre: ds)
    cfg = OmegaConf.create({"dataset": {"num_classes": 4, "ignore_index": None},
                            "subset": {"train": str(path), "val": None}})
    ds = run.build_dataset(cfg, "train")
    assert isinstance(ds, LabelSubset) and [ds[i]["i"] for i in range(len(ds))] == idx.tolist()
    assert run.build_dataset(cfg, "val") is raw


@pytest.mark.parametrize("name,suffix", [("mtlcc", "mtlcc_composites"), ("mtlcc_cached", "mtlcc_composites"),
                                         ("gb2_pastis", "pastis_composites"),
                                         ("gb2_pastis_series", "pastis_composites")])
def test_tool_reads_the_composite_cache_of_each_dataset(name, suffix):
    spec = importlib.util.spec_from_file_location("label_subset", TOOL)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    assert tool.cache_root(name, tool.dataset_cfg(name)).rstrip("/").endswith(suffix)
