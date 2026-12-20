import json
import math
import os

import numpy as np
import pytest
import torch
import torch.nn as nn

from sesy.data.datasets.subset import load_subset, random_subset, target_signature
from sesy.engine.evaluator import Evaluator
from sesy.losses.objectives import RegressionObjective, StandardisedMSE

BIOMASSTERS = os.path.join(os.environ.get("SESY_DATA", os.path.expanduser("~/workspace/datasets")),
                           "geobench2", "biomassters")


class Const(nn.Module):
    """Predicts the standardised value `v` everywhere."""

    def __init__(self, v: float):
        super().__init__()
        self.v = nn.Parameter(torch.tensor(float(v)))

    def forward(self, x, output_size=None):
        f = next(iter(x["frames"].values()))
        return self.v.expand(f.shape[0], 1, *(output_size or f.shape[-2:]))


def test_standardised_mse_regresses_the_standardised_target_and_skips_non_finite_pixels():
    loss = StandardisedMSE(mean=10.0, std=2.0)
    target = torch.tensor([[[12.0, float("nan")]]])
    assert torch.isclose(loss(torch.full((1, 1, 1, 2), 1.0), target), torch.tensor(0.0))
    assert torch.isclose(loss(torch.zeros(1, 1, 1, 2), target), torch.tensor(1.0))


def test_regression_objective_trains_the_head_towards_the_target():
    obj = RegressionObjective(Const(0.0), target_mean=5.0, target_std=1.0)
    x = {"frames": {"optical": torch.zeros(2, 1, 3, 4, 4)}}
    out = obj(x, torch.full((2, 4, 4), 7.0))
    out["loss"].backward()
    assert torch.isclose(out["mse"], torch.tensor(4.0)) and obj.decoder.v.grad < 0


def test_evaluator_reports_rmse_and_mae_in_target_units():
    ev = Evaluator("regression", 1, ignore_index=-1, precision="fp32", target_mean=10.0, target_std=2.0)
    batch = {"image": {"optical": torch.zeros(1, 3, 1, 2, 2)}, "target": torch.tensor([[[10.0, 14.0], [8.0, 10.0]]]),
             "metadata": {"optical": {"epoch_days": torch.zeros(1, 1, dtype=torch.long)}}}
    m = ev.evaluate(Const(0.0), [batch], torch.device("cpu"), criterion=StandardisedMSE(10.0, 2.0))
    assert math.isclose(m["RMSE"], math.sqrt((16 + 4) / 4)) and math.isclose(m["MAE"], 6 / 4)
    assert math.isclose(m["loss"], (4 + 1) / 4)


def test_float_targets_get_a_sum_signature_and_uniform_subsets_are_reproducible():
    assert target_signature(np.full((2, 2), 0.25, np.float32), 1) == [1.0]
    assert target_signature(np.array([[0, 1], [1, 2]]), 3, ignore_index=2) == [1, 2, 0]
    a, b = random_subset(100, 0.1, seed=3), random_subset(100, 0.1, seed=3)
    assert len(a) == 10 and (a == b).all() and len(set(a.tolist())) == 10


def test_load_subset_checks_float_targets(tmp_path):
    raw = [{"target": torch.full((2, 2), float(i))} for i in range(5)]
    spec = {"indices": [1, 3], "check": {"2": [8.0]}, "stats": {"N": 5}}
    path = tmp_path / "s.json"
    path.write_text(json.dumps(spec))
    assert load_subset(str(path), raw, 1, -1) == [1, 3]
    spec["check"] = {"2": [9.0]}
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        load_subset(str(path), raw, 1, -1)


@pytest.mark.skipif(not os.path.isdir(BIOMASSTERS), reason="BioMassters is not on disk")
def test_biomassters_reader_returns_paired_months_and_the_biomass_map():
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate

    from sesy.run import CONFIG_DIR

    with initialize_config_dir(CONFIG_DIR, version_base=None):
        cfg = compose("train", ["dataset=gb2_biomassters"])
    ds = instantiate(cfg.dataset, split="val", _convert_="all")
    s = ds[0]
    opt, sar = s["image"]["optical"], s["image"]["sar"]
    assert opt.shape[0] == 10 and sar.shape[0] == 2 and opt.shape[-2:] == (256, 256)
    assert 1 <= opt.shape[1] <= 12 and sar.shape[1] <= 12
    assert s["target"].dtype == torch.float32 and s["target"].shape == (256, 256) and (s["target"] >= 0).all()
    days = s["metadata"]["optical"]["epoch_days"]
    assert (days.diff() > 0).all() and float(sar.max()) < 50 and float(sar.min()) > -100
