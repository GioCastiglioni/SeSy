import os

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from tests.helpers import make_target, make_x

CONFIGS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
COMBOS = [("ltae", "ce"), ("ltae", "plbcl"), ("sesy", "ce"), ("sesy", "plbcl"), ("sesy", "sesy")]
TINY = ["gfm.weights=null", "+gfm.dim=32", "+gfm.depth=4", "+gfm.num_heads=2", "gfm.output_layers=[0,1,2,3]",
        "gfm.input_size=32"]


def cfg_for(*overrides):
    with initialize_config_dir(CONFIGS, version_base=None):
        return compose("train", list(overrides))


@pytest.mark.parametrize("gfm", ["croma", "terramind", "dofa"])
@pytest.mark.parametrize("pipeline,loss", COMBOS)
def test_every_combination_composes(gfm, pipeline, loss):
    cfg = cfg_for(f"gfm={gfm}", f"pipeline={pipeline}", f"loss={loss}")
    plain = OmegaConf.to_container(cfg, resolve=True)
    assert plain["model"]["input_bands"] == plain["gfm"]["input_bands"]
    assert plain["task"]["evaluator"]["tile_size"] == plain["gfm"]["input_size"]
    assert plain["decoder"]["finetune"] is (pipeline == "sesy")
    if loss != "ce":
        assert plain["loss"]["n_anchors"] == (256 if loss == "sesy" else 1024)
        assert plain["loss"]["n_context"] == 4096 and plain["loss"]["tau"] == 0.1
        assert plain["loss"]["views"]["scale"] == [0.2, 1.0]
    assert plain["loss"]["ignore_index"] == plain["dataset"]["ignore_index"] == 19


@pytest.mark.parametrize("pipeline,loss", COMBOS)
def test_configs_build_a_trainable_objective(pipeline, loss):
    extra = ["+model.fusion.width=32", "model.fusion.depth=4", "+model.fusion.heads=2"] if pipeline == "sesy" else []
    cfg = cfg_for(f"pipeline={pipeline}", f"loss={loss}", "dataset.num_classes=6", "dataset.ignore_index=5",
                  "decoder.channels=16", *TINY, *extra)
    torch.manual_seed(0)
    encoder = instantiate(cfg.model, _convert_="all")
    decoder = instantiate(cfg.decoder, encoder=encoder, _convert_="all")
    obj = instantiate(cfg.loss, decoder=decoder, _convert_="all").train()
    out = obj(make_x(), make_target())
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert type(obj).__name__ == {"ce": "CEObjective", "plbcl": "PLBCLObjective", "sesy": "SeSyObjective"}[loss]
