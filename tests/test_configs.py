import os

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from omegaconf import OmegaConf

from sesy.run import match_dataset_sensors
from tests.helpers import make_target, make_x

CONFIGS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
COMBOS = [("ltae", "ce"), ("ltae", "plbcl"), ("ltae", "sesy"), ("vit", "ce"), ("vit", "plbcl"), ("vit", "sesy")]
TINY = ["gfm.weights=null", "+gfm.dim=32", "+gfm.depth=4", "+gfm.num_heads=2", "gfm.output_layers=[0,1,2,3]",
        "gfm.input_size=32"]


def cfg_for(*overrides):
    with initialize_config_dir(CONFIGS, version_base=None):
        return compose("train", list(overrides))


@pytest.mark.parametrize("gfm", ["croma", "terramind", "dofa", "seamo"])
@pytest.mark.parametrize("pipeline,loss", COMBOS)
def test_every_combination_composes(gfm, pipeline, loss):
    cfg = cfg_for(f"gfm={gfm}", f"pipeline={pipeline}", f"loss={loss}")
    plain = OmegaConf.to_container(cfg, resolve=True)
    assert plain["model"]["input_bands"] == plain["gfm"]["input_bands"]
    assert plain["task"]["evaluator"]["tile_size"] == plain["gfm"]["input_size"]
    assert plain["decoder"]["finetune"] is False
    if pipeline == "vit":
        assert plain["model"]["finetune_gfm"] is False
    if loss != "ce":
        assert plain["loss"]["n_anchors"] == 1024 and plain["loss"]["n_context"] == 4096
        assert plain["loss"]["tau"] == 0.1
        assert plain["loss"]["views"]["scale"] == [0.2, 1.0]
    assert plain["loss"]["ignore_index"] == plain["dataset"]["ignore_index"] == 19


@pytest.mark.parametrize("pipeline,loss", COMBOS)
def test_configs_build_a_trainable_objective(pipeline, loss):
    extra = ["+model.fusion.width=32", "model.fusion.depth=4", "+model.fusion.heads=2"] if pipeline == "vit" else []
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


@pytest.mark.parametrize("gfm", ["croma", "terramind", "dofa", "seamo"])
@pytest.mark.parametrize("pipeline,loss", COMBOS)
def test_s2_only_dataset_keeps_the_gfm_on_optical(gfm, pipeline, loss):
    cfg = match_dataset_sensors(cfg_for(f"gfm={gfm}", f"pipeline={pipeline}", f"loss={loss}", "dataset=mtlcc_cached"))
    plain = OmegaConf.to_container(cfg, resolve=True)
    assert list(plain["model"]["input_bands"]) == ["optical"] and len(plain["model"]["input_bands"]["optical"]) == 12
    assert plain["loss"]["ignore_index"] == plain["dataset"]["ignore_index"] == 17
    assert plain["decoder"]["num_classes"] == 18


def test_croma_trains_its_optical_vit_alone_on_s2_only_batches():
    cfg = match_dataset_sensors(cfg_for("gfm=croma", "dataset=mtlcc_cached", "pipeline=ltae", "loss=sesy",
                                        "gfm.weights=null", "gfm.input_size=16", "decoder.channels=16",
                                        "dataset.num_classes=6", "dataset.ignore_index=5"))
    torch.manual_seed(0)
    encoder = instantiate(cfg.model, _convert_="all")
    assert encoder.mode == "optical" and not hasattr(encoder, "cross_encoder")
    decoder = instantiate(cfg.decoder, encoder=encoder, _convert_="all")
    obj = instantiate(cfg.loss, decoder=decoder, _convert_="all").train()
    x = make_x(size=16)
    for key in ("frames", "slot", "doy", "days"):
        x[key].pop("sar")
    out = obj(x, make_target(size=16))
    out["loss"].backward()
    assert torch.isfinite(out["loss"])


@pytest.mark.parametrize("loss", ["ce", "plbcl", "sesy"])
def test_seamo_trains_under_the_ltae_pipeline(loss):
    cfg = cfg_for("gfm=seamo", "pipeline=ltae", f"loss={loss}", "dataset.num_classes=6", "dataset.ignore_index=5",
                  "decoder.channels=16", "gfm.weights=null", "+gfm.dim=32", "+gfm.depth=4", "+gfm.num_heads=4",
                  "gfm.output_layers=[0,1,2,3]", "gfm.input_size=32")
    torch.manual_seed(0)
    encoder = instantiate(cfg.model, _convert_="all")
    decoder = instantiate(cfg.decoder, encoder=encoder, _convert_="all")
    decoder.set_encoder_frozen(True)
    obj = instantiate(cfg.loss, decoder=decoder, _convert_="all").train()
    out = obj(make_x(), make_target())
    out["loss"].backward()
    assert torch.isfinite(out["loss"])
    assert all(p.grad is None for p in encoder.parameters())
    assert all(p.grad is not None for p in decoder.aggregator.parameters())
