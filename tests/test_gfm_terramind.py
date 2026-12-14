"""TerraMind encoder on a tiny random-init model (the real checkpoint is never loaded here)."""

import os

import pytest
import torch
from omegaconf import OmegaConf

from sesy.models.gfm import terramind
from sesy.models.gfm.terramind import TerraMind

BANDS = {"optical": terramind.S2_BANDS, "sar": terramind.S1_BANDS}
CONFIGS = os.path.join(os.path.dirname(__file__), "..", "configs", "gfm")
TINY = dict(dim=32, depth=4, num_heads=2, output_layers=[0, 1, 2, 3])


def make(seed=0, bands=BANDS, **kw):
    torch.manual_seed(seed)
    args = dict(input_bands=bands, input_size=32, **TINY)
    args.update(kw)
    return TerraMind(**args).eval()


def make_x(B=2, H=32, T=1, sensors=("optical", "sar")):
    g = torch.Generator().manual_seed(1)
    return {"frames": {s: torch.randn(B, len(BANDS[s]), T, H, H, generator=g) for s in sensors}}


def test_features_shapes_and_dims():
    m = make()
    assert m.output_dims == [32] * 4 and m.width == 32 and m.neck_scales == [4, 2, 1, 0.5] and not m.native_temporal
    with torch.no_grad():
        f = m(make_x(), out="features")
        f48 = m(make_x(H=48), out="features")
    assert len(f) == 4 and all(t.shape == (2, 32, 2, 2) for t in f)
    assert all(t.shape == (2, 32, 3, 3) for t in f48)


def test_pooled_is_mean_of_final_normalised_tokens():
    m = make()
    x = make_x()
    with torch.no_grad():
        z = m(x, out="pooled")
        last = m(x, out="features")[-1]
    assert z.shape == (1, 2, 32)
    assert torch.allclose(z[0], last.flatten(2).mean(-1), atol=1e-6)


def test_single_sensor_encodes_that_modality_alone():
    m = make()
    with torch.no_grad():
        both = m(make_x(), out="pooled")
        opt = m(make_x(sensors=("optical",)), out="pooled")
        sar = m(make_x(sensors=("sar",)), out="pooled")
    assert opt.shape == sar.shape == both.shape == (1, 2, 32)
    assert not torch.allclose(opt, sar) and not torch.allclose(opt, both)
    m_opt = make(bands={"optical": terramind.S2_BANDS})
    assert set(m_opt.encoder_embeddings) == {"untok_sen2l2a@224"}


def test_single_date_contract_and_band_order():
    m = make()
    with pytest.raises(ValueError, match="one date at a time"):
        m(make_x(T=2), out="features")
    with pytest.raises(ValueError, match="bands"):
        make(bands={"optical": terramind.S2_BANDS[:9] + ["B10"] + terramind.S2_BANDS[10:]})
    with pytest.raises(ValueError, match="end at the last block"):
        make(output_layers=[0, 1, 2])


def test_load_pretrained_keeps_encoder_keys_and_reports_skipped(tmp_path, caplog):
    src = make(seed=3)
    state = {k: v.clone() for k, v in src.state_dict().items()}
    state["decoder.0.norm1.weight"] = torch.zeros(32)
    state["encoder_embeddings.untok_dem@224.proj.weight"] = torch.zeros(32, 256)
    path = tmp_path / "tm.pt"
    torch.save(state, path)
    dst = make(seed=4, weights=str(path))
    assert dst.weights_loaded
    for k, v in src.state_dict().items():
        assert torch.equal(dst.state_dict()[k], v), k
    x = make_x()
    with torch.no_grad():
        assert torch.allclose(src(x, out="pooled"), dst(x, out="pooled"))
    summary = dst.load_pretrained(str(path))
    assert summary["missing"] == [] and summary["shape_mismatch"] == []


def test_config_instantiates_with_expected_layout():
    cfg = OmegaConf.load(os.path.join(CONFIGS, "terramind.yaml"))
    assert list(cfg.input_bands.optical) == terramind.S2_BANDS and list(cfg.input_bands.sar) == ["VV", "VH"]
    assert cfg.input_size == 224 and list(cfg.output_layers) == [3, 5, 7, 11] and list(cfg.neck_scales) == [4, 2, 1, 0.5]
    assert cfg._get_node("weights")._value().endswith("terramind_base/TerraMind_v1_base.pt")
    assert cfg._target_ == "sesy.models.gfm.terramind.TerraMind"


def test_explicit_softmax_matches_sdpa(monkeypatch):
    m = make()
    x = make_x()
    with torch.no_grad():
        a = m(x, out="features")
        monkeypatch.setattr(terramind.Attention, "explicit_softmax", True)
        b = m(x, out="features")
    assert all(torch.allclose(u, v, atol=1e-5) for u, v in zip(a, b))
