"""CROMA (joint and unimodal) on a tiny random-init model (the real checkpoint is never loaded here)."""

import os

import pytest
import torch
from omegaconf import OmegaConf

from sesy.models.gfm import croma
from sesy.models.gfm.croma import CROMA

BANDS = {"optical": ["B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B11", "B12"], "sar": ["VV", "VH"]}
CONFIGS = os.path.join(os.path.dirname(__file__), "..", "configs", "gfm")


@pytest.fixture(autouse=True)
def tiny_size(monkeypatch):
    monkeypatch.setitem(croma.SIZES, "tiny", (32, 8))


def make(seed=0, **kw):
    torch.manual_seed(seed)
    args = dict(input_bands=BANDS, input_size=32, size="tiny", output_layers=[0, 1, 2, 3])
    args.update(kw)
    return CROMA(**args).eval()


def make_x(B=2, H=32, T=1, sensors=("optical", "sar")):
    g = torch.Generator().manual_seed(1)
    return {"frames": {s: torch.randn(B, len(BANDS[s]), T, H, H, generator=g) for s in sensors}}


def test_features_shapes_and_dims():
    m = make()
    assert m.output_dims == [32] * 4 and m.width == 32 and m.neck_scales == [4, 2, 1, 0.5] and not m.native_temporal
    with torch.no_grad():
        f = m(make_x(), out="features")
    assert len(f) == 4 and all(t.shape == (2, 32, 4, 4) for t in f)
    with torch.no_grad():
        f = m(make_x(H=40), out="features")
    assert all(t.shape == (2, 32, 5, 5) for t in f)


def test_pooled_is_mean_of_final_normalised_tokens():
    m = make()
    x = make_x()
    with torch.no_grad():
        z = m(x, out="pooled")
        last = m(x, out="features")[-1]
    assert z.shape == (1, 2, 32)
    torch.testing.assert_close(z[0], last.flatten(2).mean(-1), atol=1e-5, rtol=1e-5)


def test_single_date_contract_and_missing_sensor():
    m = make()
    with pytest.raises(ValueError, match="one date at a time"):
        m(make_x(T=2))
    for s in ("optical", "sar"):
        with pytest.raises(ValueError, match="needs optical and sar"):
            m(make_x(sensors=tuple({"optical", "sar"} - {s})))
    with pytest.raises(ValueError, match="multiple of 8"):
        m(make_x(H=36))


def test_option_validation():
    with pytest.raises(ValueError, match="output_layers"):
        make(output_layers=[0, 4])
    with pytest.raises(ValueError, match="12 S2 bands"):
        make(input_bands={"optical": BANDS["optical"][:4], "sar": BANDS["sar"]})
    with pytest.raises(ValueError, match="size"):
        make(size="huge")


def test_load_pretrained_checkpoint_layout(tmp_path):
    src = make(seed=1)
    ckpt = {"s1_encoder": {}, "s2_encoder": {}, "joint_encoder": {}, "s1_GAP_FFN": {"0.weight": torch.zeros(2)}}
    for k, v in src.state_dict().items():
        prefix, rest = k.split(".", 1)
        ckpt["joint_encoder" if prefix == "cross_encoder" else prefix][rest] = v
    path = tmp_path / "croma.pt"
    torch.save(ckpt, path)
    dst = make(seed=2, weights=str(path))
    assert dst.weights_loaded
    x = make_x()
    with torch.no_grad():
        for a, b in zip(src(x), dst(x)):
            torch.testing.assert_close(a, b)
    assert dst.load_pretrained(str(path))["missing"] == []


def test_missing_weights_file():
    with pytest.raises(FileNotFoundError):
        make(weights="/nonexistent/CROMA_base.pt")


def test_base_config_and_layers():
    cfg = OmegaConf.load(os.path.join(CONFIGS, "croma.yaml"))
    assert cfg._target_ == "sesy.models.gfm.croma.CROMA" and cfg.size == "base" and cfg.input_size == 120
    assert list(cfg.input_bands.optical) == BANDS["optical"] and list(cfg.input_bands.sar) == ["VV", "VH"]
    assert cfg.output_layers is None and list(cfg.neck_scales) == [4, 2, 1, 0.5]
    assert croma.relative_layers(6) == [1, 2, 3, 5] and croma.relative_layers(12) == [3, 5, 7, 11]
    assert croma.SIZES["base"] == (768, 12) and not os.path.exists(os.path.join(CONFIGS, "croma_large.yaml"))


@pytest.mark.parametrize("sensor", ["optical", "sar"])
def test_unimodal_uses_one_vit(sensor, tmp_path):
    joint = make(seed=1)
    path = tmp_path / "croma.pt"
    ckpt = {"s1_encoder": {}, "s2_encoder": {}, "joint_encoder": {}}
    for k, v in joint.state_dict().items():
        prefix, rest = k.split(".", 1)
        ckpt["joint_encoder" if prefix == "cross_encoder" else prefix][rest] = v
    torch.save(ckpt, path)
    layers = [1, 3, 5, 7] if sensor == "optical" else [0, 1, 2, 3]  # the optical ViT is twice as deep
    m = make(seed=2, input_bands={sensor: BANDS[sensor]}, output_layers=layers, weights=str(path))
    vit = "s2_encoder" if sensor == "optical" else "s1_encoder"
    assert m.mode == sensor and [n for n, _ in m.named_children()] == [vit]
    summary = m.load_pretrained(str(path))
    assert summary["missing"] == [] and summary["unexpected"] == []
    x = make_x(sensors=(sensor,))
    with torch.no_grad():
        f = m(x)
        tokens = getattr(joint, vit)(x["frames"][sensor][:, :, 0], m._attn_bias(4, torch.device("cpu"), torch.float32))
    assert len(f) == 4 and all(t.shape == (2, 32, 4, 4) for t in f)
    torch.testing.assert_close(f[-1].flatten(2).transpose(1, 2), tokens)
    with pytest.raises(ValueError, match=f"needs {sensor}"):
        m(make_x(sensors=tuple({"optical", "sar"} - {sensor})))


def test_unimodal_band_validation():
    with pytest.raises(ValueError, match="below 4"):
        make(input_bands={"sar": BANDS["sar"]}, output_layers=[0, 1, 2, 7])
    with pytest.raises(ValueError, match="VV, VH"):
        make(input_bands={"sar": ["VH", "VV"]})
    with pytest.raises(ValueError, match="optical and/or sar"):
        make(input_bands={"optical": BANDS["optical"], "dem": ["DEM"]})
