import pytest
import torch

from sesy.models.gfm.dofa import DOFA, S2_WAVELENGTHS

TINY = dict(input_size=32, embed_dim=32, depth=4, num_heads=2, wv_planes=16, output_layers=[1, 3])
BANDS = {"optical": ["B2", "B3", "B4", "B8"], "sar": ["VV", "VH"]}


def make(bands=BANDS, **kw):
    torch.manual_seed(0)
    return DOFA(bands, **{**TINY, **kw}).eval()


def make_x(model, B=2, T=1, H=32):
    return {"frames": {s: torch.randn(B, len(b), T, H, H) for s, b in model.input_bands.items()}}


def test_shapes():
    m = make()
    x = make_x(m)
    with torch.no_grad():
        feats = m(x, out="features")
        pooled = m(x, out="pooled")
    assert len(feats) == len(m.output_dims) == 2 and m.neck_scales == [4, 2, 1, 0.5]
    assert all(f.shape == (2, 32, 2, 2) for f in feats)
    assert pooled.shape == (1, 2, m.width) and m.width == 32


def test_requires_single_date_and_size():
    m = make()
    with pytest.raises(ValueError, match="one date"):
        m(make_x(m, T=2))
    with pytest.raises(ValueError, match="32 px"):
        m(make_x(m, H=48))


def test_wavelengths_follow_channel_order():
    m = make()
    assert m.wavelengths["optical"] == [S2_WAVELENGTHS[b] for b in BANDS["optical"]]
    assert m.wavelengths["sar"] == [3.75, 3.75]
    with pytest.raises(ValueError, match="no wavelength"):
        make({"optical": ["B2", "XX"]})


def test_band_order_matters_and_sensor_subset():
    m = make({"optical": ["B2", "B8"]})
    x = make_x(m)
    r = {"frames": {"optical": x["frames"]["optical"].flip(1)}}
    sw = make({"optical": ["B8", "B2"]})
    sw.load_state_dict(m.state_dict())
    with torch.no_grad():
        assert torch.allclose(m.features(x)[-1], sw.features(r)[-1], atol=1e-5)
    s2_only = {"frames": {"optical": torch.randn(2, 4, 1, 32, 32)}}
    with torch.no_grad():
        assert make().features(s2_only)[0].shape == (2, 32, 2, 2)


def test_last_level_is_normalised():
    m = make(output_layers=[0, 3])
    with torch.no_grad():
        feats = m.features(make_x(m))
    f = feats[1].permute(0, 2, 3, 1).reshape(-1, 32)
    assert torch.allclose(f.mean(-1), torch.zeros(f.shape[0]), atol=1e-4)


def test_pos_embed_resize_on_load(tmp_path):
    src = make(input_size=64)
    src.pos_embed.data = torch.randn_like(src.pos_embed)
    path = tmp_path / "w.pth"
    torch.save(src.state_dict(), path)
    dst = make(input_size=32, weights=str(path))
    assert dst.weights_loaded and dst.pos_embed.shape == (1, 5, 32)
    assert torch.equal(dst.pos_embed[:, :1], src.pos_embed[:, :1])
    assert dst.pos_embed[:, 1:].abs().sum() > 0


def test_load_roundtrip(tmp_path):
    src = make()
    sd = src.state_dict()
    sd["mask_token"] = torch.zeros(1, 1, 32)
    del sd["fc_norm.weight"], sd["fc_norm.bias"]
    path = tmp_path / "w.pth"
    torch.save(sd, path)
    dst = make(weights=str(path))
    x = make_x(src)
    with torch.no_grad():
        assert all(torch.allclose(a, b, atol=1e-6) for a, b in zip(src.features(x), dst.features(x)))
    with pytest.raises(FileNotFoundError):
        make(weights=str(tmp_path / "missing.pth"))
