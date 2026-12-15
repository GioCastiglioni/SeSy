"""SeaMo wrapper on tiny random weights (equivalence with the original code was checked outside the repo)."""

import logging

import pytest
import torch

from sesy.models.gfm.seamo import S1_BANDS, S2_BANDS, SeaMo


def tiny(bands=None, size=32, **kw):
    torch.manual_seed(0)
    bands = bands or {"optical": S2_BANDS, "sar": S1_BANDS}
    return SeaMo(bands, input_size=size, dim=32, depth=4, num_heads=4, output_layers=[0, 1, 2, 3], **kw).eval()


def frames(B=2, size=32, sensors=("optical", "sar")):
    g = torch.Generator().manual_seed(1)
    c = {"optical": 12, "sar": 2}
    return {"frames": {s: torch.randn(B, c[s], 1, size, size, generator=g) for s in sensors}}


@pytest.mark.parametrize("sensors", [("optical",), ("sar",), ("optical", "sar")])
def test_features_are_four_levels_on_the_patch_grid(sensors):
    out = tiny().features(frames(sensors=sensors))
    assert [tuple(o.shape) for o in out] == [(2, 32, 4, 4)] * 4


def test_joint_tokens_attend_across_sensors():
    m = tiny()
    x = frames()
    joint = m.features(x)[-1]
    alone = m.features({"frames": {"optical": x["frames"]["optical"]}})[-1]
    sar = m.features({"frames": {"sar": x["frames"]["sar"]}})[-1]
    assert not torch.allclose(joint, (alone + sar) / 2, atol=1e-4)


def test_other_input_sizes_interpolate_the_positions():
    assert tuple(tiny(size=32).features(frames(size=48))[0].shape) == (2, 32, 6, 6)


def test_positions_stay_fixed_when_the_gfm_is_trained():
    m = tiny()
    m.freeze(False)
    assert "pos_embed" not in dict(m.named_parameters()) and "pos_embed" in m.state_dict()


def test_band_order_is_checked():
    with pytest.raises(ValueError, match="bands"):
        tiny({"optical": list(reversed(S2_BANDS))})


def test_load_pretrained_skips_the_final_norm_and_absent_sensors(tmp_path, caplog):
    src = tiny()
    ckpt = dict(src.state_dict())
    ckpt["norm.weight"], ckpt["norm.bias"] = torch.ones(32), torch.zeros(32)
    path = tmp_path / "seamo.pth"
    torch.save(ckpt, path)
    dst = tiny({"optical": S2_BANDS})
    with caplog.at_level(logging.INFO):
        summary = dst.load_pretrained(str(path))
    assert not summary["missing"] and not summary["shape_mismatch"]
    assert "norm.weight" in caplog.text and "patch_embed.proj_dict.channel2.weight" in caplog.text
    x = frames(sensors=("optical",))
    assert torch.allclose(dst.features(x)[-1], src.features(x)[-1])
