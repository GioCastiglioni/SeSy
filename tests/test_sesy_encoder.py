import torch

from sesy.models.sesy import SeSyEncoder, season_masks
from tests.helpers import BANDS, make_x, tiny_gfm

D = 32


def encoder(size=32):
    torch.manual_seed(1)
    return SeSyEncoder(tiny_gfm(size), BANDS, size, {"preset": "vit_t", "width": D, "depth": 4, "heads": 2}).eval()


def test_shapes_and_pyramid_metadata():
    enc = encoder()
    feats = enc(make_x(B=3))
    g = 32 // 16
    assert [tuple(f.shape) for f in feats] == [(3, 4 * D, g, g)] * 4
    assert enc.output_dims == [4 * D] * 4 and enc.neck_scales == [4.0, 2.0, 1.0, 0.5]
    assert enc.pyramid_layers == [0, 1, 2, 3]
    out = enc(make_x(B=3), masks=season_masks())
    assert all(f.shape[0] == 4 * 3 for f in out)


def test_gfm_is_frozen_and_outside_the_state_dict():
    enc = encoder()
    assert not any(k.startswith("_gfm") or "encoder_embeddings" in k for k in enc.state_dict())
    n_gfm = sum(p.numel() for p in enc.gfm.parameters())
    assert n_gfm > 0 and all(not p.requires_grad for p in enc.gfm.parameters())
    enc.double()
    assert next(enc.gfm.parameters()).dtype == torch.float64


def test_season_mask_sees_only_its_season():
    enc = encoder()
    x = make_x(B=2)
    y = make_x(B=2, seed=5)
    for s in BANDS:  # same summer (slot 0), different other seasons
        y["frames"][s][:, :, 0] = x["frames"][s][:, :, 0]
    m = season_masks(["S"])
    a, b = enc(x, masks=m), enc(y, masks=m)
    for fa, fb in zip(a, b):
        assert torch.allclose(fa, fb, atol=1e-5)
        assert fa[:, D:].abs().sum() == 0  # channels of A, W, P are zero
        assert fa[:, :D].abs().sum() > 0
    full_a, full_b = enc(x), enc(y)
    assert not torch.allclose(full_a[-1][:, :D], full_b[-1][:, :D])  # the full mask mixes the seasons


def test_batched_masks_match_separate_calls():
    enc = encoder()
    x = make_x(B=2)
    both = enc(x, masks=torch.cat([season_masks(), torch.ones(1, 4, dtype=torch.bool)]))
    for k in range(4):
        alone = enc(x, masks=season_masks()[k:k + 1])
        for fb, fa in zip(both, alone):
            assert torch.allclose(fb[2 * k:2 * k + 2], fa, atol=1e-5)
    full = enc(x)
    for fb, fa in zip(both, full):
        assert torch.allclose(fb[8:], fa, atol=1e-5)


def test_empty_season_is_masked_and_ignored():
    enc = encoder()
    slots = {s: torch.tensor([[0, 1, 2, 3], [0, -1, 2, 3]]) for s in BANDS}
    x = make_x(B=2, slots=slots)
    y = make_x(B=2, slots=slots)
    for s in BANDS:
        y["frames"][s][1, :, 1] = 7.0  # content of the empty season of sample 1
    a, b = enc(x), enc(y)
    for fa, fb in zip(a, b):
        assert torch.allclose(fa, fb, atol=1e-5)
        assert fa[1, D:2 * D].abs().sum() == 0 and fa[0, D:2 * D].abs().sum() > 0


def test_one_sensor_missing_in_a_season_still_encodes_it():
    enc = encoder()
    slots = {"optical": torch.tensor([[0, 1, 2, 3]]), "sar": torch.tensor([[0, -1, 2, 3]])}
    feats = enc(make_x(B=1, slots=slots))
    assert feats[-1][0, D:2 * D].abs().sum() > 0


def test_vit_n_preset():
    enc = SeSyEncoder(tiny_gfm(32), BANDS, 32, {"preset": "vit_n"}).eval()
    assert (enc.fusion.width, enc.fusion.depth) == (128, 4) and enc.pyramid_layers == [0, 1, 2, 3]
    assert [tuple(f.shape) for f in enc(make_x(B=2))] == [(2, 4 * 128, 2, 2)] * 4
