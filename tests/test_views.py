import torch

from sesy.data.views import SegViews


def blocks(B=2, H=32, seed=0):
    """Frames constant on 8x8 blocks with the block's label as value; the target is that label."""
    g = torch.Generator().manual_seed(seed)
    lab = torch.randint(0, 5, (B, H // 8, H // 8), generator=g)
    t = lab.repeat_interleave(8, 1).repeat_interleave(8, 2)
    f = t[:, None, None].float().expand(B, 2, 4, H, H).clone()
    return {"frames": {"optical": f, "sar": f[:, :1].clone()}, "slot": {}}, t


def test_full_box_flips_are_exact():
    x, t = blocks()
    v = SegViews(scale=(1.0, 1.0), ratio=(1.0, 1.0), hflip=1.0, vflip=0.0, noise_ratio=0.0)
    xv, tv = v(x, t)
    assert torch.equal(tv, t.flip(-1))
    assert torch.allclose(xv["frames"]["optical"], x["frames"]["optical"].flip(-1))
    v = SegViews(scale=(1.0, 1.0), ratio=(1.0, 1.0), hflip=0.0, vflip=1.0, noise_ratio=0.0)
    xv, tv = v(x, t)
    assert torch.equal(tv, t.flip(-2)) and torch.allclose(xv["frames"]["sar"], x["frames"]["sar"].flip(-2))


def test_crops_keep_image_and_target_aligned():
    torch.manual_seed(0)
    x, t = blocks(B=8, H=64)
    xv, tv = SegViews(noise_ratio=0.0)(x, t)
    img = xv["frames"]["optical"][:, 0, 0]
    inside = (img - img.round()).abs() < 1e-4  # pixels whose bilinear sample is inside one block
    assert inside.float().mean() > 0.5
    assert torch.equal(img.round().long()[inside], tv[inside])
    for s in ("optical", "sar"):  # one geometry for every season and sensor
        f = xv["frames"][s]
        assert torch.allclose(f, f[:, :1, :1].expand_as(f))


def test_noise_stays_in_range_and_empty_seasons_stay_zero():
    torch.manual_seed(0)
    f = torch.rand(2, 3, 4, 16, 16)
    f[:, :, 1] = 0
    x = {"frames": {"optical": f}, "slot": {}}
    xv, _ = SegViews(scale=(1.0, 1.0), ratio=(1.0, 1.0), hflip=0.0, vflip=0.0, noise_ratio=0.5)(
        x, torch.zeros(2, 16, 16, dtype=torch.long))
    out = xv["frames"]["optical"]
    assert not torch.allclose(out, f)
    lo, hi = f.amin((-2, -1), keepdim=True), f.amax((-2, -1), keepdim=True)
    assert (out >= lo - 1e-6).all() and (out <= hi + 1e-6).all()
    assert out[:, :, 1].abs().sum() == 0
