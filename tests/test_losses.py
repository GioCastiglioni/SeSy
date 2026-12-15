import copy

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from sesy.data.views import SegViews
from sesy.losses.bcl import BCLProj, balanced_supcon, sample_pixels
from sesy.losses.objectives import CEObjective, PLBCLObjective, SeSyObjective, frozen_bn_stats
from sesy.models.sesy import season_masks
from tests.helpers import IGNORE, K, make_target, make_x, tiny_ltae, tiny_vit


def plbcl_reference(anchors, a_lab, pool, p_lab, num_classes, tau):
    """BCLSegmentationLoss.forward of the PL-BCL repository after sampling (plbcl_gam/utils/losses.py)."""
    anchors, pool = F.normalize(anchors, dim=1), F.normalize(pool, dim=1)
    sim = anchors @ pool.T / tau
    shifted = sim - sim.max(dim=1, keepdim=True)[0].detach()
    exp_sim = torch.exp(shifted)
    one_hot = F.one_hot(p_lab, num_classes=num_classes).float()
    avg = (exp_sim @ one_hot) / one_hot.sum(0).clamp(min=1.0).view(1, -1)
    log_prob = shifted - torch.log(avg.sum(1, keepdim=True) + 1e-7)
    pos = (a_lab[:, None] == p_lab[None, :]).float()
    return (-(log_prob * pos).sum(1) / pos.sum(1).clamp(min=1.0)).mean()


@pytest.mark.parametrize("tau", [0.1, 1.0])
def test_balanced_supcon_matches_plbcl(tau):
    g = torch.Generator().manual_seed(0)
    a = F.normalize(torch.randn(50, 16, generator=g), dim=1)
    p = F.normalize(torch.randn(80, 16, generator=g), dim=1)
    al = torch.randint(0, 5, (50,), generator=g)
    pl = torch.cat([torch.randint(0, 5, (75,), generator=g), torch.arange(5)])  # every class has a member
    ours = balanced_supcon(a, al, p, pl, 7, tau)
    assert torch.allclose(ours, plbcl_reference(a, al, p, pl, 7, tau), atol=1e-5)


def test_prototype_only_pool_is_a_cosine_classifier():
    g = torch.Generator().manual_seed(1)
    a = F.normalize(torch.randn(30, 8, generator=g), dim=1)
    protos = F.normalize(torch.randn(4, 8, generator=g), dim=1)
    al = torch.randint(0, 4, (30,), generator=g)
    ce = F.cross_entropy(a @ protos.T / 0.1, al)
    assert torch.allclose(balanced_supcon(a, al, protos, torch.arange(4), 4, 0.1), ce, atol=1e-5)


def test_balanced_supcon_is_stable_at_low_temperature():
    a = F.normalize(torch.randn(10, 4), dim=1)
    loss = balanced_supcon(a, torch.zeros(10, dtype=torch.long), a.clone(), torch.zeros(10, dtype=torch.long), 2, 1e-4)
    assert torch.isfinite(loss)


def test_sample_pixels_skips_ignored_and_reads_the_right_labels():
    z = torch.randn(2, 3, 8, 8)
    t = torch.randint(0, 4, (2, 8, 8))
    t[0] = IGNORE
    f, lab = sample_pixels(z, t, 50, IGNORE, K)
    assert f.shape == (50, 3) and (lab != IGNORE).all()
    flat = z.permute(0, 2, 3, 1).reshape(-1, 3)
    rows = [(flat == v).all(1).nonzero().item() for v in f]
    assert len(set(rows)) == 50 and all(t.reshape(-1)[r] == lab[i] for i, r in enumerate(rows))
    assert sample_pixels(z, t, 10_000, IGNORE, K)[0].shape[0] == int((t != IGNORE).sum())


def test_bcl_head_normalises():
    z = BCLProj(16, 32, 8)(torch.randn(2, 16, 5, 5))
    assert torch.allclose(z.norm(dim=1), torch.ones(2, 5, 5), atol=1e-5)


def test_frozen_bn_stats_keeps_running_statistics():
    bn = nn.BatchNorm2d(3).train()
    x = torch.randn(4, 3, 5, 5) * 3 + 2
    with frozen_bn_stats(bn):
        y = bn(x)
    assert torch.equal(bn.running_mean, torch.zeros(3)) and torch.equal(bn.running_var, torch.ones(3))
    assert torch.allclose(y.mean((0, 2, 3)), torch.zeros(3), atol=1e-5)  # still batch statistics
    assert bn.momentum == 0.1
    bn(x)
    assert not torch.equal(bn.running_mean, torch.zeros(3))


def objective(kind, decoder):
    views = SegViews()
    common = dict(ignore_index=IGNORE, num_classes=K, views=views, hidden_dim=32, out_dim=8, n_anchors=64,
                  n_context=128)
    if kind == "ce":
        return CEObjective(decoder, IGNORE)
    return (PLBCLObjective if kind == "plbcl" else SeSyObjective)(decoder, **common)


@pytest.mark.parametrize("pipeline,kind", [("ltae", "ce"), ("ltae", "plbcl"), ("ltae", "sesy"), ("vit", "ce"),
                                           ("vit", "plbcl"), ("vit", "sesy")])
def test_objectives_train_every_parameter(pipeline, kind):
    dec = tiny_vit() if pipeline == "vit" else tiny_ltae()
    obj = objective(kind, dec).train()
    out = obj(make_x(), make_target())
    out["loss"].backward()
    assert torch.isfinite(out["loss"]) and set(out) >= {"loss", "ce"}
    assert (kind == "ce") == ("bcl" not in out)
    missing = [n for n, p in obj.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing
    if kind != "ce":
        assert IGNORE not in obj.proto_labels.tolist() and obj.prototypes().shape == (K - 1, 8)


def test_sesy_masked_pass_leaves_the_running_statistics_to_the_full_views():
    torch.manual_seed(0)
    dec = tiny_vit()
    obj = objective("sesy", dec).train()
    bn = next(m for m in dec.modules() if isinstance(m, nn.BatchNorm2d))
    calls = []
    bn.register_forward_pre_hook(lambda m, a: calls.append((m.momentum, a[0].shape[0])))
    obj(make_x(B=2), make_target(B=2))
    assert calls == [(0.1, 2), (0.0, 8), (0.0, 2)]  # x0, then x1 through the 4 season masks and the full mask


def test_sesy_anchors_come_from_the_segmented_view_split_across_the_five_masks():
    torch.manual_seed(0)
    obj = SeSyObjective(tiny_vit(), ignore_index=IGNORE, num_classes=K, views=SegViews(), hidden_dim=32,
                        out_dim=8, n_anchors=1024, n_context=64).train()
    x, target = make_x(B=2), make_target(B=2)
    seen, embedded = [], []
    bcl, embed = obj.bcl, obj.embed
    obj.bcl = lambda a, al, c, cl: seen.append((a.shape[0], c.shape[0])) or bcl(a, al, c, cl)
    obj.embed = lambda f, size: embedded.append(f.shape[0]) or embed(f, size)
    out = obj(x, target)
    assert seen == [(205, 64)] * 4 + [(204, 64)] and torch.isfinite(out["loss"])
    assert embedded == [2, 10]  # x0 (anchors), then x1 through the 5 masks (context)


def test_ltae_full_mask_matches_the_unmasked_decoder():
    dec = tiny_ltae().eval()
    x = make_x()
    with torch.no_grad():
        a = dec.decode_features(x)
        b = dec.decode_features(x, masks=torch.ones(1, 4, dtype=torch.bool))
    assert torch.allclose(a, b, atol=1e-5)


def test_ltae_season_mask_ignores_the_other_seasons():
    dec = tiny_ltae().eval()
    x, y = make_x(), make_x(seed=5)
    for s in x["frames"]:  # same summer (slot 0), different other seasons
        y["frames"][s][:, :, 0] = x["frames"][s][:, :, 0]
    m = torch.cat([season_masks(["S"]), season_masks(["A"])])
    with torch.no_grad():
        a, b = dec.decode_features(x, masks=m, bn_groups=[1, 1]), dec.decode_features(y, masks=m, bn_groups=[1, 1])
        assert torch.allclose(a[:2], b[:2], atol=1e-5) and not torch.allclose(a[2:], b[2:], atol=1e-3)
        assert not torch.allclose(dec.decode_features(x), dec.decode_features(y), atol=1e-3)


def test_ltae_sesy_masked_passes_leave_the_running_statistics_to_x0():
    torch.manual_seed(0)
    dec = tiny_ltae()
    ref = copy.deepcopy(dec).train()
    obj = objective("sesy", dec).train()
    x, target = make_x(), make_target()
    torch.manual_seed(1)
    obj(x, target)
    torch.manual_seed(1)
    ref.decode_features(x)
    bns = lambda m: [b for b in m.modules() if isinstance(b, nn.modules.batchnorm._BatchNorm)]
    assert bns(dec) and all(torch.allclose(a.running_mean, b.running_mean) and torch.allclose(a.running_var, b.running_var)
                            for a, b in zip(bns(dec), bns(ref)))
