"""Label-free pretraining (sesy.losses.ssl), the pretrained decoder it hands over, and LP-FT."""

import math

import pytest
import torch
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader

from sesy.data.collate import collate_sits
from sesy.data.views import SegViews
from sesy.engine.evaluator import Evaluator
from sesy.engine.optim import build_optimizer, build_scheduler
from sesy.engine.trainer import SegTrainer
from sesy.losses.objectives import CEObjective
from sesy.losses.ssl import (CMCMoCoObjective, CMCObjective, SeSyMoCoObjective, SeSySSLObjective, VADeRObjective,
                             drop_dates, gather, info_nce, matches)
from sesy.run import decoder_state, load_pretrained, recalibrate_bn
from tests.helpers import IGNORE, K, make_x, tiny_ltae
from tests.test_configs import cfg_for
from tests.test_engine import CPU, TinyComposites
from tests.test_series import make_series

SSL = dict(n_anchors=64, hidden_dim=16, out_dim=8)


def decoder_params(dec):
    return {n: p.detach().clone() for n, p in dec.named_parameters() if not n.startswith("encoder.")}


def test_gather_reads_what_interpolation_gives():
    torch.manual_seed(0)
    feats = torch.randn(2, 5, 8, 8)
    rc = torch.randint(0, 32, (2, 7, 2))
    up = F.interpolate(feats, size=(32, 32), mode="bilinear", align_corners=False)
    ref = torch.stack([up[b, :, rc[b, i, 0], rc[b, i, 1]] for b in range(2) for i in range(7)])
    assert torch.allclose(gather(feats, rc, (32, 32)), ref, atol=1e-5)


def test_info_nce_leaves_out_close_pixels_of_the_same_sample():
    q = F.normalize(torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]), dim=1)
    sample, rc = torch.tensor([0, 0, 1]), torch.tensor([[0, 0], [0, 1], [0, 0]])
    kept = info_nce(q, q, sample, rc, tau=0.1, radius=0.5).item()   # the twin pixel is a negative
    left = info_nce(q, q, sample, rc, tau=0.1, radius=4.0).item()   # the twin pixel is left out
    assert kept == pytest.approx(2 / 3 * math.log(2), abs=1e-3) and left < 1e-3


def test_flipped_composites_are_matched_to_their_source_pixels():
    views = SegViews(scale=(1.0, 1.0), ratio=(1.0, 1.0), hflip=1.0, vflip=0.0, noise_ratio=0.0)
    H = W = 32
    index = torch.arange(H * W).view(1, H, W).expand(2, H, W).contiguous()
    _, where = views(make_x(B=2), index)
    r, c = torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij")
    assert torch.equal(where, (r * W + (W - 1 - c)).expand(2, H, W))


@pytest.mark.parametrize("cls,n_terms", [(CMCObjective, 6), (SeSySSLObjective, 5), (VADeRObjective, 1)])
def test_ssl_objectives_train_the_decoder_without_labels(cls, n_terms):
    torch.manual_seed(0)
    views = SegViews() if cls in (SeSySSLObjective, VADeRObjective) else None
    obj = cls(tiny_ltae(), views=views, **SSL).train()
    x = make_series(B=2, T=7, n_valid=(7, 3))
    x["composites"] = make_x(B=2)
    out = obj(x)
    assert torch.isfinite(out["loss"]) and out["terms"].item() == n_terms
    out["loss"].backward()
    grads = {n: p.grad for n, p in obj.named_parameters() if p.requires_grad}
    assert all(g is not None for n, g in grads.items() if n.startswith(("proj.", "decoder.aggregator.")))
    assert all(grads[n] is None for n in grads if n.startswith("decoder.head.conv_seg."))
    assert not any(p.requires_grad for p in obj.decoder.encoder.parameters())


def test_drop_dates_keeps_a_fraction_of_each_samples_dates_for_every_sensor():
    torch.manual_seed(0)
    x = make_series(B=2, T=7, n_valid=(7, 3))
    out = drop_dates(x, 0.5)
    kept = [out["slot"][s] >= 0 for s in out["slot"]]
    assert all(torch.equal(k, kept[0]) for k in kept)
    assert kept[0].sum(1).tolist() == [4, 2]
    assert not (kept[0] & (x["slot"]["optical"] < 0)).any()
    assert drop_dates(make_series(B=1, T=7, n_valid=(1,)), 0.1)["slot"]["optical"].ge(0).sum() == 1


def test_matches_pair_pixels_of_the_same_scene_location():
    torch.manual_seed(0)
    H = W = 32
    index = torch.arange(H * W).view(1, H, W).expand(3, H, W).contiguous()
    views = SegViews(noise_ratio=0.0)
    _, w1 = views(make_x(B=3), index)
    _, w2 = views(make_x(B=3), index)
    rc1, rc2, keep = matches(w1, w2, 50)
    b = torch.arange(3)[:, None].expand(-1, 50)
    assert keep.any()
    assert torch.equal(w1[b, rc1[..., 0], rc1[..., 1]][keep], w2[b, rc2[..., 0], rc2[..., 1]][keep])
    apart = torch.zeros(1, H, W, dtype=torch.long), torch.ones(1, H, W, dtype=torch.long)
    assert not matches(*apart, 10)[2].any()


def test_vader_moves_the_keys_by_momentum_and_fills_the_queue():
    torch.manual_seed(0)
    obj = VADeRObjective(tiny_ltae(), views=SegViews(), queue_size=100, momentum=0.9, **SSL).train()
    names = {n for n, p in obj.named_parameters() if p.requires_grad}
    assert not any(n.startswith(("key.", "key_proj.")) for n in names)
    opt = torch.optim.SGD([p for p in obj.parameters() if p.requires_grad], lr=1.0)
    x = make_series(B=2, T=7, n_valid=(7, 5))
    online0 = obj.proj.out.weight.detach().clone()
    obj(x)["loss"].backward()
    opt.step()
    key1 = obj.key_proj.out.weight.detach().clone()
    filled = int(obj.queue_ptr)
    assert 0 < filled <= 64 and torch.allclose(key1, online0)
    obj(x)
    assert torch.allclose(obj.key_proj.out.weight, 0.9 * key1 + 0.1 * obj.proj.out.weight.detach())
    assert int(obj.queue_ptr) != filled
    queue = obj.queue.clone()
    with torch.no_grad():
        obj.eval()(x)
    assert torch.equal(obj.queue, queue)
    state = obj.state_dict()
    assert "queue" in state and any(k.startswith("key.aggregator.") for k in state)


def test_sesy_moco_contrasts_each_full_view_with_the_seasons_of_the_other_view():
    torch.manual_seed(0)
    obj = SeSyMoCoObjective(tiny_ltae(), views=SegViews(), keep_dates=1.0, queue_size=1000, **SSL).train()
    assert obj.season_queue.shape == (4, 1000, SSL["out_dim"])

    def online_seasons(*args, **kwargs):
        raise AssertionError("the seasons go through the momentum copy only")

    obj.decoder.decode_masked = online_seasons
    x = make_series(B=2, T=7, n_valid=(7, 3))
    out = obj(x)
    assert torch.isfinite(out["loss"]) and out["terms"].item() == 10
    out["loss"].backward()
    grads = {n: p.grad for n, p in obj.named_parameters() if p.requires_grad}
    assert all(g is not None for n, g in grads.items() if n.startswith(("proj.", "decoder.aggregator.")))
    assert not any(n.startswith(("key.", "key_proj.")) for n in grads)
    filled = int(obj.queue_ptr)
    assert 0 < filled <= 2 * SSL["n_anchors"] and filled % 2 == 0
    seasons = obj.season_queue_ptr.tolist()
    assert seasons[:3] == [filled] * 3 and 0 < seasons[3] < filled  # the second sample has no date in the last season


@pytest.mark.parametrize("full_weight", [0.0, 0.2, 0.5, 0.85])
def test_sesy_moco_weighs_the_full_views_term_by_full_weight(full_weight):
    torch.manual_seed(0)
    obj = SeSyMoCoObjective(tiny_ltae(), views=SegViews(), keep_dates=1.0, full_weight=full_weight, **SSL).train()
    queues = []

    def fake(q, k, keep, queue=None):
        queues.append(queue)
        return q.sum() * 0.0 + (1.0 if len(queues) == 1 else 0.0)

    obj.moco_term = fake
    out = obj(make_series(B=2, T=7, n_valid=(7, 3)))
    # only L(x', x'') is 1: L_full = 1/2; at 0.2 this is 1/5 [1/2 (1 + 0) + 0], the CoMM weights
    assert len(queues) == 10 and math.isclose(out["loss"].item(), full_weight / 2, rel_tol=1e-6)
    assert queues[0] is None and queues[1] is None
    assert all(torch.equal(q, obj.season_queue[i // 2]) for i, q in enumerate(queues[2:]))


def test_sesy_moco_with_full_weight_one_is_a_symmetric_vader_without_seasons():
    torch.manual_seed(0)
    obj = SeSyMoCoObjective(tiny_ltae(), views=SegViews(), keep_dates=1.0, full_weight=1.0, **SSL).train()

    def no_seasons(*args, **kwargs):
        raise AssertionError("full_weight 1 decodes no season")

    obj.key_seasons = no_seasons
    out = obj(make_series(B=2, T=7, n_valid=(7, 3)))
    assert torch.isfinite(out["loss"]) and out["terms"].item() == 2
    out["loss"].backward()
    assert obj.proj.out.weight.grad is not None
    assert int(obj.queue_ptr) > 0 and obj.season_queue_ptr.tolist() == [0, 0, 0, 0]
    with pytest.raises(ValueError):
        SeSyMoCoObjective(tiny_ltae(), views=SegViews(), full_weight=1.5, **SSL)


@pytest.mark.parametrize("views", [None, SegViews()])
def test_cmc_moco_contrasts_every_ordered_pair_of_seasons_with_momentum_keys(views):
    torch.manual_seed(0)
    obj = CMCMoCoObjective(tiny_ltae(), views=views, keep_dates=1.0, queue_size=500, momentum=0.9, **SSL).train()
    assert obj.queue.shape == (4, 500, SSL["out_dim"])
    x = make_series(B=2, T=7, n_valid=(7, 3))
    out = obj(x)
    assert torch.isfinite(out["loss"]) and out["terms"].item() == 12
    out["loss"].backward()
    grads = {n: p.grad for n, p in obj.named_parameters() if p.requires_grad}
    assert all(g is not None for n, g in grads.items() if n.startswith(("proj.", "decoder.aggregator.")))
    assert not any(n.startswith(("key.", "key_proj.")) for n in grads)
    n = SSL["n_anchors"] // 2
    assert obj.queue_ptr.tolist() == [2 * n, 2 * n, 2 * n, n]  # the second sample has no date in the last season
    key = obj.key_proj.out.weight.detach().clone()
    obj(x)
    assert torch.allclose(obj.key_proj.out.weight, 0.9 * key + 0.1 * obj.proj.out.weight.detach())


def test_cmc_moco_drops_dates_before_splitting_the_seasons():
    torch.manual_seed(0)
    obj = CMCMoCoObjective(tiny_ltae(), views=SegViews(), keep_dates=0.5, queue_size=500, **SSL).train()
    seen = []
    season_views = obj.season_views
    obj.season_views = lambda x: seen.append(x["slot"]["optical"].ge(0).sum(1).tolist()) or season_views(x)
    out = obj(make_series(B=2, T=7, n_valid=(7, 3)))
    assert seen == [[4, 2]] and torch.isfinite(out["loss"]) and 0 < out["terms"].item() <= 12


def test_sesy_ssl_needs_the_composites():
    with pytest.raises(KeyError, match="composites"):
        SeSySSLObjective(tiny_ltae(), views=None, **SSL)(make_series(B=2, T=7, n_valid=(7, 7)))


def test_pretrained_decoder_loads_without_gfm_and_classifier(tmp_path):
    torch.manual_seed(0)
    src = tiny_ltae()
    for p in src.parameters():
        p.data.add_(torch.randn_like(p))
    path = tmp_path / "pretrained.pth"
    torch.save({"decoder": decoder_state(src)}, path)
    assert not any(k.startswith(("encoder.", "head.conv_seg.")) for k in decoder_state(src))
    dst = tiny_ltae()
    cls0 = dst.head.conv_seg.weight.detach().clone()
    gfm0 = {k: v.clone() for k, v in dst.encoder.state_dict().items()}
    load_pretrained(dst, str(path))
    a, b = decoder_params(src), decoder_params(dst)
    assert all(torch.equal(a[n], b[n]) for n in a if not n.startswith("head.conv_seg."))
    assert torch.equal(dst.head.conv_seg.weight, cls0)
    assert all(torch.equal(v, gfm0[k]) for k, v in dst.encoder.state_dict().items())
    torch.save({"decoder": {**decoder_state(src), "stray.weight": torch.zeros(1)}}, path)
    with pytest.raises(RuntimeError, match="does not fit"):
        load_pretrained(tiny_ltae(), str(path))


def test_bn_recalibration_averages_full_series_batches():
    torch.manual_seed(0)
    dec = tiny_ltae()
    bns = [m for m in dec.modules() if isinstance(m, _BatchNorm)]
    assert bns
    loader = DataLoader(TinyComposites(6), batch_size=2, collate_fn=collate_sits)
    assert recalibrate_bn(dec, loader, CPU, None, n_batches=2) == 2
    assert all(int(m.num_batches_tracked) == 2 and m.momentum == 0.1 for m in bns)
    assert not dec.training


def lp_trainer(tmp_path, linear_probe, warmup, n_epochs=4):
    torch.manual_seed(0)
    obj = CEObjective(tiny_ltae(), IGNORE)
    opt = build_optimizer(lambda groups: torch.optim.AdamW(groups, lr=1e-3), obj, encoder_prefix="decoder.encoder.",
                          classifier_prefix="decoder.head.conv_seg.")
    sched = build_scheduler(None, opt, n_epochs, 3)
    loader = lambda n, seed: DataLoader(TinyComposites(n, seed=seed), batch_size=2, collate_fn=collate_sits)
    ev = Evaluator("segmentation", K, ignore_index=IGNORE, precision="fp32")
    return SegTrainer(obj, opt, sched, loader(6, 0), ev, loader(4, 1), None, n_epochs=n_epochs,
                      exp_dir=str(tmp_path), device=CPU, log_interval=1, precision="fp32",
                      linear_probe=linear_probe, unfreeze_warmup=warmup)


def test_linear_probing_trains_only_the_classifier(tmp_path):
    t = lp_trainer(tmp_path, linear_probe=1.0, warmup=0.25)
    before = decoder_params(t.decoder)
    bn0 = {k: v.clone() for k, v in t.decoder.state_dict().items() if "running" in k}
    t.fit()
    after = decoder_params(t.decoder)
    assert not torch.equal(before["head.conv_seg.weight"], after["head.conv_seg.weight"])
    assert all(torch.equal(before[n], after[n]) for n in before if not n.startswith("head.conv_seg."))
    assert all(torch.equal(v, t.decoder.state_dict()[k]) for k, v in bn0.items())


def test_lp_ft_unfreezes_the_decoder_with_a_warmup(tmp_path):
    t = lp_trainer(tmp_path, linear_probe=0.5, warmup=0.25)  # 12 steps: 6 linear, then 3 of warmup
    groups = [g for g in t.optimizer.param_groups if g["name"].startswith("head")]
    seen, step = [], t.optimizer.step

    def record(*a, **k):
        seen.append(groups[0]["lr"])
        return step(*a, **k)

    t.optimizer.step = record
    before = decoder_params(t.decoder)
    t.fit()
    assert seen == pytest.approx([0.0] * 6 + [1e-3 / 3, 2e-3 / 3] + [1e-3] * 4)
    after = decoder_params(t.decoder)
    assert any(not torch.equal(before[n], after[n]) for n in before if not n.startswith("head.conv_seg."))


def test_linear_probe_needs_a_classifier_group(tmp_path):
    obj = CEObjective(tiny_ltae(), IGNORE)
    opt = build_optimizer(lambda groups: torch.optim.AdamW(groups, lr=1e-3), obj, encoder_prefix="decoder.encoder.")
    loader = DataLoader(TinyComposites(4), batch_size=2, collate_fn=collate_sits)
    ev = Evaluator("segmentation", K, ignore_index=IGNORE, precision="fp32")
    with pytest.raises(ValueError, match="classifier"):
        SegTrainer(obj, opt, build_scheduler(None, opt, 2, 2), loader, ev, n_epochs=2, exp_dir=str(tmp_path),
                   device=CPU, precision="fp32", linear_probe=0.5)


@pytest.mark.parametrize("dataset", ["gb2_pastis_series", "mtlcc_series"])
@pytest.mark.parametrize("loss", ["ssl_cmc", "ssl_sesy", "ssl_vader", "ssl_sesymoco", "ssl_cmcmoco", "ssl_sesylam0",
                                  "ssl_sesylam05", "ssl_sesylam085", "ssl_sesylam1"])
def test_pretraining_configs_compose(dataset, loss):
    cfg = cfg_for(f"dataset={dataset}", "temporal=series", f"loss={loss}", "pretrain=true")
    assert cfg.loss.n_anchors == 1024
    if loss in ("ssl_vader", "ssl_sesymoco", "ssl_sesylam0", "ssl_sesylam05", "ssl_sesylam085", "ssl_sesylam1"):
        moco = (cfg.loss.tau, cfg.loss.queue_size, cfg.loss.keep_dates, cfg.loss.momentum)
        assert moco == (0.07, 65536, 0.5, 0.999)
    elif loss == "ssl_cmcmoco":
        assert (cfg.loss.tau, cfg.loss.queue_size, cfg.loss.keep_dates, cfg.loss.momentum) == (0.07, 65536, 0.5, 0.999)
    else:
        assert cfg.loss.tau == 0.1 and cfg.loss.exclude_radius == 4.0
    assert (cfg.loss.get("views") is not None) == (loss != "ssl_cmc")
    assert cfg.dataset.composites.cache_root.endswith("composites")


def test_fixed_step_budget_draws_permutations_without_restarting():
    from omegaconf import OmegaConf

    from sesy.run import make_loader
    cfg = OmegaConf.create({"batch_size": 2, "num_workers": 0, "seed": 0, "task": {"trainer": {"steps_per_epoch": 7}}})
    ds = TinyComposites(3)
    loader = make_loader(cfg, ds, train=True)
    order = list(loader.sampler)
    assert len(loader) == 7 and len(order) == 14
    assert all(sorted(order[i:i + 3]) == [0, 1, 2] for i in (0, 3, 6, 9))
    cfg.task.trainer.steps_per_epoch = None
    assert len(make_loader(cfg, ds, train=True)) == 1
