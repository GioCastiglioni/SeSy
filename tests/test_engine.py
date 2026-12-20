import os

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from sesy.data.collate import collate_sits
from sesy.data.views import SegViews
from sesy.engine import checkpoint as ckpt
from sesy.engine.evaluator import (Evaluator, average_precision, classification_metrics, confusion_matrix,
                                   multilabel_metrics, roc_auc, segmentation_metrics)
from sesy.engine.optim import (PlateauScheduler, build_optimizer, build_scheduler, constant_lr, cosine_with_warmup,
                               multistep_with_warmup, param_groups)
from sesy.engine.trainer import SegTrainer
from sesy.losses.objectives import CEObjective, SeSyObjective
from tests.helpers import BANDS, IGNORE, K, make_target, tiny_ltae, tiny_vit

CPU = torch.device("cpu")


class TinyComposites(Dataset):
    """Samples in the collate format: four season composites per sensor, a segmentation target."""

    def __init__(self, n=6, size=32, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.img = {s: torch.randn(n, len(b), 4, size, size, generator=g) for s, b in BANDS.items()}
        self.target = make_target(n, size, seed)

    def __len__(self):
        return len(self.target)

    def __getitem__(self, i):
        meta = {"epoch_days": torch.tensor([17730, 17820, 17910, 18000]), "doy": torch.tensor([0.55, 0.8, 0.05, 0.3]),
                "slot": torch.arange(4)}
        return {"image": {s: v[i] for s, v in self.img.items()}, "target": self.target[i],
                "metadata": {"lat_deg": torch.tensor(45.0), "lon_deg": torch.tensor(5.0),
                             **{s: dict(meta) for s in BANDS}}}


def build_trainer(tmp_path, pipeline="vit", loss="ce", finetune=False, n_epochs=2, resume=False, **kw):
    torch.manual_seed(0)
    dec = tiny_vit(finetune=finetune) if pipeline == "vit" else tiny_ltae(finetune=finetune)
    if loss == "ce":
        obj = CEObjective(dec, IGNORE)
    else:
        obj = SeSyObjective(dec, IGNORE, K, SegViews(), hidden_dim=16, out_dim=8, n_anchors=32, n_context=64)
    opt = build_optimizer(lambda groups: torch.optim.AdamW(groups, lr=1e-3), obj, encoder_prefix="decoder.encoder.")
    sched = build_scheduler(None, opt, n_epochs, 3)
    loader = lambda n, seed: DataLoader(TinyComposites(n, seed=seed), batch_size=2, collate_fn=collate_sits)
    ev = Evaluator("segmentation", K, ignore_index=IGNORE, precision="fp32")
    return SegTrainer(obj, opt, sched, loader(6, 0), ev, loader(4, 1), loader(3, 2), n_epochs=n_epochs,
                      exp_dir=str(tmp_path), device=CPU, log_interval=1, precision="fp32", resume=resume, **kw)


def test_frozen_gfm_probe_fits_and_checkpoints_only_the_trained_part(tmp_path):
    t = build_trainer(tmp_path, pipeline="ltae")
    gfm0 = {k: v.clone() for k, v in t.decoder.encoder.state_dict().items()}
    out = t.fit()
    assert all(torch.equal(v, gfm0[k]) for k, v in t.decoder.encoder.state_dict().items())
    assert out["test"]["n_samples"] == 3 and out["best"]["metric"] == "mIoU" and "loss" in out["test"]
    assert os.path.exists(tmp_path / "test_metrics.json")
    keys = torch.load(tmp_path / "best.pth", weights_only=False)["model"].keys()
    assert not any(k.startswith("decoder.encoder.") for k in keys) and any(k.startswith("decoder.aggregator") for k in keys)


def test_sesy_trains_the_fusion_and_never_stores_the_gfm(tmp_path):
    t = build_trainer(tmp_path, loss="sesy")
    fusion0 = t.decoder.encoder.fusion.blocks[0].attn.qkv.weight.clone()
    gfm0 = [p.clone() for p in t.decoder.encoder.gfm.parameters()]
    t.fit()
    assert not torch.equal(fusion0, t.decoder.encoder.fusion.blocks[0].attn.qkv.weight)
    assert all(torch.equal(a, b) for a, b in zip(gfm0, t.decoder.encoder.gfm.parameters()))
    keys = torch.load(tmp_path / "best.pth", weights_only=False)["model"].keys()
    assert any(k.startswith("decoder.encoder.fusion.") for k in keys) and any(k.startswith("views_mlp.") for k in keys)
    assert not any("encoder_embeddings" in k for k in keys)


def test_resume_continues_the_run(tmp_path):
    t = build_trainer(tmp_path, pipeline="ltae", n_epochs=2, time_budget_hours=1e-9)
    assert t.fit()["stopped_early"]
    t2 = build_trainer(tmp_path, pipeline="ltae", n_epochs=2, resume=True)
    assert t2.maybe_resume() and t2.start_epoch == 1 and t2.global_step == 3 and t2.best == t.best


def test_a_complete_run_drops_last_pth_but_a_pretraining_keeps_it(tmp_path):
    build_trainer(tmp_path / "a", pipeline="ltae", n_epochs=1).fit()
    assert not os.path.exists(tmp_path / "a" / "last.pth") and os.path.exists(tmp_path / "a" / "best.pth")
    build_trainer(tmp_path / "b", pipeline="ltae", n_epochs=1, config={"pretrain": True}).fit()
    assert os.path.exists(tmp_path / "b" / "last.pth")


def test_staged_finetune_freezes_then_trains_the_gfm(tmp_path):
    t = build_trainer(tmp_path, pipeline="ltae", finetune=True, n_epochs=2, unfreeze_at=1)
    gfm0 = {k: v.clone() for k, v in t.decoder.encoder.state_dict().items()}
    t._set_stage(0)
    t.train_epoch(0)
    assert all(torch.equal(v, gfm0[k]) for k, v in t.decoder.encoder.state_dict().items())
    t._set_stage(1)
    t.train_epoch(1)
    assert any(not torch.equal(v, gfm0[k]) for k, v in t.decoder.encoder.state_dict().items())
    with pytest.raises(ValueError):
        build_trainer(tmp_path / "x", pipeline="ltae", finetune=False, unfreeze_at=1)


def test_sesy_staged_finetune_trains_the_fusion_throughout_and_the_gfm_after_unfreezing(tmp_path):
    t = build_trainer(tmp_path, pipeline="vit", loss="sesy", finetune=True, n_epochs=2, unfreeze_at=1)
    enc = t.decoder.encoder
    gfm0 = [p.clone() for p in enc.gfm.parameters()]
    fusion0 = enc.fusion.blocks[0].attn.qkv.weight.clone()
    t._set_stage(0)
    assert not enc.gfm.training and enc.fusion.training
    t.train_epoch(0)
    assert all(torch.equal(a, b) for a, b in zip(gfm0, enc.gfm.parameters()))
    assert not torch.equal(fusion0, enc.fusion.blocks[0].attn.qkv.weight)
    t._set_stage(1)
    assert enc.gfm_trainable and enc.gfm.training
    t.train_epoch(1)
    assert any(not torch.equal(a, b) for a, b in zip(gfm0, enc.gfm.parameters()))
    t.save(ckpt.LAST, 2)
    keys = torch.load(tmp_path / "last.pth", weights_only=False)["model"].keys()
    assert any(k.startswith("decoder.encoder.gfm_net.") for k in keys)


# ----------------------------------------------------------------------------- metrics

def test_confusion_matrix_and_segmentation_metrics_with_ignore_class():
    target = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1])
    pred = torch.tensor([0, 1, 1, 1, 0, 2, 2, 0])
    cm = confusion_matrix(pred, target, 3, ignore_index=2)
    # rows = target, columns = prediction; the two target-2 pixels are dropped
    assert cm.tolist() == [[1, 1, 1], [1, 2, 0], [0, 0, 0]]
    m = segmentation_metrics(cm, ignore_index=2)
    assert m["classes"] == [0, 1]
    assert m["IoU"] == pytest.approx([25.0, 50.0])
    assert m["mIoU"] == pytest.approx(37.5)
    assert m["F1"] == pytest.approx([40.0, 200 / 3])
    assert m["mF1"] == pytest.approx((40 + 200 / 3) / 2)
    assert m["OA"] == pytest.approx(50.0)


def test_confusion_matrix_negative_ignore_and_out_of_range():
    target = torch.tensor([[0, -1, 1], [1, 5, 0]])
    pred = torch.tensor([[0, 1, 1], [0, 0, 1]])
    cm = confusion_matrix(pred, target, 2, ignore_index=-1)
    assert cm.tolist() == [[1, 1], [1, 1]]  # -1 and the out-of-range 5 are excluded
    m = segmentation_metrics(cm, ignore_index=-1)
    assert m["classes"] == [0, 1] and m["mIoU"] == pytest.approx(100 / 3) and m["OA"] == pytest.approx(50.0)


def test_classification_and_multilabel_metrics_by_hand():
    cm = torch.tensor([[2, 1], [0, 3]])
    m = classification_metrics(cm)
    assert m["top1"] == pytest.approx(100 * 5 / 6)
    assert m["F1"] == pytest.approx([100 * 4 / 5, 100 * 6 / 7])

    scores = torch.tensor([[0.9], [0.8], [0.3], [0.1]])
    targets = torch.tensor([[1.0], [0.0], [1.0], [0.0]])
    assert float(average_precision(scores, targets)[0]) == pytest.approx((1 + 2 / 3) / 2)
    ml = multilabel_metrics(scores, targets, threshold=0.5)
    assert ml["mAP"] == pytest.approx(100 * (1 + 2 / 3) / 2)
    assert ml["micro_F1"] == pytest.approx(50.0)  # tp 1, fp 1, fn 1
    tied = average_precision(torch.tensor([[0.5], [0.5]]), torch.tensor([[1.0], [0.0]]))
    assert float(tied[0]) == pytest.approx(0.5)


class EchoModel(nn.Module):
    """Predicts the class stored in the first channel of the first frame (so predictions are known)."""

    def __init__(self, K):
        super().__init__()
        self.K = K

    def forward(self, x):
        cls = x["frames"]["optical"][:, 0, 0].round().long().clamp(0, self.K - 1)
        return torch.nn.functional.one_hot(cls, self.K).permute(0, 3, 1, 2).float()


class EchoData(Dataset):
    def __init__(self, preds, targets):
        self.p, self.t = preds, targets

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        img = torch.zeros(1, 1, *self.p[i].shape)
        img[0, 0] = self.p[i].float()
        return {"image": {"optical": img}, "target": self.t[i],
                "metadata": {"lat_deg": torch.tensor(0.0), "lon_deg": torch.tensor(0.0)}}


def test_evaluator_end_to_end_matches_hand_confusion_matrix():
    preds = [torch.tensor([[0, 1], [1, 1]]), torch.tensor([[0, 2], [2, 0]]), torch.tensor([[1, 1], [0, 2]])]
    targets = [torch.tensor([[0, 0], [1, 1]]), torch.tensor([[2, -1], [2, 0]]), torch.tensor([[0, 1], [1, 2]])]
    loader = DataLoader(EchoData(preds, targets), batch_size=2, collate_fn=collate_sits)  # batches of 2 and 1
    out = Evaluator("segmentation", 3, ignore_index=-1, precision="fp32").evaluate(EchoModel(3), loader, CPU)
    # hand count over all valid pixels
    expected = torch.zeros(3, 3, dtype=torch.long)
    for p, t in zip(preds, targets):
        for pp, tt in zip(p.flatten().tolist(), t.flatten().tolist()):
            if tt >= 0:
                expected[tt, pp] += 1
    ref = segmentation_metrics(expected, ignore_index=-1)
    assert out["n_samples"] == 3
    assert out["mIoU"] == pytest.approx(ref["mIoU"]) and out["OA"] == pytest.approx(ref["OA"])
    assert out["IoU"] == pytest.approx(ref["IoU"])
    assert expected.tolist() == [[2, 2, 0], [1, 3, 0], [1, 0, 2]]  # counted by hand, the -1 pixel is dropped
    assert out["OA"] == pytest.approx(100 * 7 / 11)


# ----------------------------------------------------------------------------- schedulers and parameter groups

def _lrs(sched, opt, n):
    out = [opt.param_groups[0]["lr"]]
    for _ in range(n):
        opt.step()
        sched.step()
        out.append(opt.param_groups[0]["lr"])
    return out


def test_cosine_warmup_values():
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=0.1)
    s = cosine_with_warmup(opt, n_epochs=10, steps_per_epoch=5, warmup_epochs=2, eta_min_ratio=1e-2,
                           warmup_start_factor=0.1)
    lrs = _lrs(s, opt, 50)
    assert lrs[0] == pytest.approx(0.01)                                  # start factor
    assert lrs[5] == pytest.approx(0.01 + 0.09 * 0.5)                     # halfway through warmup
    assert lrs[10] == pytest.approx(0.1)                                  # warmup end
    assert lrs[30] == pytest.approx(0.1 * (0.01 + 0.99 * 0.5))            # half of the cosine
    assert lrs[50] == pytest.approx(0.1 * 0.01)                           # exactly lr * eta_min_ratio at the end
    assert max(lrs) == pytest.approx(0.1) and min(lrs[10:]) == pytest.approx(lrs[50])


def test_scheduler_warmup_must_be_shorter_than_training():
    opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.1)
    with pytest.raises(ValueError):
        cosine_with_warmup(opt, n_epochs=2, steps_per_epoch=5, warmup_epochs=2)


def test_multistep_and_constant_schedules():
    p = nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    s = multistep_with_warmup(opt, n_epochs=10, steps_per_epoch=10, milestones=(0.5, 0.8), gamma=0.1,
                              warmup_epochs=0)
    lrs = _lrs(s, opt, 100)
    assert lrs[49] == pytest.approx(1.0) and lrs[50] == pytest.approx(0.1)
    assert lrs[79] == pytest.approx(0.1) and lrs[80] == pytest.approx(0.01)
    opt2 = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=0.3)
    assert _lrs(constant_lr(opt2), opt2, 5) == pytest.approx([0.3] * 6)


def test_param_groups_no_decay_and_encoder_scale():
    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.ModuleDict({"fc": nn.Linear(4, 4), "norm": nn.LayerNorm(4)})
            self.encoder.cls_token = nn.Parameter(torch.zeros(1, 1, 4))
            self.encoder.season_embed = nn.Parameter(torch.zeros(4, 4))
            self.head = nn.Linear(4, 2)

    net = Net()
    groups = param_groups(net, lr=1.0, weight_decay=0.1, encoder_lr_scale=0.1)
    by_name = {g["name"]: g for g in groups}
    assert set(by_name) == {"encoder", "encoder_no_wd", "head", "head_no_wd"}
    assert by_name["encoder"]["lr"] == pytest.approx(0.1) and by_name["head"]["lr"] == pytest.approx(1.0)
    assert by_name["encoder"]["weight_decay"] == 0.1 and by_name["head_no_wd"]["weight_decay"] == 0.0
    nodecay = set(by_name["encoder_no_wd"]["param_names"])
    assert nodecay == {"encoder.fc.bias", "encoder.norm.weight", "encoder.norm.bias", "encoder.cls_token",
                       "encoder.season_embed"}
    assert by_name["encoder"]["param_names"] == ["encoder.fc.weight"]
    assert by_name["head"]["param_names"] == ["head.weight"]
    n = sum(len(g["params"]) for g in groups)
    assert n == len(list(net.parameters()))


def test_wandb_resume_of_deleted_run_uses_new_id(monkeypatch, tmp_path):
    wandb = pytest.importorskip("wandb")
    from sesy.utils.logger import WandbLogger

    calls = []

    def fake_init(**kwargs):
        calls.append(kwargs["id"])
        if kwargs["id"] == "oldrun01":
            raise wandb.errors.CommError("returned error 410: run oldrun01 was previously created and deleted")
        return object()

    monkeypatch.setattr(wandb, "init", fake_init)
    logger = WandbLogger(True, run_id="oldrun01", directory=str(tmp_path))
    assert logger.active and logger.run_id != "oldrun01" and calls == ["oldrun01", logger.run_id]

    def failing_init(**kwargs):
        raise wandb.errors.CommError("network unreachable")

    monkeypatch.setattr(wandb, "init", failing_init)
    with pytest.raises(wandb.errors.CommError):
        WandbLogger(True, run_id="oldrun01", directory=str(tmp_path))

    def deleted_then_failing_init(**kwargs):
        if kwargs["id"] == "oldrun01":
            raise wandb.errors.CommError("run oldrun01 was previously created and deleted")
        raise RuntimeError("service down")

    monkeypatch.setattr(wandb, "init", deleted_then_failing_init)
    assert not WandbLogger(True, run_id="oldrun01", directory=str(tmp_path)).active
