"""Entry point.

    python -m sesy.run gfm=terramind pipeline=ltae loss=ce [overrides]       # one process, CPU or 1 GPU
    torchrun --nproc_per_node=N -m sesy.run ...                               # DDP

Builds the encoder (`cfg.model`), the decoder (`cfg.decoder`), the objective (`cfg.loss`) and the SegTrainer.
`run(cfg)` is the same logic without Hydra's decorator, so tests can call it on a composed config.
"""

from __future__ import annotations

import copy
import os
import sys
import time

import hydra
import torch
import torch.nn as nn
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf, open_dict
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import Dataset, IterableDataset

from sesy.data.batch import to_model_input
from sesy.data.collate import collate_sits
from sesy.data.datasets.series import WithComposites
from sesy.data.datasets.subset import LabelSubset, load_subset
from sesy.engine.optim import build_optimizer, build_scheduler
from sesy.utils.distributed import DistInfo, broadcast_object, cuda_allowed, init_distributed, is_main_process
from sesy.utils.logger import init_logger
from sesy.utils.misc import autocast, build_loader, count_parameters, seed_everything, to_device

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(REPO, "configs")


class TransformedDataset(Dataset):
    """Applies a per-sample transform to a map-style dataset that has no `set_transform` hook."""

    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, i):
        return self.transform(self.dataset[i])

    def __getattr__(self, name):
        if name in ("dataset", "transform"):
            raise AttributeError(name)
        return getattr(self.dataset, name)


def _plain(node):
    return OmegaConf.to_container(node, resolve=True) if isinstance(node, DictConfig) else node


def match_dataset_sensors(cfg: DictConfig) -> DictConfig:
    """Drop from the GFM's input_bands the sensors the dataset does not provide, so a multimodal GFM runs on the
    sensors at hand (CROMA on S2-only data: its optical ViT alone)."""
    bands = cfg.gfm.get("input_bands")
    if bands is None:
        return cfg
    sensors = list(cfg.dataset.get("sensors") or cfg.dataset.bands)
    keep = {s: list(v) for s, v in bands.items() if s in sensors}
    if not keep:
        raise ValueError(f"the GFM reads {list(bands)}, the dataset provides {sensors}")
    if len(keep) < len(bands):
        with open_dict(cfg):
            cfg.gfm.input_bands = keep
    return cfg


def build_preprocessor(cfg: DictConfig, split: str):
    pre = cfg.preprocessing.get(split)
    if pre is None:
        raise KeyError(f"preprocessing={cfg.preprocessing} has no '{split}' split")
    temporal = cfg.get("temporal")
    extra = OmegaConf.to_container(temporal.ops, resolve=True) if temporal is not None and temporal.get("ops") else []
    return instantiate(pre, dataset_cfg=_plain(cfg.dataset), encoder_cfg=_plain(cfg.model),
                       seasons_cfg=_plain(cfg.get("seasons")), extra_ops=extra, _recursive_=False)


def _with_transform(ds, pre):
    if hasattr(ds, "set_transform"):
        ds.set_transform(pre)
        return ds
    if isinstance(ds, IterableDataset):
        raise TypeError(f"{type(ds).__name__} is iterable and has no set_transform hook")
    return TransformedDataset(ds, pre)


def composites_config(cfg: DictConfig) -> DictConfig:
    """The config reading the season composites of `cfg.dataset.composites` (cache_root, slot_center, temporal).
    Without a cache_root, the composites are computed on the fly from the series reader."""
    comp = OmegaConf.to_container(cfg.dataset.composites, resolve=True)
    out = copy.deepcopy(cfg)
    with open_dict(out):
        out.dataset.pop("composites")
        if comp.get("cache_root"):
            out.dataset._target_ = "sesy.data.datasets.composites.SeasonComposites"
            out.dataset.cache_root = comp["cache_root"]
            out.dataset.slot_center = comp.get("slot_center")
        out.temporal = OmegaConf.load(os.path.join(CONFIG_DIR, "temporal", f"{comp['temporal']}.yaml"))
    return out


def subset_indices(cfg: DictConfig, split: str, raw) -> list[int] | None:
    path = (cfg.get("subset") or {}).get(split)
    if not path:
        return None
    if not os.path.isabs(path):
        path = os.path.join(REPO, path)
    return load_subset(path, raw, int(cfg.dataset.num_classes), cfg.dataset.get("ignore_index"))


def build_dataset(cfg: DictConfig, split: str):
    """Instantiate `cfg.dataset` for `split` and attach the split's Preprocessor. With `dataset.composites`, every
    train sample also carries its season composites (sample["composites"]) for the contrastive views. With
    `subset.<split>`, only the samples of that file (tools/label_subset.py) are kept."""
    comp = cfg.dataset.get("composites")
    dcfg = cfg.dataset
    if comp is not None:
        dcfg = OmegaConf.to_container(cfg.dataset, resolve=True)
        dcfg.pop("composites")
    raw = instantiate(dcfg, split=split, _convert_="all")
    indices = subset_indices(cfg, split, raw)
    ds = _with_transform(raw, build_preprocessor(cfg, split))
    if comp is not None and split == "train":
        ccfg = composites_config(cfg)
        cds = _with_transform(instantiate(ccfg.dataset, split=split, _convert_="all"),
                              build_preprocessor(ccfg, split))
        ds = WithComposites(ds, cds)
    return ds if indices is None else LabelSubset(ds, indices)


def make_loader(cfg: DictConfig, ds, train: bool, world_size: int = 1):
    bs = cfg.batch_size if train else cfg.get("val_batch_size") or cfg.batch_size
    workers = cfg.num_workers if train else cfg.get("val_num_workers", cfg.num_workers)
    steps = cfg.task.trainer.get("steps_per_epoch")
    num_samples = None
    if train and steps and world_size == 1 and not isinstance(ds, IterableDataset):
        num_samples = int(steps) * int(bs)  # one pass per epoch: fixed step budgets on label subsets
    return build_loader(ds, batch_size=int(bs), train=train, num_workers=int(workers), collate_fn=collate_sits,
                        seed=int(cfg.seed), prefetch_factor=cfg.get("prefetch_factor"), num_samples=num_samples)


def experiment_name(cfg: DictConfig, choices: dict | None = None, timestamp: str | None = None) -> str:
    """<timestamp>_<pipeline>-<loss>_<gfm>_<dataset>."""
    c = choices or {}
    ts = timestamp or time.strftime("%Y%m%d_%H%M%S")
    dataset = cfg.dataset.get("dataset_name") or c.get("dataset") or "data"
    parts = (ts, f"{c.get('pipeline', 'pipeline')}-{c.get('loss', 'loss')}", c.get("gfm", "gfm"), dataset)
    return "_".join(str(p).replace("/", "-") for p in parts)


def setup_experiment(cfg: DictConfig, choices: dict | None = None) -> str:
    """Resolve the experiment directory once on rank 0 and share it with every rank."""
    exp_dir = None
    if is_main_process():
        if cfg.get("exp_dir"):
            exp_dir = str(cfg.exp_dir)
        else:
            exp_dir = os.path.join(str(cfg.paths.output_root), cfg.get("exp_name") or experiment_name(cfg, choices))
        if cfg.get("resume") and not cfg.get("exp_dir") and not os.path.isdir(exp_dir):
            raise FileNotFoundError(f"resume=true needs exp_dir=<existing run>; {exp_dir} does not exist")
        os.makedirs(exp_dir, exist_ok=True)
        fname = "config.yaml" if not os.path.exists(os.path.join(exp_dir, "config.yaml")) else "config_resume.yaml"
        with open(os.path.join(exp_dir, fname), "w") as f:
            f.write(OmegaConf.to_yaml(cfg, resolve=True))
    return broadcast_object(exp_dir)


def resolve_device(cfg: DictConfig, info: DistInfo) -> torch.device:
    want = str(cfg.get("device", "auto"))
    if want == "auto":
        return info.device
    if want == "cpu":
        return torch.device("cpu")
    if want.startswith("cuda"):
        if not cuda_allowed():
            raise RuntimeError("device=cuda needs a SLURM job with GPUs (or SESY_ALLOW_CUDA=1 off-cluster)")
        return info.device if info.device.type == "cuda" else torch.device("cuda", 0)
    raise ValueError(f"device must be auto, cpu or cuda, got {want}")


class _LocalBatchNorm(_BatchNorm):
    """BatchNorm without input-dimension check; replaces SyncBatchNorm for CPU DDP (tests only)."""

    def _check_input_dim(self, x):
        pass


def wrap_ddp(module: nn.Module, cfg: DictConfig, device: torch.device, world_size: int) -> nn.Module:
    if world_size <= 1:
        return module
    ddp = cfg.get("ddp") or {}
    if device.type == "cuda":
        if ddp.get("sync_bn", False):
            module = nn.SyncBatchNorm.convert_sync_batchnorm(module)
    else:
        for m in module.modules():
            if isinstance(m, nn.SyncBatchNorm):
                m.__class__ = _LocalBatchNorm
    return nn.parallel.DistributedDataParallel(
        module, device_ids=[device.index] if device.type == "cuda" else None,
        find_unused_parameters=bool(ddp.get("find_unused_parameters", False)))


def build_objective(cfg: DictConfig, logger) -> nn.Module:
    encoder = instantiate(cfg.model, _convert_="all")
    gfm = getattr(encoder, "gfm", encoder)
    if getattr(gfm, "weights_loaded", False):
        logger.info(f"GFM weights loaded from {gfm.weights}")
    else:
        logger.warning("the GFM has no pretrained weights")
    decoder = instantiate(cfg.decoder, encoder=encoder, _convert_="all")
    if cfg.get("init_from"):
        load_pretrained(decoder, str(cfg.init_from), logger)
    return instantiate(cfg.loss, decoder=decoder, _convert_="all")


PRETRAINED = "pretrained.pth"
NOT_PRETRAINED = ("encoder.", "head.conv_seg.")  # the frozen GFM and the classifier


def decoder_state(decoder: nn.Module) -> dict:
    return {k: v.detach().cpu() for k, v in decoder.state_dict().items() if not k.startswith(NOT_PRETRAINED)}


def load_pretrained(decoder: nn.Module, path: str, logger=None) -> None:
    """Decoder weights of a label-free pretraining (pretrained.pth); the GFM and the classifier are left as built."""
    state = torch.load(path, map_location="cpu", weights_only=False)["decoder"]
    missing, unexpected = decoder.load_state_dict(state, strict=False)
    stray = [k for k in missing if not k.startswith(NOT_PRETRAINED)]
    if unexpected or stray:
        raise RuntimeError(f"{path} does not fit the decoder: unexpected {unexpected[:5]}, missing {stray[:5]}")
    if logger is not None:
        logger.info(f"decoder initialised from {path} ({len(state)} tensors; classifier random)")


@torch.no_grad()
def recalibrate_bn(decoder: nn.Module, loader, device, dtype, n_batches: int) -> int:
    """BatchNorm running statistics of the decoder recomputed (cumulative average) on full-series batches."""
    bns = [m for m in decoder.modules() if isinstance(m, _BatchNorm)]
    if not bns:
        return 0
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    decoder.train()
    n = 0
    for batch in loader:
        if n >= n_batches:
            break
        batch = to_device(batch, device)
        with autocast(device, dtype):
            decoder.decode_features(to_model_input(batch, device))
        n += 1
    for m, v in zip(bns, saved):
        m.momentum = v
    decoder.eval()
    return n


def finish_pretraining(cfg: DictConfig, trainer, logger) -> str:
    n = recalibrate_bn(trainer.decoder, trainer.train_loader, trainer.device, trainer.dtype,
                       int(cfg.get("bn_batches") or 200))
    path = os.path.join(trainer.exp_dir, PRETRAINED)
    if is_main_process():
        torch.save({"decoder": decoder_state(trainer.decoder), "config": OmegaConf.to_container(cfg, resolve=True)},
                   path)
        logger.info(f"BatchNorm statistics recomputed on {n} full-series batches; decoder saved to {path}")
        last = os.path.join(trainer.exp_dir, "last.pth")
        if os.path.exists(last):
            os.remove(last)
    return path


def build_trainer(cfg: DictConfig, device, world_size: int, exp_dir: str, logger):
    train_ds = build_dataset(cfg, "train")
    train_loader = make_loader(cfg, train_ds, train=True, world_size=world_size)
    pretrain = bool(cfg.get("pretrain", False))
    val_loader, test_loader = (
        make_loader(cfg, build_dataset(cfg, split), train=False) if cfg.get(split, True) and not pretrain else None
        for split in ("val", "test"))
    steps = int(cfg.task.trainer.get("steps_per_epoch") or len(train_loader))

    objective = build_objective(cfg, logger).to(device)
    logger.info(f"objective {type(objective).__name__}; views {getattr(objective, 'views', None)}")
    optimizer = build_optimizer(instantiate(cfg.optimizer), objective,
                                encoder_lr_scale=float(cfg.task.get("encoder_lr_scale", 1.0)),
                                encoder_prefix="decoder.encoder.",
                                classifier_prefix="decoder.head.conv_seg." if cfg.get("linear_probe") else None)
    module = wrap_ddp(objective, cfg, device, world_size)
    scheduler = build_scheduler(instantiate(cfg.lr_scheduler), optimizer, int(cfg.task.trainer.n_epochs), steps)
    evaluator = instantiate(cfg.task.evaluator)
    return instantiate(cfg.task.trainer)(
        module=module, optimizer=optimizer, lr_scheduler=scheduler, train_loader=train_loader, evaluator=evaluator,
        val_loader=val_loader, test_loader=test_loader, exp_dir=exp_dir, device=device, steps_per_epoch=steps,
        config=cfg, resume=bool(cfg.get("resume", False)), logger=logger,
        unfreeze_at=float(cfg.get("unfreeze_at") or 0), linear_probe=float(cfg.get("linear_probe") or 0),
        unfreeze_warmup=float(cfg.get("unfreeze_warmup") or 0))


def run(cfg: DictConfig, choices: dict | None = None) -> dict:
    match_dataset_sensors(cfg)
    info = init_distributed(int((cfg.get("ddp") or {}).get("timeout_minutes", 30)),
                            cpu=str(cfg.get("device", "auto")) == "cpu")
    device = resolve_device(cfg, info)
    seed_everything(int(cfg.seed) + info.rank, bool(cfg.get("deterministic", False)))
    exp_dir = setup_experiment(cfg, choices)
    logger = init_logger(exp_dir, info.rank)
    logger.info(f"experiment {exp_dir}; rank {info.rank}/{info.world_size}; device {device}")
    trainer = build_trainer(cfg, device, info.world_size, exp_dir, logger)
    result = trainer.fit()
    if cfg.get("pretrain") and not result.get("stopped_early"):
        result["pretrained"] = finish_pretraining(cfg, trainer, logger)
    result["exp_dir"] = exp_dir
    return result


EXIT_STOPPED = 3  # the run stopped at task.trainer.time_budget_hours: rerun it with resume=true


@hydra.main(version_base=None, config_path=CONFIG_DIR, config_name="train")
def main(cfg: DictConfig) -> None:
    from hydra.core.hydra_config import HydraConfig
    choices = OmegaConf.to_container(HydraConfig.get().runtime.choices)
    try:
        result = run(cfg, choices)
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    if result.get("stopped_early"):
        sys.exit(EXIT_STOPPED)


if __name__ == "__main__":
    main()
