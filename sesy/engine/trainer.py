"""Training loop: a shared base and the segmentation trainer.

Per step: move the batch, forward under autocast (bf16/fp16 on CUDA only, fp32 on CPU), backward
(GradScaler only for fp16), optional clipping (the pre-clip norm is logged), optimizer step,
per-iteration scheduler step, method hook. Scalars stay on the device and are all-reduced once per
`log_interval` steps; there are no per-step barriers or host syncs (except with nan_check='step').

nan_check: 'log' (default) flags non-finite losses on the device and raises on every rank at the
next log step, before any checkpoint is written; 'step' reads the gradient norm every step and
skips non-finite steps (raising after `max_skipped_steps` in a row); 'off' disables the guard.
"""

import os
import time

import torch
from omegaconf import DictConfig, OmegaConf

from sesy.data.batch import to_model_input
from sesy.engine import checkpoint as ckpt
from sesy.utils.distributed import all_reduce_max, barrier, get_rank, get_world_size, is_main_process
from sesy.utils.logger import WandbLogger, format_scalars, get_logger, sec_to_hm
from sesy.utils.misc import (ScalarTracker, amp_dtype, autocast, backward_and_step, count_parameters,
                             has_padded_sampler, infer_steps_per_epoch, iterate_steps, make_grad_scaler, save_json,
                             set_loader_epoch, to_device, trainable_params, unwrap)


def _plain_config(config):
    if isinstance(config, DictConfig):
        return OmegaConf.to_container(config, resolve=True)
    return config


class BaseTrainer:
    """Shared machinery: precision, optimisation step, logging, NaN guard, resume, wandb."""

    def __init__(self, module, optimizer, lr_scheduler, train_loader, *, n_epochs: int, exp_dir: str,
                 device, eval_interval: int = 1, log_interval: int = 50, precision: str = "bf16",
                 max_grad_norm: float | None = None, steps_per_epoch: int | None = None,
                 nan_check: str = "log", max_skipped_steps: int = 10, time_budget_hours: float | None = None,
                 use_wandb: bool = False, wandb_project: str = "sesy", wandb_name: str | None = None,
                 wandb_kwargs: dict | None = None, config: dict | None = None, resume: bool = False,
                 logger=None):
        if nan_check not in ("log", "step", "off"):
            raise ValueError(f"nan_check must be 'log', 'step' or 'off', got {nan_check}")
        self.module = module
        self.net = unwrap(module)
        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler
        self.train_loader = train_loader
        self.n_epochs = int(n_epochs)
        self.exp_dir = str(exp_dir)
        self.device = torch.device(device)
        self.eval_interval = int(eval_interval or 0)
        self.log_interval = max(int(log_interval), 1)
        self.max_grad_norm = float(max_grad_norm) if max_grad_norm else None
        self.nan_check = nan_check
        self.max_skipped_steps = max_skipped_steps
        self.time_budget = float(time_budget_hours) * 3600 if time_budget_hours else None
        self.use_wandb = bool(use_wandb)
        self.wandb_project, self.wandb_name = wandb_project, wandb_name
        self.wandb_kwargs = dict(wandb_kwargs or {})
        self.config = _plain_config(config)
        self.resume = bool(resume)
        self.logger = logger or get_logger()
        self.rank, self.world_size = get_rank(), get_world_size()
        self.dtype = amp_dtype(self.device, precision)
        self.scaler = make_grad_scaler(self.device, self.dtype)
        self.params = trainable_params(self.net)
        self.steps_per_epoch = infer_steps_per_epoch(train_loader, steps_per_epoch)
        self.start_epoch, self.global_step = 0, 0
        self.best = None
        self.wandb_id = None
        self.wandb = None
        self.window = ScalarTracker()
        self.epoch_scalars = ScalarTracker()
        self._skipped = 0
        self._t_start = time.time()
        os.makedirs(self.exp_dir, exist_ok=True)

    def training_step(self, batch, epoch: int) -> dict:
        raise NotImplementedError

    def after_step(self, epoch: int) -> None:
        pass

    def model_state(self) -> dict:
        return self.net.state_dict()

    def load_model_state(self, state: dict) -> None:
        self.net.load_state_dict(state["model"])

    def path(self, name: str) -> str:
        return os.path.join(self.exp_dir, name)

    def lr(self) -> float:
        return float(self.optimizer.param_groups[0]["lr"])

    def state(self, epoch: int, with_optimizer: bool = True) -> dict:
        return ckpt.make_state(
            model=self.model_state(),
            optimizer=self.optimizer if with_optimizer else None,
            scheduler=self.lr_scheduler if with_optimizer else None,
            scaler=self.scaler if with_optimizer else None,
            epoch=epoch, global_step=self.global_step, best=self.best, wandb_id=self.wandb_id,
            config=self.config)

    def save(self, name: str, epoch: int, with_optimizer: bool = True) -> None:
        if is_main_process():
            ckpt.atomic_save(self.state(epoch, with_optimizer), self.path(name))
        barrier()

    def maybe_resume(self) -> bool:
        if not self.resume:
            return False
        p = self.path(ckpt.LAST)
        if not os.path.exists(p):
            self.logger.info(f"resume=true but {p} does not exist: starting from scratch")
            return False
        state = ckpt.load(p, map_location="cpu")
        self.load_model_state(state)
        ckpt.restore_training_state(state, self.optimizer, self.lr_scheduler, self.scaler)
        self.start_epoch = int(state["epoch"])
        self.global_step = int(state["global_step"])
        self.best = state.get("best")
        self.wandb_id = state.get("wandb_id")
        self.logger.info(f"resumed from {p}: {self.start_epoch} epochs done, global step {self.global_step}, "
                         f"best {self.best}")
        return True

    def init_wandb(self) -> None:
        self.wandb = WandbLogger(self.use_wandb, self.rank, project=self.wandb_project,
                                 name=self.wandb_name or os.path.basename(os.path.normpath(self.exp_dir)),
                                 run_id=self.wandb_id, config=self.config, directory=self.exp_dir,
                                 **self.wandb_kwargs)
        if self.wandb.active:
            self.wandb_id = self.wandb.run_id

    def should_stop_for_time(self, epoch_seconds: float) -> bool:
        """True (on every rank) when another epoch would exceed time_budget_hours."""
        if self.time_budget is None:
            return False
        elapsed = time.time() - self._t_start
        flag = torch.tensor(float(elapsed + 1.1 * epoch_seconds > self.time_budget), device=self.device)
        return bool(all_reduce_max(flag).item() > 0)

    def _check_nonfinite(self, bad: bool, where: str) -> None:
        if bad and self.nan_check == "log":
            raise FloatingPointError(f"non-finite loss {where} (global step {self.global_step})")

    def log_info(self, epoch: int) -> None:
        self.logger.info(f"experiment dir {self.exp_dir}; world size {self.world_size}; device {self.device}; "
                         f"autocast {self.dtype}; grad scaler {self.scaler is not None}")
        self.logger.info(f"{count_parameters(self.net, True):,} trainable / {count_parameters(self.net):,} "
                         f"parameters; {self.steps_per_epoch} steps per epoch; epochs {epoch}..{self.n_epochs - 1}")

    def train_epoch(self, epoch: int) -> dict:
        set_loader_epoch(self.train_loader, epoch)
        self.module.train()
        self.window.reset()
        self.epoch_scalars.reset()
        n = self.steps_per_epoch
        t_window, data_time, steps_in_window = time.time(), 0.0, 0
        t_end = time.time()
        for i, batch in enumerate(iterate_steps(self.train_loader, n, self.logger)):
            data_time += time.time() - t_end
            log_now = (self.global_step + 1) % self.log_interval == 0 or i == n - 1
            out = self.training_step(batch, epoch)
            loss = out["loss"]
            if self.nan_check == "log":
                self.window.flag_nonfinite(loss)
            self.optimizer.zero_grad(set_to_none=True)
            norm, stepped = backward_and_step(loss, self.optimizer, self.params, self.scaler, self.max_grad_norm,
                                              need_norm=log_now, skip_nonfinite=self.nan_check == "step")
            self.lr_scheduler.step()
            self.global_step += 1
            steps_in_window += 1
            scalars = dict(out)
            if norm is not None:
                scalars["grad_norm"] = norm
            self.window.update(scalars)
            self.epoch_scalars.update(scalars)
            self.after_step(epoch)
            if self.nan_check == "step":
                self._skipped = 0 if stepped else self._skipped + 1
                if not stepped:
                    self.logger.warning(f"non-finite gradient norm at step {self.global_step}: step skipped")
                if self._skipped >= self.max_skipped_steps:
                    raise FloatingPointError(f"{self._skipped} consecutive non-finite steps")
            if log_now:
                means, bad = self.window.reduce(self.device)
                self._check_nonfinite(bad, f"in epoch {epoch} before step {i + 1}")
                dt = (time.time() - t_window) / max(steps_in_window, 1)
                self.log_train(epoch, i, means, dt, data_time / max(steps_in_window, 1))
                self.window.reset()
                t_window, data_time, steps_in_window = time.time(), 0.0, 0
            t_end = time.time()
        means, bad = self.epoch_scalars.reduce(self.device)
        self._check_nonfinite(bad, f"in epoch {epoch}")
        return means

    def log_train(self, epoch: int, i: int, means: dict, step_time: float, data_time: float) -> None:
        n = self.steps_per_epoch
        remaining = (self.n_epochs - epoch - 1) * n + (n - i - 1)
        mem = (f"mem {torch.cuda.max_memory_allocated(self.device) / 2 ** 30:.1f}G  "
               if self.device.type == "cuda" else "")
        if is_main_process():
            self.logger.info(f"epoch {epoch} [{i + 1}/{n}] step {self.global_step}  "
                             f"ETA {sec_to_hm(remaining * step_time)}  time {step_time:.3f}s data {data_time:.3f}s  "
                             f"{mem}lr {self.lr():.3e}  " + format_scalars(means))
        if self.wandb is not None:
            log = {f"train/{k}": v for k, v in means.items()}
            log.update({"train/lr": self.lr(), "train/step_time": step_time, "train/data_time": data_time,
                        "epoch": epoch + (i + 1) / n})
            self.wandb.log(log, step=self.global_step)


class SegTrainer(BaseTrainer):
    """Trains an objective (sesy.losses.objectives, possibly DDP-wrapped): `objective(x, target) -> {"loss", ...}`.
    Evaluation scores `objective.decoder` every `eval_interval` epochs, keeps the best checkpoint by `best_metric`,
    and `fit` ends with a test of the best checkpoint. With a frozen encoder only the trainable modules are
    checkpointed. Staged fine-tuning (unfreeze_at > 0): the encoder stays frozen for the first `unfreeze_at`
    epochs (an epoch, or a fraction of n_epochs). LP-FT (linear_probe > 0): for that fraction of the steps only the
    classifier trains, with the rest of the decoder frozen in eval mode; then the decoder trains too, its lr ramped
    up linearly over `unfreeze_warmup` of the steps (linear_probe=1: linear probing). The optimizer must hold the
    classifier in groups of its own (build_optimizer classifier_prefix). Evaluation and test loaders should use
    misc.ShardedEvalSampler."""

    def __init__(self, module, optimizer, lr_scheduler, train_loader, evaluator, val_loader=None, test_loader=None,
                 *, n_epochs: int, exp_dir: str, device, best_metric: str = "mIoU", best_mode: str | None = None,
                 wandb_metrics: list | None = None, unfreeze_at: float = 0, linear_probe: float = 0,
                 unfreeze_warmup: float = 0, **kwargs):
        super().__init__(module, optimizer, lr_scheduler, train_loader, n_epochs=n_epochs, exp_dir=exp_dir,
                         device=device, **kwargs)
        self.decoder = self.net.decoder
        self.evaluator = evaluator
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.best_metric = best_metric
        self.best_mode = best_mode or ("min" if self.best_metric == "loss" else "max")
        # Validation / test scalars sent to wandb (the loss always is); None = all.
        self.wandb_metrics = None if wandb_metrics is None else set(wandb_metrics) | {"loss"}
        self.frozen = not self.decoder.finetune
        self.save_full = not self.frozen
        u = float(unfreeze_at or 0)
        self.unfreeze_epoch = int(round(u * self.n_epochs)) if 0 < u < 1 else int(u)
        if self.unfreeze_epoch:
            if self.frozen:
                raise ValueError("unfreeze_at needs finetune=true")
            if self.world_size > 1:
                raise NotImplementedError("staged fine-tuning (unfreeze_at > 0) is single-process only")
        if getattr(self.lr_scheduler, "needs_metric", False):
            if val_loader is None or not self.eval_interval:
                raise ValueError("lr_scheduler=plateau needs a validation loader")
            self.lr_scheduler.set_mode(self.best_mode)
        self._init_lp(float(linear_probe or 0), float(unfreeze_warmup or 0))
        for name, loader in (("val", val_loader), ("test", test_loader)):
            if loader is not None and has_padded_sampler(loader):
                self.logger.warning(f"the {name} loader uses a padded DistributedSampler: duplicated samples "
                                    f"will be scored; use sesy.utils.misc.ShardedEvalSampler")

    def _init_lp(self, linear_probe: float, warmup: float) -> None:
        total = self.n_epochs * self.steps_per_epoch
        self.lp_steps = int(round(linear_probe * total))
        self.warmup_steps = int(round(warmup * total)) if 0 < self.lp_steps < total else 0
        self.lp_params, self.lp_groups, self._linear = [], [], None
        if not (self.lp_steps or self.warmup_steps):
            return
        if self.world_size > 1:
            raise NotImplementedError("linear_probe / unfreeze_warmup are single-process only")
        if getattr(self.lr_scheduler, "needs_metric", False):
            raise ValueError("linear_probe / unfreeze_warmup need a per-step lr schedule, not plateau")
        names = [g.get("name", "") for g in self.optimizer.param_groups]
        if not any(n.startswith("classifier") for n in names):
            raise ValueError("linear_probe needs the classifier in optimizer groups of its own (classifier_prefix)")
        if any(n.startswith("encoder") for n in names):
            raise ValueError("linear_probe with a trained GFM is not supported")
        classifier = {id(p) for p in self.decoder.head.conv_seg.parameters()}
        self.lp_params = [p for n, p in self.decoder.named_parameters()
                          if p.requires_grad and id(p) not in classifier and not n.startswith("encoder.")]
        self.lp_groups = [g for g, n in zip(self.optimizer.param_groups, names) if n.startswith("head")]

    def _lp_stage(self) -> None:
        """Freeze / unfreeze the decoder around the linear stage and scale its lr for the coming step."""
        if not (self.lp_params or self.lp_groups):
            return
        step = self.global_step
        linear = step < self.lp_steps
        if linear != self._linear:
            for p in self.lp_params:
                p.requires_grad_(not linear)
            if self._linear is not None or linear:
                self.logger.info(f"step {step}: " + (f"linear stage, only the classifier trains until step "
                                                     f"{self.lp_steps}" if linear else "decoder unfrozen"))
            self._linear = linear
            if not linear:
                self.module.train()
        if linear:
            self.decoder.eval()
            factor = 0.0
        elif self.warmup_steps:
            factor = min(1.0, (step - self.lp_steps + 1) / self.warmup_steps)
        else:
            factor = 1.0
        for g in self.lp_groups:  # the scheduler resets group["lr"] after every step
            g["lr"] = g["lr"] * factor

    def model_state(self) -> dict:
        return self.net.state_dict() if self.save_full else ckpt.trainable_state_dict(self.net, "decoder.encoder.")

    def load_model_state(self, state: dict) -> None:
        ckpt.load_partial_state_dict(self.net, state["model"])

    def training_step(self, batch, epoch: int) -> dict:
        self._lp_stage()
        batch = to_device(batch, self.device)
        x = to_model_input(batch, self.device)
        with autocast(self.device, self.dtype):
            target = batch["target"]
            return self.module(x, target if target.is_floating_point() else target.long())

    def evaluate(self, loader) -> dict:
        return self.evaluator.evaluate(self.decoder, loader, self.device, criterion=self.net.ce)

    def _improved(self, value) -> bool:
        if value is None or value != value:
            return False
        if self.best is None:
            return True
        return value < self.best["value"] if self.best_mode == "min" else value > self.best["value"]

    def _log_eval(self, split: str, metrics: dict, epoch: int | None = None) -> None:
        scalars = {k: v for k, v in metrics.items() if isinstance(v, (int, float))}
        if is_main_process():
            where = f" after epoch {epoch}" if epoch is not None else ""
            self.logger.info(f"{split}{where}: " + format_scalars(scalars))
            for k in ("IoU", "F1", "AP"):
                if k in metrics:
                    self.logger.info(f"{split} per-class {k}: " + " ".join(f"{v:.2f}" for v in metrics[k]))
        if self.wandb is not None:
            self.wandb.log({f"{split}/{k}": v for k, v in scalars.items() if self._to_wandb(k)}, step=self.global_step)

    def _to_wandb(self, key: str) -> bool:
        return self.wandb_metrics is None or key in self.wandb_metrics

    def _set_stage(self, epoch: int) -> None:
        if not self.unfreeze_epoch:
            return
        frozen = epoch < self.unfreeze_epoch
        if frozen == self.decoder.finetune:
            self.decoder.set_encoder_frozen(frozen)
            if is_main_process():
                state = f"frozen until epoch {self.unfreeze_epoch}" if frozen else "unfrozen"
                self.logger.info(f"epoch {epoch}: encoder {state}")

    def fit(self) -> dict:
        self.maybe_resume()
        self.init_wandb()
        self.log_info(self.start_epoch)
        if self.frozen:
            self.logger.info("encoder frozen: checkpoints hold the trainable modules only")
        for epoch in range(self.start_epoch, self.n_epochs):
            t0 = time.time()
            self._set_stage(epoch)
            train_means = self.train_epoch(epoch)
            if is_main_process():
                self.logger.info(f"epoch {epoch} done in {sec_to_hm(time.time() - t0)}: " + format_scalars(train_means))
            last = epoch + 1 == self.n_epochs
            if self.val_loader is not None and self.eval_interval and ((epoch + 1) % self.eval_interval == 0 or last):
                metrics = self.evaluate(self.val_loader)
                self._log_eval("val", metrics, epoch)
                if getattr(self.lr_scheduler, "needs_metric", False):
                    self.lr_scheduler.step_metric(metrics[self.best_metric])
                if self._improved(metrics.get(self.best_metric)):
                    self.best = {"metric": self.best_metric, "value": metrics[self.best_metric], "epoch": epoch + 1}
                    self.save(ckpt.BEST, epoch + 1, with_optimizer=False)
                    if is_main_process():
                        self.logger.info(f"new best {self.best_metric} {self.best['value']:.3f}")
            self.save(ckpt.LAST, epoch + 1)
            if not last and self.should_stop_for_time(time.time() - t0):
                self.logger.info(f"stopping after epoch {epoch} (time budget); resume with resume=true")
                return {"best": self.best, "test": None, "stopped_early": True}
        test = self.test() if self.test_loader is not None else None
        # The run is complete: last.pth (with the optimizer) only served to resume it. A pretraining keeps it until
        # sesy.run has saved pretrained.pth.
        if not (self.config or {}).get("pretrain") and is_main_process() and os.path.exists(self.path(ckpt.LAST)):
            os.remove(self.path(ckpt.LAST))
        if self.wandb is not None:
            self.wandb.finish()
        return {"best": self.best, "test": test, "stopped_early": False}

    def test(self, checkpoint_path: str | None = None) -> dict:
        """Score `checkpoint_path` (default best.pth, else last.pth, else the current weights) on the
        test loader; writes test_metrics.json in the experiment directory."""
        path = checkpoint_path
        if path is None:
            path = next((self.path(n) for n in (ckpt.BEST, ckpt.LAST) if os.path.exists(self.path(n))), None)
        if path is not None:
            barrier()
            state = ckpt.load(path, map_location="cpu")
            self.load_model_state(state)
            source = f"{os.path.basename(path)} (epoch {state.get('epoch')})"
        else:
            source = "current weights"
        metrics = self.evaluate(self.test_loader)
        metrics["checkpoint"] = source
        if self.best is not None:
            metrics["val_best"] = self.best  # model selection uses this, not test
        self._log_eval("test", metrics)
        if is_main_process():
            save_json(self.path("test_metrics.json"), metrics)
        if self.wandb is not None:
            self.wandb.summary({f"test/{k}": v for k, v in metrics.items()
                                if isinstance(v, (int, float)) and self._to_wandb(k)})
        return metrics
