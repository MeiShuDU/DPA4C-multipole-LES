"""原生 pt_expt 训练器的可选 按完整验证损失调度的 E/F 优化流程，不修改上游源码。"""

from __future__ import annotations

import importlib
import json
import logging
import math
from pathlib import Path
from types import MethodType

import torch

from . import DPA4C_MODEL_TYPE, LEGACY_DPA4C_MODEL_TYPE, MODEL_TYPE

log = logging.getLogger("deepmd.pt_expt.train.dpa4_les_schedule")
SCHEDULE_KEY = "ef_validation_schedule"
LEGACY_SCHEDULE_KEY = "native_mace_schedule"
STATE_KEY = "dpa4_les_ef_validation_schedule"
LEGACY_STATE_KEY = "dpa4_les_native_mace_schedule"
_INSTALLED = False


class ValidationPlateau(torch.optim.lr_scheduler.ReduceLROnPlateau):
    """逐步调用为空操作，仅在收到完整验证损失时推进调度。"""

    def step(self, metrics=None, epoch=None):
        if metrics is not None:
            return super().step(metrics, epoch)
        return None


class ContinuationExponential(torch.optim.lr_scheduler.LRScheduler):
    """按绝对优化步恢复，在指定续训区间内逐步指数衰减。"""

    def __init__(self, optimizer, settings, *, completed_steps):
        self.start_step = int(settings["start_step"])
        self.stop_step = int(settings["stop_step"])
        self.start_lr = float(settings["start_lr"])
        self.stop_lr = float(settings["stop_lr"])
        if settings.get("type") != "exponential":
            raise ValueError("Continuation decay type must be exponential")
        if not 0 <= self.start_step < self.stop_step:
            raise ValueError("Continuation decay requires 0 <= start_step < stop_step")
        if not 0 < self.stop_lr < self.start_lr or not math.isfinite(self.start_lr):
            raise ValueError(
                "Continuation decay requires finite 0 < stop_lr < start_lr"
            )
        if not self.start_step <= completed_steps <= self.stop_step:
            raise ValueError(
                "Checkpoint step is outside the continuation decay interval"
            )
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", self.start_lr)
        super().__init__(optimizer, last_epoch=completed_steps - 1)

    def get_lr(self):
        fraction = min(
            1.0,
            max(
                0.0,
                (self.last_epoch - self.start_step)
                / (self.stop_step - self.start_step),
            ),
        )
        rate = self.start_lr * (self.stop_lr / self.start_lr) ** fraction
        return [rate for _ in self.optimizer.param_groups]


def ef_validation_loss(metrics):
    """能量按帧及原子数归一化，力按所有笛卡尔分量归一化。"""
    value = metrics["rmse_e_per_atom"] ** 2 + 100.0 * metrics["rmse_f"] ** 2
    if not math.isfinite(value):
        raise FloatingPointError(f"Nonfinite full-validation E/F loss: {metrics}")
    return value


def resolve_validation_schedule(info):
    """识别公开调度键和历史键，防止同时配置两套调度。"""
    if SCHEDULE_KEY in info and LEGACY_SCHEDULE_KEY in info:
        raise ValueError(f"Specify only {SCHEDULE_KEY} or {LEGACY_SCHEDULE_KEY}")
    key = LEGACY_SCHEDULE_KEY if LEGACY_SCHEDULE_KEY in info else SCHEDULE_KEY
    settings = info.get(key)
    if settings is not None and not isinstance(settings, dict):
        raise TypeError(f"{key} must be an object")
    return key, settings


def install_native_schedule_patch():
    """仅对显式启用 E/F 验证调度的单卡模型生效。"""
    global _INSTALLED
    if _INSTALLED:
        return
    from deepmd.pt_expt.train.training import Trainer

    original_init = Trainer.__init__
    original_optimizer = Trainer._create_optimizer
    original_validate = Trainer.run_full_validation
    original_write = Trainer._write_checkpoint
    original_learning_rate = Trainer.learning_rate

    def initialize(self, config, *args, **kwargs):
        model = config["model"]
        info = model.get("info", {})
        if info.get("dpa4c_alpha_supervision") is not None:
            raise ValueError(
                "dpa4c_alpha_supervision has been retired. "
                "Use dpa4_polar for supervised polarizability training."
            )
        schedule_key, settings = resolve_validation_schedule(info)
        self._les_schedule_legacy = schedule_key == LEGACY_SCHEDULE_KEY
        eligible = model.get("type") in {
            MODEL_TYPE,
            DPA4C_MODEL_TYPE,
            LEGACY_DPA4C_MODEL_TYPE,
        } or (
            model.get("type", "standard") in {"dpa4", "standard"}
            and model.get("descriptor", {}).get("type") == "dpa4"
        )
        if settings is not None and not eligible:
            raise ValueError(f"{schedule_key} requires a supported DPA4 or DPA4C model")
        self._les_schedule_settings = settings
        if self._les_schedule_settings is not None:
            training = config["training"]
            if int(training.get("zero_stage", 0)) != 0:
                raise ValueError("ef_validation_schedule requires zero_stage=0")
            if not training.get("enable_ema", False):
                raise ValueError("ef_validation_schedule requires enable_ema=true")
            if config.get("optimizer", {}).get("type", "Adam") != "Adam":
                raise ValueError("ef_validation_schedule requires optimizer.type=Adam")
            loss = config["loss"]
            expected = {
                "start_pref_e": 1,
                "limit_pref_e": 1,
                "start_pref_f": 100,
                "limit_pref_f": 100,
                "intensive_ener_virial": True,
            }
            if any(loss.get(k) != v for k, v in expected.items()):
                raise ValueError(
                    f"ef_validation_schedule requires loss settings {expected}"
                )
        original_init(self, config, *args, **kwargs)
        if self._les_schedule_settings is None:
            return
        if self.world_size != 1:
            raise ValueError(
                "ef_validation_schedule currently supports one GPU/process"
            )
        validator = self.ema_full_validator
        if validator is None or not validator.enabled:
            raise ValueError("ef_validation_schedule requires EMA full validation")
        train_infos = self._unwrapped.train_infos
        state_key = LEGACY_STATE_KEY if self._les_schedule_legacy else STATE_KEY
        other_key = STATE_KEY if self._les_schedule_legacy else LEGACY_STATE_KEY
        state = train_infos.setdefault(state_key, train_infos.pop(other_key, {}))
        decay = self._les_schedule_settings.get("continuation_decay")
        if decay is None:
            if state.get("scheduler_type", "plateau") != "plateau":
                raise ValueError("An exponential restart requires continuation_decay")
            self.scheduler = ValidationPlateau(self.optimizer, factor=0.8, patience=50)
            if "scheduler" in state:
                self.scheduler.load_state_dict(state["scheduler"])
                for group, rate in zip(
                    self.optimizer.param_groups, self.scheduler._last_lr, strict=True
                ):
                    group["lr"] = rate
            state["scheduler_type"] = "plateau"
        else:
            if int(decay["stop_step"]) != self.num_steps:
                raise ValueError(
                    "Continuation stop_step must equal training.numb_steps"
                )
            if state.get("scheduler_type", "plateau") == "plateau":
                state["previous_plateau_scheduler"] = state.get("scheduler", {})
            self.scheduler = ContinuationExponential(
                self.optimizer, decay, completed_steps=self.start_step
            )
            state["scheduler_type"] = "exponential"
            state["continuation_decay"] = dict(decay)
        checkpoint_info = self._unwrapped.model_params.setdefault("info", {})
        checkpoint_info.pop(SCHEDULE_KEY, None)
        checkpoint_info.pop(LEGACY_SCHEDULE_KEY, None)
        checkpoint_info[schedule_key] = dict(self._les_schedule_settings)
        state["scheduler"] = self.scheduler.state_dict()
        self._les_schedule_state = state
        self._les_schedule_observer = None
        observer = self._les_schedule_settings.get("observer")
        if observer is not None:
            module_name, factory_name = observer["factory"].split(":", 1)
            factory = getattr(importlib.import_module(module_name), factory_name)
            self._les_schedule_observer = factory(observer["config"], model["type_map"])
        evaluate = validator.evaluate_all_systems

        def capture_metrics(_validator):
            metrics = evaluate()
            _validator._les_schedule_metrics = metrics
            return metrics

        validator.evaluate_all_systems = MethodType(capture_metrics, validator)
        update = self.model_ema.update

        def update_ema(ema, model):
            count = int(state.get("ema_updates", 0)) + 1
            state["ema_updates"] = count
            configured_decay = ema.decay
            ema.decay = min(configured_decay, (1.0 + count) / (10.0 + count))
            try:
                update(model)
            finally:
                ema.decay = configured_decay

        self.model_ema.update = MethodType(update_ema, self.model_ema)
        log.info(
            "DPA4(C) E/F validation schedule: Adam AMSGrad, beta=(0.9,0.999), "
            "lr=%g, scheduler=%s, EMA=0.99 with torch_ema warm start",
            self.optimizer.param_groups[0]["lr"],
            "plateau factor=0.8/patience=50" if decay is None else dict(decay),
        )
        log.info(
            "DPA4 decay analog: descriptor matrix parameters except embeddings, "
            "normalizations and biases; all fitting heads have zero decay"
        )

    def create_optimizer(self, optimizer_class, **kwargs):
        if self._les_schedule_settings is None:
            return original_optimizer(self, optimizer_class, **kwargs)
        decay, no_decay = [], []
        decay_names = []
        for name, parameter in self.wrapper.named_parameters():
            if not parameter.requires_grad:
                continue
            use_decay = (
                "descriptor" in name
                and parameter.ndim >= 2
                and not any(
                    token in name.lower() for token in ("embed", "norm", "bias")
                )
            )
            (decay if use_decay else no_decay).append(parameter)
            if use_decay:
                decay_names.append(name)
        Path("optimizer_decay_parameters.json").write_text(
            json.dumps(decay_names, indent=2) + "\n"
        )
        kwargs.update(amsgrad=True, betas=(0.9, 0.999), weight_decay=0.0)
        return optimizer_class(
            [
                {"params": decay, "weight_decay": 5e-7, "name": "descriptor_decay"},
                {"params": no_decay, "weight_decay": 0.0, "name": "no_decay"},
            ],
            **kwargs,
        )

    def validate(self, *, step, display_step, learning_rate):
        original_validate(
            self, step=step, display_step=display_step, learning_rate=learning_rate
        )
        if self._les_schedule_settings is None:
            return
        validator = self.ema_full_validator
        if not validator.should_run(display_step):
            return
        state = self._les_schedule_state
        if display_step <= int(state.get("last_validation_step", -1)):
            return
        metrics = validator._les_schedule_metrics
        value = ef_validation_loss(metrics)
        if isinstance(self.scheduler, ValidationPlateau):
            self.scheduler.step(value)
        state["last_validation_step"] = display_step
        state["scheduler"] = self.scheduler.state_dict()
        best = value < float(state.get("best_loss", math.inf))
        if best:
            state.update(best_loss=value, best_step=display_step)
            filename = (
                "best_mace_ema.pt" if self._les_schedule_legacy else "best_ef_ema.pt"
            )
            self._save_full_validation_ema_checkpoint(Path(filename), step=display_step)
        row = {
            "step": display_step,
            "epoch_equivalent": display_step / validator.validation_freq,
            "lr": self.scheduler.get_last_lr()[0],
            "ema_validation_loss": value,
            "best": best,
            **metrics,
        }
        decay = self._les_schedule_settings.get("continuation_decay")
        if decay is not None:
            row["continuation_step"] = display_step - int(decay["start_step"])
            row["continuation_epoch_equivalent"] = (
                row["continuation_step"] / validator.validation_freq
            )
        filename = (
            "mace_schedule.jsonl" if self._les_schedule_legacy else "ef_schedule.jsonl"
        )
        with Path(filename).open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")

        if self._les_schedule_observer is not None:
            with validator.model_eval_context():
                self._les_schedule_observer(self.model, row["epoch_equivalent"])

    def learning_rate(self, step):
        if getattr(self, "_les_schedule_state", None) is not None:
            return float(self.scheduler.get_last_lr()[0])
        return original_learning_rate(self, step)

    def write(self, *args, **kwargs):
        if getattr(self, "_les_schedule_state", None) is not None:
            self._les_schedule_state["scheduler"] = self.scheduler.state_dict()
        return original_write(self, *args, **kwargs)

    Trainer.__init__ = initialize
    Trainer._create_optimizer = create_optimizer
    Trainer.run_full_validation = validate
    Trainer._write_checkpoint = write
    Trainer.learning_rate = learning_rate
    _INSTALLED = True
