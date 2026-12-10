"""Optional alpha-label loss for the native DPA4C training path."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from types import MethodType

import numpy as np
import torch

ALPHA_CONVERSION = 90.4756 / (2.0 * math.pi)
EPSILON_0 = 0.00552635
_INSTALLED = False


def _coord_key(coord: np.ndarray) -> bytes:
    rounded = np.round(np.asarray(coord, dtype=np.float64), decimals=6)
    return hashlib.sha256(rounded.tobytes()).digest()


def physical_alpha(prediction: torch.Tensor, box: torch.Tensor, epsilon_infty: float):
    volume = torch.linalg.det(box.reshape(-1, 3, 3)).abs()
    trace = prediction.diagonal(dim1=-2, dim2=-1).sum(-1)
    chi = trace / (3.0 * volume * EPSILON_0)
    scale = ALPHA_CONVERSION * epsilon_infty / (1.0 + chi)
    return prediction * scale[:, None, None]


def install_alpha_training_patch() -> None:
    """Add alpha labels and loss only for opted-in DPA4C readout configs."""
    global _INSTALLED
    if _INSTALLED:
        return

    from deepmd.pt_expt.train.training import Trainer, TrainStepResult, clip_grad_norm_

    original_init = Trainer.__init__
    original_get_data = Trainer.get_data

    def initialize(self, config, *args, **kwargs):
        model_config = config.get("model", {})
        settings = model_config.get("info", {}).get("dpa4c_alpha_supervision")
        enabled_model = model_config.get("type") == "dp_lr_dpa4c_readout"
        if settings is not None and not enabled_model:
            raise ValueError("dpa4c_alpha_supervision requires dp_lr_dpa4c_readout")
        if settings is not None:
            if not isinstance(settings, dict):
                raise TypeError("dpa4c_alpha_supervision must be an object")
            if set(settings) - {"labels", "weight", "epsilon_infty"}:
                raise ValueError("Unknown dpa4c_alpha_supervision options")
            if settings.get("weight", 0.0) <= 0:
                raise ValueError("DPA4C alpha supervision weight must be positive")
            labels_file = Path(settings["labels"]).expanduser().resolve()
            labels = np.load(labels_file)
            coords = labels["coord"]
            alpha = labels["alpha"]
            if coords.shape[0] != alpha.shape[0] or alpha.shape[1:] != (3, 3):
                raise ValueError("DPA4C alpha label coordinate/tensor shapes disagree")
            self._dpa4c_alpha_index = {
                _coord_key(coord): torch.as_tensor(value)
                for coord, value in zip(coords, alpha, strict=True)
            }
            if len(self._dpa4c_alpha_index) != len(coords):
                raise ValueError("Duplicate coordinates in DPA4C alpha label index")
            self._dpa4c_alpha_settings = {
                "weight": float(settings["weight"]),
                "epsilon_infty": float(settings.get("epsilon_infty", 1.78)),
            }
            if not math.isfinite(self._dpa4c_alpha_settings["weight"]):
                raise ValueError("DPA4C alpha loss weight must be finite")
            if not math.isfinite(self._dpa4c_alpha_settings["epsilon_infty"]):
                raise ValueError("DPA4C epsilon_infty must be finite")
        else:
            self._dpa4c_alpha_index = None
            self._dpa4c_alpha_settings = None

        original_init(self, config, *args, **kwargs)
        if self._dpa4c_alpha_settings is None:
            return

        def get_data(trainer, is_train=True, task_key="Default"):
            input_dict, label_dict = original_get_data(
                trainer, is_train=is_train, task_key=task_key
            )
            if is_train and input_dict:
                coords = input_dict["coord"].detach().cpu().numpy()
                values = []
                for coord in coords:
                    key = _coord_key(coord)
                    try:
                        values.append(trainer._dpa4c_alpha_index[key])
                    except KeyError as exc:
                        raise KeyError(
                            "No DPA4C alpha label matches a training coordinate"
                        ) from exc
                label_dict["dpa4c_alpha"] = torch.stack(values).to(
                    device=input_dict["coord"].device,
                    dtype=input_dict["coord"].dtype,
                )
            return input_dict, label_dict

        self.get_data = MethodType(get_data, self)

    def train_step(self, task, step):
        if self._dpa4c_alpha_settings is None:
            return self._dpa4c_original_train_step(task, step)

        self.optimizer.zero_grad(set_to_none=True)
        input_dict, label_dict = self.get_data(is_train=True, task_key=task.key)
        cur_lr_sched = self.scheduler.get_last_lr()[0]
        prediction, loss, more_loss = self.wrapper(
            **input_dict,
            cur_lr=cur_lr_sched,
            label=label_dict,
            task_key=task.key,
        )
        if "polarizability" not in prediction or "dpa4c_alpha" not in label_dict:
            raise RuntimeError("DPA4C model output or alpha labels are missing")
        alpha = physical_alpha(
            prediction["polarizability"],
            input_dict["box"],
            self._dpa4c_alpha_settings["epsilon_infty"],
        )
        target = label_dict["dpa4c_alpha"].to(dtype=alpha.dtype)
        alpha_mse = (alpha - target).square().mean()
        total_loss = loss + self._dpa4c_alpha_settings["weight"] * alpha_mse
        more_loss = dict(more_loss or {})
        more_loss["dpa4c_alpha_mse"] = alpha_mse.detach()
        total_loss.backward()
        if self.gradient_max_norm > 0.0:
            self.nonfinite_grad_guard.update(
                clip_grad_norm_(
                    self.wrapper.parameters(),
                    self.gradient_max_norm,
                    stable=not self.sharding.shards_parameters,
                )
            )
        self._optimizer_step()
        if self.model_ema is not None:
            self.model_ema.update(self.model)
        return TrainStepResult(
            task_key=task.key,
            step=step,
            payload={
                "loss": total_loss,
                "more_loss": more_loss,
                "cur_lr_sched": cur_lr_sched,
            },
        )

    original_train_step = Trainer.train_step

    def save_original_train_step(self, task, step):
        return original_train_step(self, task, step)

    Trainer.__init__ = initialize
    Trainer.train_step = train_step
    Trainer._dpa4c_original_train_step = save_original_train_step
    Trainer.get_data = original_get_data
    _INSTALLED = True
