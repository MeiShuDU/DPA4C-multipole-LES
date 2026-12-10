"""在独立目录重放原生训练，记录首个非有限前向值或反向梯度。"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import deepmd_dpa4_les  # noqa: F401
from deepmd.pt_expt.train import training

STATE = {"step": None, "active": False, "backward_nonfinite": []}
LOG = Path("diagnostics.jsonl")


def emit(kind, **values):
    with LOG.open("a") as stream:
        stream.write(json.dumps({"time": time.time(), "step": STATE["step"], "kind": kind, **values}, allow_nan=True) + "\n")


def tensors(value, prefix=""):
    if torch.is_tensor(value):
        yield prefix, value
    elif isinstance(value, dict):
        for name, item in value.items():
            yield from tensors(item, f"{prefix}.{name}".strip("."))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from tensors(item, f"{prefix}.{index}".strip("."))


def summary(value):
    record = {}
    for name, tensor in tensors(value):
        x = tensor.detach()
        if not x.numel():
            continue
        absolute = x.abs().double()
        record[name] = {"shape": list(x.shape), "dtype": str(x.dtype), "finite": bool(torch.isfinite(x).all()), "absmax": absolute.max().item(), "rms": absolute.square().mean().sqrt().item()}
    return record


def watch(name, value):
    if not STATE["active"]:
        return
    values = summary(value)
    emit("forward", name=name, tensors=values)
    if any(not x["finite"] for x in values.values()):
        raise FloatingPointError(f"Nonfinite forward tensor: {name}")
    for key, tensor in tensors(value):
        if tensor.requires_grad:
            def record_gradient(gradient, label=f"{name}.{key}"):
                if not bool(torch.isfinite(gradient).all()):
                    STATE["backward_nonfinite"].append(label)
                    emit("nonfinite_tensor_gradient", name=label, tensors=summary(gradient))
                return gradient
            tensor.register_hook(record_gradient)


def cpu_tree(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_tree(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(cpu_tree(v) for v in value)
    if isinstance(value, list):
        return [cpu_tree(v) for v in value]
    return value


original_init = training.Trainer.__init__
original_step = training.Trainer.train_step
original_data = training.Trainer.get_data
original_clip = training.clip_grad_norm_


def initialize(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    for name, module in self.wrapper.named_modules():
        if name in {"model.Default", "model.Default.atomic_model.descriptor", "model.Default.atomic_model.fitting_net", "model.Default.charge_fitting", "model.Default.multipole_fitting", "model.Default.alpha_fitting", "model.Default.long_range_energy"}:
            def hook(mod, args, kwargs, out, label=name):
                watch(label + ".out", out)
                if label.endswith("long_range_energy"):
                    watch(label + ".inputs", {"args": args, "kwargs": kwargs})
            module.register_forward_hook(hook, with_kwargs=True)
    STATE["trainer"] = self
    emit("initialized", modules=[name for name, _ in self.wrapper.named_modules() if "fitting" in name or "long_range" in name], anomaly=os.environ.get("REPLAY_ANOMALY") == "1")


def get_data(self, *args, **kwargs):
    batch = original_data(self, *args, **kwargs)
    if STATE["active"] and kwargs.get("is_train"):
        STATE["batch"] = batch
    return batch


def clip(parameters, *args, **kwargs):
    groups = {}
    bad = []
    norm_sq = 0.0
    for name, parameter in STATE["trainer"].wrapper.named_parameters():
        if parameter.grad is None:
            continue
        gradient = parameter.grad.detach()
        finite = bool(torch.isfinite(gradient).all())
        if not finite:
            bad.append(name)
        maximum = gradient.abs().max().item()
        prefix = ".".join(name.split(".")[:3])
        groups[prefix] = max(groups.get(prefix, 0.0), maximum) if finite else float("nan")
        norm_sq += gradient.double().square().sum().item()
    emit("gradients_before_clip", norm=norm_sq ** 0.5, absmax_by_group=groups, nonfinite_parameters=bad)
    if bad:
        raise FloatingPointError(f"Nonfinite parameter gradients before clipping: {bad[:8]}")
    return original_clip(parameters, *args, **kwargs)


def train_step(self, task, step):
    STATE.update(step=step, active=True, backward_nonfinite=[])
    emit("step_begin")
    try:
        if os.environ.get("REPLAY_ANOMALY") == "1":
            with torch.autograd.detect_anomaly(check_nan=True):
                result = original_step(self, task, step)
        else:
            result = original_step(self, task, step)
        emit("step_end", payload=summary(result.payload))
        return result
    except Exception as error:
        emit("failure", error=repr(error), backward_nonfinite=STATE["backward_nonfinite"])
        torch.save({"step": step, "batch": cpu_tree(STATE.get("batch")), "model": cpu_tree(self.wrapper.state_dict()), "optimizer": cpu_tree(self.optimizer.state_dict()), "rng_cpu": torch.get_rng_state(), "rng_cuda": torch.cuda.get_rng_state_all()}, "failure.pt")
        raise
    finally:
        STATE["active"] = False


training.Trainer.__init__ = initialize
training.Trainer.train_step = train_step
training.Trainer.get_data = get_data
training.clip_grad_norm_ = clip

# 保持内核计算原样，仅记录其原始场与响应张量。
from les.module.ewald import Ewald
original_potential = Ewald.compute_potential_triclinic


def potential(self, *args, **kwargs):
    result = original_potential(self, *args, **kwargs)
    watch("ewald.triclinic", result)
    return result


Ewald.compute_potential_triclinic = potential
from deepmd.main import main

if __name__ == "__main__":
    sys.exit(main())
