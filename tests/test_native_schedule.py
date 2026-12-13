"""Check native intensive E/F loss and validation-driven restartable LR decay."""

import math

import pytest
import torch
from deepmd.dpmodel.loss.ener import EnergyLoss

from deepmd_dpa4_les.native_schedule import (
    ContinuationExponential,
    ValidationPlateau,
    ef_validation_loss,
    resolve_validation_schedule,
)


def test_validation_schedule_names():
    settings = {"version": 1}
    for name in ("ef_validation_schedule", "native_mace_schedule"):
        assert resolve_validation_schedule({name: settings}) == (name, settings)
    with pytest.raises(ValueError, match="Specify only"):
        resolve_validation_schedule(
            {"ef_validation_schedule": {}, "native_mace_schedule": {}}
        )


@pytest.mark.parametrize("natoms", [96, 192])
def test_native_loss_matches_mace(natoms):
    energy = torch.tensor([[3.0], [-6.0]], dtype=torch.float64, requires_grad=True)
    force = torch.linspace(-1, 1, 2 * natoms * 3, dtype=torch.float64).reshape(2, -1)
    loss = EnergyLoss(
        starter_learning_rate=0.01,
        start_pref_e=1.0,
        limit_pref_e=1.0,
        start_pref_f=100.0,
        limit_pref_f=100.0,
        start_pref_v=0.0,
        limit_pref_v=0.0,
        intensive_ener_virial=True,
    )
    actual, _ = loss.call(
        0.01,
        natoms,
        {"energy": energy, "force": force},
        {
            "energy": torch.zeros_like(energy),
            "force": torch.zeros_like(force),
            "find_energy": 1.0,
            "find_force": 1.0,
        },
    )
    expected = ((energy / natoms) ** 2).mean() + 100 * force.square().mean()
    torch.testing.assert_close(actual, expected)
    (gradient,) = torch.autograd.grad(actual, energy)
    torch.testing.assert_close(gradient, energy.detach() / natoms**2)


def test_plateau_only_advances_on_validation_and_restarts():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.Adam([parameter], lr=0.01, amsgrad=True)
    scheduler = ValidationPlateau(optimizer, factor=0.8, patience=50)
    scheduler.step(1.0)
    for _ in range(200):
        scheduler.step()
    assert scheduler.last_epoch == 1
    for _ in range(50):
        scheduler.step(2.0)
    assert scheduler.get_last_lr() == [0.01]
    restored = ValidationPlateau(optimizer, factor=0.8, patience=50)
    restored.load_state_dict(scheduler.state_dict())
    restored.step(2.0)
    assert restored.last_epoch == 52
    assert restored.get_last_lr() == pytest.approx([0.008])
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.008)


def test_validation_loss_is_pooled_and_nonfinite_is_rejected():
    assert ef_validation_loss({"rmse_e_per_atom": 0.2, "rmse_f": 0.3}) == pytest.approx(
        9.04
    )
    with pytest.raises(FloatingPointError):
        ef_validation_loss({"rmse_e_per_atom": math.inf, "rmse_f": 0.3})


def test_continuation_exponential_preserves_origin_and_resumes_midway():
    settings = dict(
        type="exponential",
        start_step=35750,
        stop_step=71500,
        start_lr=0.01,
        stop_lr=1e-5,
    )
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.Adam([parameter], lr=0.01, amsgrad=True)
    scheduler = ContinuationExponential(optimizer, settings, completed_steps=35750)
    assert scheduler.get_last_lr() == pytest.approx([0.01])
    for _ in range(143):
        optimizer.step()
        scheduler.step()
    assert scheduler.last_epoch == 35893
    assert scheduler.get_last_lr() == pytest.approx([0.01 * 0.001 ** (1 / 250)])
    restored = ContinuationExponential(optimizer, settings, completed_steps=53625)
    assert restored.get_last_lr() == pytest.approx([math.sqrt(0.01 * 1e-5)])
    final = ContinuationExponential(optimizer, settings, completed_steps=71500)
    assert final.get_last_lr() == pytest.approx([1e-5])
    optimizer.step()
    final.step()
    assert final.get_last_lr() == pytest.approx([1e-5])


@pytest.mark.parametrize(
    "changes",
    [
        dict(type="plateau"),
        dict(start_step=71500),
        dict(stop_lr=0.02),
        dict(start_lr=float("inf")),
    ],
)
def test_continuation_exponential_rejects_invalid_settings(changes):
    settings = dict(
        type="exponential",
        start_step=35750,
        stop_step=71500,
        start_lr=0.01,
        stop_lr=1e-5,
    )
    settings.update(changes)
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.tensor(1.0))], lr=0.01)
    with pytest.raises(ValueError):
        ContinuationExponential(optimizer, settings, completed_steps=35750)
