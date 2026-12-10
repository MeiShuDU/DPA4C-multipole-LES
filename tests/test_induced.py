"""Validate the uiU response using the real kernel and full force graph."""

import copy

import pytest
import torch
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.model import BaseModel
from les.module.ewald import Ewald
from test_model import DTYPE, frame, normalized
from test_multipole import multipole_config

from deepmd_dpa4_les.multipole import LESMultipoleEnergy, PolarizabilityFitting


def response_config():
    config = multipole_config(order=1)
    config["long_range"]["alpha_net"] = {"neuron": [8, 4], "seed": 19}
    config["long_range"]["charge_scale"] = 0.1
    return normalized(config)


@pytest.mark.parametrize("boundary", ["periodic", "isolated"])
def test_response_adapter_matches_actual_kernel(boundary):
    coord, _, cell = frame()
    q = torch.tensor([[-0.8, 0.4, 0.4, -0.8, 0.4, 0.4]], dtype=DTYPE)
    u = torch.ones_like(coord) * 0.02
    alpha = torch.eye(3, dtype=DTYPE).expand(1, 6, 3, 3) * 0.01
    adapter = LESMultipoleEnergy(boundary=boundary)
    energy, induced = adapter(coord, q, cell, u=u, alpha=alpha, return_response=True)
    direct_energy, _, direct_induced = Ewald()(
        q[0],
        coord[0],
        cell=cell if boundary == "periodic" else None,
        u=u[0],
        alpha=alpha[0],
    )
    torch.testing.assert_close(energy.sum(), direct_energy.sum())
    torch.testing.assert_close(induced[0], direct_induced)
    assert induced.abs().max() > 0
    assert (energy - adapter(coord, q, cell, u=u)).abs().max() > 0


@pytest.mark.parametrize("output_scale", [1.0, 0.01])
def test_response_force_backprop_reload_and_covariance(output_scale):
    config = response_config()
    config["long_range"]["alpha_net"]["output_scale"] = output_scale
    model = get_model(config).train()
    coord, atype, cell = frame()
    out = model(coord, atype, box=cell)
    assert out["induced_dipole"].abs().max() > 0
    assert out["quadrupole"].abs().max() == 0
    assert out["charge"].sum().abs() < 1e-12
    torch.testing.assert_close(
        out["dipole"], out["permanent_dipole"] + out["induced_dipole"]
    )
    out["force"].square().sum().backward()
    for head in (model.alpha_fitting, model.multipole_fitting, model.charge_fitting):
        grads = [p.grad for p in head.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0
    model.eval()
    expected = model(coord, atype, box=cell)
    h = 1e-5
    plus, minus = coord.clone(), coord.clone()
    plus[0, 1, 0] += h
    minus[0, 1, 0] -= h
    fd = -(
        model(plus, atype, box=cell)["energy"] - model(minus, atype, box=cell)["energy"]
    ) / (2 * h)
    torch.testing.assert_close(
        expected["force"][0, 1, 0], fd.squeeze(), rtol=3e-5, atol=2e-7
    )
    strain = torch.eye(3, dtype=DTYPE)
    strain[0, 0] += h
    ep = model(coord @ strain, atype, box=cell @ strain)["energy"]
    strain[0, 0] -= 2 * h
    em = model(coord @ strain, atype, box=cell @ strain)["energy"]
    torch.testing.assert_close(
        expected["virial"][0, 0], (-(ep - em) / (2 * h)).squeeze(), rtol=3e-5, atol=2e-7
    )
    restored = get_model(config).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    portable = BaseModel.deserialize(copy.deepcopy(model.serialize())).eval()
    for other in (restored, portable):
        out = other(coord, atype, box=cell)
        for key in (
            "energy",
            "force",
            "polarizability",
            "dipole",
            "induced_dipole",
            "charge",
        ):
            torch.testing.assert_close(out[key], expected[key])
    rotation, _ = torch.linalg.qr(
        torch.randn(3, 3, dtype=DTYPE, generator=torch.Generator().manual_seed(9))
    )
    rotated = model(coord @ rotation.T, atype, box=cell @ rotation.T)
    torch.testing.assert_close(rotated["energy"], expected["energy"])
    torch.testing.assert_close(
        rotated["polarizability"], rotation @ expected["polarizability"] @ rotation.T
    )
    torch.testing.assert_close(rotated["dipole"], expected["dipole"] @ rotation.T)


def test_alpha_scale_preserves_initialization_and_scales_response():
    plain = get_model(response_config()).eval()
    config = response_config()
    config["long_range"]["alpha_net"]["output_scale"] = 0.01
    scaled = get_model(config).eval()
    scaled.load_state_dict(plain.state_dict(), strict=True)
    for name, value in plain.alpha_fitting.state_dict().items():
        torch.testing.assert_close(scaled.alpha_fitting.state_dict()[name], value)
    coord, atype, cell = frame()
    original = plain(coord, atype, box=cell)
    reduced = scaled(coord, atype, box=cell)
    for key in ("charge", "permanent_dipole", "energy_short_range"):
        torch.testing.assert_close(reduced[key], original[key])
    for key in ("polarizability", "induced_dipole"):
        torch.testing.assert_close(reduced[key], original[key] * 0.01)


def test_disabled_induction_freeze_transition_and_portable_reload():
    config = response_config()
    config["long_range"]["induction_enabled"] = False
    model = get_model(config).train()
    model.alpha_fitting.requires_grad_(False)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    alpha_before = {
        k: p.detach().clone() for k, p in model.alpha_fitting.named_parameters()
    }
    moment_before = {
        k: p.detach().clone() for k, p in model.multipole_fitting.named_parameters()
    }
    coord, atype, cell = frame()
    out = model(coord, atype, box=cell)
    assert out["induced_dipole"].count_nonzero() == 0
    torch.testing.assert_close(out["dipole"], out["permanent_dipole"], rtol=0, atol=0)
    alpha_head = model.alpha_fitting
    model.alpha_fitting = None
    no_alpha = model(coord, atype, box=cell)
    model.alpha_fitting = alpha_head
    for key in ("energy", "energy_long_range", "force"):
        torch.testing.assert_close(out[key], no_alpha[key], rtol=0, atol=0)
    out["force"].square().sum().backward()
    assert all(p.grad is None for p in model.alpha_fitting.parameters())
    optimizer.step()
    for k, p in model.alpha_fitting.named_parameters():
        torch.testing.assert_close(p, alpha_before[k], rtol=0, atol=0)
    assert any(
        not torch.equal(p, moment_before[k])
        for k, p in model.multipole_fitting.named_parameters()
    )
    model.eval()
    portable = BaseModel.deserialize(copy.deepcopy(model.serialize())).eval()
    assert portable.induction_enabled is False
    expected = model(coord, atype, box=cell)
    restored = portable(coord, atype, box=cell)
    for key in ("energy", "force", "induced_dipole"):
        torch.testing.assert_close(restored[key], expected[key])
    model.set_induction_enabled(True)
    model.alpha_fitting.requires_grad_(True)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    out = model(coord, atype, box=cell)
    assert out["induced_dipole"].abs().max() > 0
    out["force"].square().sum().backward()
    grads = [p.grad for p in model.alpha_fitting.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(g.abs().sum().item() for g in grads) > 0
    optimizer.step()
    assert any(
        not torch.equal(p, alpha_before[k])
        for k, p in model.alpha_fitting.named_parameters()
    )


@pytest.mark.parametrize("scale", [0.0, -1.0, float("inf"), float("nan")])
def test_alpha_scale_rejects_invalid_values(scale):
    with pytest.raises(ValueError, match="output_scale"):
        PolarizabilityFitting(4, 2, 4.5, output_scale=scale)
