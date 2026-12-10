"""Check actual LES multipoles and the complete DPA4 geometry response."""

import copy
import math

import numpy as np
import pytest
import torch
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.model import BaseModel
from les.module.ewald import Ewald
from test_model import DTYPE, config, frame, normalized

from deepmd_dpa4_les.multipole import LESMultipoleEnergy


def multipole_config(boundary="periodic", order=2):
    data = config()
    data["long_range"]["reciprocal"] = {
        "method": "les",
        "boundary": boundary,
        "dl": 2.0,
        "sigma": 1.0,
    }
    data["long_range"]["multipole_net"] = {
        "max_order": order,
        "neuron": [8, 4],
        "seed": 17,
    }
    return data


def build(boundary="periodic", order=2):
    model = get_model(multipole_config(boundary, order)).eval()
    generator = torch.Generator().manual_seed(231)
    with torch.no_grad():
        for name, param in model.atomic_model.descriptor.named_parameters():
            if param.ndim >= 2 and (name.endswith(".w") or name.endswith(".weight")):
                if not torch.count_nonzero(param):
                    param.normal_(mean=0.0, std=0.05, generator=generator)
    return model


@pytest.mark.parametrize("boundary", ["periodic", "isolated"])
@pytest.mark.parametrize("remove_self", [False, True])
def test_adapter_matches_installed_multipole_kernel(boundary, remove_self):
    coord, atype, cell = frame()
    del atype
    coord = coord.repeat(2, 1, 1)
    coord[1, 1, 1] += 0.1
    cell = cell.repeat(2, 1, 1)
    generator = torch.Generator().manual_seed(51)
    charge = torch.randn((2, 6), dtype=DTYPE, generator=generator)
    charge -= charge.mean(-1, keepdim=True)
    u = torch.randn((2, 6, 3), dtype=DTYPE, generator=generator) * 0.2
    quad = torch.randn((2, 6, 3, 3), dtype=DTYPE, generator=generator) * 0.1
    quad = (quad + quad.transpose(-1, -2)) / 2
    quad -= quad.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] * torch.eye(3) / 3
    mask = torch.tensor([[True] * 6, [True] * 5 + [False]])
    term = LESMultipoleEnergy(boundary=boundary, remove_self_interaction=remove_self)
    direct = Ewald(remove_self_interaction=remove_self)
    energy = term(coord, charge, cell, mask=mask, u=u, quad=quad)
    for f in range(2):
        keep = mask[f]
        expected = direct(
            charge[f, keep],
            coord[f, keep],
            cell=cell[f : f + 1] if boundary == "periodic" else None,
            u=u[f, keep],
            quad=quad[f, keep],
        )[0].sum()
        torch.testing.assert_close(energy[f].sum(), expected, rtol=1e-12, atol=1e-12)
    assert energy.shape == (2, 6, 1)
    assert energy[1, -1].item() == 0
    charge_only = term(coord, charge, cell, mask=mask)
    assert (energy - charge_only).abs().max() > 1e-3


def test_monopole_physical_units():
    distance, sigma = 1.7, 0.8
    coord = torch.tensor([[[0.0, 0.0, 0.0], [distance, 0.0, 0.0]]], dtype=DTYPE)
    q = torch.tensor([[1.0, -1.0]], dtype=DTYPE)
    term = LESMultipoleEnergy(boundary="isolated", sigma=sigma)
    expected = (
        -90.4756
        / (2 * math.pi)
        * math.erf(distance / (math.sqrt(2) * sigma))
        / distance
    )
    assert term(coord, q, None).sum().item() == pytest.approx(expected, rel=1e-12)


def test_schema_and_independent_reference_backend():
    data = multipole_config()
    out = normalized(data)
    assert "alpha" not in out["long_range"]["reciprocal"]
    model = get_model(out)
    assert model.uses_multipole_les
    assert model.multipole_fitting.max_order == 2
    assert not get_model(normalized(config())).uses_multipole_les


@pytest.mark.parametrize("boundary", ["periodic", "isolated"])
def test_full_force_and_virial_finite_differences(boundary):
    model = build(boundary)
    coord, atype, cell = frame()
    box = cell if boundary == "periodic" else None
    out = model(coord, atype, box=box)
    virial = out["virial"].reshape(3, 3)
    torch.testing.assert_close(virial, virial.T, rtol=1e-10, atol=1e-10)
    assert out["dipole"].abs().max() > 1e-5
    assert out["quadrupole"].abs().max() > 1e-5
    torch.testing.assert_close(out["quadrupole"], out["quadrupole"].transpose(-1, -2))
    assert out["quadrupole"].diagonal(dim1=-2, dim2=-1).sum(-1).abs().max() < 1e-12
    h = 1e-5
    for atom, axis in ((0, 2), (1, 0), (2, 1), (4, 1)):
        plus, minus = coord.clone(), coord.clone()
        plus[0, atom, axis] += h
        minus[0, atom, axis] -= h
        fd = -(
            model(plus, atype, box=box)["energy"]
            - model(minus, atype, box=box)["energy"]
        ) / (2 * h)
        torch.testing.assert_close(
            out["force"][0, atom, axis], fd.squeeze(), rtol=2e-5, atol=3e-7
        )
    for a, b in ((0, 0), (1, 1), (0, 1), (1, 2)):
        strain = torch.zeros(3, 3, dtype=DTYPE)
        if a == b:
            strain[a, a] = h
        else:
            strain[a, b] = strain[b, a] = h / 2
        plus, minus = torch.eye(3) + strain, torch.eye(3) - strain
        ep = model(coord @ plus.T, atype, box=None if box is None else box @ plus.T)[
            "energy"
        ]
        em = model(coord @ minus.T, atype, box=None if box is None else box @ minus.T)[
            "energy"
        ]
        fd = -(ep - em).squeeze() / (2 * h)
        torch.testing.assert_close(
            out["virial"].reshape(3, 3)[a, b], fd, rtol=2e-5, atol=3e-7
        )


@pytest.mark.parametrize("boundary", ["periodic", "isolated"])
def test_rotation_covariance_and_translation(boundary):
    model = build(boundary)
    coord, atype, cell = frame()
    rotation, _ = torch.linalg.qr(
        torch.tensor([[1.2, -0.3, 0.5], [0.2, 1.1, 0.4], [-0.7, 0.2, 1.0]], dtype=DTYPE)
    )
    out = model(coord, atype, box=cell if boundary == "periodic" else None)
    rotated = model(
        coord @ rotation.T,
        atype,
        box=cell @ rotation.T if boundary == "periodic" else None,
    )
    for key in ("energy", "energy_long_range", "charge"):
        torch.testing.assert_close(out[key], rotated[key], rtol=1e-9, atol=1e-9)
    for key in ("force", "dipole"):
        torch.testing.assert_close(
            out[key] @ rotation.T, rotated[key], rtol=1e-9, atol=1e-9
        )
    torch.testing.assert_close(
        rotation @ out["quadrupole"] @ rotation.T,
        rotated["quadrupole"],
        rtol=1e-9,
        atol=1e-9,
    )
    torch.testing.assert_close(
        rotation @ out["virial"].reshape(1, 3, 3) @ rotation.T,
        rotated["virial"].reshape(1, 3, 3),
        rtol=1e-9,
        atol=1e-9,
    )
    moved = coord + coord.new_tensor([0.22, -0.31, 0.42])
    if boundary == "periodic":
        moved[:, 2] += cell[:, 1]
    shifted = model(moved, atype, box=cell if boundary == "periodic" else None)
    for key in ("energy", "force", "virial", "charge", "dipole", "quadrupole"):
        torch.testing.assert_close(out[key], shifted[key], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("shared", [False, True])
def test_lr_force_loss_reaches_every_trainable_branch(shared):
    model = build().train()
    coord, atype, cell = frame()
    lr = (
        model(coord, atype, box=cell)
        if shared
        else model._long_range(coord, atype, cell, None, False)
    )
    lr["force"].square().sum().backward()
    for module in (
        model.charge_fitting,
        model.multipole_fitting,
        model.atomic_model.descriptor,
    ):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 1e-12
    # Both the dipole and quadrupole coefficient outputs receive LR force gradients.
    final = list(model.multipole_fitting.net.children())[-1]
    assert (final.weight.grad.abs().sum(-1) > 1e-12).all()


def test_shared_and_fallback_paths_agree():
    model = build()
    coord, atype, cell = frame()
    with model._capturing_backbone() as captured:
        out = model(coord, atype, box=cell)
    fallback = model._long_range(coord, atype, cell, None, False)
    shared = model._long_range(
        coord, atype, cell, None, False, shared=model._usable(captured)
    )
    for key in ("energy", "force", "virial", "charge", "dipole", "quadrupole"):
        torch.testing.assert_close(fallback[key], shared[key], rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(out["energy_long_range"], shared["energy"])


@pytest.mark.parametrize("order", [0, 1, 2])
def test_serialization_checkpoint_and_moment_order(order):
    model = build(order=order)
    coord, atype, cell = frame()
    expected = model(coord, atype, box=cell)
    portable = BaseModel.deserialize(copy.deepcopy(model.serialize())).eval()
    restored = get_model(multipole_config(order=order)).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    for other in (portable, restored):
        out = other(coord, atype, box=cell)
        for key in ("energy", "force", "virial", "charge", "dipole", "quadrupole"):
            torch.testing.assert_close(out[key], expected[key], rtol=1e-11, atol=1e-11)
    if order < 2:
        assert expected["quadrupole"].abs().max() == 0
    if order < 1:
        assert expected["dipole"].abs().max() == 0


def test_multiframe_totals_exclusions_and_flat_layout():
    data = multipole_config()
    data["long_range"]["charge_net"]["exclude_types"] = [1]
    model = get_model(data).eval()
    coord, atype, cell = frame()
    coord, atype, cell = coord.repeat(2, 1, 1), atype.repeat(2, 1), cell.repeat(2, 1, 1)
    coord[1, 1, 0] += 0.03
    condition = torch.tensor([[0.0, 1.0], [1.0, 1.0]], dtype=DTYPE)
    out = model(coord, atype, box=cell, charge_spin=condition)
    flat = model(
        coord.reshape(2, -1), atype, box=cell.reshape(2, 9), charge_spin=condition
    )
    torch.testing.assert_close(
        out["charge"].sum(-1), condition[:, 0], atol=1e-12, rtol=0
    )
    for key in ("energy", "force", "virial", "charge", "dipole", "quadrupole"):
        torch.testing.assert_close(flat[key], out[key])
    assert out["charge"][atype == 1].abs().max() == 0
    assert out["dipole"][atype == 1].abs().max() == 0
    assert out["quadrupole"][atype == 1].abs().max() == 0


def test_ase_inference_and_boundary_adaptation():
    from ase import Atoms

    from deepmd_dpa4_les.ase import LongRangeCalculator

    model = build()
    coord, atype, cell = frame()
    atoms = Atoms("OHHOHH", positions=coord[0].numpy(), cell=cell[0].numpy(), pbc=True)
    atoms.calc = LongRangeCalculator(model, device="cpu")
    expected = model(coord, atype, box=cell)
    assert atoms.get_potential_energy() == pytest.approx(
        expected["energy"].item(), rel=1e-10
    )
    np.testing.assert_allclose(
        atoms.get_forces(),
        expected["force"].detach().numpy()[0],
        rtol=1e-10,
        atol=1e-10,
    )
    assert np.isfinite(atoms.get_stress()).all()
    atoms.pbc = False
    energy = atoms.get_potential_energy()
    assert model.long_range_energy.boundary == "isolated"
    assert math.isfinite(energy)
    expected = model(coord, atype, box=None)
    assert energy == pytest.approx(expected["energy"].item(), rel=1e-10)
    np.testing.assert_allclose(
        atoms.get_forces(),
        expected["force"].detach().numpy()[0],
        rtol=1e-10,
        atol=1e-10,
    )
    atoms.pbc = True
    assert math.isfinite(atoms.get_potential_energy())
    assert model.long_range_energy.boundary == "periodic"
    with pytest.raises(NotImplementedError, match="fully periodic"):
        model.adapt_long_range(cell[0].numpy(), [True, True, False])


def test_refuse_changed_training_physics_and_incompatible_options():
    model = build()
    for change in (
        {"sigma": 2.0},
        {"norm_factor": 1.0},
        {"method": "pme"},
        {"remove_self_interaction": False},
    ):
        with pytest.raises(ValueError, match="fixed by training"):
            model.set_long_range(change)
    model.set_long_range({"dl": 1.8})
    assert model.long_range_energy.kernel.dl == 1.8
    data = config()
    data["long_range"]["multipole_net"] = {"max_order": 2}
    with pytest.raises(ValueError, match="requires"):
        get_model(data)
    for order in (-1, 3):
        data = multipole_config(order=order)
        with pytest.raises(ValueError, match="max_order"):
            get_model(data)


def test_empty_mask_and_invalid_cell():
    coord, atype, cell = frame()
    del atype
    coord.requires_grad_(True)
    charge = torch.zeros((1, 6), dtype=DTYPE)
    term = LESMultipoleEnergy()
    energy = term(coord, charge, cell, mask=torch.zeros_like(charge, dtype=torch.bool))
    assert energy.sum() == 0
    assert torch.autograd.grad(energy.sum(), coord)[0].abs().max() == 0
    with pytest.raises(ValueError, match="requires a cell"):
        term(coord, charge, None)
    with pytest.raises(ValueError, match="right-handed"):
        term(coord, charge, -cell)
