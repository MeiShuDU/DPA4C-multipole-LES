"""Native tensor contracts and the full E/F training graph through LES."""

import copy

import pytest
import torch
from deepmd.pt_expt.fitting.dipole_fitting import DipoleFitting
from deepmd.pt_expt.fitting.polarizability_fitting import PolarFitting
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.model import BaseModel
from test_model import DTYPE, config, frame, normalized

from deepmd_dpa4_les._runtime.neighbors import build_neighbor_graph_fast
from deepmd_dpa4_les.native_tensor import (
    ALPHA_VOLUME_FACTOR,
    evaluate_native_head,
)


def native_config(fit_diag=True):
    data = config(method="les")
    data["long_range"]["reciprocal"] = {"method": "les", "dl": 2.0, "sigma": 1.0}
    data["long_range"]["tensor_fitting"] = {
        "dipole": {"neuron": [8, 4], "seed": 17},
        "polarizability": {
            "neuron": [8, 4],
            "seed": 19,
            "fit_diag": fit_diag,
            "output_scale": 0.01,
        },
    }
    return normalized(data)


def activate_backbone(model):
    generator = torch.Generator().manual_seed(231)
    with torch.no_grad():
        for name, param in model.atomic_model.descriptor.named_parameters():
            if param.ndim >= 2 and (name.endswith(".w") or name.endswith(".weight")):
                if not torch.count_nonzero(param):
                    param.normal_(mean=0.0, std=0.05, generator=generator)
    return model


@pytest.mark.parametrize("positive_definite", [False, True])
@pytest.mark.parametrize("fit_diag", [True, False])
def test_native_heads_covariance_and_single_backbone(fit_diag, positive_definite):
    data = native_config(fit_diag)
    data["long_range"]["tensor_fitting"]["polarizability"].update(
        positive_definite=positive_definite, eigenvalue_floor=1e-6
    )
    model = activate_backbone(get_model(normalized(data))).eval()
    assert isinstance(model.multipole_fitting, DipoleFitting)
    assert isinstance(model.alpha_fitting, PolarFitting)
    descriptor = model.atomic_model.descriptor
    original = descriptor._run_graph
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    descriptor._run_graph = count
    coord, atype, cell = frame()
    expected = model(coord, atype, box=cell)
    assert len(calls) == 1
    del descriptor._run_graph
    assert "call_graph" not in descriptor.__dict__
    assert expected["permanent_dipole"].abs().max() > 0
    assert expected["induced_dipole"].abs().max() > 0
    torch.testing.assert_close(
        expected["polarizability"], expected["polarizability"].transpose(-1, -2)
    )
    if positive_definite:
        assert torch.linalg.eigvalsh(expected["polarizability"]).min() >= 1e-6 - 1e-12
    torch.testing.assert_close(
        expected["dipole"], expected["permanent_dipole"] + expected["induced_dipole"]
    )
    torch.testing.assert_close(
        expected["global_polarizability"], expected["polarizability"].sum(1)
    )
    torch.testing.assert_close(
        expected["polarizability_volume"],
        expected["global_polarizability"] * ALPHA_VOLUME_FACTOR,
    )
    rotation, _ = torch.linalg.qr(
        torch.randn(3, 3, dtype=DTYPE, generator=torch.Generator().manual_seed(9))
    )
    rotated = model(coord @ rotation.T, atype, box=cell @ rotation.T)
    torch.testing.assert_close(
        rotated["energy"], expected["energy"], rtol=1e-9, atol=1e-10
    )
    torch.testing.assert_close(rotated["force"], expected["force"] @ rotation.T)
    for key in ("dipole", "permanent_dipole", "induced_dipole"):
        torch.testing.assert_close(rotated[key], expected[key] @ rotation.T)
    torch.testing.assert_close(
        rotated["polarizability"], rotation @ expected["polarizability"] @ rotation.T
    )
    translated = model(coord + 0.31, atype, box=cell)
    for key in ("energy", "force", "dipole", "polarizability"):
        torch.testing.assert_close(translated[key], expected[key])
    # The scalar interface stays unchanged outside the opt-in model context.
    graph = build_neighbor_graph_fast(coord, atype, cell, descriptor.get_rcut())
    plain, none = descriptor.call_graph(graph, atype.reshape(-1))
    scalar, basis = descriptor.call_graph(
        graph, atype.reshape(-1), return_vector_basis=True
    )
    assert none is None
    torch.testing.assert_close(plain, scalar, rtol=0, atol=0)
    assert basis.shape == (6, 8, 3)


@pytest.mark.parametrize("loss_key", ["energy", "force"])
@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_training_gradients_reach_heads_and_backbone(loss_key, precision):
    data = native_config()
    for head in data["long_range"]["tensor_fitting"].values():
        head["precision"] = precision
    data["descriptor"]["precision"] = precision
    model = activate_backbone(get_model(data)).train()
    coord, atype, cell = frame()
    out = model(coord, atype, box=cell)
    out[loss_key].square().sum().backward()
    for head in (
        model.charge_fitting,
        model.multipole_fitting,
        model.alpha_fitting,
        model.atomic_model.descriptor,
    ):
        grads = [p.grad for p in head.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0


@pytest.mark.parametrize("positive_definite", [False, True])
def test_force_virial_finite_differences_and_reload(positive_definite):
    data = native_config(False)
    data["long_range"]["tensor_fitting"]["polarizability"].update(
        positive_definite=positive_definite, eigenvalue_floor=1e-6
    )
    model = activate_backbone(get_model(data)).eval()
    coord, atype, cell = frame()
    expected = model(coord, atype, box=cell)
    h = 1e-5
    plus, minus = coord.clone(), coord.clone()
    plus[0, 1, 0] += h
    minus[0, 1, 0] -= h
    derivative = -(
        model(plus, atype, box=cell)["energy"] - model(minus, atype, box=cell)["energy"]
    ) / (2 * h)
    torch.testing.assert_close(
        expected["force"][0, 1, 0], derivative.squeeze(), rtol=3e-5, atol=2e-7
    )
    for a, b in ((0, 0), (0, 1)):
        strain = torch.eye(3, dtype=DTYPE)
        strain[a, b] += h / (1 if a == b else 2)
        if a != b:
            strain[b, a] += h / 2
        ep = model(coord @ strain, atype, box=cell @ strain)["energy"]
        strain = 2 * torch.eye(3, dtype=DTYPE) - strain
        em = model(coord @ strain, atype, box=cell @ strain)["energy"]
        torch.testing.assert_close(
            expected["virial"][0, 3 * a + b],
            (-(ep - em) / (2 * h)).squeeze(),
            rtol=3e-5,
            atol=2e-7,
        )
    restored = get_model(data).eval()
    restored.load_state_dict(model.state_dict(), strict=True)
    portable = BaseModel.deserialize(copy.deepcopy(model.serialize())).eval()
    for other in (restored, portable):
        actual = other(coord, atype, box=cell)
        for key in expected:
            torch.testing.assert_close(actual[key], expected[key])


@pytest.mark.parametrize("positive_definite", [False, True])
def test_batch_masks_and_head_selection(positive_definite):
    data = native_config()
    data["long_range"]["tensor_fitting"]["polarizability"].update(
        positive_definite=positive_definite
    )
    for head in data["long_range"]["tensor_fitting"].values():
        head["sel_type"] = [0]
    model = get_model(data).eval()
    coord, atype, cell = frame()
    single = model(coord, atype, box=cell)
    batch = model(coord.repeat(2, 1, 1), atype.repeat(2, 1), box=cell.repeat(2, 1, 1))
    for key in single:
        torch.testing.assert_close(
            batch[key], single[key].repeat((2,) + (1,) * (single[key].ndim - 1))
        )
    assert single["permanent_dipole"][atype == 1].count_nonzero() == 0
    assert single["polarizability"][atype == 1].count_nonzero() == 0
    # A nonzero native isotropic shift must also obey masks and exclusion.
    head = model.alpha_fitting
    with torch.no_grad():
        head.constant_matrix.fill_(1.0)
    types = torch.tensor([0, 1, -1, 0])
    result = evaluate_native_head(
        head,
        torch.ones(4, 8, dtype=DTYPE),
        types,
        torch.ones(4, 8, 3, dtype=DTYPE),
        torch.tensor([True, True, True, False]),
        1.0,
        "polarizability",
        positive_definite=positive_definite,
    )
    assert result[0].abs().max() > 0
    assert result[1:].count_nonzero() == 0


@pytest.mark.parametrize("loss_key", ["energy", "force"])
def test_positive_definite_training_and_exact_construction(loss_key):
    data = native_config(False)
    data["long_range"]["tensor_fitting"]["polarizability"].update(
        positive_definite=True, eigenvalue_floor=2e-6
    )
    model = activate_backbone(get_model(data)).train()
    coord, atype, cell = frame()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    for _ in range(2):
        optimizer.zero_grad()
        out = model(coord, atype, box=cell)
        assert torch.linalg.eigvalsh(out["polarizability"]).min() >= 2e-6 - 1e-12
        out[loss_key].square().sum().backward()
        for module in (model.alpha_fitting, model.atomic_model.descriptor):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads)
            assert sum(g.abs().sum().item() for g in grads) > 0
        optimizer.step()
    head = model.alpha_fitting
    features = torch.ones(6, 8, dtype=DTYPE)
    basis = torch.randn(6, 8, 3, dtype=DTYPE)
    raw = head.call_graph(features, atype.reshape(-1), gr=basis)["polarizability"]
    actual = evaluate_native_head(
        head,
        features,
        atype.reshape(-1),
        basis,
        None,
        0.01,
        "polarizability",
        positive_definite=True,
        eigenvalue_floor=2e-6,
    )
    torch.testing.assert_close(
        actual, 0.01 * (raw @ raw.transpose(-1, -2)) + 2e-6 * torch.eye(3, dtype=DTYPE)
    )


@pytest.mark.parametrize("floor", [0.0, -1.0, float("nan"), float("inf")])
def test_reject_invalid_positive_definite_floor(floor):
    data = native_config()
    data["long_range"]["tensor_fitting"]["polarizability"].update(
        positive_definite=True, eigenvalue_floor=floor
    )
    with pytest.raises(ValueError, match="eigenvalue_floor"):
        get_model(data)


@pytest.mark.parametrize("disabled", ["dipole", "polarizability"])
def test_disabled_heads_and_staged_induction(disabled):
    data = native_config()
    data["long_range"]["tensor_fitting"][disabled]["enabled"] = False
    model = get_model(data).train()
    coord, atype, cell = frame()
    out = model(coord, atype, box=cell)
    key = "permanent_dipole" if disabled == "dipole" else "polarizability"
    assert out[key].count_nonzero() == 0
    model.set_induction_enabled(False)
    no_response = model(coord, atype, box=cell)
    assert no_response["induced_dipole"].count_nonzero() == 0
    assert no_response["global_response_polarizability"].count_nonzero() == 0
    portable = BaseModel.deserialize(model.serialize())
    assert portable.induction_enabled is False


@pytest.mark.parametrize("legacy", ["multipole_net", "alpha_net"])
def test_reject_ambiguous_heads(legacy):
    data = native_config()
    data["long_range"][legacy] = {}
    with pytest.raises(ValueError, match="cannot coexist"):
        get_model(data)


def test_reject_missing_equivariant_basis_and_wrong_kernel():
    data = native_config()
    data["descriptor"].update(lmax=0, mmax=0)
    with pytest.raises(ValueError, match="lmax"):
        get_model(data)
    data = native_config()
    data["long_range"]["reciprocal"] = {"method": "ewald", "alpha": 0.4}
    with pytest.raises(ValueError, match="requires reciprocal"):
        get_model(data)


def test_one_step_response_units():
    """Differentiate the actual kernel's returned response under a uniform field."""
    from les.module.ewald import Ewald

    model = get_model(native_config()).eval()
    coord, atype, cell = frame()
    out = model(coord, atype, box=cell)
    alpha = out["polarizability"][0]
    field = torch.zeros(3, dtype=DTYPE, requires_grad=True)

    def induced_total(external):
        _, _, induced = Ewald()(
            out["charge"][0],
            coord[0],
            cell=cell,
            u=out["permanent_dipole"][0],
            alpha=alpha,
            e_ext=external,
        )
        return induced.sum(0)

    response = torch.autograd.functional.jacobian(induced_total, field)
    torch.testing.assert_close(response, out["global_polarizability"][0])
    # 1 e^2 A^2/eV = 14.39964 A^3 as a polarizability volume.
    assert ALPHA_VOLUME_FACTOR == pytest.approx(14.39964, abs=1e-5)


@pytest.mark.parametrize("boundary", ["periodic", "isolated"])
def test_native_direct_kernel_and_screened_response(boundary):
    data = native_config(False)
    data["long_range"]["reciprocal"]["boundary"] = boundary
    model = activate_backbone(get_model(data)).eval()
    model.eps_inf = 4.0
    coord, atype, cell = frame()
    box = cell if boundary == "periodic" else None
    out = model(coord, atype, box=box)
    energy, _, induced = model.long_range_energy.kernel(
        out["charge"][0] / 2,
        coord[0],
        cell=box,
        u=out["permanent_dipole"][0] / 2,
        alpha=out["polarizability"][0],
    )
    torch.testing.assert_close(energy.sum(), out["energy_long_range"].sum())
    torch.testing.assert_close(induced * 2, out["induced_dipole"][0])
    torch.testing.assert_close(
        out["global_response_polarizability"],
        2 * out["global_polarizability"],
    )
    torch.testing.assert_close(
        out["coordinate_branch_dipole"],
        (out["charge"].unsqueeze(-1) * coord + out["onsite_dipole"]).sum(1),
    )


def test_native_fallback_and_staged_switch():
    model = activate_backbone(get_model(native_config())).train()
    coord, atype, cell = frame()
    original = model._long_range
    captured = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        captured.append(result)
        return result

    model._long_range = capture
    shared = model(coord, atype, box=cell)
    del model._long_range
    fallback = model._long_range(coord, atype, cell, None, False)
    torch.testing.assert_close(fallback["energy"], shared["energy_long_range"])
    for key in ("force", "virial", "polarizability", "permanent_dipole"):
        torch.testing.assert_close(fallback[key], captured[0][key])
    fallback["force"].square().sum().backward()
    for head in (model.multipole_fitting, model.alpha_fitting):
        assert any(
            p.grad is not None and p.grad.abs().max() > 0 for p in head.parameters()
        )
    model.zero_grad(set_to_none=True)
    model.set_induction_enabled(False)
    model.alpha_fitting.requires_grad_(False)
    before = {k: p.detach().clone() for k, p in model.alpha_fitting.named_parameters()}
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    out = model(coord, atype, box=cell)
    assert out["induced_dipole"].count_nonzero() == 0
    out["force"].square().sum().backward()
    assert all(p.grad is None for p in model.alpha_fitting.parameters())
    optimizer.step()
    for key, p in model.alpha_fitting.named_parameters():
        torch.testing.assert_close(p, before[key], rtol=0, atol=0)
    model.set_induction_enabled(True)
    model.alpha_fitting.requires_grad_(True)
    optimizer.zero_grad(set_to_none=True)
    out = model(coord, atype, box=cell)
    assert out["induced_dipole"].abs().max() > 0
    out["force"].square().sum().backward()
    assert any(
        p.grad is not None and p.grad.abs().max() > 0
        for p in model.alpha_fitting.parameters()
    )


def test_descriptor_numpy_basis_matches_torch():
    import numpy as np
    from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4
    from deepmd.dpmodel.utils.neighbor_graph import NeighborGraph

    model = activate_backbone(get_model(native_config())).eval()
    descriptor = model.atomic_model.descriptor
    coord, atype, cell = frame()
    graph = build_neighbor_graph_fast(coord, atype, cell, descriptor.get_rcut())
    scalar, basis = descriptor.call_graph(
        graph, atype.reshape(-1), return_vector_basis=True
    )
    numpy_descriptor = DescrptDPA4.deserialize(descriptor.serialize())
    numpy_graph = NeighborGraph(
        **{
            name: getattr(graph, name).detach().numpy()
            if isinstance(getattr(graph, name), torch.Tensor)
            else getattr(graph, name)
            for name in graph.__dataclass_fields__
        }
    )
    numpy_scalar, numpy_basis = numpy_descriptor.call_graph(
        numpy_graph, atype.reshape(-1).numpy(), return_vector_basis=True
    )
    np.testing.assert_allclose(
        numpy_scalar, scalar.detach().numpy(), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        numpy_basis, basis.detach().numpy(), rtol=1e-10, atol=1e-10
    )
