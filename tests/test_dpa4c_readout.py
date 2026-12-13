import pytest
import torch
from deepmd.pt_expt.descriptor.dpa4c import DescrptDPA4C
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.model import BaseModel
from deepmd.utils.argcheck import normalize
from deepmd.utils.compat import update_deepmd_input
from test_model import frame

from deepmd_dpa4_les._runtime.neighbors import build_neighbor_graph_fast
from deepmd_dpa4_les.dpa4c_readout import (
    _CG_PATHS,
    DPA4CCGEquivariantReadout,
    DPA4CEquivariantReadout,
    _cg_tensor,
    _packed_l2_to_stf,
    call_graph_with_moments,
)


def _pack_stf(matrix):
    return torch.stack(
        (
            2.0**0.5 * matrix[..., 0, 1],
            2.0**0.5 * matrix[..., 1, 2],
            6.0**0.5 * matrix[..., 2, 2] / 2.0,
            2.0**0.5 * matrix[..., 0, 2],
            2.0**0.5 * (matrix[..., 0, 0] - matrix[..., 1, 1]) / 2.0,
        ),
        dim=-1,
    )


def _rotation(seed=71):
    torch.manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(q) < 0:
        q[:, 0] *= -1
    return q


def test_readout_covariance_and_alpha_structure():
    torch.manual_seed(13)
    n, scalar_dim, c1, c2 = 6, 17, 8, 4
    head = DPA4CEquivariantReadout(scalar_dim, c1, c2, hidden=(24, 12))
    scalar = torch.randn(n, scalar_dim, dtype=torch.float64)
    vector = torch.randn(n, c1, 3, dtype=torch.float64)
    tensor_packed = torch.randn(n, c2, 5, dtype=torch.float64)
    predicted = head(scalar, vector, tensor_packed)

    rotation = _rotation()
    vector_rotated = torch.einsum("ij,ncj->nci", rotation, vector)
    tensor = _packed_l2_to_stf(tensor_packed)
    tensor_rotated = torch.einsum("ia,ncab,jb->ncij", rotation, tensor, rotation)
    rotated = head(scalar, vector_rotated, _pack_stf(tensor_rotated))

    torch.testing.assert_close(
        rotated["dipole"], torch.einsum("ij,nj->ni", rotation, predicted["dipole"])
    )
    expected_alpha = torch.einsum(
        "ia,nab,jb->nij", rotation, predicted["polarizability"], rotation
    )
    torch.testing.assert_close(rotated["polarizability"], expected_alpha)
    torch.testing.assert_close(
        predicted["alpha_l2"], predicted["alpha_l2"].transpose(-1, -2)
    )
    torch.testing.assert_close(
        predicted["alpha_l2"].diagonal(dim1=-2, dim2=-1).sum(-1),
        torch.zeros(n, dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )


def test_dpa4c_readout_backpropagates_to_scalar_and_equivariant_features():
    torch.manual_seed(23)
    head = DPA4CEquivariantReadout(9, 3, 2, hidden=(12,))
    scalar = torch.randn(5, 9, dtype=torch.float64, requires_grad=True)
    vector = torch.randn(5, 3, 3, dtype=torch.float64, requires_grad=True)
    tensor = torch.randn(5, 2, 5, dtype=torch.float64, requires_grad=True)
    output = head(scalar, vector, tensor)
    loss = output["dipole"].square().mean() + output["polarizability"].square().mean()
    loss.backward()

    assert scalar.grad is not None and torch.isfinite(scalar.grad).all()
    assert vector.grad is not None and torch.isfinite(vector.grad).all()
    assert tensor.grad is not None and torch.isfinite(tensor.grad).all()
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()
    )


def test_cg_readout_is_so3_and_inversion_covariant():
    torch.manual_seed(17)
    n, scalar_dim, c1, c2 = 5, 11, 6, 4
    head = DPA4CCGEquivariantReadout(scalar_dim, c1, c2, hidden_irreps=(5, 4, 3))
    scalar = torch.randn(n, scalar_dim, dtype=torch.float64)
    vector = torch.randn(n, c1, 3, dtype=torch.float64)
    packed = torch.randn(n, c2, 5, dtype=torch.float64)
    predicted = head(scalar, vector, packed)

    rotation = _rotation(seed=29)
    vector_rotated = torch.einsum("ij,ncj->nci", rotation, vector)
    tensor = _packed_l2_to_stf(packed)
    tensor_rotated = torch.einsum("ia,ncab,jb->ncij", rotation, tensor, rotation)
    rotated = head(scalar, vector_rotated, _pack_stf(tensor_rotated))
    torch.testing.assert_close(
        rotated["dipole"], torch.einsum("ij,nj->ni", rotation, predicted["dipole"])
    )
    expected_alpha = torch.einsum(
        "ia,nab,jb->nij", rotation, predicted["polarizability"], rotation
    )
    torch.testing.assert_close(rotated["polarizability"], expected_alpha)

    inverted = head(scalar, -vector, packed)
    torch.testing.assert_close(inverted["dipole"], -predicted["dipole"])
    torch.testing.assert_close(inverted["polarizability"], predicted["polarizability"])
    torch.testing.assert_close(
        predicted["polarizability"], predicted["polarizability"].transpose(-1, -2)
    )
    torch.testing.assert_close(
        predicted["alpha_l2"].diagonal(dim1=-2, dim2=-1).sum(-1),
        torch.zeros(n, dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )


def test_cg_tables_have_expected_shapes_and_unit_output_norms():
    dimensions = {0: 1, 1: 3, 2: 5}
    for output_l, paths in _CG_PATHS.items():
        for input_l1, input_l2 in paths:
            coeff = _cg_tensor(output_l, input_l1, input_l2)
            assert coeff.shape == (
                dimensions[output_l],
                dimensions[input_l1],
                dimensions[input_l2],
            )
            torch.testing.assert_close(
                coeff.square().sum(dim=(-1, -2)),
                torch.ones(dimensions[output_l], dtype=coeff.dtype),
            )


def test_each_cg_path_is_rotation_covariant():
    dimensions = {0: 1, 1: 3, 2: 5}
    rotation = _rotation(seed=43)

    def rotate_irrep(value, order):
        if order == 0:
            return value
        if order == 1:
            return torch.einsum("ij,nj->ni", rotation, value)
        matrix = _packed_l2_to_stf(value)
        rotated_matrix = torch.einsum("ia,nab,jb->nij", rotation, matrix, rotation)
        return _pack_stf(rotated_matrix)

    for output_l, paths in _CG_PATHS.items():
        for input_l1, input_l2 in paths:
            torch.manual_seed(100 + 10 * output_l + input_l1 + input_l2)
            left = torch.randn(4, dimensions[input_l1], dtype=torch.float64)
            right = torch.randn(4, dimensions[input_l2], dtype=torch.float64)
            coeff = _cg_tensor(output_l, input_l1, input_l2)
            result = torch.einsum("ni,nj,kij->nk", left, right, coeff)
            rotated_result = torch.einsum(
                "ni,nj,kij->nk",
                rotate_irrep(left, input_l1),
                rotate_irrep(right, input_l2),
                coeff,
            )
            torch.testing.assert_close(
                rotated_result, rotate_irrep(result, output_l), atol=1e-10, rtol=1e-10
            )


def test_dpa4c_readout_validates_moment_shapes():
    head = DPA4CEquivariantReadout(4, 2, 1, hidden=(8,))
    try:
        head(torch.zeros(3, 4), torch.zeros(3, 3, 3), torch.zeros(3, 1, 5))
    except ValueError as exc:
        assert "vector_l1" in str(exc)
    else:
        raise AssertionError("expected shape validation to fail")


def test_capture_reuses_one_real_dpa4c_descriptor_pass():
    descriptor = DescrptDPA4C(
        rcut=4.0,
        ntypes=2,
        channels=8,
        lmax=2,
        n_radial=4,
        precision="float64",
    ).eval()
    coord, atype, cell = frame()
    graph = build_neighbor_graph_fast(coord, atype, cell, descriptor.get_rcut())
    original = descriptor.call_graph
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    descriptor.call_graph = count
    captured = call_graph_with_moments(descriptor, graph, atype.reshape(-1))
    assert len(calls) == 1
    assert captured.scalar.shape[0] == atype.numel()
    assert captured.vector_l1.shape == (atype.numel(), descriptor.degree_channels[1], 3)
    assert captured.tensor_l2.shape == (atype.numel(), descriptor.degree_channels[2], 5)
    direct, _ = descriptor.call_graph(graph, atype.reshape(-1))
    torch.testing.assert_close(captured.scalar, direct)
    output = DPA4CEquivariantReadout(
        direct.shape[-1], descriptor.degree_channels[1], descriptor.degree_channels[2]
    )(captured)
    assert output["dipole"].shape == (atype.numel(), 3)
    assert output["polarizability"].shape == (atype.numel(), 3, 3)
    descriptor.call_graph = original


@pytest.mark.parametrize("architecture", ["scalar_gated", "cg_mlp"])
def test_dp_lr_dpa4c_readout_schema_forward_and_round_trip(architecture):
    model_config = {
        "type": "dp_lr_dpa4c_readout",
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {
            "type": "ener",
            "neuron": [8, 8],
            "precision": "float64",
        },
        "long_range": {
            "charge_net": {"neuron": [8, 4], "precision": "float64"},
            "induction_enabled": True,
            "reciprocal": {
                "method": "les",
                "boundary": "periodic",
                "dl": 2.0,
                "sigma": 1.0,
            },
        },
        "dpa4c_readout": {
            "architecture": architecture,
            "hidden_irreps": "5x0e + 4x1o + 3x2e",
            "neuron": [12],
            "precision": "float64",
        },
    }
    data = {
        "model": model_config,
        "training": {
            "training_data": {"systems": ["dummy"]},
            "numb_steps": 1,
        },
        "loss": {"type": "ener"},
        "learning_rate": {"type": "exp", "start_lr": 1e-3},
    }
    normalized = normalize(update_deepmd_input(data, warning=False))["model"]
    assert normalized["type"] == "dpa4c_les"
    legacy = get_model(model_config)
    assert legacy.serialize()["type"] == "dpa4c_les"
    model = get_model(normalized).eval()
    assert isinstance(model, BaseModel)

    coord, atype, cell = frame()
    output = model(coord, atype, box=cell)
    assert output["atomic_intrinsic_dipole"].shape == (1, 6, 3)
    assert output["intrinsic_dipole"].shape == (1, 3)
    assert output["atomic_polarizability"].shape == (1, 6, 3, 3)
    assert output["polarizability"].shape == (1, 3, 3)
    assert all(
        torch.isfinite(output[key]).all()
        for key in (
            "energy",
            "force",
            "atomic_intrinsic_dipole",
            "atomic_polarizability",
        )
    )

    serialized = model.serialize()
    assert serialized["type"] == "dpa4c_les"
    restored = BaseModel.deserialize(serialized)
    legacy_restored = BaseModel.deserialize(
        {**serialized, "type": "dp_lr_dpa4c_readout"}
    )
    assert type(legacy_restored) is type(restored)
    restored.load_state_dict(model.state_dict())
    restored.eval()
    restored_output = restored(coord, atype, box=cell)
    for key in (
        "atomic_intrinsic_dipole",
        "intrinsic_dipole",
        "atomic_polarizability",
        "polarizability",
    ):
        torch.testing.assert_close(restored_output[key], output[key])


@pytest.mark.parametrize("architecture", ["scalar_gated", "cg_mlp"])
def test_ef_loss_backpropagates_through_les_into_dipole_and_alpha_heads(architecture):
    model_config = {
        "type": "dp_lr_dpa4c_readout",
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 3,
        },
        "fitting_net": {"type": "ener", "neuron": [8], "precision": "float64"},
        "long_range": {
            "charge_net": {"neuron": [8, 4], "precision": "float64"},
            "reciprocal": {"method": "les", "boundary": "periodic"},
        },
        "dpa4c_readout": {
            "architecture": architecture,
            "hidden_irreps": "4x0e + 4x1o + 4x2e",
            "neuron": [8],
            "precision": "float64",
        },
    }
    model = get_model(model_config).train()
    les_inputs = {}

    def retain_les_inputs(module, args, kwargs):
        for name in ("u", "alpha"):
            tensor = kwargs[name]
            tensor.retain_grad()
            les_inputs[name] = tensor

    hook = model.long_range_energy.register_forward_pre_hook(
        retain_les_inputs, with_kwargs=True
    )
    coord, atype, cell = frame()
    output = model(coord, atype, box=cell)
    loss = output["energy"].square().sum() + output["force"].square().sum()
    loss.backward()
    hook.remove()

    assert set(les_inputs) == {"u", "alpha"}
    for name, tensor in les_inputs.items():
        assert tensor.grad is not None, f"LES energy did not backpropagate to {name}"
        assert torch.isfinite(tensor.grad).all()
        assert tensor.grad.abs().sum().item() > 1e-12, (
            f"LES energy has no gradient with respect to {name}"
        )
    for parameter in model.dpa4c_readout.parameters():
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
    assert (
        sum(
            parameter.grad.abs().sum().item()
            for parameter in model.parameters()
            if parameter.grad is not None
        )
        > 1e-12
    )


@pytest.mark.parametrize("architecture", ["scalar_gated", "cg_mlp"])
def test_ase_full_les_energy_force_stress_and_md(architecture):
    import numpy as np
    from ase import Atoms, units
    from ase.md.verlet import VelocityVerlet

    from deepmd_dpa4_les.ase import LongRangeCalculator

    model = get_model(
        {
            "type": "dp_lr_dpa4c_readout",
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 4,
                "precision": "float64",
                "seed": 1,
            },
            "fitting_net": {
                "type": "ener", "neuron": [8], "precision": "float64",
            },
            "long_range": {
                "charge_net": {"neuron": [8, 4], "precision": "float64"},
                "reciprocal": {
                    "method": "les",
                    "boundary": "periodic",
                    "dl": 2.0,
                    "sigma": 1.0,
                },
            },
            "dpa4c_readout": {
                "architecture": architecture,
                "neuron": [8],
                "hidden_irreps": "4x0e + 4x1o + 4x2e",
                "precision": "float64",
            },
        }
    ).eval()
    coord, atype, cell = frame()
    atoms = Atoms("OHHOHH", positions=coord[0].numpy(), cell=cell[0].numpy(), pbc=True)
    atoms.calc = LongRangeCalculator(model, device="cpu")
    expected = model(coord, atype, box=cell)
    assert abs(expected["energy_long_range"].item()) > 1e-12
    assert atoms.get_potential_energy() == pytest.approx(expected["energy"].item())
    np.testing.assert_allclose(
        atoms.get_forces(), expected["force"].detach().numpy()[0], atol=1e-10,
    )
    stress = -expected["virial"].detach().numpy().reshape(3, 3) / atoms.get_volume()
    np.testing.assert_allclose(
        atoms.get_stress(voigt=False), (stress + stress.T) / 2, atol=1e-10,
    )
    atoms.set_velocities(np.zeros((len(atoms), 3)))
    VelocityVerlet(atoms, timestep=0.25 * units.fs).run(1)
    assert np.isfinite(atoms.positions).all()
    assert np.isfinite(atoms.get_potential_energy())

    atoms.pbc = False
    assert np.isfinite(atoms.get_potential_energy())
    assert model.long_range_energy.boundary == "isolated"
    atoms.pbc = True
    assert np.isfinite(atoms.get_potential_energy())
    assert model.long_range_energy.boundary == "periodic"
    with pytest.raises(NotImplementedError, match="fully periodic"):
        model.adapt_long_range(cell[0].numpy(), [True, True, False])
    for change in (
        {"sigma": 2.0}, {"norm_factor": 1.0}, {"method": "pme"},
        {"remove_self_interaction": False},
    ):
        with pytest.raises(ValueError, match="fixed by training"):
            model.set_long_range(change)
    model.set_long_range({"dl": 1.8})
    assert model.long_range_energy.kernel.dl == 1.8


def test_polarizability_species_mask_applies_to_les_and_round_trip():
    config = {
        "type": "dpa4c_les",
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
            "seed": 5,
        },
        "fitting_net": {"type": "ener", "neuron": [8], "precision": "float64"},
        "long_range": {
            "charge_net": {"neuron": [8, 4], "precision": "float64"},
            "reciprocal": {"method": "les", "boundary": "periodic"},
        },
        "dpa4c_readout": {"polarizability_types": ["O"], "neuron": [8]},
    }
    model = get_model(config).eval()
    coord, atype, cell = frame()
    constrained = model(coord, atype, box=cell)
    allowed = atype == model.get_type_map().index("O")
    assert constrained["atomic_polarizability"][~allowed].count_nonzero() == 0
    assert constrained["atomic_polarizability"][allowed].norm() > 0
    torch.testing.assert_close(
        constrained["polarizability"], constrained["atomic_polarizability"].sum(1)
    )

    captured = {}

    def retain_alpha(_, args, kwargs):
        captured["alpha"] = kwargs["alpha"].detach().clone()

    hook = model.long_range_energy.register_forward_pre_hook(
        retain_alpha, with_kwargs=True
    )
    try:
        model(coord, atype, box=cell)
    finally:
        hook.remove()
    assert captured["alpha"][~allowed].count_nonzero() == 0
    restored = BaseModel.deserialize(model.serialize())
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.eval()
    actual = restored(coord, atype, box=cell)
    torch.testing.assert_close(
        actual["atomic_polarizability"], constrained["atomic_polarizability"]
    )
    alpha_only = restored.forward_polarizability(
        coord, atype, box=cell, neighbor_method="dense"
    )
    torch.testing.assert_close(alpha_only["polar"], actual["atomic_polarizability"])

    invalid = dict(config)
    invalid["dpa4c_readout"] = {"polarizability_types": ["Al"]}
    with pytest.raises(ValueError, match="Unknown polarizability types"):
        get_model(invalid)
