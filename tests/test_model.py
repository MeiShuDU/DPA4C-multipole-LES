"""Exercise the installed plugin through DeePMD's public model factory."""

import copy
import importlib.metadata
import json
from pathlib import Path

import pytest
import torch
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.model import BaseModel
from deepmd.utils.argcheck import normalize
from deepmd.utils.compat import update_deepmd_input

from deepmd_dpa4_les.model import DPA4LESModel

DTYPE = torch.float64


def config(method="ewald", long_range=True, n_blocks=2):
    data = {
        "type": "dpa4_les",
        "type_map": ["O", "H"],
        "descriptor": {
            "sel": 20,
            "rcut": 4.0,
            "channels": 8,
            "n_radial": 4,
            "lmax": 1,
            "mmax": 1,
            "n_blocks": n_blocks,
            "precision": "float64",
            "seed": 1,
        },
        "fitting_net": {"precision": "float64", "seed": 1},
    }
    if long_range:
        reciprocal = {"method": method, "alpha": 0.4}
        if method == "pme":
            reciprocal["mesh_dimensions"] = [12, 12, 12]
        data["long_range"] = {
            "charge_net": {"neuron": [8, 4], "precision": "float64", "seed": 7},
            "reciprocal": reciprocal,
        }
    return data


def frame():
    coord = torch.tensor(
        [
            [
                [1.1, 1.2, 1.3],
                [2.06, 1.2, 1.3],
                [0.86, 2.13, 1.3],
                [4.4, 4.1, 4.7],
                [5.36, 4.1, 4.7],
                [4.16, 5.03, 4.7],
            ]
        ],
        dtype=DTYPE,
    )
    atype = torch.tensor([[0, 1, 1, 0, 1, 1]])
    cell = torch.tensor(
        [[[8.2, 0.0, 0.0], [0.3, 8.4, 0.0], [0.1, 0.2, 8.6]]], dtype=DTYPE
    )
    return coord, atype, cell


def normalized(data):
    data = {
        "model": copy.deepcopy(data),
        "training": {"training_data": {"systems": ["dummy"]}, "numb_steps": 1},
        "loss": {"type": "ener"},
        "learning_rate": {"type": "exp", "start_lr": 1e-3},
    }
    return normalize(update_deepmd_input(data, warning=False))["model"]


def build(**kwargs):
    model = get_model(config(**kwargs)).eval()
    # Activate DPA4's zero-initialized residual projections in derivative tests.
    generator = torch.Generator().manual_seed(231)
    with torch.no_grad():
        for name, param in model.atomic_model.descriptor.named_parameters():
            if param.ndim >= 2 and (name.endswith(".w") or name.endswith(".weight")):
                if not torch.count_nonzero(param):
                    param.normal_(mean=0.0, std=0.05, generator=generator)
    return model


def test_entrypoint_and_coexistence():
    eps = importlib.metadata.entry_points(group="deepmd.pt_expt")
    assert any(ep.name == "deepmd_dpa4_les" for ep in eps)
    assert BaseModel.get_class_by_type("dpa4_les") is DPA4LESModel
    try:
        legacy_lr_class = BaseModel.get_class_by_type("dp_lr")
    except RuntimeError as error:
        assert "Unknown model type: dp_lr" in str(error)
    else:
        assert legacy_lr_class is not DPA4LESModel
    assert BaseModel.get_class_by_type("dpa4") is not DPA4LESModel


def test_schema_and_native_heads():
    raw = config()
    before = copy.deepcopy(raw)
    model = get_model(normalized(raw))
    assert raw == before
    assert isinstance(model, DPA4LESModel)
    assert model.atomic_model.descriptor.serialize()["type"] in {"dpa4", "sezm", "SeZM"}
    assert model.atomic_model.fitting_net.serialize()["type"] == "sezm_ener"


def test_sr_control_matches_native_dpa4():
    data = config(long_range=False)
    ours = get_model(data).eval()
    data["type"] = "dpa4"
    native = get_model(data).eval()
    coord, atype, cell = frame()
    a, b = ours(coord, atype, box=cell), native(coord, atype, box=cell)
    for key in ("energy", "force", "virial", "atom_energy"):
        torch.testing.assert_close(a[key], b[key], rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("method", ["ewald", "pme", "isolated"])
def test_decomposition_neutrality_and_nonzero_lr(method):
    model = build(method=method)
    coord, atype, cell = frame()
    out = model(coord, atype, box=None if method == "isolated" else cell)
    torch.testing.assert_close(
        out["energy"], out["energy_short_range"] + out["energy_long_range"]
    )
    assert out["force"].shape == coord.shape
    assert out["virial"].shape == (1, 9)
    assert out["charge"].shape == atype.shape
    assert abs(out["charge"].sum().item()) < 1e-12
    assert abs(out["energy_long_range"].item()) > 1e-7
    assert torch.isfinite(out["force"]).all()


def test_coordinate_charge_response_is_nonzero():
    model = build()
    coord, atype, cell = frame()
    shifted = coord.clone()
    shifted[0, 1, 0] += 0.04
    q0 = model(coord, atype, box=cell)["charge"]
    q1 = model(shifted, atype, box=cell)["charge"]
    assert torch.max(torch.abs(q1 - q0)).item() > 1e-8


@pytest.mark.parametrize("method", ["ewald", "pme", "isolated"])
def test_force_and_virial_finite_difference(method):
    model = build(method=method)
    coord, atype, cell = frame()
    box = None if method == "isolated" else cell
    out = model(coord, atype, box=box)
    h = 1e-5
    plus, minus = coord.clone(), coord.clone()
    plus[0, 1, 0] += h
    minus[0, 1, 0] -= h
    fd = -(
        model(plus, atype, box=box)["energy"] - model(minus, atype, box=box)["energy"]
    ) / (2 * h)
    torch.testing.assert_close(
        out["force"][0, 1, 0], fd.squeeze(), rtol=2e-5, atol=2e-7
    )
    strain = torch.zeros(3, 3, dtype=DTYPE)
    strain[0, 1] = strain[1, 0] = h / 2
    plus_s = torch.eye(3, dtype=DTYPE) + strain
    minus_s = torch.eye(3, dtype=DTYPE) - strain
    ep = model(coord @ plus_s.T, atype, box=None if box is None else box @ plus_s.T)[
        "energy"
    ]
    em = model(coord @ minus_s.T, atype, box=None if box is None else box @ minus_s.T)[
        "energy"
    ]
    fd_virial = -(ep - em).squeeze() / (2 * h)
    torch.testing.assert_close(out["virial"][0, 1], fd_virial, rtol=2e-5, atol=2e-7)


def test_force_loss_reaches_charge_head_and_descriptor():
    model = build().train()
    coord, atype, cell = frame()
    out = model(coord, atype, box=cell)
    assert out["force"].requires_grad
    out["force"].square().sum().backward()
    for module in (model.charge_fitting, model.atomic_model.descriptor):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads
        assert all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 1e-12


def test_serialization_and_strict_state_reload(tmp_path):
    model = build()
    coord, atype, cell = frame()
    expected = model(coord, atype, box=cell)
    serialized = model.serialize()
    assert serialized["type"] == "dpa4_les"
    portable = BaseModel.deserialize(copy.deepcopy(serialized)).eval()
    path = tmp_path / "checkpoint.pt"
    torch.save({"config": config(), "state_dict": model.state_dict()}, path)
    saved = torch.load(path, weights_only=True)
    checkpoint = get_model(saved["config"]).eval()
    checkpoint.load_state_dict(saved["state_dict"], strict=True)
    for restored in (portable, checkpoint):
        actual = restored(coord, atype, box=cell)
        for key in ("energy", "force", "virial", "charge", "energy_long_range"):
            torch.testing.assert_close(
                actual[key], expected[key], rtol=1e-11, atol=1e-11
            )


def test_multiframe_flat_inputs_and_charge_constraint():
    model = build()
    coord, atype, cell = frame()
    coord, atype, cell = coord.repeat(2, 1, 1), atype.repeat(2, 1), cell.repeat(2, 1, 1)
    coord[1, 1, 0] += 0.02
    state = torch.tensor([[0.0, 1.0], [1.0, 1.0]], dtype=DTYPE)
    out = model(coord, atype, box=cell, charge_spin=state)
    flat = model(coord.reshape(2, -1), atype, box=cell.reshape(2, 9), charge_spin=state)
    torch.testing.assert_close(out["charge"].sum(-1), state[:, 0], atol=1e-12, rtol=0)
    for key in ("energy", "force", "virial", "charge"):
        torch.testing.assert_close(out[key], flat[key])


def test_translation_and_periodic_wrapping():
    model = build()
    coord, atype, cell = frame()
    translated = coord + torch.tensor([0.27, -0.19, 0.31], dtype=DTYPE)
    translated[:, 1] += cell[:, 0]
    out = model(coord, atype, box=cell)
    moved = model(translated, atype, box=cell)
    for key in ("energy", "force", "virial", "charge"):
        torch.testing.assert_close(out[key], moved[key], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("target", ["descriptor", "fitting_net"])
def test_refuse_incompatible_heads(target):
    data = config()
    data[target]["type"] = "dpa4c" if target == "descriptor" else "ener"
    with pytest.raises(ValueError, match="requires"):
        get_model(data)


def test_refuse_partial_hessian_and_born_and_compression():
    model = build()
    with pytest.raises(NotImplementedError, match="Hessian"):
        model.enable_hessian()
    with pytest.raises(NotImplementedError, match="compression"):
        model.enable_compression()
    model.compute_born = True
    coord, atype, cell = frame()
    with pytest.raises(NotImplementedError, match="one-hop"):
        model(coord, atype, box=cell)


ESTABLISHED_EXAMPLES = (
    "dpa4_les_linear_readout.json",
    "dpa4_les_linear_readout_smoke.json",
    "dpa4c_les_cg_readout.json",
    "dpa4c_les_cg_readout_smoke.json",
    "dpa4c_les_multipole_readout.json",
    "dpa4c_les_multipole_readout_smoke.json",
    "dpa4_polar_bypass.json",
    "dpa4_polar_bypass_smoke.json",
)


@pytest.mark.parametrize("name", ESTABLISHED_EXAMPLES)
def test_established_examples_normalize_and_build(name):
    """Every shipped example must normalize and construct its declared model."""
    path = Path(__file__).parents[1] / "examples" / name
    with path.open() as stream:
        data = json.load(stream)
    out = normalize(update_deepmd_input(data, warning=False))
    assert out["model"]["type"] == data["model"]["type"]
    assert get_model(out["model"]).model_def_script is not None
