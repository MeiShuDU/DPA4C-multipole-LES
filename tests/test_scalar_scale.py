"""Keep charge normalization identical in scalar and multipole controls."""

import copy

import pytest
import torch
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.model import BaseModel
from test_model import config, frame, normalized


@pytest.mark.parametrize(
    "kind", ["dpa4_les_scalar", "dpa4_les_multipole", "dp_lr_dpa4c_readout"]
)
def test_scalar_charge_scale_and_roundtrip(kind):
    raw = config()
    if kind == "dpa4_les_multipole":
        raw["long_range"]["reciprocal"] = {
            "method": "les", "dl": 2.0, "sigma": 1.0
        }
    elif kind == "dp_lr_dpa4c_readout":
        raw["type"] = kind
        raw["descriptor"] = {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "radial_modes": 2,
            "precision": "float64",
            "seed": 1,
        }
        raw["fitting_net"] = {"neuron": [16, 16], "precision": "float64", "seed": 1}
        raw["long_range"]["reciprocal"] = {
            "method": "les", "dl": 2.0, "sigma": 1.0
        }
        raw["dpa4c_readout"] = {"architecture": "scalar_gated", "neuron": [8]}
    unit = get_model(normalized(raw)).eval()
    raw["long_range"]["charge_scale"] = 0.1
    params = normalized(raw)
    scaled = get_model(params).eval()
    scaled.load_state_dict(unit.state_dict(), strict=True)
    coord, atype, cell = frame()
    reference, actual = unit(coord, atype, box=cell), scaled(coord, atype, box=cell)
    charge_scale_power = 0.1 if kind == "dpa4_les_scalar" else 0.01
    torch.testing.assert_close(
        actual["charge"], reference["charge"] * charge_scale_power
    )
    if kind == "dpa4_les_scalar":
        torch.testing.assert_close(
            actual["energy_long_range"], reference["energy_long_range"] * 0.01
        )
    else:
        assert torch.isfinite(actual["energy_long_range"]).all()
        assert not torch.allclose(
            actual["energy_long_range"], reference["energy_long_range"]
        )
    torch.testing.assert_close(
        actual["energy_short_range"], reference["energy_short_range"]
    )
    assert abs(actual["charge"].sum().item()) < 1e-12
    portable = BaseModel.deserialize(copy.deepcopy(scaled.serialize())).eval()
    portable.load_state_dict(scaled.state_dict(), strict=True)
    restored = get_model(params).eval()
    restored.load_state_dict(scaled.state_dict(), strict=True)
    for model in (portable, restored):
        result = model(coord, atype, box=cell)
        for key in ("charge", "energy", "force", "virial"):
            torch.testing.assert_close(result[key], actual[key], rtol=1e-10, atol=1e-10)
    charged = scaled(
        coord,
        atype,
        box=cell,
        charge_spin=torch.tensor([[1.0, 1.0]], dtype=coord.dtype),
    )
    torch.testing.assert_close(
        charged["charge"].sum(), torch.tensor(1.0, dtype=coord.dtype)
    )
    scaled.train()
    result = scaled(coord, atype, box=cell)
    result["force"].square().sum().backward()
    for module in (scaled.atomic_model.descriptor, scaled.charge_fitting):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(g.abs().sum().item() for g in grads) > 0
