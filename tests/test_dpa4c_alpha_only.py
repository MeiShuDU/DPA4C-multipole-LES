"""只读极化率路径必须与完整 LES 一致，并避免调用无关模块。"""

import pytest
import torch
from deepmd.pt_expt.model import get_model
from test_model import frame


@pytest.mark.parametrize("architecture", ["scalar_gated", "cg_mlp"])
def test_alpha_only_matches_full_and_skips_energy_charge_les(architecture, monkeypatch):
    cfg = {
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
        "fitting_net": {"type": "ener", "neuron": [8, 8], "precision": "float64"},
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
            "polarizability_scale": 0.03,
        },
    }
    m = get_model(cfg).eval()
    r, t, b = frame()
    full = m(r, t, box=b)

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "alpha-only path called energy, charge, LES or dipole head"
        )

    for module in [m.atomic_model.fitting_net, m.charge_fitting, m.long_range_energy]:
        monkeypatch.setattr(module, "forward", forbidden)
        if hasattr(module, "call_graph"):
            monkeypatch.setattr(module, "call_graph", forbidden)
    if architecture == "cg_mlp":
        monkeypatch.setattr(m.dpa4c_readout.output_vector, "forward", forbidden)
    out = m.forward_polarizability(r, t, b, neighbor_method="dense")
    assert set(out) == {"polar", "global_polar"}
    assert not out["polar"].requires_grad
    torch.testing.assert_close(
        out["polar"], full["atomic_polarizability"], rtol=1e-10, atol=1e-12
    )
    torch.testing.assert_close(
        out["global_polar"], full["polarizability"], rtol=1e-10, atol=1e-12
    )
    batch = m.forward_polarizability(
        r.repeat(2, 1, 1), t.repeat(2, 1), b.repeat(2, 1, 1), neighbor_method="dense"
    )
    torch.testing.assert_close(
        batch["global_polar"], out["global_polar"].repeat(2, 1, 1)
    )
    m.train()
    with pytest.raises(RuntimeError, match="eval-only"):
        m.forward_polarizability(r, t, b)
