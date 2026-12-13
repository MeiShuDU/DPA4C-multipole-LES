"""The radial table must reconstruct the DPA4C uncompressed l=1/l=2 moments."""

import torch
from deepmd.pt_expt.model import get_model
from test_model import frame

from deepmd_dpa4_les._runtime.dpa4c_moments import DPA4CMomentTable
from deepmd_dpa4_les._runtime.neighbors import build_neighbor_graph_fast
from deepmd_dpa4_les.dpa4c_readout import capture_dpa4c_moments


def build_model(descriptor_precision="float64"):
    return get_model(
        {
            "type": "dp_lr_dpa4c_readout",
            "type_map": ["O", "H"],
            "descriptor": {
                "type": "dpa4c",
                "rcut": 4.0,
                "channels": 8,
                "lmax": 2,
                "n_radial": 4,
                "radial_modes": 2,
                "precision": descriptor_precision,
                "seed": 5,
            },
            "fitting_net": {"type": "ener", "neuron": [8], "precision": "float64"},
            "long_range": {
                "charge_net": {"neuron": [8, 4], "precision": "float64"},
                "reciprocal": {"method": "les", "boundary": "periodic"},
            },
            "dpa4c_readout": {
                "architecture": "scalar_gated",
                "neuron": [8],
                "precision": "float64",
            },
        }
    ).eval()


def test_radial_table_matches_descriptor_moments_and_gradient():
    torch.manual_seed(12)
    model = build_model()
    descriptor = model.atomic_model.descriptor
    coord, atype, cell = frame()
    coord = coord.clone().requires_grad_(True)
    graph = build_neighbor_graph_fast(
        coord, atype, cell, descriptor.get_rcut(), method="dense"
    )

    with capture_dpa4c_moments(descriptor) as capture:
        scalar, rot_mat = descriptor.call_graph(graph, atype.reshape(-1))
    expected = capture["moments"]
    table = DPA4CMomentTable(descriptor, radial_stride=0.01)
    actual = table(graph, atype.reshape(-1))

    start = descriptor.degree_offsets[1]
    torch.testing.assert_close(
        actual[:, start:], expected[:, start:], atol=2e-7, rtol=2e-6
    )
    assert torch.isfinite(scalar).all()
    assert rot_mat is None

    weight = torch.randn_like(actual[:, start:])
    expected_gradient = torch.autograd.grad(
        (expected[:, start:] * weight).sum(), coord, retain_graph=True
    )[0]
    actual_gradient = torch.autograd.grad((actual[:, start:] * weight).sum(), coord)[0]
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=2e-5, rtol=3e-4)


def test_table_cache_tracks_condition_and_device():
    model = build_model()
    descriptor = model.atomic_model.descriptor
    table = DPA4CMomentTable(descriptor, radial_stride=0.02)
    table.ensure()
    first = table.table
    table.ensure()
    assert table.table is first
    table.ensure((0.0, 1.0))
    assert table.table is not first


def test_moment_table_is_runtime_cache_not_checkpoint_state():
    model = build_model()
    descriptor = model.atomic_model.descriptor
    before = {
        name: value.detach().clone() for name, value in model.state_dict().items()
    }
    table = DPA4CMomentTable(descriptor, radial_stride=0.02)
    table.ensure()
    after = model.state_dict()
    assert set(before) == set(after)
    for name, value in before.items():
        torch.testing.assert_close(after[name], value, rtol=0, atol=0)
