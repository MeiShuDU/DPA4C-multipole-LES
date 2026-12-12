"""Audit regression tests for the runtime-only graph tensor interface."""

import numpy as np
import pytest
import torch
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.model import BaseModel
from test_model import DTYPE, frame, normalized
from test_native_tensor import activate_backbone, native_config

from deepmd_dpa4_les._runtime.neighbors import build_neighbor_graph_fast
from deepmd_dpa4_les.l2_fitting import DPA4L2PolarFitting, l2_to_cartesian
from deepmd_dpa4_les.tensor_features import install_tensor_feature_patch


def l2_config():
    config = native_config()
    config["descriptor"].update(lmax=2, mmax=2, random_gamma=False)
    config["long_range"]["tensor_fitting"]["polarizability"]["representation"] = (
        "explicit_l2"
    )
    return normalized(config)


def rotation(seed):
    result, _ = torch.linalg.qr(
        torch.randn(3, 3, dtype=DTYPE, generator=torch.Generator().manual_seed(seed))
    )
    assert torch.linalg.det(result) > 0
    return result


def graph_features(descriptor, coord, atype, cell):
    graph = build_neighbor_graph_fast(coord, atype, cell, descriptor.get_rcut())
    return descriptor.call_graph_with_tensor_features(graph, atype.flatten())


@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_named_interface_defaults_shapes_dtype_and_parameter_gradient(precision):
    data = l2_config()
    data["descriptor"]["precision"] = precision
    model = activate_backbone(get_model(data))
    descriptor = model.atomic_model.descriptor
    original = descriptor._run_graph
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    descriptor._run_graph = count
    r, t, cell = frame()
    features = graph_features(descriptor, r, t, cell)
    assert len(calls) == 1
    assert features.scalar.shape == (6, 8)
    assert features.vector.shape == (6, 8, 3)
    assert features.tensor_l2.shape == (6, 8, 5)
    assert features.scalar.dtype == features.vector.dtype == features.tensor_l2.dtype
    graph = build_neighbor_graph_fast(r, t, cell, descriptor.get_rcut())
    plain, none = descriptor.call_graph(graph, t.flatten())
    assert none is None
    torch.testing.assert_close(plain, features.scalar, rtol=0, atol=0)
    legacy, vector = descriptor.call_graph(graph, t.flatten(), return_vector_basis=True)
    torch.testing.assert_close(legacy, plain, rtol=0, atol=0)
    torch.testing.assert_close(vector, features.vector, rtol=0, atol=0)
    (features.vector.square().sum() + features.tensor_l2.square().sum()).backward()
    grads = [p.grad for p in descriptor.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert sum(float(g.abs().sum()) for g in grads) > 0
    install_tensor_feature_patch()
    assert descriptor.call_graph.__func__._les_tensor_patch


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_general_rotations_verify_backend_specific_l1_and_l2_maps(seed):
    model = activate_backbone(get_model(l2_config())).eval()
    d = model.atomic_model.descriptor
    r, t, cell = frame()
    R = rotation(seed)
    x = graph_features(d, r, t, cell)
    y = graph_features(d, r @ R.T, t, cell @ R.T)
    torch.testing.assert_close(y.scalar, x.scalar, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(y.vector, x.vector @ R.T, rtol=1e-9, atol=1e-11)
    a, b = l2_to_cartesian(x.tensor_l2), l2_to_cartesian(y.tensor_l2)
    torch.testing.assert_close(b, R @ a @ R.T, rtol=1e-9, atol=1e-11)
    torch.testing.assert_close(a, a.transpose(-1, -2), rtol=0, atol=0)
    torch.testing.assert_close(
        a.diagonal(dim1=-2, dim2=-1).sum(-1),
        torch.zeros_like(a[..., 0, 0]),
        atol=1e-14,
        rtol=0,
    )


@pytest.mark.parametrize("positive", [False, True])
def test_l2_model_single_trunk_rotation_serialization_and_force_loss(positive):
    cfg = l2_config()
    cfg["long_range"]["tensor_fitting"]["polarizability"]["positive_definite"] = (
        positive
    )
    model = activate_backbone(get_model(cfg)).train()
    assert isinstance(model.alpha_fitting, DPA4L2PolarFitting)
    r, t, cell = frame()
    calls = []
    d = model.atomic_model.descriptor
    original = d._run_graph

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    d._run_graph = count
    out = model(r, t, box=cell)
    assert len(calls) == 1
    del d._run_graph
    assert "call_graph" not in d.__dict__
    assert out["polarizability"].abs().max() > 0
    if positive:
        assert torch.linalg.eigvalsh(out["polarizability"]).min() >= 1e-6 - 1e-12
    out["force"].square().sum().backward()
    for module in (
        d,
        model.alpha_fitting,
        model.multipole_fitting,
        model.charge_fitting,
    ):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0
    model.eval()
    out = model(r, t, box=cell)
    R = rotation(19)
    rotated = model(r @ R.T, t, box=cell @ R.T)
    torch.testing.assert_close(rotated["energy"], out["energy"], rtol=1e-8, atol=1e-10)
    torch.testing.assert_close(
        rotated["force"], out["force"] @ R.T, rtol=1e-8, atol=1e-10
    )
    torch.testing.assert_close(
        rotated["polarizability"],
        R @ out["polarizability"] @ R.T,
        rtol=1e-9,
        atol=1e-11,
    )
    replica = BaseModel.deserialize(model.serialize()).eval()
    rebuilt = get_model(cfg).eval()
    rebuilt.load_state_dict(model.state_dict(), strict=True)
    for loaded in (replica, rebuilt):
        prediction = loaded(r, t, box=cell)
        for key in ("energy", "force", "polarizability", "dipole"):
            torch.testing.assert_close(prediction[key], out[key], rtol=0, atol=0)


def test_low_degree_errors_and_context_cleanup():
    cfg = l2_config()
    cfg["descriptor"].update(lmax=1, mmax=1)
    with pytest.raises(ValueError, match="lmax >= 2"):
        get_model(cfg)
    model = activate_backbone(get_model(native_config())).eval()
    r, t, cell = frame()
    with pytest.raises(ValueError, match="lmax >= 2"):
        graph_features(model.atomic_model.descriptor, r, t, cell)
    d = model.atomic_model.descriptor
    with pytest.raises(RuntimeError, match="deliberate"):
        with model._tensor_basis_context():
            raise RuntimeError("deliberate")
    assert "call_graph" not in d.__dict__


def test_numpy_l2_matches_torch():
    from deepmd.dpmodel.descriptor.dpa4 import DescrptDPA4
    from deepmd.dpmodel.utils.neighbor_graph import NeighborGraph

    model = activate_backbone(get_model(l2_config())).eval()
    d = model.atomic_model.descriptor
    r, t, cell = frame()
    g = build_neighbor_graph_fast(r, t, cell, d.get_rcut())
    x = d.call_graph_with_tensor_features(g, t.flatten())
    nd = DescrptDPA4.deserialize(d.serialize())
    ng = NeighborGraph(
        **{
            key: value.detach().numpy() if isinstance(value, torch.Tensor) else value
            for key in g.__dataclass_fields__
            for value in [getattr(g, key)]
        }
    )
    y = nd.call_graph_with_tensor_features(ng, t.flatten().numpy())
    for key in ("scalar", "vector", "tensor_l2"):
        np.testing.assert_allclose(
            getattr(y, key), getattr(x, key).detach().numpy(), rtol=1e-10, atol=1e-10
        )


def test_l2_force_finite_difference_and_fallback():
    model = activate_backbone(get_model(l2_config())).eval()
    r, t, cell = frame()
    out = model(r, t, box=cell)
    fallback = model._long_range(r, t, cell, None, False)
    torch.testing.assert_close(fallback["energy"], out["energy_long_range"])
    torch.testing.assert_close(fallback["polarizability"], out["polarizability"])
    delta = torch.zeros_like(r)
    delta[0, 1, 0] = 1e-5
    fd = (
        -(
            model(r + delta, t, box=cell)["energy"]
            - model(r - delta, t, box=cell)["energy"]
        )
        / 2e-5
    )
    torch.testing.assert_close(
        fd.flatten(), out["force"][0, 1, 0].reshape(1), rtol=1e-5, atol=1e-7
    )
