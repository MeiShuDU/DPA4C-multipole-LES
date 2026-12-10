"""Algebra, real-MACE parity and full DPA4/LES integration of linear heads."""

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.model import BaseModel
from test_model import DTYPE, frame, normalized
from test_native_tensor import activate_backbone, native_config
from test_tensor_features import graph_features, rotation

from deepmd_dpa4_les.l2_fitting import dpmodel_stf_basis
from deepmd_dpa4_les.linear_fitting import (
    DPA4L1LinearDipoleFitting,
    DPA4LinearPolarFitting,
)
from deepmd_dpa4_les.native_tensor import ALPHA_VOLUME_FACTOR, evaluate_native_head


def linear_config(representation="mace_linear"):
    data = native_config()
    data["descriptor"].update(lmax=2, mmax=2, random_gamma=False)
    data["long_range"]["tensor_fitting"] = {
        "dipole": {
            "representation": "equivariant_linear",
            "precision": "float64",
            "seed": 17,
        },
        "polarizability": {
            "representation": representation,
            "precision": "float64",
            "seed": 19,
            "output_scale": 0.01,
        },
    }
    return normalized(data)


def heads(c=8, positive_weights=False):
    return (
        DPA4L1LinearDipoleFitting(channels=c, seed=17),
        DPA4LinearPolarFitting(
            channels=c,
            representation="mace_linear",
            seed=19,
            alpha_1o_linear_w_pos=positive_weights,
        ),
    )


def random_features(c=8):
    generator = torch.Generator().manual_seed(616)
    return [
        torch.randn(*shape, dtype=DTYPE, generator=generator)
        for shape in ((9, c), (9, c, 3), (9, c, 5))
    ]


@pytest.mark.parametrize("positive_weights", [False, True])
@pytest.mark.parametrize("feature_source", ["random", "dpa4"])
def test_real_mace_same_features_weights_outputs_and_input_gradients(
    tmp_path, feature_source, positive_weights
):
    python = os.environ.get(
        "MACE_REFERENCE_PYTHON", "/root/miniconda3/envs/deepmd-les-multipole/bin/python"
    )
    source = os.environ.get("MACE_SOURCE", "/root/app/mace")
    if not Path(python).exists() or not Path(source, "mace").is_dir():
        pytest.skip("Set MACE_REFERENCE_PYTHON and MACE_SOURCE for real-MACE parity")
    dipole, alpha = heads(positive_weights=positive_weights)
    if feature_source == "random":
        s, v, t = random_features()
    else:
        model = activate_backbone(get_model(linear_config())).eval()
        r, types, cell = frame()
        features = graph_features(model.atomic_model.descriptor, r, types, cell)
        s, v, t = [
            getattr(features, key).detach() for key in ("scalar", "vector", "tensor_l2")
        ]
    s, v, t = [x.requires_grad_(True) for x in (s, v, t)]
    arrays = {
        key: value.detach().numpy()
        for key, value in zip(("scalar", "vector", "tensor_l2"), (s, v, t), strict=True)
    }
    arrays["dpmodel_basis"] = dpmodel_stf_basis(s).numpy()
    arrays["positive_weights"] = np.asarray(positive_weights)
    for prefix, head in (("dipole", dipole), ("alpha", alpha)):
        arrays.update(
            {
                prefix + "." + key: value.detach().numpy()
                for key, value in head.state_dict().items()
            }
        )
    src, dst = tmp_path / "inputs.npz", tmp_path / "mace_outputs.npz"
    np.savez(src, **arrays)
    env = dict(
        os.environ,
        PYTHONPATH=source,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    result = subprocess.run(
        [
            python,
            str(Path(__file__).with_name("mace_linear_reference.py")),
            str(src),
            str(dst),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    reference = np.load(dst)
    types = torch.zeros(len(s), dtype=torch.long)
    u = dipole.call_graph(s, types, vector=v)["dipole"]
    parts = alpha.components(s, vector=v, tensor_l2=t)
    a = alpha.call_graph(s, types, vector=v, tensor_l2=t)["polarizability"]
    actual = dict(dipole=u, alpha=a, **parts)
    grads = torch.autograd.grad(u.square().sum() + a.square().sum(), (s, v, t))
    actual.update(
        {
            "grad_" + key: value
            for key, value in zip(("scalar", "vector", "tensor_l2"), grads, strict=True)
        }
    )
    errors = {}
    for key, value in actual.items():
        errors[key] = float(np.abs(value.detach().numpy() - reference[key]).max())
        np.testing.assert_allclose(
            value.detach().numpy(), reference[key], rtol=2e-11, atol=2e-12, err_msg=key
        )
    print(
        "MACE parity "
        + json.dumps(
            dict(
                feature_source=feature_source,
                positive_weights=positive_weights,
                max_absolute_errors=errors,
            ),
            sort_keys=True,
        )
    )


@pytest.mark.parametrize("representation", ["equivariant_linear_l2", "mace_linear"])
@pytest.mark.parametrize("seed", [0, 2, 4])
def test_integrated_rotations_and_single_trunk(representation, seed):
    model = activate_backbone(get_model(linear_config(representation))).eval()
    descriptor = model.atomic_model.descriptor
    original = descriptor._run_graph
    calls = []

    def count(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    descriptor._run_graph = count
    r, types, cell = frame()
    out = model(r, types, box=cell)
    assert len(calls) == 1
    del descriptor._run_graph
    assert "call_graph" not in descriptor.__dict__
    R = rotation(seed)
    rotated = model(r @ R.T, types, box=cell @ R.T)
    for key in ("permanent_dipole", "induced_dipole", "dipole", "force"):
        torch.testing.assert_close(rotated[key], out[key] @ R.T, rtol=2e-9, atol=2e-10)
    torch.testing.assert_close(rotated["energy"], out["energy"], rtol=1e-9, atol=1e-10)
    torch.testing.assert_close(
        rotated["polarizability"],
        R @ out["polarizability"] @ R.T,
        rtol=2e-9,
        atol=2e-10,
    )
    torch.testing.assert_close(
        out["polarizability"], out["polarizability"].transpose(-1, -2)
    )
    torch.testing.assert_close(
        out["dipole"], out["permanent_dipole"] + out["induced_dipole"]
    )
    torch.testing.assert_close(
        out["polarizability_volume"], out["global_polarizability"] * ALPHA_VOLUME_FACTOR
    )
    assert out["permanent_dipole"].abs().max() > 0
    assert out["induced_dipole"].abs().max() > 0
    assert out["polarizability"].abs().max() > 0
    expected = {
        **{
            key: out[key] @ R.T
            for key in ("permanent_dipole", "induced_dipole", "dipole", "force")
        },
        "energy": out["energy"],
        "polarizability": R @ out["polarizability"] @ R.T,
    }
    errors = {
        key: float((rotated[key] - value).detach().abs().max())
        for key, value in expected.items()
    }
    print(
        "Integrated rotation "
        + json.dumps(
            dict(
                representation=representation,
                seed=seed,
                max_absolute_errors=errors,
            ),
            sort_keys=True,
        )
    )


@pytest.mark.xfail(
    strict=True,
    reason="DPA4 activated trunk is SO(3)-equivariant, not certified parity-pure O(3)",
)
def test_backbone_improper_rotation_known_limitation():
    """Keep the measured upstream parity limitation visible in the smoke suite."""
    model = activate_backbone(get_model(linear_config())).eval()
    r, types, cell = frame()
    descriptor = model.atomic_model.descriptor
    before = graph_features(descriptor, r, types, cell)
    R = -rotation(0)
    # 反演晶格基矢不改变周期晶格，保持输入晶胞为右手系。
    box = (-cell) @ R.T
    assert torch.linalg.det(box).item() > 0
    after = graph_features(descriptor, r @ R.T, types, box)
    torch.testing.assert_close(after.vector, before.vector @ R.T, rtol=2e-9, atol=2e-10)


@pytest.mark.parametrize("seed", [1, 7])
def test_heads_o3_equivariance_including_inversion(seed):
    u, a = heads()
    s, v, t = random_features()
    R = -rotation(seed)
    B = dpmodel_stf_basis(s)
    T = torch.einsum("nck,kij->ncij", t, B)
    rotated_t = torch.einsum("ncij,kij->nck", R @ T @ R.T, B)
    types = torch.zeros(len(s), dtype=torch.long)
    before_u = u.call_graph(s, types, vector=v)["dipole"]
    after_u = u.call_graph(s, types, vector=v @ R.T)["dipole"]
    torch.testing.assert_close(after_u, before_u @ R.T, rtol=1e-12, atol=1e-12)
    before_a = a.components(s, vector=v, tensor_l2=t)
    after_a = a.components(s, vector=v @ R.T, tensor_l2=rotated_t)
    for key in before_a:
        torch.testing.assert_close(
            after_a[key], R @ before_a[key] @ R.T, rtol=1e-12, atol=1e-12
        )


@pytest.mark.parametrize("representation", ["equivariant_linear_l2", "mace_linear"])
@pytest.mark.parametrize("loss_key", ["energy", "force"])
@pytest.mark.parametrize("precision", ["float32", "float64"])
def test_training_gradients_and_optimizer_step(representation, loss_key, precision):
    cfg = linear_config(representation)
    cfg["descriptor"]["precision"] = precision
    for head in cfg["long_range"]["tensor_fitting"].values():
        head["precision"] = precision
    model = activate_backbone(get_model(cfg)).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-5)
    r, types, cell = frame()
    out = model(r, types, box=cell)
    out[loss_key].square().sum().backward()
    for module in (
        model.multipole_fitting,
        model.alpha_fitting,
        model.atomic_model.descriptor,
    ):
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0
        if module is not model.atomic_model.descriptor:
            assert all(
                p.grad is not None and p.grad.abs().max() > 0
                for p in module.parameters()
            )
    optimizer.step()
    assert torch.isfinite(model(r, types, box=cell)["energy"]).all()


@pytest.mark.parametrize("representation", ["equivariant_linear_l2", "mace_linear"])
def test_serialization_strict_reload_fallback_force_fd_and_induction(
    representation, tmp_path
):
    cfg = linear_config(representation)
    model = activate_backbone(get_model(cfg)).eval()
    r, types, cell = frame()
    out = model(r, types, box=cell)
    portable = BaseModel.deserialize(model.serialize()).eval()
    torch.save(model.state_dict(), tmp_path / "checkpoint.pt")
    rebuilt = get_model(cfg).eval()
    rebuilt.load_state_dict(
        torch.load(tmp_path / "checkpoint.pt", weights_only=True), strict=True
    )
    for replica in (portable, rebuilt):
        actual = replica(r, types, box=cell)
        for key in (
            "energy",
            "force",
            "permanent_dipole",
            "induced_dipole",
            "polarizability",
        ):
            torch.testing.assert_close(actual[key], out[key], rtol=0, atol=0)
    fallback = model._long_range(r, types, cell, None, False)
    torch.testing.assert_close(fallback["energy"], out["energy_long_range"])
    for key in ("permanent_dipole", "polarizability"):
        torch.testing.assert_close(fallback[key], out[key])
    delta = torch.zeros_like(r)
    delta[0, 1, 0] = 1e-5
    fd = (
        -(
            model(r + delta, types, box=cell)["energy"]
            - model(r - delta, types, box=cell)["energy"]
        )
        / 2e-5
    )
    torch.testing.assert_close(
        fd.flatten(), out["force"][0, 1, 0].reshape(1), rtol=2e-5, atol=1e-7
    )
    model.set_induction_enabled(False)
    disabled = model(r, types, box=cell)
    assert disabled["induced_dipole"].count_nonzero() == 0
    torch.testing.assert_close(disabled["dipole"], disabled["permanent_dipole"])
    model.set_induction_enabled(True)
    torch.testing.assert_close(model(r, types, box=cell)["energy"], out["energy"])


@pytest.mark.parametrize("positive_definite", [False, True])
def test_mask_scale_type_exclusion_and_bias(positive_definite):
    u, a = heads()
    a.exclude_types = [1]
    u.exclude_types = [1]
    s, v, t = [x[:4] for x in random_features()]
    types = torch.tensor([0, 1, -1, 0])
    mask = torch.tensor([True, True, True, False])
    for key, head in (("dipole", u), ("polarizability", a)):
        kwargs = dict(
            vector=v,
            tensor_l2=t,
            positive_definite=positive_definite and key == "polarizability",
        )
        actual = evaluate_native_head(head, s, types, v, mask, 0.01, key, **kwargs)
        assert actual[0].abs().max() > 0
        assert actual[1:].count_nonzero() == 0
        raw = head.call_graph(
            s, types, vector=v, **({"tensor_l2": t} if key == "polarizability" else {})
        )[key]
        expected = 0.01 * raw[0]
        if positive_definite and key == "polarizability":
            expected = 0.01 * raw[0] @ raw[0].T + 1e-6 * torch.eye(3, dtype=DTYPE)
        torch.testing.assert_close(actual[0], expected)


@pytest.mark.parametrize(
    "field,value",
    [("neuron", [32, 16]), ("activation_function", "silu"), ("resnet_dt", False)],
)
def test_reject_mlp_options(field, value):
    cfg = linear_config()
    cfg["long_range"]["tensor_fitting"]["dipole"][field] = value
    with pytest.raises(ValueError, match="MLP-only"):
        get_model(cfg)


def test_degree_errors_and_direct_trace_normalization():
    cfg = linear_config()
    cfg["descriptor"].update(lmax=1, mmax=1)
    with pytest.raises(ValueError, match="lmax >= 2"):
        get_model(cfg)
    a = DPA4LinearPolarFitting(channels=8, scalar_bias=True)
    s, v, t = random_features()
    parts = a.components(s, tensor_l2=t)
    trace = sum(parts.values()).diagonal(dim1=-2, dim2=-1).sum(-1)
    expected = (s @ a.scalar_weight) * (3 / 8) ** 0.5 + 3 * a.scalar_bias
    torch.testing.assert_close(trace, expected)


@pytest.mark.parametrize("irreps", ["0e", "1o", "2e", "0e+1o", "0e+2e"])
def test_mace_branch_selection_and_batched_inference(irreps):
    cfg = linear_config()
    cfg["long_range"]["tensor_fitting"]["dipole"]["enabled"] = False
    cfg["long_range"]["tensor_fitting"]["polarizability"]["alpha_irreps"] = irreps
    if "2e" not in irreps:
        cfg["descriptor"].update(lmax=1, mmax=1)
    model = activate_backbone(get_model(cfg)).eval()
    r, types, cell = frame()
    single = model(r, types, box=cell)
    batched = model(r.repeat(2, 1, 1), types.repeat(2, 1), box=cell.repeat(2, 1, 1))
    for key in ("energy", "force", "polarizability", "induced_dipole"):
        torch.testing.assert_close(
            batched[key], single[key].repeat(2, *([1] * (single[key].ndim - 1)))
        )
    assert single["permanent_dipole"].count_nonzero() == 0
    assert single["polarizability"].abs().max() > 0
    assert model.alpha_fitting.needs_vector == ("1o" in irreps)
    assert model.alpha_fitting.needs_tensor_l2 == ("2e" in irreps)


def test_linear_example_validates_and_builds():
    path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "dpa4_les_linear_readout.json"
    )
    cfg = normalized(json.loads(path.read_text())["model"])
    model = get_model(cfg)
    assert isinstance(model.multipole_fitting, DPA4L1LinearDipoleFitting)
    assert isinstance(model.alpha_fitting, DPA4LinearPolarFitting)
    assert model.alpha_fitting.representation == "mace_linear"
