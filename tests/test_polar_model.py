"""独立极化率模型的训练、周期推理和旁路契约验证。"""

import json
import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from deepmd.dpmodel.utils.nlist import extend_input_and_build_neighbor_list
from deepmd.pt_expt.loss.tensor import TensorLoss
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.model.model import BaseModel
from deepmd.pt_expt.train.wrapper import ModelWrapper
from deepmd.utils.argcheck import normalize
from deepmd.utils.compat import update_deepmd_input
from test_model import frame
from test_native_tensor import activate_backbone


def config():
    return {
        "model": {
            "type": "dpa4_polar",
            "type_map": ["O", "H"],
            "atom_exclude_types": [1],
            "data_stat_nbatch": 1,
            "descriptor": {
                "type": "dpa4",
                "sel": 20,
                "rcut": 4.0,
                "channels": 8,
                "n_radial": 4,
                "lmax": 2,
                "mmax": 2,
                "n_blocks": 1,
                "precision": "float64",
                "seed": 1,
                "random_gamma": False,
            },
            "fitting_net": {"type": "dpa4_polar", "precision": "float64", "seed": 19},
        },
        "learning_rate": {
            "type": "exp",
            "start_lr": 1e-3,
            "stop_lr": 1e-4,
            "decay_steps": 3,
        },
        "loss": {"type": "tensor", "pref": 0.0, "pref_atomic": 1.0},
        "training": {
            "training_data": {"systems": ["data"], "batch_size": 1},
            "validation_data": {"systems": ["data"], "batch_size": 1, "numb_btch": 1},
            "numb_steps": 3,
            "disp_freq": 1,
            "save_freq": 1,
            "save_ckpt": "model.ckpt",
            "seed": 17,
        },
    }


def model():
    cfg = normalize(update_deepmd_input(config(), warning=False))["model"]
    result = activate_backbone(get_model(cfg)).eval()
    # 非各向同性的固定统计也必须只贡献其迹，不能引入坐标轴偏置。
    bias = result.atomic_model.out_bias
    with torch.no_grad():
        bias[0, 0, :9] = torch.tensor(
            [1.0, 0.2, 0.3, 0.2, 2.0, 0.4, 0.3, 0.4, 3.0], dtype=bias.dtype
        )
        result.get_fitting_net().type_bias[0] = -0.25
    return result


def test_covariance_masks_periodicity_batch_and_serialization():
    m = model()
    r, t, b = frame()
    out = m(r, t, b)
    assert set(out) == {"polar", "global_polar", "mask"}
    assert not any(
        "energy" in name or "charge" in name or "long_range" in name
        for name, _ in m.named_modules()
    )
    torch.testing.assert_close(
        out["polar"], out["polar"].transpose(-1, -2), rtol=0, atol=1e-14
    )
    torch.testing.assert_close(out["global_polar"], out["polar"].sum(1))
    assert torch.count_nonzero(out["polar"][t == 1]) == 0
    torch.testing.assert_close(out["mask"], (t == 0).to(out["mask"].dtype))
    rotation, _ = torch.linalg.qr(
        torch.randn(3, 3, dtype=r.dtype, generator=torch.Generator().manual_seed(5))
    )
    if torch.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    rotated = m(r @ rotation.T, t, b @ rotation.T)
    torch.testing.assert_close(
        rotated["polar"], rotation @ out["polar"] @ rotation.T, rtol=1e-8, atol=1e-10
    )
    # 输出被排除的 H 仍然必须参与 O 的局部环境表征。
    perturbed = r.clone()
    perturbed[:, 1, 0] += 0.15
    assert not torch.allclose(m(perturbed, t, b)["polar"][:, 0], out["polar"][:, 0])
    # 虚拟原子不能贡献总张量，也不能改变原有原子的预测。
    padded_r = torch.cat([r, torch.zeros(1, 1, 3, dtype=r.dtype)], dim=1)
    padded_t = torch.cat([t, torch.full((1, 1), -1, dtype=t.dtype)], dim=1)
    padded = m(padded_r, padded_t, b)
    torch.testing.assert_close(
        padded["polar"][:, :6], out["polar"], rtol=1e-9, atol=1e-11
    )
    assert torch.count_nonzero(padded["polar"][:, 6]) == 0
    torch.testing.assert_close(padded["global_polar"], out["global_polar"])
    perm = torch.tensor([2, 0, 5, 3, 1, 4])
    torch.testing.assert_close(
        m(r[:, perm], t[:, perm], b)["polar"],
        out["polar"][:, perm],
        rtol=1e-9,
        atol=1e-11,
    )
    shifted = r.clone()
    shifted[:, 0] += b[:, 0]
    torch.testing.assert_close(
        m(shifted, t, b)["polar"], out["polar"], rtol=1e-9, atol=1e-11
    )
    batch = m(torch.cat([r, r + 0.2]), t.repeat(2, 1), b.repeat(2, 1, 1))
    torch.testing.assert_close(
        batch["polar"], out["polar"].repeat(2, 1, 1, 1), rtol=1e-9, atol=1e-11
    )
    restored = BaseModel.deserialize(m.serialize()).eval()
    torch.testing.assert_close(
        restored(r, t, b)["polar"], out["polar"], rtol=1e-12, atol=1e-12
    )
    with torch.no_grad():
        torch.testing.assert_close(m(r, t, b)["polar"], out["polar"])
    # 标准 lower 的坐标、幽灵原子映射和批量行为必须与普通入口一致。
    ec, et, mapping, nlist = extend_input_and_build_neighbor_list(
        r, t, m.get_rcut(), m.get_sel(), mixed_types=True, box=b
    )
    lower = m.forward_lower(ec, et, nlist, mapping)
    torch.testing.assert_close(lower["polar"], out["polar"], rtol=1e-9, atol=1e-11)
    graph = m.call_common(r, t, b, neighbor_graph_method="dense")
    torch.testing.assert_close(
        graph["polarizability"], out["polar"], rtol=1e-9, atol=1e-11
    )


def test_native_tensor_loss_backbone_gradient_and_strict_checkpoint(tmp_path):
    m = model().train()
    r, t, b = frame()
    before = m(r, t, b)
    loss_fn = TensorLoss(
        tensor_name="polar",
        tensor_size=9,
        label_name="polarizability",
        pref=0.0,
        pref_atomic=1.0,
    )
    labels = {
        "atom_polarizability": torch.zeros(1, 6, 9, dtype=r.dtype),
        "find_atom_polarizability": 1.0,
    }
    loss, metrics = loss_fn.call(1e-3, 6, before, labels)
    loss.backward()
    for module in [m.get_descriptor(), m.get_fitting_net()]:
        grads = [p.grad for p in module.parameters() if p.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        assert sum(float(g.abs().sum()) for g in grads) > 0
    assert "rmse_local_polar" in metrics
    wrapper = ModelWrapper(m, model_params=config()["model"])
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": wrapper.state_dict()}, path)
    state = torch.load(path, weights_only=True)["model"]
    restored = ModelWrapper(get_model(state["_extra_state"]["model_params"]))
    restored.load_state_dict(state, strict=True)
    torch.testing.assert_close(
        restored.model["Default"](r, t, b)["polar"],
        before["polar"],
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize(
    "key,value", [("long_range", {}), ("spin", {}), ("modifier", {})]
)
def test_reject_energy_extensions(key, value):
    cfg = config()["model"]
    cfg[key] = value
    with pytest.raises(ValueError, match=key):
        get_model(cfg)


def test_native_cli_trains_and_restarts_without_ef_labels(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    (data / "type.raw").write_text("0 1 1 0 1 1\n")
    (data / "type_map.raw").write_text("O\nH\n")
    ds = data / "set.000"
    ds.mkdir()
    r, t, b = frame()
    coords = np.concatenate([r.numpy(), (r + 0.01).numpy()])
    alpha = np.zeros((2, 6, 3, 3))
    alpha[:, [0, 3]] = np.diag([-1.0, -1.2, -0.8])
    np.save(ds / "coord.npy", coords.reshape(2, -1))
    np.save(ds / "box.npy", np.tile(b.numpy().reshape(1, 9), (2, 1)))
    np.save(ds / "atomic_polarizability.npy", alpha.reshape(2, -1))
    cfg = config()
    path = tmp_path / "input.json"
    path.write_text(json.dumps(cfg))
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        DP_INTRA_OP_PARALLELISM_THREADS="1",
        DP_INTER_OP_PARALLELISM_THREADS="1",
    )
    command = [
        sys.executable,
        "-m",
        "deepmd",
        "--pt-expt",
        "train",
        str(path),
        "--skip-neighbor-stat",
    ]
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=100
    )
    (tmp_path / "train.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "rmse_local_polar" in (tmp_path / "lcurve.out").read_text()
    ckpt = tmp_path / "model.ckpt-3.pt"
    assert ckpt.exists()
    state = torch.load(ckpt, weights_only=True)["model"]
    loaded = ModelWrapper(get_model(state["_extra_state"]["model_params"]))
    loaded.load_state_dict(state, strict=True)
    out = loaded.model["Default"](r, t, b)
    assert torch.isfinite(out["global_polar"]).all()
    assert "energy" not in out
    cfg["training"]["numb_steps"] = 5
    path.write_text(json.dumps(cfg))
    result = subprocess.run(
        command + ["--restart", str(ckpt)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=100,
    )
    (tmp_path / "restart.log").write_text(result.stdout + result.stderr)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (tmp_path / "model.ckpt-5.pt").exists()


def test_no_diagonal_shift_and_fitting_type_map_permutation():
    cfg = config()["model"]
    cfg["fitting_net"]["shift_diag"] = False
    m = get_model(cfg)
    r, t, b = frame()
    before = m(r, t, b)["polar"]
    with torch.no_grad():
        m.atomic_model.out_bias.fill_(12.0)
        m.get_fitting_net().type_bias.fill_(9.0)
    torch.testing.assert_close(m(r, t, b)["polar"], before)
    assert not m.get_fitting_net().type_bias.requires_grad
    fitting = model().get_fitting_net()
    old_bias = fitting.type_bias.clone()
    fitting.change_type_map(["H", "O"])
    torch.testing.assert_close(fitting.type_bias, old_bias.flip(0))
    assert fitting.exclude_types == [0]
    with pytest.raises(NotImplementedError):
        fitting.change_type_map(["H", "O", "Na"])


@pytest.mark.parametrize("head_precision", ["float32", "float64"])
def test_fp32_backbone_with_both_head_precisions(head_precision):
    cfg = config()["model"]
    cfg["descriptor"]["precision"] = "float32"
    cfg["fitting_net"]["precision"] = head_precision
    m = get_model(cfg).eval()
    r, t, b = frame()
    out = m(r, t, b)
    assert torch.isfinite(out["polar"]).all()
    torch.testing.assert_close(out["global_polar"], out["polar"].sum(1))
    assert m.get_fitting_net().head.scalar_weight.dtype == getattr(
        torch, head_precision
    )
    restored = BaseModel.deserialize(m.serialize()).eval()
    torch.testing.assert_close(restored(r, t, b)["polar"], out["polar"])
