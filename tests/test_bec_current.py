"""通过真实模型和 CPU 邻居参考图验证完整 BEC 与电流读出。"""

import numpy as np
import pytest
import torch
from deepmd_lr.neighbors import build_neighbor_graph_fast
from test_model import frame

from deepmd_dpa4_les.nvalchemi import evaluate_multipole_partitioned


def cpu_graph(part, coord, atype, rcut, device, dtype, **kwargs):
    """仅替换不可用的 CUDA 邻居搜索；保留实际模型、LES 和导数路径。"""
    node = coord.detach().reshape(1, -1, 3).clone().requires_grad_(True)
    types = torch.as_tensor(atype, dtype=torch.int64).reshape(1, -1)
    cell = torch.as_tensor(part.cell, dtype=dtype).reshape(1, 3, 3)
    graph = build_neighbor_graph_fast(node, types, cell, rcut, method="dense")
    strain = kwargs.get("strain")
    if strain is not None:
        graph.edge_vec = graph.edge_vec @ strain.T
    return graph, types.reshape(-1), node


def test_driver_born_readout_cpu(monkeypatch):
    """复现用户调用的多极驱动入口；仅使用六个原子的真实响应模型。"""
    from deepmd.pt_expt.model import get_model
    from deepmd_lr.nvalchemi import driver
    from test_induced import response_config
    from test_native_tensor import activate_backbone

    monkeypatch.setattr(driver, "partition_graph", cpu_graph)
    model = activate_backbone(get_model(response_config())).eval()
    coord, atype, cell = frame()
    cell = torch.diag(torch.tensor([8.2, 8.4, 8.6], dtype=torch.float64))[None]
    result = evaluate_multipole_partitioned(
        model,
        coord[0],
        atype[0],
        cell[0],
        compute_born=True,
    )
    assert result["born_charge"].shape == (6, 3, 3)
    assert torch.isfinite(result["born_charge"]).all()


def response_model(kind):
    """同时覆盖两种 DPA4C 头与多层 DPA4，不借用单跳导数公式。"""
    from deepmd.pt_expt.model import get_model
    from test_linear_readout import linear_config
    from test_model import normalized
    from test_native_tensor import activate_backbone

    if kind == "linear":
        cfg = linear_config()
    else:
        cfg = normalized(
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
                "fitting_net": {"type": "ener", "neuron": [8], "precision": "float64"},
                "long_range": {
                    "charge_net": {"neuron": [8, 4], "precision": "float64"},
                    "reciprocal": {"method": "les", "boundary": "periodic", "dl": 2.0},
                    "charge_scale": 0.4,
                },
                "dpa4c_readout": {
                    "architecture": kind,
                    "hidden_irreps": "4x0e + 4x1o + 4x2e",
                    "neuron": [8],
                    "precision": "float64",
                },
            }
        )
    return activate_backbone(get_model(cfg)).eval()


@pytest.fixture
def driver_cpu(monkeypatch):
    from deepmd_lr.nvalchemi import driver

    monkeypatch.setattr(driver, "partition_graph", cpu_graph)

    def evaluate(model, coord, atype, cell, **kwargs):
        return evaluate_multipole_partitioned(
            model,
            coord.reshape(-1, 3),
            atype.reshape(-1),
            cell.reshape(3, 3),
            **kwargs,
        )

    return evaluate


def orthogonal_frame():
    coord, atype, _ = frame()
    cell = torch.diag(torch.tensor([8.2, 8.4, 8.6], dtype=torch.float64))[None]
    return coord, atype, cell


@pytest.mark.parametrize("kind", ["scalar_gated", "cg_mlp", "linear"])
def test_full_response_against_native_finite_difference(driver_cpu, kind):
    model = response_model(kind)
    coord, types, cell = orthogonal_frame()
    plain = driver_cpu(model, coord, types, cell)
    out = driver_cpu(model, coord, types, cell, compute_born=True, born_components=True)
    for key in ["energy", "force", "charge", "polarizability"]:
        torch.testing.assert_close(out[key], plain[key], atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(
        out["born_charge"],
        out["born_monopole"]
        + out["born_permanent_dipole"]
        + out["born_induced_dipole"],
    )
    assert out["born_induced_dipole"].abs().max() > 1e-12
    h = 2e-5
    for atom, beta in [(0, 0), (1, 2), (4, 1)]:
        plus, minus = coord.clone(), coord.clone()
        plus[0, atom, beta] += h
        minus[0, atom, beta] -= h

        def native_observables(position):
            moments = {}

            def capture(module, args, kwargs, output):
                u = kwargs.get("u")
                moments["dipole"] = output[1] if u is None else u + output[1]

            hook = model.long_range_energy.register_forward_hook(
                capture, with_kwargs=True
            )
            try:
                values = model(position, types, box=cell)
            finally:
                hook.remove()
            return {**values, **moments}

        ep = native_observables(plus)
        em = native_observables(minus)
        for alpha in range(3):
            k = out["born_wavevectors"][alpha]
            pp = (
                ep["charge"].reshape(-1) * torch.exp(1j * k * plus[0, :, alpha])
            ).sum() / (1j * k)
            pm = (
                em["charge"].reshape(-1) * torch.exp(1j * k * minus[0, :, alpha])
            ).sum() / (1j * k)
            fd_q = (
                torch.exp(-1j * k * coord[0, atom, alpha]) * (pp - pm) / (2 * h)
            ).real
            fd_u = (
                ep["dipole"].reshape(-1, 3)[:, alpha].sum()
                - em["dipole"].reshape(-1, 3)[:, alpha].sum()
            ) / (2 * h)
            torch.testing.assert_close(
                out["born_monopole"][atom, alpha, beta], fd_q, atol=2e-7, rtol=5e-5
            )
            torch.testing.assert_close(
                out["born_charge"][atom, alpha, beta], fd_q + fd_u, atol=3e-7, rtol=5e-5
            )
    assert all(p.grad is None for p in model.parameters())


def test_periodic_images_translation_scaling_and_selected_axis(driver_cpu):
    from deepmd_dpa4_les.bec import contract_born_current

    model = response_model("scalar_gated")
    coord, types, cell = orthogonal_frame()
    base = driver_cpu(model, coord, types, cell, compute_born=True)
    images = (
        coord
        + torch.tensor(
            [
                [
                    [1.0, 0.0, -1.0],
                    [-1.0, 1.0, 0.0],
                    [0.0, -1.0, 1.0],
                    [1.0, 1.0, 0.0],
                    [0.0, 0.0, -1.0],
                    [-1.0, 0.0, 1.0],
                ]
            ],
            dtype=coord.dtype,
        )
        @ cell
    )
    shifted = driver_cpu(model, images, types, cell, compute_born=True)
    translated = driver_cpu(model, coord + 0.713, types, cell, compute_born=True)
    for other in [shifted, translated]:
        torch.testing.assert_close(
            other["born_charge"], base["born_charge"], atol=1e-10, rtol=1e-8
        )
    selected = driver_cpu(
        model, coord, types, cell, compute_born=True, born_axes=(2,), eps_inf=1.78
    )
    torch.testing.assert_close(
        selected["born_charge"], base["born_charge"][:, 2:3] * 1.78**0.5
    )
    assert selected["born_axes"].tolist() == [2]
    velocity = torch.randn(
        6, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(3)
    )
    weight = torch.tensor([-1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=torch.float64)
    total = contract_born_current(base["born_charge"], velocity)
    weighted = contract_born_current(
        base["born_charge"], velocity, torch.stack([weight, -weight])
    )
    torch.testing.assert_close(weighted[0], -weighted[1])
    direct = torch.einsum("nab,nb->a", base["born_charge"], velocity)
    torch.testing.assert_close(total, direct)
    torch.testing.assert_close(
        contract_born_current(selected["born_charge"], velocity), total[2:3] * 1.78**0.5
    )
    assert not base["born_charge"].requires_grad


def test_born_options_and_triclinic_guard(driver_cpu):
    from deepmd_dpa4_les.bec import contract_born_current, validate_born_options

    for axes, harmonic in [((), 1), ((2, 2), 1), ((3,), 1), ((2,), 0), ((2,), 1.5)]:
        with pytest.raises(ValueError):
            validate_born_options(axes, harmonic)
    model = response_model("scalar_gated")
    coord, types, cell = frame()
    with pytest.raises(NotImplementedError, match="正交盒"):
        driver_cpu(model, coord, types, cell, compute_born=True)
    with pytest.raises(ValueError, match="velocities"):
        contract_born_current(torch.zeros(6, 1, 3), torch.zeros(6))
    with pytest.raises(ValueError, match="weights"):
        contract_born_current(torch.zeros(6, 1, 3), torch.zeros(6, 3), torch.zeros(5))


def test_analytic_constant_charge_and_local_response():
    """已知解析响应的系统固定 BEC 索引顺序和速度单位之外的代数。"""
    from deepmd_dpa4_les.bec import periodic_multipole_born

    r = torch.tensor(
        [[1.0, 1.0, 1.0], [3.0, 2.0, 2.0]], dtype=torch.float64, requires_grad=True
    )
    q = r[:, 0] * 0 + torch.tensor([-1.0, 1.0], dtype=r.dtype)
    dipole = 0.07 * torch.sin(r)
    induced = 0.02 * torch.sin(r[:, [2, 0, 1]])

    def grad(scalar):
        return torch.autograd.grad(scalar, r, retain_graph=True)[0]

    out = periodic_multipole_born(
        r, torch.eye(3) * 9, q, dipole, induced, grad, components=True
    )
    expected_q = torch.tensor([-1.0, 1.0], dtype=r.dtype)[:, None, None] * torch.eye(3)
    torch.testing.assert_close(out["born_monopole"], expected_q)
    for a in range(3):
        torch.testing.assert_close(
            out["born_permanent_dipole"][:, a, a], 0.07 * r[:, a].cos()
        )
        b = [2, 0, 1][a]
        torch.testing.assert_close(
            out["born_induced_dipole"][:, a, b], 0.02 * r[:, b].cos()
        )
    torch.testing.assert_close(out["born_charge"].sum(0), out["born_acoustic_sum"])


def test_planar_window_images_and_surface_normal():
    from deepmd_dpa4_les.sfg_current import planar_current_windows

    pos = torch.tensor(
        [[1.0, 1.0, 2.0], [1.0, 1.0, 8.0], [1.0, 1.0, 5.0]], dtype=torch.float64
    )
    cell = torch.eye(3, dtype=torch.float64) * 10
    w = planar_current_windows(pos, cell, center_A=5, inner_A=1, outer_A=2)
    torch.testing.assert_close(w[3], torch.tensor([-1.0, 1.0, 0.0], dtype=pos.dtype))
    shifted = pos.clone()
    shifted[:, 2] += torch.tensor([10.0, -20.0, 30.0])
    torch.testing.assert_close(
        w, planar_current_windows(shifted, cell, center_A=5, inner_A=1, outer_A=2)
    )
    with pytest.raises(ValueError, match="outer_A"):
        planar_current_windows(pos, cell, center_A=5, inner_A=1, outer_A=5)


def test_buffered_recorder_units_restart_and_time_sync(tmp_path, driver_cpu):
    from types import SimpleNamespace

    import h5py
    import warp as wp
    from ase import units

    from deepmd_dpa4_les.sfg_current import SFGCurrentRecorder

    model = response_model("scalar_gated")
    coord, types, cell = orthogonal_frame()
    out = driver_cpu(model, coord, types, cell, compute_born=True, born_axes=(2,))
    velocity = torch.randn(6, 3, dtype=torch.float64)
    ev = SimpleNamespace(
        compute_born=True,
        results=out,
        _cell_dev=cell,
        eps_inf=1.0,
        _multipole_born_options={"born_axes": (2,), "born_harmonic": 1},
    )
    thermo = SimpleNamespace(
        fresh=True,
        positions=wp.from_torch(coord[0]),
        velocities=wp.from_torch(velocity),
    )
    md = SimpleNamespace(
        nsteps=0, thermo=thermo, evaluator=ev, timestep=0.25 * units.fs
    )
    path = tmp_path / "bec_current.h5"
    recorder = SFGCurrentRecorder(path, dt_fs=0.25, flush_every=2)
    recorder.sample(md)
    md.nsteps = 1
    recorder.sample(md)
    md.nsteps = 2
    recorder.sample(md)
    recorder.close()
    with h5py.File(path) as f:
        assert f.attrs["committed_rows"] == 3
        np.testing.assert_allclose(f["time_fs"][:], [0, 0.25, 0.5])
        expected = torch.einsum(
            "nab,nb->a", out["born_charge"], velocity * units.fs
        ).numpy()
        np.testing.assert_allclose(
            f["current"][:, 0, :], np.broadcast_to(expected, (3, 1))
        )
        assert "born_charge" not in f
    recorder = SFGCurrentRecorder(path, dt_fs=0.25, flush_every=2, resume_step=1)
    assert recorder.sample_count == 2
    recorder.sample(md)
    assert recorder.sample_count == 3
    thermo.fresh = False
    md.nsteps = 3
    with pytest.raises(RuntimeError, match="不同步"):
        recorder.sample(md)
    recorder.close()
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["step"][:], [0, 1, 2])


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="需要 CUDA PyTorch 与 nvalchemi"
)
def test_public_cuda_evaluator_and_current(tmp_path):
    from ase import Atoms, units
    from deepmd_lr.nvalchemi import VelocityVerlet

    from deepmd_dpa4_les.nvalchemi import build_evaluator
    from deepmd_dpa4_les.sfg_current import SFGCurrentRecorder

    coord, types, cell = orthogonal_frame()
    atoms = Atoms("OHHOHH", positions=coord[0].numpy(), cell=cell[0].numpy(), pbc=True)
    atoms.set_velocities(np.random.default_rng(9).normal(0, 0.01, (6, 3)))
    ev = build_evaluator(
        response_model("scalar_gated"), atoms, compute_born=True, born_axes=(2,)
    )
    md = VelocityVerlet(ev, atoms, timestep=0.1 * units.fs, logfile=None)
    recorder = SFGCurrentRecorder(tmp_path / "current.h5", dt_fs=0.1, flush_every=2)
    md.attach(recorder.sample, 1, md, sync_atoms=False)
    try:
        md.run(3)
        assert recorder.sample_count == 4
        assert ev.results["born_charge"].shape == (6, 1, 3)
        assert torch.isfinite(
            ev.polarization_current(atoms.get_velocities() * units.fs)
        ).all()
    finally:
        recorder.close()
        md.close()


def test_reversed_surface_frame_and_harmonic(driver_cpu):
    """翻转表面法向应按张量变换，不能事后对电流取绝对值。"""
    from deepmd_dpa4_les.bec import contract_born_current

    model = response_model("cg_mlp")
    coord, types, cell = orthogonal_frame()
    rotation = torch.diag(torch.tensor([1.0, -1.0, -1.0], dtype=torch.float64))
    base = driver_cpu(model, coord, types, cell, compute_born=True)
    rotated = driver_cpu(model, coord @ rotation.T, types, cell, compute_born=True)
    expected = rotation @ base["born_charge"] @ rotation.T
    torch.testing.assert_close(rotated["born_charge"], expected, atol=1e-10, rtol=1e-8)
    velocity = torch.randn(6, 3, dtype=torch.float64)
    current = contract_born_current(base["born_charge"], velocity)
    flipped = contract_born_current(rotated["born_charge"], velocity @ rotation.T)
    torch.testing.assert_close(flipped, current @ rotation.T, atol=1e-10, rtol=1e-8)
    second = driver_cpu(model, coord, types, cell, compute_born=True, born_harmonic=2)
    torch.testing.assert_close(second["born_wavevectors"], base["born_wavevectors"] * 2)
    assert (second["born_charge"] - base["born_charge"]).abs().max() > 1e-8
