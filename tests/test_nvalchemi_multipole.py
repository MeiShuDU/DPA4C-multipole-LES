"""Actual GPU nvalchemi entry, multipole derivatives, state and MD tests."""

import copy

import numpy as np
import pytest
import torch
from ase import Atoms, units
from deepmd.pt_expt.model import get_model
from deepmd.pt_expt.train.wrapper import ModelWrapper
from test_induced import response_config
from test_linear_readout import linear_config
from test_model import frame, normalized
from test_multipole import multipole_config
from test_native_tensor import activate_backbone

from deepmd_dpa4_les.nvalchemi import install_nvalchemi_patch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="GPU acceptance tests"
)


def tiny_model(kind):
    if kind.startswith("dpa4c"):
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
            "fitting_net": {"type": "ener", "neuron": [8], "precision": "float64"},
            "long_range": {
                "charge_net": {"neuron": [8, 4], "precision": "float64"},
                "reciprocal": {
                    "method": "les",
                    "boundary": "periodic",
                    "dl": 2.0,
                    "sigma": 1.0,
                },
                "charge_scale": 0.4,
            },
            "dpa4c_readout": {
                "architecture": kind.split(":")[1],
                "hidden_irreps": "4x0e + 4x1o + 4x2e",
                "neuron": [8],
                "precision": "float64",
            },
        }
        cfg = normalized(cfg)
    elif kind == "linear":
        cfg = linear_config()
    elif kind == "quadrupole":
        cfg = normalized(multipole_config())
    elif kind == "charge_only":
        cfg = normalized(multipole_config())
        cfg["long_range"]["multipole_net"] = None
    else:
        cfg = response_config()
    return activate_backbone(get_model(cfg).cpu()).eval().to("cuda:0"), cfg


def make_atoms():
    r, types, box = frame()
    return (
        Atoms("OHHOHH", positions=r[0].numpy(), cell=box[0].numpy(), pbc=True),
        r,
        types,
        box,
    )


@pytest.mark.parametrize(
    "kind",
    [
        "dpa4c:scalar_gated",
        "dpa4c:cg_mlp",
        "linear",
        "response",
        "quadrupole",
        "charge_only",
    ],
)
@pytest.mark.parametrize("induction", [False, True])
def test_real_public_checkpoint_entry_matches_full_model(tmp_path, kind, induction):
    install_nvalchemi_patch()
    from deepmd_dpa4_les.nvalchemi import build_evaluator

    model, cfg = tiny_model(kind)
    cfg = copy.deepcopy(cfg)
    cfg["long_range"]["induction_enabled"] = induction
    model.induction_enabled = induction
    wrapper = ModelWrapper(model, model_params=cfg)
    path = tmp_path / "native.pt"
    torch.save({"model": wrapper.state_dict()}, path)
    atoms, r, types, box = make_atoms()
    evaluator = build_evaluator(
        str(path), atoms, devices=["cuda:0"], compute_virial=True
    )
    kernel = {}

    def capture(module, args, kwargs, result):
        kernel.update(
            u=kwargs.get("u"),
            quad=kwargs.get("quad"),
            alpha=kwargs.get("alpha"),
            induced=result[1],
        )

    hook = model.long_range_energy.register_forward_hook(capture, with_kwargs=True)
    try:
        with torch.enable_grad():
            expected = model(r.cuda(), types.cuda(), box=box.cuda())
    finally:
        hook.remove()
    if kind.startswith("dpa4c"):
        expected.update(
            permanent_dipole=kernel["u"],
            induced_dipole=kernel["induced"],
            dipole=kernel["u"] + kernel["induced"],
            quadrupole=torch.zeros_like(expected["atomic_polarizability"]),
        )
    energy, force = evaluator(torch.as_tensor(atoms.positions, device="cuda:0"))
    assert energy == pytest.approx(expected["energy"].item(), rel=1e-9, abs=1e-9)
    torch.testing.assert_close(
        force, expected["force"].reshape(-1, 3), rtol=1e-8, atol=1e-9
    )
    np.testing.assert_allclose(
        evaluator.virial,
        expected["virial"].detach().cpu().numpy().reshape(3, 3),
        rtol=1e-8,
        atol=1e-9,
    )
    np.testing.assert_allclose(
        evaluator.results["charge"],
        expected["charge"].detach().cpu().numpy().reshape(-1),
        rtol=1e-8,
        atol=1e-10,
    )
    for key, shape in [
        ("dipole", (-1, 3)),
        ("permanent_dipole", (-1, 3)),
        ("induced_dipole", (-1, 3)),
        ("quadrupole", (-1, 3, 3)),
    ]:
        np.testing.assert_allclose(
            evaluator.results[key],
            expected[key].detach().cpu().numpy().reshape(*shape),
            rtol=1e-8,
            atol=1e-10,
        )
    atomic_alpha = (
        expected["atomic_polarizability"]
        if kind.startswith("dpa4c")
        else expected["polarizability"]
    )
    np.testing.assert_allclose(
        evaluator.results["polarizability"],
        atomic_alpha.detach().cpu().numpy().reshape(-1, 3, 3),
        rtol=1e-8,
        atol=1e-10,
    )
    result = evaluator.results
    assert result["force_multipole_response"].shape == force.shape
    if not induction:
        assert np.max(abs(result["induced_dipole"])) == 0
    # The fixed force buffer is the one nvalchemi's zero-copy Warp view uses.
    ptr = force.data_ptr()
    evaluator(atoms.positions + 0.001)
    assert evaluator.forces.data_ptr() == ptr


@pytest.mark.parametrize("kind", ["linear", "dpa4c:cg_mlp"])
def test_float64_force_strain_and_response_derivatives(kind):
    install_nvalchemi_patch()
    from deepmd_dpa4_les.nvalchemi import build_evaluator

    model, _ = tiny_model(kind)
    atoms, _, _, box = make_atoms()
    evaluator = build_evaluator(model, atoms, devices=["cuda:0"], compute_virial=True)
    _, force = evaluator(atoms.positions)
    force = force.clone()
    virial = evaluator.virial.copy()
    assert np.max(abs(evaluator.results["force_multipole_response"])) > 1e-10
    h = 1e-5
    for atom, axis in [(0, 0), (1, 1), (4, 2)]:
        p, m = atoms.positions.copy(), atoms.positions.copy()
        p[atom, axis] += h
        m[atom, axis] -= h
        ep, _ = evaluator(p)
        em, _ = evaluator(m)
        assert -(ep - em) / (2 * h) == pytest.approx(
            force[atom, axis].item(), rel=3e-5, abs=2e-6
        )
    for a, b in [(0, 0), (0, 1), (1, 2)]:
        d = np.zeros((3, 3))
        if a == b:
            d[a, b] = h
        else:
            d[a, b] = d[b, a] = h / 2
        plus, minus = np.eye(3) + d, np.eye(3) - d
        evaluator.set_cell(box[0].numpy() @ plus.T)
        ep, _ = evaluator(atoms.positions @ plus.T)
        evaluator.set_cell(box[0].numpy() @ minus.T)
        em, _ = evaluator(atoms.positions @ minus.T)
        assert -(ep - em) / (2 * h) == pytest.approx(virial[a, b], rel=3e-5, abs=2e-6)


def test_guards_restart_and_nvt(tmp_path):
    install_nvalchemi_patch()
    from deepmd_dpa4_les.nvalchemi import Langevin, VelocityVerlet, build_evaluator

    model, _ = tiny_model("dpa4c:cg_mlp")
    atoms, _, _, _ = make_atoms()
    for kwargs, match in [
        ({"compress": True}, "uncompressed"),
        ({"efield": [0.0, 0.0, 0.1]}, "external-field"),
        ({"devices": ["cuda:0", "cuda:0"]}, "one whole-system"),
    ]:
        with pytest.raises(NotImplementedError, match=match):
            build_evaluator(model, atoms, **{**{"devices": ["cuda:0"]}, **kwargs})
    for pbc in [(True, True, False), (False, False, False)]:
        other = atoms.copy()
        other.pbc = pbc
        with pytest.raises(NotImplementedError, match="fully periodic"):
            build_evaluator(model, other, devices=["cuda:0"])
    ev = build_evaluator(model, atoms, devices=["cuda:0"])
    atoms.set_velocities(np.zeros((len(atoms), 3)))
    md = VelocityVerlet(
        ev, atoms, 0.1 * units.fs, logfile=str(tmp_path / "nve.log"), loginterval=1
    )
    md.run(3)
    md.save_checkpoint(tmp_path / "md.npz")
    assert (tmp_path / "md.npz").exists()
    saved = md.thermo.atoms().positions.copy()
    restored = VelocityVerlet.from_checkpoint(ev, atoms, tmp_path / "md.npz")
    assert restored.nsteps == md.nsteps
    np.testing.assert_allclose(restored.thermo.atoms().positions, saved, atol=0, rtol=0)
    restored.run(1)
    assert restored.nsteps == 4
    restored.close()
    md.close()
    dyn = Langevin(
        ev,
        atoms,
        0.1 * units.fs,
        temperature_K=300.0,
        friction=0.01 / units.fs,
        seed=16,
        logfile=str(tmp_path / "nvt.log"),
        loginterval=1,
    )
    dyn.run(3)
    assert np.isfinite(dyn.thermo.atoms().positions).all()


def test_total_charge_dielectric_filter_and_model_unchanged():
    install_nvalchemi_patch()
    from deepmd_dpa4_les.nvalchemi import build_evaluator

    model, _ = tiny_model("dpa4c:cg_mlp")
    atoms, r, types, box = make_atoms()
    condition = (0.5, 1.0)
    baseline = build_evaluator(model, atoms, devices=["cuda:0"], charge_spin=condition)
    screened = build_evaluator(
        model, atoms, devices=["cuda:0"], charge_spin=condition, eps_inf=1.78
    )
    e1, f1 = baseline(atoms.positions)
    f1 = f1.clone()
    e2, f2 = screened(atoms.positions)
    assert e1 == pytest.approx(e2, abs=1e-10)
    torch.testing.assert_close(f1, f2, atol=1e-10, rtol=1e-10)
    assert np.sum(baseline.results["charge"]) == pytest.approx(0.5, abs=1e-10)
    np.testing.assert_allclose(
        screened.results["charge"], baseline.results["charge"] * np.sqrt(1.78)
    )
    np.testing.assert_allclose(
        screened.results["polarizability"], baseline.results["polarizability"]
    )
    filtered = build_evaluator(
        model,
        atoms,
        devices=["cuda:0"],
        charge_spin=condition,
        charge_filter=(0.02, 0.01),
    )
    ef, ff = filtered(atoms.positions)
    model.charge_filter = (0.02, 0.01)
    try:
        expected = model(
            r.cuda(),
            types.cuda(),
            box=box.cuda(),
            charge_spin=torch.tensor([condition], dtype=torch.float64, device="cuda:0"),
        )
    finally:
        model.charge_filter = None
    assert ef == pytest.approx(expected["energy"].item(), abs=1e-9)
    torch.testing.assert_close(
        ff, expected["force"].reshape(-1, 3), rtol=1e-8, atol=1e-9
    )


def test_monopole_driver_keeps_original_dispatch():
    install_nvalchemi_patch()
    from deepmd_dpa4_les.nvalchemi import build_evaluator

    config = {
        "type": "dp_lr",
        "type_map": ["O", "H"],
        "descriptor": {
            "type": "dpa4c",
            "rcut": 4.0,
            "channels": 8,
            "lmax": 2,
            "n_radial": 4,
            "precision": "float64",
        },
        "fitting_net": {"type": "ener", "neuron": [8], "precision": "float64"},
        "long_range": {
            "charge_net": {"neuron": [8], "precision": "float64"},
            "reciprocal": {"method": "ewald", "alpha": 0.4},
        },
    }
    model = get_model(normalized(config)).to("cuda:0").eval()
    atoms, r, types, box = make_atoms()
    ev = build_evaluator(model, atoms, devices=["cuda:0"], compute_virial=True)
    expected = model(r.cuda(), types.cuda(), box=box.cuda())
    energy, forces = ev(atoms.positions)
    assert energy == pytest.approx(expected["energy"].item(), abs=1e-9)
    torch.testing.assert_close(
        forces, expected["force"].reshape(-1, 3), atol=1e-9, rtol=1e-8
    )
    assert "force_charge_response" in ev.results
    assert "force_multipole_response" not in ev.results
