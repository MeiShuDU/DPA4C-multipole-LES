"""Durable contiguous alpha sampling and exact campaign conversion."""

from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch

from deepmd_dpa4_les.raman import RamanRecorder, convert_alpha


def fake_md():
    return SimpleNamespace(
        nsteps=0,
        thermo=SimpleNamespace(n_atoms=3, energy=-10.0),
        evaluator=SimpleNamespace(
            results={
                "polarizability": torch.eye(3, dtype=torch.float64).repeat(3, 1, 1)
                * 0.02,
                "energy_short_range": torch.tensor(-9.0),
                "energy_long_range": torch.tensor(-1.0),
            }
        ),
    )


def test_conversion_and_invalid_denominator():
    a = np.eye(3) * 2
    result, chi, denom, correction = convert_alpha(a, 1000)
    assert chi == pytest.approx(2 / (1000 * 0.00552635))
    np.testing.assert_allclose(result, a * (90.4756 / (2 * np.pi)) * 1.78 / (1 + chi))
    assert denom == pytest.approx(1 + chi)
    assert correction == pytest.approx(1.78 / (1 + chi))
    with pytest.raises(FloatingPointError):
        convert_alpha(-100 * np.eye(3), 1000)


def test_resume_rewinds_to_md_checkpoint_and_preserves_sample_graph(tmp_path):
    path = tmp_path / "alpha.h5"
    md = fake_md()
    out = RamanRecorder(
        path, atoms=3, dt_fs=0.25, volume_A3=1000, flush_interval=2, atomic_interval=2
    )
    out.record(md)
    for step in range(1, 6):
        md.nsteps = step
        out.record(md)
    out.close()
    with h5py.File(path) as f:
        assert f.attrs["committed_rows"] == 5
        np.testing.assert_array_equal(f["step"][:], np.arange(1, 6))
        np.testing.assert_allclose(
            f["alpha_raw"][:], np.repeat((0.06 * np.eye(3))[None], 5, axis=0)
        )
    out = RamanRecorder(
        path,
        atoms=3,
        dt_fs=0.25,
        volume_A3=1000,
        flush_interval=2,
        atomic_interval=2,
        resume_step=2,
    )
    md.nsteps = 2
    out.record(md)
    for step in range(3, 7):
        md.nsteps = step
        out.record(md)
    out.close()
    with h5py.File(path) as f:
        np.testing.assert_array_equal(f["step"][:], np.arange(1, 7))
        np.testing.assert_array_equal(f["atomic_snapshots/step"][:], [2, 4, 6])
        np.testing.assert_allclose(f["time_fs"][:], np.arange(1, 7) * 0.25)
        cell = f["atomic_snapshots/alpha_raw"][:].sum(axis=1)
        np.testing.assert_allclose(cell, f["alpha_raw"][:][[1, 3, 5]])


def test_reject_sampling_gap_and_missing_checkpoint_data(tmp_path):
    path = tmp_path / "alpha.h5"
    md = fake_md()
    out = RamanRecorder(path, atoms=3, dt_fs=0.25, volume_A3=1000)
    md.nsteps = 2
    with pytest.raises(ValueError, match="non-contiguous"):
        out.record(md)
    out.close()
    with pytest.raises(ValueError, match="do not cover"):
        RamanRecorder(path, atoms=3, dt_fs=0.25, volume_A3=1000, resume_step=1)


def test_spectrum_matches_actual_raman_notebook():
    import importlib.util
    import json
    from pathlib import Path

    notebook = Path(
        "/root/app/deepmd-les/extended_les_fit/MD_simulations/water/Raman-sim.ipynb"
    )
    helper = Path(
        "/root/app/deepmd-les/deepmd-les/desc_bridging/campaign_water_raman/analyze_raman.py"
    )
    if not notebook.exists() or not helper.exists():
        pytest.skip("campaign notebook reference is not installed")
    cells = json.loads(notebook.read_text())["cells"]
    source = "".join(cells[0]["source"]).replace("np.complex_", "np.complex128")
    source += "\n" + "".join(cells[1]["source"]).split("# sim example")[0]
    namespace = {}
    exec(compile(source, str(notebook), "exec"), namespace)
    spec = importlib.util.spec_from_file_location("reference_raman", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    t = np.arange(1001) * 0.25
    raw = np.random.default_rng(1616).normal(scale=0.1, size=(1001, 3, 3))
    raw += (np.sin(2 * np.pi * 1000 * 2.99792458e10 * t * 1e-15))[
        :, None, None
    ] * np.eye(3)
    omega, iso, aniso = namespace["Raman_plot_tensor"](
        raw.reshape(-1, 9), dt=0.25, dlen=200, length=100, window_size=30, sigma=1.5
    )
    table, _ = module.spectrum(raw, 0.25, 200, 30, 1.5)
    np.testing.assert_allclose(table[:, 0], omega, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(table[:, 5], iso, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(table[:, 6], aniso, rtol=1e-12, atol=1e-9)
