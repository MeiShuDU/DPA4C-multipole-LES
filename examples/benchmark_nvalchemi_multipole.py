"""GPU acceptance measurements with production checkpoints, no formal MD run."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from ase import units
from ase.io import read
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary

from deepmd_dpa4_les.ase import LongRangeCalculator
from deepmd_dpa4_les.nvalchemi import build_evaluator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("structure", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    atoms = read(args.structure)
    MaxwellBoltzmannDistribution(
        atoms, temperature_K=300, rng=np.random.default_rng(1818)
    )
    Stationary(atoms)
    initial = atoms.copy()
    evaluator = build_evaluator(str(args.checkpoint), atoms)
    from deepmd_dpa4_les.nvalchemi import (
        MTKNPT,
        Langevin,
        NoseHooverChainNVT,
        VelocityVerlet,
    )

    # Warm the force paths before timing identical changing structures.
    ref_atoms = initial.copy()
    ref_atoms.calc = LongRangeCalculator(str(args.checkpoint), device="cuda:0")
    for _ in range(3):
        evaluator(atoms.positions)
        ref_atoms.calc.reset()
        ref_atoms.get_forces()
    times = {}
    torch.cuda.reset_peak_memory_stats()
    for label in ["nvalchemi", "ase"]:
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(15):
            xyz = (
                initial.positions + np.sin(np.arange(len(initial))[:, None] + i) * 1e-4
            )
            if label == "nvalchemi":
                evaluator(torch.as_tensor(xyz, dtype=torch.float64, device="cuda:0"))
            else:
                ref_atoms.positions = xyz
                ref_atoms.get_forces()
        torch.cuda.synchronize()
        times[label + "_force_ms"] = (time.perf_counter() - start) * 1000 / 15
    peak = torch.cuda.max_memory_allocated() / (1024**2)
    nve = []
    for dt, steps in [(0.25, 100), (0.125, 200)]:
        state = initial.copy()
        dynamics = VelocityVerlet(
            evaluator,
            state,
            timestep=dt * units.fs,
            logfile=str(args.output / f"nve_dt{dt}.log"),
            loginterval=10,
            trajectory=str(args.output / f"nve_dt{dt}.traj"),
            traj_interval=10,
        )
        energy = []
        dynamics.attach(
            lambda energy=energy, dynamics=dynamics: energy.append(
                dynamics.thermo.total_energy
            ),
            interval=1,
            sync_atoms=False,
        )
        started = time.perf_counter()
        dynamics.run(steps)
        elapsed = time.perf_counter() - started
        energy = np.asarray(energy)
        nve.append(
            {
                "dt_fs": dt,
                "steps": steps,
                "duration_fs": dt * steps,
                "energy_rms_meV_atom": float(np.std(energy) * 1000 / len(state)),
                "energy_span_meV_atom": float(np.ptp(energy) * 1000 / len(state)),
                "endpoint_delta_meV_atom": float(
                    (energy[-1] - energy[0]) * 1000 / len(state)
                ),
                "ms_per_step_including_output": elapsed * 1000 / steps,
            }
        )
        dynamics.close()
        print(json.dumps({"NVE": nve[-1]}), flush=True)
    thermostats = []
    for name, cls, options in [
        (
            "langevin",
            Langevin,
            dict(temperature_K=300, friction=0.01 / units.fs, seed=1818),
        ),
        ("nhc", NoseHooverChainNVT, dict(temperature_K=300, tdamp=100 * units.fs)),
    ]:
        state = initial.copy()
        dynamics = cls(
            evaluator,
            state,
            timestep=0.25 * units.fs,
            logfile=str(args.output / f"{name}.log"),
            loginterval=5,
            **options,
        )
        dynamics.run(20)
        thermostats.append(
            {
                "name": name,
                "steps": dynamics.nsteps,
                "final_temperature_K": dynamics.thermo.temperature,
                "finite_positions": bool(np.isfinite(state.positions).all()),
            }
        )
        dynamics.close()
    # Mechanical pressure/barostat smoke, not an NPT ensemble validation.
    evaluator.set_compute_virial(True)
    state = initial.copy()
    dynamics = MTKNPT(
        evaluator,
        state,
        timestep=0.1 * units.fs,
        temperature_K=300,
        pressure_au=1 * units.bar,
        tdamp=100 * units.fs,
        pdamp=1000 * units.fs,
        cell="isotropic",
        logfile=str(args.output / "npt_mechanical.log"),
        loginterval=1,
    )
    try:
        dynamics.run(3)
        npt = {
            "steps": dynamics.nsteps,
            "finite_positions": bool(np.isfinite(state.positions).all()),
            "volume_A3": dynamics.thermo.volume,
            "pressure_eV_A3": dynamics.thermo.pressure,
        }
    finally:
        dynamics.close()
    source = Path(__file__).resolve().parents[1] / "deepmd_dpa4_les"
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        "gpu": torch.cuda.get_device_name(),
        "atoms": len(atoms),
        "scope": "single GPU, whole-system, uncompressed; no formal MD launched",
        "source_sha256": {
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in source.glob("*.py")
        },
        "warm_force_timing": times,
        "peak_torch_allocated_MiB_with_two_models_loaded": peak,
        "NVE": nve,
        "NVE_rms_ratio": nve[0]["energy_rms_meV_atom"] / nve[1]["energy_rms_meV_atom"],
        "NVT_smokes": thermostats,
        "NPT_mechanical_smoke": npt,
    }
    (args.output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
