"""GPU comparison and short nvalchemiops MD smoke for one LES checkpoint."""

import argparse
import json
import time

import numpy as np
from ase import units
from ase.io import read

from deepmd_dpa4_les.ase import LongRangeCalculator
from deepmd_dpa4_les.nvalchemi import build_evaluator
from deepmd_dpa4_les.nvalchemi.md import VelocityVerlet

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("structure")
parser.add_argument("--steps", type=int, default=5)
args = parser.parse_args()
atoms = read(args.structure)
evaluator = build_evaluator(
    args.checkpoint, atoms, device="cuda:0", compute_virial=True
)
reference = LongRangeCalculator(args.checkpoint, device="cuda:0")
atoms.calc = reference
reference_energy = atoms.get_potential_energy()
reference_force = atoms.get_forces()
reference_stress = atoms.get_stress(voigt=False)
energy, force = evaluator(atoms.positions)
np.testing.assert_allclose(energy, reference_energy, rtol=1e-8, atol=1e-7)
np.testing.assert_allclose(force.cpu().numpy(), reference_force, rtol=1e-6, atol=1e-6)
np.testing.assert_allclose(
    evaluator.stress,
    (reference_stress + reference_stress.T) / 2,
    rtol=1e-7,
    atol=1e-8,
)
print(
    "direct comparison",
    json.dumps(
        {
            "energy_eV": energy,
            "energy_sr_eV": float(evaluator.results["energy_short_range"]),
            "energy_lr_eV": float(evaluator.results["energy_long_range"]),
            "max_abs_force_eV_A": float(np.abs(force.cpu().numpy()).max()),
            "max_stress_delta_eV_A3": float(
                np.abs(
                    evaluator.stress - (reference_stress + reference_stress.T) / 2
                ).max()
            ),
        }
    ),
    flush=True,
)
atoms.set_velocities(np.zeros((len(atoms), 3)))
dynamics = VelocityVerlet(
    evaluator,
    atoms,
    timestep=0.25 * units.fs,
    logfile=f"{args.checkpoint}.nvalchemi.log",
    loginterval=1,
    trajectory=f"{args.checkpoint}.nvalchemi.traj",
    traj_interval=1,
)
started = time.perf_counter()
dynamics.run(args.steps)
print(
    "md",
    json.dumps(
        {
            "steps": dynamics.nsteps,
            "elapsed_seconds": time.perf_counter() - started,
            "potential_energy_eV": dynamics.thermo.potential_energy,
            "temperature_K": dynamics.thermo.temperature,
            "virial_finite": bool(np.isfinite(evaluator.virial).all()),
            "positions_finite": bool(
                np.isfinite(dynamics.thermo.atoms().positions).all()
            ),
        }
    ),
    flush=True,
)
