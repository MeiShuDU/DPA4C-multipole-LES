# MD deployment of the current DPA4-LES and DPA4C-LES checkpoints

The complete LES models currently run through eager PyTorch checkpoint inference.
They cannot currently be deployed through the ordinary `dp freeze` and LAMMPS `pair_style deepmd` route.
This applies to the DPA4 linear readout and DPA4C CG readout campaign arms.

## Why freezing is blocked

The inherited DeePMD graph-lower export interface receives neighbor edge vectors without the periodic cell required by the LES reciprocal sum.
The deepmd-lr model deliberately raises `NotImplementedError` during export to prevent an artifact containing only the short-range energy.
Removing `long_range` or bypassing that guard would change the trained potential.
Installing the ordinary DeePMD LAMMPS plugin alone does not implement a cell-aware LES runtime.

On November 13, 2026, the local `/usr/bin/lmp` reported LAMMPS 7 Feb 2024, Update 1, with `fix external` support and without a `deepmd` pair style.
The Python `lammps` module was also absent in the checked environments.
These local installation details can change independently of the LES export limitation.

## GPU MD through nvalchemi

As of November 14, 2026, the independent patch includes a validated single-GPU nvalchemi adapter for complete multipole LES.
The adapter uses deepmd-lr's GPU neighbor graph, force buffer, integration state, logging and checkpoints.
It requires no freezing and supports one uncompressed whole-system periodic bulk partition.
See [NVALCHEMI_MULTIPOLE_MD_REPORT.md](NVALCHEMI_MULTIPOLE_MD_REPORT.md) for runnable commands, scope and GPU validation.
This does not add a frozen LAMMPS pair style.

## Run the complete potential with ASE

Activate the environment containing DeePMD 3.2.0, deepmd-lr, deepmd-dpa4-les, and the workspace LES kernel.
Load the native training checkpoint through the patch calculator rather than `DeepPot` or the ordinary DeePMD ASE calculator.
The checkpoint loader restores its recorded model configuration and validates the loaded parameter keys.
The calculator evaluates the full energy, force, and virial with the current periodic cell.

```python
import numpy as np
from ase import units
from ase.io import read
from ase.md import MDLogger
from ase.md.velocitydistribution import MaxwellBoltzmannDistribution, Stationary
from ase.md.verlet import VelocityVerlet
from deepmd_dpa4_les.ase import LongRangeCalculator

atoms = read("initial.extxyz")  # Must include the cell and PBC flags.
atoms.calc = LongRangeCalculator("model.ckpt-35750.pt", device="cpu")
MaxwellBoltzmannDistribution(
    atoms, temperature_K=300, rng=np.random.default_rng(20261113)
)
Stationary(atoms)

dynamics = VelocityVerlet(
    atoms, timestep=0.25 * units.fs,
    trajectory="md.traj", loginterval=10,
)
logger = MDLogger(dynamics, atoms, "md.log", header=True, mode="w")
dynamics.attach(logger, interval=10)
dynamics.run(1000)
```

Use `device="cuda"` on a machine with the matching GPU environment.
This example is NVE with initial velocities sampled at 300 K, not a thermostat that holds the temperature at 300 K.
Use the ASE Langevin or another suitable thermostat for an NVT calculation.
Do not wrap calculator calls in `torch.no_grad()` or `torch.inference_mode()` because coordinate differentiation is required to obtain forces.
Fully periodic and isolated boundaries are supported by this LES adapter; partially periodic cells are rejected.

## Using LAMMPS as the MD engine

A Python `fix external pf/callback 1 1` adapter is a practical next integration path, but that adapter has not been implemented or validated in this workspace.
A Python driver must instantiate LAMMPS, register the callback, and load the checkpoint once.
At every force evaluation the callback must provide the current coordinates, element mapping, and cell to the complete LES model and return its total forces.
It must also provide the total energy and global virial through the fix-external API, with the correct units and tensor ordering.
A force-only callback does not provide complete thermodynamic output or the virial required for pressure control.
Use `units metal` for energies in eV, coordinates in angstrom, forces in eV/angstrom, and LAMMPS timesteps in ps.
An ASE timestep of 0.25 fs corresponds to `timestep 0.00025` in LAMMPS metal units.
Start with one MPI rank because the model needs the complete system, whereas domain-decomposed callback coordinates are local to each rank.
Do not add an independent Coulomb or kspace term on top of the full LES energy.

A native frozen-model deployment requires a cell-aware export interface and a matching LAMMPS runtime that evaluates the entire multipole LES potential.
It is a separate implementation task rather than an input-file setting.

## Verification on November 13, 2026

A real DPA4C CG checkpoint reproduced the export refusal.
The initial ASE attempt exposed missing LES boundary-adaptation overrides in DPA4CReadoutModel.
Those overrides were added only inside this independent patch directory, without modifying DeePMD-kit sources.
Regression tests cover both DPA4C readout architectures, direct-forward versus calculator energy/force/stress agreement, a Verlet step, boundary switching, and rejection of changes to trained LES physics.
The downloaded DPA4 linear and DPA4C CG checkpoints each passed a 192-atom CPU evaluation and one 0.25 fs Verlet step, with finite forces and stress and a nonzero LR energy contribution.
The ASE example above also passed a ten-step DPA4C run with initial thermal velocities, trajectory output, and an energy/temperature log.
The focused DPA4C-readout and multipole test suites passed all 33 tests.
This is an integration smoke test, not evidence of long-time MD stability.
The checkpoint results and sampled initial frames are in `smoke-output/md_deployment_20261113/`.
