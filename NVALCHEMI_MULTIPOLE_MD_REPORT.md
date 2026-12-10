# nvalchemi multipole LES MD implementation and GPU validation

The first single-GPU implementation is complete and has been tested on the pod's RTX 4090 with the resumed DPA4 linear-readout and DPA4C CG-readout checkpoints.
It runs the complete learned multipole potential using deepmd-lr's nvalchemi evaluator, GPU neighbor graph, integrators, trajectory/log output, and MD checkpoint machinery.
The supported execution uses one whole-system partition with fully periodic bulk boundary conditions and an uncompressed descriptor.
Spatial decomposition and multiple GPUs are explicitly rejected in this version.

## Code boundaries

All implementation changes are confined to this repository.
Neither DeePMD-kit nor deepmd-lr nor the LES library source was modified.
The one exception elsewhere is the `long_range.charge_scale` patch to deepmd-lr; see the Installation section of `README.md`.
Registration is opt-in so that importing the training plugin does not require optional nvalchemi packages.

- `deepmd_dpa4_les/model.py`: DPA4 shared capture and `local_long_range_outputs` with the saved native or geometric heads.
- `deepmd_dpa4_les/dpa4c_model.py`: the same local-output interface with a same-pass angular-moment capture for scalar-gated or CG readout.
- `deepmd_dpa4_les/multipole.py`: a derived `pbc` boundary property and the scalar backend's reciprocal-cache protocol.
- `deepmd_dpa4_les/nvalchemi.py`: opt-in public-entry dispatch, complete global LES differentiation, and local output VJP.
- `examples/run_nvalchemi_md.py`: runnable NVE/Langevin/Nose-Hoover command line with ETA, energy split, trajectory and MD restart state.
- `tests/test_nvalchemi_multipole.py`: native checkpoint reconstruction, numerical derivatives, head combinations, guards, scaling, and MD restart tests.

The existing ordinary forward and the new MD path use the same local head implementation.
The stored checkpoint's scales, alpha constraint, induction setting and charge convention are preserved.
The inherited full-forward currently applies `charge_scale` twice before projection; the adapter deliberately retains that historical convention for compatibility with already trained models.
This implementation does not redefine trained charge units or fix that convention during inference.

## Data and derivative flow

The public `deepmd_lr.nvalchemi.build_evaluator` still loads the native checkpoint and checks all model-state keys through its existing loader.
The optional dispatch recognizes an actual `LESMultipoleEnergy` instance and leaves the scalar deepmd-lr path unchanged.
The inherited evaluator owns the persistent GPU force buffer, cell, types and neighbor-list state.
The nvalchemiops integrator keeps positions, velocities and masses on the GPU and advances them through Warp views.
The adapter does not call an ASE calculator during MD.

One SR descriptor pass produces energy and captures all features needed by the local heads.
DPA4's native vector and l=2 features are captured through its existing tensor context.
DPA4C's shallow angular moments are captured during that same SR graph pass.
The local interface returns raw charge before global projection, permanent dipole, optional quadrupole and optional polarizability after their saved output scales.
Only owned atoms enter the global energy; the current whole-system partition owns every atom once and has no ghosts.

The global energy is

$$
E(R,H)=E_{\mathrm{SR}}(R,H)+E_{\mathrm{LES}}\bigl(R,H,q(R,H),u(R,H),Q(R,H),\alpha(R,H)\bigr).
$$

The projected total charge and any permitted simulation-time charge filter are applied once inside the global LES graph.
The real `LESMultipoleEnergy` calls the workspace `les.module.ewald.Ewald` with every enabled multipole and with alpha only when induction is enabled.
No additional monopole PME backend is inserted.
Reported dielectric scaling multiplies charge/dipole/quadrupole diagnostics by `sqrt(eps_inf)` and does not modify energy or forces.
Latent alpha retains its native convention and is not multiplied by that charge-only factor.

For clarity, let the differentiable local outputs be

$$
y=(q^{\mathrm{raw}},u,Q,\alpha),\qquad g_y=\frac{\partial E_{\mathrm{LES}}}{\partial y}.
$$

The global LES pass differentiates detached home-device leaves for the direct coordinate force, direct strain virial and output cotangents.
Each local output remains connected to its descriptor capture on the producing device.
The local scalar for the VJP is

$$
L_{\mathrm{resp}}=g_q\cdot q^{\mathrm{raw}}+g_u:u+g_Q:Q+g_\alpha:\alpha.
$$

DeepMD's graph-lower forward creates a detached edge-vector leaf.
The implementation therefore differentiates this scalar first onto that captured edge leaf and then through the original GPU graph's edge vectors back to coordinates and symmetric strain.
This two-stage chain rule retains geometry response without constructing a cross-device autograd graph.

$$
F=F_{\mathrm{SR}}-\left.\frac{\partial E_{\mathrm{LES}}}{\partial R}\right|_y-\frac{\partial L_{\mathrm{resp}}}{\partial R},
$$

$$
W=W_{\mathrm{SR}}-\left.\frac{\partial E_{\mathrm{LES}}}{\partial\epsilon}\right|_y-\frac{\partial L_{\mathrm{resp}}}{\partial\epsilon}.
$$

Strain acts on global coordinates, cell and local edge vectors.
Stress uses ASE's convention `-virial/volume`.
The LES reciprocal cache method is a documented no-op because the existing LES kernel constructs reciprocal vectors inside its own differentiable energy calculation.
Detaching cached reciprocal vectors would discard cell derivatives.

## Usage on the pod

The pod environment already contains nvalchemiops, Warp, the matching PyTorch build, DeePMD-kit, deepmd-lr, the LES kernel and this patch.
The reference environment executable is `/root/venvs/deepmd-les-dpa4/bin/python`; use any Python with the dependencies of `README.md` installed.
No frozen artifact is required.

```python
from ase import units
from ase.io import read
from deepmd_dpa4_les.nvalchemi import install_nvalchemi_patch

install_nvalchemi_patch()
from deepmd_lr.nvalchemi import build_evaluator, VelocityVerlet

atoms = read("initial.extxyz")
evaluator = build_evaluator(
    "best_mace_ema.pt", atoms, devices=["cuda:0"], compute_virial=False,
)
md = VelocityVerlet(
    evaluator, atoms, timestep=0.25 * units.fs,
    logfile="md.log", loginterval=10,
    trajectory="md.traj", traj_interval=10,
    checkpoint="md_state.npz", checkpoint_interval=1000,
)
md.run(1000)
md.close()
```

Initialize velocities or run a thermostat stage before a production NVE trajectory.
The command-line runner samples initial thermal velocities with a recorded seed and removes initial center-of-mass motion.
It supports NVE, Langevin NVT and Nose-Hoover-chain NVT.

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  python examples/run_nvalchemi_md.py \
  /absolute/path/to/best_mace_ema.pt initial.extxyz \
  --output /absolute/path/to/new_md_directory \
  --ensemble langevin --temperature-K 300 --timestep-fs 0.25 \
  --steps 1000 --log-interval 10 --trajectory-interval 10
```

The output directory must be new so the runner cannot overwrite a previous trajectory.
`md.log` includes step, time, temperature, energy, milliseconds per step, ETA, SR energy and LES energy.
`md.traj` is an ASE trajectory containing positions, cell, energy, forces, charges and velocities at the requested interval.
`md_state.npz` is the integrator restart state, distinct from the model checkpoint.
`manifest.json` records model/structure hashes, arguments, kernel settings, final status and elapsed time.

Restore a trajectory through the same integrator class and evaluator:

```python
md = VelocityVerlet.from_checkpoint(evaluator, atoms, "md_state.npz")
md.run(1000)
```

## Validation completed November 14, 2026

The pod GPU is an NVIDIA GeForce RTX 4090.
Both production checkpoints use the original E/F-only water split and the additional decaying-learning-rate continuation.
The initial bulk test structure contains 192 atoms.

The new GPU acceptance suite passes all 17 tests.
It covers both DPA4C readouts, DPA4 linear/geometric heads, charge-only and quadrupole paths, induction on/off, total-charge projection, charge filter, dielectric reporting, persistent force-buffer pointers, unsupported-option guards, strict native-state reconstruction, MD save/restore, a Langevin smoke, and unchanged dispatch of the original monopole driver.
Float64 tiny-model coordinate and symmetric-strain finite differences pass with `rtol=3e-5` and `atol=2e-6` in their corresponding force/virial units.
The existing local model, multipole, induced, native tensor, linear tensor and import-order regression selection passes 128 tests with one pre-existing expected failure.
Lint passes for the changed implementation and test files.

For production checkpoints, comparisons against ASE full forward agree in total energy, force and stress at tolerances appropriate to their float32 descriptor and float64 readout.
Observed stress differences on the initial structure are around `1e-9 eV/angstrom^3`.
The GPU neighbor list has nondeterministic edge ordering, so bitwise identity is not expected for these mixed-precision models.

Production finite differences are noisy if the displacement is too small.
At `2e-5` angstrom, cancellation and float32 descriptor rounding produce misleading force discrepancies up to roughly `0.1 eV/angstrom` in repeated evaluations.
A step-size sweep down from `0.002` angstrom reduces the initial sampled maximum force errors below `0.001 eV/angstrom` for both arms at the largest tested step.
This behavior is recorded separately from the tighter float64 mathematical derivative regression tests.
No force correction or parameter change was applied to obtain agreement.

### Short NVE, NVT and pressure-interface checks

NVE runs at both timesteps start from the same 300 K-sampled velocities and cover the same 25 fs interval.
The table reports total-energy RMS fluctuations, not a fitted long-time energy-drift rate.

| Arm | RMS at 0.25 fs (meV/atom) | RMS at 0.125 fs (meV/atom) | RMS ratio |
|---|---:|---:|---:|
| DPA4 linear | 0.004637 | 0.001156 | 4.0105 |
| DPA4C CG | 0.004664 | 0.001165 | 4.0054 |

The approximately fourfold reduction is consistent with second-order Verlet timestep error.
Each model additionally passed 20 steps of Langevin NVT and 20 steps of Nose-Hoover-chain NVT with finite state.
Both passed a three-step isotropic MTK NPT mechanical smoke with finite virial, pressure and cell updates.
The NPT check validates the interface only; it does not establish ensemble sampling, liquid density or long-time barostat stability.

![Short NVE total-energy change](smoke-output/nvalchemi_gpu_20261114/nve_energy.png)

### Performance probe

Both force paths were warmed before 15 evaluations of the same small changing structures on the same GPU.
These are short diagnostic measurements and do not establish a general performance ranking.

| Arm | nvalchemi force call (ms) | ASE full-forward force call (ms) |
|---|---:|---:|
| DPA4 linear | 107.34 | 103.39 |
| DPA4C CG | 72.97 | 81.88 |

The adapter does not produce a demonstrated speedup for DPA4 on this 192-atom case.
Its current benefit is a correct full-potential integration into the existing GPU MD driver and its state/output machinery.
Further profiling is needed before optimizing head-response backpropagation or making throughput claims for larger cells.
Peak PyTorch allocation with both evaluator and ASE reference models simultaneously loaded was approximately 967 MiB for DPA4 and 133 MiB for DPA4C; these are not dedicated single-model production-memory measurements.

## Current limits and next stages

- Only one whole-system GPU partition is enabled.
- Compression, slab/mixed/isolated PBC, per-atom LR virials, BEC evaluation and applied-field dynamics are not supported by this adapter.
- Original charge scale and kernel conventions are preserved for checkpoint compatibility.
- Multipole diagnostic tensors are available through the evaluator; the standard trajectory writer currently stores its existing energy/force/charge/velocity fields.
- Long trajectories, Raman observables and production NPT sampling have not been validated here.

The local output/capture interface is ready for a later owned-output gather and cotangent scatter implementation.
Before enabling partitioning, DPA4 needs receptive-field-aware halo graphs or layerwise communication because its descriptor can contain multiple message-passing blocks.
The existing scalar driver's one-hop owned-destination graph cannot automatically be reused as a proof of exact DPA4 decomposition.
DPA4C partitioning also needs explicit multi-partition and device-order invariance tests.
A single available GPU can test repeated-device partitions, but cannot establish inter-GPU transfer correctness or scaling.

## Saved evidence

The complete local and pod artifacts are in `smoke-output/nvalchemi_gpu_20261114/`.
They include production NVE/NVT/NPT logs, short trajectories, checkpoint hashes, source hashes, the finite-difference step sweep, GPU test output, local regression output and the command-line runner smoke.
No long production MD campaign was launched as part of this implementation.
