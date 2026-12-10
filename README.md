# DPA4-LES Plugin

This separately installable plugin registers `model.type: "dpa4_les"` in DeePMD-kit 3.2.0's experimental PyTorch backend.
It combines the native DPA4 descriptor, its native `dpa4_ener` GLU energy fitting, and geometry-dependent latent multipoles over the shared descriptor features.
It depends on `deepmd-lr` for the charge head, total-charge projection, descriptor capture, and the original scalar electrostatic backends.
The multipole backend calls the pinned LES library's `les.module.ewald.Ewald` directly, including its charge, dipole, and quadrupole cross interactions.
All descriptor extensions are installed as runtime monkey patches from this directory.
The native tensor and explicit `l=2` heads require no edits to DeePMD-kit source files.
`patches/dpa4-vector-basis.patch` is a historical diff and must not be applied.
The adapter leaves CACE, desc_bridging, and the LES kernel sources unchanged.
`deepmd-lr` needs one small forward-compatible patch for the optional `long_range.charge_scale` key; see Installation.
The proposed two-layer Clebsch-Gordan multipole readout is specified in
[DPA4C_EQUIVARIANT_CG_READOUT.md](DPA4C_EQUIVARIANT_CG_READOUT.md); it is a
design guide, not an implemented feature.
The single-GPU nvalchemi multipole adapter is implemented in `deepmd_dpa4_les/nvalchemi.py`.
It reuses deepmd-lr's GPU neighbor search, integrators, logging and MD checkpoints while evaluating complete multipole LES energies and geometry response.
See [NVALCHEMI_MULTIPOLE_MD_REPORT.md](NVALCHEMI_MULTIPOLE_MD_REPORT.md) for installation, commands, tests and current limits.
The broader spatial-decomposition roadmap remains specified in [NVALCHEMI_MULTIPOLE_MD_IMPLEMENTATION.md](NVALCHEMI_MULTIPOLE_MD_IMPLEMENTATION.md).

## Installation

Python 3.11 through 3.13 with a working PyTorch installation.
The reference environment is a conda env `deepmd-les-dpa4`; any equivalent environment works.
Run these commands from the root of a clone of this repository.

The first two installations use `--no-deps` so that pip cannot re-resolve or downgrade the PyTorch and CUDA stack the environment was built for.
The last one is left to resolve dependencies, which is what installs `les` from its pinned commit.

```bash
# 1. DeePMD-kit 3.2.0 at the pinned tag.
git clone --depth 1 --branch v3.2.0 https://github.com/deepmodeling/deepmd-kit.git
python -m pip install --no-deps -e deepmd-kit

# 2. deepmd-lr at the pinned revision, plus the required charge-scale patch.
git clone https://github.com/AM3GroupHub/deepmd-lr.git
git -C deepmd-lr checkout dc6829490a503599c24d43dd3d2da7b25fb55839
git -C deepmd-lr apply "$(pwd)"/patches/0001-deepmd-lr-charge-scale.patch
python -m pip install --no-deps -e deepmd-lr

# 3. This package, which pulls `les` from its pinned GitHub commit.
python -m pip install -e .
```

`deepmd-lr` cannot be declared as a pip dependency: the patch has to be applied to its checkout before it is installed, so pip would either build an unpatched copy or fail to find the patched one, and its own metadata pins `deepmd-kit==3.2.0` plus a PyTorch range that a resolver may want to satisfy by replacing the installed build.
Install it with the patch first, then install this package.
The `deepmd.pt_expt` package entry point imports `deepmd_dpa4_les.register` automatically.
No `PYTHONPATH` setting or manual import is required for normal DeePMD usage.
Removing this editable installation removes the new model registration.
This is an independent adapter package, not a vendored copy of deepmd-lr's implementation.
`deepmd-lr` and `les` remain required runtime dependencies.

The `nvalchemi-toolkit-ops` and `ase` pins in `pyproject.toml` repeat what `deepmd-lr` declares, because step 2 installs it with `--no-deps` while this package imports both on entry: `deepmd_lr.lr.term` imports `nvalchemiops` at module scope, and `deepmd_dpa4_les/ase.py` subclasses `deepmd_lr`'s ASE calculator.
The `nvalchemi-toolkit-ops` extra for PyTorch is not requested; the reference environment installs it with a matching `torch>=2.11.0` and `warp-lang>=1.16.0` already present.

`patches/0001-deepmd-lr-charge-scale.patch` adds the optional `long_range.charge_scale` key (13 lines in `deepmd_lr/argcheck.py`) and its use in the charge head and model serialization (10 lines in `deepmd_lr/model/lr_model.py`).
Without it, `deepmd-lr` rejects any input carrying `charge_scale` in strict schema mode, and this plugin's scalar and multipole models cannot build.
Verify an applied checkout by running the same command with `--reverse --check`: it succeeds only when the patch is already in place.

## Established inputs

The only inputs this plugin treats as established are the eight `*.json` files
in `examples/`. They are byte-for-byte copies of the four perchlorate campaign
arms and their smoke variants, so each one is a configuration that was actually
built and run. The other files in `examples/` are nvalchemi runner scripts, not
training inputs:

| File | Model | Role |
| --- | --- | --- |
| `dpa4_les_linear_readout.json` | `dpa4_les` | Primary DPA4 arm; drives the production MD |
| `dpa4_les_linear_readout_smoke.json` | `dpa4_les` | Two-step variant of the same architecture |
| `dpa4c_les_cg_readout.json` | `dp_lr_dpa4c_readout` | DPA4C descriptor with the `cg_mlp` readout |
| `dpa4c_les_cg_readout_smoke.json` | `dp_lr_dpa4c_readout` | Two-step variant of the CG arm |
| `dpa4c_les_multipole_readout.json` | `dp_lr_dpa4c_readout` | Same model, default `scalar_gated` readout |
| `dpa4c_les_multipole_readout_smoke.json` | `dp_lr_dpa4c_readout` | Two-step variant of the scalar-gated arm |
| `dpa4_polar_bypass.json` | `dpa4_polar` | Standalone polarizability model, no energy head |
| `dpa4_polar_bypass_smoke.json` | `dpa4_polar` | Twenty-step smoke of the polar arm |

`examples/README.md` records the campaign `input.json` each file was copied
from, the full SHA-256 of every copy, the settings the four arms share, and what
distinguishes the smoke variants. The dataset paths inside them are absolute
perchlorate cluster paths, so they are records of what was run rather than
portable starting configs; copy one and change the copy instead of editing it.

Everything else in this README, including the schema snippets for the scalar
backends, the native tensor heads, and the `explicit_l2` polarizability
representation, documents supported configuration space. Those variants are
covered by the regression suite but do not have a shipped established input.

```bash
dp --pt-expt train examples/dpa4_les_linear_readout.json
```

Replace the dataset paths, select descriptor capacity and neighbor limits for the dataset, and converge the reciprocal resolution for the intended cell before a campaign.
The perchlorate settings are one converged recipe for one dataset, not a universal one.

The `descriptor.type` and `fitting_net.type` default to `dpa4` and `dpa4_ener` when omitted.
The original `pme`, `ewald`, and `isolated` methods retain deepmd-lr's schema and meaning.
Select the LES multipole kernel with the following `long_range` block:

```json
{
  "charge_net": {"neuron": [32, 16], "precision": "float64"},
  "multipole_net": {
    "max_order": 2,
    "neuron": [32, 16],
    "precision": "float64",
    "seed": 17
  },
  "reciprocal": {
    "method": "les",
    "boundary": "periodic",
    "dl": 2.0,
    "sigma": 1.0,
    "remove_self_interaction": true,
    "norm_factor": 90.4756
  }
}
```

`max_order` selects charges only (0), charges and dipoles (1), or charges, dipoles, and quadrupoles (2, the LES default).
Use `boundary: "isolated"` with nonperiodic data for the installed LES real-space kernel.
Partially periodic boundaries are rejected.
`dl` controls the reciprocal cutoff `k_max = 2*pi/dl`; converge it for the intended cells.
Changing `sigma`, `norm_factor`, or self subtraction after training is rejected because it changes the learned energy decomposition.
Omit the entire `long_range` block to obtain a native DPA4 SR control.

## Physical Conventions

Coordinates and cells use angstrom, energies use eV, forces use eV/angstrom, and charge-head outputs use elementary-charge units.
The charge head is a geometry-dependent network, with no atom-slot parameters.
Charges are projected onto zero total charge per frame by default.
The inherited `charge_spin` input can request a different frame total charge, using the reference plugin's convention.
The energy is `E_SR + E_LR`, with the complete geometry response of all predicted moments included in the LR force and symmetric virial.
The reciprocal branch supplies the long-range half of the Coulomb split; the short-range network learns the remaining contribution.
The reference backend's split parameter `alpha`, or the LES backend's Gaussian width `sigma`, must remain the same between training and inference.
The LES backend uses the Cheng LES kernel at the pinned commit, rather than reimplementing it or substituting the reference nvalchemiops scalar kernel.
An optional `long_range.alpha_net` fits a symmetric polarizability tensor for the installed LES kernel's one-step induced-dipole response.
Its invariant coefficient MLP uses the same `neuron`, `precision`, and `seed` settings as the permanent-moment edge head.
`long_range.alpha_net.output_scale` multiplies the fitted tensor before the LES response and defaults to one for compatibility.
Set it to `0.01` for the alpha readout scale used by the MACE water reference models.
The scale is saved in model configuration and portable serialization; it is neither a bound nor an alpha penalty.
The tensor basis is a weighted sum of isotropic identity and bond outer products; it allows nonzero trace and either sign, matching the unconstrained CACE-uiu response convention.
This response is not a self-consistent induced-dipole solve.
Induced-charge and charge-equilibration solves remain outside this patch.
`long_range.charge_scale` optionally rescales the charge-head output before the total-charge projection and defaults to one.

For periodic LES, the installed kernel evaluates the native structure factor and energy:

```text
S(k) = sum_i [q_i + i k.u_i - (1/2) k.Q_i.k] exp(i k.r_i)
E_LR = norm_factor/V sum_{k != 0} exp(-sigma^2 |k|^2/2) |S(k)|^2/|k|^2 - E_self
```

`q` has units e, `u` has units e*angstrom, and `Q` has units e*angstrom^2.
The native prefactor `90.4756` produces eV energies with these units; no CACE latent-charge rescaling is applied.
The omitted zero mode and optional Gaussian self subtraction follow the installed LES convention.
Charges are neutral by default; nonzero requested totals retain this zero-mode convention.
In particular, the quadrupole self term uses the traceless-tensor convention.

Native DPA4 exposes scalar node features at this interface.
An invariant edge MLP with default hidden layers `[32, 16]` predicts dipole and quadrupole coefficients from both endpoint features, element identities, and normalized distance.
A smooth quintic cutoff multiplies the following covariant geometric bases, where `r_ij = r_j - r_i` includes periodic images:

```text
u_i = sum_j c1_ij fcut(r_ij) r_ij
Q_i = sum_j c2_ij fcut(r_ij) [r_ij r_ij^T - |r_ij|^2 I/3]
```

This guarantees vector/tensor rotation covariance and symmetric traceless quadrupoles, rather than fitting Cartesian components independently from scalar features.
It is a finite covariant basis, not a general equivariant tensor network.

Outputs include `energy`, `force`, `virial`, `atom_energy`, `charge`, `charge_projection_shift`, `energy_short_range`, and `energy_long_range`.
LES also emits local `dipole` and `quadrupole` tensors, with zero tensors for disabled orders.
With the alpha head enabled, `dipole` includes the induced response, and `permanent_dipole`, `induced_dipole`, and `polarizability` expose the separate terms.
The native alpha tensor uses e-squared angstrom-squared/eV units.
The LES adapter attributes each frame's LR energy equally to its active charge sites; only the sum and its derivatives have physical meaning.
The original scalar backends keep deepmd-lr's atomic attribution.
The inherited `eps_inf` diagnostic scaling multiplies reported q/u/Q by `sqrt(eps_inf)`, defaults to 1, and does not change the trained energy.

## Supported Scope

The initial target is eager rectangular-batch E/F/virial training and inference with native `dp --pt-expt`.
The plugin retains deepmd-lr's rejection of graph-lower deployment, ragged LR batches, and per-atom LR virials.
DPA4C compression is rejected because it is specific to a different descriptor.
The inherited one-hop BEC shortcut is rejected for DPA4, whose multiple message-passing blocks need a full-response BEC calculation.
Hessian output with LR is rejected to prevent returning an SR-only Hessian.
LoRA, analytical bridging, spin wrappers, and branch-sharing configuration are not implemented here.
The installed deepmd-lr entry point enables EMA globally for training, even for inputs requesting otherwise; this plugin retains that dependency behavior.

## Checkpoint Inference

Use the eager full-forward interface to retain the electrostatic contribution.
The ordinary `DeepPot`/`dp test` graph-lower route and `dp freeze` are rejected when LR is enabled because that route does not supply the periodic cell.
The plugin's ASE calculator can load native training checkpoints and select fully periodic or isolated LES according to `Atoms.pbc`:

```python
from ase.io import read
from deepmd_dpa4_les.ase import LongRangeCalculator

atoms = read("frame.extxyz")
atoms.calc = LongRangeCalculator("model.ckpt.pt", device="cpu")
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
charges = atoms.get_charges()
```

Leave `compress=False` and omit external-field/BEC options for this initial adapter.

## Provenance

This adapter targets these upstream revisions:

- DeePMD-kit 3.2.0: `8cfd46e37448feca361ff3427a6c2b514ce5a2bb`.
- AM3GroupHub/deepmd-lr: `dc6829490a503599c24d43dd3d2da7b25fb55839`, plus `patches/0001-deepmd-lr-charge-scale.patch`.
- ChengUCB/les: `35b971a650cf30adb84fef7138761e81aa47b3a2`.

The adapter uses internal factory and schema helpers, so the revision pins matter beyond the dependency version strings.
Keep the sibling checkouts available for editable installations.
The LES dependency is pinned by commit, not by version string: `35b971a650cf30adb84fef7138761e81aa47b3a2` on `github.com/ChengUCB/les`.
This plugin calls `les.module.ewald.Ewald` directly, so an installation carrying a similar version string from a different source is not equivalent provenance.
The adapter's MIT license does not replace the LES dependency's CC-BY-NC-4.0 license.

## Native Dipole and Polarizability Heads

The native tensor mode instantiates DeePMD's actual `DipoleFitting` and `PolarFitting` modules.
It supplies their `gr` input from the final DPA4 equivariant node features before scalar readout, sharing the same descriptor evaluation as the SR and charge heads.
The default DPA4 scalar interface remains unchanged outside this opt-in mode.
See [DPA4_NATIVE_TENSOR_LES_IMPLEMENTATION.md](DPA4_NATIVE_TENSOR_LES_IMPLEMENTATION.md) for the equations, source map, units, output semantics, and validation evidence.

Apply the source patch once to the pinned sibling DeePMD checkout before using this mode:

```bash
git -C deepmd-kit apply --check "$(pwd)"/patches/dpa4-vector-basis.patch
git -C deepmd-kit apply "$(pwd)"/patches/dpa4-vector-basis.patch
```

Use `git apply --reverse --check` with the same patch to verify an already patched checkout.
An editable DeePMD installation uses this Python-only change without rebuilding C++.
Selecting native heads on an unpatched descriptor raises an explicit error.

The `examples/` inputs all use the linear readout, not this native mode, so this
section is the reference for it.
Replace the legacy `multipole_net` / `alpha_net` blocks with the following configuration:

```json
"tensor_fitting": {
  "dipole": {
    "neuron": [120, 120, 120],
    "precision": "float64"
  },
  "polarizability": {
    "neuron": [120, 120, 120],
    "precision": "float64",
    "fit_diag": false,
    "shift_diag": true,
    "output_scale": 0.01
  }
}
```

This mode requires `reciprocal.method: "les"` and final DPA4 node `lmax >= 1`.
The two head families cannot be combined in one configuration.
An omitted head or a head with `enabled: false` contributes zero.
An empty `tensor_fitting: {}` selects native mode with neither tensor head, which is a charge-only control.
Both native heads default to `[120, 120, 120]`, `tanh`, and float64.
The example chooses full-matrix polar fitting and an alpha output multiplier of `0.01`; schema defaults remain native diagonal fitting and multiplier `1.0`.
`sel_type` and `exclude_types` mask each head independently after fitting, including the native isotropic shift.
`fit_diag` refers to a diagonal matrix in the channel basis, not to a Cartesian diagonal constraint.
Neither polar parameterization imposes positive semidefiniteness.
The native isotropic shift buffer starts at zero and is not fitted from tensor statistics in this E/F-only integration.

The eager forward returns the existing `permanent_dipole`, `induced_dipole`, `dipole`, and `polarizability` outputs.
Here `dipole` means the on-site permanent plus induced contribution and excludes the charge-position term.

## DPA4C Equivariant Readout

The opt-in `dp_lr_dpa4c_readout` model type exposes intrinsic dipoles and polarizability tensors from the DPA4C descriptor's scalar, l=1, and l=2 features.
It is registered by this package's `deepmd.pt_expt` entry point and can be selected through the regular DeePMD input JSON schema.
The installed DeePMD-kit 3.2.0 command uses `--pt-expt` with a hyphen:

```bash
dp --pt-expt train input.json
```

Use `model.type: "dp_lr_dpa4c_readout"`, `model.descriptor.type: "dpa4c"`, and set `model.descriptor.lmax` to at least 2.
The optional `model.dpa4c_readout` object accepts `enabled`, `neuron`, `precision`, `dipole_scale`, and `polarizability_scale`.
The eager model output includes `atomic_intrinsic_dipole`, `intrinsic_dipole`, `atomic_polarizability`, and `polarizability`.
The model passes its intrinsic dipoles and polarizabilities to the multipole LES kernel, so the permanent-dipole and induced-response energies contribute to the predicted total energy.
Energy and force losses therefore train the charge, dipole, alpha, and shared descriptor parameters through the LES energy graph without requiring dipole or alpha labels.
The alpha head is still an unconstrained symmetric tensor unless a separate positive-definite transform is implemented for this readout.
Additional outputs make aggregation explicit:

| Output | Shape | Meaning |
| --- | --- | --- |
| `onsite_dipole` | `(nf, nloc, 3)` | Alias of `dipole`, in e angstrom |
| `global_onsite_dipole` | `(nf, 3)` | Sum of on-site moments |
| `coordinate_branch_dipole` | `(nf, 3)` | Sum of `charge * position + onsite_dipole` on the supplied coordinate branch |
| `global_polarizability` | `(nf, 3, 3)` | Sum of kernel alpha tensors, in e² angstrom²/eV |
| `polarizability_volume` | `(nf, 3, 3)` | Global alpha multiplied by `14.39964`, in angstrom³ |
| `isotropic_polarizability_volume` | `(nf,)` | One third of the volume tensor trace |
| `global_response_polarizability` | `(nf, 3, 3)` | Derivative of reported on-site dipole with respect to the kernel's uniform external field at fixed geometry |

The coordinate-branch dipole is not a Berry-phase or PBC-dephased polarization and changes if individual atoms are wrapped across a periodic boundary.
Reported charges and dipoles retain the inherited `sqrt(eps_inf)` convention; alpha and its volume output retain the raw kernel convention.
The response-alpha output includes that reporting factor and is zero when induction is disabled.
The response remains the installed LES one-step induction, with no self-consistent induced-dipole iteration.

E/F losses train the charge, native dipole, native polar, and shared descriptor parameters through LES.
Use `loss.type: "ener"` for this integration.
Joint tensor-label training, native quadrupole fitting, compiled export, and automatic tensor statistics are outside this implementation.

## DPA4C Equivariant Property Readout

`deepmd_dpa4_les.dpa4c_readout` provides an opt-in DPA4C readout for atomic intrinsic dipoles and symmetric polarizability tensors.
It captures the degree-wise moments during the same uncompressed descriptor pass, while preserving the regular `call_graph` outputs and the invariant energy path.
The capture observer installs only when this auxiliary API is first called, so energy-only inference does not carry its observer overhead.
The coefficient MLP reads the calibrated invariant descriptor and emits one scalar per `l=1` and `l=2` channel plus an isotropic scalar.
Those coefficients contract with DPA4C's raw equivariant moments, with its five-component `l=2` basis converted to an orthonormal symmetric-traceless Cartesian matrix.
The returned dipole is only the intrinsic atomic term; a charge-position term and molecular aggregation are task-specific additions.
The readout does not define unit conversion, dielectric scaling, target masking, or a tensor training loss.

The Python API is `call_graph_with_moments(descriptor, graph, atype, ...)` followed by `DPA4CEquivariantReadout(scalar_dim, l1_channels, l2_channels)(features)`.
See `tests/test_dpa4c_readout.py` for a one-pass descriptor example and rotational-covariance checks.
Compressed DPA4C evaluation is rejected for tensor properties because the current compressed CUDA operator returns invariant features only.
The default energy-only compressed path remains unchanged.
The descriptor/readout API is also available through the opt-in `dp_lr_dpa4c_readout` model type documented below.
The existing eager ASE and checkpoint paths for the `dpa4_les` model remain supported.
The staged freeze switch is `model.alpha_fitting.requires_grad_(False)` together with `model.set_induction_enabled(False)`; reverse both operations for the response stage.
Checkpoint model configuration and portable serialization retain the induction switch and tensor architecture, while an external stage driver remains responsible for restoring parameter freeze policy.

The readout accepts `architecture: "cg_mlp"` to use two real-CG tensor-product blocks instead of the compatibility scalar-gated head.
Its `hidden_irreps` setting gives the multiplicities in fixed `0e + 1o + 2e` order, for example `"8x0e + 8x1o + 8x2e"`.
The default remains `scalar_gated`, so existing configurations and checkpoints retain their previous behavior.
The CG implementation stores fixed coefficients as buffers and has no e3nn runtime dependency.
Each CG output component has unit coefficient L2 norm, and the retained paths into each output irrep are summed with `1/sqrt(number_of_paths)` scaling.
The alpha output is assembled as an isotropic scalar times `I/sqrt(3)` plus an orthonormal symmetric-traceless `l=2` tensor.
The tensor is symmetric by construction, while positive definiteness is not imposed.
The two-block CG path is covered by rotation and inversion covariance, alpha structure, serialization, and LES energy/force gradient tests in `tests/test_dpa4c_readout.py`.

## Runtime tensor interface and explicit l=2 alpha

The implementation is confined to this package.
`deepmd_dpa4_les/tensor_features.py` installs the graph-native interface when the plugin entry point loads.
The original default `descriptor.call_graph(...)` still returns `(scalar, None)`.
The optional named interface returns scalar, Cartesian vector, and packed `l=2` channels from one descriptor pass:

```python
features = descriptor.call_graph_with_tensor_features(
    graph, atype, include_vector=True, include_tensor_l2=True
)
# features.scalar: (N, C)
# features.vector: (N, C, 3)
# features.tensor_l2: (N, C, 5)
```

The maps are specific to the `dpmodel` / `pt_expt` backend.
They must not be copied into the separate legacy PyTorch SeZM backend.
The new interface is graph-native; the upstream dense `call` interface is unchanged.

Set `model.long_range.tensor_fitting.polarizability.representation` to `"explicit_l2"` and retain a final descriptor degree of at least two to use the scalar-gated STF head in `deepmd_dpa4_les/l2_fitting.py`.
The default `"native"` representation preserves native `PolarFitting` over Cartesian `l=1` channels.
The `explicit_l2` path has no shipped established input; switch
`tensor_fitting.polarizability.representation` in a copy of
[examples/dpa4_les_linear_readout.json](examples/dpa4_les_linear_readout.json)
to try it, or run the CLI smoke below.
The explicit head predicts one isotropic scalar and one invariant gate per `l=2` channel, with one shared gate across its five angular components.
`fit_diag`, `shift_diag`, and `scale` describe the native fitter and have no separate meaning for this head; normalized defaults are accepted, while nondefault values are rejected.
Both representations support the existing optional positive-definite transform, type masks, output scaling, and checkpoint paths.

The [runtime implementation and recovery report](DPA4_L2_RUNTIME_IMPLEMENTATION.md) records the tensor mathematics, audit resolution, source recovery, and validation.
The [MACE-style readout implementation report](DPA4_EQUIVARIANT_LINEAR_READOUT.md) documents the implemented direct `l=1` dipole, direct `l=0+2` alpha, and complete MACE `l=0+1+2` alpha paths.
Use `tensor_fitting.dipole.representation: "equivariant_linear"` with `tensor_fitting.polarizability.representation: "mace_linear"` for the matched MACE construction.
This is exactly what the established [examples/dpa4_les_linear_readout.json](examples/dpa4_les_linear_readout.json)
ships, so that file is the complete reference for it.
The tensor heads use channel mixing with no deep MLP; the full MACE alpha includes a nonlinear vector outer-product branch.
Actual MACE classes are compared on identical features, matched weights, and feature gradients in `tests/test_linear_readout.py`.
The new readouts pass O(3) tests on correctly transformed features; the integrated DPA4 model passes proper rotations, while activated DPA4 vector/l=2 features fail the separate improper-rotation probe.
See the implementation report and `smoke_linear_readout/summary.json` for this parity limitation and the final 133-pass, one-expected-failure suite.
Legacy representations retain their previous defaults and checkpoint interpretation.
Run the explicit interface through native CLI training and checkpoint reloads with:

```bash
python scripts/smoke_train.py --kernel les --native-tensors \
  --alpha-representation explicit_l2 --output smoke-output/new-explicit-l2-run
```

On November 5, 2026, with the upstream descriptor sources restored to `HEAD`, the plugin regression suite passed **95 tests** and the explicit `l=2` CLI smoke completed all three E/F steps.
The smoke checks strict training and EMA reloads, portable model serialization, ASE inference, and finite nonzero energy/force gradients reaching the charge, dipole, alpha, and descriptor parameters.

## Validation

Run the focused CPU checks with constrained thread counts:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
DP_INTRA_OP_PARALLELISM_THREADS=2 DP_INTER_OP_PARALLELISM_THREADS=1 \
python -m pytest -q tests
```

Validation on October 29, 2026 uses Python 3.12.7, CPU PyTorch 2.11.0, DeePMD-kit 3.2.0, LES 0.2.0, and nvalchemi-toolkit-ops 0.5.0 in `deepmd-les-dpa4`.

- Full plugin suite: **46 passed**, including the added induced-dipole response checks.
- Reference deepmd-lr registration/equivalence checks from the preceding adapter validation: **11 passed**.
- Existing desc_bridging DPA4 checks from the preceding adapter validation: **7 passed**.
- ASE checkpoint inference: full E/F agreement with direct inference, finite stress, and neutrality passed.
- Ruff lint and formatting checks passed.

The plugin checks cover fresh-process import order, input normalization, native SR equivalence, E/SR/LR decomposition, neutrality, nonzero geometry-dependent charges, finite-difference forces and shear virials, and force-loss gradients reaching the charge head and descriptor.
They also cover strict state-dict reload, portable serialization, multiframe charge constraints, periodic wrapping/translation invariance, and explicit refusal of unsupported partial-response outputs.
Multipole checks additionally compare directly against the installed q/u/Q kernel, check physical monopole units, test moment rotation covariance and quadrupole tracelessness, and finite-difference total forces and symmetric virials for periodic and isolated systems.
Both shared-descriptor and fallback force-loss paths propagate finite gradients into the charge head, moment head, and descriptor.
Induced-dipole tests cover direct LES kernel equality, force-loss gradients into all three heads, force/strain finite differences, tensor rotation covariance, strict checkpoint reload, and portable serialization.
Derivative tests activate native zero-initialized residual projections with seeded test-only perturbations, ensuring that geometry-response checks are nontrivial without changing production initialization.

Additional native-tensor validation on October 31, 2026:

- Full plugin regression suite: **71 passed**, including the then-current 16 native tensor tests.
- Final native tensor test file: **18 passed**, including two subsequently added direct-kernel and dielectric-reporting cases.
- Upstream DPA4 graph regression file: **20 passed**.
- Native tensor CLI training smoke: three E/F steps completed, with strict checkpoint, strict EMA, portable, and ASE reload checks passing.
- Ruff lint and formatting checks passed for the changed plugin files and DeePMD descriptor.

The native tests additionally cover both polar parameterizations, the Cartesian DPA4 vector basis, a single descriptor forward, selection/padding masks, separate E/F gradients into all heads, and staged freezing.
The detailed [implementation report](DPA4_NATIVE_TENSOR_LES_IMPLEMENTATION.md) records the mathematics, output units, response conventions, smoke diagnostics, and remaining limitations.

Run a tiny native CLI training and checkpoint-reload smoke test:

```bash
python scripts/smoke_train.py --kernel les --output smoke-output/new-multipole-run
```

The output directory must be empty.
The script limits CPU threads, writes four training and two validation frames with synthetic harmonic labels, runs three E/F training steps, and strictly reloads the native training checkpoint.
It checks finite energy, forces, virial, and charges, plus zero total charge and nonzero dipole/quadrupole predictions for LES.
It also reloads the checkpoint through the ASE calculator and compares its energy and forces with direct inference.
The original scalar run is `smoke-output/native-cli-v2/`.
The corrected multipole run is `smoke-output/multipole-les-v2/`, containing `input.json`, `train.log`, `lcurve.out`, `model.ckpt.pt`, and `result.json`.
Use `--kernel ewald` to exercise the original scalar route.
These three steps establish execution and checkpoint integrity, not scientific accuracy or convergence.
GPU execution and production-scale training remain untested.

Upstream torch JIT deprecation and CPU-only Warp/Triton warnings do not prevent the recorded checks from passing.

## Supervised DPA4 polar bypass

See [DPA4_POLAR_BYPASS.md](DPA4_POLAR_BYPASS.md) for the standalone `dpa4_polar` model, native tensor-loss configuration and checkpoint inference.
