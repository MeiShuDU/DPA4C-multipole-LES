> Implementation update, November 5, 2026: source-file descriptor patches have been recovered.
> Native tensor features are now installed at runtime by this package.
> The explicit `l=2` head and current validation are documented in [DPA4_L2_RUNTIME_IMPLEMENTATION.md](DPA4_L2_RUNTIME_IMPLEMENTATION.md).
> Any source-patch instructions below describe the historical implementation and must not be applied.

# Native DPA4 Tensor Fitting Coupled to LES

Implementation and local validation date: October 31, 2026.

## 1. Implemented Design

This implementation connects DeePMD-kit 3.2.0's actual `DipoleFitting` and `PolarFitting` modules to the DPA4-LES energy model.
The heads consume the scalar DPA4 descriptor and a Cartesian vector basis extracted from the same DPA4 evaluation.
Their permanent dipoles and atomic polarizabilities enter the installed workspace LES multipole kernel.
Energy and force losses propagate through that kernel, both tensor heads, the charge head, and the shared descriptor.

The energy model is

$$
E_{\mathrm{total}}(\mathbf r,\mathbf H)
=E_{\mathrm{SR}}^{\mathrm{DPA4}}(\mathbf r,\mathbf H)
+E_{\mathrm{LES}}\left(q(\mathbf r,\mathbf H),
\boldsymbol\mu^{\mathrm{perm}}(\mathbf r,\mathbf H),
\boldsymbol\alpha(\mathbf r,\mathbf H);
\mathbf r,\mathbf H\right).
$$

Here the SR head is still the native `dpa4_ener` GLU fitting network.
The charge fitting and total-charge projection retain the existing deepmd-lr implementation.
The new native tensor mode has no quadrupole head, so quadrupoles passed to LES are absent and the corresponding diagnostic output is zero.

The old edge-based `multipole_net` and `alpha_net` remain available for existing models.
Native mode is selected explicitly with `long_range.tensor_fitting` and rejects simultaneous use of either legacy head block.
The original design document remains at `deepmd_dpa4_les/DPA4_NATIVE_TENSOR_LES_DESIGN.md`.

## 2. Shared DPA4 Tensor Basis

### 2.1 Descriptor Interface

Previously, DPA4's graph interface returned a scalar descriptor and `None` for the rotational fitting input.
The source patch adds a keyword-only opt-in argument:

```python
scalar, basis = descriptor.call_graph(
    graph, atype_flat, return_vector_basis=True
)
```

The original call without this argument still returns `(scalar, None)`.
The scalar descriptor is unchanged.
The additional tensor is extracted from the final equivariant node features before scalar readout, rather than reconstructed from scalar features or a second backbone evaluation.
The final node angular cutoff must satisfy `node_readout_lmax >= 1`.

For a batch containing a total of N nodes and C DPA4 channels, the two outputs have shapes

$$
\mathbf h\in\mathbb R^{N\times C},
\qquad
\mathbf G\in\mathbb R^{N\times C\times3}.
$$

### 2.2 Cartesian Conversion

The local DPA4/Wigner convention packs the three l=1 rows as negative y, negative z, and positive x.
If X denotes the final equivariant feature array, the Cartesian row vector for channel a is

$$
\mathbf G_{i,a,:}
=\left(X_{i,3,0,a},-X_{i,1,0,a},-X_{i,2,0,a}\right).
$$

The code uses `stack` and a precision cast, preserving the complete autograd graph.
The same array-API implementation is inherited by the experimental PyTorch descriptor and is also usable by the NumPy dpmodel descriptor.
Both backends are compared after descriptor serialization in the native tests.

For a proper Cartesian rotation U, using row-vector storage,

$$
\mathbf G_i' = \mathbf G_i\mathbf U^{\mathsf T},
\qquad
\mathbf h_i'=\mathbf h_i.
$$

The basis is a set of learned equivariant channels, not an orthonormal local coordinate frame.
Native tensor fitting only requires its stated equivariance and compatible shape.

### 2.3 Descriptor Sharing

The model temporarily requests this basis inside the existing descriptor-capture context.
The SR head, charge head, dipole head, and polar head therefore use the same scalar features and geometry graph.
A test counts calls to `_run_graph` and verifies that a complete model forward evaluates the backbone once.
The temporary method wrapper is restored in a `finally` block.
This follows the existing eager deepmd-lr capture mechanism and is not intended for concurrent forwards on the same model instance or compiled export.

## 3. Native Permanent Dipole

The actual native `DipoleFitting` predicts C invariant channel coefficients from the scalar descriptor.
Writing the configured external output multiplier as s_mu, its output is

$$
\mathbf c_i=f_\mu(\mathbf h_i),
\qquad
\boldsymbol\mu_i^{\mathrm{perm}}
=s_\mu\sum_{a=1}^{C}c_{i,a}\mathbf G_{i,a}.
$$

This is the native coefficient-times-`gr` contraction, with `embedding_width=C`.
It is not an unconstrained regression of three Cartesian coordinates.
Under rotation,

$$
\boldsymbol\mu_i^{\mathrm{perm}\prime}
=\mathbf U\boldsymbol\mu_i^{\mathrm{perm}}.
$$

The schema defaults are three hidden layers of width 120, `tanh`, residual time-step connections, and float64 fitting parameters.
The head can be omitted or disabled without creating a trainable tensor contribution.

## 4. Native Atomic Polarizability

### 4.1 Diagonal Channel Matrix

With `fit_diag: true`, the actual native `PolarFitting` predicts C coefficients:

$$
\mathbf a_i=f_\alpha(\mathbf h_i),
\qquad
\boldsymbol\alpha_i
=s_\alpha s_{t_i}
\left[
\mathbf G_i^{\mathsf T}\operatorname{diag}(\mathbf a_i)\mathbf G_i
+b_{t_i}\mathbf I
\right].
$$

Here s_alpha is the adapter's `output_scale`, s_t is native `scale`, and b_t is the native isotropic-shift buffer when `shift_diag` is enabled.
When the shift is disabled, its term is absent.
Diagonal fitting describes the channel matrix, not a restriction to a Cartesian diagonal tensor.

### 4.2 Full Channel Matrix

With `fit_diag: false`, the fitting network predicts C squared coefficients:

$$
\widehat{\mathbf A}_i
=\operatorname{reshape}_{C\times C}f_\alpha(\mathbf h_i),
\qquad
\mathbf A_i
=\frac{\widehat{\mathbf A}_i+\widehat{\mathbf A}_i^{\mathsf T}}{2},
$$

$$
\boldsymbol\alpha_i
=s_\alpha s_{t_i}
\left[
\mathbf G_i^{\mathsf T}\mathbf A_i\mathbf G_i+b_{t_i}\mathbf I
\right].
$$

For C=32, the final coefficient layer has 32 outputs for diagonal fitting and 1024 for full fitting.
Both produce a symmetric 3 by 3 Cartesian tensor.
The example selects full fitting, while the schema retains the native diagonal default.

The transformation law is

$$
\boldsymbol\alpha_i^{\prime}
=\mathbf U\boldsymbol\alpha_i\mathbf U^{\mathsf T},
\qquad
\boldsymbol\alpha_i^{\mathsf T}=\boldsymbol\alpha_i.
$$

Neither construction enforces positive semidefiniteness, bounds eigenvalues, or adds an alpha penalty.
The multiplier `0.01` changes the output and gradient scale but does not provide such a bound.

### 4.3 Shift and Rank Limitations

The native isotropic shift is a buffer initialized to zero.
This E/F integration does not run tensor-label statistics fitting and does not turn that buffer into a trainable parameter.
Therefore, its initial zero value stays zero during ordinary E/F optimization.
Without a nonzero isotropic shift, the rank of the predicted alpha cannot exceed the rank of G.
If the vector basis vanishes in a highly symmetric environment, the corresponding alpha also vanishes.
This is a property of the chosen native parameterization that matters for future isolated-atom and isotropic-response applications.

## 5. Charge Projection and Masking

The existing charge head predicts raw charges and projects them onto the requested frame total.
For active-atom mask m and active count N_active, the projection can be written as

$$
q_i=m_i\left[
s_q q_i^{\mathrm{raw}}
-\frac{\sum_jm_j s_q q_j^{\mathrm{raw}}-Q_{\mathrm{target}}}
{N_{\mathrm{active}}}
\right],
\qquad
\sum_iq_i=Q_{\mathrm{target}}.
$$

The default target is zero.
No atom-slot charge parameters are introduced.

Each native tensor head supports its own `sel_type` and `exclude_types` in addition to the global active-atom mask.
Negative atom types are replaced with a safe type for the fitter lookup and then masked out.
The final mask is applied after the native fitting call so that the isotropic shift cannot leak onto excluded or padded atoms.
Head-level tests explicitly cover a nonzero shift on excluded, padded, and globally masked entries.

## 6. LES Induction and Energy

The adapter passes q, permanent dipoles, and alpha directly to the installed `les.module.ewald.Ewald` implementation.
It does not replace the Coulomb kernel or implement a second electrostatic calculation.
The kernel retains its reciprocal cutoff, Gaussian width, self-interaction handling, and existing periodic or isolated boundary conventions.

At zero applied external field, the installed response is one-step induction:

$$
\mathbf E_i^{\mathrm{perm}}
=\mathbf E_i[q,\boldsymbol\mu^{\mathrm{perm}};\mathbf r,\mathbf H],
\qquad
\boldsymbol\mu_i^{\mathrm{ind}}
=\boldsymbol\alpha_i\mathbf E_i^{\mathrm{perm}},
$$

$$
U_{\mathrm{ind}}
=-\frac12\sum_i
\mathbf E_i^{\mathrm{perm}\mathsf T}
\boldsymbol\alpha_i\mathbf E_i^{\mathrm{perm}},
\qquad
E_{\mathrm{LES}}=E_{\mathrm{perm}}+U_{\mathrm{ind}}.
$$

Induced dipoles do not feed back into the field in a self-consistent iteration.
Consequently, this model should not be interpreted as a converged interacting induced-dipole model.
The reported on-site dipole is

$$
\boldsymbol\mu_i^{\mathrm{on-site}}
=\boldsymbol\mu_i^{\mathrm{perm}}+\boldsymbol\mu_i^{\mathrm{ind}}.
$$

The native tests compare model LR energies and induced dipoles directly with the installed kernel for periodic and isolated boundaries.
They also differentiate the kernel's returned induced dipoles with respect to its uniform external-field input, at fixed geometry:

$$
\frac{\partial\sum_i\boldsymbol\mu_i^{\mathrm{ind}}}
{\partial\mathbf E^{\mathrm{ext}}}
=\sum_i\boldsymbol\alpha_i.
$$

This verifies the response convention and is not a claim that the kernel implements a complete finite-field thermodynamic energy functional.

## 7. Forces, Virials, and Training Gradients

Every geometry-dependent head remains on the energy graph.
The force therefore includes explicit electrostatic geometry derivatives and the response of predicted charges, dipoles, and alpha:

$$
\mathbf F_i=-\frac{dE_{\mathrm{total}}}{d\mathbf r_i},
$$

$$
\frac{dE_{\mathrm{LES}}}{d\mathbf r_i}
=\frac{\partial E_{\mathrm{LES}}}{\partial\mathbf r_i}
+\sum_j\frac{\partial E_{\mathrm{LES}}}{\partial q_j}
\frac{\partial q_j}{\partial\mathbf r_i}
+\sum_j\frac{\partial E_{\mathrm{LES}}}{\partial\boldsymbol\mu_j^{\mathrm{perm}}}
\cdot\frac{\partial\boldsymbol\mu_j^{\mathrm{perm}}}{\partial\mathbf r_i}
+\sum_j\frac{\partial E_{\mathrm{LES}}}{\partial\boldsymbol\alpha_j}
:\frac{\partial\boldsymbol\alpha_j}{\partial\mathbf r_i}.
$$

In the shared path, DeePMD owns the descriptor's edge-vector leaf.
The LR calculation differentiates through that captured leaf and uses the existing `edge_force_virial` operation to accumulate its atom-force and strain contributions.
The response virial is symmetrized consistently with the model's symmetric-strain convention.
The fallback path reruns the descriptor on strained geometry and is separately compared with the shared path.

Training uses `create_graph=True` for force construction.
Thus a force loss differentiates mixed geometry/parameter derivatives instead of stopping at the force tensor:

$$
\frac{\partial\mathbf F_i}{\partial\theta}
=-\frac{\partial^2E_{\mathrm{total}}}{\partial\theta\,\partial\mathbf r_i}.
$$

The existing E/F loss schedule is retained.
There is no new alpha regularizer or direct tensor-label term.
Separate energy-loss and force-loss backward tests verify finite, nonzero gradients in the charge head, dipole head, polar head, and descriptor in both float64 and float32 configurations.
Coordinate and normal/shear-strain finite differences independently check total forces and symmetric virials.

## 8. Units and Observable Semantics

### 8.1 Kernel Units

The model uses the following kernel conventions:

| Quantity | Unit |
| --- | --- |
| Position and cell | angstrom |
| Energy | eV |
| Force | eV/angstrom |
| Charge | elementary charge |
| Permanent and induced dipole | elementary charge times angstrom |
| Electric field | eV/(elementary charge times angstrom) |
| Alpha | elementary charge squared times angstrom squared/eV |

The polarizability volume is alpha divided by 4 pi epsilon_0.
Using the existing LES physical prefactor convention,

$$
K_{\mathrm C}=\frac{90.4756}{2\pi}
\simeq14.39964\;\mathrm{eV\,angstrom}/e^2,
$$

$$
\boldsymbol\alpha_{\mathrm{volume}}[\mathrm{angstrom}^3]
=K_{\mathrm C}\boldsymbol\alpha_{\mathrm{kernel}},
\qquad
\alpha_{\mathrm{iso,volume}}
=\frac13\operatorname{Tr}\boldsymbol\alpha_{\mathrm{volume}}.
$$

The numerical conversion is a unit conversion and does not follow arbitrary user changes to the kernel's interaction normalization.
Negative volume values remain possible because alpha is unconstrained.

### 8.2 Dielectric Reporting Factor

The existing `eps_inf` convention scales reported charges and dipoles while leaving the learned energy unchanged:

$$
s_\varepsilon=\sqrt{\varepsilon_\infty},
\qquad
q_i^{\mathrm{reported}}=s_\varepsilon q_i,
\qquad
\boldsymbol\mu_i^{\mathrm{reported}}=s_\varepsilon\boldsymbol\mu_i.
$$

`polarizability`, its sum, and its volume conversion remain in the raw kernel convention.
`global_response_polarizability` instead describes the derivative of the reported on-site dipole with respect to the kernel external-field variable:

$$
\boldsymbol\alpha_{\mathrm{reported\ response}}
=s_\varepsilon\sum_i\boldsymbol\alpha_i
$$

when induction is enabled, and is zero when induction is disabled.
This distinction avoids silently mixing reporting scale with kernel alpha units.

### 8.3 Dipole and PBC Branch

An on-site dipole sum does not include the dipole carried by charges at atomic positions.
The explicit coordinate-branch output is

$$
\mathbf M_{\mathrm{branch}}
=\sum_i\left(q_i^{\mathrm{reported}}\mathbf r_i
+\boldsymbol\mu_i^{\mathrm{on-site,reported}}\right).
$$

For neutral charge, this expression is invariant under a uniform translation if the same unwrapped coordinate branch is retained.
For nonzero net charge, a uniform translation by a changes it by the reported net charge times a.
Independent wrapping of atoms under PBC changes its charge-position contribution.
It is therefore neither a Berry-phase polarization nor CACE's finite-wavevector dephased polarization.
No BEC convention or acoustic-sum-rule correction is introduced here.

### 8.4 Eager Output Contract

| Key | Shape | Interpretation |
| --- | --- | --- |
| `charge` | `(nf,nloc)` | Projected, reported charge |
| `permanent_dipole` | `(nf,nloc,3)` | Reported native permanent moment |
| `induced_dipole` | `(nf,nloc,3)` | Reported LES one-step response |
| `dipole`, `onsite_dipole` | `(nf,nloc,3)` | Sum of the preceding two moments |
| `global_onsite_dipole` | `(nf,3)` | Sum over atomic on-site moments |
| `coordinate_branch_dipole` | `(nf,3)` | Charge-position plus on-site dipole on the supplied branch |
| `polarizability` | `(nf,nloc,3,3)` | Atomic kernel alpha |
| `global_polarizability` | `(nf,3,3)` | Sum of atomic kernel alpha |
| `polarizability_volume` | `(nf,3,3)` | Global volume tensor in angstrom cubed |
| `isotropic_polarizability_volume` | `(nf,)` | Trace of volume tensor divided by three |
| `global_response_polarizability` | `(nf,3,3)` | Screened, switch-aware response to the kernel field |

The existing energy, force, virial, SR/LR decomposition, quadrupole, and charge-projection diagnostic outputs are preserved.

## 9. Configuration, Persistence, and Staging

The complete example is [examples/water_native_tensor.json](examples/water_native_tensor.json).
Its native heads use `[120,120,120]`, float64, full-matrix polar fitting, and alpha output scale `0.01`.
The complete example passes DeePMD input normalization and constructs a `DPA4LESModel` with actual `DipoleFitting` and `PolarFitting` modules and 509,685 trainable parameters.
Dataset paths in the example are placeholders and its training budget is an example, not a newly launched campaign.
The production LES splitting parameters should be selected and kept consistent with the campaign.

```json
"long_range": {
  "charge_net": {"neuron": [32, 16], "precision": "float64"},
  "tensor_fitting": {
    "dipole": {"neuron": [120, 120, 120], "precision": "float64"},
    "polarizability": {
      "neuron": [120, 120, 120],
      "precision": "float64",
      "fit_diag": false,
      "output_scale": 0.01
    }
  },
  "induction_enabled": true,
  "reciprocal": {"method": "les", "dl": 2.0, "sigma": 1.0}
}
```

Missing or disabled heads contribute zero.
An empty `tensor_fitting` object selects a charge-only native-mode control.
An enabled tensor head on an unpatched descriptor raises an explicit source-patch error.
Native tensor mode is rejected for the scalar `pme`, `ewald`, and `isolated` backends; isolated LES remains available through `method: "les", boundary: "isolated"`.

Strict training checkpoints retain actual head parameters and the model configuration.
Portable serialization records the native fitter dictionaries, output multipliers, kernel settings, and induction switch.
Deserialization dispatches through native `BaseFitting.deserialize` and preserves the legacy format path for old models.
The native modules retain the existing `multipole_fitting` and `alpha_fitting` attribute names so the stage controls remain usable.

For an alpha-frozen stage:

```python
model.alpha_fitting.requires_grad_(False)
model.set_induction_enabled(False)
```

For the subsequent response stage:

```python
model.alpha_fitting.requires_grad_(True)
model.set_induction_enabled(True)
```

The same model parameters and output scales are retained across the switch.
Disabling induction removes induced dipoles and their energy contribution while preserving alpha diagnostics.
Enabling a nonzero alpha can change the energy immediately, so the switch is not an assertion of continuous energy across stages.
The external training driver must restore freeze policy and include alpha parameters in the optimizer when it unfreezes them.
The test performs an optimizer step while alpha is frozen, verifies unchanged parameters, then enables induction and verifies nonzero alpha gradients.
It does not implement a new automatic epoch-stage scheduler.

## 10. Source Construction

| File | Responsibility |
| --- | --- |
| `../deepmd-kit-3.2.0/deepmd/dpmodel/descriptor/dpa4.py` | Opt-in Cartesian l=1 basis from the existing graph forward |
| `patches/dpa4-vector-basis.patch` | Portable copy of the exact additive DeePMD source change |
| `deepmd_dpa4_les/native_tensor.py` | Native head construction, dimension injection, validation, output multipliers, masks, and volume conversion constant |
| `deepmd_dpa4_les/argcheck.py` | Native head schema under `long_range.tensor_fitting` |
| `deepmd_dpa4_les/model.py` | Shared basis capture, head evaluation, LES coupling, force/virial assembly, observables, and persistence |
| `tests/test_native_tensor.py` | Native-specific mathematical, gradient, mask, staging, and persistence checks |
| `scripts/smoke_train.py` | End-to-end CLI training, checkpoint/EMA/ASE reload, and gradient diagnostics |
| `examples/water_native_tensor.json` | Normalizable native-mode E/F input |

No CACE, deepmd-lr, or LES kernel source is modified by this implementation.
The DeePMD Python source patch is active in the local editable installation and requires no C++ rebuild.
The portable patch is reverse-application checked against the modified checkout.

## 11. Local Validation

### 11.1 Environment and Tests

Validation used Python 3.12, CPU PyTorch 2.11, the pinned DeePMD-kit 3.2.0 checkout, and the editable LES library.
CPU thread counts were limited to two.
The original source baseline is DeePMD commit `8cfd46e37448feca361ff3427a6c2b514ce5a2bb` plus the supplied additive patch.

The plugin regression run passed 71 tests, including the then-current 16 native tensor tests.
Two further direct-kernel/screening cases were added afterward and checked together with the final native test file.
The upstream DPA4 graph regression file passed all 20 tests.
The final native tensor file passed all 18 tests in 10.24 seconds, including both additional direct-kernel/screening cases.
Ruff lint and formatting checks passed for all changed plugin Python files and the modified DeePMD descriptor.
The DeePMD source diff passed whitespace checks, and the supplied portable patch passed reverse-application checks against the modified checkout.

The native tests cover both polar parameterizations, rotation covariance, translation invariance, scalar-interface compatibility, one descriptor evaluation, batched aggregation, head selection, shift/padding masks, optional heads, invalid configurations, NumPy/Torch basis parity, strict and portable reload, one-step field response, direct kernel agreement, output screening, shared/fallback agreement, staged freezing, and E/F backpropagation.
Finite-difference tests cover coordinate forces and normal/shear virials.
Seeded test-only perturbations activate DPA4's zero-initialized residual projections for derivative checks, without changing production initialization.

### 11.2 End-to-End CLI Smoke

The native smoke command was

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
DP_INTRA_OP_PARALLELISM_THREADS=2 DP_INTER_OP_PARALLELISM_THREADS=1 \
python scripts/smoke_train.py \
  --kernel les --native-tensors \
  --output smoke-output/native-tensor-20261031
```

The smoke writes four training and two validation frames with six atoms per frame and synthetic labels, then trains for three steps through the ordinary DeePMD CLI.
Its tiny fitting heads use `[8,4]` and full-matrix alpha with output scale `0.01`.
It is an execution check, not a physical fit or a convergence experiment.

Artifacts are retained in [smoke-output/native-tensor-20261031](smoke-output/native-tensor-20261031).
They include the input, synthetic data, train log, learning curve, native checkpoints, EMA checkpoints, and [result.json](smoke-output/native-tensor-20261031/result.json).
Strict checkpoint reload, strict EMA reload, portable reload, ASE energy/force agreement, and finite ASE stress passed.

Selected final smoke diagnostics are:

| Diagnostic | Value |
| --- | ---: |
| Total energy | 7.026331646 eV |
| LR energy | 0.383528903 eV |
| Sum of charge | -8.88e-16 e |
| Maximum absolute force component | 0.729280270 eV/angstrom |
| Maximum absolute charge | 0.044700681 e |
| Maximum absolute permanent-dipole component | 0.591505389 e angstrom |
| Maximum absolute induced-dipole component | 0.000920622 e angstrom |
| Maximum absolute alpha component | 0.001941799 e² angstrom²/eV |
| Minimum atomic alpha eigenvalue | -0.001942958 e² angstrom²/eV |
| Maximum atomic alpha eigenvalue | 0.000123558 e² angstrom²/eV |
| Global isotropic polarizability volume | -0.044997149 angstrom³ |

The negative eigenvalues are permitted by the parameterization and do not constitute evidence of a physical water response.
The smoke training log records approximately 0.10 seconds per batch for this tiny CPU system, which is not a production performance estimate.

Separate post-smoke squared-output losses gave the following parameter-gradient L1 sums:

| Parameter group | Energy-loss gradient | Force-loss gradient |
| --- | ---: | ---: |
| Charge head | 369.09648 | 39.56150 |
| Native permanent dipole | 91.92085 | 81.08600 |
| Native polarizability | 0.67029 | 1.35746 |
| Shared DPA4 descriptor | 34340.11717 | 18164.50967 |

These values establish finite nonzero gradient paths for the chosen smoke losses and do not compare optimization quality across parameter groups.

## 12. Scientific and Implementation Limits

The implementation provides E/F training through native tensor heads and the unchanged LES response.
It does not add joint energy/tensor-label loss, direct tensor dataset requirements, tensor-label statistics, native quadrupoles, self-consistent induction, compiled export, graph-lowered LR inference, or automatic stage scheduling.
The existing eager checkpoint and ASE routes remain the supported inference paths.

E/F-only supervision does not uniquely identify the SR/LR decomposition, permanent dipoles, or alpha.
The native parameterization supplies symmetry constraints but cannot guarantee improved alpha accuracy or prevent an inert permanent head and compensating response head.
Polarizability magnitudes, eigenvalues, permanent/induced composition, and validation response labels should therefore be measured in the subsequent scientific campaign.

Local float32 gradient tests passed, but this CPU validation does not validate CUDA AMP, mixed-precision overflow behavior, or production stability over hundreds of epochs.
No formal training job was launched on the pod as part of this implementation.
The next production experiment should retain the campaign's dataset, train/validation split, schedule, and LES settings so that the native fitting construction is the controlled change.
