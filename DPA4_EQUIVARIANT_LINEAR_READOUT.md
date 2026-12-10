# DPA4-LES MACE-style equivariant tensor readouts

Implemented and locally validated on November 6, 2026.
All implementation resides in `deepmd-dpa4-les`; the upstream DeePMD-kit source is unchanged.
The implementation includes the original direct linear proposal and the full `l=0+1+2` alpha construction used by the local MACE-LES aniso campaign.

## Representation and data flow

The existing runtime-installed `call_graph_with_tensor_features` interface executes the DPA4 trunk once and exposes three named feature arrays.

| Feature | Shape | Transformation |
| --- | --- | --- |
| `scalar` | `(N, C)` | Invariant `l=0` channels |
| `vector` | `(N, C, 3)` | Cartesian `l=1` channels under proper rotations |
| `tensor_l2` | `(N, C, 5)` | Symmetric-traceless `l=2` channels |

The scalar channels come from DPA4's invariant scalar output, while the vector and tensor channels are taken before that scalar readout.
`N` is the flattened owned-atom count and `C` is the descriptor channel count.
The `dpmodel` / `pt_expt` packed-vector conversion is retained: Cartesian components are packed components `(3, -1, -2)`.
The existing verified `dpmodel_stf_basis` converts the five `l=2` components to an orthonormal Cartesian symmetric-traceless basis.
No legacy `deepmd.pt` tensor conversion is reused.

The model passes the named `vector` and `tensor_l2` arrays to the readouts on the same position autograd graph as the energy.
Charge fitting and the SR energy retain their existing paths.
LES consumes the resulting charge, permanent dipole, and alpha, calculates the induced dipole and energy, and differentiates that energy to forces.
Energy and force labels can therefore train the tensor heads without dipole or alpha supervision.

## Direct dipole readout

`DPA4L1LinearDipoleFitting`, selected with `representation: "equivariant_linear"`, uses one learned weight per vector channel.

$$
\boldsymbol{\mu}_i = \frac{1}{\sqrt C}\sum_{c=1}^{C}w_c^{\mu}\mathbf v_{ic}.
$$

The factor `1/sqrt(C)` matches the default e3nn path normalization used by the MACE reference.
The same weight multiplies all three Cartesian components.
There is no vector bias and no MLP in this head.
Under any orthogonal transformation, including inversion, the result transforms as a polar vector.

$$
\mathbf v'_{ic}=R\mathbf v_{ic}
\quad\Longrightarrow\quad
\boldsymbol\mu'_i=R\boldsymbol\mu_i.
$$

## Direct scalar plus l=2 alpha

`DPA4LinearPolarFitting` with `representation: "equivariant_linear_l2"` implements the direct linear proposal.
Let `s` denote invariant features and `T` denote packed `l=2` features.
With orthonormal Cartesian STF basis matrices `B`, the head is

$$
a_i=\frac{1}{\sqrt C}\sum_c w_c^0s_{ic},
\qquad
z_{ik}=\frac{1}{\sqrt C}\sum_c w_c^2T_{ick},
$$

$$
\boldsymbol\alpha_i^{\mathrm{direct}}
=\frac{a_i}{\sqrt3}\mathbf I+\sum_{k=1}^{5}z_{ik}\mathbf B_k.
$$

The scalar coefficient multiplies `I/sqrt(3)` because the direct scalar is the normalized `0e` component of a symmetric Cartesian tensor.
An optional `scalar_bias` adds a separate scalar intercept times `I`.
The default is no intercept, matching the reference readout configuration.

## Full MACE l=0+l=1+l=2 alpha

Select `representation: "mace_linear"` and `alpha_irreps: "0e+1o+2e"` to reproduce all three MACE alpha branches.
This matches the local MACE campaign's `alpha_1o_nonlinear_readout: false` and `alpha_1o_linear_w_pos: false` settings.

The `2e` branch is the direct `0e+2e` tensor described above.
The label `2e` selects that complete direct branch, including its scalar trace component, exactly as MACE constructs it.
The separate `0e` branch adds another scalar projection times the identity.

$$
\boldsymbol\alpha_i^{\mathrm{iso}}
=\left(\frac1{\sqrt C}\sum_c w_c^{\mathrm{iso}}s_{ic}\right)\mathbf I.
$$

The `1o` branch uses MACE's `LinearLesReadoutBlock` construction.
It first mixes scalar and vector channels through separate equivariant linear maps.

$$
\widetilde s_{id}=\frac1{\sqrt C}\sum_c s_{ic}W^s_{cd},
\qquad
\widetilde{\mathbf v}_{id}=\frac1{\sqrt C}\sum_c W^v_{cd}\mathbf v_{ic},
$$

$$
\omega_{id}=\sum_e A_{de}\widetilde s_{ie}+b_d,
\qquad
\boldsymbol\alpha_i^{\mathrm{dyad}}
=\sum_d \omega_{id}\widetilde{\mathbf v}_{id}\widetilde{\mathbf v}_{id}^{\mathsf T}.
$$

With `alpha_1o_linear_w_pos: true`, square `omega` before weighting the outer products, matching the MACE option.
The default in this implementation is `false`, matching the campaign being compared.
The final unscaled alpha is the sum of the enabled branches.

$$
\boldsymbol\alpha_i
=\boldsymbol\alpha_i^{\mathrm{direct}}
+\boldsymbol\alpha_i^{\mathrm{iso}}
+\boldsymbol\alpha_i^{\mathrm{dyad}}.
$$

There is no deep MLP in these tensor readouts.
The dyadic branch is nevertheless nonlinear in its input features because it forms outer products and feature-dependent scalar weights.
Calling the full alpha a globally linear function of features would be incorrect.
The DPA4 descriptor itself also remains nonlinear in geometry.

Every branch obeys the rank-two transformation law.

$$
\boldsymbol\alpha'_i=R\boldsymbol\alpha_iR^{\mathsf T}.
$$

Symmetry and equivariance do not imply positive definiteness.
Positive dyadic weights guarantee a positive semidefinite dyadic branch only, while the direct and separate scalar terms can still be indefinite.
The existing optional Gram transform remains available, but disables direct numerical parity with the unconstrained MACE output.

$$
\boldsymbol\alpha_i^{\mathrm{PD}}
=s_\alpha\boldsymbol\alpha_i\boldsymbol\alpha_i^{\mathsf T}
+\delta\mathbf I.
$$

## Configuration

Use the established `examples/dpa4_les_linear_readout.json` as the complete
native DeePMD input.
Its tensor settings are

```json
"tensor_fitting": {
  "dipole": {
    "representation": "equivariant_linear",
    "precision": "float64",
    "seed": 17
  },
  "polarizability": {
    "representation": "mace_linear",
    "alpha_irreps": "0e+1o+2e",
    "alpha_1o_linear_w_pos": false,
    "scalar_bias": false,
    "positive_definite": false,
    "precision": "float64",
    "output_scale": 0.01,
    "seed": 19
  }
}
```

Set descriptor `lmax` and `mmax` to at least 2 for the full alpha path.
The dipole requires final `l=1` features and the direct tensor requires final `l=2` features.
The MACE alpha representation accepts distinct subsets of `0e`, `1o`, and `2e` joined by `+`.
`0e` alone requires scalar features, `1o` requires vector features, and `2e` requires tensor features.
Readout weights are shared across chemical species; chemical dependence enters through the descriptor channels.
Existing atom masks and type exclusions are applied after readout.

Legacy `native` and `explicit_l2` configurations keep their previous meaning and defaults.
For linear heads, omit `neuron`, `activation_function`, and `resnet_dt`.
The normalizer inserts historical defaults `[120,120,120]`, `tanh`, and `true`; these exact placeholders are accepted and stripped.
An empty `neuron` list is also accepted.
Nondefault MLP settings such as `[32,16]` are rejected rather than silently ignored.
Native alpha-only options `fit_diag`, `shift_diag`, and `scale` likewise accept normalized defaults only.
The supported `output_scale` applies after readout and is separate from MACE weight matching.

## LES units and response conventions

The readout change preserves the established LES kernel, screening, and reporting conventions.
Permanent dipoles enter the kernel in charge times angstrom units, and alpha enters in `e^2 angstrom^2/eV` units.
The existing volume conversion is

$$
\boldsymbol\alpha_{\mathrm{vol}}
=\frac{90.4756}{2\pi}\sum_i\boldsymbol\alpha_i
\simeq14.39964\sum_i\boldsymbol\alpha_i,
$$

with volume in cubic angstroms.
Reported charges and dipoles retain the inherited `sqrt(eps_inf)` diagnostic factor.
Kernel alpha and `polarizability_volume` retain their raw kernel convention, while `global_response_polarizability` includes the reporting factor.
No new dielectric transformation is introduced by the readout.
The full alpha sum and its isotropic volume are not claims of additional iterative self-consistent screening.

The smoke tests exposed mixed precision at the alpha-field contraction when float32 heads feed float64 geometry.
The patch's LES adapter now casts all moments to the coordinate dtype at the kernel boundary, retaining differentiability to the original head parameters.
This fix stays inside the patch directory.

## Source layout and serialization

| File | Responsibility |
| --- | --- |
| `deepmd_dpa4_les/linear_fitting.py` | Direct dipole, direct alpha, and full MACE alpha readouts |
| `deepmd_dpa4_les/native_tensor.py` | Construction, representation validation, masks, scales, optional positivity |
| `deepmd_dpa4_les/model.py` | Named feature capture and shared single-pass LES graph |
| `deepmd_dpa4_les/argcheck.py` | Native input schema extension |
| `deepmd_dpa4_les/multipole.py` | Moment dtype alignment at the LES boundary |
| `tests/test_linear_readout.py` | Equivariance, actual-MACE parity, gradients, reloads, configuration cases |
| `tests/mace_linear_reference.py` | Actual MACE classes in their existing Python environment |
| `scripts/smoke_train.py` | Three-step native CLI training, checkpoint, EMA, portable, and ASE verification |

Each new head has a unique serialized type and version, plus channel count, precision, seed, exclusions, branch options, and parameter values.
The parent model retains the representation, output scales, positivity settings, and full configuration.
Strict `state_dict` reload and portable `BaseModel.deserialize` reload are covered.
Initialization uses a local seeded RNG context and does not consume the surrounding torch RNG sequence.
There is no new runtime dependency on MACE or e3nn.

## Validation method and results

The local smoke tests use CPU execution with restricted thread counts and small periodic water structures.
They exercise arbitrary proper rotations of coordinates and the cell, head-level improper rotations, and inversion.
They also verify a single trunk pass, tensor symmetry, total dipole composition, both precisions, E/F gradients, optimizer updates, force finite differences, batched inference, branch subsets, masks, scales, and checkpoint reloads.

A separate full-model improper-rotation probe exposes an upstream limitation after the DPA4 residual projections are activated.
The named vector and tensor features are rotation-equivariant, but this fixture does not preserve pure `1o`/`2e` parity through the full trunk.
With one reflection, maximum feature errors are about `0.0984` for the vector and `1.196` for the Cartesian l=2 tensor.
The resulting full-model errors are about `0.0606` for the total dipole and `0.00233` for alpha.
The new readouts themselves pass improper rotations on explicitly transformed features, including inversion.
Consequently the current end-to-end guarantee is **SO(3) rotation equivariance**, and full O(3) parity agreement with MACE is not established.
The initially zero residual projections can hide this limitation, so the tests deliberately activate them.
An explicit expected-failure regression and `scripts/audit_linear_reflections.py` retain the finding; upstream DPA4 is not modified to enforce parity.

For reference parity, a separate process imports the real MACE `LinearReadoutBlock`, `_copy_mace_readout`, and `_copy_mace_readout_tp` from a local MACE checkout.
The test transfers identical scalar, vector, and tensor features and identical learned weights.
The `l=2` features are transformed through Cartesian STF tensors into the actual e3nn basis before entering MACE.
This explicitly accounts for basis conventions rather than assuming the two packed five-vectors are identical.
Both random features and actual DPA4 features are tested with positive dyadic weights enabled and disabled.
The comparison includes the dipole, each alpha branch, summed alpha, and gradients with respect to every input feature family.
Source hashes are retained with the parity artifacts.

Across those four double-precision parity cases, the largest absolute dipole error is below `9e-16`, the largest summed-alpha error is below `1.3e-14`, and the largest feature-gradient error is below `7.4e-13`.
These tests establish readout-function agreement for matched features and weights.
They do not establish agreement between separately trained DPA4 and MACE models, nor the physical accuracy of an E/F-only learned alpha.
The final full plugin suite completed with **133 passed, 1 expected failure, and 73 warnings** in 89.94 seconds.
The expected failure is the activated-trunk improper-rotation limitation described above.
Across six integrated proper-rotation cases, maximum absolute errors are `1.87e-14` for the total dipole, `9.53e-16` for alpha, `4.45e-14` for energy, and `8.88e-14` for forces.
Three-step native CLI smoke runs passed with both float64 and float32 tensor heads, including strict checkpoint reload, strict EMA reload, portable serialization, and ASE inference.
Both runs have finite, nonzero E/F gradients reaching the charge, dipole, alpha, and descriptor parameters.
These synthetic-label runs establish executable training and inference, not physical alpha accuracy.
Exact suite counts, rotation errors, environment versions, source hashes, reflection diagnostics, and CLI results are recorded in [smoke_linear_readout/summary.json](smoke_linear_readout/summary.json).
Matched-feature arrays and real-MACE source hashes are retained under `smoke_linear_readout/mace_reference/`.

Reproduce the tests from the patch directory with

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m pytest -q -s tests
```

Run the native CLI smoke with

```bash
CUDA_VISIBLE_DEVICES='' \
  python scripts/smoke_train.py \
  --kernel les --native-tensors \
  --dipole-representation equivariant_linear \
  --alpha-representation mace_linear \
  --output smoke-output/new-mace-linear
```

Three synthetic training steps verify execution and restart integrity rather than training accuracy.
No production campaign is launched by this change.
