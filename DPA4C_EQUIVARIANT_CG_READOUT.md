# DPA4C-LES two-layer equivariant CG readout

## Purpose and status

This document specifies the opt-in two-block DPA4C-LES multipole readout.
The implementation is available as `architecture: "cg_mlp"` in the
`dp_lr_dpa4c_readout` model type; the scalar-gated readout remains the default.

The target is to consume the shallow DPA4C `l=1` and `l=2` angular moments,
run them through two equivariant tensor-product feed-forward blocks with
Clebsch-Gordan (CG) couplings and equivariant nonlinearities, then predict
atomic intrinsic dipoles and symmetric polarizability tensors. Those tensors
are passed to the existing multipole LES energy path so energy/force
supervision can train the readout end to end.

The initial implementation should target the existing DPA4C-LES model path
(`dp_lr_dpa4c_readout`). The same readout design can later be adapted to
native DPA4 features, but DPA4 and DPA4C feature conventions and parity
behavior must not be assumed identical.

The design is intentionally separate from DPA4C's invariant readout and
short-range energy head. It must not change the standard descriptor output,
the normal energy-fitting input, or the existing DPA4C compressed CUDA
operator and its ABI.

## Why add CG products after the scalar-gated experiment?

The scalar-gated baseline predicts invariant weights and contracts them
against the original equivariant channels. It can reweight the supplied
`l=1` and `l=2` bases, but it does not construct new angular features by
coupling those bases together.

The second proposal first forms new covariant features, for example a
polar-vector contribution from `1o x 2e -> 1o` and scalar/quadrupole
contributions from `1o x 1o -> 0e + 2e`. A second tensor-product block can
couple these learned intermediate features again. Thus, its nonlinearity acts
on the *equivariant state*, not just on invariant coefficients that scale the
original moments.

This is a representational hypothesis, not a guarantee of better
extrapolation. The current DPA4C-LES evaluation showed poor alpha correlation
on the full DFT alpha benchmark and outlier-sensitive behavior. The new
readout must be judged on the unchanged full benchmark as well as on the
original E/F split; agreement with DPA4-LES predictions is a model-to-model
comparison, not alpha accuracy.

## Input and target representations

The current one-pass DPA4C capture already packages:

| Input | Shape | Representation |
|---|---:|---|
| `scalar` | `(N, D)` | Final calibrated DPA4C invariant descriptor |
| `vector_l1` | `(N, C1, 3)` | Shallow `l=1`, polar-vector channels |
| `tensor_l2` | `(N, C2, 5)` | Shallow real `l=2`, symmetric-traceless channels |

`N` is the flattened owned-atom count. `D` is the existing invariant
descriptor width. `C1` and `C2` are DPA4C degree channel counts, not the
`2l+1` angular components. In the campaign configuration `channels=32`,
`lmax=2`, they are `C1=8` and `C2=4`. The five `l=2` components use
DPA4C's real basis convention and must be converted with the already-tested
mapping in `dpa4c_readout.py`; never assume that the packed order matches
e3nn or legacy `deepmd.pt`.

The desired output irreps are:

- `1o`: one polar vector per atom, the permanent intrinsic dipole
  \(\mathbf u_i\), with units \(e\,\text{\AA}\).
- `0e + 2e`: one isotropic scalar and one symmetric-traceless tensor per
  atom, assembled into the polarizability \(\boldsymbol\alpha_i\), with the
  existing LES alpha units and output scale.

The `0e + 2e` decomposition guarantees a symmetric tensor. It does not
guarantee positive eigenvalues. Positive definiteness, if ultimately required
by the physical model, is a separate parameterization choice and must not be
silently inferred from equivariance.

## Two-layer architecture

### Input projection

1. Project the invariant descriptor `scalar` into a modest number `M0` of
   even scalar channels with a learned linear map.
2. Mix `vector_l1` over its channel axis to `M1` copies of `1o`. Each learned
   channel weight is shared over the three Cartesian components.
3. Mix `tensor_l2` over its channel axis to `M2` copies of `2e`. Each learned
   channel weight is shared over all five angular components.

All three projections are self-interactions: they mix multiplicity/channel
indices only and cannot mix `m` components. Do not apply a componentwise
Cartesian MLP to a vector or a five-component `l=2` block.

### Tensor-product block

For each retained path, compute an equivariant product using fixed CG
coefficients and learned channel mixing. In a real basis, its generic form is

$$
z^{(L,p)}_{i,M,a}
=
\sum_{\substack{l_1,p_1,c_1\\l_2,p_2,c_2}}
W^{(L,p)}_{a,c_1,c_2}
\sum_{m_1,m_2} C^{LM}_{l_1m_1,l_2m_2}\,
h^{(l_1,p_1)}_{i,m_1,c_1}\,
h^{(l_2,p_2)}_{i,m_2,c_2}.
$$

where each term is included only when the triangle rule
\(|l_1-l_2|\le L\le l_1+l_2\) and parity rule
\(p=p_1p_2\) hold. The CG tensor is fixed; the path/channel weights are
learned. Normalize path contributions consistently (e.g. the selected
equivariant library's path normalization) and record that convention in the
serialized model.

For the first version, keep the hidden irreps bounded to `0e`, `1o`, and `2e`
and use these paths:

| Output hidden irrep | Allowed input paths to include |
|---|---|
| `0e` | `0e x 0e`, `1o x 1o -> 0e`, `2e x 2e -> 0e` |
| `1o` | `0e x 1o`, `1o x 0e`, `1o x 2e -> 1o`, `2e x 1o -> 1o` |
| `2e` | `0e x 2e`, `2e x 0e`, `1o x 1o -> 2e`, `2e x 2e -> 2e` |

This limited path set creates nonlinear vector and tensor features without
the cost of retaining every representation up to `l=4`. It also avoids
unintended parity sectors. Add other irreps only when a specific pathway and
its expected benefit are stated and tested.

### Equivariant nonlinear activation and residual

Apply one equivariant nonlinearity after each tensor-product block. Suitable
choices include:

- SiLU or another pointwise activation on `0e` channels only, combined with
  `0e`-conditioned scalar gates shared across all `m` components of each
  non-scalar channel; or
- an irrep norm activation whose norm is reduced over the angular `m`
  components and whose scalar activation/gate is invariant.

For example, for a non-scalar irrep channel,

$$
h'^{(l,p)}_{i,m,c}
=
\sigma\!\left(g^{(l,p)}_{i,c}\right)
z^{(l,p)}_{i,m,c},
\qquad
g^{(l,p)}_{i,c}=g^{(l,p)}_c(s_i),
$$

where the gate is an even scalar and is identical for every `m` in that
channel. This gate is part of an equivariant nonlinearity *after CG-generated
features*. It is not a replacement for the CG coupling.

Use residual/self-interaction projections only between equal irreps and
matching parity. If input and output multiplicities differ, use a learned
irrep-preserving projection for the skip. Initialize the tensor-product
residual branch conservatively so the new LES contribution does not start
with uncontrolled amplitudes. Avoid BatchNorm over Cartesian components and
ordinary dropout masks that vary across `m`; if dropout is ever used, it must
share a mask across each irrep's angular components.

The network has exactly two such blocks for the first experiment:

```text
(scalar 0e, shallow vector 1o, shallow tensor 2e)
    -> input self-interactions
    -> CG tensor-product block 1
    -> equivariant activation + same-irrep residual
    -> CG tensor-product block 2
    -> equivariant activation + same-irrep residual
    -> irrep-preserving output projections
    -> dipole 1o; alpha 0e + 2e
```

### Property readout

Project the final `1o` multiplicity to exactly one vector channel with a
bias-free equivariant linear map. Project the final even scalar to the
isotropic alpha component and the final `2e` channels to one symmetric
traceless alpha component. In the orthonormal Cartesian STF convention:

$$
\boldsymbol\alpha_i
=
\frac{a_i}{\sqrt{3}}\mathbf I
+\sum_{m=1}^{5} z_{i,m}\mathbf B_m,
\qquad
\boldsymbol\mu_i^{\mathrm{int}}=\mathbf v_i,
$$

where \(\mathbf B_m\) are the five orthonormal STF basis matrices used by
`l2_to_cartesian`. If a non-orthonormal scalar convention is deliberately
chosen, document it and update all initialization, scale, and parity tests
accordingly. No bias is allowed in the `1o` or `2e` output. An isotropic
`0e` bias may be configured explicitly.

## LES integration and autograd

Keep the existing DPA4C graph capture and LES energy implementation:

1. `capture_dpa4c_moments` observes `aggregate_moments` and `call_graph` on
   the existing shared graph pass.
2. `graph_features_from_capture` provides the invariant scalar descriptor
   and named `l=1`/`l=2` moments.
3. The new two-block readout returns per-atom `dipole` and `polarizability`
   tensors with the same keys, shapes, and units as the existing readout.
4. `DPA4CReadoutModel._long_range` reshapes and applies the configured output
   scales, then passes `u=dipole` and `alpha=polarizability` to
   `LESMultipoleEnergy`.
5. The LES kernel remains responsible for reciprocal interactions,
   polarization/induction response, and long-range energy. Do not reimplement
   its structure factor or induction.
6. Preserve the existing force and virial differentiation through both the
   geometry-dependent descriptor moments and the LES kernel. The training
   force loss must retain the graph needed for gradients into both TP blocks.

The permanent intrinsic dipole is not the coordinate/charge dipole. LES
reports their combined response according to its established conventions;
do not change the distinction among `permanent_dipole`, `induced_dipole`,
`coordinate_branch_dipole`, and global outputs.

## Preserve the invariant descriptor and CUDA path

The new readout must be opt-in and must not edit DPA4C's normal invariant
readout, standard `call_graph` return contract, energy fitting, or compressed
kernel interface.

- Leave energy-only model construction and serialized behavior byte-for-byte
  compatible where practical.
- Keep the standard invariant descriptor `D_i` as the energy head input.
- Do not append equivariant moments to `D_i` or make the energy fitting MLP
  depend on them.
- Capture moments from the already-run uncompressed descriptor pass; do not
  run DPA4C a second time for the auxiliary head.
- Do not alter the CUDA kernel's argument list, output layout, or dispatch.
- Keep the existing behavior that rejects DPA4C multipole readout when
  compression is enabled. The current compressed operator emits invariant
  descriptor features, not raw `l=1`/`l=2` moments.

Thus, normal DPA4C energy-only compression remains unchanged. The
equivariant LES property path remains an uncompressed auxiliary route unless
a future, separately designed moment-output kernel is implemented. Do not
claim the existing compressed operator supplies features it does not return.

## Code and configuration plan

Keep the first implementation localized to the plugin:

| Area | Change |
|---|---|
| `deepmd_dpa4_les/dpa4c_readout.py` or a new `equivariant_readout.py` | Add a two-block CG readout consuming `DPA4CGraphFeatures`; preserve the scalar-gated class for baseline and checkpoint compatibility. |
| `deepmd_dpa4_les/dpa4c_model.py` | Instantiate the selected readout, then keep the LES call signature and returned property keys unchanged. |
| `deepmd_dpa4_les/argcheck.py` | Add validated architecture, hidden multiplicities, activation, normalization, and output-scale settings. |
| Model serialization | Store architecture/version, irreps, path set, normalization, activation, precision, scales, and all learned parameters; reject inconsistent shapes on strict reload. |
| `tests/` | Add CG algebra, equivariance, differentiability, integration, and backward-compatibility coverage. |

The implemented configuration is:

```json
"dpa4c_readout": {
  "enabled": true,
  "architecture": "cg_mlp",
  "num_tensor_product_layers": 2,
  "hidden_irreps": "8x0e + 8x1o + 8x2e",
  "activation": "norm_gate",
  "path_normalization": "orthonormal_cg_path_rms",
  "isotropic_bias": false,
  "precision": "float64",
  "dipole_scale": 1.0,
  "polarizability_scale": 0.01
}
```

The implementation stores fixed real-CG tensors as module buffers and adds no
runtime dependency on e3nn.
The real basis is built from the orthonormal Cartesian STF matrices used by the
existing DPA4C readout.
Each output component of a retained CG path has unit coefficient L2 norm, and
the paths contributing to one output irrep are averaged with the
`1/sqrt(number_of_paths)` factor.
The final alpha convention is `alpha_iso * I / sqrt(3) + alpha_l2`, where
`alpha_l2` is symmetric and traceless.
This structure does not constrain alpha to be positive definite.

The focused tests verify SO(3) and inversion covariance, CG coefficient
shapes and norms, symmetric/traceless alpha construction, model serialization,
and E/F gradient flow through LES.
Finite-difference force/virial checks, cost benchmarks, and campaign accuracy
comparisons remain evaluation work and are not implied by these unit tests.

Treat hidden multiplicities as a small sweep, not an assumed optimum. Start
with a compact configuration comparable to or smaller than the current
`(64, 64)` scalar MLP. A practical first sweep is a few small widths (e.g.
4, 8, 16 copies per hidden irrep) with identical data, schedule, LES settings,
and seeds against the scalar-gated baseline.

### CG implementation choice

The runtime package does not currently declare e3nn as a dependency. Choose
one of these approaches explicitly:

1. Implement the required real CG contractions with fixed coefficient
   tensors registered as buffers and learned path/channel weights; or
2. Add e3nn as a declared, version-bounded runtime dependency and use its
   tensor-product and gate primitives.

Do not silently depend on an undeclared package available only in the
training environment. If fixed tables are used, retain a small independent
reference test (e.g. generated with e3nn in a test extra) that verifies the
tables and basis transforms. If e3nn is used at runtime, serialize the exact
irrep/path specification and test strict checkpoint reload under the declared
version range.

## Training and evaluation protocol

### Energy/force-driven training

Keep the short-range DPA4C model, dataset split, batch schedule, optimizer,
LES parameters, charge head, and multipole scales fixed to the scalar-gated
baseline. The LES energy already depends on predicted permanent dipoles and
the induced response from alpha, so the existing E/F objective can propagate
gradients through the new readout:

$$
E_{\mathrm{total}}=E_{\mathrm{SR}}+
E_{\mathrm{LES}}(q,\boldsymbol\mu^{\mathrm{int}},\boldsymbol\alpha),
\qquad
\mathbf F_i=-\nabla_{\mathbf r_i}E_{\mathrm{total}}.
$$

This training route tests whether the richer parameterization improves the
energy/force decomposition. It does not guarantee that the latent multipoles
are uniquely identified or that their absolute values match DFT.

### Optional direct property supervision

If DFT dipole or alpha labels are available for the training split, add
property-specific losses in a separate, explicit experiment. Convert labels
to the exact LES output convention before computing the loss. Keep validation
and test labels out of training, checkpoint selection, and outlier rules.
Report E/F-only and property-supervised results separately; the latter answers
a different question.

Do not use the DFT alpha benchmark to tune architecture, thresholds,
normalization, or output scales and then call it an unbiased test. If the
benchmark is used for model selection, reserve a separate held-out alpha test
set.

### Required comparisons

Use the same E/F training and validation frames, training budget, seed set,
charge/multipole settings, LES kernel, dtype, and checkpoint rule for:

1. Current scalar-gated DPA4C-LES readout.
2. Two-layer CG readout, with the same output scale.
3. Optionally a capacity-matched linear equivariant readout.

Report DFT alpha accuracy on every benchmark frame without error-based
exclusion. Report any geometry subset only as a secondary, predeclared
stratification. Keep the DPA4-LES prediction comparison in a separate table
and label it as model agreement, never DFT accuracy.

At minimum report:

- Full tensor RMSE and MAE.
- Isotropic-alpha mean, bias, RMSE, Pearson correlation, and regression slope.
- Centered isotropic RMSE, clearly labeled as fluctuation-only.
- Traceless anisotropic RMSE and correlation.
- Atomic and cell-level minimum alpha eigenvalues and fractions below zero.
- Maximum/quantile errors, finite-value checks, and error versus predeclared
  geometry descriptors such as minimum O-H distance.
- E/F validation metrics and LES energy/force contribution diagnostics.

Do not report Pearson correlation alone: high correlation can coexist with
incorrect mean, scale, or outlier behavior.

## Validation checklist

### CG and equivariance unit tests

For independently sampled rotations \(R\), rotate the input features and
verify:

$$
\mathbf u_i(R\mathcal X)=R\mathbf u_i(\mathcal X),
\qquad
\boldsymbol\alpha_i(R\mathcal X)
=R\boldsymbol\alpha_i(\mathcal X)R^\mathsf T.
$$

Test each CG path independently, then the two-block network. Also test
inversion/parity where the DPA4C input irreps support it. Do not infer the
input parity contract from the symbols `l=1` and `l=2` alone; test the actual
descriptor basis and conversion. The native DPA4 path has a separate
reflection limitation in the existing linear-readout audit, so full O(3)
parity must not be claimed for that adapter without new end-to-end evidence.

Assert alpha symmetry and zero trace of the isolated `2e` component.
Equivariance does not imply positive definiteness; test and report eigenvalues
separately.

### Gradients and LES integration

- Confirm finite, nonzero gradients from E/F loss reach both CG blocks, all
  required input projections, the DPA4C moment-producing parameters, and the
  LES charge path.
- Compare analytic coordinate derivatives and symmetric-strain virials with
  finite differences on small periodic and isolated systems.
- Rotate a complete structure and cell; energy must be invariant, force must
  rotate as a vector, and virial must transform as a rank-two tensor within
  precision tolerance.
- Verify induction on/off behavior and that `u` and `alpha` reach the same
  LES kernel inputs as before.
- Track norms of each irrep after each layer, CG path contributions,
  coefficient/output magnitudes, LES energy, induced dipoles, and alpha
  eigenvalues. Include compressed/stretched O-H geometries in stress tests.

### Compatibility and CUDA regression

- With the new architecture disabled, compare predictions and state reloads
  against the existing scalar-gated implementation.
- Strictly serialize/reload both readout variants, including EMA checkpoints.
- Run all existing DPA4-LES and DPA4C-LES tests.
- Run an energy-only DPA4C compressed inference regression and verify the
  existing compressed kernel is still selected with unchanged output shape
  and numerical result.
- Verify that requesting tensor properties with a compressed descriptor
  raises the existing explicit unsupported-path error; never fabricate
  missing moments or silently run a different backend.
- Benchmark descriptor, two CG blocks, LES kernel, and total step separately
  at representative sizes. The CG readout is node-local and should scale with
  atom count and chosen multiplicities; it adds no neighbor-message pass.

## Acceptance criteria

The architecture is ready for a campaign only after:

1. SO(3) covariance, tensor symmetry, gradient, finite-difference force and
   virial, and strict-reload tests pass.
2. The normal invariant descriptor and compressed energy-only route show no
   regression.
3. Full, unfiltered DFT alpha benchmark metrics are reported beside the
   scalar-gated control under a checkpoint rule fixed without using that
   benchmark.
4. Any remaining extreme predictions are traced to reproducible geometric
   or representation conditions rather than removed post hoc.
5. The added runtime/memory cost and the explicit compressed-path limitation
   are recorded with the model.
