# DPA4-LES runtime tensor interface and explicit l=2 alpha

Updated November 5, 2026.

## Scope and source recovery

All active implementation, examples, tests, and new reports for this tensor interface reside in this repository.
DeePMD-kit source files must not be edited to enable this integration.
The plugin installs runtime monkey patches through its existing `deepmd.pt_expt` entry point.

The earlier descriptor source edits have been recovered to the versions at DeePMD-kit checkout `HEAD`, commit `8cfd46e37448feca361ff3427a6c2b514ce5a2bb`:

- `deepmd/dpmodel/descriptor/dpa4.py`.
- `deepmd/pt/model/descriptor/sezm.py`.
- `doc/model/index.rst`.

`git diff --exit-code` verifies these three files match `HEAD`.
The user-provided design guide `doc/model/dpa4-tensor-properties.md` and the design document have been preserved.
The `l=2` adapter, head, and corresponding test additions have also been removed from the CACE bridge, preserving its earlier descriptor and multipole development.

Pre-recovery file copies are archived in [patches/source_recovery_20261105](patches/source_recovery_20261105).
The [recovery manifest](patches/source_recovery_20261105/manifest.json) records pre-recovery and restored SHA256 hashes for the upstream files.
These archived copies use a `.snapshot` suffix to prevent import, test collection, or lint discovery.
They are evidence, not installation targets.
The old [source diff](patches/dpa4-vector-basis.patch) is historical and must not be applied.

## Code map

| File | Responsibility |
| --- | --- |
| [tensor_features.py](deepmd_dpa4_les/tensor_features.py) | Runtime descriptor methods and named scalar, Cartesian vector, and packed `l=2` features. |
| [l2_fitting.py](deepmd_dpa4_les/l2_fitting.py) | Scalar-gated STF alpha head and its serialization. |
| [native_tensor.py](deepmd_dpa4_les/native_tensor.py) | Fitter selection, native heads, type masks, output scales, and optional positive-definite transform. |
| [model.py](deepmd_dpa4_les/model.py) | Shared trunk capture, LES input assembly, fallback path, and model reloads. |
| [register.py](deepmd_dpa4_les/register.py) | Automatic runtime patch activation. |
| [argcheck.py](deepmd_dpa4_les/argcheck.py) | Configuration field registration. |
| [test_tensor_features.py](tests/test_tensor_features.py) | Interface, general rotations, gradients, finite differences, masks through integration, and reload checks. |
| [examples/dpa4_les_linear_readout.json](examples/dpa4_les_linear_readout.json) | Established E/F input; the `explicit_l2` path is enabled on a copy. |

## Named descriptor interface

The original default graph interface remains:

```python
scalar, basis = descriptor.call_graph(graph, atype)
assert basis is None
```

The new interface is opt-in and graph-native:

```python
features = descriptor.call_graph_with_tensor_features(
    graph,
    atype,
    include_vector=True,
    include_tensor_l2=True,
)
```

It returns `DPA4TensorFeatures` with:

| Field | Shape | Meaning |
| --- | --- | --- |
| `scalar` | `(N, C)` | Existing invariant scalar readout. |
| `vector` | `(N, C, 3)` or `None` | Cartesian `l=1` channels before scalar readout. |
| `tensor_l2` | `(N, C, 5)` or `None` | Real spherical `l=2` channels before scalar readout. |
| `convention` | string | `"dpmodel"`, identifying the backend-specific packed convention. |

The method canonicalizes frame charge/spin conditioning and executes `_run_graph` once.
Requested higher-degree features are slices of that same output, so their full autograd graph is preserved.
Vector and `l=2` outputs are converted to the same global precision used by the scalar interface.
A request above the final retained degree raises a clear error.
The final `node_readout_lmax`, rather than only the input descriptor's maximum degree, determines availability.

For compatibility with the existing native fitters, runtime `call_graph(..., return_vector_basis=True)` returns `(scalar, vector)`.
The default path delegates directly to the original upstream method.
Installation is idempotent.
No dense `call` interface, legacy PyTorch SeZM implementation, or backend kernel is edited.

## Audit resolution and backend conventions

The [audit](patches/dpa4-vector-basis-audit.md) correctly requested general rotation tests and questioned the difference between the dpmodel mapping and the separate legacy PyTorch SeZM vector head.
The two implementations use different packed conventions.
The verified dpmodel / experimental PyTorch convention is:

$$
(x_1,x_2,x_3)=(-v_y,-v_z,v_x).
$$

The Cartesian reconstruction is therefore:

$$
\mathbf v=(x_3,-x_1,-x_2).
$$

This mapping is retained in the runtime patch.
Substituting the legacy PyTorch mapping into the dpmodel graph path produced order-one errors in general rotation diagnostics.
The retained mapping passed the dedicated general SO(3) rotation tests.
The new code and documentation therefore make backend scope explicit instead of attempting to force the two internal conventions to match.

The tests rotate both coordinates and the periodic cell.
They verify scalar invariance, vector covariance, and the rank-two transformation of reconstructed `l=2` features:

$$
s(R\mathbf r)=s(\mathbf r),
\qquad
\mathbf v(R\mathbf r)=R\mathbf v(\mathbf r),
\qquad
T(R\mathbf r)=RT(\mathbf r)R^{\mathsf T}.
$$

## Explicit l=2 alpha construction

Let `s_i` be the invariant scalar features for atom `i`, and let `t_icm` be its packed `l=2` channels.
The coefficient network is DeePMD's native experimental PyTorch `InvarFitting`, configured to output `C+1` invariant coefficients:

$$
(a_i,g_{i1},\ldots,g_{iC})=\operatorname{MLP}(s_i).
$$

The five signed orthonormal symmetric traceless basis matrices, in this backend's packed order, are:

$$
B_1=\frac{1}{\sqrt 2}
\begin{pmatrix}0&-1&0\\-1&0&0\\0&0&0\end{pmatrix},
\qquad
B_2=\frac{1}{\sqrt 2}
\begin{pmatrix}0&0&0\\0&0&1\\0&1&0\end{pmatrix},
$$

$$
B_3=\frac{1}{\sqrt 6}
\begin{pmatrix}-1&0&0\\0&-1&0\\0&0&2\end{pmatrix},
\qquad
B_4=\frac{1}{\sqrt 2}
\begin{pmatrix}0&0&-1\\0&0&0\\-1&0&0\end{pmatrix},
$$

$$
B_5=\frac{1}{\sqrt 2}
\begin{pmatrix}1&0&0\\0&-1&0\\0&0&0\end{pmatrix}.
$$

For each channel, reconstruct its Cartesian STF tensor:

$$
T_{ic}=\sum_{m=1}^{5}t_{icm}B_m.
$$

Then construct the unscaled atomic alpha tensor:

$$
A_i=a_i I+\sum_{c=1}^{C}g_{ic}T_{ic}.
$$

A gate is shared across all five angular components of its channel.
Consequently the network can learn environment-dependent mixing without violating rotational covariance.
The isotropic term is learned independently of the anisotropic STF term.
This head needs no outer product of `l=1` vectors to generate its anisotropic part.
Permanent dipoles continue to use native `DipoleFitting` with the Cartesian `l=1` basis.

The default symmetry-only scaling is:

$$
\alpha_i=s_\alpha A_i.
$$

Symmetry alone does not imply positive eigenvalues.
The existing optional positive-definite construction is supported for this representation too:

$$
\alpha_i=s_\alpha A_iA_i^{\mathsf T}+\delta I,
\qquad
s_\alpha>0,\quad\delta>0.
$$

Type exclusions and padding masks are applied after this transform, so excluded sites retain zero response.
The Gram transform is covariant but changes the parameterization and may affect conditioning.
Its availability is not evidence that it cures the previously observed alpha divergence.

## LES coupling, gradients, and reporting

The new head replaces only the construction of atomic alpha.
The existing LES electrostatic kernel, electric field, induction convention, dielectric reporting, and energy assembly are preserved.
The charge, permanent-dipole, and alpha heads consume the same descriptor pass as the SR energy head.
The model's exception-safe context restores descriptor method lookup after each call.
The fallback LR evaluation also obtains the named features through the same runtime interface.

The energy retains the existing monopole, permanent-dipole, and enabled induced-dipole contributions.
Energy/force losses therefore differentiate through the alpha coefficients, the `l=2` features, and the shared descriptor:

$$
F_{i\mu}=-\frac{\partial E}{\partial r_{i\mu}}.
$$

The smoke and unit tests verify finite, nonzero force-loss gradients in all participating heads and the descriptor.
No detached alpha or BEC/alpha labels are introduced into this E/F-only training path.

Native LES alpha reporting continues to use the existing physical volume factor:

$$
f_\alpha=\frac{90.4756}{2\pi}\simeq14.39964,
\qquad
\alpha_{\rm volume}=f_\alpha\sum_i\alpha_i.
$$

The isotropic volume is one third of its trace.
This conversion describes the plugin's existing direct alpha-sum report; it does not introduce a new dielectric self-consistency transformation.

## Configuration and persistence

Select the explicit head with:

```json
{
  "tensor_fitting": {
    "dipole": {"neuron": [120, 120, 120]},
    "polarizability": {
      "representation": "explicit_l2",
      "neuron": [120, 120, 120],
      "output_scale": 0.01,
      "positive_definite": false
    }
  }
}
```

The descriptor must retain `l=2` at its final readout.
The default representation remains `"native"`, preserving the earlier `PolarFitting` path.
The explicit head supports native invariant-network settings, seeds, precision, type masks, and output scaling.
Native-polar options `fit_diag`, `shift_diag`, and `scale` are accepted at their normalized default values only; nondefault values are rejected because they have no separate interpretation for the STF construction.

The custom fitter serializes its representation tag, version, channel count, and native coefficient-network serialization.
Model deserialization dispatches to this fitter when it sees the custom tag.
Native training checkpoints and EMA checkpoints retain the model configuration and all new weights.
Strict state reloads and portable serialization are tested.

## Validation on restored source

Environment: `deepmd-les-dpa4`, CPU, constrained BLAS/OpenMP thread counts.
The upstream descriptor source files had already been restored before these runs.

- Full plugin regression: **95 passed**.
- Restored bridge DPA4 regression: **7 passed**.
- Combined tensor-interface and native-tensor tests: **40 passed**.
- Three-step native CLI E/F training smoke: passed.
- Strict training checkpoint, EMA checkpoint, portable serialization, and ASE reloads: passed.
- Ruff checks for the plugin and changed smoke/test files: passed.

The combined tensor tests are a subset of the full plugin count.
They cover float32/float64 interface precision, default compatibility, five general rotations for the STF map, one shared trunk execution, positivity options, full force-loss gradients, NumPy/Torch feature parity, context cleanup, strict reload, and finite-difference forces.
Deterministic cross-call comparisons disable the descriptor's training-time random-gamma augmentation.

Smoke artifacts are in [smoke-output/explicit-l2-restored-source](smoke-output/explicit-l2-restored-source).
The [result JSON](smoke-output/explicit-l2-restored-source/result.json) records all participating gradient magnitudes and reload checks.
Synthetic harmonic labels and three steps establish execution, not scientific accuracy.
The unconstrained smoke gives negative alpha eigenvalues, which is permitted by the selected symmetry-only parameterization and is not a physically validated polarizability prediction.
No production training has been launched as part of this recovery.
