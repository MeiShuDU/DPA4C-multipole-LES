# DeepMD-LR Runtime Decoupling

## Objective

Remove `deepmd-lr` as an installed or imported runtime dependency while preserving the current DPA4-LES/DPA4C-LES model behavior, supported input configurations, trained checkpoint loading, and nvalchemi integration.

Keep DeePMD-kit 3.2.0 and the pinned `les` kernel as explicit dependencies.
Do not change model semantics or retrain checkpoints as part of the source migration itself.

## Current Runtime Coupling

| Surface | Current dependency | Migration requirement |
| --- | --- | --- |
| DPA4 and DPA4C model classes | `LongRangeEnergyModel`, charge projection, screening, graph construction, backbone capture, strain helpers | Move the required model base and helpers into maintained `deepmd_dpa4_les` modules while preserving the registered model types and module/state-dict layout. |
| Input validation | `deepmd_lr.argcheck` and its schema helpers | Register DPA4-LES schemas directly and preserve strict input validation. |
| Plugin initialization | `deepmd_lr.register` | Replace its side-effect imports deliberately, including only the fitting, loss, EMA, compression, and alias hooks required by supported DPA4-LES workflows. |
| ASE calculator and checkpoint loading | `deepmd_lr.ase` | Provide a maintained full-model inference path; do not silently fall back to a short-range-only DeePMD calculator. |
| nvalchemi | Driver, evaluator, setup, partition, integrators, charge helpers, and strain helpers from `deepmd_lr.nvalchemi` | Keep the current validated integration behavior, but establish direct ownership or an explicitly bounded lower-level dependency. |
| Examples, tests, and analysis tools | Reference-only `deepmd_lr` imports | Replace with maintained APIs or clearly isolate as historical comparison tools. |

## Migration Rules

1. Preserve each existing registered model type, JSON field, default, and serialized model definition until a separately reviewed deprecation.
2. Preserve registered module names and parameter tree names so checkpoints continue to load strictly.
3. Port only code exercised by supported configurations; do not copy unrelated long-range backends merely to preserve an unused upstream API.
4. Keep upstream MIT copyright and license notices for any adapted source, and record source revision and local modifications in a `THIRD_PARTY_NOTICES` file.
5. Do not modify or clean the separate `/root/app/deps/deepmd-lr` checkout as part of this migration.
6. Keep the existing uncommitted DPA4C readout and alpha-only changes intact; they are outside the dependency migration scope.

## Required Acceptance Tests

- Install and import the package in a clean environment where `deepmd-lr` is absent.
- Normalize every supported example input with strict schema validation and construct each model type.
- Strictly load representative DPA4, DPA4C scalar-gated, DPA4C CG, and polar checkpoints.
- Compare pre/post-migration energy, force, charge, intrinsic dipole, induced dipole, and polarizability outputs on fixed fixtures.
- Round-trip native, EMA, and portable checkpoints; check optimizer/scheduler resume separately.
- Run CPU model smokes, the CUDA nvalchemi smoke, and the existing test suite in the production-compatible DeePMD 3.2.0 environment.
- Verify package metadata and source contain no runtime `deepmd_lr` dependency or import; historical provenance references may remain in documentation.

## Initial Scope Audit

The current plugin working tree already contains unrelated uncommitted DPA4C changes.
Keep those changes untouched while migrating this dependency.

The locally available `deepmd-lr` checkout is at `dc6829490a503599c24d43dd3d2da7b25fb55839` and has its own uncommitted documentation and charge-scale changes.
Do not copy from that dirty checkout without comparing each source file against the pinned revision plus the documented charge-scale patch.

The first implementation slice should establish a characterization fixture and a clean target-environment test path before moving the `LongRangeEnergyModel` base.

## Progress, December 12, 2026

The local environment is `/root/miniconda3/envs/deepmd-les-dpa4/bin/python` with PyTorch 2.11.0+cpu and DeePMD-kit 3.2.0.
The pre-migration full test baseline is 191 passed, 18 skipped, and 1 expected failure.

The first code slice copied the Born-response, charge, neighbor-graph, cell, compression, reciprocal-term, and long-range base modules into `deepmd_dpa4_les/_runtime/`.
DPA4/DPA4C model imports now use the maintained internal copies for those modules.
The internal long-range base deliberately does not register a standalone `dp_lr` model; the established DPA4-LES subclasses retain their legacy public model types and serialization.

A no-H-alpha DPA4C smoke checkpoint at `runs/smoke_local_20261211/model.ckpt-2.pt` was loaded before and after the first slice on the fixed 360-atom alumina-water structure.
Energy, force, virial, charge, intrinsic dipole, and polarizability outputs matched bit-for-bit across all 12 floating-point output tensors.
The checkpoint SHA-256 is `e828d23904c92dff1df6c3bb8e8aa69c5b192bcb549682457b8eabad88855eaf`.
The private numerical baseline was generated transiently at `/tmp/dpa4c-les-before-decoupling-noh-smoke.npz` and was not checked into the public repository.

The full test suite passed again after the first slice: 191 passed, 18 skipped, and 1 expected failure.
At the first-slice checkpoint, plugin registration, schema construction, ASE loading, and nvalchemi still had direct runtime imports; subsequent slices below remove them.

The second implementation slice also moved the full-forward ASE loader/calculator to `deepmd_dpa4_les/_runtime/ase.py` and the long-range schema helpers to `deepmd_dpa4_les/_runtime/schema.py`.
The DPA4C readout schema now consumes the internal helper rather than importing `deepmd_lr.argcheck`.
The public wrapper at `deepmd_dpa4_les/ase.py` now uses the maintained internal calculator base.

The internal base model, ASE loader, and schema helper have each loaded the local DPA4C smoke checkpoint and preserved its recorded model type and parameters.
A full end-to-end strict-checkpoint output comparison is recorded above for the first two code slices.
The local source environment is confirmed and full-suite validation is being repeated as the migration continues.


## Standalone runtime and validation, December 12, 2026

The maintained nvalchemi package now owns the copied driver, evaluator, neighbor list, partitioning, integrators, optimizers, setup, and thermodynamics modules under `deepmd_dpa4_les/nvalchemi/`.
The LES-specific evaluator remains in `deepmd_dpa4_les/nvalchemi_adapter.py`, and the public `deepmd_dpa4_les.nvalchemi` API composes the two layers.
All copied source files retain their MIT SPDX notices, and `THIRD_PARTY_NOTICES` records their origin and scope.

`deepmd_dpa4_les/` has no Python import from `deepmd_lr`; pyproject dependencies and installation docs no longer require it.
The only remaining `deepmd_lr` text in runtime Python is in compatibility marker attribute names and one folded-state key, retained to interoperate safely if a user separately installs the legacy plugin.
A clean-interpreter test filters the legacy entry point, imports the package and its nvalchemi API, and asserts that no `deepmd_lr` module entered `sys.modules`.

The no-H-alpha DPA4C smoke checkpoint was reloaded after the full migration with the legacy entry point filtered out.
All 12 floating-point model outputs matched the pre-migration values bit-for-bit on the same 360-atom alumina-water structure.

The first full suite under the clean-entry-point bootstrap exposed two tests that explicitly expected the legacy standalone `dp_lr` model to be registered.
Those tests now target the project's supported DPA4/DPA4C-LES model types instead.
The scalar charge-scale regression test preserves the existing route-specific scaling convention: the DPA4C LES path retains its historical two applications, while the scalar Ewald DPA4 path applies the configured scale once.
No charge-scale behavior was changed by this dependency migration.

Both the clean-entry-point full suite and the normal local-environment full suite on the current working tree now pass with 192 passed, 18 skipped, and 1 expected failure. These counts include pre-existing uncommitted alpha-constraint changes and should not be interpreted as a count for the isolated dependency-decoupling commit.
The standalone import-block test passes for five entry points, including `deepmd_dpa4_les.nvalchemi`.
`ruff check` and `compileall` pass for the maintained package and changed tests/examples/tools.
The local environment is CPU-only, so CUDA-specific runtime tests remain skipped and the migrated nvalchemi CUDA engine has not yet been GPU-smoke-tested.
