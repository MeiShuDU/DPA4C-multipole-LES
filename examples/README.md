# Established inputs

The eight `*.json` files in this directory are **byte-for-byte copies** of the
inputs that the perchlorate campaign actually ran. They are the only inputs
this plugin treats as established. The `*.py` files beside them are nvalchemi
runner scripts, not training inputs.

Do not edit them in place to explore other settings; copy one, change the copy,
and keep the original as the published record.

## Provenance

Source tree: `desc_bridging/campaign_perchlorate/` in
`github.com/MeiShuDU/deepmd-les`.

| File here | Source path | SHA-256 |
| --- | --- | --- |
| `dpa4_les_linear_readout.json` | `dpa4_les_linear_readout/input.json` | `99bd4fefeb4e6296c7efd6a3d11be166fc279822fd2d4439057c912745973319` |
| `dpa4_les_linear_readout_smoke.json` | `dpa4_les_linear_readout/input_smoke.json` | `f76ddf19a6e8c396a1fefe21ae8fac536c65f6c86cfd07d8d73487d84c087d22` |
| `dpa4c_les_cg_readout.json` | `dpa4c_les_cg_readout/input.json` | `5c72007d43f7cb9fb595d0557dcb8f61ad0fd5c6dde14ce38006b6afc852760e` |
| `dpa4c_les_cg_readout_smoke.json` | `dpa4c_les_cg_readout/input_smoke.json` | `76e0eda34357cb6eb0ea440fb59e7e3b46b097ea66ff7fcfbbf87e07369a7522` |
| `dpa4c_les_multipole_readout.json` | `dpa4c_les_multipole_readout/input.json` | `e27b9bba6cad673dd572ad7587e016b161a8d1a801e9eed7aefccce0a4c0b552` |
| `dpa4c_les_multipole_readout_smoke.json` | `dpa4c_les_multipole_readout/input_smoke.json` | `3b23bb20d8cb931b4692a6d58d6ab67735d0c0ce36467194525acfa1e880aa1c` |
| `dpa4_polar_bypass.json` | `dpa4_polar_bypass/input.json` | `c166fcddcc4d5adc215e89fa4f584d9adaa7fd65ecfaa28a36c8422a531f345a` |
| `dpa4_polar_bypass_smoke.json` | `dpa4_polar_bypass/input_smoke.json` | `8071282287303cb7d5d13ef8e8738f629f8cb9eabc0d8d3eabfd26dbb575f5d2` |

Run `tests/test_model.py::test_established_examples_normalize_and_build` to
check that every file here still normalizes and constructs its model.

## What each arm is

**`dpa4_les_linear_readout`** — `model.type: "dpa4_les"`. This is the primary
DPA4 arm: native DPA4 descriptor at `lmax=mmax=2`, `dpa4_ener` energy fitting,
and the LES multipole kernel with `charge_scale=0.1`. The tensor heads are the
matched MACE construction: `tensor_fitting.dipole.representation:
"equivariant_linear"` and `tensor_fitting.polarizability.representation:
"mace_linear"` with `alpha_irreps: "0e+1o+2e"` and `output_scale: 0.01`.
The descriptor runs float32 with AMP while the heads run float64. This is the
only arm that drives the production MD.

**`dpa4c_les_cg_readout`** — `model.type: "dp_lr_dpa4c_readout"`. The DPA4C
descriptor arm with the two-block Clebsch-Gordan readout,
`architecture: "cg_mlp"` and `hidden_irreps: "8x0e + 8x1o + 8x2e"`. The energy
fitting net is `ener` with `[192, 192, 192]` silu neurons in float64. Readout
scales are `dipole_scale=1.0` and `polarizability_scale=0.01`.

**`dpa4c_les_multipole_readout`** — the same `model.type` as the CG arm, but
with no `dpa4c_readout.architecture` key, which selects the default
`scalar_gated` compatibility head. Kept because it is the reference the CG arm
is compared against, not because it is the recommended choice.

**`dpa4_polar_bypass`** — `model.type: "dpa4_polar"`. A standalone
polarizability model with no energy head, force loss, LES kernel, charge head,
or dipole head. It shares the DPA4 backbone shape with the linear-readout arm
and is trained on `atomic_polarizability.npy` labels only
(`loss.type: "tensor"`, `pref=0.0`, `pref_atomic=1.0`). It never drives MD; the
`dpa4_les_linear_readout` model does that.

## Shared campaign settings

All four arms share one split and one neural-network potential budget:

- Dataset root `/root/app/deepmd-les/bulk-dipole-dataset-no-init-large-CUTOFF/`,
  referenced by absolute path with no copies.
- Training uses 26 systems (2,105 frames); validation holds out the whole
  `Ca2Cl7O85H114Na3` composition (145 frames).
- Type map `O H Au Cs Ca Na Cl Of`, retaining the empty `Au` and `Cs` slots.
- 500 epoch equivalents at `floor(2105/4) = 526` updates each, so 263,000
  optimizer updates.
- Batch size 4, Adam with gradient clipping at norm 10, EMA decay 0.99, and
  full EMA validation every 526 updates in the three E/F arms.

The `*_smoke.json` variants change only the run length and logging cadence so
that a short local check exercises the same architecture. In the three E/F arms
the diff is exactly `numb_steps` (263000 to 2), `disp_freq`, `save_freq`,
`validation_freq`, and the schedule `stop_step`/`stop_lr` (the schedule's
`stop_lr` is the LR the full run reaches at step 2, so the schedule stays
consistent). The polar arm has no schedule and no `validation_freq`; its diff is
`numb_steps` (263000 to 20), `disp_freq` (1052 to 5), `save_freq` (2630 to 10),
and `validation_data.numb_btch` (145 to 3).

## The dataset paths are absolute

Every `training_data.systems` and `validation_data.systems` entry points at
`/root/app/deepmd-les/bulk-dipole-dataset-no-init-large-CUTOFF/`. These inputs
are records of what was run, not portable starting configs. To train on your
own data, replace the system lists and expect to re-derive `sys_probs`, which
are proportional to frame counts in the three E/F arms.

## What is not here

The published trees do not contain checkpoints, raw data, or per-arm `runs/`
artifacts, and these examples therefore do not reference any. The MD, IR/Raman
spectroscopy, and tensor-label evaluation protocols live in the campaign tree,
not in this plugin.
