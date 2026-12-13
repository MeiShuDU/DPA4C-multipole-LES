# Training inputs

| Example | Model | Readout or target |
| --- | --- | --- |
| `dpa4_les_linear_readout.json` | `dpa4_les` | Linear dipole and polarizability heads with LES |
| `dpa4c_les_cg_readout.json` | `dpa4c_les` | `cg_mlp` with LES |
| `dpa4c_les_multipole_readout.json` | `dpa4c_les` | `scalar_gated` with LES |
| `dpa4_polar_bypass.json` | `dpa4_polar` | Supervised atomic polarizability |

The templates retain the perchlorate campaign's architecture, loss, and split.
The LES examples train with energy and force labels and couple the multipole readout to the LES energy.
The `dpa4_polar` example uses `loss.type` set to `tensor` and reads `atomic_polarizability.npy`.
Each example has a shorter `*_smoke.json` variant.

Paths under `data/bulk-dipole-dataset-no-init-large-CUTOFF/` are relative to the directory where you run training.
Place or symlink the dataset there, or replace the system lists and update `sys_probs` and the step budget for the new split.
The historical inputs and their checksums are recorded in the campaign and in this repository's `8e9f035` revision.

## Learning-rate schedule

Omit `model.info.ef_validation_schedule` to use DeePMD's `learning_rate` and `optimizer` settings directly.
The E/F examples select the optional `model.info.ef_validation_schedule` to reproduce the campaign recipe.
It uses Adam with AMSGrad, selective weight decay on descriptor matrices, and warmed-up EMA.
It scores the full EMA validation set with `rmse_e_per_atom**2 + 100 * rmse_f**2` and saves the best checkpoint to `best_ef_ema.pt`.
The results are logged in `ef_schedule.jsonl`.
With `continuation_decay`, the learning rate decays exponentially over the specified absolute optimizer steps.
Without it, validation loss drives plateau decay.

The historical `native_mace_schedule` key is accepted for older runs and retains their original output filenames.
