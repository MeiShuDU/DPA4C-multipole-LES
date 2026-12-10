# Multipole BEC polarization-current readout

Implemented locally on December 7, 2026, as an optional observation of the unchanged field-free potential.
The implementation supports DPA4 linear and DPA4C scalar-gated/CG multipole LES models.
The existing OH-self observable and the new full BEC-current observable can be recorded on the same trajectory.
They are different observables and should not be relabelled as equivalent estimators.

## Definition

Following Eq.27-28 of the local Multipole LES manuscript `2605.05746v2.pdf`, use a periodic monopole response and the complete onsite dipole response.
For an axis-aligned orthogonal box, choose `k_a=2*pi*h/L_a`, with positive integer `h`.
The finite-k estimate is:

\[
 Z_{iab}(k_a)=q_i\delta_{ab}
 +\frac{1}{k_a}\sum_j\sin[k_a(r_{ja}-r_{ia})]
       \frac{\partial q_j}{\partial r_{ib}}
 +\frac{\partial\sum_j(u_{ja}+u^{ind}_{ja})}{\partial r_{ib}}.
\]

The charge projection, all descriptor layers, permanent multipole heads, alpha head and global induced-dipole kernel remain in the derivative path.
Quadrupoles affect the induced response through LES; there is no added direct quadrupole term in the k-to-zero electric dipole definition.
Target dephasing is applied after differentiation and is not itself differentiated.
Integer reciprocal phases ensure invariance to independently translating atomic representatives by cell vectors.
This finite-cell observable is not a proved k-to-zero limit, and its acoustic sum need not vanish even for a neutral frame.
The code outputs that residual without projecting it away.
Increasing the harmonic gives another finite-k check, not a smaller k; smaller k requires a validated enlarged-cell calculation.
Only axis-aligned orthogonal cells are supported for BEC; existing force-only triclinic support remains available.

The output is `born_charge[N,A,3]`, where `A` follows `born_axes` and the last index is the displacement/velocity axis.
The current is `J_a=sum_i,b w_i*Z_iab*v_ib`.
A surface weight selects the displaced atom, as in the manuscript; it does not weight source multipoles before differentiation, nor introduce a derivative of the window.
Raw total, upper laboratory, lower laboratory and outward-combined currents can be saved separately.
Neither an absolute value nor a sign chosen to match an experimental peak is applied.
The comparison of opposite interfaces still requires a consistent full vector/tensor frame convention.

## Public API

```python
from deepmd_dpa4_les.nvalchemi import build_evaluator

# Only the z polarization row is needed for the usual xxz/yyz SFG current.
ev = build_evaluator(
    checkpoint, atoms, device="cuda:0",
    compute_born=True, born_axes=(2,), born_harmonic=1,
    eps_inf=1.0,
)
energy, force = ev(positions)
J = ev.polarization_current(velocities_A_per_fs, weights)
```

`born_axes=(0,1,2)` computes the full tensor, while `born_components=True` additionally exposes monopole, permanent-dipole and induced-dipole contributions.
The observation returns native scaled checkpoint quantities; `eps_inf` is the existing fixed square-root observation factor and does not affect energy or forces.
No density-derived epsilon or frequency-dependent Fresnel correction is applied here.
A time-dependent dielectric conversion would require a separately specified derivative convention and must not be simulated by changing a fixed factor per step.
The native atomic alpha is retained as before; this does not prove it is the total finite-field screened susceptibility.
External-field dynamics is still refused because implementing an observational BEC is not a validation of finite-field energy/force/stress coupling.
Charge filters remain incompatible with `compute_born` through the existing evaluator guard.
The inherited direct-model Born shortcut is still refused; use this new nvalchemi response path.

## Buffered recorder

```python
from deepmd_dpa4_les.sfg_current import SFGCurrentRecorder

recorder = SFGCurrentRecorder(
    "production_bec_current.h5", dt_fs=0.25,
    flush_every=1000,
    metadata={"checkpoint_sha256": checkpoint_sha256},
)
md.attach(recorder.sample, interval=1, md=md, sync_atoms=False)
md.attach(recorder.flush, interval=1000, sync_atoms=False)
try:
    md.run(steps)
finally:
    recorder.close()
```

Attach the existing interface/OH recorder to the same `md` as well for a paired comparison.
The sampler checks the MD timestep and evaluation freshness, then uses finalized full-step velocities and BEC at the same coordinates.
ASE-time velocities are converted to angstrom/fs once inside the recorder.
Device-resident references protect the optical data from another observer triggering the evaluator's lazy numpy conversion.
HDF5 stores only per-step currents, total native alpha, actual wavevectors and the acoustic residual, with batched writes.
No dense trajectory or per-step atomic BEC is written.
An `(N,)` window or `(W,N)` multiple-window callback can be supplied.
`planar_current_windows` provides total/upper/lower/outward-combined windows with explicit center and transition widths; these are selection windows, not dielectric profiles.

For restart, flush observations at every MD checkpoint interval and set `resume_step` to the MD restart step.
The recorder rejects missing/duplicate steps and mismatched observation definitions, and truncates committed samples beyond the integrator's checkpoint.
A fresh run refuses to overwrite an existing observation file.

## TiO2 campaign integration

`campaign_tio2_water/md/run_interface_md.py` accepts `--bec-current` to attach this recorder in addition to its existing `InterfaceRecorder` during production.
The derivative work is disabled during relaxation and equilibration.
The normal row is selected; `--bec-harmonic` controls the finite reciprocal wavevector.
`--bec-inner-A` and `--bec-outer-A` specify an optional smooth exclusion around the periodic Ti-center plane, defaulting to 0 and 1 A.
This narrow center transition combines the two interfaces while retaining the unweighted total-current channel and separate laboratory-side channels.
It is not the 0-7 A water-side dielectric-interface definition and must not be confused with it.
The full native alpha includes the solid contribution; a water-only mask is not silently applied.
The extra file is `production_bec_current.h5`.
Old runs without the flag retain their recorded argument schema and produce no BEC file.
No existing run has been resumed, replaced, or submitted by this implementation task.

## Validation and limitations

The original `compute_born=True` refusal was first reproduced through the actual multipole partitioned-evaluation entry, replacing only CUDA neighbor search with the dense CPU oracle.
Tests compare full response against native-model finite differences for scalar-gated/CG DPA4C and multilayer linear DPA4.
Checks also cover E/F invariance, induced response, independent periodic images, translation, normal reversal, selected rows, dielectric scaling, window contraction, units, buffered writes and restart.
The analytic constant-charge check fixes the tensor index convention.
Real-checkpoint CPU smokes are under `smoke-output/bec_current_20261207/`.
The installed local PyTorch is CPU-only, despite the host exposing a GPU, so the public CUDA integration/MD acceptance test is provided but has not been executed successfully here.
These CPU tests do not establish GPU speed or production MD stability.
The full GPU test remains required on a CUDA-enabled environment before formal MD.
