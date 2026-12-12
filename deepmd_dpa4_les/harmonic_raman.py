"""Mass-weighted periodic modes and harmonic polarizability response."""

import numpy as np
import torch
from scipy.linalg import null_space

WAVENUMBER_FACTOR = np.sqrt(1.602176634e-19 / (1e-20 * 1.66053906660e-27)) / (
    2 * np.pi * 2.99792458e10
)


def physical_alpha(raw, volume, epsilon_infty=1.78):
    """Differentiable campaign conversion; includes derivative of susceptibility."""
    chi = raw.diagonal(dim1=-2, dim2=-1).sum(-1) / (3 * volume * 0.00552635)
    denominator = 1 + chi
    if not bool(torch.isfinite(denominator).all()) or bool((denominator <= 0).any()):
        raise FloatingPointError("invalid polarizability dielectric denominator")
    return (
        raw * ((90.4756 / (2 * np.pi)) * epsilon_infty / denominator)[..., None, None]
    )


def alpha_coordinate_jacobian(model, coord, atype, box):
    """Use the same local head graph, with no detached geometry or frozen epsilon."""
    from deepmd_dpa4_les._runtime.charge import resolve_charge_spin
    from deepmd_dpa4_les._runtime.lr_model import _run_backbone
    from deepmd_dpa4_les._runtime.neighbors import build_neighbor_graph_fast

    coord = coord.detach().clone().requires_grad_(True)
    condition = resolve_charge_spin(model, None, 1, coord)
    with torch.enable_grad():
        graph = build_neighbor_graph_fast(coord, atype, box, model.get_rcut())
        with model.local_long_range_capture() as captured:
            _run_backbone(model, graph, atype.reshape(-1), condition)
        output = model.local_long_range_outputs(captured, atype, condition)
        atomic = output["polarizability"]
        if atomic is None:
            raise ValueError("checkpoint has no polarizability head")
        raw = atomic.sum(dim=1)[0]
        volume = torch.linalg.det(box[0])
        physical = physical_alpha(raw, volume)
        jac_raw, jac = [], []
        for a in range(3):
            for b in range(3):
                jac_raw.append(
                    torch.autograd.grad(raw[a, b], coord, retain_graph=True)[0][0]
                )
                jac.append(
                    torch.autograd.grad(physical[a, b], coord, retain_graph=True)[0][0]
                )
        arrays = [
            raw,
            physical,
            torch.stack(jac_raw).reshape(3, 3, -1, 3),
            torch.stack(jac).reshape(3, 3, -1, 3),
            atomic[0],
        ]
    return tuple(a.detach().cpu().double().numpy() for a in arrays)


def solve_modes(hessian, masses, alpha_jacobian, frequency_cutoff=10.0):
    """Remove only three periodic translations after recording raw residuals."""
    masses = np.asarray(masses, dtype=np.float64)
    n = len(masses)
    size = 3 * n
    hessian = np.asarray(hessian, dtype=np.float64).reshape(size, size)
    asym = np.linalg.norm(hessian - hessian.T) / max(np.linalg.norm(hessian), 1e-30)
    h = (hessian + hessian.T) / 2
    root = np.repeat(np.sqrt(masses), 3)
    d = h / root[:, None] / root[None, :]
    t = np.zeros((size, 3))
    for axis in range(3):
        t[axis::3, axis] = np.sqrt(masses) / np.sqrt(masses.sum())
    q = null_space(t.T)
    eig, small_vec = np.linalg.eigh(q.T @ d @ q)
    vec = q @ small_vec
    freq = np.sign(eig) * np.sqrt(abs(eig)) * WAVENUMBER_FACTOR
    displacement = vec / root[:, None]
    jac = np.asarray(alpha_jacobian).reshape(3, 3, size)
    raman = np.einsum("abj,jk->kab", jac, displacement)
    iso = np.trace(raman, axis1=1, axis2=2) / 3
    beta = raman - iso[:, None, None] * np.eye(3)
    frob = np.sum(beta**2, axis=(1, 2))
    gamma2 = 1.5 * frob
    placzek = 45 * iso**2 + 7 * gamma2
    retained = freq > frequency_cutoff
    return dict(
        eigenvalues=eig,
        frequencies_cm1=freq,
        eigenvectors=vec,
        displacements_A_per_sqrt_amu=displacement,
        raman_tensors=raman,
        isotropic_activity=iso**2,
        anisotropic_frobenius_activity=frob,
        gamma_squared=gamma2,
        placzek_activity=placzek,
        reduced_0K_isotropic=np.where(retained, freq * iso**2, 0),
        reduced_0K_anisotropic=np.where(retained, freq * frob, 0),
        reduced_classical_isotropic=iso**2,
        reduced_classical_anisotropic=frob,
        retained=retained,
        diagnostics=dict(
            hessian_relative_asymmetry=float(asym),
            acoustic_residual=float(
                np.linalg.norm(d @ t) / max(np.linalg.norm(d), 1e-30)
            ),
            orthonormal_residual=float(np.linalg.norm(vec.T @ vec - np.eye(size - 3))),
            translation_overlap=float(np.linalg.norm(t.T @ vec)),
            imaginary_modes=int((freq < -frequency_cutoff).sum()),
            near_zero_modes=int((abs(freq) <= frequency_cutoff).sum()),
            positive_modes=int(retained.sum()),
            min_frequency_cm1=float(freq.min()),
            max_frequency_cm1=float(freq.max()),
            alpha_translation_residual=float(
                np.linalg.norm(np.asarray(alpha_jacobian).sum(axis=2))
            ),
            translations_projected=3,
        ),
    )


def gaussian_spectrum(frequencies, activity, grid, sigma=20.0):
    return (
        np.exp(-0.5 * ((grid[:, None] - frequencies[None, :]) / sigma) ** 2)
        @ activity
        / (np.sqrt(2 * np.pi) * sigma)
    )
