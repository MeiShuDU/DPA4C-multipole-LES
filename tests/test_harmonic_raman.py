"""Analytic polarizability and normal-mode normalization checks."""

import numpy as np
import pytest
import torch

from deepmd_dpa4_les.harmonic_raman import (
    WAVENUMBER_FACTOR,
    gaussian_spectrum,
    physical_alpha,
    solve_modes,
)


def test_polarizability_derivative_includes_dielectric_response():
    x = torch.tensor(0.2, dtype=torch.float64, requires_grad=True)
    raw = torch.eye(3, dtype=torch.float64) * (2 + x)
    alpha = physical_alpha(raw, 1000)
    (gradient,) = torch.autograd.grad(alpha[0, 0], x)
    c = (90.4756 / (2 * np.pi)) * 1.78
    b = 1 / (1000 * 0.00552635)
    assert gradient.item() == pytest.approx(c / (1 + b * 2.2) ** 2, rel=1e-12)
    frozen = c / (1 + b * 2.2)
    assert abs(gradient.item() - frozen) > 0.1


def test_diatomic_activity_and_mass_weighted_frequencies():
    masses = np.array([1.0, 2.0])
    h = np.zeros((6, 6))
    k = 2.0
    h[0, 0] = h[3, 3] = k
    h[0, 3] = h[3, 0] = -k
    jac = np.zeros((3, 3, 2, 3))
    jac[:, :, 0, 0] = np.eye(3)
    jac[:, :, 1, 0] = -np.eye(3)
    modes = solve_modes(h, masses, jac)
    freq = modes["frequencies_cm1"][-1]
    assert freq == pytest.approx(np.sqrt(3) * WAVENUMBER_FACTOR)
    assert modes["isotropic_activity"][-1] == pytest.approx(1.5)
    assert modes["anisotropic_frobenius_activity"][-1] == pytest.approx(0, abs=1e-30)
    assert modes["placzek_activity"][-1] == pytest.approx(67.5)
    assert modes["diagnostics"]["translation_overlap"] < 1e-12
    assert modes["diagnostics"]["acoustic_residual"] < 1e-12
    assert modes["diagnostics"]["near_zero_modes"] == 2
    grid = np.arange(0, 4000, 0.5)
    curve = gaussian_spectrum(np.array([freq]), np.array([2.0]), grid, 20)
    assert np.trapezoid(curve, grid) == pytest.approx(2, rel=1e-8)


def test_mode_activities_are_rotation_covariant_and_translation_free():
    generator = np.random.default_rng(2718)
    masses = np.array([16.0, 1.0, 1.0])
    root = np.repeat(np.sqrt(masses), 3)
    t = np.zeros((9, 3))
    for a in range(3):
        t[a::3, a] = np.sqrt(masses / masses.sum())
    projector = np.eye(9) - t @ t.T
    matrix = generator.normal(size=(9, 9))
    d = projector @ (matrix @ matrix.T + np.eye(9)) @ projector
    h = d * root[:, None] * root[None, :]
    jac = generator.normal(size=(3, 3, 3, 3))
    jac = (jac + jac.transpose(1, 0, 2, 3)) / 2
    jac -= jac.mean(axis=2, keepdims=True)
    original = solve_modes(h, masses, jac)
    rotation, _ = np.linalg.qr(generator.normal(size=(3, 3)))
    big = np.kron(np.eye(3), rotation)
    hj = big @ h @ big.T
    rotated_jac = np.einsum("pa,qb,abic,rc->pqir", rotation, rotation, jac, rotation)
    rotated = solve_modes(hj, masses, rotated_jac)
    np.testing.assert_allclose(
        original["frequencies_cm1"], rotated["frequencies_cm1"], atol=1e-10
    )
    for key in [
        "isotropic_activity",
        "anisotropic_frobenius_activity",
        "placzek_activity",
    ]:
        np.testing.assert_allclose(original[key], rotated[key], rtol=1e-11, atol=1e-12)
    assert original["diagnostics"]["alpha_translation_residual"] < 1e-13
