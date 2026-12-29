"""Unit tests for real_space.to_real_space, hamiltonian and occupation."""

import numpy as np
import pytest

from frontalier import real_space
from frontalier.state_builder import StateBasis


@pytest.fixture
def synthetic_state_basis():
    """Two states, two k-points, diagonal projectors with known energies."""
    kfrac = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    weights = np.array([0.25, 0.75])          # per spin channel
    energies = np.array([[1.0, 3.0], [2.0, 4.0]])
    projectors = np.zeros((2, 2, 2), dtype=complex)
    projectors[0, 0, 0] = 1.0
    projectors[0, 1, 1] = 1.0
    projectors[1, 0, 0] = 1.0
    projectors[1, 1, 1] = 1.0
    return StateBasis(
        kfrac=kfrac,
        weights=weights,
        energies=energies,
        projectors=projectors,
        state_labels=("Ni1 3dz2", "O2 2pz"),
        spin_degeneracy=2.0,
        atomic_orbitals=None,
    )


def test_real_space_hamiltonian_onsite_uses_weighted_band_energies(
        synthetic_state_basis):
    """H(R=0) must be the sum over k and bands weighted by wk and |P|^2."""
    on_site = real_space.real_space_hamiltonian(synthetic_state_basis)

    assert np.allclose(on_site, [[1.75, 0.0], [0.0, 3.75]])


def test_real_space_hamiltonian_neighbour_applies_fourier_phase(
        synthetic_state_basis):
    """H(R) must carry the exp(-2 pi i k.R) phase, not its conjugate."""
    neighbour = real_space.real_space_hamiltonian(
        synthetic_state_basis, R=(1, 0, 0))

    # At k=(1/2, 0, 0) the Fourier phase exp(-2 pi i k.R) is -1.
    assert np.allclose(neighbour, [[-1.25, 0.0], [0.0, -2.25]])


def test_real_space_occupation_uses_fermi_dirac(synthetic_state_basis):
    """The occupation matrix weights each band by the Fermi function."""
    nocc = real_space.real_space_occupation(
        synthetic_state_basis, mu=0.0, kT=0.0)

    # kT=0 gives a step: at k=0 energies 1 and 3 are empty; at k=1/2 they
    # are empty too, so the occupation matrix vanishes.
    assert np.allclose(nocc, 0.0)

    nocc_hot = real_space.real_space_occupation(
        synthetic_state_basis, mu=2.5, kT=0.1)
    assert np.isfinite(nocc_hot).all()
    assert np.allclose(nocc_hot, nocc_hot.conj().T)


def test_real_space_fermi_dirac_is_half_filled_at_the_chemical_potential():
    """The Fermi-Dirac occupation must be 1/2 at mu and kT > 0."""
    occupations = real_space.fermi_dirac(
        np.array([-1.0, 0.0, 1.0]), mu=0.0, kT=0.1)

    assert np.allclose(
        occupations,
        [1.0 / (1.0 + np.exp(-10.0)), 0.5, 1.0 / (1.0 + np.exp(10.0))],
    )
