"""Integration tests for fragment_model.reembed_columns and real_space."""

import numpy as np
import pytest

from frontalier import fragment_model, real_space


@pytest.fixture
def reembeddings(material):
    """(fragment, selected energies, Bloch columns) for every fragment."""
    result = []
    for fragment, selected in zip(
            material.fragments, material.selected):
        energies = fragment.eigenvalues[list(selected)]
        columns = fragment_model.reembed_columns(
            fragment.basis_states, fragment.eigenvectors, selected,
            material.source.kfrac, material.source.norb,
        )
        result.append((fragment, energies, columns))
    return result


def test_fragment_model_reembed_columns_use_only_fragment_orbitals(
        material, reembeddings):
    """Re-embedding must fill only the orbitals belonging to the fragment."""
    for fragment, energies, columns in reembeddings:
        assert columns.shape == (
            material.source.nk, material.source.norb, len(energies))

        selected_rows = {
            state.orbital.index for state in fragment.basis_states}
        unused_rows = [
            index for index in range(material.source.norb)
            if index not in selected_rows
        ]
        assert np.allclose(columns[:, unused_rows, :], 0.0)


def test_real_space_reembedded_hamiltonian_reproduces_fragment_levels(
        material, reembeddings):
    """Contracting the re-embedded columns with the crystal gives the levels."""
    for _, energies, columns in reembeddings:
        assert columns.shape[2] == len(energies)
        reembedded = real_space.real_space_hamiltonian(
            material.source, transform=columns)

        assert reembedded.shape == (len(energies), len(energies))
        assert np.allclose(np.diag(reembedded), energies, atol=1e-8)
        off_diagonal = reembedded - np.diag(np.diag(reembedded))
        assert np.allclose(off_diagonal, 0.0, atol=1e-8)
