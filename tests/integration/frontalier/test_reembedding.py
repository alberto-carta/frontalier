"""Integration tests for local_model.bloch_columns and operators.hamiltonian."""

import numpy as np
import pytest

from frontalier import local_model, operators


@pytest.fixture
def reembeddings(material):
    """(model, selected energies, Bloch columns) for every fragment."""
    result = []
    for model in material.models:
        energies, _, chosen = local_model.highest_states(
            model.eigenvalues, model.eigenvectors, count=5)
        columns = local_model.bloch_columns(
            model.states, model.eigenvectors, chosen,
            material.dump.kfrac, material.dump.norb,
        )
        result.append((model, energies, columns))
    return result


def test_local_model_bloch_columns_use_only_fragment_orbitals(material,
                                                              reembeddings):
    """Re-embedding must fill only the orbitals belonging to the fragment."""
    for model, _, columns in reembeddings:
        assert columns.shape == (material.dump.nk, material.dump.norb, 5)

        selected_rows = {state.orbital.index for state in model.states}
        unused_rows = [
            index for index in range(material.dump.norb)
            if index not in selected_rows
        ]
        assert np.allclose(columns[:, unused_rows, :], 0.0)


def test_operators_reembedded_hamiltonian_reproduces_fragment_levels(
        material, reembeddings):
    """Contracting the re-embedded columns with the crystal gives the levels."""
    for _, energies, columns in reembeddings:
        reembedded = operators.hamiltonian(material.dump, transform=columns)

        assert reembedded.shape == (5, 5)
        assert np.allclose(np.diag(reembedded), energies, atol=1e-8)
        off_diagonal = reembedded - np.diag(np.diag(reembedded))
        assert np.allclose(off_diagonal, 0.0, atol=1e-8)
