"""Integration tests for local_model fragment Hamiltonians and diagonalisation."""

import numpy as np

from frontalier import operators


def test_local_model_fragment_hamiltonian_is_hermitian(material):
    """The assembled fragment Hamiltonian must be Hermitian."""
    for model in material.models:
        assert model.hamiltonian.shape == (model.size, model.size)
        assert np.allclose(
            model.hamiltonian, model.hamiltonian.conj().T, atol=1e-10)


def test_local_model_fragment_hamiltonian_matches_H_R_blocks(material):
    """Fragment entries must equal H(R_b - R_a) for the state cell images."""
    for model in material.models:
        indices = sorted({state.orbital.index for state in model.states})

        # Check an origin-ligand and a ligand-ligand pair: this catches a
        # wrong cell image or orbital index in the assembled matrix.
        for row, column in ((0, 5), (5, 20)):
            first = model.states[row]
            second = model.states[column]
            offset = tuple(
                int(value) for value in np.subtract(second.image, first.image))
            block = operators.hamiltonian(
                material.dump, R=offset, orbital_indices=indices)
            expected = block[
                indices.index(first.orbital.index),
                indices.index(second.orbital.index),
            ]
            assert abs(model.hamiltonian[row, column] - expected) < 1e-9


def test_local_model_diagonalisation_gives_orthonormal_eigenvectors(material):
    """The fragment Hamiltonian must be diagonalised with orthonormal vectors."""
    for model in material.models:
        residual = np.linalg.norm(
            model.hamiltonian @ model.eigenvectors
            - model.eigenvectors * model.eigenvalues
        )
        assert residual < 1e-9
        assert np.allclose(
            model.eigenvectors.conj().T @ model.eigenvectors,
            np.eye(model.size),
            atol=1e-10,
        )
        assert np.all(np.diff(model.eigenvalues) >= -1e-10)


def test_local_model_fragment_levels_match_reference(material):
    """The five highest fragment levels must reproduce the reference values."""
    reference = material.reference

    for model in material.models:
        assert np.allclose(
            model.eigenvalues[-5:], reference.frontier_levels, atol=0.01)
