"""Integration tests for fragment_model Hamiltonians and diagonalisation."""

import numpy as np

from frontalier import real_space


def test_fragment_model_hamiltonian_is_hermitian(material):
    """The assembled fragment Hamiltonian must be Hermitian."""
    for fragment in material.fragments:
        assert fragment.hamiltonian.shape == (fragment.size, fragment.size)
        assert np.allclose(
            fragment.hamiltonian, fragment.hamiltonian.conj().T, atol=1e-10)


def test_fragment_model_hamiltonian_matches_H_R_blocks(material):
    """Fragment entries must equal H(R_b - R_a) for the state cell images."""
    for fragment in material.fragments:
        indices = sorted({
            state.orbital.index for state in fragment.basis_states})

        # Check an origin-ligand and a ligand-ligand pair: this catches a
        # wrong cell image or orbital index in the assembled matrix.
        for row, column in ((0, 5), (5, 20)):
            first = fragment.basis_states[row]
            second = fragment.basis_states[column]
            offset = tuple(
                int(value) for value in np.subtract(second.image, first.image))
            block = real_space.real_space_hamiltonian(
                material.source, R=offset, orbital_indices=indices)
            expected = block[
                indices.index(first.orbital.index),
                indices.index(second.orbital.index),
            ]
            assert abs(fragment.hamiltonian[row, column] - expected) < 1e-9


def test_fragment_model_diagonalisation_gives_orthonormal_eigenvectors(
        material):
    """The fragment Hamiltonian must be diagonalised with orthonormal vectors."""
    for fragment in material.fragments:
        residual = np.linalg.norm(
            fragment.hamiltonian @ fragment.eigenvectors
            - fragment.eigenvectors * fragment.eigenvalues
        )
        assert residual < 1e-9
        assert np.allclose(
            fragment.eigenvectors.conj().T @ fragment.eigenvectors,
            np.eye(fragment.size),
            atol=1e-10,
        )
        assert np.all(np.diff(fragment.eigenvalues) >= -1e-10)


def test_fragment_model_levels_match_reference(material):
    """The five highest fragment levels must reproduce the reference values."""
    reference = material.reference

    for fragment in material.fragments:
        assert np.allclose(
            fragment.eigenvalues[-5:], reference.frontier_levels, atol=0.01)
