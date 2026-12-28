"""Unit tests for local_model state selection and per-k Loewdin."""

import numpy as np
import pytest

from frontalier import local_model


@pytest.fixture
def simple_spectrum():
    """Four non-degenerate levels with the identity as eigenvectors."""
    return np.array([1.0, 4.0, 2.0, 5.0]), np.eye(4)


@pytest.fixture
def overlapping_columns():
    """Two overlapping columns in a three-orbital space, at one k point."""
    return np.array([[[1.0, 0.0],
                      [1.0, 1.0],
                      [0.0, 1.0]]])


@pytest.fixture
def dependent_columns():
    """Two linearly dependent columns at one k point."""
    return np.array([[[1.0, 0.0],
                      [1.0, 0.0],
                      [0.0, 0.0]]])


def test_local_model_highest_states_returns_top_levels_lowest_first(
        simple_spectrum):
    """Extraction takes the largest eigenvalues but keeps them ascending."""
    eigenvalues, eigenvectors = simple_spectrum

    energies, vectors, chosen = local_model.highest_states(
        eigenvalues, eigenvectors, count=2)

    assert chosen.tolist() == [1, 3]
    assert np.allclose(energies, [4.0, 5.0])
    assert np.allclose(vectors, eigenvectors[:, [1, 3]])


def test_local_model_orthonormal_per_k_makes_columns_orthonormal(
        overlapping_columns):
    """Per-k Loewdin removes the overlap between fragment columns."""
    rotated = local_model.orthonormal_per_k(
        overlapping_columns, verbose=False)
    gram = np.einsum("kma,kmb->kab", rotated.conj(), rotated)

    assert np.allclose(gram, np.eye(2), atol=1e-12)


def test_local_model_orthonormal_per_k_rejects_linear_dependence(
        dependent_columns):
    """A rank-deficient fragment must raise instead of returning noise."""
    with pytest.raises(ValueError, match="linearly dependent"):
        local_model.orthonormal_per_k(dependent_columns, verbose=False)
