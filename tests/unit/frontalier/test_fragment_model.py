"""Unit tests for fragment_model.per-k Loewdin and fragment partitions."""

import numpy as np
import pytest

from frontalier import fragment_model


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


def test_fragment_model_lowdin_per_k_makes_columns_orthonormal(
        overlapping_columns):
    """Per-k Loewdin removes the overlap between fragment columns."""
    rotated = fragment_model.lowdin_per_k(
        overlapping_columns, verbose=False)
    gram = np.einsum("kma,kmb->kab", rotated.conj(), rotated)

    assert np.allclose(gram, np.eye(2), atol=1e-12)


def test_fragment_model_lowdin_per_k_rejects_linear_dependence(
        dependent_columns):
    """A rank-deficient fragment must raise instead of returning noise."""
    with pytest.raises(ValueError, match="linearly dependent"):
        fragment_model.lowdin_per_k(dependent_columns, verbose=False)


def test_fragment_model_k_averaged_overlap_matches_definition():
    """S = sum_k w_k U(k)^dag U(k) must keep the k weights."""
    columns = np.array([[[1.0, 0.0], [0.0, 1.0]],
                        [[1.0, 0.0], [1.0, 0.0]]])
    weights = np.array([0.25, 0.75])

    overlap = fragment_model.k_averaged_overlap(columns, weights)

    assert np.allclose(overlap, [[1.75, 0.0], [0.0, 0.25]])
