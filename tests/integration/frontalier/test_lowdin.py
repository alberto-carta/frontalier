"""Integration tests for local_model per-k Loewdin frontier models."""

import numpy as np
import pytest

from frontalier import local_model


def _pre_lowdin_columns(material):
    """The selected Bloch columns of every origin, before Loewdin."""
    blocks = []
    for model in material.models:
        _, _, chosen = local_model.highest_states(
            model.eigenvalues, model.eigenvectors, count=5)
        blocks.append(local_model.bloch_columns(
            model.states, model.eigenvectors, chosen,
            material.dump.kfrac, material.dump.norb,
        ))
    return np.concatenate(blocks, axis=2)


def test_local_model_lowdin_columns_are_orthonormal_per_k(material):
    """Per-k Loewdin must turn the frontier columns into a projector."""
    frontier = material.frontier
    n_states = len(material.reference.origin_labels) * 5

    assert frontier.origins == list(material.reference.origin_labels)
    assert frontier.columns.shape == (
        material.dump.nk, material.dump.norb, n_states)

    gram = np.einsum(
        "kma,kmb->kab", frontier.columns.conj(), frontier.columns)
    assert np.allclose(gram, np.eye(n_states), atol=1e-10)


def test_local_model_frontier_overlap_is_pre_lowdin_k_average(material):
    """frontier.overlap must be the k-averaged overlap before the rotation."""
    frontier = material.frontier
    before = _pre_lowdin_columns(material)
    expected = np.einsum(
        "k,kma,kmb->ab", material.dump.weights, before.conj(), before)

    assert np.allclose(frontier.overlap, expected, atol=1e-10)
    assert np.allclose(frontier.overlap, frontier.overlap.conj().T, atol=1e-10)
    assert np.isclose(
        np.trace(frontier.overlap).real, before.shape[2], atol=1e-8)


def test_local_model_frontier_overlap_spectrum_matches_reference(material):
    """The pre-Lowdin overlap spectrum must match the reference range."""
    reference = material.reference
    values = np.linalg.eigvalsh(material.frontier.overlap)

    if reference.overlap_min is None:
        assert np.allclose(values, 1.0, atol=1e-8)
    else:
        assert values.min() == pytest.approx(reference.overlap_min, abs=0.005)
        assert values.max() == pytest.approx(reference.overlap_max, abs=0.005)


def test_local_model_frontier_hloc_and_nocc_are_hermitian(material):
    """The dressed local Hamiltonian and occupation matrix must be Hermitian."""
    frontier = material.frontier
    n_states = len(material.reference.origin_labels) * 5

    assert frontier.hloc.shape == (n_states, n_states)
    assert frontier.nocc.shape == (n_states, n_states)
    assert np.allclose(frontier.hloc, frontier.hloc.conj().T, atol=1e-10)
    assert np.allclose(frontier.nocc, frontier.nocc.conj().T, atol=1e-10)


def test_local_model_frontier_levels_and_hloc_diagonal_match_reference(material):
    """Per-origin levels and Hloc diagonals must reproduce the reference."""
    reference = material.reference
    frontier = material.frontier

    for index in range(len(reference.origin_labels)):
        block = slice(5 * index, 5 * (index + 1))
        assert np.allclose(
            frontier.levels[block], reference.frontier_levels, atol=0.01)
        diagonal = np.diag(frontier.hloc[block, block]).real
        assert np.allclose(diagonal, reference.hloc_diagonal, atol=0.01)


def test_local_model_frontier_electron_count_matches_reference(material):
    """The trace of n_occ must reproduce the reference electron count."""
    assert np.isclose(
        np.trace(material.frontier.nocc).real,
        material.reference.electrons,
        atol=0.01,
    )
