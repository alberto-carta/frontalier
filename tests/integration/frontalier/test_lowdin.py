"""Integration tests for fragment_model per-k Loewdin frontier models."""

import numpy as np
import pytest

from frontalier import real_space


def test_fragment_model_lowdin_columns_are_orthonormal_per_k(material):
    """Per-k Loewdin must turn the frontier columns into a projector."""
    n_states = sum(len(chosen) for chosen in material.selected)
    for columns in (material.lowdin_columns, material.columns):
        gram = np.einsum("kma,kmb->kab", columns.conj(), columns)
        assert columns.shape == (
            material.source.nk, material.source.norb, n_states)
        assert np.allclose(gram, np.eye(n_states), atol=1e-10)


def test_fragment_model_frontier_overlap_is_pre_lowdin_k_average(material):
    """The stored overlap must be the k-average before Loewdin."""
    before = material.raw_columns
    expected = np.einsum(
        "k,kma,kmb->ab", material.source.weights, before.conj(), before)

    assert np.allclose(material.overlap, expected, atol=1e-10)
    assert np.allclose(material.overlap, material.overlap.conj().T, atol=1e-10)
    assert np.isclose(
        np.trace(material.overlap).real, before.shape[2], atol=1e-8)


def test_fragment_model_frontier_overlap_spectrum_matches_reference(material):
    """The pre-Lowdin overlap spectrum must match the reference range."""
    reference = material.reference
    values = np.linalg.eigvalsh(material.overlap)

    if reference.overlap_min is None:
        assert np.allclose(values, 1.0, atol=1e-8)
    else:
        assert values.min() == pytest.approx(reference.overlap_min, abs=0.005)
        assert values.max() == pytest.approx(reference.overlap_max, abs=0.005)


def test_state_result_hloc_and_nocc_are_hermitian(material):
    """The frontier local Hamiltonian and occupation matrix must be Hermitian."""
    n_states = material.result.nstates
    hloc = material.result.real_space_hamiltonian()
    nocc = material.result.real_space_occupation(material.mu, material.settings.KT)

    assert hloc.shape == (n_states, n_states)
    assert nocc.shape == (n_states, n_states)
    assert np.allclose(hloc, hloc.conj().T, atol=1e-10)
    assert np.allclose(nocc, nocc.conj().T, atol=1e-10)


def test_state_result_levels_and_hloc_diagonal_match_reference(material):
    """Per-origin levels and the unwindowed Hloc diagonal match the reference."""
    reference = material.reference
    hloc = real_space.real_space_hamiltonian(
        material.source, transform=material.lowdin_columns)
    start = 0
    for index, (fragment, selected) in enumerate(
            zip(material.fragments, material.selected)):
        levels = fragment.eigenvalues[list(selected)]
        assert np.allclose(levels, reference.frontier_levels, atol=0.01)
        stop = start + len(selected)
        diagonal = np.diag(hloc[start:stop, start:stop]).real
        assert np.allclose(diagonal, reference.hloc_diagonal, atol=0.01)
        start = stop


def test_state_result_electron_count_matches_reference(material):
    """The trace of n_occ must reproduce the reference electron count."""
    nocc = real_space.real_space_occupation(
        material.source, material.mu, material.settings.KT,
        transform=material.lowdin_columns)
    assert np.isclose(
        np.trace(nocc).real, material.reference.electrons, atol=0.01)
