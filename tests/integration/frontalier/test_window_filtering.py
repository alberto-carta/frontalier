"""Integration tests for local_model.window_frontier band filtering."""

import numpy as np

from frontalier import local_model


def test_local_model_project_on_window_keeps_frontier_shape(lto):
    """The band projection keeps the (k, orbital, state) layout of the model."""
    projected = local_model.project_on_window(
        lto.dump, lto.frontier.columns,
        lto.settings.WINDOW[0], lto.settings.WINDOW[1],
    )

    assert projected.shape == lto.frontier.columns.shape


def test_local_model_window_columns_are_orthonormal_per_k(lto):
    """Re-orthonormalisation after the band filter must give a projector."""
    window = lto.window
    n_states = len(lto.reference.origin_labels) * 5

    assert window is not None
    assert window.columns.shape == lto.frontier.columns.shape

    gram = np.einsum(
        "kma,kmb->kab", window.columns.conj(), window.columns)
    assert np.allclose(gram, np.eye(n_states), atol=1e-8)


def test_local_model_window_levels_are_unchanged(lto):
    """The filter trims the states but does not change the fragment levels."""
    assert np.allclose(
        lto.window.levels, lto.frontier.levels, atol=1e-12)


def test_local_model_window_hloc_and_nocc_match_reference(lto):
    """The windowed model must reproduce its reference Hloc and n_occ values."""
    reference = lto.reference
    window = lto.window

    assert np.allclose(window.hloc, window.hloc.conj().T, atol=1e-8)
    assert np.allclose(window.nocc, window.nocc.conj().T, atol=1e-8)
    assert np.isclose(
        np.trace(window.nocc).real, reference.window_electrons, atol=0.01)

    for index in range(len(reference.origin_labels)):
        block = slice(5 * index, 5 * (index + 1))
        diagonal = np.diag(window.hloc[block, block]).real
        assert np.allclose(
            diagonal, reference.window_hloc_diagonal, atol=0.01)


def test_local_model_window_changes_the_model(lto):
    """The filter must actually have changed the model in LaTiO3."""
    assert np.abs(lto.window.hloc - lto.frontier.hloc).max() > 0.005
    assert np.trace(lto.window.nocc).real < np.trace(lto.frontier.nocc).real
