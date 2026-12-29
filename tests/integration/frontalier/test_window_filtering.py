"""Integration tests for fragment_model band filtering."""

import numpy as np

from frontalier import fragment_model, real_space


def test_fragment_model_project_on_energy_window_keeps_frontier_shape(lto):
    """The band projection keeps the (k, orbital, state) layout of the model."""
    projected = fragment_model.project_on_energy_window(
        lto.source, lto.lowdin_columns,
        lto.settings.WINDOW[0], lto.settings.WINDOW[1],
    )
    assert projected.shape == lto.lowdin_columns.shape


def test_fragment_model_window_columns_are_orthonormal_per_k(lto):
    """Re-orthonormalisation after the band filter must give a projector."""
    n_states = lto.columns.shape[2]
    assert n_states == sum(len(chosen) for chosen in lto.selected)
    gram = np.einsum(
        "kma,kmb->kab", lto.columns.conj(), lto.columns)
    assert np.allclose(gram, np.eye(n_states), atol=1e-8)


def test_fragment_model_window_keeps_the_selected_states(lto):
    """The filter changes the columns, not which fragment states were chosen."""
    assert lto.builder.band_filter == lto.settings.WINDOW
    assert [len(chosen) for chosen in lto.selected] == [5, 5, 5, 5]
    assert lto.result.metadata.band_filter == lto.settings.WINDOW


def test_state_result_window_hloc_and_nocc_match_reference(lto):
    """The windowed model must reproduce its reference Hloc and n_occ values."""
    reference = lto.reference
    hloc = lto.result.real_space_hamiltonian()
    nocc = lto.result.real_space_occupation(lto.mu, lto.settings.KT)

    assert np.allclose(hloc, hloc.conj().T, atol=1e-8)
    assert np.allclose(nocc, nocc.conj().T, atol=1e-8)
    assert np.isclose(
        np.trace(nocc).real, reference.window_electrons, atol=0.01)

    start = 0
    for chosen in lto.selected:
        stop = start + len(chosen)
        diagonal = np.diag(hloc[start:stop, start:stop]).real
        assert np.allclose(
            diagonal, reference.window_hloc_diagonal, atol=0.01)
        start = stop


def test_fragment_model_window_changes_the_model(lto):
    """The filter must actually have changed the model in LaTiO3."""
    before_hloc = real_space.real_space_hamiltonian(
        lto.source, transform=lto.lowdin_columns)
    after_hloc = lto.result.real_space_hamiltonian()
    assert np.abs(after_hloc - before_hloc).max() > 0.005

    before_nocc = real_space.real_space_occupation(
        lto.source, lto.mu, lto.settings.KT,
        transform=lto.lowdin_columns)
    after_nocc = lto.result.real_space_occupation(lto.mu, lto.settings.KT)
    assert np.trace(after_nocc).real < np.trace(before_nocc).real
