"""Integration tests for explicit PDOS, COHP and frontier spectra."""

from frontalier import spectral_analysis


def test_spectral_analysis_accepts_explicit_pdos_and_cohp_groups(nio):
    """Explicit groups determine the PDOS, COHP and frontier columns."""
    sigma = nio.settings.DOS_SIGMA
    dos = spectral_analysis.build_pdos(
        nio.source, nio.mu, ["Ni 3d", "O 2p"], sigma=sigma)
    grid = dos["energy"].to_numpy() + nio.mu
    cohp = spectral_analysis.build_cohp(
        nio.source, nio.mu, [("Ni 3d", "O 2p")], sigma=sigma, grid=grid)
    spectra = spectral_analysis.frontier_spectra(
        nio.source, nio.fragments, nio.selected,
        nio.raw_columns, nio.columns, nio.result,
        mu=nio.mu, grid=grid, sigma=sigma, windowed=False,
    )

    assert {"energy", "total", "Ni 3d", "O 2p"} <= set(dos)
    assert {"energy", "Ni 3d - O 2p"} <= set(cohp)
    assert any(column.endswith("| icohp") for column in cohp)
    assert {"dressed", "levels", "frontier"} == set(spectra)
    assert "frontier_window" not in spectra
    assert "Ni1 Frontier1" in spectra["frontier"]
    assert "sum" in spectra["frontier"]


def test_frontier_spectra_levels_peak_at_the_selected_fragment_levels(nio):
    """The AB multiplet curves must come from the selected high-energy states,
    not from the lowest fragment eigenstates (a group-index bug looked like
    AB/B curves sitting at -5 eV)."""
    sigma = nio.settings.DOS_SIGMA
    dos = spectral_analysis.build_pdos(
        nio.source, nio.mu, ["Ni 3d", "O 2p"], sigma=sigma)
    grid = dos["energy"].to_numpy() + nio.mu
    spectra = spectral_analysis.frontier_spectra(
        nio.source, nio.fragments, nio.selected,
        nio.raw_columns, nio.columns, nio.result,
        mu=nio.mu, grid=grid, sigma=sigma, windowed=False,
    )
    levels = spectra["levels"]
    ab_columns = [name for name in levels.columns if name.startswith("AB ")]
    assert len(ab_columns) == 2
    for column in ab_columns:
        level = float(column.split()[1])          # "AB  13.60 eV (3 states)"
        peak = float(levels.loc[levels[column].idxmax(), "energy"])
        assert abs(peak - (level - nio.mu)) < 1.0
