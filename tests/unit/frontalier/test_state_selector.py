"""Unit tests for state_selector selectors and composition."""

import numpy as np
import pytest

from frontalier.atomic_orbitals import AtomicOrbital
from frontalier.fragment_model import FragmentBasisState, FragmentModel
from frontalier.state_selector import (
    DEFAULT_SELECTION,
    ByCharacter,
    Chain,
    DirectIndex,
    EnergyWindow,
    describe_selection,
    select_fragment_states,
)


@pytest.fixture
def fragment():
    """Three ligand p states (E=1..3) followed by five Fe d states (E=4..8)."""
    basis = []
    for m in range(1, 4):
        basis.append(FragmentBasisState(
            AtomicOrbital(len(basis), 2, "O2", 2, 1, m), (0, 0, 0)))
    for m in range(1, 6):
        basis.append(FragmentBasisState(
            AtomicOrbital(len(basis), 1, "Fe1", 4, 2, m), (0, 0, 0)))
    energies = np.arange(1.0, 9.0)
    return FragmentModel(
        origin="Fe1",
        radius=2.3,
        orbital_selection=("Fe 3d", "O 2p"),
        neighbours=(),
        basis_states=tuple(basis),
        hamiltonian=np.zeros((8, 8)),
        eigenvalues=energies,
        eigenvectors=np.eye(8),
    )


def test_selection_default_direct_index_takes_top_five(fragment):
    """The default is DirectIndex([-5,-4,-3,-2,-1]) = top five energies."""
    assert DEFAULT_SELECTION.indices == (-5, -4, -3, -2, -1)
    assert list(select_fragment_states(DEFAULT_SELECTION, fragment)) == [3, 4, 5, 6, 7]


def test_selection_direct_index_allows_variable_counts(fragment):
    """A caller can select fewer or more states than the default five."""
    assert list(select_fragment_states(DirectIndex((-2, -1)), fragment)) == [6, 7]
    assert list(select_fragment_states(DirectIndex((0, 1, 2)), fragment)) == [0, 1, 2]


def test_selection_by_character_filters_species_and_shell(fragment):
    """ByCharacter keeps only states with enough weight on selected shells."""
    fe_states = ByCharacter(("Fe 3d",), min_weight=0.5)
    assert list(select_fragment_states(fe_states, fragment)) == [3, 4, 5, 6, 7]

    o_states = ByCharacter(("O2 2p",), min_weight=0.5)
    assert list(select_fragment_states(o_states, fragment)) == [0, 1, 2]


def test_selection_chain_filters_then_takes_top_state(fragment):
    """The user example: filter Fe 3d, then take the top five/one."""
    selector = Chain(
        ByCharacter(("Fe 3d",), min_weight=0.4),
        DirectIndex((-5, -4, -3, -2, -1)),
    )
    assert list(select_fragment_states(selector, fragment)) == [3, 4, 5, 6, 7]
    top_one = Chain(ByCharacter(("Fe 3d",), 0.4), DirectIndex((-1,)))
    assert list(select_fragment_states(top_one, fragment)) == [7]
    assert describe_selection(selector)["method"] == "chain"


def test_selection_energy_window_uses_absolute_fragment_levels(fragment):
    """EnergyWindow keeps fragment eigenstates inside [emin, emax] in eV."""
    selector = EnergyWindow(4.0, 6.0)
    assert list(select_fragment_states(selector, fragment)) == [3, 4, 5]


def test_selection_validates_empty_duplicate_and_out_of_range(fragment):
    """Bad selector output must fail with a clear message."""
    with pytest.raises(ValueError, match="no states"):
        select_fragment_states(lambda f, c: [], fragment)
    with pytest.raises(ValueError, match="duplicate"):
        select_fragment_states(lambda f, c: [0, 0], fragment)
    with pytest.raises(ValueError, match="out of range"):
        select_fragment_states(lambda f, c: [99], fragment)
