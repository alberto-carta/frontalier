"""Unit tests for fragments.coordination_shell and atom-label helpers."""

import pytest
from pymatgen.core import Lattice, Structure

from frontalier import fragments


@pytest.fixture
def periodic_cell():
    """A cubic cell with one Cl just inside the neighbouring periodic image."""
    lattice = Lattice.cubic(4.0)
    return Structure(
        lattice,
        ["Na", "Cl"],
        [[0.0, 0.0, 0.0], [0.95, 0.0, 0.0]],
    )


@pytest.fixture
def mixed_ti_cell():
    """A small cell with two Ti atoms and one O atom."""
    lattice = Lattice.cubic(3.0)
    return Structure(
        lattice,
        ["Ti", "O", "Ti"],
        [[0.0, 0.0, 0.0], [0.5, 0.5, 0.5], [0.5, 0.0, 0.0]],
    )


def test_fragments_coordination_shell_records_periodic_image(periodic_cell):
    """A neighbour at the cell boundary must be returned with its image R."""
    shell = fragments.coordination_shell(periodic_cell, "Na1", radius=0.5)

    assert len(shell) == 1
    neighbour = shell[0]
    assert neighbour.name == "Cl2"
    assert neighbour.species == "Cl"
    assert neighbour.image == (-1, 0, 0)
    assert neighbour.distance == pytest.approx(0.2)


def test_fragments_expand_atoms_lists_all_atoms_of_ambiguous_species(
        mixed_ti_cell):
    """A species with several atoms must expand to every atom label."""
    assert fragments.expand_atoms(mixed_ti_cell, ["Ti"]) == ["Ti1", "Ti3"]
    assert fragments.resolve_atoms(mixed_ti_cell, ["Ti1", "Ti3"]) == [0, 2]


def test_fragments_resolve_atoms_rejects_ambiguous_species(mixed_ti_cell):
    """A bare species name is only unambiguous when the cell has one atom."""
    assert fragments.resolve_atoms(mixed_ti_cell, ["O"]) == [1]

    with pytest.raises(ValueError, match="ambiguous"):
        fragments.resolve_atoms(mixed_ti_cell, ["Ti"])
