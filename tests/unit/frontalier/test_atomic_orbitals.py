"""Unit tests for atomic-orbital labels and species+l shell selection."""

import pytest

from frontalier.atomic_orbitals import (
    AtomicOrbital,
    matches,
    parse_orbital_spec,
    select_atomic_orbitals,
)


@pytest.fixture
def orbitals():
    """A fake Fe/O dump: Fe d carries native n=4 (the QE labelling quirk)."""
    rows = []
    index = 0
    for m in range(1, 6):
        rows.append(AtomicOrbital(index, 1, "Fe1", 4, 2, m))
        index += 1
    for m in range(1, 4):
        rows.append(AtomicOrbital(index, 2, "O2", 2, 1, m))
        index += 1
    # O 2s is written by QE with its wavefunction index n=1, i.e. "O 1s".
    rows.append(AtomicOrbital(index, 2, "O2", 1, 0, 1))
    return tuple(rows)


def test_atomic_orbitals_preserve_native_qe_labels(orbitals):
    """The QE wavefunction index and chemical shell must stay distinct."""
    first = orbitals[0]
    assert first.species == "Fe"
    assert first.atom_name == "Fe1"
    assert first.native_n == 4
    assert first.native_shell == "Fe 4d"
    assert first.native_name == "Fe1 4dz2"
    assert orbitals[5].native_shell == "O 2p"
    assert orbitals[8].native_shell == "O 1s"


def test_atomic_orbitals_parse_spec_accepts_species_atom_and_shell_forms():
    """Specs can name a species or one atom, with or without a shell."""
    species_spec = parse_orbital_spec("Fe 3d")
    assert (species_spec.species, species_spec.atom_label,
            species_spec.native_n, species_spec.l) == ("Fe", None, 3, 2)

    atom_spec = parse_orbital_spec("Fe1 3d")
    assert (atom_spec.species, atom_spec.atom_label,
            atom_spec.native_n, atom_spec.l) == ("Fe", "Fe1", 3, 2)

    bare_shell = parse_orbital_spec("3d")
    assert (bare_shell.species, bare_shell.atom_label,
            bare_shell.native_n, bare_shell.l) == (None, None, 3, 2)

    bare_atom = parse_orbital_spec("Fe1")
    assert (bare_atom.species, bare_atom.atom_label) == ("Fe", "Fe1")


def test_atomic_orbitals_select_by_species_and_angular_momentum(orbitals):
    """'Fe 3d' must work even though QE calls the d channel Fe 4d."""
    assert select_atomic_orbitals(orbitals, ["Fe 3d"]) == [0, 1, 2, 3, 4]
    assert select_atomic_orbitals(orbitals, ["Fe1 3d"]) == [0, 1, 2, 3, 4]
    assert select_atomic_orbitals(orbitals, ["Fe 4d"]) == [0, 1, 2, 3, 4]
    assert select_atomic_orbitals(orbitals, ["O 2p"]) == [5, 6, 7]
    assert select_atomic_orbitals(orbitals, ["O 1s"]) == [8]
    assert select_atomic_orbitals(orbitals, ["O 2s"]) == [8]


def test_atomic_orbitals_matches_ignores_native_n(orbitals):
    """Matching is species/atom + l; the native n is only a label."""
    spec = parse_orbital_spec("Fe 3d")
    assert matches(orbitals[0], spec)
    assert not matches(orbitals[5], spec)


def test_atomic_orbitals_select_rejects_unknown_shell(orbitals):
    """A selection that matches nothing must fail with available labels."""
    with pytest.raises(ValueError, match="available native shells"):
        select_atomic_orbitals(orbitals, ["Cu 3d"])


def test_atomic_orbitals_disambiguate_repeated_native_atom_labels():
    """QE can write F3 for every F atom; atom index still selects one atom."""
    repeated = (
        AtomicOrbital(0, 3, "F3", 2, 1, 1),
        AtomicOrbital(1, 4, "F3", 2, 1, 1),
    )

    assert [orbital.atom_name for orbital in repeated] == ["F3", "F4"]
    assert [orbital.native_name for orbital in repeated] == [
        "F3 2pz", "F3 2pz"]
    assert select_atomic_orbitals(repeated, ["F4 2p"]) == [1]
