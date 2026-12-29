"""Integration tests for structure.read_structure and the .amn atom order."""


def test_structure_atom_order_matches_dump(material):
    """The structure rows and the .amn atom indices must describe the same atoms."""
    species_by_atom = {}
    for orbital in material.source.atomic_orbitals:
        species_by_atom.setdefault(orbital.atom, orbital.species)

    structure_species = [str(site.specie) for site in material.structure]
    dump_species = [
        species_by_atom[index] for index in sorted(species_by_atom)]

    assert structure_species == dump_species
