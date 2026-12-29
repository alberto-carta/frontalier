"""Integration tests for fragments.coordination_shell and fragment_model."""

import numpy as np

from frontalier import fragments


def test_fragments_expand_atoms_to_reference_origins(material):
    """A species name such as 'Ti' expands to every atom in the cell."""
    reference = material.reference
    origins = fragments.expand_atoms(
        material.structure, material.settings.FRAGMENT_ORIGINS)

    assert origins == list(reference.origin_labels)
    assert list(material.origins) == origins
    assert len(material.fragments) == len(origins)


def test_fragments_octahedra_have_reference_ligands_and_bonds(material):
    """Each extracted fragment is six ligands at the expected distances."""
    reference = material.reference

    for fragment in material.fragments:
        assert len(fragment.neighbours) == 6
        assert fragments.composition(fragment.neighbours) == {
            reference.ligand: 6}
        assert np.allclose(
            sorted(neighbour.distance for neighbour in fragment.neighbours),
            reference.bond_lengths,
            atol=1e-3,
        )


def test_fragment_model_basis_uses_origin_and_ligand_cells(material):
    """The fragment basis is 5 origin d states plus 3 p states per ligand."""
    for fragment in material.fragments:
        assert fragment.size == 5 + 6 * 3

        origin_site = fragments.resolve_atoms(
            material.structure, [fragment.origin])[0] + 1
        origin_states = fragment.basis_states[:5]
        ligand_states = fragment.basis_states[5:]

        # The origin orbitals live in cell 0; ligand orbitals carry the cell
        # image R in which the neighbour was found.
        assert all(state.image == (0, 0, 0) for state in origin_states)
        assert all(state.orbital.atom == origin_site for state in origin_states)
        assert all(state.orbital.l == 2 for state in origin_states)

        for neighbour in fragment.neighbours:
            attached = [
                state for state in ligand_states
                if state.orbital.atom == neighbour.site
                and state.image == neighbour.image
            ]
            assert len(attached) == 3
            assert all(state.orbital.l == 1 for state in attached)
