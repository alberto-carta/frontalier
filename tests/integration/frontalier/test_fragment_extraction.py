"""Integration tests for fragments.coordination_shell and fragment_states."""

import numpy as np

from frontalier import fragments


def test_fragments_expand_atoms_to_reference_origins(material):
    """A species name such as 'Ti' expands to every atom in the cell."""
    references = material.reference
    origins = fragments.expand_atoms(
        material.cell, material.settings.FRAGMENT_ORIGINS)

    assert origins == list(references.origin_labels)
    assert list(material.origins) == origins
    assert len(material.models) == len(origins)


def test_fragments_octahedra_have_reference_ligands_and_bonds(material):
    """Each extracted fragment is six ligands at the expected distances."""
    reference = material.reference

    for model in material.models:
        assert len(model.shell) == 6
        assert fragments.composition(model.shell) == {reference.ligand: 6}
        assert np.allclose(
            sorted(neighbour.distance for neighbour in model.shell),
            reference.bond_lengths,
            atol=1e-3,
        )


def test_local_model_fragment_states_use_origin_and_ligand_cells(material):
    """The fragment basis is 5 origin d states plus 3 p states per ligand."""
    for model in material.models:
        assert model.size == 5 + 6 * 3

        origin_site = fragments.resolve_atoms(
            material.cell, [model.origin])[0] + 1
        origin_states = model.states[:5]
        ligand_states = model.states[5:]

        # The origin orbitals live in cell 0; ligand orbitals carry the cell
        # image R in which the neighbour was found.
        assert all(state.image == (0, 0, 0) for state in origin_states)
        assert all(state.orbital.atom == origin_site for state in origin_states)
        assert all(state.orbital.l == 2 for state in origin_states)

        for neighbour in model.shell:
            attached = [
                state for state in ligand_states
                if state.orbital.atom == neighbour.site
                and state.image == neighbour.image
            ]
            assert len(attached) == 3
            assert all(state.orbital.l == 1 for state in attached)
