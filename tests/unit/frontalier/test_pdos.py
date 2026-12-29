"""Unit tests for pdos.PdosGroup defaults and COHP-pair resolution."""

import numpy as np

from frontalier.atomic_orbitals import AtomicOrbital
from frontalier.pdos import (
    PdosGroup,
    default_pdos_groups,
    resolve_cohp_pairs,
    resolve_pdos_groups,
)
from frontalier.state_builder import StateBasis


def _source():
    orbitals = (
        AtomicOrbital(0, 1, "Fe1", 4, 2, 1),
        AtomicOrbital(1, 1, "Fe1", 4, 2, 2),
        AtomicOrbital(2, 2, "O2", 2, 1, 1),
        AtomicOrbital(3, 2, "O2", 2, 1, 2),
        AtomicOrbital(4, 2, "O2", 2, 1, 3),
    )
    kfrac = np.array([[0.0, 0.0, 0.0]])
    energies = np.zeros((1, 2))
    projectors = np.zeros((1, 2, 5), dtype=complex)
    return StateBasis(
        kfrac=kfrac,
        weights=np.array([1.0]),
        energies=energies,
        projectors=projectors,
        state_labels=tuple(orbital.native_name for orbital in orbitals),
        spin_degeneracy=1.0,
        atomic_orbitals=orbitals,
    )


def test_pdos_default_groups_use_common_valence_shells():
    """Fe and O fall back to 3d and 2p when no PDOS groups are given."""
    groups = default_pdos_groups(_source())

    assert [group.label for group in groups] == ["Fe 3d", "O 2p"]
    assert [group.selections for group in groups] == [("Fe 3d",), ("O 2p",)]


def test_pdos_resolve_groups_accepts_specs_and_group_objects():
    """Simple shell specs and explicit PdosGroup objects both work."""
    source = _source()
    groups = resolve_pdos_groups(source, [
        "Fe 3d",
        PdosGroup(label="ligand p", selections=("O 2p",)),
    ])

    assert [group.label for group in groups] == ["Fe 3d", "ligand p"]
    assert groups[0].rows == (0, 1)
    assert groups[1].rows == (2, 3, 4)
    assert groups[1].selections == ("O 2p",)


def test_pdos_resolve_groups_honours_atom_labels():
    """An atom-labelled spec selects one atom, not every atom of the species."""
    source = _source()
    groups = resolve_pdos_groups(source, ["Fe1 3d", "O2 2p"])

    assert groups[0].rows == (0, 1)
    assert groups[1].rows == (2, 3, 4)


def test_pdos_resolve_cohp_pairs_is_explicit():
    """COHP pairs resolve both sides and carry a readable pair label."""
    pairs = resolve_cohp_pairs(_source(), [("Fe 3d", "O 2p")])

    assert len(pairs) == 1
    pair = pairs[0]
    assert pair.label == "Fe 3d - O 2p"
    assert pair.left_rows == (0, 1)
    assert pair.right_rows == (2, 3, 4)
    assert resolve_cohp_pairs(_source(), None) == ()
