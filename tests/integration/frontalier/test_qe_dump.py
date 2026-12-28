"""Integration tests for qe_dump loading and projector completeness."""

import numpy as np

from frontalier import orbitals, qe_dump


def test_qe_dump_projectors_are_complete_for_model_shells(material):
    """The dump must span the metal d and ligand p shells used by the model."""
    dump = material.dump

    assert dump.nbnd >= dump.norb
    completeness = np.einsum(
        "k,kbo->o", dump.weights, np.abs(dump.proj) ** 2)

    # Deep semicore projectors such as La 5p can be less complete in a finite
    # nscf (LaTiO3: ~0.82); the shells entering the fragment must be complete.
    selected = orbitals.select(
        dump.orbitals, material.settings.FRAGMENT_ORBITALS)
    assert completeness[selected].min() > 0.95
    assert np.median(completeness) > 0.95


def test_qe_dump_uses_a_full_grid_with_normalised_weights(material):
    """The k-points must form a full product grid with weights summing to 1."""
    dump = material.dump

    mesh = qe_dump.mesh_shape(dump)
    assert np.prod(mesh) == dump.nk
    assert np.isclose(dump.weights.sum(), 1.0, atol=1e-8)
