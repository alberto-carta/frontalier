"""Integration tests for projector_io reading and projector completeness."""

import numpy as np

from frontalier import atomic_orbitals, projector_io


def test_projector_io_projectors_are_complete_for_model_shells(material):
    """The source must span the metal d and ligand p shells used by the model."""
    source = material.source

    assert source.nbnd >= source.nstates
    completeness = np.einsum(
        "k,kbo->o", source.weights, np.abs(source.projectors) ** 2)

    # Deep semicore projectors such as La 5p can be less complete in a finite
    # nscf (LaTiO3: ~0.82); the shells entering the fragment must be complete.
    selected = atomic_orbitals.select_atomic_orbitals(
        source.atomic_orbitals, material.settings.FRAGMENT_ORBITALS)
    assert completeness[selected].min() > 0.95
    assert np.median(completeness) > 0.95


def test_projector_io_uses_a_full_grid_with_normalised_weights(material):
    """The k-points must form a full product grid with weights summing to 1."""
    source = material.source

    mesh = projector_io.mesh_shape(source.kfrac, source.weights)
    assert np.prod(mesh) == source.nk
    assert np.isclose(source.weights.sum(), 1.0, atol=1e-8)
