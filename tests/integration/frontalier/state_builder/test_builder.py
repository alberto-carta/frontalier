"""Integration tests for StateBuilder stages, selection and result writing."""

import json

import numpy as np
import pytest

from frontalier.state_builder import StateBuilder, StateSource
from frontalier.state_selector import ByCharacter, Chain, DirectIndex


def _builder_for(nio, result_seed=None):
    builder = StateBuilder(
        source_seed=nio.builder.source_seed,
        geometry=nio.structure,
        fragment_origins=nio.settings.FRAGMENT_ORIGINS,
        fragment_radius=nio.settings.FRAGMENT_RADIUS,
        fragment_orbitals=nio.settings.FRAGMENT_ORBITALS,
        result_seed=result_seed,
    )
    builder.source = nio.source
    builder.detect_fragments()
    builder.build_fragment_hamiltonians()
    builder.diagonalize_fragments()
    return builder


def test_state_builder_allows_variable_counts_per_origin_and_custom_names(nio):
    """A custom selector may choose different numbers of states per origin."""
    def custom_selection(fragment, candidates):
        count = 3 if fragment.origin == "Ni1" else 5
        return list(candidates[-count:])

    builder = _builder_for(nio)
    selected = builder.select_states(custom_selection)
    columns = builder.lowdin(builder.reembed(selected))
    result = builder.make_result(columns, selected, state_names=[
        "Ni1 top1", "Ni1 top2", "Ni1 top3",
        "Ni2 frontier1", "Ni2 frontier2",
        "Ni2 frontier3", "Ni2 frontier4", "Ni2 frontier5",
    ])

    assert selected == ((20, 21, 22), (18, 19, 20, 21, 22))
    assert result.nstates == 8
    assert result.state_labels == (
        "Ni1 top1", "Ni1 top2", "Ni1 top3",
        "Ni2 frontier1", "Ni2 frontier2",
        "Ni2 frontier3", "Ni2 frontier4", "Ni2 frontier5",
    )


def test_state_builder_composes_by_character_and_direct_index(nio):
    """The documented filter-then-index composition works on a real fragment."""
    selector = Chain(
        ByCharacter(("Ni 3d",), min_weight=0.4),
        DirectIndex((-5, -4, -3, -2, -1)),
    )
    builder = _builder_for(nio)
    selected = builder.select_states(selector)
    columns = builder.lowdin(builder.reembed(selected))
    result = builder.make_result(columns, selected)

    assert selected == ((18, 19, 20, 21, 22), (18, 19, 20, 21, 22))
    assert result.state_labels[0] == "Ni1 Frontier1"
    assert result.state_labels[-1] == "Ni2 Frontier5"


def test_state_builder_result_writes_metadata_and_reloads(material, tmp_path):
    """The result files must round-trip through StateSource and match H(R)."""
    settings = material.settings
    builder = StateBuilder(
        source_seed=material.builder.source_seed,
        geometry=material.structure,
        fragment_origins=settings.FRAGMENT_ORIGINS,
        fragment_radius=settings.FRAGMENT_RADIUS,
        fragment_orbitals=settings.FRAGMENT_ORBITALS,
        result_seed=str(tmp_path / "frontier"),
    )
    builder.source = material.source
    builder.detect_fragments()
    builder.build_fragment_hamiltonians()
    builder.diagonalize_fragments()
    selected = builder.select_states(material.builder.selection_method)
    raw_columns = builder.reembed(selected)
    columns = builder.lowdin(raw_columns)
    window = getattr(settings, "WINDOW", None)
    if window is not None:
        columns = builder.lowdin_window(builder.project_bands(columns, window))
    result = builder.make_result(columns, selected)
    paths = result.write()

    for kind in ("kpt", "eig", "amn", "hr_dat", "metadata"):
        assert paths[kind].exists(), f"missing {kind}"
    metadata = json.loads(paths["metadata"].read_text())
    assert metadata["result_seed"] == str(tmp_path / "frontier")
    assert metadata["fragment_origins"] == list(material.origins)
    assert metadata["fragment_orbitals"] == list(settings.FRAGMENT_ORBITALS)
    assert metadata["state_labels"] == list(result.state_labels)
    assert metadata["band_filter"] == (
        list(window) if window is not None else None)
    assert metadata["selection"]["method"] in ("direct_index", "chain")

    with pytest.raises(FileExistsError, match="already exist"):
        result.write()

    reloaded = StateSource.from_seed(
        str(tmp_path / "frontier"),
        read_mode="qe",
        spin_degeneracy=settings.SPIN_DEGENERACY,
        warn_native_labels=False,
    )
    assert reloaded.state_labels == result.state_labels
    assert reloaded.atomic_orbitals is None
    check = reloaded.check_hr_dat()
    assert check is not None and check.passed
    assert np.allclose(
        reloaded.real_space_hamiltonian(),
        result.real_space_hamiltonian(),
        atol=1e-6,
    )
