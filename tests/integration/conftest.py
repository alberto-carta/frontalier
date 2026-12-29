"""Fixtures shared by the integration tests.

Each material is built through the explicit ``StateBuilder`` stages, using the
same order as the material driver:

read source -> detect fragments -> Hamiltonian -> diagonalise -> select ->
re-embed -> Loewdin -> optional band window -> result.

Set ``FRONTALIER_DATA`` if the material folders are not in the default location.
"""

import os
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pytest
from pymatgen.core import Structure

from frontalier import spectral
from frontalier.state_builder import StateBuilder, StateResult, StateSource
from frontalier.state_selector import DirectIndex

DATA = Path(os.environ.get(
    "FRONTALIER_DATA", Path(__file__).resolve().parents[3]))


@dataclass(frozen=True)
class Reference:
    """Expected values of one material, per fragment where applicable."""

    origin_labels: Tuple[str, ...]
    ligand: str
    bond_lengths: Tuple[float, ...]
    frontier_levels: Tuple[float, ...]
    hloc_diagonal: Tuple[float, ...]
    electrons: float
    overlap_min: Optional[float] = None
    overlap_max: Optional[float] = None
    window_electrons: Optional[float] = None
    window_hloc_diagonal: Optional[Tuple[float, ...]] = None


CASES = {
    "KCuF3": Reference(
        origin_labels=("Cu",),
        ligand="F",
        bond_lengths=(2.033352,) * 6,
        frontier_levels=(4.6900, 4.6900, 4.6900, 5.2959, 5.2959),
        hloc_diagonal=(4.6703, 4.6703, 4.6703, 5.1740, 5.1740),
        electrons=4.4311,
    ),
    "NiO": Reference(
        origin_labels=("Ni1", "Ni2"),
        ligand="O",
        bond_lengths=(2.089400,) * 6,
        frontier_levels=(13.5952, 13.5952, 13.5953, 14.5454, 14.5457),
        hloc_diagonal=(13.5417, 13.5418, 13.5418, 14.3742, 14.3744),
        electrons=7.8576,
        overlap_min=0.9022,
        overlap_max=1.0978,
    ),
    "LaTiO3": Reference(
        origin_labels=("Ti5", "Ti6", "Ti7", "Ti8"),
        ligand="O",
        bond_lengths=(2.0192, 2.0192, 2.0276, 2.0276, 2.0313, 2.0313),
        frontier_levels=(15.8785, 15.8839, 15.8991, 17.7725, 17.8106),
        hloc_diagonal=(15.8507, 15.8547, 15.8739, 17.6086, 17.6417),
        electrons=1.9232,
        overlap_min=0.8842,
        overlap_max=1.1158,
        window_electrons=1.7463,
        window_hloc_diagonal=(15.7523, 15.7670, 15.7898, 17.7333, 17.7322),
    ),
}


@dataclass(frozen=True)
class Material:
    """One loaded reference calculation and its built frontier model."""

    name: str
    settings: object
    reference: Reference
    builder: StateBuilder
    source: StateSource
    structure: Structure
    origins: Tuple[str, ...]
    fragments: tuple
    selected: Tuple[Tuple[int, ...], ...]
    raw_columns: np.ndarray
    lowdin_columns: np.ndarray
    columns: np.ndarray
    overlap: np.ndarray
    result: StateResult
    mu: float


_CACHE = {}


def _read_driver_settings(driver_path):
    """Execute only the settings block of a driver script.

    The material scripts are deliberately top-level pipelines, so importing
    one would run the calculation.  Their settings are separated from the
    pipeline by the explicit ``RUN THE PIPELINE`` marker; execute that prefix
    to read the same physical choices the script uses.
    """
    text = driver_path.read_text()
    marker = "#  RUN THE PIPELINE"
    if marker not in text:
        raise ValueError(f"{driver_path}: missing {marker!r} marker")
    settings_source = text.split(marker, 1)[0]
    module = types.ModuleType(f"settings_{driver_path.parent.name}")
    module.__file__ = str(driver_path)
    exec(compile(settings_source, str(driver_path), "exec"), module.__dict__)
    return module


def _build_material(name):
    """Load the driver settings and build the model stage by stage."""
    directory = DATA / name
    driver_path = directory / "run_nloc.py"
    if not driver_path.exists():
        pytest.skip(f"{driver_path} not found -- set FRONTALIER_DATA")

    settings = _read_driver_settings(driver_path)

    window = getattr(settings, "WINDOW", None)
    builder = StateBuilder(
        source_seed=str(directory / settings.PREFIX[2:]),
        geometry=str(directory / settings.PW_INPUT[2:]),
        fragment_origins=settings.FRAGMENT_ORIGINS,
        fragment_radius=settings.FRAGMENT_RADIUS,
        fragment_orbitals=settings.FRAGMENT_ORBITALS,
        result_seed=str(directory / f"{Path(settings.PREFIX).name}_frontier"),
    )
    source = builder.read_source(
        spin_degeneracy=settings.SPIN_DEGENERACY,
        warn_native_labels=False,
    )
    mu = settings.FERMI_LEVEL
    if mu is None:
        mu = spectral.chemical_potential(
            source,
            settings.N_ELECTRONS / settings.SPIN_DEGENERACY,
            settings.KT,
            verbose=False,
        )

    fragments = builder.detect_fragments()
    fragments = builder.build_fragment_hamiltonians()
    fragments = builder.diagonalize_fragments()
    selected = builder.select_states(
        DirectIndex((-5, -4, -3, -2, -1)))
    raw_columns = builder.reembed(selected)
    lowdin_columns = builder.lowdin(raw_columns)
    columns = lowdin_columns
    if window is not None:
        columns = builder.project_bands(columns, window)
        columns = builder.lowdin_window(columns)
    result = builder.make_result(columns, selected)

    return Material(
        name=name,
        settings=settings,
        reference=CASES[name],
        builder=builder,
        source=source,
        structure=builder.structure,
        origins=builder.fragment_origins,
        fragments=fragments,
        selected=selected,
        raw_columns=raw_columns,
        lowdin_columns=lowdin_columns,
        columns=columns,
        overlap=builder.overlap,
        result=result,
        mu=mu,
    )


def load_material(name):
    """Return the cached Material for ``name``, loading it on first use."""
    if name not in _CACHE:
        _CACHE[name] = _build_material(name)
    return _CACHE[name]


@pytest.fixture(scope="session", params=list(CASES))
def material(request):
    """One Material per reference calculation, built once per session."""
    return load_material(request.param)


@pytest.fixture(scope="session")
def lto():
    """LaTiO3, the material with the optional band filter enabled."""
    return load_material("LaTiO3")


@pytest.fixture(scope="session")
def nio():
    """NiO, used for the explicit PDOS/COHP group test."""
    return load_material("NiO")
