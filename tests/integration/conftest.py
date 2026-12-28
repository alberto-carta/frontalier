"""Fixtures shared by the integration tests.

The materials are loaded from the driver settings next to each calculation
(``run_nloc.py``) and cached for the whole test session.  If the data is not
available, the tests depending on a missing material are skipped.
"""

import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import pytest
from pymatgen.core import Structure

from frontalier import fragments, local_model, qe_dump, spectral, structure
from frontalier.qe_dump import PwDump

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


#  The reference numbers the construction is expected to reproduce.  The
#  drivers in the material folders remain the source of the physical settings
#  (Fermi level, radius, selection, window).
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
    """One loaded reference calculation and its constructed model."""

    name: str
    settings: object
    reference: Reference
    dump: PwDump
    cell: Structure
    origins: Tuple[str, ...]
    models: Tuple[local_model.Fragment, ...]
    frontier: local_model.Frontier
    window: Optional[local_model.Frontier]


_CACHE = {}


def _build_material(name):
    """Load the driver settings and build the model for one material."""
    directory = DATA / name
    driver_path = directory / "run_nloc.py"
    if not driver_path.exists():
        pytest.skip(f"{driver_path} not found -- set FRONTALIER_DATA")

    spec = importlib.util.spec_from_file_location(f"driver_{name}", driver_path)
    settings = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(settings)

    dump = qe_dump.load(
        str(directory / settings.PREFIX[2:]),
        spin_degeneracy=settings.SPIN_DEGENERACY,
    )
    cell = structure.read_structure(str(directory / settings.PW_INPUT[2:]))
    origins = tuple(fragments.expand_atoms(cell, settings.FRAGMENT_ORIGINS))

    models = tuple(
        local_model.fragment(
            cell, dump, origin,
            settings.FRAGMENT_RADIUS, settings.FRAGMENT_ORBITALS,
        )
        for origin in origins
    )

    mu = settings.FERMI_LEVEL
    if mu is None:
        mu = spectral.chemical_potential(
            dump,
            settings.N_ELECTRONS / settings.SPIN_DEGENERACY,
            settings.KT,
            verbose=False,
        )

    frontier = local_model.frontier(
        cell, dump, origins,
        settings.FRAGMENT_RADIUS, settings.FRAGMENT_ORBITALS,
        settings.FRONTIER_COUNT, mu, settings.KT,
        models=models, verbose=False,
    )

    window = None
    if getattr(settings, "PROJECT_WITH_WINDOW", False):
        window = local_model.window_frontier(
            frontier, dump,
            settings.WINDOW[0], settings.WINDOW[1],
            mu, settings.KT,
        )

    return Material(
        name=name,
        settings=settings,
        reference=CASES[name],
        dump=dump,
        cell=cell,
        origins=origins,
        models=models,
        frontier=frontier,
        window=window,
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
