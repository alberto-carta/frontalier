"""Readers for Wannier90 files used as a state source or comparison.

The state builder uses the ``.eig``, ``.win`` and ``_u.mat`` files of a square
run.  Wannier function labels are supplied by the user: a Wannier function's
``d``/``p`` character comes from the projection list, not from the file
header, so it cannot be inferred reliably from the data alone.

For disambiguation, the rotation convention is

    U[k, n, b] = <w_n | psi_b>,        P[k, b, n] = conj(U[k, n, b]).

``_u_dis.mat`` is not sufficient to reconstruct band amplitudes for a
disentangled run; callers that need a source from such a run must supply the
missing rotation explicitly.  The state builder rejects non-square rotations
with a clear error.
"""

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from pymatgen.core import Lattice, Structure

from .atomic_orbitals import AtomicOrbital
from .projector_io import read_kpoints


def make_wannier_orbitals(
        shells: Sequence[Tuple[int, str, int, int, int]]) -> Tuple[AtomicOrbital, ...]:
    """Expand user-given Wannier shells into one orbital per Wannier function.

    Each shell is ``(atom, atom_label, native_n, l, count)``, e.g.
    ``(1, "Ni1", 3, 2, 5)`` for the five Ni1 d functions.  The order is the
    order of the Wannier functions in ``_u.mat``.
    """
    orbitals: List[AtomicOrbital] = []
    for atom, atom_label, native_n, l, count in shells:
        for m in range(1, count + 1):
            orbitals.append(AtomicOrbital(
                index=len(orbitals),
                atom=int(atom),
                atom_label=str(atom_label),
                native_n=int(native_n),
                l=int(l),
                m=int(m),
            ))
    return tuple(orbitals)


def read_wannier_eigenvalues(path: str) -> np.ndarray:
    """Wannier90 ``.eig`` (``band k energy``) -> (nk, nbnd) in eV."""
    data = np.loadtxt(path)
    nk = int(data[:, 1].max())
    nbnd = int(data[:, 0].max())
    energies = np.zeros((nk, nbnd))
    energies[data[:, 1].astype(int) - 1, data[:, 0].astype(int) - 1] = data[:, 2]
    return energies


def read_wannier_amn(path: str) -> np.ndarray:
    """Wannier90 ``.amn`` -> A[k, band, projector], shape (nk, nbnd, nproj)."""
    with open(path) as handle:
        next(handle)                                   # creation stamp
        num_bands, nk, nproj = [int(value) for value in next(handle).split()]
        data = np.loadtxt(handle)
    amplitude = np.zeros((nk, num_bands, nproj), dtype=complex)
    amplitude[data[:, 2].astype(int) - 1,
              data[:, 0].astype(int) - 1,
              data[:, 1].astype(int) - 1] = data[:, 3] + 1j * data[:, 4]
    return amplitude


def read_projection_centres(path: str):
    """(fractional centres, l, mr) of the projection list in ``.nnkp``."""
    lines = open(path).read().splitlines()
    start = next(index for index, line in enumerate(lines)
                 if line.strip().lower().startswith("begin projections"))
    count = int(lines[start + 1].split()[0])
    centres, angular, magnetic = [], [], []
    for index in range(count):
        parts = lines[start + 2 + 2 * index].split()
        centres.append([float(value) for value in parts[:3]])
        angular.append(int(parts[3]))
        magnetic.append(int(parts[4]))
    return np.array(centres), np.array(angular), np.array(magnetic)


def read_win_kpoints(path: str) -> np.ndarray:
    """K-points of a ``begin kpoints ... end kpoints`` block, shape (nk, 3)."""
    lines = open(path).read().splitlines()
    start = next(index for index, line in enumerate(lines)
                 if line.strip().lower().startswith("begin kpoints"))
    points = []
    for line in lines[start + 1:]:
        if line.strip().lower().startswith("end"):
            break
        if line.split():
            points.append([float(value) for value in line.split()[:3]])
    return np.array(points)


def read_win_structure(path: str) -> Structure:
    """The cell of a Wannier90 run, read from its ``.win`` file."""
    lines = open(path).read().splitlines()
    stripped = [line.strip() for line in lines]

    def block(name: str):
        start = next(index for index, line in enumerate(stripped)
                     if line.lower().startswith(f"begin {name}"))
        rows, index = [], start + 1
        while not stripped[index].lower().startswith("end"):
            if stripped[index]:
                rows.append(stripped[index])
            index += 1
        return rows

    cell = block("unit_cell_cart")
    scale = 1.0
    if cell[0] and cell[0][0].isalpha():
        unit = cell[0].lower()
        if unit.startswith("bohr"):
            scale = 0.529177210903
        elif not unit.startswith("ang"):
            raise ValueError(
                f"{path}: unit '{cell[0]}' in unit_cell_cart is not supported "
                f"(Ang or Bohr)"
            )
        cell = cell[1:]
    vectors = np.array([[float(x) for x in row.split()[:3]] for row in cell])

    species, positions = [], []
    for row in block("atoms_frac"):
        parts = row.split()
        species.append(parts[0])
        positions.append([float(x) for x in parts[1:4]])
    return Structure(Lattice(vectors * scale), species, positions)


def read_spreads(path: str):
    """Final WF centres and spreads from a Wannier90 ``.wout``."""
    centres, spreads, labels = [], [], []
    for line in open(path):
        if "WF centre and spread" not in line:
            continue
        labels.append(int(line.split("WF centre and spread")[1].split()[0]))
        numbers = line.split("(")[-1].split(")")[0].replace(",", " ").split()
        centres.append([float(value) for value in numbers])
        spreads.append(float(line.split(")")[-1].split()[0]))

    if not centres:
        raise ValueError(f"no 'WF centre and spread' lines in {path}")
    last = labels[-1]
    centres, spreads = centres[-last:], spreads[-last:]
    if labels[-last:] != list(range(1, last + 1)):
        raise ValueError(f"the last block in {path} is incomplete")
    return np.asarray(centres), np.asarray(spreads)


def read_rotation_matrix(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Read ``_u.mat`` / ``_u_dis.mat`` -> (kpoints, rotations).

    Rotations have shape ``(nk, rows, cols)``; a square run has rows == cols.
    """
    header = open(path).read().splitlines()
    rows, cols = (int(value) for value in header[1].split()[1:3])
    lines = [line for line in header[2:] if line.strip()]

    kpoints, rotations, current, index = [], [], None, 0
    for line in lines:
        parts = line.split()
        if len(parts) == 3:
            if current is not None:
                rotations.append(current)
            current = np.zeros((rows, cols), dtype=complex)
            index = 0
            kpoints.append([float(x) for x in parts])
        else:
            current[index // cols, index % cols] = (
                float(parts[0]) + 1j * float(parts[1]))
            index += 1
    rotations.append(current)
    return np.asarray(kpoints), np.asarray(rotations)


def read_kpoint_weights(path: str,
                        total_weight: Optional[float] = None):
    """K-points and weights from a ``.win`` or a QE ``.kpt`` file.

    A ``.win`` has no weights; equal weights summing to ``total_weight`` are
    returned (1.0 for Wannier90, whose k-sampling is normalised per spin).
    """
    if path.endswith(".win"):
        points = read_win_kpoints(path)
        total = 1.0 if total_weight is None else float(total_weight)
        return points, np.full(len(points), total / len(points))
    return read_kpoints(path)
