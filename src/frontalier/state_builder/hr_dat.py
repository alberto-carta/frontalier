"""Read, write, and verify real-space Hamiltonians in Wannier90 `_hr.dat` form.

The Fourier convention is the one of :mod:`frontalier.real_space`:

    H(R) = sum_k w_k exp(-2 pi i k.R) H(k),
    H(k) = sum_b eps_{kb} P_{kb} P_{kb}^dagger.

The written grid is the expanded, inversion-symmetric Wigner-Seitz-like box
used by the patched ``projwfc.x``: for even mesh dimensions the boundary
classes ``+-N/2`` are both present and their matrix elements are divided by
the boundary degeneracy.  Degeneracies in the file header are therefore all
ones; a plain ``sum_R exp(+2 pi i k.R) H(R)`` reproduces H(k) on the mesh.
"""

from dataclasses import dataclass
from itertools import product
from typing import Any, Tuple

import numpy as np

from .. import projector_io, real_space, timing


@dataclass(frozen=True)
class HRDat:
    """Parsed ``_hr.dat`` contents."""

    nstates: int
    R_vectors: Tuple[Tuple[int, int, int], ...]
    matrices: np.ndarray              # (nrpts, nstates, nstates)
    degeneracies: Tuple[int, ...]


@dataclass(frozen=True)
class HRDatCheck:
    """Result of comparing a constructed H(R) with an on-disk ``_hr.dat``."""

    path: str
    compared: int
    total: int
    max_error: float

    @property
    def passed(self) -> bool:
        return self.max_error < 1e-6


def _load_hr_table(path: str, skiprows: int) -> np.ndarray:
    """Read the seven-column record body (pandas C parser when available)."""
    try:
        import pandas as pd
    except ImportError:
        return np.loadtxt(path, skiprows=skiprows, ndmin=2)
    try:
        frame = pd.read_csv(
            path, sep=r"\s+", skiprows=skiprows, header=None, engine="c",
            dtype=np.float64,
        )
    except ValueError as error:
        raise ValueError(f"{path}: cannot parse _hr.dat table: {error}") from error
    return frame.to_numpy()


def read_hr_dat(path: str) -> HRDat:
    """Read a 7-column Wannier90-style ``_hr.dat`` file."""
    with open(path) as handle:
        handle.readline()                       # comment line
        nstates = int(handle.readline())
        nrpts = int(handle.readline())
        n_header = (nrpts + 14) // 15
        tokens = " ".join(
            handle.readline() for _ in range(n_header)).split()
        degeneracies = tuple(int(value) for value in tokens[:nrpts])
        if len(degeneracies) != nrpts:
            raise ValueError(
                f"{path}: expected {nrpts} degeneracies, found "
                f"{len(degeneracies)}")
    values = _load_hr_table(path, 3 + n_header)
    if values.ndim != 2 or values.shape[1] != 7:
        raise ValueError(
            f"{path}: expected 7 columns per record, found "
            f"{values.shape[1] if values.ndim == 2 else '?'}")
    if len(values) != nrpts * nstates * nstates:
        raise ValueError(
            f"{path}: {len(values)} records, expected nrpts*nstates^2 = "
            f"{nrpts * nstates * nstates}")

    R = values[:, :3].astype(int)
    m = values[:, 3].astype(int) - 1
    n = values[:, 4].astype(int) - 1
    values = values[:, 5] + 1j * values[:, 6]
    if m.min() < 0 or m.max() >= nstates or n.min() < 0 or n.max() >= nstates:
        raise ValueError(f"{path}: orbital index outside 1..{nstates}")

    # Blocks are contiguous in the standard writer order; find their starts
    # and assign all records at once instead of looping over ~10^6 lines.
    starts = np.r_[0, np.flatnonzero(
        np.any(R[1:] != R[:-1], axis=1)) + 1]
    R_vectors = tuple(tuple(int(value) for value in R[start])
                      for start in starts)
    if len(R_vectors) != nrpts:
        raise ValueError(
            f"{path}: header says nrpts={nrpts}, found {len(R_vectors)} R blocks")
    counts = np.diff(np.r_[starts, len(R)])
    if not np.all(counts == nstates * nstates):
        raise ValueError(f"{path}: each R block must have nstates^2 records")
    block_of = np.repeat(np.arange(len(starts)), counts)
    matrices = np.zeros((len(starts), nstates, nstates), dtype=complex)
    matrices[block_of, m, n] = values
    return HRDat(
        nstates=nstates,
        R_vectors=R_vectors,
        matrices=matrices,
        degeneracies=degeneracies,
    )


def _mesh_grid(shape: Tuple[int, int, int]):
    """Class representatives and expanded WS list for a full k mesh.

    Returns ``(representatives, expanded_vectors, degeneracies)``.  Boundary
    vectors in the expanded list carry their true degeneracy so that the writer
    can divide the class matrix before writing it.
    """
    n1, n2, n3 = shape
    representatives = [
        (r1, r2, r3)
        for r1 in range(-(n1 // 2), n1 - (n1 // 2))
        for r2 in range(-(n2 // 2), n2 - (n2 // 2))
        for r3 in range(-(n3 // 2), n3 - (n3 // 2))
    ]

    expanded = []
    degeneracies = []
    for r1, r2, r3 in product(
            range(-(n1 // 2), n1 // 2 + 1),
            range(-(n2 // 2), n2 // 2 + 1),
            range(-(n3 // 2), n3 // 2 + 1)):
        R = (r1, r2, r3)
        expanded.append(R)
        count = 1
        for n, r in ((n1, r1), (n2, r2), (n3, r3)):
            if n % 2 == 0 and abs(r) == n // 2:
                count *= 2
        degeneracies.append(count)
    return representatives, tuple(expanded), tuple(degeneracies)


def _class_representative(R, shape):
    n1, n2, n3 = shape
    r1, r2, r3 = R
    return (
        ((r1 + n1 // 2) % n1) - n1 // 2,
        ((r2 + n2 // 2) % n2) - n2 // 2,
        ((r3 + n3 // 2) % n3) - n3 // 2,
    )


def write_hr_dat(path: str, states: Any,
                 comment: str = "written by frontalier") -> None:
    """Write ``states`` as a Wannier90-style ``_hr.dat`` on the full mesh."""
    shape = projector_io.mesh_shape(states.kfrac, states.weights)
    representatives, expanded, degeneracies = _mesh_grid(shape)

    # H(k) is built once; each R block is then a weighted phase sum.
    weighted_hk = real_space.k_space_operator(
        states, states.weights[:, None] * states.energies)
    phases = np.exp(
        -2j * np.pi * (states.kfrac @ np.asarray(representatives).T))
    class_blocks = np.einsum("kr,kmn->rmn", phases, weighted_hk)
    class_index = {R: position for position, R in enumerate(representatives)}

    with open(path, "w") as handle:
        handle.write(f" {comment}\n")
        handle.write(f"{states.nstates:12d}\n")
        handle.write(f"{len(expanded):12d}\n")
        # The boundary weights are already divided out, so every header
        # degeneracy is 1 (the write_ndegen_applied convention).
        for start in range(0, len(expanded), 15):
            handle.write("".join(f"{1:5d}" for _ in expanded[start:start + 15])
                         + "\n")
        for R, degeneracy in zip(expanded, degeneracies):
            representative = _class_representative(R, shape)
            matrix = class_blocks[class_index[representative]] / degeneracy
            for mu in range(states.nstates):
                for nu in range(states.nstates):
                    value = matrix[mu, nu]
                    handle.write(
                        f"{R[0]:5d}{R[1]:5d}{R[2]:5d}"
                        f"{mu + 1:5d}{nu + 1:5d}"
                        f"{value.real:14.8f}{value.imag:14.8f}\n"
                    )


def check_hr_dat(states: Any, path: str) -> HRDatCheck:
    """Compare constructed H(R) with an on-disk file on interior R vectors."""
    with timing.timed(f"read {path}"):
        reference = read_hr_dat(path)
    if reference.nstates != states.nstates:
        raise ValueError(
            f"{path}: {reference.nstates} states, state basis has "
            f"{states.nstates}"
        )
    shape = projector_io.mesh_shape(states.kfrac, states.weights)
    half = [n // 2 for n in shape]
    index = {R: position for position, R in enumerate(reference.R_vectors)}

    # H(k) is the expensive part; build it once and Fourier-transform it for
    # each vector.  Rebuilding it inside the R loop made the check O(nR) times
    # slower on meshes with hundreds of vectors.
    weighted_hk = real_space.k_space_operator(
        states, states.weights[:, None] * states.energies)
    interior = [(R, position) for R, position in index.items()
                if all(abs(R[axis]) < half[axis] for axis in range(3))]
    compared = len(interior)
    if compared == 0:
        raise ValueError(f"{path}: no interior R vector to compare")
    with timing.timed("Fourier H(k) -> interior H(R)"):
        phases = np.exp(-2j * np.pi * (
            states.kfrac @ np.asarray([R for R, _ in interior]).T))
        rebuilt = np.einsum("kr,kmn->rmn", phases, weighted_hk)
    reference_blocks = np.asarray(
        [reference.matrices[position] for _, position in interior])
    worst = float(np.abs(rebuilt - reference_blocks).max())
    return HRDatCheck(
        path=str(path),
        compared=compared,
        total=len(reference.R_vectors),
        max_error=worst,
    )
