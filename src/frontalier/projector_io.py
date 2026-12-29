"""Read and write the plain-text state/projector dump files.

The patched ``projwfc.x`` writes three files for a source calculation:

    <seed>.kpt   ik  kx ky kz  kxf kyf kzf  wk
    <seed>.eig   ik  ibnd  energy[eV]
    <seed>.amn   ik  ibnd  iorb  Re P  Im P

and ``frontalier`` uses the same layout for a frontier result, with frontier
state labels in the ``.amn`` comment header instead of atomic-orbital labels.
The low-level readers below accept either header; the state-builder attaches
the higher-level provenance.

Units and conventions:
* k-points in crystal (fractional) coordinates; weights in the file are QE's
  raw weights (sum = spin degeneracy, typically 2 for a non-magnetic run).
* energies in eV.
* projectors ``P[ik, ibnd, iorb] = <phi_iorb | psi_{ik, ibnd}>``, complex.
"""

import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .atomic_orbitals import AtomicOrbital, read_atomic_orbitals

_STATE_HEADER = re.compile(r"#\s*(\d+)\s*:\s*state\s+(.+?)\s*$")


def _loadtxt(path: str, ncol: int) -> np.ndarray:
    """``np.loadtxt`` with a message naming the file when parsing fails."""
    data = np.loadtxt(path, comments="#", ndmin=2)
    if data.size == 0:
        raise ValueError(f"{path}: file is empty")
    if data.shape[1] != ncol:
        raise ValueError(f"{path}: expected {ncol} columns, found {data.shape[1]}")
    return data


def _load_amn_table(path: str) -> np.ndarray:
    """Read the five-column .amn body.

    ``np.loadtxt`` is pure-Python for text and needs ~60 s for the 8M-row
    LaTiO3 dump.  pandas' C parser reads the same file in ~20 s, so use it
    when available and keep loadtxt as the fallback.
    """
    try:
        import pandas as pd
    except ImportError:
        return _loadtxt(path, 5)
    try:
        frame = pd.read_csv(
            path, sep=r"\s+", comment="#", header=None, engine="c",
            dtype=np.float64,
        )
    except ValueError as error:
        raise ValueError(f"{path}: cannot parse .amn table: {error}") from error
    if frame.shape[1] != 5:
        raise ValueError(
            f"{path}: expected 5 columns, found {frame.shape[1]}")
    return frame.to_numpy()


def grid_shape(kfrac: np.ndarray, weights: Optional[np.ndarray] = None) -> tuple:
    """(n1, n2, n3) of a full product k mesh, inferred from the k-points.

    Weights, when given, must all be equal: a symmetry-reduced set can have a
    product-like unique count while still not being a full mesh.
    """
    counts = tuple(len(np.unique(np.round(kfrac[:, axis], 10)))
                   for axis in range(3))
    if int(np.prod(counts)) != len(kfrac):
        raise ValueError(
            f"the {len(kfrac)} k-points are not a {counts[0]}x{counts[1]}x"
            f"{counts[2]} grid -- a symmetry-reduced set cannot be dual to a "
            f"box of cells, use the full mesh"
        )
    if weights is not None and not np.allclose(weights, weights[0]):
        raise ValueError(
            f"the {len(kfrac)} k-points do not carry equal weights "
            f"({weights.min():.6f} .. {weights.max():.6f}): the set is "
            f"symmetry-reduced, so its dual is not a box of cells"
        )
    return counts


def mesh_shape(kfrac: np.ndarray, weights: Optional[np.ndarray] = None) -> tuple:
    """Alias of :func:`grid_shape` used by the state builders."""
    return grid_shape(kfrac, weights)


def read_kpoints(path: str) -> Tuple[np.ndarray, np.ndarray]:
    """-> (kfrac (nk,3), raw weights (nk,))."""
    data = _loadtxt(path, 8)
    return data[:, 4:7], data[:, 7]


def write_kpoints(path: str, kfrac: np.ndarray, raw_weights: np.ndarray,
                  comment: str = "k-points and weights") -> None:
    """Write the 8-column ``.kpt`` file; ``raw_weights`` include spin degeneracy."""
    if kfrac.shape != raw_weights.shape + (3,):
        raise ValueError(
            f"kfrac must have shape (nk,3) matching raw_weights; got "
            f"{kfrac.shape} and {raw_weights.shape}"
        )
    with open(path, "w") as handle:
        handle.write(f"# {comment}\n")
        handle.write("# kx,ky,kz: cartesian, units of 2*pi/alat (QE xk)\n")
        handle.write("# kx_f,ky_f,kz_f: crystal (fractional) coordinates\n")
        handle.write(
            f"# nkstot ={len(kfrac):8d}  nbnd ={0:8d}  natomwfc ={0:8d}\n")
        handle.write(
            "#      ik            kx            ky            kz"
            "          kx_f          ky_f          kz_f            wk\n")
        for index, (kpoint, weight) in enumerate(zip(kfrac, raw_weights), 1):
            # Cartesian components are not needed by frontalier; write zeroes
            # in their columns so the format stays identical to projwfc.x.
            handle.write(
                f"{index:8d}{0.0:14.10f}{0.0:14.10f}{0.0:14.10f}"
                f"{kpoint[0]:14.10f}{kpoint[1]:14.10f}{kpoint[2]:14.10f}"
                f"{weight:14.10f}\n"
            )


def read_eigenvalues(path: str) -> np.ndarray:
    """-> energies (nk, nbnd) in eV."""
    data = _loadtxt(path, 3)
    nk = int(data[:, 0].max())
    nbnd = int(data[:, 1].max())
    if len(data) != nk * nbnd:
        raise ValueError(f"{path}: {len(data)} rows, expected nk*nbnd = {nk * nbnd}")
    energies = np.zeros((nk, nbnd))
    energies[data[:, 0].astype(int) - 1, data[:, 1].astype(int) - 1] = data[:, 2]
    return energies


def write_eigenvalues(path: str, energies: np.ndarray,
                      comment: str = "Kohn-Sham eigenvalues, in eV") -> None:
    """Write the 3-column ``.eig`` file (eV)."""
    with open(path, "w") as handle:
        handle.write(f"# {comment}\n")
        handle.write("#      ik    ibnd            et(eV)\n")
        for ik, row in enumerate(energies, 1):
            for ibnd, energy in enumerate(row, 1):
                handle.write(f"{ik:8d}{ibnd:8d}{energy:20.12e}\n")


def read_state_labels(path: str) -> List[str]:
    """Frontier state labels from ``# i : state <label>`` comment lines."""
    labels = {}
    with open(path) as handle:
        for line in handle:
            if not line.lstrip().startswith("#"):
                break       # only the leading comment header carries labels
            match = _STATE_HEADER.match(line.strip())
            if match:
                labels[int(match.group(1))] = match.group(2)
    if not labels:
        raise ValueError(f"{path}: no frontier state labels found")
    ordered = [labels[i] for i in sorted(labels)]
    if [i for i in sorted(labels)] != list(range(1, len(labels) + 1)):
        raise ValueError(f"{path}: state labels are not contiguous from 1")
    return ordered


def read_amn(path: str) -> Tuple[np.ndarray, Tuple[str, ...],
                                 Optional[Tuple[AtomicOrbital, ...]]]:
    """Read a ``.amn`` file into (projectors, state labels, atomic orbitals).

    For a QE atomic dump the row labels come from the atomic header and are
    native QE labels; for a frontier result they come from ``state`` header
    lines and atomic orbitals are absent.
    """
    atomic = None
    try:
        atomic = tuple(read_atomic_orbitals(path))
    except ValueError:
        pass

    if atomic is not None:
        labels = tuple(orbital.native_name for orbital in atomic)
    else:
        labels = tuple(read_state_labels(path))

    data = _load_amn_table(path)
    nk = int(data[:, 0].max())
    nbnd = int(data[:, 1].max())
    norb = int(data[:, 2].max())
    if len(data) != nk * nbnd * norb:
        raise ValueError(
            f"{path}: {len(data)} rows, expected nk*nbnd*norb = "
            f"{nk * nbnd * norb}"
        )
    if atomic is not None and len(atomic) != norb:
        raise ValueError(f"{path}: {len(atomic)} atomic headers for {norb} rows")
    if len(labels) != norb:
        raise ValueError(f"{path}: {len(labels)} state labels for {norb} rows")

    projectors = np.zeros((nk, nbnd, norb), dtype=complex)
    projectors[data[:, 0].astype(int) - 1,
               data[:, 1].astype(int) - 1,
               data[:, 2].astype(int) - 1] = data[:, 3] + 1j * data[:, 4]
    return projectors, labels, atomic


def write_amn(path: str, projectors: np.ndarray,
              state_labels: Optional[Sequence[str]] = None,
              atomic_orbitals: Optional[Sequence[AtomicOrbital]] = None,
              comment: str = "") -> None:
    """Write a ``.amn`` file in either the atomic or frontier-state layout."""
    nk, nbnd, norb = projectors.shape
    with open(path, "w") as handle:
        if comment:
            for line in comment.splitlines():
                handle.write(f"# {line}\n")
        if atomic_orbitals is not None:
            if len(atomic_orbitals) != norb:
                raise ValueError("atomic_orbitals length must equal norb")
            handle.write("# complex ortho-atomic projectors\n")
            handle.write("#   P_{mu n}(k) = < phi_mu^{ortho} | psi_{n k} >\n")
            handle.write("# orbital ordering (index : atom(sym) n l m):\n")
            for orbital in atomic_orbitals:
                handle.write(
                    f"#   {orbital.index + 1:6d} : atom {orbital.atom:4d} "
                    f"({orbital.atom_label:>3s}) n={orbital.native_n:2d} "
                    f"l={orbital.l:1d} m={orbital.m:1d}\n"
                )
            handle.write("#      ik    ibnd    iorb              Re              Im\n")
        else:
            if state_labels is None or len(state_labels) != norb:
                raise ValueError("state_labels must supply one label per row")
            handle.write("# frontier states written by frontalier\n")
            handle.write("# state ordering (index : label):\n")
            for index, label in enumerate(state_labels, 1):
                handle.write(f"#   {index:6d} : state {label}\n")
            handle.write("#      ik    ibnd  istate              Re              Im\n")

        # One vectorised np.savetxt call; a Python triple loop over a large
        # frontier dump is unnecessarily slow (LaTiO3: ~10^6 rows).
        ik, ibnd, iorb = np.meshgrid(
            np.arange(1, nk + 1), np.arange(1, nbnd + 1),
            np.arange(1, norb + 1), indexing="ij")
        table = np.column_stack([
            ik.ravel(), ibnd.ravel(), iorb.ravel(),
            projectors.real.ravel(), projectors.imag.ravel(),
        ])
        np.savetxt(
            handle, table,
            fmt="%8d%8d%8d%20.12e%20.12e",
        )
