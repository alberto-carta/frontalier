"""Reading a state basis from a QE dump or a Wannier90 run.

``StateSource`` is the input side of the state builder.  It reads the source
files, normalises k-point weights to one per spin channel, builds H(R) from
the eigenvalues and projectors, and optionally verifies that H(R) against an
on-disk ``<seed>_hr.dat``.  The ``_hr.dat`` file is never used as input.
"""

import warnings
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .. import projector_io, timing, wannier90_io
from ..atomic_orbitals import AtomicOrbital, NATIVE_LABEL_NOTE
from . import hr_dat
from .base import StateBasis


class ReadMode(str, Enum):
    """Where the source states come from."""

    QE = "qe"
    WANNIER90 = "wannier90"


@dataclass(frozen=True)
class StateSource(StateBasis):
    """A state basis read from a calculation, with provenance."""

    source_seed: str
    read_mode: ReadMode

    @classmethod
    def from_seed(cls, source_seed: str, read_mode: "ReadMode | str" = ReadMode.QE,
                  spin_degeneracy: float = 2.0,
                  atomic_orbitals: Optional[Sequence[AtomicOrbital]] = None,
                  warn_native_labels: bool = True) -> "StateSource":
        """Read ``<source_seed>`` in the requested format.

        For ``read_mode='qe'`` the files are ``.kpt/.eig/.amn``.  For
        ``read_mode='wannier90'`` the files are ``.eig``, ``.win`` and
        ``_u.mat``; explicit ``atomic_orbitals`` labels are required because
        Wannier function labels are not stored in the files.

        The file is only read here.  ``StateSource.check_hr_dat`` evaluates the
        optional H(R) comparison explicitly.
        """
        mode = ReadMode(read_mode)
        seed = str(source_seed)
        if mode is ReadMode.QE:
            return _from_qe(seed, spin_degeneracy, warn_native_labels)
        if mode is ReadMode.WANNIER90:
            return _from_wannier90(
                seed, spin_degeneracy, atomic_orbitals)
        raise ValueError(f"unsupported read mode {read_mode!r}")

    def check_hr_dat(self, path: Optional[str] = None) -> hr_dat.HRDatCheck:
        """Compare constructed H(R) with ``<source_seed>_hr.dat``."""
        target = path if path is not None else f"{self.source_seed}_hr.dat"
        check = hr_dat.check_hr_dat(self, target)
        if not check.passed:
            warnings.warn(
                f"H(R) from (eigenvalues, projectors) differs from {target}: "
                f"max |dH| = {check.max_error:.2e} eV over "
                f"{check.compared} interior R vectors",
                UserWarning,
                stacklevel=2,
            )
        return check


def _normalise_weights(raw_weights: np.ndarray,
                       spin_degeneracy: float) -> np.ndarray:
    total = float(raw_weights.sum())
    if not np.isclose(total, spin_degeneracy, rtol=1e-6):
        raise ValueError(
            f"sum_k w_k = {total:.6f}, expected spin degeneracy "
            f"{spin_degeneracy}"
        )
    return raw_weights / spin_degeneracy


def _from_qe(seed: str, spin_degeneracy: float,
             warn_native_labels: bool) -> StateSource:
    with timing.stage(f"reading state source ({seed}.kpt/.eig/.amn)"):
        with timing.timed(f"read {Path(seed).name}.kpt"):
            kfrac, raw_weights = projector_io.read_kpoints(f"{seed}.kpt")
        with timing.timed(f"read {Path(seed).name}.eig"):
            energies = projector_io.read_eigenvalues(f"{seed}.eig")
        with timing.timed(f"read {Path(seed).name}.amn"):
            projectors, labels, atomic = projector_io.read_amn(f"{seed}.amn")

    if not (len(kfrac) == energies.shape[0] == projectors.shape[0]):
        raise ValueError(
            f"{seed}: k-points disagree between .kpt/.eig/.amn "
            f"({len(kfrac)}/{energies.shape[0]}/{projectors.shape[0]})"
        )
    if energies.shape[1] != projectors.shape[1]:
        raise ValueError(
            f"{seed}: bands disagree between .eig/.amn "
            f"({energies.shape[1]} vs {projectors.shape[1]})"
        )
    if atomic is not None and warn_native_labels:
        warnings.warn(NATIVE_LABEL_NOTE, UserWarning, stacklevel=3)

    source = StateSource(
        kfrac=kfrac,
        weights=_normalise_weights(raw_weights, spin_degeneracy),
        energies=energies,
        projectors=projectors,
        state_labels=labels,
        spin_degeneracy=float(spin_degeneracy),
        atomic_orbitals=atomic,
        source_seed=seed,
        read_mode=ReadMode.QE,
    )
    return source


def _from_wannier90(seed: str, spin_degeneracy: float,
                    atomic_orbitals: Optional[Sequence[AtomicOrbital]]) -> StateSource:
    if atomic_orbitals is None:
        raise ValueError(
            "Wannier90 sources need explicit atomic_orbitals labels; "
            "pass e.g. make_wannier_orbitals([(1, 'Ni1', 3, 2, 5), ...])"
        )
    if Path(f"{seed}_u_dis.mat").exists():
        raise ValueError(
            f"{seed}: found _u_dis.mat; disentangled Wannier runs are not "
            "supported as a state source (the smooth rotation does not "
            "determine the band amplitudes). Use a square run."
        )

    with timing.stage(f"reading state source ({seed}.eig/.win/_u.mat)"):
        with timing.timed(f"read {Path(seed).name}.eig"):
            energies = wannier90_io.read_wannier_eigenvalues(f"{seed}.eig")
        with timing.timed(f"read {Path(seed).name}_u.mat"):
            _, rotation = wannier90_io.read_rotation_matrix(f"{seed}_u.mat")
        with timing.timed(f"read {Path(seed).name}.win"):
            kfrac, raw_weights = wannier90_io.read_kpoint_weights(f"{seed}.win")
    if rotation.shape[1] != rotation.shape[2]:
        raise ValueError(
            f"{seed}_u.mat: rotation shape {rotation.shape[1:]} is not "
            "square; only square Wannier runs are supported"
        )
    projectors = np.conj(np.transpose(rotation, (0, 2, 1)))
    if not (len(kfrac) == energies.shape[0] == projectors.shape[0]):
        raise ValueError(
            f"{seed}: k-points disagree between .win/.eig/_u.mat "
            f"({len(kfrac)}/{energies.shape[0]}/{projectors.shape[0]})"
        )
    if energies.shape[1] != projectors.shape[2]:
        raise ValueError(
            f"{seed}: bands disagree between .eig/_u.mat "
            f"({energies.shape[1]} vs {projectors.shape[2]})"
        )

    orbitals = tuple(atomic_orbitals)
    if len(orbitals) != projectors.shape[2]:
        raise ValueError(
            f"{seed}: {len(orbitals)} explicit orbital labels for "
            f"{projectors.shape[2]} Wannier functions"
        )
    source = StateSource(
        kfrac=kfrac,
        # A .win k-point list carries equal weights normalised to 1; these are
        # per-spin weights, matching the Wannier90 convention.
        weights=raw_weights / raw_weights.sum(),
        energies=energies,
        projectors=projectors,
        state_labels=tuple(orbital.native_name for orbital in orbitals),
        spin_degeneracy=float(spin_degeneracy),
        atomic_orbitals=orbitals,
        source_seed=seed,
        read_mode=ReadMode.WANNIER90,
    )
    return source
