"""Common in-memory state basis shared by sources and frontier results."""

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..atomic_orbitals import AtomicOrbital


@dataclass(frozen=True)
class StateBasis:
    """A k-resolved set of states with energies and complex projectors.

    Fields:
        kfrac: crystal coordinates, shape (nk, 3)
        weights: per-spin k-point weights, sum = 1, shape (nk,)
        energies: band energies in eV, shape (nk, nbnd)
        projectors: P[k, b, s] = <state_s(k) | band_{b k}>,
            shape (nk, nbnd, nstates), complex
        state_labels: one human-readable label per state row
        spin_degeneracy: 2 for a non-magnetic run, 1 for one spin channel
        atomic_orbitals: atomic-orbital metadata for a source; ``None`` for a
            frontier result or a generic state set
    """

    kfrac: np.ndarray
    weights: np.ndarray
    energies: np.ndarray
    projectors: np.ndarray
    state_labels: Tuple[str, ...]
    spin_degeneracy: float
    atomic_orbitals: Optional[Tuple[AtomicOrbital, ...]]

    def __post_init__(self):
        if self.kfrac.ndim != 2 or self.kfrac.shape[1] != 3:
            raise ValueError(f"kfrac must have shape (nk,3), got {self.kfrac.shape}")
        if self.energies.ndim != 2 or self.energies.shape[0] != len(self.kfrac):
            raise ValueError(
                f"energies must have shape ({len(self.kfrac)}, nbnd), got "
                f"{self.energies.shape}"
            )
        if self.projectors.shape[:2] != self.energies.shape:
            raise ValueError(
                f"projectors shape {self.projectors.shape} does not match "
                f"(nk, nbnd) = {self.energies.shape}"
            )
        if self.weights.shape != (len(self.kfrac),):
            raise ValueError(
                f"weights must have shape ({len(self.kfrac)},), got "
                f"{self.weights.shape}"
            )
        if len(self.state_labels) != self.projectors.shape[2]:
            raise ValueError(
                f"{len(self.state_labels)} state labels for "
                f"{self.projectors.shape[2]} projector rows"
            )
        if self.atomic_orbitals is not None and len(self.atomic_orbitals) != self.projectors.shape[2]:
            raise ValueError(
                f"{len(self.atomic_orbitals)} atomic orbitals for "
                f"{self.projectors.shape[2]} projector rows"
            )

    @property
    def nk(self) -> int:
        return self.kfrac.shape[0]

    @property
    def nbnd(self) -> int:
        return self.energies.shape[1]

    @property
    def nstates(self) -> int:
        return self.projectors.shape[2]

    @property
    def norb(self) -> int:
        """Number of projector rows (atomic orbitals for a source)."""
        return self.projectors.shape[2]

    def real_space_hamiltonian(self, R=(0, 0, 0)) -> np.ndarray:
        """H_{mu nu}(R) in eV, built from the band energies and projectors."""
        from .. import real_space
        return real_space.real_space_hamiltonian(self, R=R)

    def real_space_occupation(self, mu: float, kT: float,
                              R=(0, 0, 0)) -> np.ndarray:
        """n_{mu nu}(R) with Fermi-Dirac occupations."""
        from .. import real_space
        return real_space.real_space_occupation(self, mu, kT, R=R)
