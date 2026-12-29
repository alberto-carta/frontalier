"""Real-space operators built from band energies and projectors.

One Fourier transform does all the work:

    A_{mu nu}(R) = sum_k w_k exp(-2 pi i k.R)
                       sum_b  c_{k b}  P_{mu,k b}  P^*_{nu,k b}

where ``c`` is a per-band coefficient:

    c = energies              -> real-space Hamiltonian H(R)   (eV)
    c = Fermi-Dirac weights   -> real-space occupation n(R)

The sign is fixed so that ``A(R=0)`` is the plain k-sum; the inverse relation
is ``A(k) = sum_R exp(+2 pi i k.R) A(R)``.  ``transform`` applies a k-dependent
change of basis at the projector level, without rotating a real-space matrix.
"""

from typing import Any, Optional, Sequence, Tuple

import numpy as np


def fermi_dirac(energies: np.ndarray, mu: float, kT: float) -> np.ndarray:
    """Fermi-Dirac occupations; ``kT <= 0`` gives a step at ``mu``."""
    if kT <= 0.0:
        return np.where(energies < mu, 1.0, 0.0)
    x = np.clip((energies - mu) / kT, -700.0, 700.0)
    return 1.0 / (1.0 + np.exp(x))


def _projectors(states: Any,
                orbital_indices: Optional[Sequence[int]] = None,
                transform: Optional[np.ndarray] = None) -> np.ndarray:
    """Projector rows for a subset/transform, shape (nk, nbnd, norb)."""
    projectors = states.projectors
    if orbital_indices is not None:
        projectors = projectors[:, :, list(orbital_indices)]
    if transform is not None:
        if transform.shape[:2] != (states.nk, projectors.shape[2]):
            raise ValueError(
                f"transform has shape {transform.shape}, expected "
                f"(nk, {projectors.shape[2]}, n_new)"
            )
        # Batched matmul uses BLAS; the old three-index einsum did not and
        # dominated the LaTiO3 H(R) check.
        projectors = np.matmul(projectors, transform)
    return projectors


def k_space_operator(states: Any, coefficient: np.ndarray = None,
                     orbital_indices: Optional[Sequence[int]] = None,
                     transform: Optional[np.ndarray] = None) -> np.ndarray:
    """A(k) = sum_b coefficient[k,b] P[k,b] P[k,b]^dagger, shape (nk,norb,norb).

    This is the expensive band contraction in one place.  A batched matmul is
    much faster than an explicit sum over bands for large orbital counts
    (LaTiO3: 168 orbitals, 200 bands, 245 k-points).
    """
    projectors = _projectors(states, orbital_indices, transform)
    if coefficient is None:
        coefficient = np.ones(states.energies.shape)
    if coefficient.shape != states.energies.shape:
        raise ValueError(
            f"coefficient has shape {coefficient.shape}, expected "
            f"{states.energies.shape} = (nk, nbnd)"
        )
    left = (projectors * coefficient[:, :, None]).transpose(0, 2, 1)
    return np.matmul(left, projectors.conj())


def to_real_space(states: Any, coefficient: np.ndarray,
                  R: Tuple[int, int, int] = (0, 0, 0),
                  orbital_indices: Optional[Sequence[int]] = None,
                  transform: Optional[np.ndarray] = None,
                  chunk: int = 32) -> np.ndarray:
    """A_{mu nu}(R) for a per-band coefficient array ``coefficient``.

    ``states`` is a state basis with ``kfrac``, ``weights``, ``energies`` and
    ``projectors``.  ``orbital_indices`` selects 0-based projector rows;
    ``transform`` has shape ``(nk, n_columns, n_new)`` and replaces the
    surviving projector columns by linear combinations.  The k sum is done in
    chunks with BLAS matmuls to keep memory bounded for large orbital spaces.
    """
    if coefficient.shape != states.energies.shape:
        raise ValueError(
            f"coefficient has shape {coefficient.shape}, expected "
            f"{states.energies.shape} = (nk, nbnd)"
        )
    projectors = _projectors(states, orbital_indices, transform)

    phase = np.exp(-2j * np.pi * (states.kfrac @ np.asarray(R, dtype=float)))
    weighted = (states.weights * phase)[:, None] * coefficient
    result = np.zeros(
        (projectors.shape[2], projectors.shape[2]), dtype=complex)
    for start in range(0, states.nk, chunk):
        stop = start + chunk
        block = projectors[start:stop]
        left = (block * weighted[start:stop, :, None]).transpose(0, 2, 1)
        result += np.matmul(left, block.conj()).sum(axis=0)
    return result


def real_space_hamiltonian(states: Any,
                           R: Tuple[int, int, int] = (0, 0, 0),
                           orbital_indices: Optional[Sequence[int]] = None,
                           transform: Optional[np.ndarray] = None) -> np.ndarray:
    """H_{mu nu}(R) in eV from the band energies and projectors."""
    return to_real_space(
        states, states.energies, R=R,
        orbital_indices=orbital_indices, transform=transform,
    )


def real_space_occupation(states: Any, mu: float, kT: float,
                          R: Tuple[int, int, int] = (0, 0, 0),
                          orbital_indices: Optional[Sequence[int]] = None,
                          transform: Optional[np.ndarray] = None) -> np.ndarray:
    """n_{mu nu}(R) with Fermi-Dirac occupations."""
    occupations = fermi_dirac(states.energies, mu, kT)
    return to_real_space(
        states, occupations, R=R,
        orbital_indices=orbital_indices, transform=transform,
    )
