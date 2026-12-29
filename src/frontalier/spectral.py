"""DOS, projected DOS, COHP, and chemical potential from state projectors.

All spectra are weighted sums of Gaussians centred on band energies, so the
only inputs are ``energies`` and ``projectors`` of a state basis.  Weights are
normalised per spin channel; every curve is multiplied by ``spin_degeneracy``,
so integrating a DOS gives electrons per cell.

COHP between orbital sets A and B is

    COHP_b(k) = 2 Re sum_{mu in A, nu in B} P^*_{mu b} H_{mu nu}(k) P_{nu b}

with ``H_{mu nu}(k) = sum_{b'} eps_{b'k} P_{mu b'} P^*_{nu b'}``.  Substituting
the band-space expression avoids building H(R); negative COHP means bonding.
"""

import numpy as np

from . import real_space, timing


def energy_grid(mu: float, below: float = 10.0, above: float = 8.0,
                step: float = 0.01) -> np.ndarray:
    """Energy axis around the Fermi level."""
    return np.arange(mu - below, mu + above + step, step)


def _broaden_many(grid, energies, coefficients, sigma):
    """Gaussian-broaden several curves at once.

    ``coefficients`` has shape (nk, nbnd, n_curves) and the result has shape
    (n_curves, len(grid)).  Computing the Gaussian once per band and applying
    it to every curve is much cheaper than looping over curves and rebuilding
    the same exponentials.
    """
    coefficients = np.asarray(coefficients)
    if coefficients.ndim == 2:
        coefficients = coefficients[:, :, None]
    result = np.zeros((len(grid), coefficients.shape[2]))
    norm = 1.0 / (sigma * np.sqrt(2.0 * np.pi))
    inside = ((energies.min(axis=0) < grid[-1] + 4 * sigma)
              & (energies.max(axis=0) > grid[0] - 4 * sigma))
    for band in np.flatnonzero(inside):
        offset = (grid[:, None] - energies[:, band][None, :]) / sigma
        result += np.exp(-0.5 * offset ** 2) @ coefficients[:, band, :]
    return result.T * norm


def _broaden(grid, energies, coefficients, sigma):
    """Gaussian-broaden one curve; wrapper around :func:`_broaden_many`."""
    return _broaden_many(grid, energies, coefficients[:, :, None], sigma)[0]


def dos(states, grid: np.ndarray, sigma: float) -> np.ndarray:
    """Total DOS, states per eV per cell (both spins)."""
    per_band = np.ones((states.nk, states.nbnd))
    coefficients = states.weights[:, None] * states.spin_degeneracy * per_band
    return _broaden(grid, states.energies, coefficients, sigma)


def projected_dos(states, grid: np.ndarray, sigma: float,
                  orbital_indices) -> np.ndarray:
    """DOS resolved on the given 0-based projector rows."""
    weight = np.sum(
        np.abs(states.projectors[:, :, list(orbital_indices)]) ** 2, axis=2)
    coefficients = states.weights[:, None] * states.spin_degeneracy * weight
    return _broaden(grid, states.energies, coefficients, sigma)


def dos_and_projected_groups(states, grid: np.ndarray, sigma: float,
                             rows_per_group):
    """Total DOS and group PDOS curves in one broadening pass."""
    groups = [list(rows) for rows in rows_per_group]
    weights = np.empty((states.nk, states.nbnd, len(groups) + 1))
    weights[:, :, 0] = states.weights[:, None] * states.spin_degeneracy
    for number, rows in enumerate(groups, 1):
        weight = (np.abs(states.projectors[:, :, rows]) ** 2).sum(axis=2)
        weights[:, :, number] = (
            states.weights[:, None] * states.spin_degeneracy * weight)
    curves = _broaden_many(grid, states.energies, weights, sigma)
    return curves[0], curves[1:]


def band_weights(states, columns: np.ndarray) -> np.ndarray:
    """|(P U)_{s b}|^2 for every selected state s and band b.

    ``columns`` has shape (nk, norb, n_states).  The contraction is
    ``sum_mu P_{b mu} U_{mu s}``; ``sum_b eps_b |amplitude|^2`` then reproduces
    the state energy, unlike the transposed conjugation.
    """
    # Batched matmul: (nk,nbnd,norb) @ (nk,norb,nstates) -> (nk,nbnd,nstates).
    amplitude = np.matmul(states.projectors, columns)
    return np.abs(amplitude.transpose(0, 2, 1)) ** 2


def state_dos(states, grid: np.ndarray, sigma: float,
              columns: np.ndarray) -> np.ndarray:
    """DOS of each state column, shape (n_states, len(grid))."""
    weight = band_weights(states, columns)
    coefficients = (
        states.weights[:, None, None] * states.spin_degeneracy
        * np.transpose(weight, (0, 2, 1)))
    return _broaden_many(grid, states.energies, coefficients, sigma)


def orthonormalize_columns(columns: np.ndarray) -> np.ndarray:
    """Loewdin-orthonormalise columns at every k, zeroing null directions.

    A pseudo-inverse is used here (not :func:`fragment_model.lowdin_per_k`)
    because a band window can carry fewer independent bands than model states.
    """
    gram = np.einsum("kma,kmb->kab", columns.conj(), columns)
    values, vectors = np.linalg.eigh(gram)
    keep = values > 1e-6 * np.maximum(values.max(axis=1, keepdims=True), 1.0)
    inverse = np.where(keep, 1.0 / np.sqrt(np.where(keep, values, 1.0)), 0.0)
    rotation = np.einsum("kab,kb,kcb->kac", vectors, inverse, vectors.conj())
    return np.einsum("kmn,knp->kmp", columns, rotation)


def group_dos(states, grid: np.ndarray, sigma: float,
              columns: np.ndarray, states_indices) -> np.ndarray:
    """DOS summed over the selected state indices of ``columns``."""
    spectra = state_dos(states, grid, sigma, columns)
    return spectra[list(states_indices)].sum(axis=0)


def cohp_per_band(states, rows, columns) -> np.ndarray:
    """COHP per (k, band) between two orbital sets, shape (nk, nbnd)."""
    first = states.projectors[:, :, list(rows)]
    second = states.projectors[:, :, list(columns)]
    left = np.einsum("kbx,kcx->kbc", first.conj(), first)
    right = np.einsum("kbx,kcx->kbc", second.conj(), second)
    return 2.0 * np.einsum(
        "kbc,kc,kcb->kb", left, states.energies, right).real


def cohp_curves(states, grid: np.ndarray, sigma: float, rows, columns,
                weight_arrays=()) -> np.ndarray:
    """Broaden the total COHP and any weighted shares in one pass.

    Returns an array of shape ``(1 + len(weight_arrays), len(grid))``; row 0
    is the total COHP, the other rows multiply the same band-space COHP by
    each per-(k, band) weight before broadening.
    """
    per_band = cohp_per_band(states, rows, columns)
    base = states.weights[:, None] * states.spin_degeneracy * per_band
    columns_coeff = [base]
    for weight in weight_arrays:
        columns_coeff.append(base * np.asarray(weight))
    coefficients = np.stack(columns_coeff, axis=2)
    return _broaden_many(grid, states.energies, coefficients, sigma)


def cohp(states, grid: np.ndarray, sigma: float,
         rows, columns, weight: np.ndarray = None) -> np.ndarray:
    """COHP between orbital rows ``rows`` and ``columns`` (0-based)."""
    weights = () if weight is None else (weight,)
    return cohp_curves(states, grid, sigma, rows, columns, weights)[-1 if weight is not None else 0]


def character_split(states, columns: np.ndarray, state_indices, rows,
                    threshold: float = 0.5) -> float:
    """Fraction of the states' weight that sits in ``rows``-dominated bands."""
    character = (np.abs(states.projectors[:, :, list(rows)]) ** 2).sum(axis=2)
    per_band = np.einsum("k,kb->b", states.weights, character)
    weight = np.einsum(
        "k,ksb->sb", states.weights, band_weights(states, columns))
    share = weight[list(state_indices)].sum(axis=0)
    return float(share[per_band > threshold].sum() / share.sum())


def running_integral(grid: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Cumulative integral of a spectrum on a uniform grid."""
    return np.concatenate([
        [0.0],
        np.cumsum(0.5 * (curve[1:] + curve[:-1]) * np.diff(grid)),
    ])


def integrate(grid: np.ndarray, curve: np.ndarray,
              energy: float = None) -> float:
    """Integral of a spectrum up to the absolute energy ``energy``."""
    stop = len(grid) if energy is None else np.searchsorted(grid, energy) + 1
    if stop < 2:
        return 0.0
    return float(np.trapz(curve[:stop], grid[:stop]))


def at_energy(grid: np.ndarray, curve: np.ndarray, energy: float) -> float:
    """Value of a spectrum at the absolute energy ``energy``."""
    return float(np.interp(energy, grid, curve))


def filled_states(states, mu: float, kT: float) -> float:
    """Electrons per spin channel below ``mu`` at temperature ``kT``."""
    occupations = real_space.fermi_dirac(states.energies, mu, kT)
    return float(np.sum(states.weights[:, None] * occupations))


def chemical_potential(states, electrons: float, kT: float,
                       verbose: bool = True, xtol: float = 1e-8) -> float:
    """The ``mu`` at which the bands hold ``electrons`` per spin channel."""
    low = float(states.energies.min()) - 1.0
    high = float(states.energies.max()) + 1.0
    calls = [0]

    def excess(mu):
        calls[0] += 1
        value = filled_states(states, mu, kT) - electrons
        if verbose:
            print(f"    [{calls[0]:2d}] mu = {mu:10.5f} eV   N = "
                  f"{value + electrons:10.5f}   ({value:+.3e})", flush=True)
        return value

    try:
        from scipy.optimize import brentq
        with timing.stage(f"chemical potential   ({electrons:g} electrons per "
                          f"spin, kT = {kT} eV)"):
            root = float(brentq(excess, low, high, xtol=xtol, maxiter=200))
    except ImportError:
        timing.banner("chemical potential   (bisection, scipy missing)")
        for _ in range(200):
            middle = 0.5 * (low + high)
            if excess(middle) < 0.0:
                low = middle
            else:
                high = middle
        root = 0.5 * (low + high)
    if verbose:
        print(f"    chemical potential {root:.6f} eV after {calls[0]} "
              f"evaluations   (bracket {low:.4f} .. {high:.4f})", flush=True)
    return root
