"""
Spectra as data.

Nothing here touches a figure: every function returns a `pandas.DataFrame` and
the driver decides what to draw.  The energy column is always `E - E_F`, so a
frame can go straight into `ax.plot(frame["energy"], frame[column])`.

The three frames a frontier analysis usually needs:

    dos_frame       total and per-shell DOS
    frontier_frame  one DOS curve per frontier state, plus their sum
    orbital_mixing  how much of each frontier state sits on each atomic orbital
    band_frame      how much of each band sits on each frontier orbital

`orbital_mixing` is the one that answers "what is this state made of": it is
the Loewdin rotation matrix read as a table, so the weights of one state add up
to one.
"""

from typing import Sequence

import numpy as np
import pandas as pd

from . import orbitals, spectral


def energy_grid(mu: float, below: float = 8.0, above: float = 4.0,
                step: float = 0.02) -> np.ndarray:
    """Absolute energy grid around the Fermi level."""
    return spectral.energy_grid(mu, below=below, above=above, step=step)


def _frame(grid: np.ndarray, mu: float) -> pd.DataFrame:
    return pd.DataFrame({"energy": np.asarray(grid) - mu})


def from_curves(grid: np.ndarray, mu: float, curves, total=None) -> \
        pd.DataFrame:
    """A frame out of curves already evaluated on `grid` (absolute eV).

    curves: {label: array} -- the shape does not matter, only that every array
    has one entry per grid point.  This is the escape hatch for a spectrum the
    builders below do not cover.
    """
    frame = _frame(grid, mu)
    if total is not None:
        frame["total"] = total
    for label, curve in dict(curves).items():
        frame[label] = curve
    return frame


def orbital_label(orbital) -> str:
    """'Nb1 dxy': atom, shell letter and real spherical harmonic.

    The principal number is left out on purpose: `projwfc.x` writes the index
    of the wavefunction inside the pseudopotential there (a PAW may call its d
    channel n=5), so printing it would label a Nb 4d as 3d.
    """
    letter = orbitals.SHELL_LETTERS[orbital.l]
    return f"{orbital.atom_name} {letter}{orbitals.lm_name(orbital.l, orbital.m)}"


def dos_frame(dump, mu, sigma=0.08, groups: Sequence = (), total: bool = True,
              below: float = 8.0, above: float = 4.0, step: float = 0.02):
    """Total DOS and one column per orbital group.

    groups: [(label, rows), ...], rows being 0-based rows of the projector
    array (see `orbitals.select`).
    """
    grid = energy_grid(mu, below, above, step)
    frame = _frame(grid, mu)
    if total:
        frame["total"] = spectral.dos(dump, grid, sigma)
    for label, rows in groups:
        frame[label] = spectral.projected_dos(dump, grid, sigma, list(rows))
    return frame


def shell_frame(dump, mu, sigma=0.08, selection: Sequence[str] = (),
                **kwargs):
    """`dos_frame` with the groups built from specs such as "Ni 3d"."""
    groups = [(spec, orbitals.select(dump.orbitals, [spec]))
              for spec in selection]
    return dos_frame(dump, mu, sigma, groups, **kwargs)


def frontier_frame(frontier, dump, mu, sigma=0.08, label="",
                   sum_origins: bool = False,
                   below: float = 8.0, above: float = 4.0, step: float = 0.02):
    """DOS of every frontier state after the Loewdin rotation.

    One column per state, `<label>AB<n> <origin>`: the AB index is the rank of
    the state inside its own centre (AB1 is the lowest of the `count` kept),
    the origin is the fragment it came from.  With `sum_origins=True` the
    centres are added up and the columns are `<label>AB<n>`.

    Summing is a plotting decision, so it is offered here and not baked into
    the data: for equivalent centres the two differ only by a factor, but a
    cell with inequivalent ones wants the per-origin curves first.

        frame = frames.frontier_frame(frontier, dump, mu)      # "AB1 Nb5", ..
        ax.plot(frame["energy"], frame["AB1 Nb5"])            # one centre
        ax.plot(frame["energy"], frame[["AB1 Nb5", "AB1 Nb6"]].sum(axis=1))

    The `frontier` column is the sum over every state, i.e. the frontier DOS of
    the cell.
    """
    grid = energy_grid(mu, below, above, step)
    spectra = spectral.state_dos(dump, grid, sigma, frontier.columns)
    count = frontier.count

    curves = {}
    for column in range(frontier.size):
        origin = frontier.origins[column // count]
        number = column % count + 1
        name = f"{label}AB{number}" if sum_origins else \
            f"{label}AB{number} {origin}"
        curves[name] = curves.get(name, 0.0) + spectra[column]

    frame = _frame(grid, mu)
    for name, curve in curves.items():
        frame[name] = curve
    frame["frontier"] = spectra.sum(axis=0)
    return frame


def orbital_mixing(frontier, dump, threshold: float = 1e-4):
    """Weight of every atomic orbital in every frontier state, long form.

    weight = <|U_{mu n}|^2>_k.  The columns are orthonormal at every k, so for
    one state `weight` adds up to 1 over mu: this is the mixing table of the
    frontier orbitals, with ligands included.

    Columns: origin, state, level, atom, orbital, species, l, weight.
    """
    mixing = np.einsum("k,kms->ms", dump.weights,
                       np.abs(frontier.columns) ** 2)
    rows = []
    for column in range(frontier.size):
        origin = frontier.origins[column // frontier.count]
        state = column % frontier.count + 1
        for index, weight in enumerate(mixing[:, column]):
            if weight < threshold:
                continue
            orbital = dump.orbitals[index]
            rows.append({"origin": origin, "state": state,
                         "level": float(frontier.levels[column]),
                         "atom": orbital.atom_name,
                         "orbital": orbital_label(orbital),
                         "species": orbital.species, "l": orbital.l,
                         "weight": float(weight)})
    return pd.DataFrame(rows)


def band_frame(dump, frontier, mu, kT=0.025):
    """Frontier weight of every atomic orbital in every band, wide form.

    |P_{b mu}|^2 * sum_s |U_{mu s}|^2, k-averaged: the part of band b carried
    by the frontier orbitals, resolved per orbital.  The `frontier` column is
    their sum, i.e. the projection of the frontier subspace on that band.  The
    k-averaged occupation at `mu` is included so the frame can be filtered on
    it or drawn as a filled marker.
    """
    orbital_sum = np.einsum("k,kms->km", dump.weights,
                            np.abs(frontier.columns) ** 2)
    weight = np.einsum("km,kbm->bm", orbital_sum, np.abs(dump.proj) ** 2)

    frame = pd.DataFrame({
        "band": np.arange(1, dump.nbnd + 1),
        "energy": np.einsum("k,kb->b", dump.weights, dump.energies) - mu,
        "occupation": np.einsum(
            "k,kb->b", dump.weights,
            1.0 / (1.0 + np.exp((dump.energies - mu) / kT))),
        "frontier": weight.sum(axis=1),
    })
    for index in range(dump.norb):
        if weight[:, index].max() < 1e-6:
            continue
        frame[orbital_label(dump.orbitals[index])] = weight[:, index]
    return frame


def cohp_frame(dump, mu, sigma=0.08, pairs: Sequence = (),
               below: float = 8.0, above: float = 4.0, step: float = 0.02):
    """COHP for each (rows, cols) pair, plus its running integral.

    pairs: [(label, rows, cols), ...] with 0-based projector rows.
    Columns: energy, then "<label>" and "<label> | icohp" for every pair.
    """
    grid = energy_grid(mu, below, above, step)
    frame = _frame(grid, mu)
    for label, rows, cols in pairs:
        curve = spectral.cohp(dump, grid, sigma, rows, cols)
        frame[label] = curve
        frame[f"{label} | icohp"] = -spectral.running_integral(grid, curve)
    return frame
