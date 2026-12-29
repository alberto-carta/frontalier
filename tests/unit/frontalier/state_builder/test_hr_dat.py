"""Unit tests for state_builder.hr_dat writing, reading and checking."""

import itertools

import numpy as np

from frontalier.state_builder import (
    StateBasis,
    check_hr_dat,
    read_hr_dat,
    write_hr_dat,
)


def _synthetic_basis():
    """A small 4x4x4 full-mesh state basis with k-dependent diagonal H(k)."""
    mesh = 4
    kfrac = np.array(
        list(itertools.product(range(mesh), repeat=3)), dtype=float) / mesh
    nk = len(kfrac)
    weights = np.full(nk, 1.0 / nk)
    energies = np.column_stack([
        1.0 + 0.5 * np.cos(2.0 * np.pi * kfrac[:, 0]),
        2.0 + 0.3 * np.sin(2.0 * np.pi * kfrac[:, 1]),
    ])
    projectors = np.zeros((nk, 2, 2), dtype=complex)
    projectors[:, 0, 0] = 1.0
    projectors[:, 1, 1] = 1.0
    return StateBasis(
        kfrac=kfrac,
        weights=weights,
        energies=energies,
        projectors=projectors,
        state_labels=("state1", "state2"),
        spin_degeneracy=1.0,
        atomic_orbitals=None,
    )


def test_hr_dat_writes_and_reads_expanded_ws_grid(tmp_path):
    """The writer and reader use the expanded, inversion-symmetric R grid."""
    states = _synthetic_basis()
    path = tmp_path / "test_hr.dat"

    write_hr_dat(str(path), states)
    table = read_hr_dat(str(path))

    assert table.nstates == states.nstates
    assert len(table.R_vectors) == 5 ** 3       # 4x4x4 mesh -> 5x5x5 WS box
    assert set(table.degeneracies) == {1}
    assert any(R[0] == 2 for R in table.R_vectors)
    assert any(R[0] == -2 for R in table.R_vectors)


def test_hr_dat_reconstructs_hk_and_check_passes(tmp_path):
    """A Fourier sum over the file reproduces H(k) on the mesh."""
    states = _synthetic_basis()
    path = tmp_path / "test_hr.dat"
    write_hr_dat(str(path), states)
    table = read_hr_dat(str(path))

    hk_direct = np.einsum(
        "kbm,kb,kbn->kmn", states.projectors, states.energies,
        states.projectors.conj())
    reconstructed = np.zeros_like(hk_direct)
    for R, matrix in zip(table.R_vectors, table.matrices):
        phase = np.exp(2j * np.pi * (states.kfrac @ np.asarray(R)))
        reconstructed += phase[:, None, None] * matrix[None, :, :]
    assert np.allclose(reconstructed, hk_direct, atol=1e-6)

    check = check_hr_dat(states, str(path))
    assert check.max_error < 1e-6
    assert check.compared == 3 ** 3             # interior R of the 4x4x4 mesh
    assert check.passed
