"""Chemical-fragment models and the frontier subspace.

A fragment is an origin atom plus its coordination shell.  Its basis states are
the selected atomic orbitals of the origin in cell 0 and the selected orbitals
of each neighbour in the cell where that neighbour was found:

    fragment basis = { (orbital mu, cell R) }

so the fragment Hamiltonian is

    H[(mu, R_a), (nu, R_b)] = H_{mu nu}(R_b - R_a).

The fragment lives in the orthonormal ortho-atomic basis; no overlap matrix is
needed before diagonalisation.  After selecting a subset of fragment
eigenstates, ``build_frontier_model`` re-embeds them into the crystal Bloch
basis and applies a per-k Loewdin rotation across all selected states.
"""

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from . import atomic_orbitals, fragments, real_space, spectral, timing
from .atomic_orbitals import AtomicOrbital
from .fragments import Neighbour

ORIGIN_CELL = (0, 0, 0)


@dataclass(frozen=True)
class FragmentBasisState:
    """One basis state of a fragment: an atomic orbital in a given cell."""

    orbital: AtomicOrbital
    image: Tuple[int, int, int]

    @property
    def label(self) -> str:
        """'#5 Ni1 3dz2' or '#22 O3 2pz R(-1, 0, 1)'."""
        if not any(self.image):
            return f"#{self.orbital.index + 1} {self.orbital.native_name}"
        return (f"#{self.orbital.index + 1} {self.orbital.native_name} "
                f"R{self.image}")


@dataclass(frozen=True)
class FragmentModel:
    """One origin atom, its neighbour shell, and its diagonalised cluster."""

    origin: str
    radius: float
    orbital_selection: Tuple[str, ...]
    neighbours: Tuple[Neighbour, ...]
    basis_states: Tuple[FragmentBasisState, ...]
    hamiltonian: Optional[np.ndarray] = None
    eigenvalues: Optional[np.ndarray] = None
    eigenvectors: Optional[np.ndarray] = None

    @property
    def size(self) -> int:
        return len(self.basis_states)

    def character_weights(self, shell_specs: Sequence[str]) -> np.ndarray:
        """Per-eigenstate weight on the basis orbitals matching ``shell_specs``.

        A shell spec selects species/angular momentum and optionally one atom
        label, exactly as in :mod:`frontalier.atomic_orbitals`.
        """
        if self.eigenvectors is None:
            raise ValueError("diagonalize the fragment before character weights")
        specs = [atomic_orbitals.parse_orbital_spec(spec)
                 for spec in shell_specs]
        mask = np.array([
            any(atomic_orbitals.matches(state.orbital, spec) for spec in specs)
            for state in self.basis_states
        ])
        if not mask.any():
            available = sorted({state.orbital.native_shell
                                for state in self.basis_states})
            raise ValueError(
                f"character selection {list(shell_specs)} matched no fragment "
                f"orbital; available native shells: {available}"
            )
        return (np.abs(self.eigenvectors) ** 2)[mask].sum(axis=0)


@dataclass(frozen=True)
class FrontierModel:
    """The selected fragment states after re-embedding and per-k Loewdin."""

    origins: Tuple[str, ...]
    selected_fragment_indices: Tuple[Tuple[int, ...], ...]
    fragment_levels: Tuple[np.ndarray, ...]
    state_origins: Tuple[str, ...]
    origin_slices: Tuple[Tuple[int, int], ...]
    columns: np.ndarray                 # (nk, norb, n_selected)
    k_averaged_overlap: np.ndarray      # (n_selected, n_selected)

    @property
    def size(self) -> int:
        return self.columns.shape[2]

    @property
    def state_levels(self) -> np.ndarray:
        """Selected fragment levels in state order (lowest-first per origin)."""
        return np.concatenate([np.asarray(levels) for levels in self.fragment_levels])


def _atomic_orbitals_by_atom(orbitals: Sequence[AtomicOrbital],
                             selection: Sequence[str]):
    """Group the selected source orbitals by 1-based atom index."""
    chosen = set(atomic_orbitals.select_atomic_orbitals(orbitals, selection))
    by_atom = {}
    for orbital in orbitals:
        if orbital.index in chosen:
            by_atom.setdefault(orbital.atom, []).append(orbital)
    return by_atom


def build_fragment_states(orbitals: Sequence[AtomicOrbital],
                          origin_site: int,
                          neighbours: Sequence[Neighbour],
                          orbital_selection: Sequence[str]) -> Tuple[FragmentBasisState, ...]:
    """Origin orbitals in cell 0, then each neighbour's orbitals in its cell."""
    by_atom = _atomic_orbitals_by_atom(orbitals, orbital_selection)
    if origin_site not in by_atom:
        raise ValueError(
            f"selection {list(orbital_selection)} contains no orbital of "
            f"atom {origin_site}, which defines the fragment"
        )

    states = [FragmentBasisState(orbital, ORIGIN_CELL)
              for orbital in by_atom[origin_site]]
    for neighbour in neighbours:
        states.extend(
            FragmentBasisState(orbital, neighbour.image)
            for orbital in by_atom.get(neighbour.site, [])
        )
    return tuple(states)


def build_fragment_hamiltonian(source: Any,
                               basis_states: Sequence[FragmentBasisState]) -> np.ndarray:
    """Assemble H_{ab} in eV from the H(R) blocks of the source states."""
    indices = sorted({state.orbital.index for state in basis_states})
    position = {index: number for number, index in enumerate(indices)}
    offsets = {tuple(int(value) for value in np.subtract(b.image, a.image))
               for a in basis_states for b in basis_states}
    ordered_offsets = sorted(offsets)

    # H(k) is the same for every cell image; build it once and Fourier
    # transform to all offsets instead of rebuilding it per R vector.
    with timing.timed(
            f"H(R) blocks ({len(ordered_offsets)} offsets, "
            f"{len(indices)} orbitals)"):
        weighted_hk = real_space.k_space_operator(
            source, source.weights[:, None] * source.energies,
            orbital_indices=indices,
        )
        phases = np.exp(-2j * np.pi * (
            source.kfrac @ np.asarray(ordered_offsets, dtype=float).T))
        fourier_blocks = np.einsum("kr,kmn->rmn", phases, weighted_hk)
    blocks = {offset: fourier_blocks[position]
              for position, offset in enumerate(ordered_offsets)}

    matrix = np.zeros((len(basis_states), len(basis_states)), dtype=complex)
    for row, first in enumerate(basis_states):
        for column, second in enumerate(basis_states):
            offset = tuple(int(value)
                           for value in np.subtract(second.image, first.image))
            matrix[row, column] = blocks[offset][
                position[first.orbital.index],
                position[second.orbital.index],
            ]
    return matrix


def diagonalize_hamiltonian(matrix: np.ndarray):
    """(eigenvalues, eigenvectors as columns) of a Hermitian matrix."""
    hermitian = 0.5 * (matrix + matrix.conj().T)
    return np.linalg.eigh(hermitian)


def state_weights(eigenvectors: np.ndarray) -> np.ndarray:
    """|c_{mu e}|^2: shape (n_basis_states, n_eigenstates)."""
    return np.abs(eigenvectors) ** 2


def shell_weights(basis_states: Sequence[FragmentBasisState],
                  eigenvectors: np.ndarray):
    """(native shell names, table): weights summed per shell."""
    weight = state_weights(eigenvectors)
    shells: List[str] = []
    for state in basis_states:
        if state.orbital.native_shell not in shells:
            shells.append(state.orbital.native_shell)

    table = np.zeros((len(shells), weight.shape[1]))
    for index, state in enumerate(basis_states):
        table[shells.index(state.orbital.native_shell)] += weight[index]
    return shells, table


def leading_components(basis_states: Sequence[FragmentBasisState],
                       weights: np.ndarray, count: int = 3):
    """The ``count`` largest (1-based basis index, weight) pairs of one state."""
    order = np.argsort(weights)[::-1][:count]
    return [(int(index) + 1, float(weights[index]))
            for index in order if weights[index] > 1e-6]


def d_weights(model: FragmentModel) -> np.ndarray:
    """Weight of the d orbitals in each fragment eigenstate."""
    if model.eigenvectors is None:
        raise ValueError("diagonalize the fragment before d weights")
    weight = np.abs(model.eigenvectors) ** 2
    is_d = np.array([state.orbital.l == 2 for state in model.basis_states])
    return weight[is_d].sum(axis=0)


def partition_by_character(model: FragmentModel, count: int):
    """Split eigenstates into (most d-like, next, remaining) by d weight."""
    order = np.argsort(d_weights(model))[::-1]
    return (list(order[:count]), list(order[count:2 * count]),
            list(order[2 * count:]))


def partition_by_selected(model: FragmentModel,
                          selected_indices: Sequence[int]):
    """Split eigenstates into (selected, remaining) in selected order."""
    if model.eigenvalues is None:
        raise ValueError("diagonalize the fragment first")
    selected = list(selected_indices)
    chosen = set(selected)
    return selected, [index for index in range(model.size) if index not in chosen]


def partition_fragment(model: FragmentModel,
                       selected_indices: Sequence[int],
                       grouping: str = "hybridisation"):
    """Partition fragment eigenstates for the dressed-state plots.

    ``frontier`` keeps the selected states as AB and puts everything else in
    ``rest``.  ``hybridisation`` uses the d-character sort with the selected
    count as block size (AB, B, ligand) -- the historical partition.
    """
    if grouping == "frontier":
        return list(partition_by_selected(model, selected_indices))
    if grouping == "hybridisation":
        if not selected_indices:
            raise ValueError("cannot partition an empty selection")
        return list(partition_by_character(model, len(selected_indices)))
    raise ValueError(
        f"unknown fragment grouping {grouping!r}; "
        "use 'frontier' or 'hybridisation'"
    )


def build_fragment_model(source: Any, cell, origin: str, radius: float,
                         orbital_selection: Sequence[str]) -> FragmentModel:
    """Geometry, basis, Hamiltonian and diagonalisation of one fragment."""
    if source.atomic_orbitals is None:
        raise ValueError(
            "this state source has no atomic-orbital labels; fragments need "
            "an atomic QE dump or explicitly labelled Wannier orbitals"
        )
    neighbours = tuple(
        fragments.coordination_shell(cell, origin, radius))
    origin_site = fragments.resolve_atoms(cell, [origin])[0] + 1
    with timing.timed(f"fragment {origin}: basis"):
        basis_states = build_fragment_states(
            source.atomic_orbitals, origin_site, neighbours, orbital_selection)
    with timing.timed(f"fragment {origin}: H(R) blocks ({len(basis_states)} states)"):
        hamiltonian = build_fragment_hamiltonian(source, basis_states)
    with timing.timed(f"fragment {origin}: diagonalise"):
        eigenvalues, eigenvectors = diagonalize_hamiltonian(hamiltonian)
    return FragmentModel(
        origin=origin,
        radius=radius,
        orbital_selection=tuple(orbital_selection),
        neighbours=neighbours,
        basis_states=basis_states,
        hamiltonian=hamiltonian,
        eigenvalues=eigenvalues,
        eigenvectors=eigenvectors,
    )


def reembed_columns(basis_states: Sequence[FragmentBasisState],
                    eigenvectors: np.ndarray,
                    selected_indices: Sequence[int],
                    kfrac: np.ndarray,
                    norb: int) -> np.ndarray:
    """Bloch columns U(k) of selected fragment eigenstates, shape (nk, norb, n).

    The columns are bra coefficients: a fragment eigenvector coefficient ``c``
    in cell R enters as ``conj(c) exp(+2 pi i k.R)``.  Both the conjugation and
    the sign are required; they make ``H(R=0)`` from these columns reproduce the
    fragment levels.
    """
    selected = [int(index) for index in selected_indices]
    if not selected:
        raise ValueError("cannot re-embed an empty selection")
    columns = np.zeros((len(kfrac), norb, len(selected)), dtype=complex)
    for state_index, state in enumerate(basis_states):
        image = np.asarray(state.image, dtype=float)
        phases = np.exp(+2j * np.pi * (kfrac @ image))
        coefficients = np.conj(eigenvectors[state_index, selected])
        columns[:, state.orbital.index, :] += (
            phases[:, None] * coefficients[None, :]
        )
    return columns


def k_averaged_overlap(columns: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """S = sum_k w_k U(k)^dagger U(k)."""
    return np.einsum("k,kam,kan->mn", weights, columns.conj(), columns)


def lowdin_per_k(columns: np.ndarray, tolerance: float = 1e-8,
                 verbose: Optional[bool] = None) -> np.ndarray:
    """Loewdin-orthonormalise columns at every k: U -> U (U^dag U)^(-1/2).

    A k-averaged rotation is explicitly wrong: it leaves the columns
    orthonormal only on average and undercounts every occupation.  Raises when
    the columns are linearly dependent at some k.
    """
    if verbose is None:
        verbose = timing.ENABLED
    gram = np.einsum("kma,kmb->kab", columns.conj(), columns)
    values, vectors = np.linalg.eigh(gram)
    if verbose:
        spread = values[:, -1] / values[:, 0]
        print(f"  [loewdin] {gram.shape[0]} rotations of {gram.shape[-1]} states"
              f"   S eigenvalues {values.min():8.6f} .. {values.max():8.6f}"
              f"   worst condition {spread.max():8.6f}", flush=True)
        for index in range(len(gram)):
            print(f"      k {index + 1:4d}   S {values[index, 0]:9.6f} .. "
                  f"{values[index, -1]:9.6f}   condition {spread[index]:9.6f}",
                  flush=True)
    if values.min() <= tolerance * max(values.max(), 1.0):
        raise ValueError(
            f"the {columns.shape[2]} states are linearly dependent at some k "
            f"(smallest overlap eigenvalue {values.min():.1e}): the fragment "
            f"is too redundant to define them, try a smaller radius"
        )
    rotation = np.einsum("kab,kb,kcb->kac", vectors, 1.0 / np.sqrt(values),
                         vectors.conj())
    return np.einsum("kmn,knp->kmp", columns, rotation)


def build_frontier_model(source: Any, fragments: Sequence[FragmentModel],
                         selected_indices: Sequence[Sequence[int]]) -> FrontierModel:
    """Re-embed selected fragment states and Loewdin-orthonormalise per k."""
    if len(fragments) != len(selected_indices):
        raise ValueError("one selection is required per fragment")

    blocks = []
    state_origins = []
    origin_slices = []
    start = 0
    for fragment, selection in zip(fragments, selected_indices):
        chosen = tuple(int(index) for index in selection)
        if not chosen:
            raise ValueError(f"fragment {fragment.origin}: empty selection")
        columns = reembed_columns(
            fragment.basis_states, fragment.eigenvectors, chosen,
            source.kfrac, source.norb,
        )
        blocks.append(columns)
        state_origins.extend([fragment.origin] * len(chosen))
        origin_slices.append((start, start + len(chosen)))
        start += len(chosen)

    combined = np.concatenate(blocks, axis=2)
    overlap = k_averaged_overlap(combined, source.weights)
    rotated = lowdin_per_k(combined)
    return FrontierModel(
        origins=tuple(fragment.origin for fragment in fragments),
        selected_fragment_indices=tuple(
            tuple(int(index) for index in selection)
            for selection in selected_indices
        ),
        fragment_levels=tuple(
            fragment.eigenvalues[list(selection)]
            for fragment, selection in zip(fragments, selected_indices)
        ),
        state_origins=tuple(state_origins),
        origin_slices=tuple(origin_slices),
        columns=rotated,
        k_averaged_overlap=overlap,
    )


def project_on_energy_window(source: Any, columns: np.ndarray,
                             emin: float, emax: float) -> np.ndarray:
    """The part of every column carried by bands in the absolute [emin, emax]."""
    inside = ((source.energies >= emin) & (source.energies <= emax))[:, :, None]
    bands = source.projectors * inside
    amplitude = np.einsum("kbm,kms->kbs", bands, columns)
    return np.einsum("kbm,kbs->kms", bands.conj(), amplitude)


def filter_frontier_bands(frontier: FrontierModel, source: Any,
                          emin: float, emax: float) -> FrontierModel:
    """Restrict the frontier columns to bands in [emin, emax] and re-Loewdin."""
    projected = project_on_energy_window(source, frontier.columns, emin, emax)
    rotated = spectral.orthonormalize_columns(projected)
    return FrontierModel(
        origins=frontier.origins,
        selected_fragment_indices=frontier.selected_fragment_indices,
        fragment_levels=frontier.fragment_levels,
        state_origins=frontier.state_origins,
        origin_slices=frontier.origin_slices,
        columns=rotated,
        k_averaged_overlap=k_averaged_overlap(projected, source.weights),
    )
