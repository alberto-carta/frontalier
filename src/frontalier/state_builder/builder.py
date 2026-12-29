"""Explicit, staged construction of a frontier model.

``StateBuilder`` is a thin stateful helper around the stages a material script
shows openly:

    builder = StateBuilder(...)               # geometry + fragment definition
    source = builder.read_source(...)         # read .kpt/.eig/.amn or Wannier
    check = builder.check_hr_dat()            # optional H(R) verification
    fragments = builder.detect_fragments()    # origin + coordination shell + basis
    fragments = builder.build_fragment_hamiltonians()
    fragments = builder.diagonalize_fragments()
    selected = builder.select_states(STATE_SELECTION)
    columns = builder.reembed(selected)
    columns = builder.lowdin(columns)
    # optional: project_bands(...) then lowdin_window(...)
    result = builder.make_result(columns, selected)

Each method returns the intermediate object, so the material driver can pass
it on or inspect it.  Nothing here runs the whole pipeline implicitly.
"""

from dataclasses import replace
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import numpy as np
from pymatgen.core import Structure

from .. import fragments as fragments_geometry
from .. import spectral, structure as structure_io, timing
from ..atomic_orbitals import AtomicOrbital
from ..fragment_model import (
    FragmentModel,
    build_fragment_hamiltonian,
    build_fragment_states,
    diagonalize_hamiltonian,
    k_averaged_overlap,
    lowdin_per_k,
    project_on_energy_window,
    reembed_columns,
)
from . import hr_dat
from .result import FrontierMetadata, StateResult
from ..state_selector import (
    Selector,
    describe_selection,
    select_fragment_states,
)
from .source import ReadMode, StateSource


def _default_state_labels(origins: Sequence[str],
                          selected: Sequence[Sequence[int]]) -> Tuple[str, ...]:
    labels = []
    for origin, indices in zip(origins, selected):
        for number in range(1, len(indices) + 1):
            labels.append(f"{origin} Frontier{number}")
    return tuple(labels)


class StateBuilder:
    """Stateful, explicit helper for the frontier-state construction."""

    def __init__(
        self,
        source_seed: str,
        geometry: Union[str, Path, Structure],
        fragment_origins: Sequence[str],
        fragment_radius: float,
        fragment_orbitals: Sequence[str],
        result_seed: Optional[str] = None,
    ):
        self.source_seed = str(source_seed)
        self.geometry_input = geometry
        if isinstance(geometry, Structure):
            self.structure = geometry
            self.geometry_path: Optional[str] = None
        else:
            self.geometry_path = str(geometry)
            self.structure = structure_io.read_structure(self.geometry_path)

        self.fragment_origin_specs = tuple(fragment_origins)
        self.fragment_radius = float(fragment_radius)
        self.fragment_orbitals = tuple(fragment_orbitals)
        self.result_seed = (
            str(result_seed) if result_seed is not None
            else f"{source_seed}_frontier"
        )

        self.source: Optional[StateSource] = None
        self.hr_check: Optional[hr_dat.HRDatCheck] = None
        self.fragment_origins: Tuple[str, ...] = ()
        self.fragments: Tuple[FragmentModel, ...] = ()
        self.selected: Tuple[Tuple[int, ...], ...] = ()
        self.selection_method: Optional[Selector] = None
        self.raw_columns: Optional[np.ndarray] = None
        self.lowdin_columns: Optional[np.ndarray] = None
        self.window_columns: Optional[np.ndarray] = None
        self.columns: Optional[np.ndarray] = None
        self.overlap: Optional[np.ndarray] = None
        self.band_filter: Optional[Tuple[float, float]] = None
        self.result: Optional[StateResult] = None

    # ------------------------------------------------------------------
    #  source
    # ------------------------------------------------------------------
    def read_source(self, spin_degeneracy: float = 2.0,
                    read_mode: Union[ReadMode, str] = ReadMode.QE,
                    atomic_orbitals: Optional[Sequence[AtomicOrbital]] = None,
                    warn_native_labels: bool = True) -> StateSource:
        """Read the source files and return the state basis."""
        self.source = StateSource.from_seed(
            self.source_seed,
            read_mode=read_mode,
            spin_degeneracy=spin_degeneracy,
            atomic_orbitals=atomic_orbitals,
            warn_native_labels=warn_native_labels,
        )
        return self.source

    def check_hr_dat(self, path: Optional[str] = None) -> Optional[hr_dat.HRDatCheck]:
        """Check the source H(R) against ``<seed>_hr.dat`` if that file exists.

        Returns ``None`` when the file is absent; the check is deliberately an
        explicit step rather than a hidden side effect of reading the source.
        """
        if self.source is None:
            raise ValueError("read the state source before checking H(R)")
        target = Path(path) if path is not None else Path(
            f"{self.source.source_seed}_hr.dat")
        if not target.exists():
            self.hr_check = None
            return None
        with timing.stage(f"H(R) check against {target}"):
            self.hr_check = self.source.check_hr_dat(str(target))
        return self.hr_check

    # ------------------------------------------------------------------
    #  fragments: geometry/basis, Hamiltonian, diagonalisation, selection
    # ------------------------------------------------------------------
    def detect_fragments(self) -> Tuple[FragmentModel, ...]:
        """Detect the coordination shells and build each fragment basis."""
        if self.source is None:
            raise ValueError("read the state source before fragments")
        if self.source.atomic_orbitals is None:
            raise ValueError(
                "fragments need atomic-orbital labels; a frontier result "
                "source has none")
        origins = tuple(fragments_geometry.expand_atoms(
            self.structure, list(self.fragment_origin_specs)))
        self.fragment_origins = origins

        models = []
        for origin in origins:
            with timing.timed(f"fragment {origin}: detect + basis"):
                neighbours = tuple(fragments_geometry.coordination_shell(
                    self.structure, origin, self.fragment_radius))
                origin_site = fragments_geometry.resolve_atoms(
                    self.structure, [origin])[0] + 1
                basis_states = build_fragment_states(
                    self.source.atomic_orbitals, origin_site, neighbours,
                    self.fragment_orbitals)
            models.append(FragmentModel(
                origin=origin,
                radius=self.fragment_radius,
                orbital_selection=self.fragment_orbitals,
                neighbours=neighbours,
                basis_states=basis_states,
            ))
        self.fragments = tuple(models)
        return self.fragments

    def build_fragment_hamiltonians(self) -> Tuple[FragmentModel, ...]:
        """Assemble H_fragment for every detected fragment."""
        if not self.fragments:
            raise ValueError("call detect_fragments() first")
        self.fragments = tuple(
            replace(fragment,
                    hamiltonian=build_fragment_hamiltonian(
                        self.source, fragment.basis_states))
            for fragment in self.fragments
        )
        return self.fragments

    def diagonalize_fragments(self) -> Tuple[FragmentModel, ...]:
        """Diagonalise every fragment Hamiltonian."""
        if not self.fragments or any(
                fragment.hamiltonian is None for fragment in self.fragments):
            raise ValueError("build the fragment Hamiltonians first")
        updated = []
        for fragment in self.fragments:
            eigenvalues, eigenvectors = diagonalize_hamiltonian(
                fragment.hamiltonian)
            updated.append(replace(
                fragment, eigenvalues=eigenvalues, eigenvectors=eigenvectors))
        self.fragments = tuple(updated)
        return self.fragments

    def select_states(self, selection: Selector) -> Tuple[Tuple[int, ...], ...]:
        """Apply an explicit selection rule to every fragment."""
        if not self.fragments or any(
                fragment.eigenvectors is None for fragment in self.fragments):
            raise ValueError("diagonalize the fragments before selecting states")
        self.selection_method = selection
        self.selected = tuple(
            select_fragment_states(selection, fragment)
            for fragment in self.fragments
        )
        return self.selected

    # ------------------------------------------------------------------
    #  re-embedding, Loewdin and the optional band window
    # ------------------------------------------------------------------
    def reembed(self, selected: Optional[Sequence[Sequence[int]]] = None
                ) -> np.ndarray:
        """Re-embed the selected fragment states in the crystal Bloch basis."""
        if self.source is None or not self.fragments:
            raise ValueError("read the source and build the fragments first")
        if selected is None:
            selected = self.selected
        if not selected:
            raise ValueError("select the fragment states first")
        blocks = [
            reembed_columns(
                fragment.basis_states, fragment.eigenvectors, chosen,
                self.source.kfrac, self.source.norb)
            for fragment, chosen in zip(self.fragments, selected)
        ]
        self.raw_columns = np.concatenate(blocks, axis=2)
        self.overlap = k_averaged_overlap(
            self.raw_columns, self.source.weights)
        return self.raw_columns

    def lowdin(self, columns: Optional[np.ndarray] = None) -> np.ndarray:
        """Per-k Loewdin orthonormalisation of the frontier columns."""
        if self.source is None:
            raise ValueError("read the state source first")
        if columns is None:
            columns = self.raw_columns
        if columns is None:
            raise ValueError("re-embed the fragment states first")
        self.lowdin_columns = lowdin_per_k(columns)
        self.columns = self.lowdin_columns
        return self.lowdin_columns

    def project_bands(self, columns: np.ndarray,
                      window: Tuple[float, float]) -> np.ndarray:
        """Keep the part of the columns carried by bands in an absolute window."""
        if self.source is None:
            raise ValueError("read the state source first")
        emin, emax = float(window[0]), float(window[1])
        self.band_filter = (emin, emax)
        projected = project_on_energy_window(
            self.source, columns, emin, emax)
        return projected

    def lowdin_window(self, columns: np.ndarray) -> np.ndarray:
        """Additional Loewdin after the band window (pseudo-inverse allowed)."""
        self.window_columns = spectral.orthonormalize_columns(columns)
        self.columns = self.window_columns
        return self.window_columns

    # ------------------------------------------------------------------
    #  result
    # ------------------------------------------------------------------
    def make_result(self, columns: np.ndarray,
                    selected: Optional[Sequence[Sequence[int]]] = None,
                    state_names: Optional[Sequence[str]] = None) -> StateResult:
        """Build the frontier StateResult from the final columns."""
        if self.source is None or not self.fragments:
            raise ValueError("read the source and build the fragments first")
        if selected is None:
            selected = self.selected
        if not selected:
            raise ValueError("select the fragment states first")
        labels = (tuple(state_names) if state_names is not None
                  else _default_state_labels(self.fragment_origins, selected))
        if len(labels) != columns.shape[2]:
            raise ValueError(
                f"{len(labels)} state names for {columns.shape[2]} states")
        if any(not label for label in labels):
            raise ValueError("state names cannot be empty")

        state_origins = tuple(
            origin for origin, chosen in zip(self.fragment_origins, selected)
            for _ in chosen)
        selection_description = (
            describe_selection(self.selection_method)
            if self.selection_method is not None else {"method": "explicit"})
        result_projectors = np.einsum(
            "kbm,kms->kbs", self.source.projectors, columns)
        metadata = FrontierMetadata(
            source_seed=self.source.source_seed,
            read_mode=self.source.read_mode.value,
            result_seed=self.result_seed,
            geometry=self.geometry_path,
            fragment_origins=self.fragment_origins,
            fragment_radius=self.fragment_radius,
            fragment_orbitals=self.fragment_orbitals,
            selection=selection_description,
            selected_fragment_indices=tuple(
                tuple(int(index) for index in chosen) for chosen in selected),
            band_filter=self.band_filter,
            state_labels=labels,
            state_origins=state_origins,
            spin_degeneracy=self.source.spin_degeneracy,
        )
        self.columns = columns
        self.result = StateResult(
            kfrac=self.source.kfrac,
            weights=self.source.weights,
            energies=self.source.energies,
            projectors=result_projectors,
            state_labels=labels,
            spin_degeneracy=self.source.spin_degeneracy,
            atomic_orbitals=None,
            result_seed=self.result_seed,
            metadata=metadata,
        )
        return self.result
