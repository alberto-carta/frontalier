"""The frontier result: new states, H(R), labels, and frontier metadata."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .. import projector_io
from . import hr_dat
from .base import StateBasis


def _plain(value: Any) -> Any:
    """Convert tuples / nested mappings to JSON-friendly built-in types."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    return value


@dataclass(frozen=True)
class FrontierMetadata:
    """The choices that define how the frontier states were generated.

    This intentionally contains frontier-generation metadata only: the source
    seed and read mode, geometry path, fragment definition, selection, band
    filter, state labels/origins and spin degeneracy.  It does not duplicate
    the QE dump contents or the Hamiltonian itself.
    """

    source_seed: str
    read_mode: str
    result_seed: str
    geometry: Optional[str]
    fragment_origins: Tuple[str, ...]
    fragment_radius: float
    fragment_orbitals: Tuple[str, ...]
    selection: Dict[str, Any]
    selected_fragment_indices: Tuple[Tuple[int, ...], ...]
    band_filter: Optional[Tuple[float, float]]
    state_labels: Tuple[str, ...]
    state_origins: Tuple[str, ...]
    spin_degeneracy: float

    def to_dict(self) -> Dict[str, Any]:
        """JSON-compatible dictionary."""
        return _plain({
            "source_seed": self.source_seed,
            "read_mode": self.read_mode,
            "result_seed": self.result_seed,
            "geometry": self.geometry,
            "fragment_origins": self.fragment_origins,
            "fragment_radius_angstrom": self.fragment_radius,
            "fragment_orbitals": self.fragment_orbitals,
            "selection": self.selection,
            "selected_fragment_indices": self.selected_fragment_indices,
            "band_filter": self.band_filter,
            "state_labels": self.state_labels,
            "state_origins": self.state_origins,
            "spin_degeneracy": self.spin_degeneracy,
        })

    def write(self, path: str) -> None:
        with open(path, "w") as handle:
            json.dump(self.to_dict(), handle, indent=2)
            handle.write("\n")


@dataclass(frozen=True)
class StateResult(StateBasis):
    """New frontier states and their effective Hamiltonian, ready to write."""

    result_seed: str
    metadata: FrontierMetadata

    def paths(self) -> Dict[str, Path]:
        """Output paths keyed by kind."""
        seed = Path(self.result_seed)
        return {
            "kpt": seed.with_name(seed.name + ".kpt"),
            "eig": seed.with_name(seed.name + ".eig"),
            "amn": seed.with_name(seed.name + ".amn"),
            "hr_dat": seed.with_name(seed.name + "_hr.dat"),
            "metadata": seed.with_name(seed.name + ".json"),
        }

    def write(self, force: bool = False):
        """Write k-points, eigenvalues, frontier .amn, H(R) and metadata.

        Existing output files are never overwritten unless ``force=True``.
        """
        paths = self.paths()
        existing = [path for path in paths.values() if path.exists()]
        if existing and not force:
            listed = ", ".join(str(path) for path in existing)
            raise FileExistsError(
                f"result files already exist ({listed}); pass force=True to "
                "overwrite them"
            )
        paths["kpt"].parent.mkdir(parents=True, exist_ok=True)

        # Weights are stored per spin in StateBasis; the .kpt format carries
        # QE's raw weights, so restore the spin degeneracy on the way out.
        projector_io.write_kpoints(
            str(paths["kpt"]),
            self.kfrac,
            self.weights * self.spin_degeneracy,
            comment="k-points and weights (frontalier result)",
        )
        projector_io.write_eigenvalues(
            str(paths["eig"]), self.energies,
            comment="Kohn-Sham eigenvalues, in eV (frontalier result)",
        )
        projector_io.write_amn(
            str(paths["amn"]),
            self.projectors,
            state_labels=self.state_labels,
            atomic_orbitals=None,
        )
        hr_dat.write_hr_dat(
            str(paths["hr_dat"]), self,
            comment=f"written by frontalier ({self.result_seed})",
        )
        self.metadata.write(str(paths["metadata"]))
        return paths
