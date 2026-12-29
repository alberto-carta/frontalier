"""PDOS groups and COHP pairs, with explicit or fallback orbital selections.

A PDOS group is a label plus one or more orbital-shell selections, e.g.

    PdosGroup("Fe 3d", ("Fe 3d",))
    PdosGroup("ligand p", ("O 2p", "N 2p"))

or simply a list of shell specs::

    ["C 2p", "Fe 3d"]

Species-level specs select every atom of that species; atom-level specs such
as ``"Fe1 3d"`` select one atom.  ``DEFAULT_VALENCE_SHELLS`` provides fallback
shells for common elements when the user does not specify PDOS groups.
"""

from dataclasses import dataclass
from typing import Tuple, Union

from .atomic_orbitals import select_atomic_orbitals

# Common valence shells used only as defaults; exact pseudopotential labels
# are shown separately in reports.
DEFAULT_VALENCE_SHELLS = {
    "H": "1s", "Li": "2s", "Be": "2s", "B": "2p", "C": "2p", "N": "2p",
    "O": "2p", "F": "2p", "Na": "3s", "Mg": "3s", "Al": "3p", "Si": "3p",
    "P": "3p", "S": "3p", "Cl": "3p", "K": "4s", "Ca": "4s", "Sc": "3d",
    "Ti": "3d", "V": "3d", "Cr": "3d", "Mn": "3d", "Fe": "3d", "Co": "3d",
    "Ni": "3d", "Cu": "3d", "Zn": "3d", "Ga": "4p", "Ge": "4p", "As": "4p",
    "Se": "4p", "Br": "4p", "Rb": "5s", "Sr": "5s", "Y": "4d", "Zr": "4d",
    "Nb": "4d", "Mo": "4d", "Tc": "4d", "Ru": "4d", "Rh": "4d", "Pd": "4d",
    "Ag": "4d", "Cd": "4d", "In": "5p", "Sn": "5p", "Sb": "5p", "Te": "5p",
    "I": "5p", "Cs": "6s", "Ba": "6s", "La": "5d", "Hf": "5d", "Ta": "5d",
    "W": "5d", "Re": "5d", "Os": "5d", "Ir": "5d", "Pt": "5d", "Au": "5d",
    "Hg": "5d", "Tl": "6p", "Pb": "6p", "Bi": "6p",
}


@dataclass(frozen=True)
class PdosGroup:
    """One PDOS panel: a label and the shell specs summed into it."""

    label: str
    selections: Tuple[str, ...]


@dataclass(frozen=True)
class CohpPair:
    """A COHP pair: each side is a shell spec or a :class:`PdosGroup`."""

    left: Union[str, PdosGroup]
    right: Union[str, PdosGroup]


@dataclass(frozen=True)
class ResolvedPdosGroup:
    """A PDOS group with its 0-based projector rows resolved."""

    label: str
    selections: Tuple[str, ...]
    rows: Tuple[int, ...]


@dataclass(frozen=True)
class ResolvedCohpPair:
    """A COHP pair with both sides resolved to projector rows."""

    label: str
    left_label: str
    right_label: str
    left_rows: Tuple[int, ...]
    right_rows: Tuple[int, ...]


def normalize_pdos_groups(groups) -> Tuple[PdosGroup, ...]:
    """Accept strings, PdosGroup objects, or a mix; return PdosGroups."""
    if groups is None:
        return ()
    normalized = []
    for group in groups:
        if isinstance(group, str):
            normalized.append(PdosGroup(label=group, selections=(group,)))
        elif isinstance(group, PdosGroup):
            normalized.append(group)
        else:
            raise ValueError(
                f"PDOS group must be a shell spec or PdosGroup, got {group!r}"
            )
    return tuple(normalized)


def default_pdos_groups(source) -> Tuple[PdosGroup, ...]:
    """One default-shell PDOS group per species present in the source."""
    if source.atomic_orbitals is None:
        raise ValueError("PDOS defaults need atomic-orbital labels")
    species = []
    for orbital in source.atomic_orbitals:
        if orbital.species not in species:
            species.append(orbital.species)

    groups = []
    for element in species:
        shell = DEFAULT_VALENCE_SHELLS.get(element)
        if shell is not None:
            spec = f"{element} {shell}"
            try:
                select_atomic_orbitals(source.atomic_orbitals, [spec])
            except ValueError:
                spec = None
        else:
            spec = None
        if spec is None:
            # Fallback for an unfamiliar pseudopotential: pick the first
            # available angular momentum in the order d, p, s.
            native_shells = sorted({
                orbital.native_shell for orbital in source.atomic_orbitals
                if orbital.species == element
            })
            if not native_shells:
                continue
            preferred = None
            for letter in "dps":
                for candidate in native_shells:
                    if candidate.strip().endswith(letter):
                        preferred = candidate.split()[-1]
                        break
                if preferred is not None:
                    break
            spec = f"{element} {preferred or native_shells[0].split()[-1]}"
        groups.append(PdosGroup(label=spec, selections=(spec,)))
    return tuple(groups)


def resolve_pdos_groups(source, groups=None) -> Tuple[ResolvedPdosGroup, ...]:
    """Build PDOS groups with rows resolved; default to element shells."""
    if source.atomic_orbitals is None:
        raise ValueError("PDOS analysis needs atomic-orbital labels")
    selected_groups = (default_pdos_groups(source) if groups is None
                       else normalize_pdos_groups(groups))
    resolved = []
    for group in selected_groups:
        rows = select_atomic_orbitals(
            source.atomic_orbitals, group.selections)
        resolved.append(ResolvedPdosGroup(
            label=group.label,
            selections=group.selections,
            rows=tuple(rows),
        ))
    return tuple(resolved)


def _resolve_pair_side(source, side) -> Tuple[str, Tuple[int, ...]]:
    if isinstance(side, PdosGroup):
        label = side.label
        selections = side.selections
    elif isinstance(side, str):
        label = side
        selections = (side,)
    else:
        raise ValueError(
            f"COHP side must be a shell spec or PdosGroup, got {side!r}"
        )
    rows = select_atomic_orbitals(source.atomic_orbitals, selections)
    return label, tuple(rows)


def resolve_cohp_pairs(source, pairs=None) -> Tuple[ResolvedCohpPair, ...]:
    """Resolve explicit COHP pairs; ``None`` means no COHP calculation."""
    if pairs is None:
        return ()
    resolved = []
    for pair in pairs:
        if isinstance(pair, CohpPair):
            left, right = pair.left, pair.right
        else:
            try:
                left, right = pair
            except (TypeError, ValueError):
                raise ValueError(
                    f"COHP pair must be (left, right) or CohpPair, got {pair!r}"
                ) from None
        left_label, left_rows = _resolve_pair_side(source, left)
        right_label, right_rows = _resolve_pair_side(source, right)
        resolved.append(ResolvedCohpPair(
            label=f"{left_label} - {right_label}",
            left_label=left_label,
            right_label=right_label,
            left_rows=left_rows,
            right_rows=right_rows,
        ))
    return tuple(resolved)
