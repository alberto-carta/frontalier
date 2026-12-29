"""Atomic-orbital labels, native QE labels, and orbital-shell selection.

An ortho-atomic ``.amn`` file starts with a comment block that labels every
projector row, e.g.

    #        5 : atom    1 (Ni1) n= 3 l=2 m= 1

``read_atomic_orbitals`` turns that block into a sequence of ``AtomicOrbital``
records.  A row is identified by its atom and by its real spherical harmonic
(``l``, ``m``); the wavefunction number ``n`` written by QE is kept as a
**native** label only.

Why ``n`` is not chemistry
--------------------------
``projwfc.x`` writes the index of the atomic wavefunction inside the
pseudopotential as ``n``, not the physical principal quantum number.  For
example, an O 2s may appear as ``O 1s`` and an Fe 3d PAW channel as ``Fe 4d``.
Selection therefore matches species + angular momentum (or an explicit atom
label), not the native ``n``; reports show the native labels and warn about
this convention.
"""

import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

# Real spherical harmonics in the order used by projwfc.x (m = 1, 2, ...).
LM_NAMES = {
    0: ["s"],
    1: ["pz", "px", "py"],
    2: ["dz2", "dxz", "dyz", "dx2-y2", "dxy"],
    3: ["fz3", "fxz2", "fyz2", "fzx2-zy2", "fxyz", "fx3-3xy2", "f3yx2-y3"],
}
SHELL_LETTERS = "spdfg"

NATIVE_LABEL_NOTE = (
    "QE writes the pseudopotential wavefunction index as n, not a chemical "
    "principal quantum number (e.g. O 2s may appear as O 1s, Fe 3d as Fe 4d). "
    "Shell selection uses species + angular momentum; native labels are shown "
    "for reference."
)

# "#        5 : atom    1 (Ni1) n= 3 l=2 m= 1"
_ATOMIC_HEADER = re.compile(
    r"#\s*(\d+)\s*:\s*atom\s+(\d+)\s*\(\s*(\w+)\s*\)"
    r"\s*n=\s*(\d+)\s*l=\s*(\d+)\s*m=\s*(-?\d+)"
)


@dataclass(frozen=True)
class AtomicOrbital:
    """One projector row: an atomic orbital in the source basis."""

    index: int                 # 0-based row in the projector array
    atom: int                  # 1-based atom index in the PW input / .amn
    atom_label: str            # label written by projwfc: "Ni1" or "O"
    native_n: int              # QE wavefunction number; not a chemical n
    l: int                     # angular momentum
    m: int                     # 1-based QE magnetic index

    @property
    def species(self) -> str:
        """'Ni1' -> 'Ni'."""
        return re.sub(r"\d+$", "", self.atom_label)

    @property
    def atom_name(self) -> str:
        """Unique atom name: species + 1-based atom index, e.g. 'O9'.

        QE's atom label is not guaranteed to be unique: projwfc can write
        ``F3`` for every F atom or ``O3`` for every O atom.  The atom index in
        the same header line is unique, so use it for grouping, atom-level
        selection and reports; the raw QE label is kept as :attr:`atom_label`.
        """
        return f"{self.species}{self.atom}"

    @property
    def native_lm(self) -> str:
        """Real spherical harmonic, e.g. 'dz2'."""
        return lm_name(self.l, self.m)

    @property
    def native_name(self) -> str:
        """Native QE-style label of the row, e.g. 'Fe1 4dxy'."""
        return f"{self.atom_label} {self.native_n}{self.native_lm}"

    @property
    def native_shell(self) -> str:
        """Native QE-style shell, e.g. 'Fe 4d'."""
        return f"{self.species} {self.native_n}{SHELL_LETTERS[self.l]}"

    @property
    def atom_shell(self) -> str:
        """Native QE-style shell on one atom, e.g. 'Fe1 4d'."""
        return f"{self.atom_name} {self.native_n}{SHELL_LETTERS[self.l]}"


@dataclass(frozen=True)
class OrbitalSpec:
    """A parsed shell request such as 'Fe 3d', 'Fe1 3d', or 'C1 2p'."""

    raw: str
    species: Optional[str] = None
    atom_label: Optional[str] = None
    native_n: Optional[int] = None
    l: Optional[int] = None


def lm_name(l: int, m: int) -> str:
    """'dz2' for (2, 1); falls back to 'l2m1' for unknown shells."""
    names = LM_NAMES.get(l)
    if names is None or not 1 <= m <= len(names):
        return f"l{l}m{m}"
    return names[m - 1]


def read_atomic_orbitals(amn_path: str) -> List[AtomicOrbital]:
    """Atomic-orbital rows from the comment header of a QE ``.amn`` file."""
    found = {}
    with open(amn_path) as handle:
        for line in handle:
            if not line.lstrip().startswith("#"):
                # The header is the leading comment block.  Stopping here is
                # essential: the .amn body can contain tens of millions of
                # lines, and scanning all of them for labels took longer than
                # reading the projectors themselves.
                break
            match = _ATOMIC_HEADER.match(line.strip())
            if match:
                index, atom, label, native_n, l, m = match.groups()
                found[int(index)] = AtomicOrbital(
                    index=int(index) - 1,
                    atom=int(atom),
                    atom_label=label,
                    native_n=int(native_n),
                    l=int(l),
                    m=int(m),
                )
    orbitals = [found[i] for i in sorted(found)]
    if not orbitals:
        raise ValueError(f"{amn_path}: no atomic-orbital header lines found")
    if [orbital.index for orbital in orbitals] != list(range(len(orbitals))):
        raise ValueError(f"{amn_path}: orbital labels are not contiguous from 1")
    return orbitals


def _parse_atom_part(text: str) -> Tuple[Optional[str], Optional[str]]:
    """Split an atom part into (species, atom_label)."""
    match = re.fullmatch(r"([A-Za-z]+)(\d*)", text)
    if not match:
        raise ValueError(f"cannot read atom/species {text!r}")
    symbol, digits = match.groups()
    if digits:
        return symbol, f"{symbol}{digits}"
    return symbol, None


def _parse_shell_part(text: str) -> Tuple[Optional[int], Optional[int]]:
    """Split a shell part such as '3d' or 'd' into (native_n, l)."""
    match = re.fullmatch(r"(\d*)([spdfg])?", text)
    if not match or not text:
        raise ValueError(f"cannot read orbital shell {text!r}")
    digits, letter = match.groups()
    if not digits and not letter:
        raise ValueError(f"cannot read orbital shell {text!r}")
    return (
        int(digits) if digits else None,
        SHELL_LETTERS.index(letter) if letter else None,
    )


def parse_orbital_spec(spec: str) -> OrbitalSpec:
    """Parse 'Fe 3d', 'Fe1 3d', '3d', 'C1 2p', or a bare atom/species.

    The shell number is kept as :attr:`OrbitalSpec.native_n` for reference;
    matching uses species/atom label and ``l``.  ``n`` is ignored because QE
    writes a pseudopotential wavefunction index there.
    """
    text = spec.strip()
    if not text:
        raise ValueError("orbital selection cannot be empty")
    parts = text.split()

    if len(parts) == 2:
        species, atom_label = _parse_atom_part(parts[0])
        native_n, l = _parse_shell_part(parts[1])
        return OrbitalSpec(
            raw=text, species=species, atom_label=atom_label,
            native_n=native_n, l=l,
        )

    if len(parts) != 1:
        raise ValueError(f"cannot read orbital selection {spec!r} (use 'Fe 3d')")

    # A single token is either a shell ('3d', 'Fe3d') or an atom/species
    # ('Fe', 'Fe1').  A letter identifies the shell form.
    shell_match = re.fullmatch(r"([A-Za-z]+)?(\d*)([spdfg])", text)
    if shell_match:
        symbol, digits, letter = shell_match.groups()
        return OrbitalSpec(
            raw=text,
            species=symbol,
            native_n=int(digits) if digits else None,
            l=SHELL_LETTERS.index(letter),
        )

    species, atom_label = _parse_atom_part(text)
    return OrbitalSpec(raw=text, species=species, atom_label=atom_label)


def matches(orbital: AtomicOrbital, spec: OrbitalSpec) -> bool:
    """Does ``orbital`` match the species/atom and angular momentum of ``spec``?"""
    if spec.atom_label is not None:
        if orbital.atom_name.lower() != spec.atom_label.lower():
            return False
    elif spec.species is not None:
        if orbital.species.lower() != spec.species.lower():
            return False
    if spec.l is not None and orbital.l != spec.l:
        return False
    return True


def select_atomic_orbitals(orbitals: Sequence[AtomicOrbital],
                           specs: Sequence[str]) -> List[int]:
    """0-based rows matching any spec, in file order.

    A spec with a bare species ('Fe 3d') selects every Fe atom; a spec with an
    atom label ('Fe1 3d') selects only that atom.  The native ``n`` is not used
    for matching.
    """
    selected = set()
    for spec_text in specs:
        spec = parse_orbital_spec(spec_text)
        hits = [orbital.index for orbital in orbitals
                if matches(orbital, spec)]
        if not hits:
            available = sorted({orbital.native_shell for orbital in orbitals})
            raise ValueError(
                f"orbital selection {spec_text!r} matched no orbital; "
                f"available native shells: {available}"
            )
        selected.update(hits)
    if not selected:
        raise ValueError(f"orbital selection {list(specs)} matched nothing")
    return sorted(selected)


def group_by_atom_shell(orbitals: Sequence[AtomicOrbital],
                        indices: Sequence[int]):
    """[(atom_name, native_shell, [indices])] in file order.

    Grouping is by atom index, not by QE's atom label, because the latter can
    repeat for every atom of a species (e.g. F3 for all F atoms in KCuF3).
    """
    groups = {}
    for index in indices:
        orbital = orbitals[index]
        key = (orbital.atom, orbital.native_shell)
        groups.setdefault(key, []).append(index)
    return [(orbitals[members[0]].atom_name, shell, members)
            for (_, shell), members in groups.items()]
