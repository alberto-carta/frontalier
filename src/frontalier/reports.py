"""Human-readable reports for sources, fragments and frontier models.

All printing lives here; numerical construction lives in the state builder,
fragment model and spectral analysis modules.
"""

from typing import Sequence

import numpy as np

from . import (atomic_orbitals, formatting, fragment_model, fragments,
               real_space)
from .atomic_orbitals import NATIVE_LABEL_NOTE


def report_structure(cell, source_path: str) -> None:
    """Lattice, cell parameters and the per-atom table."""
    formatting.structure_report(cell, source_path)


def report_source(source, label: str, structure=None,
                  geometry_path: str = "") -> None:
    """Dump summary, structure/atom order and native-orbital table."""
    report_dump(source, label)
    if structure is not None:
        report_structure(structure, geometry_path)
        report_atom_order(structure, source)
    report_atomic_orbitals(source)


def report_dump(source, label: str = "") -> None:
    """Size, normalisation and energy range of a state basis."""
    print("\ndump")
    if label:
        print(f"  source            {label}")
    print(f"  k-points          {source.nk}")
    print(f"  bands             {source.nbnd}")
    print(f"  orbitals/states   {source.nstates}"
          + ("  (atomic projectors)" if source.atomic_orbitals is not None
             else "  (frontier states)"))
    print(f"  sum_k w_k         {source.weights.sum():.6f}  (per spin channel)")
    print(f"  energy range      {source.energies.min():.3f} .. "
          f"{source.energies.max():.3f} eV")
    if source.nbnd < source.nstates:
        print(f"  warning: nbnd = {source.nbnd} < nstates = {source.nstates}; "
              "the band sum does not span the projector manifold, so every "
              "weight is an underestimate -- raise nbnd in the nscf")


def report_atom_order(cell, source) -> None:
    """Check that the structure and the atomic-projector atom order agree."""
    if source.atomic_orbitals is None:
        print("\n  atom order  source has no atomic-orbital labels")
        return
    from_cell = [str(site.specie) for site in cell]
    seen = {}
    for orbital in source.atomic_orbitals:
        seen.setdefault(orbital.atom, orbital.species)
    from_source = [seen[atom] for atom in sorted(seen)]
    verdict = "yes" if from_cell == from_source else "NO -- check the files!"
    print(f"\n  atom order  structure {from_cell}")
    print(f"              source    {from_source}    match: {verdict}")


def report_hr_dat_check(check) -> None:
    """Print the automatic H(R) comparison, if a file was present."""
    print("\n  H(R) check against the dumped _hr.dat")
    if check is None:
        print("    not performed (file missing)")
        return
    print(f"    source file       {check.path}")
    print(f"    max |dH|          {check.max_error:.3e} eV")
    print(f"    R vectors         {check.compared} of {check.total} "
          f"(interior of the k-mesh box)")
    print(f"    result            {'passed' if check.passed else 'MISMATCH'}")


def report_atomic_orbitals(source) -> None:
    """List native QE orbital labels and flag QE's wavefunction-index ``n``."""
    if source.atomic_orbitals is None:
        print("\n  atomic orbitals: none (frontier states are not atomic)")
        return
    print("\n  atomic projector rows (native QE labels)")
    print(f"  {'#':>3s}  {'atom':<5s} {'native name':<14s} "
          f"{'native shell':<12s} {'l':>2s} {'m':>2s}")
    for orbital in source.atomic_orbitals:
        print(f"  {orbital.index + 1:3d}  {orbital.atom_name:<5s} "
              f"{orbital.native_name:<14s} {orbital.native_shell:<12s}"
              f" {orbital.l:2d} {orbital.m:2d}")
    print(f"  note: {NATIVE_LABEL_NOTE}")


def report_orbital_selection(source, specs: Sequence[str]) -> list:
    """Print which source rows a list of orbital specs selects."""
    if source.atomic_orbitals is None:
        raise ValueError("orbital selection needs atomic-orbital labels")
    chosen = atomic_orbitals.select_atomic_orbitals(
        source.atomic_orbitals, specs)
    print(f"\norbital selection {list(specs)} -> {len(chosen)} rows")
    for atom, native_shell, members in atomic_orbitals.group_by_atom_shell(
            source.atomic_orbitals, chosen):
        first, last = members[0] + 1, members[-1] + 1
        span = f"{first}" if first == last else f"{first}-{last}"
        names = " ".join(
            source.atomic_orbitals[i].native_lm for i in members)
        print(f"  {atom:<5s} {native_shell:<12s} rows {span:<7s} {names}")
    return chosen


def report_orbital_blocks(source, specs: Sequence[str],
                          mu: float, kT: float) -> None:
    """Print n(R=0) and H(R=0) blocks for the selected source orbitals."""
    if source.atomic_orbitals is None:
        raise ValueError("orbital blocks need atomic-orbital labels")
    chosen = atomic_orbitals.select_atomic_orbitals(
        source.atomic_orbitals, specs)
    # Only the per-atom/shell diagonal blocks are printed.  Building the full
    # selected (or full norb) matrix was the main cost on the 168-orbital
    # LaTiO3/LaVO3/LuNiO3 cells; each block is a much smaller contraction.
    groups = list(atomic_orbitals.group_by_atom_shell(
        source.atomic_orbitals, chosen))
    occupation_blocks = {}
    hamiltonian_blocks = {}
    for atom, native_shell, members in groups:
        occupation_blocks[(atom, native_shell)] = (
            real_space.real_space_occupation(
                source, mu, kT, orbital_indices=members))
        hamiltonian_blocks[(atom, native_shell)] = (
            real_space.real_space_hamiltonian(
                source, orbital_indices=members))
    for title, blocks in (
            (f"n(R=0)   mu = {mu} eV, kT = {kT} eV", occupation_blocks),
            ("H(R=0)   [eV]", hamiltonian_blocks)):
        print(f"\n{title}")
        for atom, native_shell, members in groups:
            labels = [
                f"#{i + 1} {source.atomic_orbitals[i].native_name}"
                for i in members
            ]
            formatting.block(
                f"{atom} {native_shell}",
                blocks[(atom, native_shell)], labels)

    weight = source.weights[:, None] * source.spin_degeneracy
    projector_weight = (np.abs(source.projectors) ** 2).sum(axis=2)
    occupation_weight = real_space.fermi_dirac(
        source.energies, mu, kT)
    trace_n = float(np.sum(weight * occupation_weight * projector_weight))
    trace_h = float(np.sum(weight * source.energies * projector_weight))
    print(f"\n  traces over the full {source.nstates}-row array:"
          f"   n(R=0) {trace_n:.6f}"
          f"   H(R=0) {trace_h:.6f} eV")


def _print_fragment_levels(indices, eigenvalues, shells, per_shell,
                           selected_set=None):
    """Print fragment eigenstates with their shell weights; optionally mark."""
    header = (f"    {'#':>3s} {'E (eV)':>10s}"
              + "".join(f"{shell:>10s}" for shell in shells))
    if selected_set is not None:
        header += f" {'sel':>4s}"
    print(header)
    for column in indices:
        mark = ""
        if selected_set is not None:
            mark = f" {'*' if column in selected_set else '':>4s}"
        print(f"    {column + 1:3d} {eigenvalues[column]:10.4f}"
              + "".join(f"{per_shell[s, column]:10.3f}"
                        for s in range(len(shells)))
              + mark)


def report_fragment(fragment, show_hamiltonian: bool = True,
                    selected=None) -> None:
    """Neighbours, basis, Hamiltonian, diagonalisation and selection result."""
    if fragment.hamiltonian is None:
        raise ValueError("build the fragment Hamiltonian before reporting")
    if fragment.eigenvectors is None:
        raise ValueError("diagonalize the fragment before reporting")
    counts = fragments.composition(fragment.neighbours)
    summary = "  ".join(f"{count} x {species}" for species, count in counts.items())
    print(f"\n{'=' * 72}")
    print(f"fragment origin {fragment.origin}   "
          f"{len(fragment.neighbours)} neighbours ({summary})   "
          f"radius {fragment.radius:.3f} A")
    print(f"  sub-diagonalising {list(fragment.orbital_selection)}")
    for neighbour in fragment.neighbours:
        print(f"    {neighbour.name:<5s} site {neighbour.site}  "
              f"R{neighbour.image}  {neighbour.distance:.4f} A")

    print(f"\n  fragment basis   ({fragment.size} states)")
    for number, state in enumerate(fragment.basis_states, start=1):
        print(f"    {number:3d}   {state.label}")

    if show_hamiltonian:
        print(f"\n  fragment Hamiltonian, before   ({fragment.size} states, eV)")
        formatting.matrix(
            "H_fragment", fragment.hamiltonian, per_strip=8, decimals=3)

    shells, per_shell = fragment_model.shell_weights(
        fragment.basis_states, fragment.eigenvectors)
    selected_set = None
    if selected is not None:
        selected = tuple(int(index) for index in selected)
        for index in selected:
            if not 0 <= index < fragment.size:
                raise ValueError(
                    f"selected state {index + 1} out of range for "
                    f"{fragment.size} fragment eigenstates")
        selected_set = set(selected)
    print(f"\n  after sub-diagonalisation   ({fragment.size} eigenstates, eV)")
    _print_fragment_levels(
        range(fragment.size), fragment.eigenvalues, shells, per_shell,
        selected_set=selected_set)
    if selected_set is not None:
        print(f"\n  states respecting selection rules   "
              f"({len(selected)} selected):")
        if selected:
            _print_fragment_levels(
                selected, fragment.eigenvalues, shells, per_shell)
        else:
            print("    none")

    residual = np.linalg.norm(
        fragment.hamiltonian @ fragment.eigenvectors
        - fragment.eigenvectors * fragment.eigenvalues
    )
    norm_error = np.abs(
        (np.abs(fragment.eigenvectors) ** 2).sum(axis=0) - 1.0).max()
    print(f"\n  checks   max|H - H^dag| = "
          f"{np.abs(fragment.hamiltonian - fragment.hamiltonian.conj().T).max():.1e}"
          f"   ||H V - V E|| = {residual:.1e}"
          f"   max|sum_mu |c|^2 - 1| = {norm_error:.1e}")


def report_frontier(result, selected, columns, mu: float, kT: float,
                    overlap=None, title: str = "after the Loewdin rotation") -> None:
    """Overlap, Loewdin quality, Hloc and n_occ of the frontier result."""
    hloc = result.real_space_hamiltonian()
    nocc = result.real_space_occupation(mu, kT)
    size = columns.shape[2]
    origins = result.metadata.fragment_origins

    print(f"\n{'=' * 72}")
    print(f"frontier model   {len(origins)} origins, {size} states"
          f"   {title}")
    print(f"  selected fragment indices: {list(selected)}")
    if overlap is not None:
        values = np.linalg.eigvalsh(0.5 * (overlap + overlap.conj().T))
        print(f"\n  overlap S of the {size} states, before Loewdin:"
              f"  eigenvalues {values.min():.4f} .. {values.max():.4f}"
              f"   max|S - 1| = {np.abs(overlap - np.eye(size)).max():.4f}")
    gram = np.einsum("kma,kmb->kab", columns.conj(), columns)
    print(f"  after Loewdin, at every k:  max|U^dag U - I| = "
          f"{np.abs(gram - np.eye(size)).max():.1e}")

    start = 0
    slices = []
    for origin, chosen in zip(origins, selected):
        slices.append((origin, start, start + len(chosen)))
        start += len(chosen)
    for origin, start, stop in slices:
        labels = list(result.state_labels[start:stop])
        block = list(range(start, stop))
        formatting.block(
            f"{origin} Hloc [eV]", hloc[np.ix_(block, block)], labels)
    for origin, start, stop in slices:
        labels = list(result.state_labels[start:stop])
        block = list(range(start, stop))
        formatting.block(
            f"{origin} n_occ", nocc[np.ix_(block, block)], labels, trace=True)

    print(f"\n  checks:  max|Hloc - Hloc^dag| = "
          f"{np.abs(hloc - hloc.conj().T).max():.1e}"
          f"   max|n_occ - n_occ^dag| = "
          f"{np.abs(nocc - nocc.conj().T).max():.1e}"
          f"   total electrons in the model = {np.trace(nocc).real:.4f}")
