"""Spectral frames built explicitly from a source and a frontier model.

The material scripts call these functions in the order they want to inspect:

    dos = build_pdos(source, mu, PDOS_GROUPS, sigma=DOS_SIGMA)
    grid = dos["energy"].to_numpy() + mu
    cohp = build_cohp(source, mu, COHP_PAIRS, sigma=DOS_SIGMA, grid=grid)
    ...
    spectra = frontier_spectra(
        source, fragments, selected, raw_columns, columns, result,
        mu=mu, grid=grid, sigma=DOS_SIGMA, windowed=WINDOW is not None)

The numbers are returned as DataFrames; printing and plotting belong to the
scripts/reports/plots.  Gaussian broadening is done in one pass per set of
curves, and state spectra are shared between dressed groups and multiplets.
"""

import numpy as np

from . import fragment_model, pdos, spectral, spectral_frames, timing


def _multiplets(levels: np.ndarray, tolerance: float = 0.05):
    """Group nearly degenerate levels, lowest first."""
    groups = []
    for position in np.argsort(levels):
        if groups and abs(levels[position] - levels[groups[-1][0]]) < tolerance:
            groups[-1].append(position)
        else:
            groups.append([position])
    return groups


def _spectrum_window(source, mu, below, above, rows=(), margin=0.6,
                     threshold=0.25):
    """Widen the plotting window to include every strongly projected band."""
    if not len(rows):
        return below, above
    weight = (np.abs(source.projectors[:, :, list(rows)]) ** 2).sum(axis=2)
    mask = weight > threshold
    if mask.any():
        energies = source.energies[mask]
        below = max(below, float(mu - energies.min()) + margin)
        above = max(above, float(energies.max() - mu) + margin)
    return below, above


def build_pdos(source, mu: float, pdos_groups, sigma: float,
               below: float = 8.0, above: float = 4.0,
               step: float = 0.01):
    """Total DOS and the explicitly requested PDOS groups."""
    resolved = pdos.resolve_pdos_groups(source, pdos_groups)
    rows = sorted({row for group in resolved for row in group.rows})
    with timing.timed("spectra: projectors -> PDOS"):
        below, above = _spectrum_window(source, mu, below, above, rows)
        grid = spectral_frames.energy_grid(mu, below, above, step)
        total, group_curves = spectral.dos_and_projected_groups(
            source, grid, sigma, [group.rows for group in resolved])
    curves = {group.label: curve
              for group, curve in zip(resolved, group_curves)}
    return spectral_frames.from_curves(grid, mu, curves, total=total)


def build_cohp(source, mu: float, cohp_pairs, sigma: float, grid=None,
               below: float = 8.0, above: float = 4.0,
               step: float = 0.01):
    """-COHP and its running integral for explicit orbital pairs.

    ``grid`` is an optional absolute-energy grid; pass the PDOS grid so the
    two panels share exactly the same energy axis and smearing.
    """
    resolved = pdos.resolve_cohp_pairs(source, cohp_pairs)
    if not resolved:
        raise ValueError("at least one explicit COHP pair is required")
    with timing.timed("spectra: projectors -> COHP"):
        if grid is None:
            rows = sorted({
                row for pair in resolved
                for row in pair.left_rows + pair.right_rows})
            below, above = _spectrum_window(source, mu, below, above, rows)
            grid = spectral_frames.energy_grid(mu, below, above, step)
        curves = {}
        for pair in resolved:
            cohp = spectral.cohp(
                source, grid, sigma, pair.left_rows, pair.right_rows)
            curves[pair.label] = -cohp
    frame = spectral_frames.from_curves(grid, mu, curves)
    for name, curve in curves.items():
        frame[f"{name} | icohp"] = spectral.running_integral(grid, curve)
    return frame


def _dressed_columns_data(source, fragment, selected, grouping):
    """Orthonormal columns and the AB/B/ligand group split for one origin."""
    all_columns = fragment_model.reembed_columns(
        fragment.basis_states, fragment.eigenvectors,
        range(fragment.size), source.kfrac, source.norb,
    )
    all_columns = spectral.orthonormalize_columns(all_columns)
    groups = fragment_model.partition_fragment(fragment, selected, grouping)
    return {
        "groups": groups,
        "columns": all_columns,
    }


def _group_names(grouping, first_groups):
    if grouping == "frontier":
        return [f"AB ({len(first_groups[0])} states)",
                f"rest ({len(first_groups[1])} states)"]
    count = len(first_groups[0])
    return [f"AB ({count} most d-like)", f"B (the next {count})",
            "remaining ligand"]


def _sum_group_curve(dressed_data, group_position, members=None):
    """Sum one group (or a multiplet inside it) over all origins.

    ``groups`` store the actual fragment-eigenstate indices in file order;
    ``members`` are positions inside that group, so they must be mapped through
    the group indices before indexing the all-state spectra.  Indexing the
    spectra directly with group positions silently shows the lowest fragment
    states instead of the selected AB/B states.
    """
    curve = None
    for data in dressed_data:
        if group_position >= len(data["groups"]):
            continue
        group = data["groups"][group_position]
        if members is None:
            chosen = list(group)
        else:
            chosen = [group[m] for m in members if m < len(group)]
        if not chosen:
            continue
        block = data["spectra"][chosen].sum(axis=0)
        curve = block if curve is None else curve + block
    if curve is None:
        return np.zeros(dressed_data[0]["spectra"].shape[1])
    return curve


def _dressed_curves(dressed_data, group_names):
    return {
        name: _sum_group_curve(dressed_data, position)
        for position, name in enumerate(group_names)
        if any(position < len(data["groups"]) for data in dressed_data)
    }


def _multiplet_entries(fragments, selected, grouping):
    first = fragments[0]
    first_groups = fragment_model.partition_fragment(
        first, selected[0], grouping)
    if grouping == "frontier":
        tags = ["AB", "rest"]
        positions = ((0, True), (1, False))
    else:
        tags = ["AB", "B"]
        positions = ((0, True), (1, True))
    entries = []
    for position, resolve in positions:
        if position >= len(first_groups):
            continue
        levels = first.eigenvalues[list(first_groups[position])]
        parts = _multiplets(levels) if resolve else [list(range(len(levels)))]
        for members in parts:
            label = (f"{tags[position]} {levels[members].mean():6.2f} eV"
                     f" ({len(members)} states)")
            entries.append((position, members, label))
    return entries


def frontier_spectra(source, fragments, selected, raw_columns, columns,
                     result, mu: float, grid, sigma: float,
                     grouping: str = "hybridisation",
                     windowed: bool = False):
    """Dressed, multiplet and frontier spectra for the final model.

    ``raw_columns`` is after the first Loewdin and ``columns`` after the
    optional band window; when ``windowed`` is False they are the same array.
    """
    total = spectral.dos(source, grid, sigma)

    with timing.timed("spectra: dressed fragment states"):
        dressed_data = [
            _dressed_columns_data(source, fragment, chosen, grouping)
            for fragment, chosen in zip(fragments, selected)
        ]
        combined_columns = np.concatenate(
            [data["columns"] for data in dressed_data], axis=2)
        combined_spectra = spectral.state_dos(
            source, grid, sigma, combined_columns)
        start = 0
        for item in dressed_data:
            stop = start + item["columns"].shape[2]
            item["spectra"] = combined_spectra[start:stop]
            start = stop
        first_groups = dressed_data[0]["groups"]
        names = _group_names(grouping, first_groups)
        dressed = spectral_frames.from_curves(
            grid, mu, _dressed_curves(dressed_data, names))

    with timing.timed("spectra: multiplet levels"):
        entries = _multiplet_entries(fragments, selected, grouping)
        level_curves = {
            label: _sum_group_curve(dressed_data, position, members)
            for position, members, label in entries
        }
        levels = spectral_frames.from_curves(
            grid, mu, level_curves, total=total)

    with timing.timed("spectra: frontier states"):
        blocks = [raw_columns]
        if windowed:
            blocks.append(columns)
        all_spectra = spectral.state_dos(
            source, grid, sigma, np.concatenate(blocks, axis=2))
        n_frontier = raw_columns.shape[2]

        def state_frame(spectra):
            curves = {
                label: spectra[index]
                for index, label in enumerate(result.state_labels)
            }
            frame = spectral_frames.from_curves(
                grid, mu, curves, total=total)
            frame["sum"] = spectra.sum(axis=0)
            return frame

        frontier = state_frame(all_spectra[:n_frontier])
        frontier_window = (
            state_frame(all_spectra[n_frontier:]) if windowed else None)

    spectra = {
        "dressed": dressed,
        "levels": levels,
        "frontier": frontier,
    }
    if frontier_window is not None:
        spectra["frontier_window"] = frontier_window
    return spectra
