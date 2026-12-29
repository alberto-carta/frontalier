"""
Drawing helpers, and nothing else.

The data lives in `frontalier.spectral_frames`; the figures live in the driver
scripts.
What is left here is the boilerplate nobody should have to retype: an axes
stack on the energy axis, the E - E_F furniture, a loop that plots the columns
of a frame, and the file saver.

    figure, (top, bottom) = plots.panel(2, height=6.6)
    plots.draw(top, data["dos"], background="total")
    plots.decorate(top, "states / eV / cell", "total DOS", tag="ortho")
    plots.save(figure, f"{PLOT_DIR}/ortho_dos.png")
"""

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

FONT = 9


def _title(title, tag):
    return f"{title}   [{tag}]" if tag else title


def _save(figure, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=150)
    plt.close(figure)
    return path


# ---------------------------------------------------------------------------
#  the helpers a driver actually uses
# ---------------------------------------------------------------------------

def panel(count=1, height=4.2, width=7.0, sharex=True, ratios=None):
    """A figure and its axes, stacked vertically and sharing energy."""
    figure, axes = plt.subplots(
        count, 1, figsize=(width, height), sharex=sharex, squeeze=False,
        gridspec_kw={"height_ratios": ratios} if ratios else None)
    return figure, [row[0] for row in axes]


def decorate(ax, ylabel=None, title=None, tag="", xlabel=False, limits=None,
             fermi=True, line=True):
    """The E - E_F furniture of a panel: lines, grid, labels.

    `line` draws the vertical mark at E_F and its label.  On a COHP panel the
    axis is already E - E_F, so the mark at zero adds nothing to the ticks and
    is left out.
    """
    if line:
        ax.axvline(0.0, color="0.25", lw=1.0, zorder=0)
    ax.axhline(0.0, color="0.8", lw=0.8, zorder=0)
    if xlabel:
        ax.set_xlabel(r"$E - E_F$  (eV)", fontsize=FONT)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=FONT)
    if title:
        ax.set_title(_title(title, tag), fontsize=10)
    ax.grid(True, alpha=0.25, lw=0.6)
    ax.tick_params(labelsize=8)
    if fermi and line:
        ax.annotate(r"$E_F$", xy=(0.0, 0.97), xycoords=("data", "axes fraction"),
                    xytext=(-5, 0), textcoords="offset points", ha="right",
                    va="top", fontsize=8, color="0.25")
    if limits is not None:
        ax.set_xlim(*limits)
    return ax


def draw(ax, data, columns=None, labels=None, colors=None, widths=None,
         fill=(), background=None, sticks=None, normalize=None,
         nonnegative=True):
    """Draw columns of a frame from `frontalier.spectral_frames` against energy.

    data        a frame with an "energy" column
    columns     the columns to draw (default: every column but energy/band)
    background  column drawn as a grey area behind the curves
    fill        columns drawn as a filled curve
    sticks      [(energies, colour), ...] vertical marks, e.g. the levels
    normalize   divide every curve by this number (e.g. len(origins))
    """
    energy = data["energy"].to_numpy()
    # "energy" is the axis, not a curve: drop it even when a driver lists it
    columns = [name for name in (data.columns if columns is None else columns)
               if name not in ("energy", "band")]
    labels = list(columns if labels is None else labels)
    colors = list(colors or [f"C{index}" for index in range(len(columns))])
    widths = list(widths or [1.5] * len(columns))

    peak = 0.0
    if background is not None:
        curve = data[background].to_numpy()
        curve = curve / normalize if normalize else curve
        peak = float(np.max(curve))
        ax.fill_between(energy, curve, color="0.88", lw=0, zorder=1,
                        label=background)
        ax.plot(energy, curve, color="0.45", lw=0.8, zorder=2)

    for column, label, colour, width in zip(columns, labels, colors, widths):
        curve = data[column].to_numpy()
        curve = curve / normalize if normalize else curve
        peak = max(peak, float(np.max(curve)))
        if column in fill:
            ax.fill_between(energy, curve, color=colour, alpha=0.25, lw=0,
                            zorder=3)
        ax.plot(energy, curve, color=colour, lw=width, zorder=4, label=label)

    for values, colour in sticks or ():
        ax.vlines(np.asarray(values), 0.0, 0.07 * peak, color=colour, lw=1.6,
                  zorder=5)
    ax.legend(fontsize=8, frameon=False, loc="upper left")
    ax.set_xlim(energy[0], energy[-1])
    if nonnegative:
        ax.set_ylim(bottom=0.0)
    return ax
    return ax


def save(figure, path):
    """Save a figure built by a driver and return the path."""
    return _save(figure, path)


# ---------------------------------------------------------------------------
#  small, explicit figure recipes used by the material scripts
# ---------------------------------------------------------------------------

def plot_pdos(frame, path, tag="ortho"):
    """Total DOS and the requested PDOS groups."""
    figure, (ax,) = panel(1, height=4.2)
    draw(ax, frame, background="total")
    decorate(ax, "states / eV / cell", "total and projected DOS", tag,
             xlabel=True)
    return save(figure, path)


def plot_cohp(frame, path, tag="ortho"):
    """-COHP and -ICOHP for the requested pair(s)."""
    integrals = [name for name in frame.columns if name.endswith("| icohp")]
    curves = [name for name in frame.columns if name not in integrals]
    figure, (top, bottom) = panel(2, height=5.8, ratios=[2.2, 1.0])
    draw(top, frame, columns=curves, nonnegative=False)
    decorate(top, "-COHP  (eV,  bonding > 0)",
             "COHP, total for each pair", tag, line=False)
    draw(bottom, frame, columns=integrals, nonnegative=False)
    decorate(bottom, "-ICOHP  (eV)", tag=tag, xlabel=True, line=False)
    return save(figure, path)


def plot_dressed(frame, path, tag="ortho"):
    """DOS of the dressed fragment groups."""
    figure, (ax,) = panel(1, height=4.2)
    draw(ax, frame)
    decorate(ax, "states / eV / fragment",
             "dressed states after sub-diagonalisation", tag, xlabel=True)
    return save(figure, path)


def plot_levels(pdos_frame, levels_frame, path, tag="ortho"):
    """Projected DOS on top, the sub-diagonalised levels below."""
    figure, (top, bottom) = panel(2, height=6.6)
    draw(top, pdos_frame, background="total")
    decorate(top, "states / eV / cell", "total and projected DOS", tag)
    draw(bottom, levels_frame, background="total")
    decorate(bottom, "states / eV / cell",
             "the sub-diagonalised levels", tag, xlabel=True)
    return save(figure, path)


def plot_frontier(frame, path, tag="ortho", window_frame=None, window=None):
    """Frontier state DOS and, optionally, the band-window comparison."""
    figure, (ax,) = panel(1, height=4.4)
    draw(ax, frame, background="total",
         columns=[name for name in frame.columns
                  if name not in ("energy", "total")])
    decorate(ax, "states / eV / cell",
             "frontier states after Loewdin, over the total DOS", tag,
             xlabel=True)
    paths = [save(figure, path)]
    if window_frame is not None and window is not None:
        figure, (top, bottom) = panel(2, height=7.6)
        panels = (
            (top, frame, "no window", False),
            (bottom, window_frame,
             f"restricted to {window[0]:.2f} .. {window[1]:.2f} eV (absolute)",
             True),
        )
        for ax, data, title, xlabel in panels:
            draw(ax, data, background="total",
                 columns=[name for name in data.columns
                          if name not in ("energy", "total")])
            decorate(ax, "states / eV / cell", title, tag, xlabel=xlabel)
        window_path = (path.replace(".png", "_window.png")
                       if path.endswith(".png") else path + "_window.png")
        paths.append(save(figure, window_path))
    return paths
