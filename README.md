# frontalier

Hello world, I am wannierizing!

Tools to read a Quantum ESPRESSO or Wannier90 *state source*, build local
frontier states from chemical fragments, analyse their DOS/PDOS/COHP, and
write the resulting states and effective Hamiltonian back to disk.  One module,
one job; the numerical modules do not print.

## Install

```bash
conda activate pymatgen_env
pip install -e .                 # or: pip install -e ".[test]"
```

Python >= 3.8, `numpy`, `pandas`, `pymatgen`, `matplotlib` (see
`requirements.txt`).

## Main API

```python
from frontalier import StateBuilder, StateSource, StateResult
from frontalier.state_selector import (
    ByCharacter, Chain, DirectIndex, EnergyWindow,
)
```

`StateSource` reads a QE ortho-atomic dump (`.kpt/.eig/.amn`) or a square
Wannier90 run (`.eig/.win/_u.mat` plus explicit Wannier orbital labels).
`StateSource` builds `H(R)` from the band energies and projectors;
`builder.check_hr_dat()` performs the explicit comparison against
`<source_seed>_hr.dat` when that file exists.

`StateBuilder` is an explicit, staged helper: the material script calls each
stage in order, so the chemistry and physics remain visible:

```python
from frontalier import plots, reports, spectral_analysis
from frontalier.state_builder import StateBuilder
from frontalier.state_selector import DirectIndex

builder = StateBuilder(
    source_seed="NiO/wannier_comparison/nio",
    geometry="NiO/wannier_comparison/nio.2.nscf.in",
    fragment_origins=["Ni1", "Ni2"],
    fragment_radius=2.3,
    fragment_orbitals=["Ni 3d", "O 2p"],
)
source = builder.read_source(spin_degeneracy=2)
hr_check = builder.check_hr_dat()

mu = 14.5257
dos = spectral_analysis.build_pdos(
    source, mu=mu, pdos_groups=["Ni 3d", "O 2p"], sigma=0.08)
grid = dos["energy"].to_numpy() + mu
cohp = spectral_analysis.build_cohp(
    source, mu=mu, cohp_pairs=[("Ni 3d", "O 2p")], sigma=0.08, grid=grid)

fragments = builder.detect_fragments()
fragments = builder.build_fragment_hamiltonians()
fragments = builder.diagonalize_fragments()
selected = builder.select_states(DirectIndex([-5, -4, -3, -2, -1]))

raw_columns = builder.reembed(selected)
columns = builder.lowdin(raw_columns)
result = builder.make_result(columns, selected)
paths = result.write()        # .kpt .eig .amn _hr.dat + frontier metadata .json
```

An optional band window is explicit too:

```python
if WINDOW is not None:
    columns = builder.project_bands(columns, WINDOW)
    columns = builder.lowdin_window(columns)    # additional per-k Loewdin
```

Selection is passed explicitly to `builder.select_states(...)` and is
composable.  A selector has the signature
`selector(fragment, candidates) -> indices`; candidates start as every
fragment eigenstate and each step of a `Chain` receives the survivors:

```python
from frontalier.state_selector import ByCharacter, Chain, DirectIndex

# Keep states with at least 0.4 Fe 3d character, then take the top five.
selection = Chain(
    ByCharacter(("Fe 3d",), min_weight=0.4),
    DirectIndex([-5, -4, -3, -2, -1]),
)
```

Built-ins are `DirectIndex`, `ByCharacter` and `EnergyWindow`; variable state
counts per origin and user-supplied state names are allowed.  Note that QE's
`.amn` header `n` is a pseudopotential wavefunction index, not a chemical
principal quantum number: selection uses species + angular momentum
(`"Fe 3d"`, `"O 2p"`, optionally `"Fe1 3d"`), and reports show the native QE
labels alongside a warning.

The result object `P_new = P_source U` is reloadable as a `StateSource`.  Its
`.kpt/.eig/.amn/_hr.dat` files and `<result_seed>.json` metadata are written
only when no output exists; pass `force=True` (or set `FORCE_RESULT = True` in
a driver) to overwrite.  The JSON contains frontier-generation metadata only.

## Spectra and PDOS/COHP

```python
dos = spectral_analysis.build_pdos(
    source, mu, ["Ni 3d", "O 2p"], sigma=DOS_SIGMA)
grid = dos["energy"].to_numpy() + mu
cohp = spectral_analysis.build_cohp(
    source, mu, [("Ni 3d", "O 2p")], sigma=DOS_SIGMA, grid=grid)

frontier_data = spectral_analysis.frontier_spectra(
    source, fragments, selected, raw_columns, columns, result,
    mu=mu, grid=grid, sigma=DOS_SIGMA, windowed=WINDOW is not None)

plots.plot_pdos(dos, f"{PLOT_DIR}/ortho_dos_pdos.png", "ortho")
plots.plot_cohp(cohp, f"{PLOT_DIR}/ortho_cohp.png", "ortho")
plots.plot_levels(dos, frontier_data["levels"], "...", "ortho")
plots.plot_dressed(frontier_data["dressed"], "...", "ortho")
plots.plot_frontier(frontier_data["frontier"], "...", "ortho",
                    window_frame=frontier_data.get("frontier_window"),
                    window=WINDOW)
```

PDOS groups can be simple shell specs or `PdosGroup(label, selections)` objects
for summing several shells.  `pdos.DEFAULT_VALENCE_SHELLS` provides fallback
element shells when `pdos_groups=None`.  COHP pairs are always explicit.
`build_pdos` returns `energy`, `total` and the PDOS groups; `build_cohp` returns
`-COHP` and `| icohp` columns; `frontier_spectra` returns `dressed`, `levels`,
`frontier` and (when windowed) `frontier_window`.

## Drivers and reports

The material scripts live with the calculation, e.g. `NiO/run_nloc.py` and
`NiO/run_nloc_wannier.py`.  They are plain top-level pipelines: initialize
`StateBuilder`, read the source, check H(R), build/plot PDOS and COHP, detect
and diagonalize fragments, select states, re-embed/Loewdin, window/re-Loewdin,
write the result, and plot the frontier spectra.  There is no `main()` wrapper
and no hidden shared runner; the settings block above the `RUN THE PIPELINE`
marker is what the integration tests read.  Human-readable reports live in
`frontalier.reports`; plotting helpers live in `frontalier.plots`.

## Performance and timing

Every heavy step is timed.  `FRONTALIER_QUIET=1` still prints stage banners
and the final `timing summary` but suppresses the per-call lines; nested
timings are shown during the run but only top-level stages enter the summary,
so the total reflects wall-clock time.  A profiling note for the 3d/4d oxides
is in `docs/performance.md`.

## Test

```bash
conda activate pymatgen_env
pytest
```

Tests are split into `tests/unit/frontalier/` (synthetic structures and
projector sets, no calculation data) and `tests/integration/frontalier/`
(the regression suite).  Both mirror the `src/frontalier/` module structure,
including the `state_builder` package.  The integration suite covers KCuF3
(1 fragment), NiO (2 fragments), and LaTiO3 (4 fragments), reads its settings
from each material's `run_nloc.py`, and checks fragment extraction, fragment
Hamiltonian/diagonalisation, re-embedding, per-k Löwdin, band filtering,
selection composition/variable counts, result writing and reload, and explicit
PDOS/COHP groups.  Shared material fixtures live in
`tests/integration/conftest.py`.

The integration data lives outside the repository.  Point `FRONTALIER_DATA` at
the folder containing `KCuF3/`, `NiO/`, and `LaTiO3/` (by default it is the
project root); otherwise those tests are skipped.
