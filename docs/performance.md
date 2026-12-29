# Performance notes: LaTiO3, LaVO3 and LuNiO3

Measurements from the explicit top-level material pipeline (`StateBuilder` stages →
reports/spectra → figures).  They were taken with

```bash
FRONTALIER_QUIET=1 python run_nloc.py    # with WRITE_RESULT=False
```

`PRINT_FRAGMENT_HAMILTONIAN` was set to `False` to keep the output readable;
figure generation was included.  Result writing was excluded because it is a
small, fixed I/O step per run.

The timing summary records **top-level** stages only; nested timings are printed
but not double-counted.  Historical `run_nloc.out` summaries counted nested
stages (the `spectra` parent and its children), so their totals are useful for
identifying stages, not as wall-clock times.

## Whole-run comparison

| material | historical summary | current measured summary | current wall time |
|---|---:|---:|---:|
| LaTiO3 | 174.82 s | 111.68 s | 122.98 s |
| LaVO3 | 206.94 s | 118.78 s | 129.44 s |
| LuNiO3 | 204.90 s | 82.79 s | 92.34 s |

The historical totals overcount nested stages, so the percentage is not a pure
speed-up.  Matched-stage comparisons are more informative:

* the old `n(R=0)`/`H(R=0)` report took 24–56 s; selected per-atom-shell blocks
  and direct traces now take 2–7 s (and the measured LaTiO3/LaVO3 runs still
  predate the final per-atom grouping, which removes the merged all-O block);
* the old spectral block took 49–57 s; after sharing state spectra and
  multi-curve Gaussian broadening it is 17–27 s including COHP;
* the H(R) check is 18–29 s with the current readers (36–42 s in the old logs);
* source parsing is 20–28 s, dominated by the 0.5 GB LaTiO3 `.amn` and the
  0.3 GB LaVO3/LuNiO3 `.amn` text files.

Run-to-run variation from disk cache and CPU load is visible (for example
LaTiO3 total 96–112 s in repeated runs), so treat individual seconds as
indicative and use the stage shares for prioritisation.

## Current stage breakdown (measured runs)

| stage | LaTiO3 | LaVO3 | LuNiO3 |
|---|---:|---:|---:|
| read `.kpt/.eig/.amn` | 22.55 s | 23.18 s | 19.98 s |
| auto H(R) check against `_hr.dat` | 28.64 s | 26.27 s | 18.40 s |
| orbital selection + blocks report | 6.86 s | 5.59 s | 2.08 s |
| fragment H(R) blocks (4 origins) | 8.90 s | 9.98 s | 7.15 s |
| total DOS + PDOS | 4.22 s | 4.07 s | 5.03 s |
| dressed fragment states + multiplets | 13.80 s | 11.20 s | 18.87 s |
| frontier states (pre-filter + window) | 4.43 s | 5.27 s | 2.23 s |
| COHP | 11.53 s | 24.79 s | 3.67 s |
| figures | 9.32 s | 7.13 s | 2.90 s |
| **top-level total** | **111.68 s** | **118.78 s** | **82.79 s** |

After these measurements, two further changes reduce the fragment column:
`build_fragment_hamiltonian` now computes H(k) once per fragment and Fourier
transforms it to every offset (measured fragment blocks were 7–10 s before),
and orbital-block reports group by atom index rather than QE's repeated atom
label.

## What is actually expensive

### 1. Input parsing and the H(R) check

The `.amn` files are 8.2M rows (511 MB) for LaTiO3 and 5–7M rows for
LaVO3/LuNiO3.  `np.loadtxt` took ~60 s on LaTiO3; the pandas C parser in
`projector_io._load_amn_table` takes ~16–28 s.  The header reader stops at the
first data line; scanning the whole 8M-row body for labels was a large hidden
cost.

The auto H(R) check reads the written `_hr.dat` (up to 330 MB / 6.9M records)
and contracts
$H(k)=\sum_b \varepsilon_{kb} P_{kb}P_{kb}^\dagger$ for all 168 orbitals:
245 × 200 × 168² ≈ 1.4 billion complex multiply-adds.  It is verification, not
construction.  Set `CHECK_HR_DAT = False` in the script for iterative runs and keep the
explicit `builder.check_hr_dat()` call for final validation.  The written result is
reloaded/checked cheaply because it has only 10–20 states.

### 2. Gaussian broadening and state-resolved spectra

Before optimisation, a cProfile of the NiO driver showed 39.8 s in spectra, of
which 34.5 s was `_broaden`: every state, group and COHP curve rebuilt the same
Gaussian exponentials over `(energy grid × k points)`.  The current code:

* uses one `_broaden_many` pass per set of curves (`spectral._broaden_many`);
* computes all fragment state spectra in one pass across origins;
* combines the pre-filter and windowed frontier states into one broadening
  pass;
* computes COHP shares with one `cohp_curves` pass instead of rebuilding the
  weights for every group.

NiO spectral analysis is now ~1.7 s in the integration test.  Dressed
fragment states remain the largest spectral item on LuNiO3 (18.9 s for four
origins × 23 fragment states); COHP is sensitive to the number of bands,
orbitals and energy-grid points and ranges from 3.7 s to 24.8 s across the
materials.

### 3. Full H(k) and real-space matrices

`real_space.k_space_operator` and `to_real_space` use batched `np.matmul`
(BLAS) instead of three-index `einsum`; `spectral.band_weights` is a batched
matmul too.  Reports never build the full `(norb × norb)` H(R=0)/n(R=0)
matrices unless asked: `report_orbital_blocks` builds only the printed
atom/shell blocks and computes the full-array traces directly from the
projector weights.  The H(R) check is the one remaining deliberate full
contraction.

### 4. Fragment H(R) blocks

The fragment basis has 23 states but only ~14 unique orbital rows.  Building
H(k) once for those rows and Fourier-transforming to the offsets is much
cheaper than calling `real_space_hamiltonian` once per offset, which rebuilt
the same H(k).  The fragment diagonalisation itself is negligible (<0.01 s).

### 5. Figures

Figures take 3–9 s and scale with the number of frontier curves (LuNiO3 has
8 origins × 5 states) and with the window comparison panel.  They are not
part of the numerical construction; if a run is for data only, skip
`figures` (or plot only the summed frontier DOS) rather than optimising the
physics code.

## What is *not* critical

* Chemical-potential root finding: 0.02–0.1 s.
* Fragment diagonalisation, Loewdin rotations and overlap construction:
  seconds at most, and much smaller than I/O.
* Structure parsing: ~0.01 s.
* Result writing: small files (few MB or less for 10–20 states) and vectorised
  `.amn`/`_hr.dat` output; the `.amn` loop was replaced by `np.savetxt`.

## Practical guidance

* For exploratory runs set `CHECK_HR_DAT = False`; validate final runs with
  the explicit `builder.check_hr_dat()` call.
* Keep `WRITE_RESULT` at the end of a run: it writes the `.kpt/.eig/.amn`,
  `_hr.dat` and JSON metadata, which are much smaller than the source dump.
* Prefer explicit PDOS groups and one or a few explicit COHP pairs; COHP cost
  grows with the number of pairs and with the energy grid.
* Avoid recomputing state spectra for the same columns; `frontier_spectra`
  shares them between groups and multiplets.
