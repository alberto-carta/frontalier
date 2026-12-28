# frontalier

Hello world, I am wannierizing!

Small tools to read a Quantum ESPRESSO / wannier90 dump and build local frontier
models from it: projectors out of a `.amn` or a `_u.mat`, $n(R)$ and $H(R)$, the
coordination fragments and their sub-diagonalisation, the occupation matrices,
and DOS / PDOS / COHP.  One module, one job; the numerics never print.

## Install

```bash
conda activate pymatgen_env
pip install -e .                 # or: pip install -e ".[test]"
```

Python >= 3.8, `numpy`, `pandas`, `pymatgen`, `matplotlib` (see
`requirements.txt`).

## Use

```python
from frontalier import local_model, qe_dump, structure
```

The scripts that drive the library live with the calculation they analyse, e.g.
`NiO/run_nloc.py` (a projwfc dump), `NiO/run_nloc_wannier.py` (a wannier90 run)
and `NiO/check_wannier.py` (two runs, compared).

## Test

```bash
conda activate pymatgen_env
pytest
```

Tests are split into `tests/unit/frontalier/` (synthetic structures and
projector dumps, no calculation data) and `tests/integration/frontalier/`
(the regression suite).  Both mirror the `src/frontalier/` modules; test files
and names identify the module and step under test.

The integration suite covers KCuF3 (1 fragment), NiO (2 fragments), and LaTiO3
(4 fragments).  It reads the settings from each material's `run_nloc.py` and
checks fragment extraction, the fragment Hamiltonian and diagonalisation,
re-embedding, per-k Löwdin, and the optional band filter.  Shared material
fixtures live in `tests/integration/conftest.py`.

The integration data lives outside the repository.  Point `FRONTALIER_DATA` at
the folder containing `KCuF3/`, `NiO/`, and `LaTiO3/` (by default it is the
project root); otherwise those tests are skipped.  `FRONTALIER_QUIET=1`
silences timing output during the run.
