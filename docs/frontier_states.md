# Extracting the frontier (AB) states

*Working note. The code is the reference: `src/frontalier/state_builder/`,
`src/frontalier/fragment_model.py`, `src/frontalier/reports.py` and
`src/frontalier/spectral_analysis.py`. Numbers quoted below come from
`NiO/WANNIER_NOTES.md` (pd-square Wannierisation) and
`tests/integration/frontalier/`.*

---

## 0. The short version

The AB states are **not** read off the band structure, and there is no band
window that guarantees them. They are obtained in three moves:

1. **Real space** — grow a cluster (one transition metal + its ligand shell),
   build its Hamiltonian from $H(R)$, diagonalise it, keep the `count` highest
   eigenstates. Those are the antibonding partners of the metal $d$ shell.
2. **Momentum space** — rewrite those cluster eigenvectors as $U(k)$, so they
   can be contracted with the crystal projectors.
3. **Orthonormalise at every $k$** — the clusters of different metal atoms share
   ligands and therefore overlap; a Löwdin rotation inside each $k$ turns the
   set into a true projector, and only then are $H_{loc}$ and $n_{occ}$
   meaningful.

```mermaid
flowchart TD
    A["StateSource<br/>kfrac, weights, energies, projectors"] --> B["coordination_shell<br/>neighbours + cell images R"]
    B --> C["build_fragment_states<br/>23 states (mu, R_a)"]
    C --> D["build_fragment_hamiltonian<br/>H_frag[a,b] = H(R_b - R_a)"]
    D --> E["eigh<br/>23 fragment levels"]
    E --> F["selection<br/>top 5 = AB"]
    F --> G["reembed_columns<br/>U(k): nk x norb x 5"]
    G --> H["lowdin_per_k<br/>Loewdin inside each k"]
    H --> I["Hloc, n_occ<br/>real_space.real_space_hamiltonian / occupation"]
```

Everything else in `frontalier` (`spectral`, `frames`, `plots`, `spatial`,
`spectral_frames`, `plots`, `spatial`, `reports`) consumes the result; none of
it is needed to *extract* the states.

### Current API (explicit state-builder stages)

The material scripts are plain top-level pipelines (no `main()` wrapper).
`StateBuilder` owns the geometry/fragment configuration and exposes each stage
explicitly; the script calls them in the order it wants to show:

```python
from frontalier import plots, reports, spectral_analysis
from frontalier.state_builder import StateBuilder
from frontalier.state_selector import Chain, ByCharacter, DirectIndex

builder = StateBuilder(
    source_seed="NiO/wannier_comparison/nio",
    geometry="NiO/wannier_comparison/nio.2.nscf.in",
    fragment_origins=["Ni1", "Ni2"],
    fragment_radius=2.3,
    fragment_orbitals=["Ni 3d", "O 2p"],
    result_seed="NiO/wannier_comparison/nio_frontier",
)
source = builder.read_source(spin_degeneracy=2)
hr_check = builder.check_hr_dat()             # None if <seed>_hr.dat is absent

dos = spectral_analysis.build_pdos(
    source, mu=14.5257, pdos_groups=["Ni 3d", "O 2p"], sigma=0.08)
grid = dos["energy"].to_numpy() + 14.5257
cohp = spectral_analysis.build_cohp(
    source, mu=14.5257, cohp_pairs=[("Ni 3d", "O 2p")],
    sigma=0.08, grid=grid)

fragments = builder.detect_fragments()
fragments = builder.build_fragment_hamiltonians()
fragments = builder.diagonalize_fragments()
selection = Chain(
    ByCharacter(("Ni 3d",), min_weight=0.4),   # keep >= 0.4 Ni 3d
    DirectIndex([-5, -4, -3, -2, -1]),         # then the top five
)
selected = builder.select_states(selection)

raw_columns = builder.reembed(selected)
columns = builder.lowdin(raw_columns)
if WINDOW is not None:
    columns = builder.project_bands(columns, WINDOW)
    columns = builder.lowdin_window(columns)
result = builder.make_result(columns, selected)
```

The usual selector is `DirectIndex([-5, -4, -3, -2, -1])`; `ByCharacter` and
`EnergyWindow` are the other built-ins.  A selector is a plain callable
`selector(fragment, candidates) -> indices`, so custom rules need no
subclassing; `Chain` passes the survivors of one step to the next.  Variable
counts per origin and user-supplied `state_names` are allowed.

`StateSource` builds $H(R)$ from `(energies, projectors)`;
`builder.check_hr_dat()` performs the explicit check against an existing
`<source_seed>_hr.dat`, which is never an input.  `StateResult`
carries the new projectors $P_{\text{new}} = P\,U$, labels and metadata, and
`result.write()` creates `.kpt`, `.eig`, `.amn`, `_hr.dat` and a JSON
frontier-metadata sidecar.  Existing files are never overwritten without
`force=True`.  Loading that `.amn` again as a `StateSource` reproduces the
resulting $H(R)$ and keeps the state labels; atomic-orbital selections then
fail with a clear message because frontier states are not atomic orbitals.

Selection uses species + angular momentum (optionally one atom label) and
ignores QE's native wavefunction index $n$; reports print native labels and
the warning that $n$ is not a chemical principal quantum number.  Wannier
orbital labels are supplied explicitly and only square `_u.mat` runs are
accepted.  PDOS groups are explicit lists (e.g. `["C 2p", "Fe 3d"]`) or
`PdosGroup` objects, with `pdos.DEFAULT_VALENCE_SHELLS` as fallback; COHP pairs
are always explicit.

---

## 1. What the frontier is, and why it needs extracting

A DFT+DMFT or cRPA study wants, per transition metal, the five $d$ states that
sit at the Fermi level, together with their local Hamiltonian $H_{loc}$ and their
occupation matrix $n_{occ}$.

The dump does not contain that object. It contains a *whole* Hilbert space — the
orbitals listed in the `.amn`, over every band of the nscf — in a delocalised
Bloch representation. The five $d$ states are a **subspace** of it, and a
subspace has no unique representative: any unitary rotation inside it is equally
"the" five states.

So the construction has to add information. It adds chemistry, in the form of a
real-space cluster:

> the $d$ states of one metal are the antibonding combinations of that metal's
> $d$ orbitals with the $p$ orbitals of its nearest ligands.

Everything below is the bookkeeping needed to turn that sentence into numbers
that are (i) orthonormal, (ii) expressible in the crystal's own gauge, and
(iii) reproducible from the dump alone.

---

## 2. Inputs and conventions

`StateSource.from_seed(prefix)` (QE) and
`StateSource.from_seed(prefix, read_mode="wannier90", atomic_orbitals=...)`
return the same frozen `StateBasis` subclass:

| field | shape | meaning |
|---|---|---|
| `kfrac` | `(nk, 3)` | k-points in **crystal** coordinates |
| `weights` | `(nk,)` | $\sum_k w_k = 1$ **per spin channel** |
| `energies` | `(nk, nbnd)` | band energies, eV |
| `projectors` | `(nk, nbnd, norb)` | $P_{b\mu}(k)=\langle\phi_\mu\vert\psi_{bk}\rangle$, complex |
| `atomic_orbitals` | tuple or `None` | one `AtomicOrbital` per projector row |
| `state_labels` | tuple | one label per row (native QE or frontier label) |
| `spin_degeneracy` | float | 2 for a non-magnetic run |

Three conventions carry real weight downstream:

* **Indices.** 0-based inside the library, 1-based only at the file boundary
  (`.amn` header, `.kpt`/`.eig` columns). A neighbour's `site` is 1-based so it
  can be compared with `AtomicOrbital.atom` directly.
* **The `n` of the `.amn` header is not chemistry.** `projwfc.x` writes the index
  of the wavefunction *inside the pseudopotential*; the O $2s$ comes out as
  `n=1` and a Fe PAW writes its $d$ channel as `n=5`.
  `atomic_orbitals.select_atomic_orbitals` therefore matches on
  species + angular momentum, never on the requested `n`.
* **The two front ends are interchangeable.** For wannier90,
  $P[k,b,n]=\overline{U[k,b,n]}$ — the conjugate of the rotation — and `wf_orbitals`
  reconstructs the `AtomicOrbital` table from `the explicit Wannier labels`. Nothing after step 2 knows
  which front end produced the dump.

---

## 3. Step 1 — the coordination shell

```python
shell = fragments.coordination_shell(cell, "Ni1", 2.3)   # 6 O at 2.089 Angstrom
```

Returns `Neighbour(site, name, species, image, distance)`, sorted by
(distance, name). With the centre at $\tau_c$ in cell 0 and the neighbour at
$\tau_n$ in cell $R$:

$$\mathbf{d} = (\tau_n + R - \tau_c)\cdot \mathbf{a}$$

Two decisions are worth knowing:

* **The search is the pure-Python one.** `Lattice.get_points_in_sphere_py` is
  used instead of `Structure.get_neighbors`, because the Cython
  `find_points_in_spheres` **misses a genuine neighbour** in this cell: for Ni2
  at $(-0.5,1.5,-0.5)$ it returns 5 O at 2.0894 Å while brute force finds 6
  (the `O4(1,1,-1)` image is dropped). The cells of interest have a handful of
  atoms, so the slower reference implementation is affordable and verifiable.
* **`image` is the load-bearing field.** The shell wraps the cell boundary, so
  some ligands around Ni1 live in $(0,0,0)$ and others in $(-1,1,0)$ etc. That
  $R$ is exactly the lattice translation $H_{\mu\nu}(R)=\langle\mu 0|H|\nu R\rangle$
  needs in step 3. Losing it silently gives a fragment built from the wrong
  cells.

The radius is a physical choice, not a tolerance, and the drivers record why:

| compound | radius | what it must include / exclude |
|---|---|---|
| NiO, FeO, SrVO3, LaTiO3, LaVO3, LuNiO3 | 2.3 Å | the 6 O (1.96–2.09 Å), nothing else |
| Nb3Cl8 | 2.7 Å | the 6 Cl (2.43–2.66 Å); 3.0 Å would also take the two Nb of the Nb3 trimer at 2.81 Å |
| LaVO3 | 2.3 Å | next shell is La at 3.26 Å |

`fragments.expand_atoms` lets a driver write `["Ti"]` in a cell with four Ti and
get four fragments, so the report can never show fewer fragments than asked for.

---

## 4. Step 2 — the fragment basis

`build_fragment_states` builds, in this order:

* the **origin's** orbitals (those matching `selection`) in cell $(0,0,0)$;
* for each neighbour, its orbitals in the **neighbour's own cell** `image`.

$$\text{fragment basis}=\{(\mu, R_a)\},\qquad
|\text{NiO octahedron}\rangle = 5 + 6\times 3 = 23\ \text{states}$$

The basis is therefore *orbitals at a cell*, not *orbitals of the cluster*. The
distinction matters twice:

* two neighbours of the same species are different `.amn` rows in different
  cells, and they must stay distinct — the hopping between them is what makes
  the model a cluster rather than a molecule;
* the 23 states live on only **11 unique `.amn` rows** (5 Ni $d$ + 2 O $\times$
  3 $p$). The repeats are the same function seen in different cells, i.e. one
  function up to a Bloch phase. This redundancy is harmless in real space and
  must be handled in $k$ space (step 7 and `spectral.orthonormalize\_columns`).

`selection` is the only chemistry in the whole pipeline: `["Ni 3d", "O 2p"]`
means the model *is* $d$ + $p$. Adding `"O 1s"` (the projected O $2s$) grows the
basis to 29 states and is offered as a comment in every driver.

---

## 5. Step 3 — the cluster Hamiltonian

The crystal operator is the Fourier transform of the band structure, written in
the projector basis:

$$A_{\mu\nu}(R)=\sum_k w_k\,e^{-2\pi i k\cdot R}\sum_b c_{kb}\,
P_{\mu,kb}P^{*}_{\nu,kb}$$

with $c=\varepsilon$ for the Hamiltonian (eV) and $c$ the Fermi–Dirac
occupations for the density matrix. The fragment then only reads it by index:

$$H^{\text{frag}}_{ab}=H^{(R_b-R_a)}_{\mu_a\nu_b}$$

Three implementation details from `fragment_hamiltonian`:

* **Cost.** It builds $H(R)$ only for the orbital rows and the $R$ vectors the
  fragment actually needs — $O(n^2_{\text{frag}})$ instead of $O(n^2_{\text{orb}})$
  per $R$. On a 168-orbital cell with 20-atom fragments that is the difference
  between 12 s and 0.3 s per fragment.
* **Hermiticity.** For $R\ne 0$ a single block is *not* Hermitian; only
  $A(R)^\dagger=A(-R)$ holds. The assembled cluster is Hermitian because every
  $(a,b)$ is paired with $(b,a)$ at $-R$, and `diagonalise` symmetrises anyway as
  insurance.
* **No orthogonalisation.** The fragment lives in the ortho-atomic basis, which
  is orthonormal by construction, so sub-diagonalising is a plain `eigh` — no
  overlap matrix, no generalised eigenproblem.

`coupling` (optional) rescales every hopping between *different* shells — in
practice $d$–$p$ — and leaves $d$–$d$ / $p$–$p$ alone. `1.0` is the projection as
it comes out; `0.0` switches hybridisation off; intermediate values are used to
bring the model to a prescribed filling.

---

## 6. Step 4 — sub-diagonalisation, and what comes out

`eigh` of the $23\times23$ cluster gives 23 levels. They are not arbitrary: with
5 $d$ and 18 $p$ states, exactly as many ligand combinations as there are $d$
orbitals can hybridise.

| block | count | character | NiO position |
|---|---|---|---|
| **AB** | 5 | metal $d$ pushed **up** by the $d$–$p$ hopping | 13.4370 ×3 ($t_{2g}$), 14.4095 ×2 ($e_g$) eV |
| **B** | 5 | the ligand combination pushed **down** | bottom of the $p$ manifold |
| non-bonding ligand | 13 | no $d$ partner left | $p$ manifold |

```mermaid
flowchart LR
    D["5 x Ni 3d<br/>~13.4 eV"] --> AB["AB: 5 states<br/>antibonding, top of the cluster"]
    P["18 x O 2p<br/>~6 - 11 eV"] --> B["B: 5 states<br/>bonding, bottom of the p manifold"]
    P --> N["13 states<br/>exactly non-bonding"]
```

The physics content is in the composition, not the energy: the NiO $e_g$ AB state
is **28.5 % O $p$**, a genuine antibonding orbital. A maximally localised Wannier
function for the same state carries 22.9 % — which is precisely why the fragment
and the frontier disagree slightly in `WANNIER_NOTES.md` §6. Neither is wrong;
they are different objects, and the difference is the localisation penalty.

`d_weights(model)` is the diagnostic: $|c_{\mu s}|^2$ summed over
the $l=2$ states, per fragment eigenstate. It is 1 for a pure metal state, ~0 for
a ligand state, and its ordering is what step 5's *alternative* uses.

---

## 7. Step 5 — the extraction itself

```python
from frontalier.state_selector import DirectIndex, select_fragment_states

chosen = select_fragment_states(
    DirectIndex([-5, -4, -3, -2, -1]), model)   # default: top five
```

`DirectIndex` picks by index into the fragment eigenstates (already ordered by
energy); negative indices count from the top. The AB states are **the top of
the cluster spectrum**, and that is the definition of antibonding — nothing
here consults the band structure, and nothing here uses `d_character`.

There are deliberately two ways to pick states, and they answer different
questions:

| function | picks by | used for |
|---|---|---|
| `DirectIndex([-5,-4,-3,-2,-1])` | **energy** (top five) | the frontier subspace: $H_{loc}$, $n_{occ}$, the AB DOS |
| `partition_by_character` | **$d$ weight** (top `count`, next `count`, rest) | the AB / B / ligand partition behind the DOS and COHP panels |

Selection is composable: `Chain(ByCharacter(("Fe 3d",), 0.4), DirectIndex([-5,-4,-3,-2,-1]))`
filters by $d$ character first and then takes the top five.  User-supplied
selectors are plain callables `selector(fragment, candidates) -> indices`, and
the number of selected states may differ between origins.

Two checks are printed by `reports.report_fragment` and are worth reading:

```
max|H - H^dag| ,  ||H V - V E|| ,  max|sum_mu |c|^2 - 1|
```

Typical values are $10^{-16}$, $10^{-14}$, $10^{-15}$. A non-zero third entry
means the `eigh` did not produce a complete basis, which in practice means the
fragment matrix was assembled from the wrong $R$ offsets.

---

## 8. Step 6 — back to Bloch space

The eigenvectors are real-space objects; the projectors are $k$-dependent. To
contract them, each chosen eigenvector is turned into a function of $k$:

$$U_{\mu s}(k)=\sum_{a:\,(\mu,R_a)}\overline{c_{a s}}\;
e^{+2\pi i\,k\cdot R_a}
\qquad\text{shape }(n_k,n_{\text{orb}},5)$$

`reembed_columns` builds this with a zero array over the **full** `.amn` orbital
set, so rows the fragment does not touch stay zero and `real_space.to_real_space` can
consume it without reindexing.

The two signs are the classic trap, and the docstring records the measurement:

* `k_to_R` applies the transform **from the right**, so these are *bra*
  coefficients: conjugate $c$, and use $+\!2\pi i k\cdot R$;
* the check is `k_to_R(..., transform=U)[m, m]` against the fragment eigenvalues
  — it agrees to $5\times10^{-14}$ with the $+$ sign, and misses by **0.49 eV**
  on the on-site energy with the $-$ sign;
* the *other* half of the story lives in `spatial`: there the coefficient is
  built as $\sum_b U[n,b]\,\overline{P[b,\mu]}$ and needs the plain $U$; using
  the conjugate there spreads a state over every cell (max weight 0.005 instead of
  0.58). The two uses are genuinely opposite and are kept separate on purpose.

---

## 9. Step 7 — orthonormalising at every k

With two centres, 10 columns are concatenated: $(n_k,n_{\text{orb}},10)$. They
are not orthogonal, because Ni1 and Ni2 share the same oxygens:

$$S=\sum_k w_k\,U(k)^\dagger U(k),\qquad \text{NiO: eigenvalues } 0.9048\ldots1.0952$$

`overlap` returns that $S$ for the report. The rotation itself is done per $k$:

$$G(k)=U(k)^\dagger U(k),\qquad
U(k)\leftarrow U(k)\,G(k)^{-1/2}$$

computed as $V\,\mathrm{diag}(\lambda^{-1/2})\,V^\dagger$ from one small `eigh`
per $k$, and **not** as a Cholesky factor — the point is to be able to *print*
the eigenvalue spread, which `lowdin_per_k` does when
`FRONTALIER_TIMING` is set:

```
[loewdin] 216 rotations of 10 states   S eigenvalues 0.904800 .. 1.095200
    k    1   S 0.904812 .. 1.095188   condition 1.210353
```

That number is the honest diagnostic of how hard the rotation works: for a single
octahedron it is ~1.0, for two centres ~1.21, and a runaway value means the
fragment is growing towards linear dependence. If the smallest eigenvalue
collapses (`values.min() <= 1e-8 * max`), `lowdin_per_k` **raises** instead of
returning noise — that is the "cluster grew past 4.5 Å" failure.

```mermaid
flowchart LR
    E["eigenvectors c<br/>23 x 5 per origin"] --> U["U(k)<br/>nk x norb x 10"]
    K["kfrac + images R_a"] --> U
    U --> S["S = sum_k w_k U dag U<br/>k-averaged, for the report"]
    U --> G["G(k) = U dag U<br/>one eigh per k"]
    G --> R2["rotated U<br/>= U G^-1/2"]
    R2 --> H["Hloc<br/>k_to_R eps"]
    R2 --> N["n_occ<br/>k_to_R f(eps)"]
    P["proj + weights"] --> H
    P --> N
```

### Why the $k$-average is not enough

A single $k$-independent $S^{-1/2}$ is cheaper and looks harmless. It is not:
after it, the states are orthonormal *on average only*, so at a given $k$ they do
not form a projector and

$$\sum_b\big|\langle b|s\rangle\big|^2 \ne \big[\text{projection of band } b \text{ on the model space}\big]$$

Every quantity built from those amplitudes is then undercounted — $n_{occ}$, its
trace, the partial DOS. The measured cost was a factor of the whole analysis:
**7.6502 electrons and $e_g=0.4517$** instead of **7.9837 and 0.5205**. The per-$k$
version is exact ($\max_k\|U^\dagger U-I\|\sim4\times10^{-15}$) and costs one
$10\times10$ `eigh` per k-point.

---

## 10. Step 8 — dressing with the crystal

```python
hloc = real_space.real_space_hamiltonian(dump, transform=rotated)
nocc = real_space.real_space_occupation(dump, mu, kT, transform=rotated)
```

$$H^{loc}_{ss'}=\sum_k w_k\sum_b \varepsilon_{kb}\,(PU)_{bs}(PU)^{*}_{bs'},
\qquad
n^{loc}_{ss'}=\sum_k w_k\sum_b f(\varepsilon_{kb})\,(PU)_{bs}(PU)^{*}_{bs'}$$

The transform enters **at the projector level**; no real-space matrix is ever
rotated. The projectors of the chosen states are $PU$, so `k_to_R` needs no new
code path and the same function serves the crystal and the model.

Results for NiO (pd-square run):

| quantity | fragment (raw octahedron) | after Löwdin | frontier Wannierisation |
|---|---|---|---|
| $H_{loc}$ ($t_{2g}$) | 13.4370 ×3 | 13.4370 ×3 | 13.4602 ×3 |
| $H_{loc}$ ($e_g$) | 14.4095 ×2 | 14.4095 ×2 | 14.4469, 14.4472 |
| $n_{occ}$ eigenvalues | 0.9834, 0.9834, 0.9840 / 0.5205, 0.5205 | same, per-k exact | 0.9835, 0.9829, 0.9829 / 0.5194, 0.5193 |
| electrons (per spin, 10 states) | 7.9837 | 7.9837 | 7.9760 |

(The diagonal of $H_{loc}$ is unchanged by the Löwdin rotation only in the
*report* sense — the rotation is per $k$ and acts on the projectors, so the
10-dimensional $H_{loc}$ is the same matrix up to the basis choice; what changes
is that the occupations computed from it become exact.)

`reports.report_frontier` prints the three invariants that should hold:

```
max|Hloc - Hloc^dag| ,  max|n_occ - n_occ^dag| ,  trace(n_occ)
```

and the second block also reports `max|U^dag U - I|` at every $k$, which is the
direct certificate that step 7 worked.

---

## 11. How the construction is verified

The pipeline is checked against things that do not come out of itself:

| check | what it proves | function |
|---|---|---|
| $H(R)$ rebuilt from $(\varepsilon,P)$ vs a written `_hr.dat` | $H(R)$ is derived correctly (agrees to $10^{-15}$ eV inside the k-mesh box) | `reports.report_hr_dat_check` |
| $\max_k\|U^\dagger U-I\|$ | the rotation is a projector | `reports.report_frontier` |
| `nbnd >= norb`, model-shell completeness $> 0.95$ | the dump spans the orbitals used by the model; otherwise every weight is an underestimate | `report_dump` warning, `test_projector_io_projectors_are_complete_for_model_shells` |
| structure vs `.amn` atom order | `Neighbour.site` and `AtomicOrbital.atom` mean the same atom | `reports.report_atom_order` |
| end-to-end regression | electron count and levels have not moved | `tests/integration/frontalier/` |

The regression cases read their settings out of the driver next to the data
(`importlib` on `run_nloc.py`, without running `main`), so a test and the
calculation it checks cannot drift apart. The integration suite covers
KCuF3, NiO and LaTiO3; the FeO row is kept as an additional reference.
Current values:

| compound | electrons per spin in the model | formal value | frontier levels (eV) |
|---|---|---|---|
| NiO | 7.8576 ± 0.02 | 8 (2 × Ni $d^8$, /2) | 13.542 ×3 / 14.374 ×2 |
| FeO | 2.9948 ± 0.02 | 3 (Fe $d^6$, /2) | 14.008 ×3 / 15.064 ×2 |
| KCuF3 | 4.4311 ± 0.02 | 4.5 (Cu $d^9$, /2) | 4.670 ×3 / 5.174 ×2 |
| LaTiO3 | 1.9232 ± 0.02 | 2 (4 × Ti $d^1$, /2) | 15.878, 15.884, 15.899, 17.773, 17.811 |

These come from the projwfc dumps in each material folder and therefore differ in
the third decimal from the pd-square numbers of §10 — the construction is the
same, the input differs.

---

## 12. Variants of the same machinery

### 12.1 The energy window

`filter_frontier_bands` keeps only the part of the columns that the bands
inside $[e_{\min},e_{\max}]$ can carry, then redoes the Löwdin:

$$\tilde U=(P\Theta)^\dagger(P\Theta)\,U,\qquad \Theta_{b}=\mathbb{1}[e_{\min}\le\varepsilon_b\le e_{\max}]$$

```mermaid
flowchart TD
    A["frontier columns U(k)"] --> B["mask bands inside the window"]
    B --> C["project back to the orbital basis<br/>(P Theta) dag (P Theta) U"]
    C --> D["spectral.orthonormalize\_columns<br/>pseudo-inverse, null space zeroed"]
    D --> E["Hloc, n_occ, per-state DOS"]
```

The second orthonormalisation must tolerate a null space (a narrow window can
hold fewer independent bands than states), which is why this branch uses
`spectral.orthonormalize\_columns` and not `lowdin_per_k`. It is used by LaTiO3, LaVO3
and LuNiO3 with `WINDOW = (EF - 2, EF + 4)` in absolute eV; in NiO it takes the
fragment space from "99.3–99.5 % inside the frontier" to principal cosines
**1.000000**, with $H_{loc}$ landing within 2–4 meV.

### 12.2 Forcing a filling

`fragment(..., coupling=x)` scales the inter-shell hoppings until the model holds
a target electron count (NiO lands at $x=0.371$ for 8 electrons per spin). Its
$H_{loc}$ comes out ~150 meV low, so it is a calibrated model — useful when the
*filling* is the deliverable, not a route to the frontier Hamiltonian.

### 12.3 The spectral partition

`spectral_analysis._dressed_columns_data` orthonormalises all 23 states **once, as a whole**,
then splits the result into the AB / B / ligand groups from `partition_by_character`.
Doing it group by group would break the partition property; done once, the group
DOS curves and the COHP shares add up to the total exactly.

---

## 13. Failure modes, and what to look at

| symptom | cause | diagnostic |
|---|---|---|
| occupations too small, $e_g\approx0.45$ instead of 0.52 | Löwdin done on the $k$-average | `max_k|U^dag U - I|` in `report_frontier` is $\gg10^{-12}$ |
| on-site energies off by ~0.5 eV | wrong sign / missing conjugation in `reembed_columns` | `real_space.real_space_hamiltonian(..., transform=U)[m,m]` vs the fragment eigenvalues |
| state spread over every cell in `spatial` | conjugated the wrong factor there | total weight per state $\ll 1$ |
| `ValueError: linearly dependent` | radius too large; 5 "most d-like" states stop being antibonding | the printed overlap spectrum collapses at some $k$ |
| every weight underestimates | `nbnd < norb` in the nscf | `report_dump` warns; `test_projector_io_projectors_are_complete_for_model_shells` fails |
| $H(R)$ check disagrees on the box boundary | writers differ on `ndegen` there; only the interior is comparable | `report_hr_dat_check` says how many vectors it compared |
| levels moved by ~1 eV | band weights from $U^\dagger$ instead of $PU$ (`spectral.band_weights`) | `sum_b eps_b |amplitude|^2` does not reproduce the state energy |

---

## 14. Where the code is

| step | function | file |
|---|---|---|
| shell | `coordination_shell`, `expand_atoms`, `resolve_atoms` | `fragments.py` |
| basis | `build_fragment_states`, `FragmentBasisState.label` | `fragment_model.py` |
| cluster $H$ | `build_fragment_hamiltonian`, `real_space.real_space_hamiltonian` | `fragment_model.py`, `real_space.py` |
| diagonalise | `diagonalize_hamiltonian`, `state_weights`, `shell_weights`, `d_weights` | `fragment_model.py` |
| pick | `DirectIndex`, `ByCharacter`, `EnergyWindow`, `Chain` | `state_selector.py` |
| Bloch columns | `reembed_columns`, `k_averaged_overlap` | `fragment_model.py` |
| orthonormalise | `lowdin_per_k`, `spectral.orthonormalize_columns`, `builder.lowdin_window` | `fragment_model.py`, `spectral.py` |
| dress | `FrontierModel`, `build_frontier_model`, `filter_frontier_bands` | `fragment_model.py` |
| report | `report_fragment`, `report_frontier`, `report_hr_dat_check` | `reports.py` |
| source / result | `StateSource`, `StateResult`, `StateBuilder` | `state_builder/` |
| spectra | `build_pdos`, `build_cohp`, `frontier_spectra` | `spectral_analysis.py` |
| plots | `plot_pdos`, `plot_cohp`, `plot_dressed`, `plot_levels`, `plot_frontier` | `plots.py` |
| drive | top-level settings + explicit pipeline | `<material>/run_nloc.py` |

Run any driver with

```bash
conda run -n pymatgen_env --no-capture-output env MPLBACKEND=Agg python run_nloc.py
```

The `MPLBACKEND=Agg` is not optional: `plots.py` sets the Agg backend on import,
but a driver that reaches `plt.show()` anywhere will otherwise hang a headless
terminal.

---

## 15. Limits, and what is still open

* **Square runs only, for `n_occ`.** Every real-space quantity (`H_frag`, the
  window, `Hloc`) comes from `H(R)` and works on a disentangled wannier90 run
  too; the projected occupations need the Wannier functions' *band amplitudes*,
  and wannier90 never writes the rotation that would produce them from a
  `_u_dis.mat`.
* **The window is the weak point in 5d materials.** In NiO the d and p manifolds
  are separated by 0.28 eV and the kept/dropped margin is clean (d weight ≥ 0.536
  kept, ≤ 0.468 dropped). In a strongly entangled oxide the margin collapses and
  the number of states inside the window starts to vary with k; that count line
  is the diagnostic, and a proper smooth-gauge disentanglement would be the
  honest next step.
* **Test data coverage.** `tests/unit/frontalier/` runs without calculation
  data.  `tests/integration/frontalier/` covers KCuF3, NiO and LaTiO3 and
  skips when `FRONTALIER_DATA` does not point at the material folders, so a
  clean `pytest` run on a clone without the data is not evidence that the
  construction still reproduces the reference numbers.
* **Frontier results are not atomic dumps.**  Reloading a written frontier
  result as a `StateSource` reproduces its $H(R)$ and state labels, but its
  `.amn` has no atomic labels: fragment, PDOS and COHP operations must refuse
  it clearly.  Writes never overwrite existing files unless `force=True`.
* **Performance.**  The H(R) check and the large `.amn` parse are
  disk- and contraction-bound; see `performance.md` for the measured hot spots
  on LaTiO3, LaVO3 and LuNiO3.  Set `CHECK_HR_DAT = False` in a script when the verification is not
  wanted, and avoid recomputing full $(n_{orb}\times
  n_{orb})$ matrices for reports that only need selected blocks.
* **This note.** `docs/frontier_states.tex` is the typographic source of the PDF
  (a slightly condensed version of this file); the markdown here is the readable
  twin. No `pandoc` on this machine, so the two are kept in step by hand —
  merging them on one source is the obvious cleanup.
