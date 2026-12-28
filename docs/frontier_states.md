# Extracting the frontier (AB) states

*Working note. The code is the reference: `src/frontalier/local_model.py`,
`src/frontalier/analysis.py`, `src/frontalier/operators.py`. Numbers quoted
below come from `NiO/WANNIER_NOTES.md` (pd-square Wannierisation) and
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
    A["PwDump<br/>kfrac, weights, energies, proj"] --> B["coordination_shell<br/>neighbours + cell images R"]
    B --> C["fragment_states<br/>23 states (mu, R_a)"]
    C --> D["fragment_hamiltonian<br/>H_frag[a,b] = H(R_b - R_a)"]
    D --> E["eigh<br/>23 fragment levels"]
    E --> F["highest_states<br/>top 5 = AB"]
    F --> G["bloch_columns<br/>U(k): nk x norb x 5"]
    G --> H["orthonormal_per_k<br/>Loewdin inside each k"]
    H --> I["Hloc, n_occ<br/>operators.hamiltonian / density_matrix"]
```

Everything else in `frontalier` (`spectral`, `frames`, `plots`, `spatial`,
`report`) consumes the result; none of it is needed to *extract* the states.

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

`qe_dump.load(prefix)` and `wannier.projector_dump(eig, u_mat, win)` return the
same frozen dataclass:

| field | shape | meaning |
|---|---|---|
| `kfrac` | `(nk, 3)` | k-points in **crystal** coordinates |
| `weights` | `(nk,)` | $\sum_k w_k = 1$ **per spin channel** |
| `energies` | `(nk, nbnd)` | band energies, eV |
| `proj` | `(nk, nbnd, norb)` | $P_{b\mu}(k)=\langle\phi_\mu\vert\psi_{bk}\rangle$, complex |
| `orbitals` | list | one `Orbital` per projector row |
| `nbands_total` | int | bands present before any selection |
| `spin_degeneracy` | float | 2 for a non-magnetic run |

Three conventions carry real weight downstream:

* **Indices.** 0-based inside the library, 1-based only at the file boundary
  (`.amn` header, `.kpt`/`.eig` columns). A neighbour's `site` is 1-based so it
  can be compared with `Orbital.atom` directly.
* **The `n` of the `.amn` header is not chemistry.** `projwfc.x` writes the index
  of the wavefunction *inside the pseudopotential*; the O $2s$ comes out as
  `n=1` and a Fe PAW writes its $d$ channel as `n=5`. `orbitals.select` therefore
  drops the requested `n` when it matches nothing and falls back to
  species + angular momentum.
* **The two front ends are interchangeable.** For wannier90,
  $P[k,b,n]=\overline{U[k,b,n]}$ — the conjugate of the rotation — and `wf_orbitals`
  reconstructs the `Orbital` table from `WF_SHELLS`. Nothing after step 2 knows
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

`local_model.fragment_states` builds, in this order:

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
  must be handled in $k$ space (step 7 and `spectral.orthonormal`).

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

`local_model.d_character(model)` is the diagnostic: $|c_{\mu s}|^2$ summed over
the $l=2$ states, per fragment eigenstate. It is 1 for a pure metal state, ~0 for
a ligand state, and its ordering is what step 5's *alternative* uses.

---

## 7. Step 5 — the extraction itself

```python
energies, vectors, chosen = local_model.highest_states(
    model.eigenvalues, model.eigenvectors, count=5)
```

One line: `argsort` descending, take the first `count`, re-sort ascending. The
AB states are **the top of the cluster spectrum**, and that is the definition of
antibonding — nothing here consults the band structure, and nothing here uses
`d_character`.

There are deliberately two ways to pick states, and they answer different
questions:

| function | picks by | used for |
|---|---|---|
| `highest_states` | **energy** (top `count`) | the frontier subspace: $H_{loc}$, $n_{occ}$, the AB DOS |
| `character_groups` | **$d$ weight** (top `count`, next `count`, rest) | the AB / B / ligand partition behind the DOS and COHP panels |

`character_groups` must sort by character because its job is to find the *bonding*
partners, and those sit at the bottom of the manifold where an energy cut would
never look. `count` is reused for both blocks, which is legitimate: the number of
antibonding states equals the number of bonding ones, and both equal the number
of $d$ orbitals.

Two checks are printed by `analysis.fragment_report` and are worth reading:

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

`bloch_columns` builds this with a zero array over the **full** `.amn` orbital
set, so rows the fragment does not touch stay zero and `operators.k_to_R` can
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
the eigenvalue spread, which `orthonormal_per_k` does when
`FRONTALIER_TIMING` is set:

```
[loewdin] 216 rotations of 10 states   S eigenvalues 0.904800 .. 1.095200
    k    1   S 0.904812 .. 1.095188   condition 1.210353
```

That number is the honest diagnostic of how hard the rotation works: for a single
octahedron it is ~1.0, for two centres ~1.21, and a runaway value means the
fragment is growing towards linear dependence. If the smallest eigenvalue
collapses (`values.min() <= 1e-8 * max`), `orthonormal_per_k` **raises** instead of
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
hloc = operators.hamiltonian(dump, transform=rotated)
nocc = operators.density_matrix(dump, mu, kT, transform=rotated)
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

`analysis.frontier_report` prints the three invariants that should hold:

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
| $H(R)$ rebuilt from $(\varepsilon,P)$ vs a written `_hr.dat` | $H(R)$ is derived correctly (agrees to $10^{-15}$ eV inside the k-mesh box) | `analysis.hr_dat_check` |
| $\max_k\|U^\dagger U-I\|$ | the rotation is a projector | `analysis.frontier_report` |
| `nbnd >= norb`, model-shell completeness $> 0.95$ | the dump spans the orbitals used by the model; otherwise every weight is an underestimate | `dump_summary` warning, `test_qe_dump_projectors_are_complete_for_model_shells` |
| structure vs `.amn` atom order | `Neighbour.site` and `Orbital.atom` mean the same atom | `analysis.atom_order_check` |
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

`local_model.window_frontier` keeps only the part of the columns that the bands
inside $[e_{\min},e_{\max}]$ can carry, then redoes the Löwdin:

$$\tilde U=(P\Theta)^\dagger(P\Theta)\,U,\qquad \Theta_{b}=\mathbb{1}[e_{\min}\le\varepsilon_b\le e_{\max}]$$

```mermaid
flowchart TD
    A["frontier columns U(k)"] --> B["mask bands inside the window"]
    B --> C["project back to the orbital basis<br/>(P Theta) dag (P Theta) U"]
    C --> D["spectral.orthonormal<br/>pseudo-inverse, null space zeroed"]
    D --> E["Hloc, n_occ, per-state DOS"]
```

The second orthonormalisation must tolerate a null space (a narrow window can
hold fewer independent bands than states), which is why this branch uses
`spectral.orthonormal` and not `orthonormal_per_k`. It is used by LaTiO3, LaVO3
and LuNiO3 with `WINDOW = (EF - 2, EF + 4)` in absolute eV; in NiO it takes the
fragment space from "99.3–99.5 % inside the frontier" to principal cosines
**1.000000**, with $H_{loc}$ landing within 2–4 meV.

### 12.2 Forcing a filling

`fragment(..., coupling=x)` scales the inter-shell hoppings until the model holds
a target electron count (NiO lands at $x=0.371$ for 8 electrons per spin). Its
$H_{loc}$ comes out ~150 meV low, so it is a calibrated model — useful when the
*filling* is the deliverable, not a route to the frontier Hamiltonian.

### 12.3 The spectral partition

`analysis._dressed_columns` orthonormalises all 23 states **once, as a whole**,
then splits the result into the AB / B / ligand groups from `character_groups`.
Doing it group by group would break the partition property; done once, the group
DOS curves and the COHP shares add up to the total exactly.

---

## 13. Failure modes, and what to look at

| symptom | cause | diagnostic |
|---|---|---|
| occupations too small, $e_g\approx0.45$ instead of 0.52 | Löwdin done on the $k$-average | `max_k|U^dag U - I|` in `frontier_report` is $\gg10^{-12}$ |
| on-site energies off by ~0.5 eV | wrong sign / missing conjugation in `bloch_columns` | `k_to_R(transform=U)[m,m]` vs the fragment eigenvalues |
| state spread over every cell in `spatial` | conjugated the wrong factor there | total weight per state $\ll 1$ |
| `ValueError: linearly dependent` | radius too large; 5 "most d-like" states stop being antibonding | the printed overlap spectrum collapses at some $k$ |
| every weight underestimates | `nbnd < norb` in the nscf | `dump_summary` warns; `test_qe_dump_projectors_are_complete_for_model_shells` fails |
| $H(R)$ check disagrees on the box boundary | writers differ on `ndegen` there; only the interior is comparable | `hr_dat_check` says how many vectors it compared |
| levels moved by ~1 eV | band weights from $U^\dagger$ instead of $PU$ (`spectral.band_weights`) | `sum_b eps_b |amplitude|^2` does not reproduce the state energy |

---

## 14. Where the code is

| step | function | file |
|---|---|---|
| shell | `coordination_shell`, `expand_atoms`, `resolve_atoms` | `fragments.py` |
| basis | `fragment_states`, `FragmentState.label` | `local_model.py` |
| cluster $H$ | `fragment_hamiltonian`, `operators.hamiltonian` | `local_model.py`, `operators.py` |
| diagonalise | `diagonalise`, `mixing`, `shell_mixing`, `d_character` | `local_model.py` |
| pick | `highest_states`, `character_groups` | `local_model.py` |
| Bloch columns | `bloch_columns`, `overlap` | `local_model.py` |
| orthonormalise | `orthonormal_per_k`, `spectral.orthonormal` | `local_model.py`, `spectral.py` |
| dress | `Frontier`, `frontier`, `window_frontier` | `local_model.py` |
| report | `fragment_report`, `frontier_report`, `hr_dat_check` | `analysis.py` |
| drive | settings + `figures()` + `main()` | `<material>/run_nloc.py` |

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
* **This note.** `docs/frontier_states.tex` is the typographic source of the PDF
  (a slightly condensed version of this file); the markdown here is the readable
  twin. No `pandoc` on this machine, so the two are kept in step by hand —
  merging them on one source is the obvious cleanup.
