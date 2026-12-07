# Changelog

All notable changes to ALQEMI are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/) written as PEP 440. Since 1.0.0 the public
API (`alqemi.__all__`) changes incompatibly only in a major release; before 1.0.0 it
could change in any minor release.

Releases are git tags (`v0.1.0`, ...); versioningit reads the version from the tag.
To release: rename "Unreleased" to the new version and date, then tag that commit on `main`.

## [Unreleased]

## [1.1.0] - 2026-12-07

### Added
- `resolution_of_identity(x, name="B", integral="v")`: resolution of the identity
  (density fitting) on a finished equation. Every v^{pq}_{rs} becomes
  sum_Q B^{Q}_{pr} B^{Q}_{qs} - sum_Q B^{Q}_{ps} B^{Q}_{qr}; works before or after
  `spin_integrate`. New `Space.AUX` and `Tensor.aux` for the auxiliary index.
- `einsum_code` takes the factors as arguments `B_OO`, `B_OV`, `B_VV` (`B_ov`, ... with
  spin), auxiliary axis first: `B_OV[Q, i, a]`.

### Fixed
- User guide, "How to build an operator": expressions can be multiplied by a number
  with `Expr.scale(c)` (the page said they could not).

## [1.0.0] - 2026-12-03

### Added
- `one_electron_operator(name="x", swap=Swap.SYMMETRIC)`: X = sum_pq x^p_q a+_p a_q,
  a general one-electron property operator (dipole, ...), plain or normal ordered.
  Its CCSD equations match F. Pawlowski's spin-orbital and UHF tables.
- `einsum_code` reads x from a separate integrals object, `mopris.g_<block>`.

- `projection(bra, A, ket=0)`: right and two-sided projections, <HF|A|mu_n>
  (`projection(0, A, n)`, e.g. the eta vector) and <mu_m|A|nu_n>
  (`projection(m, A, n)`), a block of the matrix. With both sides excited the ket's
  free indices are d, e, f / l, m, n. Checked against F. Pawlowski's Tables 4-7.
- `excitation(n, ket=True)`: tau_nu with the ket names, e.g. for
  <mu| [A, tau_nu] |HF>.

- Ionization and attachment (particle-number-changing) operators: states
  `ionization(n)` and `attachment(n)` (N - 1 and N + 1 electrons, free indices) and
  amplitude operators `ionization_operator(n)` and `attachment_operator(n)` for
  EOM-IP/EA. `projection` accepts any state operator as its bra or ket. Checked
  against F. Pawlowski's spin-orbital IP-CCSD tables and against the exact
  N - 1 / N + 1 spectrum in complete spaces.
- `spin_integrate` splits IP and EA equations into UHF spin blocks: IP O, o; OOV,
  Oov, oOV, oov; EA V, v; OVV, oVv, OvV, ovv (written index order first, then the
  case). `einsum_code` names their amplitudes r1_O, r2_oOV, ... (r2_oOV[i,J,B]).
  Checked against F. Pawlowski's IP-UHF-CCSD tables.

- User guide page "How to build an operator": combining builders, `tensor_operator`
  (T3, double ionization, a two-electron perturbation) and operators written by hand
  (the orbital rotation kappa), with a checklist. The cheatsheet gains a "Make an
  operator" table.

### Changed
- Brackets rename an operand's summed indices that clash with the other operand's
  free indices, so `comm(bch(H, T), excitation(2))` works (it used to raise).
- User guide: a one-body operator's BCH series ends at the double commutator, which
  is not zero (the page said it ended at the single commutator).
- `fock_operator()` is now `one_electron_operator(name="f")`; output unchanged.
- `einsum_code` names an amplitude whose ranks differ by one by its larger rank:
  r_i is `r1` and r^a_ij is `r2` (they were `r0_1`, `r1_2`).

## [0.6.0] - 2026-11-30

### Added
- User documentation on ReadTheDocs (https://alqemi.readthedocs.io/): getting started,
  a one-page cheatsheet, a ten-page user guide whose examples run as doctests, and seven
  tutorials (first commutator, MP2, CCD, CCSD, UHF-CCSD, Lambda-CCD, LaTeX). The
  tutorials are runnable scripts checked against Psi4 and PySCF.
- CI `docs` job: runs every tutorial with Psi4 and PySCF and builds the site with
  warnings as errors.
- README: summary, installation and basic use.

### Changed
- License: MIT (the LICENSE file was empty; the metadata said LGPL-3.0-or-later).
- The developer guide now lists the design's non-negotiables.

### Removed
- Unused files from the project template (placeholder READMEs, a conda helper
  script, generic contributing and pull-request templates, `setup.cfg`).

## [0.5.0] - 2026-11-24

### Added
- `group_permutations(expr)`: folds terms related by swapping two free indices into
  `PermutedTerm` groups under (1 - P_ij), (1 - P_ab) and their product;
  `expand_permutations` is its exact inverse.
- `latex(..., group=True)` prints (1 - P_{ij}) factors; `einsum_code(..., group=True)`
  evaluates each group once and antisymmetrizes with `swapaxes`. Both are opt-in;
  default output is unchanged.

## [0.4.0] - 2026-11-24

### Added
- `latex(x)`: LaTeX printing straight from ALQEMI's objects (no SymPy). Double-bar
  integrals `\langle pq \| rs \rangle`, tensors `t^{ab}_{ij}`, explicit sums,
  fractions (BCH factors always shown), alpha/beta by upper/lower case, and an
  `align*` block via `lhs=` and `terms_per_line=`. Expressions also render in Jupyter.

## [0.3.0] - 2026-11-24

### Added
- Spin integration for UHF: `Spin` and `Index(..., spin=...)`; `spin_integrate(expr)`
  splits a projected spin-orbital equation into its canonical alpha/beta blocks
  (OOVV, OoVv, oovv; OV, ov; one block for an energy). Exact by spin conservation;
  no Wick's theorem.
- `einsum_code` writes spin-block code: amplitudes `t2_OoVv[i,J,a,B]`, `t1_ov`, ...;
  integrals matched to the 21 UHF ERI blocks (`moeris.g_OoVv`, ...) and the 6 Fock
  blocks, assuming real orbitals. Spin-orbital output is unchanged.

### Changed
- Simplify keeps alpha and beta dummies apart and names alpha dummies in upper case.
- The performance tests compare each speed-up against the same work without it on
  the same machine, so they no longer depend on the speed of the CI runner.

## [0.2.0] - 2026-11-24

### Added
- `excitation(n)` (tau_mu with free indices) and `deexcitation(n)` (Lambda_n).
- `vacuum_expectation(x)` = <HF| x |HF> and `projection(n, x)` = <mu_n| x |HF>,
  evaluated without Wick's theorem: summed general indices are split into occupied
  and virtual copies, and each |HF>-killer is absorbed into a rank-reducing bracket.
- `bch(h, t, order=4)`: the BCH expansion of e^{-T} H e^{T}.
- Together these derive coupled-cluster equations, e.g. the CCSD energy and the
  18-term CCD doubles residual.
- `einsum_code(expr, name)`: writes a derived expression as a Python function, one
  `np.einsum` (or `opt_einsum.contract`) line per term. Occupied-first axes
  (t2[i,j,a,b], r[i,j,a,b]); integrals as occupied-first blocks of one integrals
  object (moeris.g_OOVV, moeris.f_OV, ...), rewritten exactly with their sign.
  Spin-orbital only.
- Test extra: `opt_einsum`.

### Changed
- Faster, with identical results: Simplify only exchanges dummies with equal
  name-free fingerprints ([[H, T2], T2]: 3.6 s -> 0.13 s), and projections drop
  terms that change the occupied or virtual electron count (CCD residual:
  3.5 s -> 0.4 s; CCSD energy derivation: ~9 s -> 0.3 s).

## [0.1.0] - 2026-11-24

First release of ALQEMI v3, a rewrite of the earlier SymPy-based prototype:
commutator algebra by HJO's identities (no Wick's theorem), with tensors and the
standard coupled-cluster operators.

### Added
- Symbol layer: `Space`, `Index`, `Kind`, `Op`, `OpString`, `cre`, `ann`.
- Expression layer: `Delta`, `ElementaryBracket`, `Bracket`, `comm`, `acomm`, `Term`,
  `Expr`, `IndexPool`, with exact `Fraction` coefficients.
- Pipeline: `linearize` -> `identity_expand` -> `delta_evaluate` -> `simplify`, and
  `run` for all four stages. Brackets are evaluated with HJO's identities
  (1.2.27)-(1.2.29) and (1.8.4)-(1.8.9), chosen by the principle of rank reduction;
  no Wick's theorem. `run` reproduces HJO (1.8.11)-(1.8.16) and (1S.2.4).
- Errors: `UnsupportedBracket`, `DanglingSum`.
- Tensors: `Tensor` and `Swap`. A tensor is a commuting scalar, antisymmetric within
  its upper and its lower indices, with a per-tensor upper/lower swap symmetry.
- Builders: `tensor_operator` (any tensor x operator-string object), `fock_operator`,
  `fluctuation_potential`, `hamiltonian(form="fock" | "core")`, `cluster(n)`. Plain
  forms by default; `normal_ordered=True` for the Fermi-vacuum block forms.
- Simplify merges terms equal up to tensor symmetries and up to swaps of adjacent
  same-kind operators, and drops terms equal to minus themselves.
- Test oracle: every result is checked against Jordan-Wigner matrices.

### Changed
- No run-time dependencies; Python 3.11 or newer.

### Removed
- The SymPy-based prototype (`alqemi.algebra`, `alqemi.sample`, `alqemi.core.cluster`,
  `alqemi.core.tools`) and the
  cookiecutter placeholders (`alqemi.canvas`, `alqemi/data`).
