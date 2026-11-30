ALQEMI
==============================
[//]: # (Badges)
[![GitHub Actions Build Status](https://github.com/malachikent/ALQEMI/workflows/CI/badge.svg)](https://github.com/malachikent/ALQEMI/actions?query=workflow%3ACI)
[![codecov](https://codecov.io/gh/malachikent/ALQEMI/branch/main/graph/badge.svg)](https://codecov.io/gh/malachikent/ALQEMI/branch/main)
[![Documentation Status](https://readthedocs.org/projects/alqemi/badge/?version=latest)](https://alqemi.readthedocs.io/en/latest/)

**Automated Logic for Quantum Expression, Manipulation, and Implementation**

ALQEMI derives second-quantized equations, such as coupled-cluster amplitude equations,
and turns them into LaTeX or runnable numpy code. It evaluates commutators with the
operator identities of Helgaker, Jørgensen and Olsen (*Molecular Electronic-Structure
Theory*, Sec. 1.8) instead of Wick's theorem, so every step of a derivation is an
identity you can look up in the book.

**Documentation:** https://alqemi.readthedocs.io/ (getting started, cheatsheet, user
guide, and tutorials from MP2 to UHF-CCSD checked against Psi4 and PySCF).

## What it does

- **Commutator algebra** for fermion creation and annihilation operators, with exact
  rational coefficients. Each identity applied can be traced back to its HJO equation
  number.
- **Coupled-cluster building blocks**: Hamiltonians, cluster operators T<sub>n</sub>
  and Λ<sub>n</sub>, the BCH expansion, and projections onto excited determinants.
- **Spin integration** of spin-orbital equations into UHF α/β spin blocks.
- **Output** as LaTeX, or as Python functions that evaluate the equations with
  `numpy.einsum` (or `opt_einsum`), optionally grouped with P(ij)/P(ab) permutation
  operators.
- **Checked results**: every derivation is tested against brute-force fermion matrices,
  and the tutorials reproduce MP2, CCSD and UHF-CCSD energies from Psi4 and PySCF.

## Installation

ALQEMI is pure Python (3.11 or newer) with no run-time dependencies. Install it from
GitHub:

```bash
pip install git+https://github.com/malachikent/ALQEMI.git
```

or from a clone, for development:

```bash
git clone https://github.com/malachikent/ALQEMI.git
cd ALQEMI
pip install -e ".[test]"     # adds pytest, numpy and opt_einsum
pytest alqemi/tests
```

Running the generated code needs numpy. The numerical tutorials also need an SCF
program: [Psi4](https://psicode.org) or [PySCF](https://pyscf.org).

## Basic use

Evaluate a commutator. This is HJO equation (1.8.14) with an excitation operator on
the right:

```python
>>> from alqemi import Index, Space, OpString, cre, ann, comm, run
>>> p, q = Index("p"), Index("q")
>>> i, a = Index("i", Space.OCC), Index("a", Space.VIRT)
>>> print(run(comm(OpString((cre(p), ann(q))), OpString((cre(a), ann(i))))))
δ_qa a†_p a_i - δ_pi a†_a a_q
```

Derive the CCSD energy from the BCH expansion of the Hamiltonian:

```python
>>> from alqemi import hamiltonian, cluster, bch, projection
>>> H, T = hamiltonian(), cluster(1) + cluster(2)
>>> energy = projection(0, bch(H, T, order=2))
>>> print(energy)
Σ_{i} f^{i}_{i} - 1/2 Σ_{i,j} v^{ij}_{ij} + Σ_{a,i} f^{i}_{a} t^{a}_{i} + 1/2 Σ_{a,b,i,j} t^{a}_{i} t^{b}_{j} v^{ji}_{ba} - 1/4 Σ_{a,b,i,j} t^{ab}_{ij} v^{ij}_{ba}
```

Print it as LaTeX:

```python
>>> from alqemi import latex
>>> print(latex(energy, lhs="E_{CC}"))
E_{CC} = \sum_{i} f^{i}_{i} - \frac{1}{2} \sum_{ij} \langle ij \| ij \rangle + \sum_{ai} f^{i}_{a}\, t^{a}_{i} + \frac{1}{2} \sum_{abij} t^{a}_{i}\, t^{b}_{j}\, \langle ji \| ba \rangle - \frac{1}{4} \sum_{abij} t^{ab}_{ij}\, \langle ij \| ba \rangle
```

Or write it as a Python function:

```python
>>> from alqemi import einsum_code
>>> print(einsum_code(energy, "ccsd_energy"))
import numpy as np


def ccsd_energy(moeris, t1, t2):
    r = 0.0
    # Σ_{i} f^{i}_{i}
    r += np.einsum("ii->", moeris.f_OO, optimize=True)
    # -1/2 Σ_{i,j} v^{ij}_{ij}
    r -= 0.5 * np.einsum("ijij->", moeris.g_OOOO, optimize=True)
    # Σ_{a,i} f^{i}_{a} t^{a}_{i}
    r += np.einsum("ia,ia->", moeris.f_OV, t1, optimize=True)
    # 1/2 Σ_{a,b,i,j} t^{a}_{i} t^{b}_{j} v^{ji}_{ba}
    r += 0.5 * np.einsum("ia,jb,jiba->", t1, t1, moeris.g_OOVV, optimize=True)
    # -1/4 Σ_{a,b,i,j} t^{ab}_{ij} v^{ij}_{ba}
    r -= 0.25 * np.einsum("ijab,ijba->", t2, moeris.g_OOVV, optimize=True)
    return r
```

`moeris` holds the integral blocks (`f_OV`, `g_OOVV`, ...) and `t1`, `t2` the
amplitudes, occupied indices first. The
[tutorials](https://alqemi.readthedocs.io/en/latest/tutorials/index.html) build these
from a Psi4 or PySCF calculation and solve CCD, CCSD, UHF-CCSD and Λ-CCD from start
to finish.

## License

ALQEMI is released under the GNU Lesser General Public License v3.0 or later. See
[LICENSE](LICENSE).

### Copyright

Copyright (c) 2026, Malachi Kent

#### Acknowledgements

Project based on the
[Computational Molecular Science Python Cookiecutter](https://github.com/molssi/cookiecutter-cms) version 1.11.
