Code generation
===============

``einsum_code(expr, name)`` returns the source of a Python function that evaluates an
operator-free expression, such as an energy or a residual, with ``numpy.einsum``:

>>> from alqemi import bch, cluster, einsum_code, hamiltonian, vacuum_expectation
>>> energy = vacuum_expectation(bch(hamiltonian(), cluster(2), order=1))
>>> print(einsum_code(energy, "ccd_energy"))
import numpy as np
<BLANKLINE>
<BLANKLINE>
def ccd_energy(moeris, t2):
    r = 0.0
    # Σ_{i} f^{i}_{i}
    r += np.einsum("ii->", moeris.f_OO, optimize=True)
    # -1/2 Σ_{i,j} v^{ij}_{ij}
    r -= 0.5 * np.einsum("ijij->", moeris.g_OOOO, optimize=True)
    # -1/4 Σ_{a,b,i,j} t^{ab}_{ij} v^{ij}_{ba}
    r -= 0.25 * np.einsum("ijab,ijba->", t2, moeris.g_OOVV, optimize=True)
    return r

Use it with ``exec``, or write it to a ``.py`` file and import it
(:doc:`../tutorials/04_ccsd`).

The integral object
-------------------

The function reads every integral from one argument, ``moeris``, by attribute:

* ``moeris.f_XY``: Fock block, ``f[p, q]`` = f\ :sup:`p`\ :sub:`q` (``h_XY`` for the
  core Hamiltonian).
* ``moeris.g_WXYZ``: antisymmetrized integral, ``g[p, q, r, s]`` = ⟨pq‖rs⟩.

Block letters give the space of each axis, **occupied axes first** (OOVV order). Only
canonical blocks are read. The code uses the symmetries of f and ⟨pq‖rs⟩ to turn any
other block into a canonical one, so you only need these:

* spin-orbital: ``f_OO f_OV f_VV``, ``g_OOOO g_OOOV g_OOVV g_OVOV g_OVVV g_VVVV``;
* UHF: the same with upper case for α and lower case for β, plus the αβ blocks
  ``g_OoOo g_OoOv g_oOoV g_OoVv g_OvOv g_oVoV g_OvVv g_oVvV g_VvVv``, which is
  21 two-electron blocks in all.

Amplitudes are positional arguments in OOVV order: ``t2[i, j, a, b]`` =
t\ :sup:`ab`\ :sub:`ij`. They are named ``t1``, ``t2``, or ``t2_OoVv`` and so on
with spin.

Options
-------

``integrals=`` maps tensor names to access templates, and ``amplitudes=`` sets the
argument names:

>>> print(einsum_code(energy, "e", integrals={"f": "F.{block}", "v": "eri.{block}"}, amplitudes="T{rank}"))
import numpy as np
<BLANKLINE>
<BLANKLINE>
def e(F, eri, T2):
    r = 0.0
    # Σ_{i} f^{i}_{i}
    r += np.einsum("ii->", F.OO, optimize=True)
    # -1/2 Σ_{i,j} v^{ij}_{ij}
    r -= 0.5 * np.einsum("ijij->", eri.OOOO, optimize=True)
    # -1/4 Σ_{a,b,i,j} t^{ab}_{ij} v^{ij}_{ba}
    r -= 0.25 * np.einsum("ijab,ijba->", T2, eri.OOVV, optimize=True)
    return r

* ``backend="opt_einsum"`` uses ``opt_einsum.contract`` instead of ``np.einsum``.
* ``group=True`` evaluates each (1 − P\ :sub:`ij`)(1 − P\ :sub:`ab`) group once into
  ``tmp`` and adds its permutations with ``swapaxes``. The numbers are identical to
  term-by-term code, and there are fewer contractions:

.. code-block:: python

   # (1 - P_ij)(1 - P_ab) -Σ_{c,k} t^{cb}_{ik} v^{ka}_{jc}
   tmp = np.einsum("ikcb,kajc->ijab", t2, moeris.g_OVOV, optimize=True)
   r -= tmp - tmp.swapaxes(0, 1) - tmp.swapaxes(2, 3) + tmp.swapaxes(0, 1).swapaxes(2, 3)

Other operators
---------------

The one-electron operator x of ``one_electron_operator()`` is read from a second
object, ``mopris`` (``mopris.g_OO``, ``mopris.g_OV``, ``mopris.g_VV``; UHF adds
``g_oo``, ``g_ov``, ``g_vv``), since property integrals are usually kept apart from
the ERIs. A function that needs both takes ``(moeris, mopris, ...)``.

Any tensor can be an integral. To read a property operator ``u`` from ``moeris.u_OV``
and so on, add ``"u": "moeris.u_{block}"`` to ``integrals``. The helper classes in
:doc:`../tutorials/index` build such blocks from AO matrices.

Resolution of the identity
--------------------------

``resolution_of_identity`` (RI, density fitting) rewrites a finished equation with
three-index factors B\ :sup:`Q`\ :sub:`pq` in place of every v\ :sup:`pq`\ :sub:`rs`:
⟨pq‖rs⟩ = (pr\|qs) − (ps\|qr) ≈ Σ\ :sub:`Q` B\ :sup:`Q`\ :sub:`pr` B\ :sup:`Q`\ :sub:`qs`
− Σ\ :sub:`Q` B\ :sup:`Q`\ :sub:`ps` B\ :sup:`Q`\ :sub:`qr`. Auxiliary indices are
Q, P, R, S, ... (``Space.AUX``). Apply it before or after ``spin_integrate``: with spin,
products such as B\ :sup:`Q`\ :sub:`Ia` (opposite spins) are dropped as zero.

>>> from alqemi import cluster, comm, einsum_code, hamiltonian, projection, resolution_of_identity
>>> e = resolution_of_identity(projection(0, comm(hamiltonian(), cluster(2))))
>>> print(e)
-1/2 Σ_{Q,a,b,i,j} B^{Q}_{ia} B^{Q}_{jb} t^{ba}_{ij}
>>> print(einsum_code(e, "e_mp2"))
import numpy as np
<BLANKLINE>
<BLANKLINE>
def e_mp2(B_OV, t2):
    r = 0.0
    # -1/2 Σ_{Q,a,b,i,j} B^{Q}_{ia} B^{Q}_{jb} t^{ba}_{ij}
    r -= 0.5 * np.einsum("Qia,Qjb,ijba->", B_OV, B_OV, t2, optimize=True)
    return r
<BLANKLINE>

The factors are arguments named ``B_OO``, ``B_OV``, ``B_VV`` (``B_oo``, ``B_ov``,
``B_vv`` for beta spin), occupied axes first and the auxiliary axis in front:
``B_OV[Q, i, a]``. ALQEMI does not build them: take them from Psi4, PySCF or
VeloxChem (for example Psi4's ``Bov[Q, i, a]``). ``name=`` renames the factor and
``integral=`` picks another integral tensor.

Deltas are not supported yet: generate code only from expressions without free deltas.
