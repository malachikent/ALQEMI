BCH and projections
===================

The similarity-transformed Hamiltonian
--------------------------------------

``bch(H, T, order)`` evaluates the Baker–Campbell–Hausdorff series

.. math::

   e^{-T} H e^{T} = H + [H, T] + \frac{1}{2!}[[H, T], T] + \frac{1}{3!}[[[H, T], T], T]
                    + \frac{1}{4!}[[[[H, T], T], T], T] + \cdots

up to ``order`` nested commutators. Each nested commutator is evaluated and simplified
before the next one is formed. For a two-body H the series ends after order 4, where
it is exact. The factors 1/k! are always written out: no factor is folded into a
coefficient you cannot trace back.

Projections
-----------

``vacuum_expectation(x)`` is ⟨HF\|x\|HF⟩. ``projection(n, x)`` is ⟨μ\ :sub:`n`\|x\|HF⟩,
the projection onto the n-fold excited determinant, with free indices a, b, ... and
i, j, .... Together they give energies and residuals:

>>> from alqemi import bch, cluster, hamiltonian, projection, vacuum_expectation
>>> H, T1 = hamiltonian(), cluster(1)
>>> print(vacuum_expectation(bch(H, T1, order=2)))
Σ_{i} f^{i}_{i} - 1/2 Σ_{i,j} v^{ij}_{ij} + Σ_{a,i} f^{i}_{a} t^{a}_{i} + 1/2 Σ_{a,b,i,j} t^{a}_{i} t^{b}_{j} v^{ji}_{ba}
>>> print(projection(1, bch(H, T1, order=1)))
f^{a}_{i} + Σ_{b} f^{a}_{b} t^{b}_{i} - Σ_{j} f^{j}_{i} t^{a}_{j} - Σ_{b,j} t^{b}_{j} v^{ja}_{ib}

A free index of ``x`` with one of the projection's own names is an error, so a
projection never silently renames.

Right and two-sided projections
-------------------------------

``projection(bra, A, ket)`` is ⟨μ\ :sub:`bra`\|A\|ν\ :sub:`ket`⟩ for any operator A;
rank 0 is \|HF⟩ and ``ket`` defaults to 0. The result is a *block* of the matrix: an
expression whose free indices run over all determinants of the two ranks.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Call
     - Meaning
     - Usual name (A = e\ :sup:`-T` X e\ :sup:`T`)
   * - ``projection(n, A)``
     - ⟨μ\ :sub:`n`\|A\|HF⟩
     - ξ vector, amplitude equations
   * - ``projection(0, A, n)``
     - ⟨HF\|A\|μ\ :sub:`n`⟩
     - η vector
   * - ``projection(m, A, n)``
     - ⟨μ\ :sub:`m`\|A\|ν\ :sub:`n`⟩
     - a block of a Jacobian-type matrix

The bra's free indices are a, b, c / i, j, k. The ket uses the same names when the bra
is \|HF⟩, and d, e, f / l, m, n when both sides are excited (then each rank is at most
3). ``excitation(n, ket=True)`` builds τ\ :sub:`ν` with the ket names, for brackets
such as the property Jacobian ⟨μ\|[A, τ\ :sub:`ν`]\|HF⟩:

>>> from alqemi import comm, excitation, one_electron_operator
>>> T = cluster(1) + cluster(2)
>>> Xbar = bch(one_electron_operator(), T, order=2)
>>> print(projection(0, Xbar, 1))
x^{i}_{a}
>>> print(projection(1, comm(Xbar, excitation(1, ket=True))))
δ_il x^{a}_{d} - δ_ad x^{l}_{i} - Σ_{b} δ_ad t^{b}_{i} x^{l}_{b} - Σ_{j} δ_il t^{a}_{j} x^{j}_{d}

Multiplied on a vector of amplitudes R instead, the Jacobian needs no ket indices:
``projection(1, comm(Xbar, cluster(1, name="r")))``. Two-sided blocks hold Kronecker
deltas, which code generation does not support yet.

Ionization and attachment
-------------------------

Nothing in the algebra assumes that an operator keeps the number of electrons, so the
same tools derive electron binding energies. ``ionization(n)`` and ``attachment(n)``
build the states of N − 1 and N + 1 electrons (free indices, like ``excitation``);
``ionization_operator(n)`` and ``attachment_operator(n)`` build the EOM amplitude
operators R\ :sub:`n` (summed, like ``cluster``). Any of these states can be the bra
or the ket of ``projection``:

>>> from alqemi import attachment, ionization, ionization_operator
>>> print(ionization(2))
a†_a a_j a_i
>>> print(attachment(2))
a†_a a†_b a_i
>>> print(ionization_operator(2))
1/2 Σ_{a1,i1,i2} r^{a1}_{i1i2} a†_a1 a_i2 a_i1
>>> R = ionization_operator(1) + ionization_operator(2)
>>> print(projection(ionization(1), comm(H, R)))
-Σ_{j} f^{j}_{i} r_{j} + Σ_{a,j} f^{j}_{a} r^{a}_{ij} - 1/2 Σ_{a,j,k} r^{a}_{jk} v^{jk}_{ia}

With the similarity-transformed H̄ in place of H, ⟨μ\|[H̄, R]\|HF⟩ is the EOM-IP-CC
σ vector. A state written by hand (one operator string with free indices) works the
same way. A projection between different electron numbers is zero. Spin integration
of these states (UHF) is not available yet.

How far to expand
-----------------

The projections need only a few orders. H is at most two-body, so H can contract with
at most four T's. The excitation rank of H · T1\ :sup:`a` T2\ :sup:`b` with every T
contracted is at least a + 2b − 2:

.. list-table::
   :header-rows: 1
   :widths: 40 20 40

   * - Quantity
     - order
     - why
   * - energy, any CC
     - 2
     - rank 0 needs a + 2b ≤ 2
   * - CCD doubles
     - 2
     - T2² is the most H can reach with rank 2
   * - CCSD singles
     - 3
     - a + 2b ≤ 3
   * - CCSD doubles
     - 4, but only T1\ :sup:`4`
     - a + b = 4 and a + 2b ≤ 4 forces b = 0

``bch(H, T1 + T2, order=4)`` is exact but slow, because the full fourth-order operator
is large. :doc:`../tutorials/04_ccsd` uses order 3 for T1 + T2 and adds the single
fourth-order T1 term. The result is identical and takes seconds.

Two facts worth knowing
-----------------------

* For a one-body operator U, each commutator with T contracts one of U's two
  operators, so the series ends after the double commutator:
  e\ :sup:`-T` U e\ :sup:`T` = U + [U, T] + ½[[U, T], T] (``bch(U, T, order=2)``).
  The double commutator is not zero: ½⟨μ\ :sub:`1`\|[[U, T1], T1]\|HF⟩ =
  −Σ t\ :sup:`a`\ :sub:`j` t\ :sup:`b`\ :sub:`i` u\ :sup:`j`\ :sub:`b`.
* After the brackets are evaluated, ``vacuum_expectation`` drops every term whose
  operators cannot take \|HF⟩ back to itself (unbalanced occupations), before it
  reduces the rest. Terms that cannot reach rank n cost little.
