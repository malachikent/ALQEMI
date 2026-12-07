How to build an operator
========================

ALQEMI's builders (``hamiltonian``, ``cluster``, ``one_electron_operator``,
``ionization_operator``, ...) cover the usual operators. When the one you need is not
there, build it yourself in one of three ways, from the easiest up. Everything below
works with ``comm``, ``bch``, ``projection``, ``spin_integrate`` and ``einsum_code``
like a builder's output.

Combine the builders
--------------------

Operators are ``Expr`` objects. They can be added, subtracted, negated and multiplied
by a number with ``scale`` (an ``int`` or ``Fraction``):

>>> from alqemi import cluster
>>> print(cluster(1) + cluster(2))
Σ_{a1,i1} t^{a1}_{i1} a†_a1 a_i1 + 1/4 Σ_{a1,a2,i1,i2} t^{a1a2}_{i1i2} a†_a1 a†_a2 a_i2 a_i1

>>> print(cluster(1).scale(2))
2 Σ_{a1,i1} t^{a1}_{i1} a†_a1 a_i1

The dummies in the sum above are both
called a1, i1: that is fine, because each term sums over its own. Brackets and
projections keep the terms apart. Only when you put terms together by hand (next
sections) should they share one ``IndexPool``, so their dummies get distinct names:

>>> from alqemi import IndexPool
>>> pool = IndexPool()
>>> print(cluster(1, pool=pool))
Σ_{a1,i1} t^{a1}_{i1} a†_a1 a_i1
>>> print(cluster(2, pool=pool))
1/4 Σ_{a2,a3,i2,i3} t^{a2a3}_{i2i3} a†_a2 a†_a3 a_i3 a_i2

One tensor, one string: ``tensor_operator``
-------------------------------------------

``tensor_operator(name, upper, lower)`` builds Σ X\ :sup:`upper`\ :sub:`lower`
a†...a†  a...a: one tensor times one string, summed over its indices. ``upper``
lists the spaces of the creators and ``lower`` those of the annihilators
(``Space.OCC``, ``Space.VIRT`` or ``Space.GENERAL``). The annihilators are written in
reverse order, as in a\ :sub:`j` a\ :sub:`i`.

The default coefficient is 1/n! for each space within each group, which counts every
distinct operator once for an antisymmetric tensor. A triples cluster operator gets
1/(3! 3!) = 1/36, and it is exactly ``cluster(3)``:

>>> from alqemi import Space, simplify, tensor_operator
>>> O, V, G = Space.OCC, Space.VIRT, Space.GENERAL
>>> t3 = tensor_operator("t", [V, V, V], [O, O, O])
>>> print(t3)
1/36 Σ_{a1,a2,a3,i1,i2,i3} t^{a1a2a3}_{i1i2i3} a†_a1 a†_a2 a†_a3 a_i3 a_i2 a_i1
>>> len(simplify(t3 - cluster(3)))
0

Other options: ``coeff=`` replaces the coefficient (an ``int`` or ``Fraction``),
``swap=`` gives the tensor's symmetry between its upper and lower groups (see
:doc:`tensors`), ``normal_ordered=True`` writes the normal-ordered string, and
``pool=`` shares an ``IndexPool``.

**Double ionization.** No builder removes two electrons, but the operator is one
line, R = ½ Σ r\ :sub:`ij` a\ :sub:`j` a\ :sub:`i`:

>>> r = tensor_operator("r", [], [O, O])
>>> print(r)
1/2 Σ_{i1,i2} r_{i1i2} a_i2 a_i1

Its DIP-EOM equation ⟨ij\| [H, R] \|HF⟩ needs the bra a\ :sub:`j` a\ :sub:`i`,
which is built by hand in the next section:

>>> from alqemi import Expr, Index, OpString, Term, ann, comm, hamiltonian, projection
>>> i, j = Index("i", O), Index("j", O)
>>> dip = Expr((Term(1, (), (OpString((ann(j), ann(i))),)),))
>>> print(projection(dip, comm(hamiltonian(), r)))
-Σ_{k} f^{k}_{j} r_{ik} + Σ_{k} f^{k}_{i} r_{jk} - 1/2 Σ_{k,l} r_{kl} v^{lk}_{ij}

**A two-electron perturbation.** W = ¼ Σ w\ :sup:`pq`\ :sub:`rs` a†\ :sub:`p`
a†\ :sub:`q` a\ :sub:`s` a\ :sub:`r` over general indices, symmetric like v:

>>> from alqemi import Swap
>>> w = tensor_operator("w", [G, G], [G, G], swap=Swap.SYMMETRIC)
>>> print(w)
1/4 Σ_{p1,p2,p3,p4} w^{p1p2}_{p3p4} a†_p1 a†_p2 a_p4 a_p3
>>> print(projection(0, comm(w, cluster(2))))
-1/4 Σ_{a,b,i,j} t^{ab}_{ij} w^{ij}_{ba}

By hand
-------

Anything else is a sum of terms, each a coefficient, tensors, one operator string
and the indices it sums over:
``Term(coeff, scalars, factors, summed)``, with strings made from ``cre`` (a†) and
``ann`` (a). An index that is not summed is free: the result depends on it. The DIP
bra above is a single string with free i and j:

>>> print(dip)
a_j a_i

Use this for operators that are not one tensor times one string. The orbital
rotation κ = Σ k\ :sup:`a`\ :sub:`i` (a†\ :sub:`a` a\ :sub:`i` − a†\ :sub:`i`
a\ :sub:`a`) is anti-Hermitian; its second string has the indices the other way round,
which ``tensor_operator`` cannot write with the same tensor:

>>> from alqemi import Tensor, cre
>>> a = Index("a", V)
>>> k = Tensor("k", (a,), (i,))
>>> kappa = Expr((
...     Term(1, (k,), (OpString((cre(a), ann(i))),), frozenset({a, i})),
...     Term(-1, (k,), (OpString((cre(i), ann(a))),), frozenset({a, i})),
... ))
>>> print(kappa)
Σ_{a,i} k^{a}_{i} a†_a a_i - Σ_{a,i} k^{a}_{i} a†_i a_a
>>> print(projection(0, comm(hamiltonian(), kappa)))
2 Σ_{a,i} f^{i}_{a} k^{a}_{i}

This is the orbital gradient: ⟨HF\| [H, κ] \|HF⟩ = 2 Σ f\ :sup:`i`\ :sub:`a`
k\ :sup:`a`\ :sub:`i`, zero for HF orbitals.

Checklist
---------

* **The coefficient.** ``tensor_operator`` uses 1/n! per space within each group.
  If your definition counts terms differently (restricted sums, a different
  prefactor), pass ``coeff=``.
* **Dummy names.** Terms you put in one ``Expr`` by hand must not reuse a summed
  name with a different meaning: build them with one ``IndexPool`` (``pool=``).
  Free indices must not clash with another operand's free indices.
* **Normal order.** ``normal_ordered=True`` needs occupied and virtual indices; with
  ``Space.GENERAL`` it raises ``ValueError``.
* **Odd strings.** Commute two strings unless both have odd length: then use the
  anticommutator ``acomm``. A commutator of two odd strings has no rank-reducing
  expansion and raises ``UnsupportedBracket``:

  >>> from alqemi import UnsupportedBracket, acomm, attachment, ionization, run
  >>> try:
  ...     run(comm(ionization(1), attachment(1)))
  ... except UnsupportedBracket:
  ...     print("use acomm")
  use acomm
  >>> print(run(acomm(ionization(1), Expr((Term(1, (), (OpString((cre(j),)),)),)))))
  δ_ij

* **Check against a known case.** If your operator should equal something ALQEMI
  already builds, ``simplify(A - B)`` has no terms (as for ``t3`` above). Otherwise
  project a simple bracket and compare it with a formula you trust.
