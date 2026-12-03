"""Fermi-vacuum projections: <HF| A |HF>, <mu| A |HF>, <HF| A |nu>, <mu| A |nu>; no Wick.

|mu> = tau_mu |HF> and <mu| = <HF| tau_mu^dagger (HJO's CC notation), so every
projection is a vacuum expectation value. It is evaluated in four steps:

1. ``run``: brackets are expanded.
2. Split: each summed GENERAL index becomes an OCC copy and a VIRT copy of its term
   (DESIGN_DECISIONS, Step 9). Copies that change the number of occupied or virtual
   electrons are dropped at once: they are exactly 0 (Step 10). Afterwards every
   operator kills exactly one side of the vacuum: a_a (virtual) and a+_i (occupied)
   kill |HF>; a+_a and a_i kill <HF|.
3. Absorb killers. For the rightmost |HF>-killer K of a string X K Y,
       <HF| X K Y |HF> = <HF| X [K, Y](+) |HF>
   because K|HF> = 0: an anticommutator if len(Y) is odd, else a commutator, so the
   bracket is always rank-reducing (decision 6). With no |HF>-killer every operator
   kills <HF|, and a killer at the end kills |HF>: both terms are 0. The bracket is
   evaluated by IdentityExpand and DeltaEvaluate, and the step repeats until no
   operators remain.
4. Simplify, once (it is the costly stage, so it is not run inside the loop).
"""
from __future__ import annotations

import itertools
from typing import List, Optional

from alqemi.builders import excitation
from alqemi.core.expr import Bracket, BracketKind, Expr, Term, as_expr, multiply
from alqemi.core.indices import Space
from alqemi.core.operators import Kind, Op, OpString
from alqemi.core.pool import IndexPool
from alqemi.pipeline.delta_evaluate import delta_evaluate
from alqemi.pipeline.identity_expand import identity_expand
from alqemi.pipeline.run import run
from alqemi.pipeline.simplify import simplify


def vacuum_expectation(x) -> Expr:
    """``<HF| x |HF>`` as operator-free, simplified terms.

    Raises ValueError for a free GENERAL index (its value depends on its space);
    UnsupportedBracket and DanglingSum propagate.
    """
    expr = run(x)
    for term in expr:
        general = sorted(ix.name for ix in term.free_indices if ix.space is Space.GENERAL)
        if general:
            raise ValueError(f"free general index {general[0]}: give it the OCC or VIRT space")
    pool = IndexPool()
    pending: List[Term] = [
        copy for term in expr for copy in _split(term, pool) if _conserves_occupations(copy)
    ]
    done: List[Term] = []
    while pending:
        following: List[Term] = []
        for term in pending:
            if not term.factors:
                done.append(term)
                continue
            step = _absorb_killer(term)
            if step is not None:  # None: the term is 0
                following.extend(delta_evaluate(identity_expand(step, pool)).terms)
        pending = following
    return simplify(Expr(tuple(done)))


def projection(bra, x, ket=0) -> Expr:
    """``<bra| x |ket> = <HF| tau_bra^dagger x tau_ket |HF>``; rank 0 is ``|HF>``.

    ``bra`` and ``ket`` are excitation ranks (ints) or state operators (one operator
    string, coefficient 1, free indices: ``excitation``, ``ionization``,
    ``attachment`` or one written by hand). ``projection(n, x)`` is
    ``<mu_n| x |HF>``, ``projection(0, x, n)`` is ``<HF| x |mu_n>``. The result is a
    block of the matrix: its free indices are those of the bra and ket. An int ket
    is named like the bra (a, b / i, j) when the bra is ``|HF>``, else d, e, f /
    l, m, n, and then both int ranks are at most 3 (decision 17).
    Raises ValueError for a bad bra or ket, bra and ket sharing a free name, or a
    free index of x with one of their names.
    """
    bra_string = _state_string(bra, "bra", ket_names=False)
    ket_string = _state_string(ket, "ket", ket_names=bra_string is not None)
    if isinstance(bra, int) and isinstance(ket, int) and bra and ket and max(bra, ket) > 3:
        raise ValueError(f"with both sides excited each rank is at most 3, got {bra} and {ket}")
    if bra_string is None and ket_string is None:
        return vacuum_expectation(x)
    xe = as_expr(x)
    bra_names = {ix.name for ix in bra_string.indices} if bra_string is not None else set()
    ket_names = {ix.name for ix in ket_string.indices} if ket_string is not None else set()
    if bra_names & ket_names:
        raise ValueError(f"bra and ket share free indices {sorted(bra_names & ket_names)}")
    clash = (bra_names | ket_names) & {ix.name for ix in xe.free_indices}
    if clash:
        raise ValueError(f"free indices {sorted(clash)} of x clash with the projection's own")
    pool = IndexPool()
    if bra_string is not None:
        dagger = OpString(tuple(op.adjoint() for op in reversed(bra_string)))
        xe = multiply(as_expr(dagger), xe, pool)
    if ket_string is not None:
        xe = multiply(xe, as_expr(ket_string), pool)
    return vacuum_expectation(xe)


def _state_string(state, side: str, *, ket_names: bool) -> Optional[OpString]:
    """The operator string of a bra or ket (None for |HF>), validated."""
    if isinstance(state, int) and not isinstance(state, bool):
        top = len("ijklmno")  # excitation(n) names at most 7 of each
        if not 0 <= state <= top:
            raise ValueError(f"{side} rank must be an integer from 0 to {top}, got {state!r}")
        if state == 0:
            return None
        if ket_names and state > 3:
            raise ValueError(f"with both sides excited each rank is at most 3, got {state}")
        (term,) = excitation(state, ket=ket_names).terms
        return term.factors[0]
    if not isinstance(state, Expr):
        raise ValueError(f"{side} must be an int or a state operator, got {state!r}")
    if len(state.terms) != 1:
        raise ValueError(f"a {side} state is one term, got {len(state.terms)}")
    (term,) = state.terms
    if term.coeff != 1 or term.scalars or term.summed or len(term.factors) != 1 or not isinstance(
        term.factors[0], OpString
    ):
        raise ValueError(f"a {side} state is one operator string with coefficient 1, got {term}")
    return term.factors[0]


# ---- internals --------------------------------------------------------------------
def _split(term: Term, pool: IndexPool) -> List[Term]:
    """One copy of ``term`` per OCC/VIRT choice for each summed GENERAL index."""
    general = sorted((ix for ix in term.summed if ix.space is Space.GENERAL), key=lambda ix: ix.name)
    if not general:
        return [term]
    copies = []
    avoid = set(term.all_names)
    for spaces in itertools.product((Space.OCC, Space.VIRT), repeat=len(general)):
        mapping = {}
        for ix, space in zip(general, spaces):
            new = pool.fresh(space, avoid)
            avoid.add(new.name)
            mapping[ix] = new
        # Term.rename keeps spaces; here narrowing the space is the point.
        copies.append(term._rename(mapping))
    return copies


def _conserves_occupations(term: Term) -> bool:
    """False if the operators change the occupied or the virtual electron count.

    |HF> has definite occupied and virtual counts, so such a string maps it to an
    orthogonal state and the term's expectation value is exactly 0 (particle-number
    conservation; no Wick's theorem).
    """
    change = {Space.OCC: 0, Space.VIRT: 0}
    for string in term.factors:
        for op in string:
            change[op.index.space] += 1 if op.kind is Kind.CRE else -1
    return change[Space.OCC] == 0 and change[Space.VIRT] == 0


def _kills_ket(op: Op) -> bool:
    """a_a (virtual) and a+_i (occupied) annihilate |HF>."""
    return (op.kind is Kind.ANN) == (op.index.space is Space.VIRT)


def _absorb_killer(term: Term) -> Optional[Term]:
    """The term with its rightmost |HF>-killer absorbed into a bracket, or None if 0."""
    (string,) = term.factors  # bracket-free and merged: one operator string
    ops = list(string)
    killers = [n for n, op in enumerate(ops) if _kills_ket(op)]
    if not killers or killers[-1] == len(ops) - 1:
        return None
    n = killers[-1]
    rest = OpString(tuple(ops[n + 1 :]))
    kind = BracketKind.ACOMM if len(rest) % 2 else BracketKind.COMM
    bracket = Bracket(kind, Term(factors=(OpString((ops[n],)),)), Term(factors=(rest,)))
    return Term(term.coeff, term.scalars, (OpString(tuple(ops[:n])), bracket), term.summed)
