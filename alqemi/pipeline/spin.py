"""Spin integration for UHF: spin-orbital equations to their alpha/beta spin blocks.

``spin_integrate`` works on projected, tensor-only equations (DESIGN_DECISIONS,
Step 12). The free indices get the canonical spin blocks: alpha before beta within
the occupied and within the virtual free indices, with as many alpha occupied as
alpha virtual (Sz conserved), e.g. OOVV, OoVv, oovv; OV, ov; "" with no free
indices. Each summed index becomes an alpha and a beta copy of its term; a copy is
dropped when a tensor's upper spins differ from its lower spins, which is exact
because every operator conserves spin; then Simplify merges the copies. Alpha
indices are written in upper case, beta in lower case (names only: spin is the
Index's ``spin`` field, never parsed from the name). No Wick's theorem, no new algebra.

Ionization and attachment (Step 18b): with one free occupied (IP) or virtual (EA)
index more than the other kind, the first such index by name is the LEAD: it carries
the removed or added electron's spin sigma = alpha, then beta. The other free indices
follow the rule above. Keys spell the free indices in order, occupied then virtual,
the case applied afterwards (decision 18): IP O, o; OOV, Oov, oOV, oov; EA V, v; OVV,
oVv, OvV, ovv. A tensor whose ranks differ by one (R) carries sigma: its larger
group's spins minus its smaller group's spins are exactly {sigma}.
"""
from __future__ import annotations

import itertools
from collections import Counter
from typing import Dict, List

from alqemi.core.expr import Expr, Term, as_expr
from alqemi.core.indices import Index, Space, Spin
from alqemi.core.pool import IndexPool
from alqemi.core.tensor import Tensor
from alqemi.pipeline.simplify import simplify

A, B = Spin.ALPHA, Spin.BETA
_LETTER = {(Space.OCC, A): "O", (Space.OCC, B): "o", (Space.VIRT, A): "V", (Space.VIRT, B): "v"}


def spin_integrate(x) -> Dict[str, Expr]:
    """{block key: the block's equation}, keys in order k = n, ..., 0 alpha pairs
    (for IP/EA: the lead's sigma = alpha, then beta, outermost).

    Raises ValueError for operators, deltas, general indices, indices that already
    have a spin, tensors whose ranks differ by more than one, free occupied and
    virtual counts that differ by more than one, unequal-rank tensors when the free
    counts are equal, or free names that clash after the case change.
    """
    expr = as_expr(x)
    for term in expr:
        if term.factors:
            raise ValueError(f"term {term} has operators: project it first")
        for s in term.scalars:
            if not isinstance(s, Tensor):
                raise ValueError(f"{type(s).__name__} {s} is not supported by spin integration")
            if abs(len(s.upper) - len(s.lower)) > 1:
                raise ValueError(f"tensor {s}: its ranks differ by more than one")
        for ix in term.free_indices | term.summed:
            if ix.space is Space.GENERAL:
                raise ValueError(f"general index {ix.name}: spin integration needs OCC or VIRT indices")
            if ix.spin is not None:
                raise ValueError(f"index {ix.name} already has a spin")
    free = expr.free_indices
    occ = sorted((ix for ix in free if ix.space is Space.OCC), key=lambda ix: ix.name)
    virt = sorted((ix for ix in free if ix.space is Space.VIRT), key=lambda ix: ix.name)
    if abs(len(occ) - len(virt)) > 1:
        raise ValueError("free occupied and virtual counts differ by more than one")
    lead: List[Index] = []
    if len(occ) > len(virt):
        lead, occ = occ[:1], occ[1:]
    elif len(virt) > len(occ):
        lead, virt = virt[:1], virt[1:]
    elif any(len(s.upper) != len(s.lower) for term in expr for s in term.scalars):
        raise ValueError("a tensor has unequal ranks but the free counts are equal: no spin for it to carry")
    n = len(occ)
    blocks: Dict[str, Expr] = {}
    for sigma in ((A, B) if lead else (None,)):
        for k in range(n, -1, -1):
            spins = [A] * k + [B] * (n - k)
            mapping = {ix: _labelled(ix, sigma) for ix in lead}
            for group in (occ, virt):
                for ix, s in zip(group, spins):
                    mapping[ix] = _labelled(ix, s)
            names = [new.name for new in mapping.values()]
            if len(set(names)) != len(names):
                raise ValueError(f"free index names {sorted(ix.name for ix in free)} clash after spin labelling")
            order = lead + occ + virt if lead and lead[0].space is Space.OCC else occ + lead + virt
            key = "".join(_LETTER[(mapping[ix].space, mapping[ix].spin)] for ix in order)
            terms: List[Term] = []
            for term in expr:
                terms.extend(_spin_copies(term, mapping, set(names), sigma))
            blocks[key] = simplify(Expr(tuple(terms)))
    return blocks


def _labelled(ix: Index, spin: Spin) -> Index:
    return Index(ix.name.upper() if spin is A else ix.name.lower(), ix.space, spin)


def _spin_copies(term: Term, free_map, free_names, sigma=None) -> List[Term]:
    """Every alpha/beta choice for the summed indices of ``term`` that conserves spin."""
    pool = IndexPool()
    avoid = set(term.all_names) | free_names
    dummies = sorted((ix for ix in term.summed if ix.space is not Space.AUX), key=lambda ix: ix.name)
    fresh = {}
    for d in dummies:
        new = pool.fresh(d.space, avoid)
        avoid.add(new.name)
        fresh[d] = new.name
    out = []
    for spins in itertools.product((A, B), repeat=len(dummies)):
        mapping = dict(free_map)  # auxiliary dummies have no spin: one copy, unchanged
        for d, s in zip(dummies, spins):
            mapping[d] = Index(fresh[d], d.space, s)
        copy = term._rename(mapping)
        if all(_conserves_spin(t, sigma) for t in copy.scalars):
            out.append(copy)
    return out


def _conserves_spin(t: Tensor, sigma=None) -> bool:
    """Equal ranks: upper and lower indices carry the same spins (as multisets).
    Ranks that differ by one: the larger group carries exactly one extra spin, sigma."""
    up, lo = Counter(ix.spin for ix in t.upper), Counter(ix.spin for ix in t.lower)
    if len(t.upper) == len(t.lower):
        return up == lo
    big, small = (up, lo) if len(t.upper) > len(t.lower) else (lo, up)
    return big - small == Counter([sigma]) and not small - big
