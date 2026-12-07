"""Pipeline stage 4: Simplify.

The first stage allowed to merge terms and drop zeros, and the only one that
renames dummies for display (DESIGN_DECISIONS 12). The output's operator order is
never changed (decision 8). Two terms are alike when they are equal up to
  - renaming dummies within their spaces,
  - reading deltas as symmetric,
  - each tensor's symmetries (antisymmetry within its upper and its lower group,
    and its Swap), with the sign they bring, and
  - reordering operators within a run of adjacent creators or of adjacent
    annihilators, with the permutation's sign (decision 14: exact, never a delta).
A term equal to minus itself is zero. Dummies are only exchanged within the same
space and spin (Step 12); alpha dummies are relabelled with upper-case letters.

The like-term search tries renamings of the dummies, but only among dummies with
equal name-free fingerprints (Step 10); see ``_fingerprints``.
"""
from __future__ import annotations

import itertools
from fractions import Fraction
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple

from alqemi.core.expr import Bracket, Delta, ElementaryBracket, Expr, Term, as_expr
from alqemi.core.indices import Index, Space, Spin
from alqemi.core.operators import OpString
from alqemi.core.tensor import Swap, Tensor

# Textbook letters for dummies, then a numbered fallback (i1, a1, p1, ...).
LETTERS = {Space.OCC: "ijklmno", Space.VIRT: "abcdefgh", Space.GENERAL: "pqrstuvw", Space.AUX: "QPRSTUVW"}
FALLBACK_PREFIX = {Space.OCC: "i", Space.VIRT: "a", Space.GENERAL: "p", Space.AUX: "Q"}


def simplify(x) -> Expr:
    """Merge like terms, drop zero terms, and relabel dummies to letters."""
    expr = _checked(x)
    keys: List[tuple] = []
    first: Dict[tuple, Term] = {}
    first_sign: Dict[tuple, int] = {}
    total: Dict[tuple, Fraction] = {}
    for term in expr:
        like = _like_key(term)
        if like is None:  # the term equals minus itself
            continue
        key, sign = like  # term = sign * coeff * (canonical form)
        if key not in first:
            keys.append(key)
            first[key] = term
            first_sign[key] = sign
            total[key] = Fraction(0)
        total[key] += term.coeff * sign
    # Written in the first occurrence's form: canonical form = first_sign * that form.
    merged = tuple(
        Term(first_sign[key] * total[key], first[key].scalars, first[key].factors, first[key].summed)
        for key in keys
        if total[key] != 0
    )
    return relabel_dummies(Expr(merged))


def relabel_dummies(x) -> Expr:
    """Rename each term's dummies to the first free letters of their space."""
    expr = _checked(x)
    taken_by_free = {ix.name for term in expr for ix in term.free_indices}
    return Expr(tuple(_relabel_term(term, taken_by_free) for term in expr))


# ---- like terms -------------------------------------------------------------------
IndexKey = Tuple[str, str, str]
Namer = Callable[[Index], IndexKey]


def _like_key(term: Term) -> Optional[Tuple[tuple, int]]:
    """(key, sign) with term = sign * coeff * (the canonical form named by key); None if 0.

    The coefficient is not part of the key. Dummies are grouped by fingerprint;
    every renaming within each group is tried and the smallest key kept. Operator
    runs and tensors are put in canonical order for each renaming. If the smallest
    key is reached with both signs, the term equals minus itself.
    """
    prints = _fingerprints(term)
    groups: Dict[tuple, List[Index]] = {}
    for d in sorted(term.summed, key=_spin_key):
        groups.setdefault(prints[d], []).append(d)
    fingerprints = sorted(groups)  # a name-free order of the groups
    deltas = [s for s in term.scalars if isinstance(s, Delta)]
    tensors = [s for s in term.scalars if isinstance(s, Tensor)]

    best = None
    signs: Set[int] = set()
    for orders in itertools.product(*(itertools.permutations(groups[f]) for f in fingerprints)):
        # Placeholders are numbered through the groups in fingerprint order. They
        # start with "\0", so they can never equal a real name.
        placeholder: Dict[Index, IndexKey] = {}
        for order in orders:
            for d in order:
                placeholder[d] = ("\0" + str(len(placeholder)).zfill(4), d.space.value, _spin(d))

        def name(ix: Index) -> IndexKey:
            return placeholder.get(ix, (ix.name, ix.space.value, _spin(ix)))

        sign = 1
        string_keys = []
        for string in term.factors:
            canon = _canonical_string(string, name)
            if canon is None:
                return None
            string_keys.append(canon[0])
            sign *= canon[1]
        tensor_keys = []
        for t in tensors:
            canon = _canonical_tensor(t, name)
            if canon is None:
                return None
            tensor_keys.append(canon[0])
            sign *= canon[1]
        key = (
            tuple(string_keys),
            tuple(sorted(tuple(sorted((name(d.p), name(d.q)))) for d in deltas)),
            tuple(sorted(tensor_keys)),
            tuple(sorted(name(d) for d in term.summed)),
        )
        if best is None or key < best:
            best, signs = key, {sign}
        elif key == best:
            signs.add(sign)
    if len(signs) > 1:
        return None
    return best, signs.pop()


def _fingerprints(term: Term) -> Dict[Index, tuple]:
    """For each dummy: (space, sorted occurrences), with no dummy names in it.

    An occurrence is one of
      - an operator: ("op", kind, index of its run of same-kind operators);
      - a delta: ("delta", the partner's name if it is free, else "dummy", space);
      - a tensor: ("tensor", name, swap, ranks, side); side is "upper"/"lower", or
        "either" when the tensor has a swap symmetry.
    Each part survives every rewrite the like-term search allows (renaming dummies,
    sorting a run, a tensor's symmetries), so a renaming that maps a term onto a like
    term, or onto minus itself, maps every dummy to one with the same fingerprint.
    Restricting the search to such renamings therefore changes no result.
    """
    where: Dict[Index, list] = {d: [] for d in term.summed}
    for string in term.factors:
        run, kind = -1, None
        for op in string:
            if op.kind is not kind:
                run, kind = run + 1, op.kind
            if op.index in where:
                where[op.index].append(("op", op.kind.value, run))
    for s in term.scalars:
        if isinstance(s, Delta):
            for ix, partner in ((s.p, s.q), (s.q, s.p)):
                if ix in where:
                    label = "dummy" if partner in where else partner.name
                    where[ix].append(("delta", label, partner.space.value, _spin(partner)))
        elif isinstance(s, Tensor):
            for side, group in (("upper", s.upper), ("lower", s.lower)):
                if s.swap is not Swap.NONE:
                    side = "either"  # the swap exchanges the groups
                for ix in group:
                    if ix in where:
                        where[ix].append(("tensor", s.name, s.swap.value, len(s.upper), len(s.lower), side))
            for ix in s.aux:
                if ix in where:
                    where[ix].append(("tensor", s.name, s.swap.value, len(s.upper), len(s.lower), "aux"))
    return {d: (d.space.value, _spin(d), tuple(sorted(occ))) for d, occ in where.items()}


def _sorted_with_sign(keys: Sequence[tuple]) -> Optional[Tuple[tuple, int]]:
    """``keys`` sorted, with the parity of the sort; None if a key repeats.

    For anticommuting objects (same-kind operators, an antisymmetric index group) the
    sorted order is the canonical one, the parity its sign, and a repeat means zero.
    """
    if len(set(keys)) < len(keys):
        return None
    order = sorted(range(len(keys)), key=lambda n: keys[n])
    return tuple(keys[n] for n in order), _parity(order)


def _canonical_string(string: OpString, name: Namer) -> Optional[Tuple[tuple, int]]:
    """Each run of adjacent same-kind operators sorted (decision 14), with the sign."""
    out: List[tuple] = []
    sign = 1
    for kind, run in itertools.groupby(string, key=lambda op: op.kind):
        canon = _sorted_with_sign([name(op.index) for op in run])
        if canon is None:
            return None  # a repeated operator: a+_p a+_p = 0
        out.extend((kind.value, *key) for key in canon[0])
        sign *= canon[1]
    return tuple(out), sign


def _canonical_tensor(t: Tensor, name: Namer) -> Optional[Tuple[tuple, int]]:
    """The smallest image of ``t`` under its symmetries, with its sign; None if t = -t."""
    upper = _sorted_with_sign([name(ix) for ix in t.upper])
    lower = _sorted_with_sign([name(ix) for ix in t.lower])
    if upper is None or lower is None:
        return None  # a repeated index within a group
    sign = upper[1] * lower[1]
    images = {(upper[0], lower[0]): {sign}}
    if t.swap is not Swap.NONE:
        swapped = (lower[0], upper[0])
        swap_sign = sign if t.swap is Swap.SYMMETRIC else -sign
        images.setdefault(swapped, set()).add(swap_sign)
    smallest = min(images)
    if len(images[smallest]) > 1:
        return None  # e.g. X^{P}_{P} with an antisymmetric swap
    (sign,) = images[smallest]
    return (t.name, t.swap.value, len(t.upper), len(t.lower), smallest, tuple(name(ix) for ix in t.aux)), sign


def _parity(perm: Sequence[int]) -> int:
    inversions = sum(1 for x in range(len(perm)) for y in range(x) if perm[y] > perm[x])
    return -1 if inversions % 2 else 1


# ---- relabelling -------------------------------------------------------------------
def _relabel_term(term: Term, taken_by_free: Set[str]) -> Term:
    order: List[Index] = []
    for string in term.factors:  # operators left to right first
        for op in string:
            if op.index in term.summed and op.index not in order:
                order.append(op.index)
    scalars = [s for s in term.scalars if isinstance(s, Delta)]  # then deltas,
    scalars += [s for s in term.scalars if isinstance(s, Tensor)]  # then tensors
    for s in scalars:  # each in stored order
        for ix in s.indices:
            if ix in term.summed and ix not in order:
                order.append(ix)

    used = set(taken_by_free)
    mapping: Dict[Index, Index] = {}
    for dummy in order:
        new = _next_name(dummy.space, used, upper=dummy.spin is Spin.ALPHA)
        used.add(new)
        mapping[dummy] = Index(new, dummy.space, dummy.spin)
    return term.rename(mapping) if mapping else term


def _next_name(space: Space, used: Set[str], upper: bool = False) -> str:
    """The first unused textbook letter of the space; upper case for alpha dummies."""
    case = str.upper if upper else str
    for letter in LETTERS[space]:
        if case(letter) not in used:
            return case(letter)
    n = 1
    while f"{case(FALLBACK_PREFIX[space])}{n}" in used:
        n += 1
    return f"{case(FALLBACK_PREFIX[space])}{n}"


def _spin(ix: Index) -> str:
    return "" if ix.spin is None else ix.spin.value


def _spin_key(ix: Index) -> tuple:
    return (ix.name, ix.space.value, _spin(ix))


# ---- input check -------------------------------------------------------------------
def _checked(x) -> Expr:
    expr = as_expr(x)
    for term in expr:
        if any(isinstance(f, Bracket) for f in term.factors):
            raise ValueError(f"brackets remain; run IdentityExpand first: {term}")
        if any(isinstance(s, ElementaryBracket) for s in term.scalars):
            raise ValueError(f"elementary brackets remain; run DeltaEvaluate first: {term}")
    return expr
