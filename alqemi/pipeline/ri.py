"""Resolution of the identity (RI, density fitting) for derived equations (Step 20).

``resolution_of_identity`` replaces every antisymmetrized two-electron integral by
three-index factors B^{Q}_{pq} (Q in the auxiliary space):

    v^{pq}_{rs} = <pq||rs> = (pr|qs) - (ps|qr)
                ~ sum_Q B^{Q}_{pr} B^{Q}_{qs} - sum_Q B^{Q}_{ps} B^{Q}_{qr},

B^{Q}_{pq} = B^{Q}_{qp} (real orbitals). A term with n integrals becomes 2^n terms;
Simplify then merges like terms. Exact whenever v is built from B.
"""
from __future__ import annotations

import itertools
from typing import List

from alqemi.core.expr import Expr, Term, as_expr
from alqemi.core.indices import Space
from alqemi.core.pool import IndexPool
from alqemi.core.tensor import Swap, Tensor
from alqemi.pipeline.simplify import simplify


def resolution_of_identity(x, *, name: str = "B", integral: str = "v") -> Expr:
    """``x`` with every ``integral`` tensor v^{pq}_{rs} replaced by its RI factors.

    Works on finished equations (no operators), spin-orbital or spin-integrated.
    Raises ValueError for terms with operators, or an ``integral`` tensor that is not
    v^{pq}_{rs} with Swap.SYMMETRIC.
    """
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"factor name must be an identifier, got {name!r}")
    out: List[Term] = []
    for term in as_expr(x):
        if term.factors:
            raise ValueError(f"term {term} has operators: apply RI to a finished equation")
        ints = [s for s in term.scalars if isinstance(s, Tensor) and s.name == integral]
        if not ints:
            out.append(term)
            continue
        for v in ints:
            if len(v.upper) != 2 or len(v.lower) != 2 or v.swap is not Swap.SYMMETRIC or v.aux:
                raise ValueError(f"{v} is not a two-electron integral <pq||rs>")
        rest = [s for s in term.scalars if not (isinstance(s, Tensor) and s.name == integral)]
        pool = IndexPool()
        avoid = set(term.all_names)
        aux = []
        for _ in ints:
            q = pool.fresh(Space.AUX, avoid)
            avoid.add(q.name)
            aux.append(q)
        for choice in itertools.product((False, True), repeat=len(ints)):
            sign = -1 if sum(choice) % 2 else 1
            factors = []
            for v, q, exchange in zip(ints, aux, choice):
                (p, qq), (r, s) = v.upper, v.lower
                if exchange:
                    r, s = s, r
                factors.append(Tensor(name, (p,), (r,), Swap.SYMMETRIC, (q,)))
                factors.append(Tensor(name, (qq,), (s,), Swap.SYMMETRIC, (q,)))
            if any(_spin_mismatch(f) for f in factors):
                continue  # spin-integrated input: B^{Q}_{Ia} with opposite spins is zero
            out.append(Term(term.coeff * sign, tuple(rest + factors), (), term.summed | set(aux)))
    return simplify(Expr(tuple(out)))


def _spin_mismatch(t: Tensor) -> bool:
    (p,), (q,) = t.upper, t.lower
    return p.spin is not None and q.spin is not None and p.spin is not q.spin
