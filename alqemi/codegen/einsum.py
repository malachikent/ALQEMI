"""einsum code generation: derived expressions as Python functions for prototype codes.

``einsum_code`` writes one function per expression, one ``np.einsum`` (or
``opt_einsum.contract``) line per term. Conventions (DESIGN_DECISIONS, Step 11):

- Occupied first everywhere: output r[i,j,a,b], amplitudes t2[i,j,a,b], t1[i,a].
- Integrals are blocks of one integrals object (moeris.g_OOVV, moeris.f_OV, ...),
  each rewritten exactly to an occupied-first block with the sign this costs:
  OCC before VIRT within the upper and within the lower group (antisymmetry),
  then the groups exchanged if the lower block sorts first (swap symmetry). So
  <pq||rs> only uses OOOO, OOOV, OOVV, OVOV, OVVV, VVVV.
- Amplitudes are plain arguments (t1, t2, l2), already in their block.

Spin blocks (Step 12, input from ``spin_integrate``): block letters O/V for alpha,
o/v for beta; amplitudes named t2_OoVv, t1_ov (alpha at positions 1 and 3, so
t2_OoVv[i,J,a,B] = t^{aB}_{iJ}); output alpha before beta, r[I,j,A,b]. Integrals
are matched to the user's 21 UHF ERI blocks using antisymmetry, the swap symmetry
and, for opposite-spin two-electron integrals, the REAL-orbital symmetry
<pq|rs> = <rq|ps> (there <pq||rs> = <pq|rs>).

Ionization and attachment (Step 18b): a tensor whose ranks differ by one has rank
max(n_upper, n_lower): r_i is r1, r^{a}_{ij} is r2 (r1_O, r2_oOV with spin). With
spin, the index carrying the removed or added electron's spin leads its group:
r2_oOV[i,J,B] = r^{B}_{iJ}, and an oOV residual is r[i,J,A] (the block key's order).

The module writes text and imports no numpy.
"""
from __future__ import annotations

import itertools
import re
import string
from collections import Counter
from fractions import Fraction
from typing import Dict, List, Mapping, Optional, Sequence, Set, Tuple

from alqemi.core.expr import Delta, ElementaryBracket, as_expr
from alqemi.core.indices import Index, Space, Spin
from alqemi.core.tensor import Swap, Tensor
from alqemi.pipeline.permute import PermutedTerm, group_permutations

DEFAULT_INTEGRALS: Mapping[str, str] = {
    "f": "moeris.f_{block}",
    "h": "moeris.h_{block}",
    "v": "moeris.g_{block}",  # <pq||rs>, physicist's order
    "x": "mopris.g_{block}",  # one-electron property integrals (Step 16)
}

_BACKENDS = {
    "numpy": ("import numpy as np", "np.einsum", ", optimize=True"),
    "opt_einsum": ("import opt_einsum as oe", "oe.contract", ""),
}
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*\Z")
_LEADING_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_RESERVED = {"r", "np", "oe"}
_BLOCK_LETTER = {
    (Space.OCC, None): "O", (Space.VIRT, None): "V",
    (Space.OCC, Spin.ALPHA): "O", (Space.VIRT, Spin.ALPHA): "V",
    (Space.OCC, Spin.BETA): "o", (Space.VIRT, Spin.BETA): "v",
}
_SPIN_RANK = {Spin.ALPHA: 0, Spin.BETA: 1, None: 2}
_LETTERS = string.ascii_letters


def einsum_code(
    expr,
    name: str,
    *,
    integrals: Optional[Mapping[str, str]] = None,
    amplitudes: Optional[str] = None,
    backend: str = "numpy",
    group: bool = False,
) -> str:
    """Python source of a function ``name`` that evaluates the operator-free ``expr``.

    ``integrals`` maps tensor names to access templates with a ``{block}`` field
    (default DEFAULT_INTEGRALS); every other tensor is an amplitude argument named
    ``amplitudes.format(name=..., rank=..., block=...)`` (default "{name}{rank}",
    or "{name}{rank}_{block}" for spin-integrated input). ``backend`` is "numpy" or
    "opt_einsum". With ``group=True`` terms related by (1 - P_ij), (1 - P_ab) are
    evaluated once into ``tmp`` and antisymmetrized with swapaxes (Step 14).
    Raises ValueError for input it cannot write (see the Step 11 spec).
    """
    if not isinstance(name, str) or not _IDENTIFIER.match(name):
        raise ValueError(f"function name {name!r} is not an identifier")
    if backend not in _BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; use 'numpy' or 'opt_einsum'")
    head, call, tail = _BACKENDS[backend]
    integrals = dict(DEFAULT_INTEGRALS if integrals is None else integrals)

    expr = as_expr(expr)
    free = expr.free_indices
    _check_spaces(free)
    spins = {ix.spin is not None for term in expr for s in term.scalars if isinstance(s, Tensor)
             for ix in s.upper + s.lower}
    spins |= {ix.spin is not None for ix in free}
    if len(spins) > 1:
        raise ValueError("indices with and without spin are mixed")
    spinful = spins == {True}
    if amplitudes is None:
        amplitudes = "{name}{rank}_{block}" if spinful else "{name}{rank}"
    output = sorted(free, key=lambda ix: (ix.space is not Space.OCC, _SPIN_RANK[ix.spin], ix.name))
    if spinful:
        occ = tuple(ix for ix in output if ix.space is Space.OCC)
        virt = tuple(ix for ix in output if ix.space is Space.VIRT)
        if len(occ) > len(virt):
            occ, _ = _lead_first(occ, virt)
        elif len(virt) > len(occ):
            virt, _ = _lead_first(virt, occ)
        output = list(occ + virt)

    objects: Set[str] = set()
    arguments: Set[str] = set()
    patterns: Dict[str, Tuple[str, str]] = {}
    body: List[str] = []
    groups = group_permutations(expr) if group else tuple(PermutedTerm(t, ()) for t in expr)
    for g in groups:
        term = g.term
        if term.factors:
            raise ValueError(f"term {term} has operators: project it first")
        if term.free_indices != free:
            raise ValueError(f"term {term} does not have the expression's free indices")
        sign = 1
        operands: List[Tuple[Tuple[Index, ...], str]] = []
        for s in term.scalars:
            if isinstance(s, (Delta, ElementaryBracket)):
                raise ValueError(f"{type(s).__name__} {s} is not supported by code generation yet")
            _check_spaces(s.indices)
            if s.aux:  # RI factor B^{Q}_{pq}: a plain argument B_OV[Q,i,a] (Step 20)
                upper, lower, t_sign = _integral_block(Tensor(s.name, s.upper, s.lower, s.swap))
                sign *= t_sign
                arg = f"{s.name}_{_block(upper)}{_block(lower)}"
                arguments.add(arg)
                operands.append((s.aux + upper + lower, arg))
            elif s.name in integrals:
                template = integrals[s.name]
                root = _LEADING_NAME.match(template)
                if root is None:
                    raise ValueError(f"integral template {template!r} must start with a name")
                objects.add(root.group(0))
                upper, lower, t_sign = _integral_block(s)
                sign *= t_sign
                operands.append((upper + lower, template.format(block=_block(upper) + _block(lower))))
            else:
                upper, s_up = _occupied_first(s.upper)
                lower, s_lo = _occupied_first(s.lower)
                if spinful and len(upper) > len(lower):
                    upper, s_lead = _lead_first(upper, lower)
                    s_up *= s_lead
                elif spinful and len(lower) > len(upper):
                    lower, s_lead = _lead_first(lower, upper)
                    s_lo *= s_lead
                sign *= s_up * s_lo
                axes, _ = _axes_order(upper + lower)  # storage order: no sign
                arg = _amplitude_name(amplitudes, s, _block(axes))
                pattern = (_block(upper), _block(lower))
                if patterns.setdefault(arg, pattern) != pattern:
                    raise ValueError(f"amplitude {arg} occurs as blocks {patterns[arg]} and {pattern}")
                arguments.add(arg)
                operands.append((axes, arg))
        if not g.swaps:
            body.append(f"    # {term}")
            body.append(_line(term.coeff * sign, operands, output, call, tail))
            continue
        perms = "".join(f"(1 - P_{p.name}{q.name})" for p, q in g.swaps)
        body.append(f"    # {perms} {term}")
        body.append(f"    tmp = {_contraction(operands, output, call, tail)}")
        axes = [(output.index(p), output.index(q)) for p, q in g.swaps]
        if len(axes) == 1:
            combo = f"tmp - tmp{_sw(axes[0])}"
        else:
            combo = f"tmp - tmp{_sw(axes[0])} - tmp{_sw(axes[1])} + tmp{_sw(axes[0])}{_sw(axes[1])}"
        c = term.coeff * sign
        op = "-=" if c < 0 else "+="
        size = abs(c)
        body.append(f"    r {op} {combo}" if size == 1 else f"    r {op} {_number(size)} * ({combo})")

    params = sorted(objects) + sorted(arguments)
    reserved = _RESERVED | {name} | ({"tmp"} if group else set())
    clash = (objects & arguments) | (set(params) & reserved)
    if clash:
        raise ValueError(f"argument name(s) {sorted(clash)} clash with each other or with r, np, oe, {name}")
    lines = [f"def {name}({', '.join(params)}):", "    r = 0.0", *body, "    return r"]
    return head + "\n\n\n" + "\n".join(lines) + "\n"


# ---- internals --------------------------------------------------------------------
def _check_spaces(indices) -> None:
    for ix in indices:
        if ix.space is Space.GENERAL:
            raise ValueError(f"general index {ix.name}: code generation needs OCC or VIRT indices")


def _occupied_first(indices: Sequence[Index]) -> Tuple[Tuple[Index, ...], int]:
    """Stable sort OCC before VIRT, then alpha before beta, with the permutation's parity."""
    order = sorted(range(len(indices)), key=lambda n: (indices[n].space is not Space.OCC, _SPIN_RANK[indices[n].spin]))
    return tuple(indices[n] for n in order), _parity(order)


def _lead_first(group: Sequence[Index], other: Sequence[Index]) -> Tuple[Tuple[Index, ...], int]:
    """Ionization/attachment (Step 18b): ``group`` has one index more than ``other``.

    If their spins differ by exactly one spin sigma, the first index of ``group`` with
    spin sigma moves to the front of the indices of its space, with the parity of
    the move; otherwise ``group`` is unchanged.
    """
    extra = Counter(ix.spin for ix in group) - Counter(ix.spin for ix in other)
    if sum(extra.values()) != 1 or Counter(ix.spin for ix in other) - Counter(ix.spin for ix in group):
        return tuple(group), 1
    (sigma,) = extra
    pos = next(n for n, ix in enumerate(group) if ix.spin is sigma)
    first = next(n for n, ix in enumerate(group) if ix.space is group[pos].space)
    order = list(range(first)) + [pos] + [n for n in range(first, len(group)) if n != pos]
    return tuple(group[n] for n in order), _parity(order)


def _axes_order(indices: Sequence[Index]) -> Tuple[Tuple[Index, ...], int]:
    """Amplitude storage order: stable sort OCC first (spin does not move an axis)."""
    order = sorted(range(len(indices)), key=lambda n: indices[n].space is not Space.OCC)
    return tuple(indices[n] for n in order), _parity(order)


def _parity(order: Sequence[int]) -> int:
    inversions = sum(1 for x in range(len(order)) for y in range(x) if order[y] > order[x])
    return (-1) ** inversions


def _integral_block(t: Tensor):
    """Occupied-first block of an integral, exact with its sign (Steps 11-12).

    Candidates: every permutation within the upper and within the lower group, and
    the group exchange if the tensor has a swap symmetry. Only candidates whose
    upper and lower indices pair up by spin position by position are allowed
    (spin-integrated <pq|rs>: p, r one electron, q, s the other). The smallest key
    (space letters O < V, then spin alpha < beta) wins; the first candidate in
    enumeration order (no exchange first, permutations in lexicographic order)
    breaks ties, so spin-orbital tensors get Step 11's stable order.
    """
    best = None
    swaps = (False, True) if t.swap is not Swap.NONE else (False,)
    for swap in swaps:
        up0, lo0 = (t.lower, t.upper) if swap else (t.upper, t.lower)
        base = -1 if (swap and t.swap is Swap.ANTISYMMETRIC) else 1
        for pu in itertools.permutations(range(len(up0))):
            for pl in itertools.permutations(range(len(lo0))):
                up = tuple(up0[n] for n in pu)
                lo = tuple(lo0[n] for n in pl)
                if any(u.spin is not w.spin for u, w in zip(up, lo)):
                    continue
                sign = base * _parity(pu) * _parity(pl)
                for up2, lo2 in _real_images(up, lo):
                    key = (tuple(ix.space is not Space.OCC for ix in up2 + lo2),
                           tuple(_SPIN_RANK[ix.spin] for ix in up2 + lo2))
                    if best is None or key < best[0]:
                        best = (key, up2, lo2, sign)
    if best is None:
        raise ValueError(f"integral {t} does not conserve spin")
    return best[1], best[2], best[3]


def _real_images(up, lo):
    """The arrangement itself, plus (for a two-electron integral whose electrons have
    opposite spins, where <pq||rs> = <pq|rs>) the real-orbital images that exchange
    an electron's bra and ket index: <pq|rs> = <rq|ps> = <ps|rq> = <rs|pq>. No sign."""
    yield up, lo
    if len(up) == 2 and len(lo) == 2 and up[0].spin is not None and up[0].spin is not up[1].spin:
        for flips in ((True, False), (False, True), (True, True)):
            u = tuple(lo[k] if f else up[k] for k, f in enumerate(flips))
            w = tuple(up[k] if f else lo[k] for k, f in enumerate(flips))
            yield u, w


def _block(indices: Sequence[Index]) -> str:
    return "".join(_BLOCK_LETTER[(ix.space, ix.spin)] for ix in indices)


def _amplitude_name(template: str, t: Tensor, block: str) -> str:
    n_up, n_lo = len(t.upper), len(t.lower)
    rank = str(max(n_up, n_lo)) if abs(n_up - n_lo) <= 1 else f"{n_up}_{n_lo}"
    arg = template.format(name=t.name, rank=rank, block=block)
    if not _IDENTIFIER.match(arg):
        raise ValueError(f"amplitude argument {arg!r} is not an identifier")
    return arg


def _letters(output: Sequence[Index], operands) -> Dict[Index, str]:
    """One einsum letter per index: its own name if that is one ASCII letter."""
    indices = list(dict.fromkeys(list(output) + [ix for axes, _ in operands for ix in axes]))
    own = {ix.name for ix in indices if len(ix.name) == 1 and ix.name in _LETTERS}
    spare = (ch for ch in _LETTERS if ch not in own)
    letters: Dict[Index, str] = {}
    taken: Set[str] = set()
    for ix in indices:
        ch = ix.name if ix.name in own and ix.name not in taken else next(spare)
        taken.add(ch)
        letters[ix] = ch
    return letters


def _number(c: Fraction) -> str:
    """|c| as Python text: 2, 0.5, 0.75 (exact floats), or (1 / 3)."""
    if c.denominator == 1:
        return str(c.numerator)
    if Fraction(float(c)) == c:
        return repr(float(c))
    return f"({c.numerator} / {c.denominator})"


def _line(c: Fraction, operands, output: Sequence[Index], call: str, tail: str) -> str:
    op = "-=" if c < 0 else "+="
    size = abs(c)
    if not operands:
        return f"    r {op} {_number(size)}"
    factor = "" if size == 1 else f"{_number(size)} * "
    return f"    r {op} {factor}{_contraction(operands, output, call, tail)}"


def _contraction(operands, output: Sequence[Index], call: str, tail: str) -> str:
    letters = _letters(output, operands)
    spec = ",".join("".join(letters[ix] for ix in axes) for axes, _ in operands)
    spec += "->" + "".join(letters[ix] for ix in output)
    args = ", ".join(src for _, src in operands)
    return f'{call}("{spec}", {args}{tail})'


def _sw(axes) -> str:
    return f".swapaxes({axes[0]}, {axes[1]})"
