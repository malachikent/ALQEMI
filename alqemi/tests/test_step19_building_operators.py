"""Step 19 tests: the user guide page "How to build an operator".

These tests DEFINE Step 19. Settled with the user (2026-12-03): a user guide page
(not a tutorial), the examples proposed below, and a cheatsheet entry.

  docs/user_guide/building_operators.rst, title "How to build an operator", in the
  user guide toctree right after "hamiltonians". Its sections, in order:
    Combine the builders                    sums and differences of builders (Expr
                                            has +, - and negation; scale with coeff=);
                                            a shared IndexPool when terms are combined
                                            by hand.
    One tensor, one string: tensor_operator spaces, the default coefficient 1/n! per
                                            space within a group, swap, normal_ordered,
                                            pool. Examples: T3 (equal to cluster(3)),
                                            the double-ionization operator
                                            R = 1/2 sum r_ij a_j a_i with its <ij|[H,R]>
                                            equation, and a two-electron perturbation
                                            W = 1/4 sum w^{pq}_{rs} a+p a+q a_s a_r with
                                            <HF|[W,T2]|HF>.
    By hand                                 cre/ann/OpString/Term/Expr: a state with
                                            fixed indices (the DIP bra a_j a_i) and the
                                            anti-Hermitian orbital rotation
                                            kappa = sum k^a_i (a+_a a_i - a+_i a_a), with
                                            <HF|[H,kappa]|HF> = 2 sum f^i_a k^a_i.
    Checklist                               the coefficient; dummy clashes and pool=;
                                            normal_ordered needs OCC/VIRT indices; two
                                            odd strings take acomm (comm raises
                                            UnsupportedBracket); compare with a known
                                            case (simplify(A - B) has no terms).
  Its examples are doctests (ELLIPSIS, NORMALIZE_WHITESPACE) using only the public
  API. Every equation the page prints is checked here against the matrix oracle.

  docs/cheatsheet.rst gains a section "Make an operator": a table with at least four
  tensor_operator(...) calls (each runs with the public names) and a row for an
  operator written by hand with cre/ann.

  No new public names; no library code changes.
"""
import doctest
import itertools
import re
from pathlib import Path

import numpy as np
import pytest

import alqemi
from alqemi import (
    Expr,
    Index,
    IndexPool,
    OpString,
    Space,
    Swap,
    Tensor,
    Term,
    UnsupportedBracket,
    acomm,
    ann,
    attachment,
    cluster,
    comm,
    cre,
    hamiltonian,
    ionization,
    projection,
    run,
    simplify,
    tensor_operator,
)
from alqemi.tests.evaluate import TensorValues, evaluate, mismatch
from alqemi.tests.oracle import FockSpace

DOCS = Path(__file__).resolve().parents[2] / "docs"
PAGE = DOCS / "user_guide" / "building_operators.rst"
pytestmark = pytest.mark.skipif(not DOCS.is_dir(), reason="needs a source checkout with docs/")

O, V, G = Space.OCC, Space.VIRT, Space.GENERAL
SYM, NONE = Swap.SYMMETRIC, Swap.NONE
i, j = Index("i", O), Index("j", O)
a = Index("a", V)

GUIDE_PAGES = ["indices", "operators", "pipeline", "tensors", "hamiltonians", "building_operators",
               "bch_projections", "spin", "codegen", "latex", "limits"]
SECTIONS = ["Combine the builders", "One tensor, one string: tensor_operator", "By hand", "Checklist"]


def _text(path):
    return path.read_text(encoding="utf-8")


def _flat(s):
    return " ".join(s.split())


def _printed_on_page(x):
    """The page shows str(x) as a whole output line (not merely inside another)."""
    return any(_flat(line) == _flat(str(x)) for line in _text(PAGE).splitlines())


def _headings(text):
    """(title, underline character) for every reST heading, in order."""
    lines = text.splitlines()
    out = []
    for n in range(1, len(lines)):
        under = lines[n].strip()
        if under and len(set(under)) == 1 and under[0] in "=-~^" and len(under) >= 3 and lines[n - 1].strip():
            out.append((lines[n - 1].strip().replace("``", ""), under[0]))
    return out


# =========================================================================
# 1. The page
class TestPage:
    def test_exists_with_title(self):
        assert PAGE.is_file()
        assert _headings(_text(PAGE))[0] == ("How to build an operator", "=")

    def test_sections_in_order(self):
        subs = [t for t, ch in _headings(_text(PAGE)) if ch == "-"]
        assert subs == SECTIONS

    def test_in_toctree_after_hamiltonians(self):
        lines = _text(DOCS / "user_guide" / "index.rst").splitlines()
        start = next(n for n, ln in enumerate(lines) if ln.strip().startswith(".. toctree::"))
        entries = [ln.strip() for ln in lines[start + 1:] if ln.strip() and not ln.strip().startswith(":")]
        assert entries[: len(GUIDE_PAGES)] == GUIDE_PAGES

    def test_doctests_pass(self):
        flags = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE
        result = doctest.testfile(str(PAGE), module_relative=False, optionflags=flags, verbose=False)
        assert result.attempted >= 10
        assert result.failed == 0

    def test_only_public_api(self):
        text = _text(PAGE)
        assert not re.search(r"from alqemi\.\w+|import alqemi\.\w+", text)
        for line in re.findall(r"from alqemi import ([^\n]+)", text):
            for name in line.replace("(", "").replace(")", "").split(","):
                assert name.strip() in alqemi.__all__, name

    @pytest.mark.parametrize("phrase", ["coeff=", "pool=", "normal_ordered", "acomm", "UnsupportedBracket",
                                        "simplify("])
    def test_checklist_mentions(self, phrase):
        text = _text(PAGE)
        assert phrase in text[text.index("Checklist\n"):]


# =========================================================================
# 2. The cheatsheet entry
def _cheatsheet_section():
    text = _text(DOCS / "cheatsheet.rst")
    heads = [t for t, ch in _headings(text)]
    assert "Make an operator" in heads
    start = text.index("Make an operator\n")
    following = [m.start() for m in re.finditer(r"\n[^\n]+\n[-=]{3,}\n", text[start + 20:])]
    return text[start: start + 20 + following[0]] if following else text[start:]


def test_cheatsheet_tensor_operator_rows_run():
    calls = re.findall(r"``(tensor_operator\(.*?\))``", _cheatsheet_section())
    assert len(calls) >= 4
    namespace = {name: getattr(alqemi, name) for name in alqemi.__all__}
    for call in calls:
        assert isinstance(eval(call, namespace), Expr), call


def test_cheatsheet_by_hand_row():
    section = _cheatsheet_section()
    assert ("cre(" in section or "ann(" in section) and "OpString" in section


# =========================================================================
# 3. The page's equations, against the matrix oracle
@pytest.fixture(scope="module")
def fock():
    return FockSpace(n_occ=3, n_virt=2)


@pytest.fixture(scope="module")
def values(fock):
    return TensorValues(fock, seed=19)


def hf_state(fock):
    state = np.zeros(fock.dim)
    state[0] = 1.0
    for m in range(fock.n_occ):
        state = fock._cre[m] @ state
    return state


def _scalar(fock, x, asg, values):
    return evaluate(fock, x, asg, values)[0, 0]


def _hf_element(fock, bra_ops, x, asg, values):
    """<HF| bra^dagger x |HF> with the bra written as an OpString."""
    hf = hf_state(fock)
    bra = evaluate(fock, bra_ops, asg, values).T
    return hf @ bra @ evaluate(fock, x, asg, values) @ hf


DIP = Expr((Term(1, (), (OpString((ann(j), ann(i))),)),))


def dip_r():
    return tensor_operator("r", [], [O, O])


def two_electron_w():
    return tensor_operator("w", [G, G], [G, G], swap=SYM)


def kappa():
    k = Tensor("k", (a,), (i,))
    return Expr((
        Term(1, (k,), (OpString((cre(a), ann(i))),), frozenset({a, i})),
        Term(-1, (k,), (OpString((cre(i), ann(a))),), frozenset({a, i})),
    ))


def test_t3_counts_each_operator_once():
    fock = FockSpace(n_occ=3, n_virt=3)
    vals = TensorValues(fock, seed=3)
    t3 = tensor_operator("t", [V, V, V], [O, O, O])
    arr = vals.array("t", 3, 3)

    def direct(_):
        out = np.zeros((fock.dim, fock.dim))
        occ, virt = fock.modes(O), fock.modes(V)
        for p, q, r in itertools.combinations(virt, 3):
            for s, u, w in itertools.combinations(occ, 3):
                c = fock._cre
                an = fock._ann
                out += arr[p, q, r, s, u, w] * (c[p] @ c[q] @ c[r] @ an[w] @ an[u] @ an[s])
        return out

    assert mismatch(fock, t3, direct, tensors=vals) is None
    assert len(simplify(t3 - cluster(3))) == 0


def test_dip_operator_counts_each_pair_once(fock, values):
    arr = values.array("r", 0, 2)

    def direct(_):
        out = np.zeros((fock.dim, fock.dim))
        for p, q in itertools.combinations(fock.modes(O), 2):
            out += arr[p, q] * (fock._ann[q] @ fock._ann[p])
        return out

    assert mismatch(fock, dip_r(), direct, tensors=values) is None


def test_dip_equation(fock, values):
    x = comm(hamiltonian(), dip_r())
    eq = projection(DIP, x)
    for asg in fock.assignments([i, j]):
        assert np.isclose(_scalar(fock, eq, asg, values), _hf_element(fock, DIP.terms[0].factors[0], x, asg, values))
    assert _printed_on_page(eq)


def test_two_electron_operator_counts_each_pair_once(fock, values):
    arr = values.array("w", 2, 2, SYM)

    def direct(_):
        out = np.zeros((fock.dim, fock.dim))
        pairs = list(itertools.combinations(range(fock.n_modes), 2))
        for p, q in pairs:
            for r, s in pairs:
                c, an = fock._cre, fock._ann
                out += arr[p, q, r, s] * (c[p] @ c[q] @ an[s] @ an[r])
        return out

    assert mismatch(fock, two_electron_w(), direct, tensors=values) is None


def test_two_electron_energy_term(fock, values):
    x = comm(two_electron_w(), cluster(2))
    eq = projection(0, x)
    hf = hf_state(fock)
    assert np.isclose(_scalar(fock, eq, {}, values), hf @ evaluate(fock, x, {}, values) @ hf)
    assert _printed_on_page(eq)


def test_kappa_is_anti_hermitian(fock, values):
    mat = evaluate(fock, kappa(), {}, values)
    assert np.abs(mat).max() > 0
    assert np.allclose(mat.T, -mat)


def test_kappa_gradient(fock, values):
    x = comm(hamiltonian(), kappa())
    eq = projection(0, x)
    hf = hf_state(fock)
    assert np.isclose(_scalar(fock, eq, {}, values), hf @ evaluate(fock, x, {}, values) @ hf)
    f, k = values.array("f", 1, 1, SYM), values.array("k", 1, 1)
    want = 2 * sum(f[p, q] * k[q, p] for p in fock.modes(O) for q in fock.modes(V))
    assert np.isclose(_scalar(fock, eq, {}, values), want)
    assert _printed_on_page(eq)


def test_two_odd_strings(fock, values):
    with pytest.raises(UnsupportedBracket):
        run(comm(ionization(1), attachment(1)))
    cre_j = Expr((Term(1, (), (OpString((cre(j),)),)),))
    result = run(acomm(ionization(1), cre_j))
    assert mismatch(fock, result, acomm(ionization(1), cre_j), tensors=values) is None


def test_normal_ordered_needs_occ_virt():
    with pytest.raises(ValueError):
        tensor_operator("w", [G, G], [G, G], swap=SYM, normal_ordered=True)


def test_shared_pool_gives_distinct_dummies():
    pool = IndexPool()
    t1, t2 = cluster(1, pool=pool), cluster(2, pool=pool)
    names1 = {ix.name for ix in t1.terms[0].summed}
    names2 = {ix.name for ix in t2.terms[0].summed}
    assert not names1 & names2
