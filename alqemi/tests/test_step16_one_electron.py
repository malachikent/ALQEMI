"""Step 16 tests: the one-electron operator X.

These tests DEFINE Step 16. Values are checked three ways: against the oracle
(matrices, e^{-T} X e^{T} built directly), against hand-written equations
transcribed from the user's reference tables (F. Pawlowski, "CCSD Matrix Elements
for the Property Operator", spin-orbital and UHF, Tables 1-3 and 3a), and, through
generated code, against random arrays.

Notation: X is a general one-electron operator. Which property it is (a dipole
component, ...) is decided only by the integrals x_pq that fill it; the derived
equations are the same for every one. "X" never means "any operator" here.

  alqemi/builders.py
    one_electron_operator(*, name="x", swap=Swap.SYMMETRIC, normal_ordered=False,
                          pool=None) -> Expr
        X = sum_pq x^{p}_{q} a+_p a_q, i.e. tensor_operator(name, [GENERAL],
        [GENERAL], swap=swap, pool=pool): one term, coefficient 1, p and q summed.
        swap: SYMMETRIC (default) for real Hermitian operators (dipole, ...);
        ANTISYMMETRIC for imaginary Hermitian ones with the factor i taken out
        (angular momentum, ...); NONE for no symmetry.
        normal_ordered=True: the blocks (O,O), (O,V), (V,O), (V,V), each normal
        ordered, then the constant sum_i x^{i}_{i}. Same operator.
        one_electron_operator(name="f") is fock_operator(), term for term, in both
        forms (fock_operator is the special case).
        ValueError: name not a non-empty str. TypeError: swap not a Swap.
        Name: like fluctuation_potential, it names what the operator is.

  Derived equations (user's references; P_xy swaps x and y)
    bch(X, T1 + T2, order=2) is exact for X (each commutator with T removes one
    general index of x; a third one is 0). With X^T that series:
      <HF| X^T |HF>      2 terms   x_ii + x_jb t_j^b                      (Table 1)
      <mu_1| X^T |HF>    5 terms   x_ai + x_ab t_i^b - t_j^a x_ji
                                   + x_jb t_ij^ab - t_j^a t_i^b x_jb      (Table 2)
      <mu_2| X^T |HF>    8 terms   (1 - P_ij) t_jk^ab x_ki + (1 - P_ab) t_ij^ac x_bc
                                   + (1 - P_ij) t_i^c t_jk^ab x_kc
                                   + (1 - P_ab) t_k^a t_ij^bc x_kc        (Table 3)
    spin_integrate gives the UHF blocks "", "OV", "ov", "OOVV", "OoVv", "oovv"
    (UHF Tables 1, 2, 3 and the mixed-spin Table 3a).

  alqemi/codegen/einsum.py
    DEFAULT_INTEGRALS gains "x": "mopris.g_{block}". Property integrals live in
    their own object, mopris (not moeris), as in the user's code. Spin-orbital
    blocks: g_OO, g_OV, g_VV; UHF: g_OO, g_oo, g_OV, g_ov, g_VV, g_vv. With
    ANTISYMMETRIC x, x^{a}_{i} is written as -mopris.g_OV. The function takes
    mopris as an argument (sorted with the other arguments, e.g.
    (moeris, mopris, t1)). integrals= still overrides the default.

  Public API: one_electron_operator joins ``alqemi.__all__`` (and the docs'
  api.rst and cheatsheet, as Step 15 requires of every public name).
"""
import inspect
import itertools
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

import alqemi
from alqemi.builders import cluster, fock_operator, hamiltonian, one_electron_operator
from alqemi.codegen.einsum import DEFAULT_INTEGRALS, einsum_code
from alqemi.core.expr import Expr
from alqemi.core.indices import Index, Space, Spin
from alqemi.core.operators import OpString, ann, cre
from alqemi.core.pool import IndexPool
from alqemi.core.tensor import Swap, Tensor
from alqemi.pipeline.bch import bch
from alqemi.pipeline.project import projection, vacuum_expectation
from alqemi.pipeline.spin import spin_integrate
from alqemi.tests.evaluate import TensorValues, evaluate, mismatch
from alqemi.tests.oracle import FockSpace

O, V, G = Space.OCC, Space.VIRT, Space.GENERAL
SYM, ANTI, NONE = Swap.SYMMETRIC, Swap.ANTISYMMETRIC, Swap.NONE
AL, BE = Spin.ALPHA, Spin.BETA
a, b, c = (Index(n, V) for n in "abc")
i, j, k = (Index(n, O) for n in "ijk")

# one tensor name per symmetry, so TensorValues keeps their arrays apart
SWAP_NAMES = [(SYM, "x"), (ANTI, "y"), (NONE, "z")]


# =========================================================================
# shared helpers
def call(src, arrays):
    """Run generated source; pass it the arrays its signature asks for."""
    namespace = {}
    exec(compile(src, "<generated>", "exec"), namespace)
    (fn,) = [v for key, v in namespace.items() if inspect.isfunction(v)]
    return fn(**{p: arrays[p] for p in inspect.signature(fn).parameters})


def signature(src):
    (line,) = [ln for ln in src.splitlines() if ln.startswith("def ")]
    return line


def occupied_first(full, upper, lower, sl):
    """Block of a NONE-swap amplitude array, axes occupied (lower) first."""
    n = len(upper)
    sub = full[tuple(sl[ch] for ch in upper + lower)]
    return sub.transpose(list(range(n, 2 * n)) + list(range(n))).copy()


# =========================================================================
# 1. The builder
class TestBuilder:
    def test_plain_form(self):
        (term,) = one_electron_operator().terms
        assert term.coeff == 1
        (x,) = term.scalars
        assert x.name == "x" and x.swap is SYM
        (p,), (q,) = x.upper, x.lower
        assert p.space is G and q.space is G and p != q
        assert term.factors == (OpString((cre(p), ann(q))),)
        assert term.summed == frozenset({p, q})

    @pytest.mark.parametrize("swap,name", SWAP_NAMES)
    def test_name_and_swap(self, swap, name):
        (term,) = one_electron_operator(name=name, swap=swap).terms
        (x,) = term.scalars
        assert x.name == name and x.swap is swap

    @pytest.mark.parametrize("normal_ordered", [False, True])
    def test_fock_operator_is_the_special_case(self, normal_ordered):
        assert one_electron_operator(name="f", normal_ordered=normal_ordered) == fock_operator(
            normal_ordered=normal_ordered
        )

    def test_normal_ordered_blocks(self):
        out = one_electron_operator(normal_ordered=True)
        assert len(out) == 5
        blocks = [(t.scalars[0].upper[0].space, t.scalars[0].lower[0].space) for t in out.terms[:4]]
        assert blocks == [(O, O), (O, V), (V, O), (V, V)]
        const = out.terms[4]
        assert const.factors == () and const.coeff == 1
        (x,) = const.scalars
        assert x.name == "x" and x.upper == x.lower and x.upper[0].space is O

    def test_shared_pool(self):
        pool = IndexPool()
        first = one_electron_operator(pool=pool)
        second = one_electron_operator(pool=pool)
        names = lambda e: {ix.name for t in e for ix in t.summed}
        assert not names(first) & names(second)

    @pytest.mark.parametrize("name", ["", None, 3])
    def test_bad_name(self, name):
        with pytest.raises(ValueError):
            one_electron_operator(name=name)

    @pytest.mark.parametrize("swap", ["symmetric", None, 1])
    def test_bad_swap(self, swap):
        with pytest.raises(TypeError):
            one_electron_operator(swap=swap)

    def test_public_api(self):
        assert "one_electron_operator" in alqemi.__all__
        assert alqemi.one_electron_operator is one_electron_operator


# =========================================================================
# 2. Oracle: X itself and e^{-T} X e^{T}, built from matrices
@pytest.fixture(scope="module")
def fock():
    return FockSpace(n_occ=2, n_virt=2)


@pytest.fixture(scope="module")
def values(fock):
    return TensorValues(fock, seed=16)


def hf_state(fock):
    state = np.zeros(fock.dim)
    state[0] = 1.0
    for m in range(fock.n_occ):
        state = fock._cre[m] @ state
    return state


def expm_nilpotent(mat):
    out, term, n = np.eye(len(mat)), np.eye(len(mat)), 1
    while True:
        term = term @ mat / n
        if not term.any():
            return out
        out, n = out + term, n + 1


def bra(n):
    """<mu_n| = <HF| a+_i a+_j .. a_b a_a, written directly for the oracle."""
    occ, virt = [i, j, k][:n], [a, b, c][:n]
    return OpString(tuple([cre(x) for x in occ] + [ann(x) for x in reversed(virt)])), occ + virt


def check(fock, values, n, result, mat):
    """result (operator-free terms) == <mu_n| mat |HF> for every free-index value."""
    assert all(t.factors == () for t in result)
    s = hf_state(fock)
    string, free = bra(n)

    def direct(g):
        left = fock.string(string, g) if n else fock.identity
        return float(s @ left @ mat @ s) * fock.identity

    return mismatch(fock, result, direct, extra=free, tensors=values) is None


class TestOracle:
    @pytest.mark.parametrize("swap,name", SWAP_NAMES)
    def test_normal_ordered_same_operator(self, fock, values, swap, name):
        plain = one_electron_operator(name=name, swap=swap)
        normal = one_electron_operator(name=name, swap=swap, normal_ordered=True)
        assert mismatch(fock, plain, normal, tensors=values) is None

    @pytest.mark.parametrize("swap,name", SWAP_NAMES)
    @pytest.mark.parametrize("n", [0, 1, 2])
    def test_bare_projections(self, fock, values, swap, name, n):
        x = one_electron_operator(name=name, swap=swap)
        mat = evaluate(fock, x, {}, values)
        assert check(fock, values, n, projection(n, x), mat)

    @pytest.mark.parametrize("swap,name", SWAP_NAMES)
    @pytest.mark.parametrize("n", [0, 1, 2])
    def test_similarity_transformed(self, fock, values, swap, name, n):
        """projection(n, bch(X, T1 + T2, order=2)) == <mu_n| e^{-T} X e^{T} |HF>."""
        x = one_electron_operator(name=name, swap=swap)
        t = cluster(1) + cluster(2)
        tm = evaluate(fock, t, {}, values)
        xbar = expm_nilpotent(-tm) @ evaluate(fock, x, {}, values) @ expm_nilpotent(tm)
        assert check(fock, values, n, projection(n, bch(x, t, order=2)), xbar)


# =========================================================================
# 3. Spin-orbital equations: Pawlowski Tables 1-3
NO, NVI = 3, 2  # unequal, so an occupied/virtual axis mix-up cannot go unnoticed
SO = {"O": slice(0, NO), "V": slice(NO, NO + NVI)}


@pytest.fixture(scope="module")
def derived():
    xt = bch(one_electron_operator(), cluster(1) + cluster(2), order=2)
    return {n: projection(n, xt) for n in (0, 1, 2)}


@pytest.fixture(scope="module")
def so_arrays():
    vals = TensorValues(SimpleNamespace(n_modes=NO + NVI), seed=161)
    x = vals.array("x", 1, 1, SYM)
    mopris = SimpleNamespace(**{f"g_{blk}": x[SO[blk[0]], SO[blk[1]]].copy() for blk in ["OO", "OV", "VV"]})
    return {
        "mopris": mopris,
        "t1": occupied_first(vals.array("t", 1, 1, NONE), "V", "O", SO),
        "t2": occupied_first(vals.array("t", 2, 2, NONE), "VV", "OO", SO),
    }


def table1(m, t1):
    return np.einsum("ii->", m.g_OO) + np.einsum("jb,jb->", m.g_OV, t1)


def table2(m, t1, t2):
    r = m.g_OV.copy()  # x_ai = x_ia (symmetric)
    r += np.einsum("ab,ib->ia", m.g_VV, t1)
    r -= np.einsum("ja,ji->ia", t1, m.g_OO)
    r += np.einsum("jb,ijab->ia", m.g_OV, t2)
    r -= np.einsum("ja,ib,jb->ia", t1, t1, m.g_OV)
    return r


def table3(m, t1, t2):
    pij = lambda x: x - x.swapaxes(0, 1)
    pab = lambda x: x - x.swapaxes(2, 3)
    r = pij(np.einsum("jkab,ki->ijab", t2, m.g_OO))
    r += pab(np.einsum("ijac,bc->ijab", t2, m.g_VV))
    r += pij(np.einsum("ic,jkab,kc->ijab", t1, t2, m.g_OV))
    r += pab(np.einsum("ka,ijbc,kc->ijab", t1, t2, m.g_OV))
    return r


class TestSpinOrbitalTables:
    def test_term_counts(self, derived):
        assert [len(derived[n]) for n in (0, 1, 2)] == [2, 5, 8]

    def test_bch_order_2_is_exact(self, derived, so_arrays):
        xt3 = bch(one_electron_operator(), cluster(1) + cluster(2), order=3)
        for n in (0, 1, 2):
            got = call(einsum_code(projection(n, xt3), "r"), so_arrays)
            assert np.allclose(got, call(einsum_code(derived[n], "r"), so_arrays))

    def test_table1(self, derived, so_arrays):
        got = call(einsum_code(derived[0], "e"), so_arrays)
        assert np.isclose(got, table1(so_arrays["mopris"], so_arrays["t1"]))

    def test_table2(self, derived, so_arrays):
        got = call(einsum_code(derived[1], "r1"), so_arrays)
        assert np.allclose(got, table2(so_arrays["mopris"], so_arrays["t1"], so_arrays["t2"]))

    def test_table3(self, derived, so_arrays):
        got = call(einsum_code(derived[2], "r2"), so_arrays)
        assert np.allclose(got, table3(so_arrays["mopris"], so_arrays["t1"], so_arrays["t2"]))


# =========================================================================
# 4. UHF equations: Pawlowski UHF Tables 1, 2, 3 and 3a
NOA, NOB, NVA, NVB = 3, 2, 2, 3  # unequal, so an alpha/beta mix-up cannot go unnoticed
SPIN = [AL] * NOA + [BE] * NOB + [AL] * NVA + [BE] * NVB
NOCC, N = NOA + NOB, len(SPIN)
SL = {"O": slice(0, NOA), "o": slice(NOA, NOCC), "V": slice(NOCC, NOCC + NVA), "v": slice(NOCC + NVA, N)}


def _spin_mask(ndim, n_upper):
    mask = np.ones((N,) * ndim)
    for idx in itertools.product(range(N), repeat=ndim):
        if Counter(SPIN[m] for m in idx[:n_upper]) != Counter(SPIN[m] for m in idx[n_upper:]):
            mask[idx] = 0.0
    return mask


@pytest.fixture(scope="module")
def uhf_arrays():
    vals = TensorValues(SimpleNamespace(n_modes=N), seed=162)
    x = vals.array("x", 1, 1, SYM) * _spin_mask(2, 1)
    out = {"mopris": SimpleNamespace(**{f"g_{blk}": x[SL[blk[0]], SL[blk[1]]].copy() for blk in "OO oo OV ov VV vv".split()})}
    t1 = vals.array("t", 1, 1, NONE) * _spin_mask(2, 1)
    t2 = vals.array("t", 2, 2, NONE) * _spin_mask(4, 2)
    for blk in ["OV", "ov"]:
        out[f"t1_{blk}"] = occupied_first(t1, blk[1], blk[0], SL)
    for blk in ["OOVV", "OoVv", "oovv"]:
        out[f"t2_{blk}"] = occupied_first(t2, blk[2:], blk[:2], SL)
    return out


@pytest.fixture(scope="module")
def uhf_blocks(derived):
    return {n: spin_integrate(derived[n]) for n in (0, 1, 2)}


def uhf_table1(m, t1_OV, t1_ov):
    e = np.einsum("ii->", m.g_OO) + np.einsum("ii->", m.g_oo)
    return e + np.einsum("jb,jb->", m.g_OV, t1_OV) + np.einsum("jb,jb->", m.g_ov, t1_ov)


def uhf_table2_alpha(m, t1_OV, t2_OOVV, t2_OoVv):
    r = m.g_OV.copy()
    r += np.einsum("ab,ib->ia", m.g_VV, t1_OV)
    r -= np.einsum("ja,ji->ia", t1_OV, m.g_OO)
    r += np.einsum("jb,ijab->ia", m.g_OV, t2_OOVV)
    r += np.einsum("jb,ijab->ia", m.g_ov, t2_OoVv)  # beta j, b: t^{Ab}_{Ij}
    r -= np.einsum("ja,ib,jb->ia", t1_OV, t1_OV, m.g_OV)
    return r


def uhf_table2_beta(m, t1_ov, t2_oovv, t2_OoVv):
    r = m.g_ov.copy()
    r += np.einsum("ab,ib->ia", m.g_vv, t1_ov)
    r -= np.einsum("ja,ji->ia", t1_ov, m.g_oo)
    r += np.einsum("jb,ijab->ia", m.g_ov, t2_oovv)
    r += np.einsum("JB,JiBa->ia", m.g_OV, t2_OoVv)  # alpha J, B: t^{Ba}_{Ji}
    r -= np.einsum("ja,ib,jb->ia", t1_ov, t1_ov, m.g_ov)
    return r


def uhf_table3_same_spin(g_oo, g_ov, g_vv, t1, t2):
    return table3(SimpleNamespace(g_OO=g_oo, g_OV=g_ov, g_VV=g_vv), t1, t2)


def uhf_table3a(m, t1_OV, t1_ov, t2_OoVv):
    """Mixed spin <^{Ab}_{Ij}|: alpha I, A (upper case), beta j, b (lower case)."""
    r = -np.einsum("KjAb,KI->IjAb", t2_OoVv, m.g_OO)
    r -= np.einsum("IkAb,kj->IjAb", t2_OoVv, m.g_oo)
    r += np.einsum("IjAc,bc->IjAb", t2_OoVv, m.g_vv)
    r += np.einsum("IjCb,AC->IjAb", t2_OoVv, m.g_VV)
    r -= np.einsum("IC,KjAb,KC->IjAb", t1_OV, t2_OoVv, m.g_OV)
    r -= np.einsum("jc,IkAb,kc->IjAb", t1_ov, t2_OoVv, m.g_ov)
    r -= np.einsum("KA,IjCb,KC->IjAb", t1_OV, t2_OoVv, m.g_OV)
    r -= np.einsum("kb,IjAc,kc->IjAb", t1_ov, t2_OoVv, m.g_ov)
    return r


class TestUHFTables:
    def test_block_keys(self, uhf_blocks):
        assert list(uhf_blocks[0]) == [""]
        assert list(uhf_blocks[1]) == ["OV", "ov"]
        assert list(uhf_blocks[2]) == ["OOVV", "OoVv", "oovv"]

    def test_table1(self, uhf_blocks, uhf_arrays):
        u = uhf_arrays
        got = call(einsum_code(uhf_blocks[0][""], "e"), u)
        assert np.isclose(got, uhf_table1(u["mopris"], u["t1_OV"], u["t1_ov"]))

    def test_table2(self, uhf_blocks, uhf_arrays):
        u, m = uhf_arrays, uhf_arrays["mopris"]
        got = call(einsum_code(uhf_blocks[1]["OV"], "r"), u)
        assert np.allclose(got, uhf_table2_alpha(m, u["t1_OV"], u["t2_OOVV"], u["t2_OoVv"]))
        got = call(einsum_code(uhf_blocks[1]["ov"], "r"), u)
        assert np.allclose(got, uhf_table2_beta(m, u["t1_ov"], u["t2_oovv"], u["t2_OoVv"]))

    def test_table3_same_spin(self, uhf_blocks, uhf_arrays):
        u, m = uhf_arrays, uhf_arrays["mopris"]
        got = call(einsum_code(uhf_blocks[2]["OOVV"], "r"), u)
        assert np.allclose(got, uhf_table3_same_spin(m.g_OO, m.g_OV, m.g_VV, u["t1_OV"], u["t2_OOVV"]))
        got = call(einsum_code(uhf_blocks[2]["oovv"], "r"), u)
        assert np.allclose(got, uhf_table3_same_spin(m.g_oo, m.g_ov, m.g_vv, u["t1_ov"], u["t2_oovv"]))

    def test_table3a_mixed_spin(self, uhf_blocks, uhf_arrays):
        u = uhf_arrays
        got = call(einsum_code(uhf_blocks[2]["OoVv"], "r"), u)
        assert np.allclose(got, uhf_table3a(u["mopris"], u["t1_OV"], u["t1_ov"], u["t2_OoVv"]))


# =========================================================================
# 5. Code generation
def fock_arrays(fock, values, name, swap):
    """mopris (x named ``name``) and t1, t2 on the oracle's FockSpace, occupied first."""
    sl = {"O": slice(0, fock.n_occ), "V": slice(fock.n_occ, fock.n_modes)}
    x = values.array(name, 1, 1, swap)
    return {
        "mopris": SimpleNamespace(**{f"g_{blk}": x[sl[blk[0]], sl[blk[1]]].copy() for blk in ["OO", "OV", "VV"]}),
        "t1": occupied_first(values.array("t", 1, 1, NONE), "V", "O", sl),
        "t2": occupied_first(values.array("t", 2, 2, NONE), "VV", "OO", sl),
    }


class TestCodegen:
    def test_default_template(self):
        assert DEFAULT_INTEGRALS["x"] == "mopris.g_{block}"

    def test_signature(self, derived):
        assert signature(einsum_code(derived[1], "xi1")) == "def xi1(mopris, t1, t2):"

    def test_blocks_used(self, derived):
        src = "".join(einsum_code(derived[n], "r") for n in (0, 1, 2))
        used = {w.split(",")[0] for w in src.split() if w.startswith("mopris.")}
        assert used == {"mopris.g_OO", "mopris.g_OV", "mopris.g_VV"}

    def test_with_hamiltonian(self):
        h_and_x = hamiltonian() + one_electron_operator()
        src = einsum_code(projection(1, bch(h_and_x, cluster(1), order=1)), "r")
        assert signature(src) == "def r(moeris, mopris, t1):"

    def test_override(self):
        src = einsum_code(projection(1, one_electron_operator()), "r", integrals={"x": "dip.z_{block}"})
        assert signature(src) == "def r(dip):"
        assert "dip.z_OV" in src

    @pytest.mark.parametrize("swap,name", SWAP_NAMES[:2])
    @pytest.mark.parametrize("n", [0, 1, 2])
    def test_values_against_the_oracle(self, fock, values, swap, name, n):
        """Generated code for <mu_n| e^{-T} X e^{T} |HF> == the matrices' value."""
        x = one_electron_operator(name=name, swap=swap)
        t = cluster(1) + cluster(2)
        src = einsum_code(projection(n, bch(x, t, order=2)), "r", integrals={name: "mopris.g_{block}"})
        got = np.asarray(call(src, fock_arrays(fock, values, name, swap)))
        tm = evaluate(fock, t, {}, values)
        xbar = expm_nilpotent(-tm) @ evaluate(fock, x, {}, values) @ expm_nilpotent(tm)
        s = hf_state(fock)
        string, free = bra(n)
        occ = [ix for ix in free if ix.space is O]
        virt = [ix for ix in free if ix.space is V]
        for g in fock.assignments(occ + virt):
            left = fock.string(string, g) if n else fock.identity
            pos = tuple(g[ix] for ix in occ) + tuple(g[ix] - fock.n_occ for ix in virt)
            assert np.isclose(got[pos], float(s @ left @ xbar @ s)), (name, n, pos)

    def test_antisymmetric_sign(self):
        y = one_electron_operator(name="y", swap=ANTI)
        src = einsum_code(projection(1, y), "r", integrals={"y": "mopris.g_{block}"})
        assert 'r -= np.einsum("ia->ia", mopris.g_OV, optimize=True)' in src
