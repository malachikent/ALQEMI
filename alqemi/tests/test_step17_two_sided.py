"""Step 17 tests: right and two-sided projections.

These tests DEFINE Step 17. Every value is checked against the oracle: <bra| A |ket>
computed from matrices, with |HF> the occupied modes filled. The user's reference
tables (F. Pawlowski, "CCSD Matrix Elements for the Property Operator", spin-orbital
and UHF, Tables 4-7 and 7a) are transcribed as hand-written einsum functions.

Notation: A is any operator (H, X, e^{-T} X e^{T}, ...); X is only the one-electron
operator (decision 15). |mu> = tau_mu |HF>, <mu| = <HF| tau_mu^dagger (Step 9).

  alqemi/pipeline/project.py
    projection(bra, x, ket=0) -> Expr
        <mu_bra| x |nu_ket> = <HF| tau_mu^dagger x tau_nu |HF>; rank 0 is |HF>.
        The result is a block of the matrix: operator-free terms whose free indices
        are those of the bra and ket excitations. Common cases:
          projection(n, A)        <mu_n| A |HF>   (unchanged: identical result)
          projection(0, A, n)     <HF| A |mu_n>   (e.g. the eta vector)
          projection(m, A, n)     <mu_m| A |nu_n>
        Free index names (DESIGN_DECISIONS 17):
          - the bra uses excitation(bra): a, b, c, ... / i, j, k, ...;
          - the ket uses excitation(ket) (a, b, c / i, j, k) when the bra is |HF>,
            and excitation(ket, ket=True) (d, e, f / l, m, n) otherwise.
        So projection(0, X, 1) is x^{i}_{a} (Table 4), named as the reference does.
        projection(0, x, 0) is vacuum_expectation(x); projection(n, x, 0) is
        projection(n, x).
        ValueError: ket not an int in range (bool too); bra or ket above 3 when the
        other side is not |HF> (the two name sets would collide); a free index of x
        with a name the bra or ket uses.

  alqemi/builders.py
    excitation(n, *, ket=False) -> Expr
        ket=False: unchanged (a, b, c, ... / i, j, k, ...; 1 <= n <= 7).
        ket=True: names d, e, f / l, m, n, so tau_nu can sit inside a bracket
        projected on a bra: a+_d a+_e .. a_m a_l. 1 <= n <= 3 (ValueError otherwise).

  alqemi/core/expr.py: brackets rename clashing dummies
    Bracket(kind, left, right) (so comm and acomm too) renames every summed index of
    one operand (at any depth) whose name is a free index name of the other operand
    to a fresh IndexPool name of the same space and spin (numbered, decision 12),
    avoiding every name in both operands. Free indices never change; operands
    without such a clash are stored unchanged. Previously this raised "bound inside
    a bracket shadow the enclosing term", e.g. comm(bch(H, T), excitation(2)).

  Reference equations (bar X = bch(X, T1 + T2, order=2); R_n = cluster(n, name="r"))
    Table 4   <HF| bar X |mu_1> = x_ia (1 term)        Table 5   <HF| bar X |mu_2> = 0
    Table 6   <mu_1| [bar X, R1] |HF> = x_ab R_i^b - R_j^a x_ji - R_j^a t_i^b x_jb
                                        - t_j^a R_i^b x_jb
              <mu_1| [bar X, R2] |HF> = x_jb R_ij^ab   (the PDF prints t_ij^ab: a typo;
                                        the oracle and the tests settle it as R)
    Table 7   <mu_2| [bar X, R1] |HF> = (1 - P_ij) R_i^c t_jk^ab x_kc
                                        + (1 - P_ab) R_k^a t_ij^bc x_kc
              <mu_2| [bar X, R2] |HF> = (1 - P_ij) R_jk^ab x_ki + (1 - P_ab) R_ij^ac x_bc
                                        + (1 - P_ij) t_i^c R_jk^ab x_kc
                                        + (1 - P_ab) t_k^a R_ij^bc x_kc
    UHF: Table 4 per spin (OV, ov), Table 6 per spin, Table 7a (mixed spin, OoVv).
    The property Jacobian with explicit nu indices, <mu| [bar X, tau_nu] |HF>, is
    projection(m, comm(bar X, excitation(n, ket=True))).

  No new public names: projection and excitation gain arguments.
"""
import itertools
from types import SimpleNamespace

import numpy as np
import pytest

from alqemi.builders import cluster, excitation, hamiltonian, one_electron_operator
from alqemi.codegen.einsum import einsum_code
from alqemi.core.expr import Bracket, BracketKind, Expr, Term, acomm, as_expr, comm
from alqemi.core.indices import Index, Space
from alqemi.core.operators import OpString, ann, cre
from alqemi.core.tensor import Swap, Tensor
from alqemi.pipeline.bch import bch
from alqemi.pipeline.project import projection, vacuum_expectation
from alqemi.pipeline.run import run
from alqemi.pipeline.spin import spin_integrate
from alqemi.tests.evaluate import TensorValues, evaluate, mismatch
from alqemi.tests.oracle import FockSpace, anticommutator, commutator
from alqemi.tests.test_step16_one_electron import (
    NOA, NOB, NVA, NVB, SL, SO, _spin_mask, call, expm_nilpotent, hf_state, occupied_first,
)

O, V = Space.OCC, Space.VIRT
SYM, NONE = Swap.SYMMETRIC, Swap.NONE
BRA_OCC, BRA_VIRT = [Index(n, O) for n in "ijk"], [Index(n, V) for n in "abc"]
KET_OCC, KET_VIRT = [Index(n, O) for n in "lmn"], [Index(n, V) for n in "def"]


def names(expr):
    return sorted(ix.name for ix in as_expr(expr).free_indices)


# =========================================================================
# oracle
@pytest.fixture(scope="module")
def fock():
    return FockSpace(n_occ=2, n_virt=2)


@pytest.fixture(scope="module")
def values(fock):
    return TensorValues(fock, seed=17)


def bra_string(n):
    """tau_mu^dagger = a+_i a+_j .. a_b a_a."""
    occ, virt = BRA_OCC[:n], BRA_VIRT[:n]
    return OpString(tuple([cre(x) for x in occ] + [ann(x) for x in reversed(virt)])), occ + virt


def ket_string(n, bra):
    """tau_nu = a+_a a+_b .. a_j a_i (bra is HF) or a+_d a+_e .. a_m a_l."""
    occ, virt = (BRA_OCC, BRA_VIRT) if bra == 0 else (KET_OCC, KET_VIRT)
    occ, virt = occ[:n], virt[:n]
    return OpString(tuple([cre(x) for x in virt] + [ann(x) for x in reversed(occ)])), occ + virt


def check(fock, values, bra, ket, result, mat):
    """result == <mu_bra| mat |nu_ket> for every value of the free indices."""
    assert all(t.factors == () for t in result)
    s = hf_state(fock)
    bs, bfree = bra_string(bra)
    ks, kfree = ket_string(ket, bra)

    def direct(g):
        left = fock.string(bs, g) if bra else fock.identity
        right = fock.string(ks, g) if ket else fock.identity
        return float(s @ left @ mat @ right @ s) * fock.identity

    return mismatch(fock, result, direct, extra=bfree + kfree, tensors=values) is None


def xbar_matrix(fock, values, x, t):
    tm = evaluate(fock, t, {}, values)
    return expm_nilpotent(-tm) @ evaluate(fock, x, {}, values) @ expm_nilpotent(tm)


RANKS = [(m, n) for m in (0, 1, 2) for n in (0, 1, 2)]


# =========================================================================
# 1. The ket argument
class TestSignature:
    @pytest.mark.parametrize("n", [0, 1, 2])
    def test_ket_0_is_projection(self, n):
        h = hamiltonian()
        assert projection(n, h, 0) == projection(n, h)

    def test_both_0_is_vacuum_expectation(self):
        assert projection(0, hamiltonian(), 0) == vacuum_expectation(hamiltonian())

    @pytest.mark.parametrize("ket,want", [(1, "ai"), (2, "abij")])
    def test_ket_names_after_hf(self, ket, want):
        assert names(projection(0, hamiltonian(), ket)) == sorted(want)

    @pytest.mark.parametrize("bra,ket,want", [(1, 1, "aidl"), (1, 2, "aidelm"), (2, 1, "abijdl"), (2, 2, "abijdelm")])
    def test_ket_names_after_a_bra(self, bra, ket, want):
        assert names(projection(bra, hamiltonian(), ket)) == sorted(want)

    @pytest.mark.parametrize("ket", [-1, 8, 1.0, "1", True, None])
    def test_bad_ket(self, ket):
        with pytest.raises(ValueError):
            projection(0, hamiltonian(), ket)

    @pytest.mark.parametrize("bra,ket", [(4, 1), (1, 4)])
    def test_names_would_collide(self, bra, ket):
        with pytest.raises(ValueError):
            projection(bra, hamiltonian(), ket)

    @pytest.mark.parametrize("bra,ket,name,space", [(0, 1, "a", V), (1, 1, "d", V), (1, 1, "l", O)])
    def test_free_index_clash(self, bra, ket, name, space):
        x = Expr((Term(scalars=(Tensor("u", (Index(name, space),), ()),)),))
        with pytest.raises(ValueError):
            projection(bra, x, ket)


# =========================================================================
# 2. excitation(n, ket=True)
class TestKetExcitation:
    def test_rank_2(self):
        d, e = KET_VIRT[:2]
        l, m = KET_OCC[:2]
        (term,) = excitation(2, ket=True).terms
        assert term.coeff == 1 and term.scalars == () and term.summed == frozenset()
        assert term.factors == (OpString((cre(d), cre(e), ann(m), ann(l))),)

    def test_default_unchanged(self):
        assert excitation(2, ket=False) == excitation(2)

    @pytest.mark.parametrize("n", [0, 4, 7])
    def test_rank_limit(self, n):
        with pytest.raises(ValueError):
            excitation(n, ket=True)


# =========================================================================
# 3. Brackets rename clashing dummies
class TestBracketRenaming:
    def test_comm_with_excitation_no_longer_raises(self, fock, values):
        a, i = BRA_VIRT[0], BRA_OCC[0]
        # sum_ai t^a_i a+_a a_i, written with the very names excitation(1) uses
        t1 = Expr((Term(scalars=(Tensor("t", (a,), (i,)),), factors=(OpString((cre(a), ann(i))),),
                        summed=frozenset({a, i})),))
        h = hamiltonian()
        br = comm(comm(h, t1), excitation(1))
        assert as_expr(br).free_indices == frozenset({a, i})
        hm, tm = evaluate(fock, h, {}, values), evaluate(fock, t1, {}, values)

        def direct(g):
            return commutator(commutator(hm, tm), fock.string(excitation(1).terms[0].factors[0], g))

        assert mismatch(fock, run(br), direct, tensors=values) is None

    @pytest.mark.parametrize("kind", [BracketKind.COMM, BracketKind.ACOMM])
    def test_free_indices_never_change(self, kind):
        p = Index("p")
        left = Expr((Term(scalars=(Tensor("u", (p,), ()),), factors=(OpString((cre(p),)),), summed=frozenset({p})),))
        right = Expr((Term(factors=(OpString((ann(p),)),)),))  # p free here
        br = Bracket(kind, left, right)
        assert br.right == right
        (lt,) = br.left.terms
        assert p not in lt.summed and len(lt.summed) == 1
        (new,) = lt.summed
        assert new.space is p.space and new.spin is p.spin

    @pytest.mark.parametrize("make", [comm, acomm])
    def test_value_after_renaming(self, fock, values, make):
        """Even strings for comm, odd ones for acomm (rank reduction, decision 6)."""
        p, q = Index("p"), Index("q")
        if make is comm:  # sum_p u^{p}_{q} a+_p a_q  with  a+_q a_p (p free)
            lt = Term(scalars=(Tensor("u", (p,), (q,)),), factors=(OpString((cre(p), ann(q))),), summed=frozenset({p}))
            rs = OpString((cre(q), ann(p)))
        else:  # sum_p u^{p} a+_p  with  a_p (p free)
            lt = Term(scalars=(Tensor("u", (p,), ()),), factors=(OpString((cre(p),)),), summed=frozenset({p}))
            rs = OpString((ann(p),))
        left, right = Expr((lt,)), Expr((Term(factors=(rs,)),))
        op = commutator if make is comm else anticommutator

        def direct(g):
            return op(evaluate(fock, left, g, values), fock.string(rs, g))

        assert mismatch(fock, run(make(left, right)), direct, extra=[p, q], tensors=values) is None

    def test_no_clash_unchanged(self):
        h, t = hamiltonian(), cluster(2)
        br = comm(h, t)
        assert br.left == h and br.right == t

    def test_jacobian_with_explicit_nu(self, fock, values):
        """<mu_1| [bar X, tau_nu] |HF> with tau_nu = excitation(1, ket=True)."""
        x, t = one_electron_operator(), cluster(1) + cluster(2)
        xbar = bch(x, t, order=2)
        out = projection(1, comm(xbar, excitation(1, ket=True)))
        assert names(out) == sorted("aidl")
        xm = xbar_matrix(fock, values, x, t)
        s = hf_state(fock)
        bs, bfree = bra_string(1)
        ks, kfree = ket_string(1, 1)

        def direct(g):
            km = fock.string(ks, g)
            return float(s @ fock.string(bs, g) @ commutator(xm, km) @ s) * fock.identity

        assert mismatch(fock, out, direct, extra=bfree + kfree, tensors=values) is None


# =========================================================================
# 4. Oracle: every (bra, ket) pair up to doubles
class TestOracle:
    @pytest.mark.parametrize("bra,ket", RANKS)
    def test_hamiltonian(self, fock, values, bra, ket):
        h = hamiltonian()
        assert check(fock, values, bra, ket, projection(bra, h, ket), evaluate(fock, h, {}, values))

    @pytest.mark.parametrize("bra,ket", RANKS)
    def test_one_electron(self, fock, values, bra, ket):
        x = one_electron_operator()
        assert check(fock, values, bra, ket, projection(bra, x, ket), evaluate(fock, x, {}, values))

    @pytest.mark.parametrize("bra,ket", [(0, 1), (0, 2), (1, 1), (1, 2), (2, 1)])
    def test_similarity_transformed(self, fock, values, bra, ket):
        x, t = one_electron_operator(), cluster(1) + cluster(2)
        out = projection(bra, bch(x, t, order=2), ket)
        assert check(fock, values, bra, ket, out, xbar_matrix(fock, values, x, t))

    def test_nonsymmetric_operator(self, fock, values):
        """<HF| A |mu_1> and <mu_1| A |HF> differ when A is not Hermitian."""
        z = one_electron_operator(name="z", swap=NONE)
        zm = evaluate(fock, z, {}, values)
        assert check(fock, values, 0, 1, projection(0, z, 1), zm)
        assert check(fock, values, 1, 0, projection(1, z), zm)


# =========================================================================
# 5. Pawlowski Tables 4-7, spin-orbital
NO, NVI = 3, 2


@pytest.fixture(scope="module")
def xbar():
    return bch(one_electron_operator(), cluster(1) + cluster(2), order=2)


@pytest.fixture(scope="module")
def jacobian(xbar):
    """<mu_m| [bar X, R_n] |HF> for m, n in 1, 2."""
    return {(m, n): projection(m, comm(xbar, cluster(n, name="r"))) for m in (1, 2) for n in (1, 2)}


@pytest.fixture(scope="module")
def so():
    vals = TensorValues(SimpleNamespace(n_modes=NO + NVI), seed=171)
    x = vals.array("x", 1, 1, SYM)
    out = {"mopris": SimpleNamespace(**{f"g_{b}": x[SO[b[0]], SO[b[1]]].copy() for b in ["OO", "OV", "VV"]})}
    for name in "tr":
        out[f"{name}1"] = occupied_first(vals.array(name, 1, 1, NONE), "V", "O", SO)
        out[f"{name}2"] = occupied_first(vals.array(name, 2, 2, NONE), "VV", "OO", SO)
    return out


def pij(x):
    return x - x.swapaxes(0, 1)


def pab(x):
    return x - x.swapaxes(2, 3)


def table6_r1(m, t1, r1):
    out = np.einsum("ab,ib->ia", m.g_VV, r1) - np.einsum("ja,ji->ia", r1, m.g_OO)
    out -= np.einsum("ja,ib,jb->ia", r1, t1, m.g_OV)
    out -= np.einsum("ja,ib,jb->ia", t1, r1, m.g_OV)
    return out


def table6_r2(m, amp2):
    return np.einsum("jb,ijab->ia", m.g_OV, amp2)


def doubles_bare(m, amp2):
    return pij(np.einsum("jkab,ki->ijab", amp2, m.g_OO)) + pab(np.einsum("ijac,bc->ijab", amp2, m.g_VV))


def doubles_t1t2(m, amp1, amp2):
    """(1 - P_ij) amp1_i^c amp2_jk^ab x_kc + (1 - P_ab) amp1_k^a amp2_ij^bc x_kc."""
    out = pij(np.einsum("ic,jkab,kc->ijab", amp1, amp2, m.g_OV))
    return out + pab(np.einsum("ka,ijbc,kc->ijab", amp1, amp2, m.g_OV))


class TestSpinOrbitalTables:
    def test_table4(self, xbar, so):
        out = projection(0, xbar, 1)
        assert len(out) == 1 and names(out) == ["a", "i"]
        assert np.allclose(call(einsum_code(out, "eta1"), so), so["mopris"].g_OV)

    def test_table5(self, xbar):
        assert len(projection(0, xbar, 2)) == 0

    def test_table6_r1(self, jacobian, so):
        got = call(einsum_code(jacobian[1, 1], "r"), so)
        assert np.allclose(got, table6_r1(so["mopris"], so["t1"], so["r1"]))

    def test_table6_r2(self, jacobian, so):
        got = call(einsum_code(jacobian[1, 2], "r"), so)
        assert np.allclose(got, table6_r2(so["mopris"], so["r2"]))

    def test_table6_r2_is_not_the_printed_t(self, jacobian, so):
        """The PDF prints x_jb t_ij^ab; with r != t that is a different value."""
        got = call(einsum_code(jacobian[1, 2], "r"), so)
        assert not np.allclose(got, table6_r2(so["mopris"], so["t2"]))

    def test_table7_r1(self, jacobian, so):
        got = call(einsum_code(jacobian[2, 1], "r"), so)
        assert np.allclose(got, doubles_t1t2(so["mopris"], so["r1"], so["t2"]))

    def test_table7_r2(self, jacobian, so):
        got = call(einsum_code(jacobian[2, 2], "r"), so)
        m = so["mopris"]
        assert np.allclose(got, doubles_bare(m, so["r2"]) + doubles_t1t2(m, so["t1"], so["r2"]))


# =========================================================================
# 6. Pawlowski UHF Tables 4, 6, 7a
N = NOA + NOB + NVA + NVB


@pytest.fixture(scope="module")
def uhf():
    vals = TensorValues(SimpleNamespace(n_modes=N), seed=172)
    x = vals.array("x", 1, 1, SYM) * _spin_mask(2, 1)
    out = {"mopris": SimpleNamespace(**{f"g_{b}": x[SL[b[0]], SL[b[1]]].copy() for b in "OO oo OV ov VV vv".split()})}
    for name in "tr":
        a1 = vals.array(name, 1, 1, NONE) * _spin_mask(2, 1)
        a2 = vals.array(name, 2, 2, NONE) * _spin_mask(4, 2)
        for b in ["OV", "ov"]:
            out[f"{name}1_{b}"] = occupied_first(a1, b[1], b[0], SL)
        for b in ["OOVV", "OoVv", "oovv"]:
            out[f"{name}2_{b}"] = occupied_first(a2, b[2:], b[:2], SL)
    return out


def uhf_table6_r1_alpha(m, t1_OV, r1_OV):
    s = SimpleNamespace(g_OO=m.g_OO, g_OV=m.g_OV, g_VV=m.g_VV)
    return table6_r1(s, t1_OV, r1_OV)


def uhf_table6_r2_alpha(m, r2_OOVV, r2_OoVv):
    return np.einsum("jb,ijab->ia", m.g_OV, r2_OOVV) + np.einsum("jb,ijab->ia", m.g_ov, r2_OoVv)


def uhf_7a_bare(m, amp2):
    """Mixed spin <^{Ab}_{Ij}|[X, amp2]|HF>: alpha I, A (upper case), beta j, b."""
    out = -np.einsum("KjAb,KI->IjAb", amp2, m.g_OO) - np.einsum("IkAb,kj->IjAb", amp2, m.g_oo)
    return out + np.einsum("IjAc,bc->IjAb", amp2, m.g_vv) + np.einsum("IjCb,AC->IjAb", amp2, m.g_VV)


def uhf_7a_pair(m, a1_OV, a1_ov, a2):
    """Mixed spin <^{Ab}_{Ij}|[[X, amp1], amp2]|HF>."""
    out = -np.einsum("IC,KjAb,KC->IjAb", a1_OV, a2, m.g_OV)
    out -= np.einsum("jc,IkAb,kc->IjAb", a1_ov, a2, m.g_ov)
    out -= np.einsum("KA,IjCb,KC->IjAb", a1_OV, a2, m.g_OV)
    out -= np.einsum("kb,IjAc,kc->IjAb", a1_ov, a2, m.g_ov)
    return out


class TestUHFTables:
    def test_table4(self, xbar, uhf):
        blocks = spin_integrate(projection(0, xbar, 1))
        assert list(blocks) == ["OV", "ov"]
        assert np.allclose(call(einsum_code(blocks["OV"], "r"), uhf), uhf["mopris"].g_OV)
        assert np.allclose(call(einsum_code(blocks["ov"], "r"), uhf), uhf["mopris"].g_ov)

    def test_table6_alpha(self, jacobian, uhf):
        m = uhf["mopris"]
        got = call(einsum_code(spin_integrate(jacobian[1, 1])["OV"], "r"), uhf)
        assert np.allclose(got, uhf_table6_r1_alpha(m, uhf["t1_OV"], uhf["r1_OV"]))
        got = call(einsum_code(spin_integrate(jacobian[1, 2])["OV"], "r"), uhf)
        assert np.allclose(got, uhf_table6_r2_alpha(m, uhf["r2_OOVV"], uhf["r2_OoVv"]))

    def test_table7a_r1(self, jacobian, uhf):
        got = call(einsum_code(spin_integrate(jacobian[2, 1])["OoVv"], "r"), uhf)
        assert np.allclose(got, uhf_7a_pair(uhf["mopris"], uhf["r1_OV"], uhf["r1_ov"], uhf["t2_OoVv"]))

    def test_table7a_r2(self, jacobian, uhf):
        m = uhf["mopris"]
        got = call(einsum_code(spin_integrate(jacobian[2, 2])["OoVv"], "r"), uhf)
        want = uhf_7a_bare(m, uhf["r2_OoVv"]) + uhf_7a_pair(m, uhf["t1_OV"], uhf["t1_ov"], uhf["r2_OoVv"])
        assert np.allclose(got, want)
