"""Step 20 tests: resolution of the identity (RI, density fitting).

These tests DEFINE Step 20. Settled with the user (2026-12-03): the function is
resolution_of_identity(x); the factors print as B^{Q}_{pq} (the group's notation);
three-index arrays are not part of moeris (Psi4, PySCF or VeloxChem make them), so
generated code takes them as plain placeholder arguments; auxiliary dummies are
Q, P, R, S, ...

  The approximation (ALQEMI's v is <pq||rs>, physicist's, antisymmetrized):
      v^{pq}_{rs} = (pr|qs) - (ps|qr) ~ sum_Q B^{Q}_{pr} B^{Q}_{qs} - sum_Q B^{Q}_{ps} B^{Q}_{qr}
  with B^{Q}_{pq} = B^{Q}_{qp} (real orbitals). Exact when v is built from B, which
  is how every value check below works.

  alqemi/core/indices.py
    Space.AUX: the auxiliary basis. It overlaps only itself; GENERAL does not
    contain it. Auxiliary indices never appear on operators and have no spin.
  alqemi/core/pool.py
    IndexPool issues auxiliary names Q1, Q2, ...
  alqemi/core/tensor.py
    Tensor(name, upper, lower, swap=Swap.NONE, aux=()): aux holds auxiliary indices
    (Space.AUX only; ValueError otherwise), with no symmetry; upper and lower never
    hold an auxiliary index (ValueError). indices = aux + upper + lower. A tensor
    with aux prints name^{aux}_{upper lower}: B^{Q}_{pr} (str and latex).
  alqemi/pipeline/simplify.py
    Auxiliary dummies are relabelled Q, P, R, S, T, U, V, W (then Q1, Q2, ...).
  alqemi/pipeline/ri.py
    resolution_of_identity(x, *, name="B", integral="v") -> Expr. Every tensor named
    `integral` becomes the two products above (Swap.SYMMETRIC factors, one fresh
    auxiliary dummy per integral), so a term with n integrals gives 2^n terms; then
    Simplify. Other tensors are untouched. Works on spin-orbital and on
    spin-integrated equations, in either order with spin_integrate. On
    spin-integrated input, a product with a factor whose two orbital indices have
    opposite spins (B^{Q}_{Ib}: the exchange part of an opposite-spin integral) is
    zero and is dropped.
    ValueError: a term with operators (apply it to a finished equation); an
    `integral` tensor that is not 2+2 indices with Swap.SYMMETRIC; a name that is
    not an identifier.
  alqemi/pipeline/spin.py
    Auxiliary dummies keep no spin: one copy each. Opposite-spin exchange products
    vanish by spin conservation of B (no special case).
  alqemi/codegen/einsum.py
    A tensor with aux is a plain argument "{name}_{block}", block from its orbital
    indices occupied first (B^{Q}_{ai} = B^{Q}_{ia}): B_OO, B_OV, B_VV; with spin
    B_OV, B_ov, ... Axes: auxiliary first, B_OV[Q,i,a] (as Psi4 and PySCF store it).
  Public API: resolution_of_identity (Step 7's PUBLIC_API, api.rst, cheatsheet).

  Checks: the core types; exact printed forms; values against the matrix oracle;
  CCSD residuals (spin-orbital and UHF, both orders) against the v-based code; and
  the user's explicit DF-UMP3 formulas (Psi4-verified script): W_aa, W_bb, W_ab, E2
  and E3. Not in this step (user's defaults): RI intermediates, a Psi4 tutorial.
"""
import inspect
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import alqemi
from alqemi import (
    Expr,
    Index,
    IndexPool,
    Space,
    Spin,
    Swap,
    Tensor,
    Term,
    bch,
    cluster,
    comm,
    einsum_code,
    fluctuation_potential,
    hamiltonian,
    latex,
    projection,
    run,
    simplify,
    spin_integrate,
    tensor_operator,
    vacuum_expectation,
)
from alqemi.tests.evaluate import TensorValues, mismatch
from alqemi.tests.oracle import FockSpace

O, V, G = Space.OCC, Space.VIRT, Space.GENERAL
SYM, NONE = Swap.SYMMETRIC, Swap.NONE
p, q, r, s = (Index(n, G) for n in "pqrs")
i, j = Index("i", O), Index("j", O)
a, b = Index("a", V), Index("b", V)


def ri(*args, **kwargs):
    return alqemi.resolution_of_identity(*args, **kwargs)


def AUX():
    return Space.AUX


def v_(up, lo):
    return Tensor("v", up, lo, SYM)


def one(*scalars, summed=()):
    return Expr((Term(1, scalars, (), frozenset(summed)),))


# =========================================================================
# 1. Core types
class TestCore:
    def test_space(self):
        assert Space.AUX.overlaps(Space.AUX)
        for other in (G, O, V):
            assert not Space.AUX.overlaps(other) and not other.overlaps(Space.AUX)
            assert not other.contains(Space.AUX) and not Space.AUX.contains(other)
        assert Space.AUX.contains(Space.AUX)

    def test_pool(self):
        pool = IndexPool()
        assert [pool.fresh(Space.AUX).name for _ in range(2)] == ["Q1", "Q2"]

    def test_tensor_aux(self):
        Q = Index("Q", Space.AUX)
        t = Tensor("B", (p,), (r,), SYM, aux=(Q,))
        assert t.aux == (Q,)
        assert t.indices == (Q, p, r)
        assert str(t) == "B^{Q}_{pr}"
        assert latex(one(t)) == "B^{Q}_{pr}"
        assert t._rename({Q: Index("P", Space.AUX)}).aux == (Index("P", Space.AUX),)
        assert Tensor("t", (a,), (i,)).aux == ()

    def test_tensor_aux_checks(self):
        Q = Index("Q", Space.AUX)
        with pytest.raises(ValueError):
            Tensor("B", (p,), (r,), SYM, aux=(i,))  # not an auxiliary index
        with pytest.raises(ValueError):
            Tensor("B", (Q,), (p, r))  # auxiliary index in a group

    def test_aux_relabelled_to_letters(self):
        x = ri(one(v_((i, j), (a, b)), v_((a, b), (i, j)), summed=(i, j, a, b)))
        auxes = {ix.name for t in x for ix in t.summed if ix.space is Space.AUX}
        assert auxes == {"Q", "P"}


# =========================================================================
# 2. resolution_of_identity: printed forms and errors
class TestPrinted:
    def test_single_integral(self):
        out = ri(one(v_((p, q), (r, s))))
        assert str(out) == "Σ_{Q} B^{Q}_{pr} B^{Q}_{qs} - Σ_{Q} B^{Q}_{ps} B^{Q}_{qr}"

    def test_latex(self):
        out = ri(one(v_((p, q), (r, s))))
        assert latex(out) == r"\sum_{Q} B^{Q}_{pr}\, B^{Q}_{qs} - \sum_{Q} B^{Q}_{ps}\, B^{Q}_{qr}"

    def test_mp2_energy(self):
        e = projection(0, bch(hamiltonian(), cluster(2), order=1))
        assert str(ri(e)) == (
            "Σ_{i} f^{i}_{i} - 1/2 Σ_{Q,i,j} B^{Q}_{ii} B^{Q}_{jj} + 1/2 Σ_{Q,i,j} B^{Q}_{ij} B^{Q}_{ji}"
            " - 1/2 Σ_{Q,a,b,i,j} B^{Q}_{ia} B^{Q}_{jb} t^{ba}_{ij}"
        )

    def test_two_integrals_give_four_products(self):
        x = one(v_((i, j), (a, b)), v_((a, b), (i, j)), summed=(i, j, a, b))
        assert str(ri(x)) == (
            "2 Σ_{P,Q,a,b,i,j} B^{Q}_{ai} B^{Q}_{bj} B^{P}_{ia} B^{P}_{jb}"
            " - 2 Σ_{P,Q,a,b,i,j} B^{Q}_{ai} B^{Q}_{bj} B^{P}_{ib} B^{P}_{ja}"
        )

    def test_options(self):
        w = Tensor("w", (p, q), (r, s), SYM)
        out = ri(one(w), integral="w", name="L")
        assert str(out) == "Σ_{Q} L^{Q}_{pr} L^{Q}_{qs} - Σ_{Q} L^{Q}_{ps} L^{Q}_{qr}"

    def test_no_integral_unchanged(self):
        x = projection(1, comm(hamiltonian(), cluster(1)))
        y = ri(x, integral="w")
        assert str(y) == str(x)

    def test_errors(self):
        with pytest.raises(ValueError):
            ri(comm(hamiltonian(), cluster(1)))  # operators: not a finished equation
        with pytest.raises(ValueError):
            ri(one(Tensor("v", (p,), (r,), SYM)))  # not 2+2
        with pytest.raises(ValueError):
            ri(one(Tensor("v", (p, q), (r, s), NONE)))  # no swap symmetry
        with pytest.raises(ValueError):
            ri(one(v_((p, q), (r, s))), name="not a name")


# =========================================================================
# 3. Values against the matrix oracle (v built from B, so RI is exact)
@pytest.fixture(scope="module")
def oracle():
    fock = FockSpace(n_occ=2, n_virt=2)
    vals = TensorValues(fock, seed=20)
    B = vals.array("B", 1, 1, SYM, n_aux=1)
    v = np.einsum("Qpr,Qqs->pqrs", B, B) - np.einsum("Qps,Qqr->pqrs", B, B)
    vals.set("v", 2, 2, SYM, v)
    return fock, vals


@pytest.mark.parametrize("case", ["E(MP2)", "[H,T1] singles", "[Phi,T2] doubles"])
def test_oracle(oracle, case):
    fock, vals = oracle
    expr = {
        "E(MP2)": lambda: projection(0, bch(hamiltonian(), cluster(2), order=1)),
        "[H,T1] singles": lambda: projection(1, comm(hamiltonian(), cluster(1))),
        "[Phi,T2] doubles": lambda: projection(2, comm(fluctuation_potential(), cluster(2))),
    }[case]()
    out = ri(expr)
    assert any(isinstance(t, Tensor) and t.name == "B" for term in out for t in term.scalars)
    assert mismatch(fock, expr, out, tensors=vals) is None


# =========================================================================
# 4. CCSD residuals through generated code: spin-orbital and UHF, both orders
NOA, NOB, NVA, NVB, NAUX = 3, 2, 2, 3, 4
SPIN = np.array([0] * NOA + [1] * NOB + [0] * NVA + [1] * NVB)
NM = len(SPIN)
SL = {"O": slice(0, NOA), "o": slice(NOA, NOA + NOB), "V": slice(NOA + NOB, NOA + NOB + NVA),
      "v": slice(NOA + NOB + NVA, NM)}
SO = {"O": slice(0, NOA + NOB), "V": slice(NOA + NOB, NM)}


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(2020)
    same = (SPIN[:, None] == SPIN[None, :]).astype(float)
    B = rng.normal(size=(NAUX, NM, NM))
    B = (B + B.transpose(0, 2, 1)) * same
    v = np.einsum("Qpr,Qqs->pqrs", B, B) - np.einsum("Qps,Qqr->pqrs", B, B)
    f = rng.normal(size=(NM, NM))
    f = (f + f.T) * same
    t1 = rng.normal(size=(NM, NM)) * same  # [upper a, lower i]
    t2 = rng.normal(size=(NM,) * 4)
    t2 = t2 - t2.transpose(1, 0, 2, 3)
    t2 = t2 - t2.transpose(0, 1, 3, 2)
    mask = np.zeros((NM,) * 4)
    for idx in np.ndindex(*mask.shape):
        mask[idx] = sorted(SPIN[list(idx[:2])]) == sorted(SPIN[list(idx[2:])])
    return SimpleNamespace(B=B, v=v, f=f, t1=t1, t2=t2 * mask)


def _arrays(m, sl, spinful):
    blocks2 = ["OO", "OV", "VV"] + (["oo", "ov", "vv"] if spinful else [])
    eri = ("OOOO OOOV OOVV OVOV OVVV VVVV oooo ooov oovv ovov ovvv vvvv "
           "OoOo OoOv oOoV OoVv OvOv oVoV OvVv oVvV VvVv").split() if spinful else \
        "OOOO OOOV OOVV OVOV OVVV VVVV".split()
    out = {"moeris": SimpleNamespace(
        **{"f_" + k: m.f[sl[k[0]], sl[k[1]]].copy() for k in blocks2},
        **{"g_" + k: m.v[tuple(sl[c] for c in k)].copy() for k in eri},
    )}
    for k in blocks2:
        out["B_" + k] = m.B[:, sl[k[0]], sl[k[1]]].copy()
    if spinful:
        for k in ["OV", "ov"]:
            out["t1_" + k] = m.t1[sl[k[1]], sl[k[0]]].T.copy()
        for k in ["OOVV", "OoVv", "oovv"]:
            out["t2_" + k] = m.t2[sl[k[2]], sl[k[3]], sl[k[0]], sl[k[1]]].transpose(2, 3, 0, 1).copy()
    else:
        out["t1"] = m.t1[sl["V"], sl["O"]].T.copy()
        out["t2"] = m.t2[sl["V"], sl["V"], sl["O"], sl["O"]].transpose(2, 3, 0, 1).copy()
    return out


def call(src, arrays):
    namespace = {}
    exec(compile(src, "<generated>", "exec"), namespace)
    (fn,) = [x for x in namespace.values() if inspect.isfunction(x)]
    return np.asarray(fn(**{k: arrays[k] for k in inspect.signature(fn).parameters}))


@pytest.fixture(scope="module")
def ccsd():
    """CCSD energy and residuals, derived as in tutorial 04 (about 10 s)."""
    H, T1, T2 = hamiltonian(), cluster(1), cluster(2)
    hbar = bch(H, T1 + T2, order=3)
    c4 = H
    for _ in range(4):
        c4 = run(comm(c4, T1))
    return {
        0: vacuum_expectation(bch(H, T1 + T2, order=2)),
        1: projection(1, hbar),
        2: simplify(projection(2, hbar) + projection(2, c4).scale(Fraction(1, 24))),
    }


@pytest.mark.parametrize("n", [0, 1, 2])
def test_ccsd_spin_orbital(model, ccsd, n):
    arrays = _arrays(model, SO, spinful=False)
    want = call(einsum_code(ccsd[n], "r_v"), arrays)
    got = call(einsum_code(ri(ccsd[n]), "r_ri"), arrays)
    assert np.allclose(got, want)


@pytest.mark.parametrize("n", [0, 1, 2])
def test_ccsd_uhf_both_orders(model, ccsd, n):
    arrays = _arrays(model, SL, spinful=True)
    plain = spin_integrate(ccsd[n])
    first = spin_integrate(ri(ccsd[n]))
    second = {k: ri(x) for k, x in spin_integrate(ccsd[n]).items()}
    assert list(first) == list(plain) == list(second)
    for key in plain:
        want = call(einsum_code(plain[key], "r_v"), arrays)
        assert np.allclose(call(einsum_code(first[key], "r1"), arrays), want), key
        assert np.allclose(call(einsum_code(second[key], "r2"), arrays), want), key


def test_opposite_spin_integral_after_spin_integration():
    I, j = Index("I", O, Spin.ALPHA), Index("j", O, Spin.BETA)
    A, bb = Index("A", V, Spin.ALPHA), Index("b", V, Spin.BETA)
    out = ri(one(v_((I, j), (A, bb))))
    assert str(out) == "Σ_{Q} B^{Q}_{IA} B^{Q}_{jb}"


def test_opposite_spin_has_no_exchange():
    (block,) = [x for k, x in spin_integrate(ri(projection(0, bch(hamiltonian(), cluster(2), order=1)))).items()]
    mixed = [t for t in block if any(ix.spin is Spin.ALPHA for ix in t.summed)
             and any(ix.spin is Spin.BETA for ix in t.summed)
             and any(isinstance(x, Tensor) and x.name == "t" for x in t.scalars)]
    assert len(mixed) == 1
    assert "B^{Q}_{IA} B^{Q}_{ia} t^{aA}_{Ii}" in str(Expr(tuple(mixed)))


# =========================================================================
# 5. Code generation: placeholder arguments, auxiliary axis first
def test_codegen_names_and_axes():
    e = ri(projection(0, bch(hamiltonian(), cluster(2), order=1)))
    src = einsum_code(e, "e_so")
    assert "def e_so(moeris, B_OO, B_OV, t2):" in src
    assert '"Qia,Qjb,ijba->", B_OV, B_OV, t2' in src
    src = einsum_code(spin_integrate(e)[""], "e2")
    assert "def e2(moeris, B_OO, B_OV, B_oo, B_ov, t2_OOVV, t2_OoVv, t2_oovv):" in src
    assert '"QIA,Qia,IiAa->", B_OV, B_ov, t2_OoVv' in src


def test_codegen_virtual_occupied_block_is_occupied_first():
    Q = Index("Q", Space.AUX)
    x = one(Tensor("B", (a,), (i,), SYM, aux=(Q,)), Tensor("u", (i,), (a,)), summed=(Q,))
    src = einsum_code(x, "f")
    assert "B_OV" in src and "B_VO" not in src


# =========================================================================
# 6. The user's explicit DF-UMP3 (Psi4-verified script; lower case = alpha there,
#    upper case = alpha in ALQEMI). Amplitudes stored T[i,a,j,b] = t_ij^ab.
def _user_w(Bov_a, Boo_a, Bvv_a, Bov_b, Boo_b, Bvv_b, T_aa, T_bb, T_ab):
    def antisym4(Z):
        return Z - Z.transpose(2, 1, 0, 3) - Z.transpose(0, 3, 2, 1) + Z.transpose(2, 3, 0, 1)

    def pp_ladder(B1, B2, T):
        W = np.zeros_like(T)
        for x in range(B1.shape[1]):
            acbd = np.einsum("Qc,Qbd->cbd", B1[:, x, :], B2)
            W[:, x, :, :] = np.einsum("cbd,icjd->ijb", acbd, T)
        return W

    def hh_ladder(B1, B2, T):
        return np.einsum("kilj,kalb->iajb", np.einsum("Qki,Qlj->kilj", B1, B2), T)

    def same_spin_W(Bov, Boo, Bvv, T, I_same, T_os, Bov_other):
        W = pp_ladder(Bvv, Bvv, T) + hh_ladder(Boo, Boo, T)
        kjbc = np.einsum("Qkj,Qbc->kjbc", Boo, Bvv)
        KCjb = np.einsum("QKC,Qjb->KCjb", Bov_other, Bov)
        Z = np.einsum("iakc,kcjb->iajb", T, I_same)
        Z -= np.einsum("iakc,kjbc->iajb", T, kjbc)
        Z += np.einsum("iaKC,KCjb->iajb", T_os, KCjb)
        return W + antisym4(Z)

    I_aa = np.einsum("Qia,Qjb->iajb", Bov_a, Bov_a)
    I_bb = np.einsum("Qia,Qjb->iajb", Bov_b, Bov_b)
    I_ab = np.einsum("Qia,Qjb->iajb", Bov_a, Bov_b)
    W_aa = same_spin_W(Bov_a, Boo_a, Bvv_a, T_aa, I_aa, T_ab, Bov_b)
    W_bb = same_spin_W(Bov_b, Boo_b, Bvv_b, T_bb, I_bb, T_ab.transpose(2, 3, 0, 1), Bov_a)
    W_ab = pp_ladder(Bvv_a, Bvv_b, T_ab) + hh_ladder(Boo_a, Boo_b, T_ab)
    W_ab += np.einsum("iakc,kcJB->iaJB", T_aa, I_ab)
    W_ab += np.einsum("iaKC,KCJB->iaJB", T_ab, I_bb)
    W_ab -= np.einsum("iaKC,KJBC->iaJB", T_ab, np.einsum("QKJ,QBC->KJBC", Boo_b, Bvv_b))
    W_ab -= np.einsum("kaJC,kiBC->iaJB", T_ab, np.einsum("Qki,QBC->kiBC", Boo_a, Bvv_b))
    W_ab -= np.einsum("icKB,KJac->iaJB", T_ab, np.einsum("QKJ,Qac->KJac", Boo_b, Bvv_a))
    W_ab += np.einsum("JBKC,iaKC->iaJB", T_bb, I_ab)
    W_ab += np.einsum("kcJB,kcia->iaJB", T_ab, I_aa)
    W_ab -= np.einsum("kcJB,kiac->iaJB", T_ab, np.einsum("Qki,Qac->kiac", Boo_a, Bvv_a))
    e2 = (0.25 * np.einsum("iajb,iajb->", I_aa - I_aa.transpose(0, 3, 2, 1), T_aa)
          + 0.25 * np.einsum("iajb,iajb->", I_bb - I_bb.transpose(0, 3, 2, 1), T_bb)
          + np.einsum("iajb,iajb->", I_ab, T_ab))
    e3 = (0.25 * np.einsum("iajb,iajb->", T_aa, W_aa) + 0.25 * np.einsum("iajb,iajb->", T_bb, W_bb)
          + np.einsum("iajb,iajb->", T_ab, W_ab))
    return {"OOVV": W_aa, "oovv": W_bb, "OoVv": W_ab}, e2, e3


def test_user_df_ump3(model):
    A = _arrays(model, SL, spinful=True)
    T = {k: A["t2_" + k].transpose(0, 2, 1, 3) for k in ["OOVV", "oovv", "OoVv"]}  # [i,a,j,b]
    W_user, e2_user, e3_user = _user_w(A["B_OV"], A["B_OO"], A["B_VV"], A["B_ov"], A["B_oo"], A["B_vv"],
                                       T["OOVV"], T["oovv"], T["OoVv"])
    phi = fluctuation_potential()
    W = spin_integrate(ri(projection(2, comm(phi, cluster(2)))))
    assert list(W) == ["OOVV", "OoVv", "oovv"]
    e3 = 0.0
    for key, fac in [("OOVV", 0.25), ("OoVv", 1.0), ("oovv", 0.25)]:
        got = call(einsum_code(W[key], "w"), A)  # [i,j,a,b]
        assert np.allclose(got, W_user[key].transpose(0, 2, 1, 3)), key
        e3 += fac * np.einsum("ijab,ijab->", A["t2_" + key], got)
    assert np.isclose(e3, e3_user)
    E2 = spin_integrate(ri(projection(0, comm(phi, cluster(2)))))[""]
    assert np.isclose(call(einsum_code(E2, "e2"), A), e2_user)


def test_tensor_operator_unaffected():
    assert tensor_operator("u", [G], [G]).terms[0].scalars[0].aux == ()
