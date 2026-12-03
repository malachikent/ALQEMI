"""Step 18 tests: ionization and attachment (particle-number-changing) operators.

These tests DEFINE Step 18 (spin-orbital; UHF spin blocks are Step 18b). The algebra
does not change: HJO's identities and the projections never assumed that an operator
conserves the number of electrons. Step 18 adds the states and amplitude operators
of electron removal (ionization, IP) and addition (attachment, EA), and lets
``projection`` take such states as its bra and ket.

Values are checked against the oracle (matrices on the whole Fock space, so states
with N - 1 and N + 1 electrons are as real as N-electron ones). One test is physics:
in a complete IP (EA) space, the matrix <mu|H|nu> has exactly the eigenvalues of H
among N - 1 (N + 1) electrons.

  alqemi/builders.py
    ionization(n, *, ket=False) -> Expr
        tau for an n-hole, (n-1)-particle state |mu> = tau |HF> (N - 1 electrons);
        one term, coefficient 1, FREE indices, no sum, like excitation(n):
          n = 1: a_i      n = 2: a+_a a_j a_i      n = 3: a+_a a+_b a_k a_j a_i
        Names a, b / i, j, k (ket=True: d, e / l, m, n). 1 <= n <= 3, else ValueError.
    attachment(n, *, ket=False) -> Expr
        tau for an n-particle, (n-1)-hole state (N + 1 electrons):
          n = 1: a+_a     n = 2: a+_a a+_b a_i     n = 3: a+_a a+_b a+_c a_j a_i
        Same names and limits.
    ionization_operator(n, *, name="r", pool=None) -> Expr
        R_n (IP) = tensor_operator(name, [VIRT] * (n-1), [OCC] * n):
        R_1 = sum_i r_i a_i, R_2 = 1/2 sum r^{a}_{ij} a+_a a_j a_i, ...
    attachment_operator(n, *, name="r", pool=None) -> Expr
        R_n (EA) = tensor_operator(name, [VIRT] * n, [OCC] * (n-1)):
        R_1 = sum_a r^{a} a+_a, R_2 = 1/2 sum r^{ab}_{i} a+_a a+_b a_i, ...
        Both: ValueError unless n is an int >= 1.

  alqemi/pipeline/project.py
    projection(bra, x, ket=0): bra and ket may also be a state operator, i.e. an Expr
      of one term with coefficient 1, no scalars, no sums and one operator string
      (excitation, ionization, attachment, or one written by hand). The bra uses
      its adjoint: <mu| = <HF| tau^dagger. An int keeps its Step 17 meaning, so
      projection(excitation(2), A) == projection(2, A) and
      projection(excitation(1), A, excitation(1, ket=True)) == projection(1, A, 1).
      ValueError: any other Expr (sums, tensors, coefficient != 1, several terms or
      strings); bra and ket sharing a free index name; a free index of x with a name
      the bra or ket uses; anything that is neither an int nor an Expr (as in
      Step 17).
      A projection between different electron numbers is 0 (no terms), by the
      occupation pruning of Step 10, e.g. projection(ionization(1), H).

  EOM use (spin-orbital): with R = ionization_operator(1) + ionization_operator(2),
    sigma_mu = <mu| [H_bar, R] |HF> = projection(ionization(m), comm(H_bar, R)).
    With H in place of H_bar, sigma_i = -f_ji r_j + f_ja r^a_ij - 1/2 <jk||ia> r^a_jk
    (the Stanton-Gauss IP singles with H_bar -> H).

  Code generation: unchanged. An amplitude with unequal ranks is named
    "{name}{n_upper}_{n_lower}" (Step 11), so r_i is r0_1, r^a_ij is r1_2.
  spin_integrate: still ValueError for unequal ranks (UHF is Step 18b).

  Reference: F. Pawlowski, "IP-CCSD Commutators Obtained from Mathematica" (spin-
    orbital), Tables 1 and 2: all 15 nonzero rows, each a nested commutator of Phi
    with T1, T2 and R1, R2, projected on <_i| or <^b_ij|. The printed expressions
    include the row's prefactor (1/2, 1/6).

  Public API: ionization, attachment, ionization_operator, attachment_operator join
  ``alqemi.__all__``.
"""
import itertools
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

import alqemi
from alqemi.builders import (
    attachment,
    attachment_operator,
    cluster,
    excitation,
    hamiltonian,
    ionization,
    ionization_operator,
    one_electron_operator,
    tensor_operator,
)
from alqemi.codegen.einsum import einsum_code
from alqemi.core.expr import Expr, Term, as_expr, comm
from alqemi.core.indices import Index, Space
from alqemi.core.operators import OpString, ann, cre
from alqemi.core.tensor import Swap, Tensor
from alqemi.pipeline.bch import bch
from alqemi.pipeline.project import projection
from alqemi.pipeline.spin import spin_integrate
from alqemi.tests.evaluate import TensorValues, evaluate, mismatch
from alqemi.tests.oracle import FockSpace, commutator
from alqemi.tests.test_step16_one_electron import call, occupied_first

O, V = Space.OCC, Space.VIRT
SYM, NONE = Swap.SYMMETRIC, Swap.NONE
a, b, c = (Index(n, V) for n in "abc")
d, e = (Index(n, V) for n in "de")
i, j, k = (Index(n, O) for n in "ijk")
l, m, n_ = (Index(n, O) for n in "lmn")


def string_of(state):
    (term,) = as_expr(state).terms
    (s,) = term.factors
    return s


def names(expr):
    return sorted(ix.name for ix in as_expr(expr).free_indices)


# =========================================================================
# 1. States
class TestStates:
    @pytest.mark.parametrize(
        "make,n,ket,ops",
        [
            (ionization, 1, False, [ann(i)]),
            (ionization, 2, False, [cre(a), ann(j), ann(i)]),
            (ionization, 3, False, [cre(a), cre(b), ann(k), ann(j), ann(i)]),
            (ionization, 2, True, [cre(d), ann(m), ann(l)]),
            (attachment, 1, False, [cre(a)]),
            (attachment, 2, False, [cre(a), cre(b), ann(i)]),
            (attachment, 3, False, [cre(a), cre(b), cre(c), ann(j), ann(i)]),
            (attachment, 2, True, [cre(d), cre(e), ann(l)]),
        ],
    )
    def test_strings(self, make, n, ket, ops):
        (term,) = make(n, ket=ket).terms
        assert term.coeff == 1 and term.scalars == () and term.summed == frozenset()
        assert term.factors == (OpString(tuple(ops)),)

    @pytest.mark.parametrize("make", [ionization, attachment])
    @pytest.mark.parametrize("n", [0, 4, -1, 1.0, True, None])
    def test_bad_rank(self, make, n):
        with pytest.raises(ValueError):
            make(n)

    @pytest.mark.parametrize("make", [ionization, attachment])
    def test_default_is_bra_names(self, make):
        assert make(2, ket=False) == make(2)


# =========================================================================
# 2. Amplitude operators
class TestAmplitudeOperators:
    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_ionization_operator(self, n):
        assert ionization_operator(n) == tensor_operator("r", [V] * (n - 1), [O] * n)

    @pytest.mark.parametrize("n", [1, 2, 3])
    def test_attachment_operator(self, n):
        assert attachment_operator(n) == tensor_operator("r", [V] * n, [O] * (n - 1))

    def test_coefficients(self):
        assert [ionization_operator(n).terms[0].coeff for n in (1, 2, 3)] == [1, Fraction(1, 2), Fraction(1, 12)]
        assert [attachment_operator(n).terms[0].coeff for n in (1, 2, 3)] == [1, Fraction(1, 2), Fraction(1, 12)]

    def test_name(self):
        (term,) = ionization_operator(2, name="s").terms
        assert term.scalars[0].name == "s"

    @pytest.mark.parametrize("make", [ionization_operator, attachment_operator])
    @pytest.mark.parametrize("n", [0, -1, 1.5, None])
    def test_bad_rank(self, make, n):
        with pytest.raises(ValueError):
            make(n)

    def test_public_api(self):
        for name in ["ionization", "attachment", "ionization_operator", "attachment_operator"]:
            assert name in alqemi.__all__
            assert getattr(alqemi, name) is globals()[name]


# =========================================================================
# 3. projection with state operators
class TestProjectionStates:
    def test_int_and_state_agree(self):
        h = hamiltonian()
        assert projection(excitation(2), h) == projection(2, h)
        assert projection(0, h, excitation(1)) == projection(0, h, 1)
        assert projection(excitation(1), h, excitation(1, ket=True)) == projection(1, h, 1)

    def test_free_indices(self):
        out = projection(ionization(2), hamiltonian(), ionization(1, ket=True))
        assert names(out) == sorted("aijl")

    def test_other_electron_number_is_zero(self):
        h = hamiltonian()
        assert len(projection(ionization(1), h)) == 0
        assert len(projection(0, h, attachment(1))) == 0
        assert len(projection(ionization(1), h, attachment(1, ket=True))) == 0

    @pytest.mark.parametrize(
        "bad",
        [
            Expr((Term(2, (), (OpString((ann(i),)),)),)),  # coefficient
            Expr((Term(1, (Tensor("u", (a,), ()),), (OpString((cre(a),)),)),)),  # scalar
            Expr((Term(1, (), (OpString((ann(i),)),)), Term(1, (), (OpString((ann(j),)),)))),  # two terms
            ionization_operator(1),  # summed
            Expr(),  # empty
        ],
    )
    def test_bad_state(self, bad):
        with pytest.raises(ValueError):
            projection(bad, hamiltonian())
        with pytest.raises(ValueError):
            projection(0, hamiltonian(), bad)

    @pytest.mark.parametrize("bad", ["1", 1.0, OpString((ann(i),)), None, True])
    def test_bad_type(self, bad):
        with pytest.raises(ValueError):
            projection(bad, hamiltonian())
        with pytest.raises(ValueError):
            projection(0, hamiltonian(), bad)

    def test_bra_ket_name_clash(self):
        with pytest.raises(ValueError):
            projection(ionization(1), hamiltonian(), ionization(1))

    def test_free_index_of_x_clash(self):
        u = Expr((Term(scalars=(Tensor("u", (), (l,)),)),))
        with pytest.raises(ValueError):
            projection(ionization(1), u, ionization(1, ket=True))


# =========================================================================
# 4. Oracle
@pytest.fixture(scope="module")
def fock():
    return FockSpace(n_occ=2, n_virt=2)


@pytest.fixture(scope="module")
def values(fock):
    return TensorValues(fock, seed=18)


def hf_state(fock):
    s = np.zeros(fock.dim)
    s[0] = 1.0
    for mode in range(fock.n_occ):
        s = fock._cre[mode] @ s
    return s


def check(fock, values, bra, ket, result, mat):
    """result == <HF| bra^dagger mat ket |HF> (bra, ket: state Exprs or None)."""
    assert all(t.factors == () for t in result)
    s = hf_state(fock)
    bs = string_of(bra) if bra is not None else None
    ks = string_of(ket) if ket is not None else None
    extra = sorted((bs.indices if bs else ()) + (ks.indices if ks else ()), key=str)

    def direct(g):
        left = fock.string(bs, g).T if bs is not None else fock.identity  # real: dagger = T
        right = fock.string(ks, g) if ks is not None else fock.identity
        return float(s @ left @ mat @ right @ s) * fock.identity

    return mismatch(fock, result, direct, extra=extra, tensors=values) is None


IP_PAIRS = [(m, n) for m in (1, 2) for n in (1, 2)]


def hbar_matrix(fock, values, h, t, order):
    hm, tm = evaluate(fock, h, {}, values), evaluate(fock, t, {}, values)
    out, term = hm.copy(), hm.copy()
    for kk in range(1, order + 1):
        term = commutator(term, tm) / kk
        out = out + term
    return out


class TestOracle:
    @pytest.mark.parametrize("make", [ionization, attachment])
    @pytest.mark.parametrize("m,n", IP_PAIRS)
    def test_hamiltonian_blocks(self, fock, values, make, m, n):
        h = hamiltonian()
        bra, ket = make(m), make(n, ket=True)
        assert check(fock, values, bra, ket, projection(bra, h, ket), evaluate(fock, h, {}, values))

    @pytest.mark.parametrize("make", [ionization, attachment])
    @pytest.mark.parametrize("m,n", IP_PAIRS)
    def test_one_electron_blocks(self, fock, values, make, m, n):
        x = one_electron_operator()
        bra, ket = make(m), make(n, ket=True)
        assert check(fock, values, bra, ket, projection(bra, x, ket), evaluate(fock, x, {}, values))

    @pytest.mark.parametrize("state,amp", [(ionization, ionization_operator), (attachment, attachment_operator)])
    @pytest.mark.parametrize("n", [1, 2])
    def test_amplitude_is_recovered(self, fock, values, state, amp, n):
        """<mu| R |HF> is R's amplitude: <HF| a+_i R_1 |HF> = r_i."""
        r = amp(n)
        assert check(fock, values, state(n), None, projection(state(n), r), evaluate(fock, r, {}, values))

    @pytest.mark.parametrize("state,amp", [(ionization, ionization_operator), (attachment, attachment_operator)])
    @pytest.mark.parametrize("m", [1, 2])
    def test_sigma_with_hbar(self, fock, values, state, amp, m):
        """<mu_m| [H_bar, R1 + R2] |HF> with H_bar = bch(H, T2, order=2)."""
        h, t = hamiltonian(), cluster(2)
        r = amp(1) + amp(2)
        out = projection(state(m), comm(bch(h, t, order=2), r))
        mat = commutator(hbar_matrix(fock, values, h, t, 2), evaluate(fock, r, {}, values))
        assert check(fock, values, state(m), None, out, mat)


# =========================================================================
# 5. Physics: a complete IP (EA) space reproduces H's N - 1 (N + 1) spectrum
def _sector(fock, n_electrons):
    """Basis states (columns) of the Fock space with n_electrons electrons."""
    number = sum(fock._cre[p] @ fock._ann[p] for p in range(fock.n_modes))
    occ = np.rint(np.diag(number)).astype(int)
    return np.eye(fock.dim)[:, occ == n_electrons]


def _space(fock, state, n):
    """Index assignments giving each distinct determinant of state(n) once."""
    occ, virt = list(fock.modes(O)), list(fock.modes(V))
    (term,) = state(n).terms
    o_ix = [ix for ix in term.factors[0].indices if ix.space is O]
    v_ix = [ix for ix in term.factors[0].indices if ix.space is V]
    out = []
    for os_ in itertools.combinations(occ, len(o_ix)):
        for vs in itertools.combinations(virt, len(v_ix)):
            out.append(dict(zip(o_ix + v_ix, os_ + vs)))
    return out


def _ket_rename(g, n):
    """Map a bra-named assignment to the ket names d, e / l, m, n."""
    ren = {"a": "d", "b": "e", "i": "l", "j": "m", "k": "n"}
    return {Index(ren[ix.name], ix.space): v for ix, v in g.items()}


@pytest.mark.parametrize(
    "state,n_occ,n_virt,change",
    [(ionization, 2, 2, -1), (attachment, 1, 2, +1)],
)
def test_complete_space_spectrum(state, n_occ, n_virt, change):
    """IP: 2 electrons in 4 spin-orbitals; 1h + 2h1p spans all 1-electron states.
    EA: 1 electron in 3 spin-orbitals; 1p + 2p1h spans all 2-electron states."""
    fock = FockSpace(n_occ=n_occ, n_virt=n_virt)
    vals = TensorValues(fock, seed=181)
    h = hamiltonian(form="core")
    blocks = {(p, q): projection(state(p), h, state(q, ket=True)) for p in (1, 2) for q in (1, 2)}
    basis = [(p, g) for p in (1, 2) for g in _space(fock, state, p)]
    mat = np.zeros((len(basis), len(basis)))
    for r_, (p, gp) in enumerate(basis):
        for c_, (q, gq) in enumerate(basis):
            g = dict(gp)
            g.update(_ket_rename(gq, q))
            mat[r_, c_] = evaluate(fock, blocks[p, q], g, vals)[0, 0]
    sector = _sector(fock, n_occ + change)
    assert len(basis) == sector.shape[1]  # the space is complete
    hm = evaluate(fock, h, {}, vals)
    want = np.linalg.eigvalsh(sector.T @ hm @ sector)
    assert np.allclose(np.sort(np.linalg.eigvals(mat).real), want)


# =========================================================================
# 6. Code generation and spin integration
NO, NVI = 3, 2
SO = {"O": slice(0, NO), "V": slice(NO, NO + NVI)}


def test_ip_singles_sigma_textbook():
    """sigma_i = -f_ji r_j + f_ja r^a_ij - 1/2 <jk||ia> r^a_jk (Stanton-Gauss, H_bar -> H)."""
    r = ionization_operator(1) + ionization_operator(2)
    src = einsum_code(projection(ionization(1), comm(hamiltonian(), r)), "sigma1")
    vals = TensorValues(SimpleNamespace(n_modes=NO + NVI), seed=182)
    f, v = vals.array("f", 1, 1, SYM), vals.array("v", 2, 2, SYM)
    moeris = SimpleNamespace(
        f_OO=f[SO["O"], SO["O"]], f_OV=f[SO["O"], SO["V"]],
        g_OOOV=v[SO["O"], SO["O"], SO["O"], SO["V"]],
    )
    r1 = vals.array("r", 0, 1, NONE)[SO["O"]]
    r2 = vals.array("r", 1, 2, NONE)[SO["V"], SO["O"], SO["O"]].transpose(1, 2, 0)  # [j,k,a]
    got = call(src, {"moeris": moeris, "r0_1": r1, "r1_2": r2})
    want = -np.einsum("ji,j->i", moeris.f_OO, r1)
    want += np.einsum("ja,ija->i", moeris.f_OV, r2)
    want -= 0.5 * np.einsum("jkia,jka->i", moeris.g_OOOV, r2)
    assert np.allclose(got, want)


def test_spin_integration_is_step_18b():
    out = projection(ionization(1), comm(hamiltonian(), ionization_operator(1)))
    with pytest.raises(ValueError):
        spin_integrate(out)


# =========================================================================
# 7. Pawlowski IP-CCSD Tables 1 (singles) and 2 (doubles), spin-orbital
#    Each row: prefactor * <mu| nested commutator of Phi, T and R |HF>. The printed
#    expressions include the prefactor (1/2, 1/6). Bra <_i| and <^b_ij| = <HF|
#    (a+_b a_j a_i)^dagger; R1 = r_i, R2 = r^b_ij; <pq||rs>; P_ij swaps i and j.
NOT, NVT = 3, 2
OT, VT = slice(0, NOT), slice(NOT, NOT + NVT)


@pytest.fixture(scope="module")
def ip_arrays():
    vals = TensorValues(SimpleNamespace(n_modes=NOT + NVT), seed=183)
    v4 = vals.array("v", 2, 2, SYM)

    def g(s):
        return v4[tuple(OT if ch in "ijkl" else VT for ch in s)]

    moeris = SimpleNamespace(
        **{f"g_{blk}": g("".join("i" if ch == "O" else "a" for ch in blk))
           for blk in "OOOO OOOV OOVV OVOV OVVV VVVV".split()}
    )
    return SimpleNamespace(
        g=g,
        T1=vals.array("t", 1, 1, NONE)[VT, OT].T.copy(),  # [i,a]
        T2=vals.array("t", 2, 2, NONE)[VT, VT, OT, OT].transpose(2, 3, 0, 1).copy(),  # [i,j,a,b]
        R1=vals.array("r", 0, 1, NONE)[OT].copy(),  # [i]
        R2=vals.array("r", 1, 2, NONE)[VT, OT, OT].transpose(1, 2, 0).copy(),  # [i,j,b]
        moeris=moeris,
    )


def _pij(x):
    return x - x.swapaxes(0, 1)


def _nest(*ops):
    out = ops[0]
    for op in ops[1:]:
        out = comm(out, op)
    return out


ein = np.einsum
# (rank of the bra, prefactor, operators after Phi, reference(A) -> array)
IP_TABLES = {
    "1: [Phi,R2]": (1, 1, "R2", lambda A: 0.5 * ein("jkbi,jkb->i", A.g("jkbi"), A.R2)),
    "1: [[Phi,T1],R1]": (1, 1, "T1 R1", lambda A: -ein("jkbi,k,jb->i", A.g("jkbi"), A.R1, A.T1)),
    "1: [[Phi,T2],R1]": (1, 1, "T2 R1", lambda A: -0.5 * ein("jkbc,j,ikbc->i", A.g("jkbc"), A.R1, A.T2)),
    "1: [[Phi,T1],R2]": (1, 1, "T1 R2", lambda A: ein("jkbc,jb,ikc->i", A.g("jkbc"), A.T1, A.R2)
                         - 0.5 * ein("jkbc,ib,jkc->i", A.g("jkbc"), A.T1, A.R2)),
    "1: 1/2 [[[Phi,T1],T1],R1]": (1, Fraction(1, 2), "T1 T1 R1",
                                  lambda A: -ein("jkbc,k,jb,ic->i", A.g("jkbc"), A.R1, A.T1, A.T1)),
    "2: [Phi,R1]": (2, 1, "R1", lambda A: ein("bkij,k->ijb", A.g("bkij"), A.R1)),
    "2: [Phi,R2]": (2, 1, "R2", lambda A: 0.5 * ein("klij,klb->ijb", A.g("klij"), A.R2)
                    + _pij(ein("bkci,jkc->ijb", A.g("bkci"), A.R2))),
    "2: [[Phi,T1],R1]": (2, 1, "T1 R1", lambda A: ein("klij,k,lb->ijb", A.g("klij"), A.R1, A.T1)
                         - _pij(ein("bkci,k,jc->ijb", A.g("bkci"), A.R1, A.T1))),
    "2: [[Phi,T2],R1]": (2, 1, "T2 R1", lambda A: 0.5 * ein("bkcd,k,ijcd->ijb", A.g("bkcd"), A.R1, A.T2)
                         - _pij(ein("klcj,k,ilbc->ijb", A.g("klcj"), A.R1, A.T2))),
    "2: [[Phi,T1],R2]": (2, 1, "T1 R2", lambda A: _pij(ein("bkcd,id,jkc->ijb", A.g("bkcd"), A.T1, A.R2))
                         + ein("bkcd,kd,ijc->ijb", A.g("bkcd"), A.T1, A.R2)
                         + _pij(ein("klcj,kb,ilc->ijb", A.g("klcj"), A.T1, A.R2)
                                + ein("klcj,lc,ikb->ijb", A.g("klcj"), A.T1, A.R2)
                                + 0.5 * ein("klcj,ic,klb->ijb", A.g("klcj"), A.T1, A.R2))),
    "2: [[Phi,T2],R2]": (2, 1, "T2 R2", lambda A: _pij(ein("klcd,ikc,jlbd->ijb", A.g("klcd"), A.R2, A.T2))
                         + 0.5 * (ein("klcd,klbc,ijd->ijb", A.g("klcd"), A.T2, A.R2)
                                  - ein("klcd,klc,ijbd->ijb", A.g("klcd"), A.R2, A.T2))
                         + 0.5 * _pij(ein("klcd,jkb,ilcd->ijb", A.g("klcd"), A.R2, A.T2))
                         + 0.25 * ein("klcd,klb,ijcd->ijb", A.g("klcd"), A.R2, A.T2)),
    "2: 1/2 [[[Phi,T1],T1],R1]": (2, Fraction(1, 2), "T1 T1 R1",
                                  lambda A: _pij(ein("klcj,k,lb,ic->ijb", A.g("klcj"), A.R1, A.T1, A.T1))
                                  + ein("bkcd,k,ic,jd->ijb", A.g("bkcd"), A.R1, A.T1, A.T1)),
    "2: 1/2 [[[Phi,T1],T1],R2]": (2, Fraction(1, 2), "T1 T1 R2",
                                  lambda A: _pij(ein("klcd,ic,ld,jkb->ijb", A.g("klcd"), A.T1, A.T1, A.R2))
                                  + _pij(ein("klcd,kb,jd,ilc->ijb", A.g("klcd"), A.T1, A.T1, A.R2))
                                  - ein("klcd,kb,ld,ijc->ijb", A.g("klcd"), A.T1, A.T1, A.R2)
                                  + 0.5 * ein("klcd,ic,jd,klb->ijb", A.g("klcd"), A.T1, A.T1, A.R2)),
    "2: [[[Phi,T1],T2],R1]": (2, 1, "T1 T2 R1",
                              lambda A: -_pij(ein("klcd,k,jd,ilbc->ijb", A.g("klcd"), A.R1, A.T1, A.T2))
                              + ein("klcd,k,ld,ijbc->ijb", A.g("klcd"), A.R1, A.T1, A.T2)
                              + 0.5 * ein("klcd,k,lb,ijcd->ijb", A.g("klcd"), A.R1, A.T1, A.T2)),
    "2: 1/6 [[[[Phi,T1],T1],T1],R1]": (2, Fraction(1, 6), "T1 T1 T1 R1",
                                       lambda A: ein("klcd,k,lb,ic,jd->ijb", A.g("klcd"), A.R1, A.T1, A.T1, A.T1)),
}


@pytest.mark.parametrize("row", list(IP_TABLES))
def test_pawlowski_ip_ccsd_tables(row, ip_arrays):
    from alqemi.builders import fluctuation_potential

    rank, factor, ops, reference = IP_TABLES[row]
    make = {"T1": lambda: cluster(1), "T2": lambda: cluster(2),
            "R1": lambda: ionization_operator(1), "R2": lambda: ionization_operator(2)}
    x = _nest(fluctuation_potential(), *(make[o]() for o in ops.split()))
    out = projection(ionization(rank), x)
    src = einsum_code(out, "row")
    A = ip_arrays
    got = float(factor) * np.asarray(call(src, {"moeris": A.moeris, "t1": A.T1, "t2": A.T2, "r0_1": A.R1, "r1_2": A.R2}))
    assert np.allclose(got, reference(A))
