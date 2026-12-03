"""Step 18b tests: UHF spin blocks for ionization (IP) and attachment (EA).

These tests DEFINE Step 18b. Values are checked on the UHF-like model of Step 12
(3 alpha + 2 beta occupied, 2 alpha + 3 beta virtual: unequal, so a wrong spin block
cannot go unnoticed). Every block must equal the spin-orbital value (Step 18, checked
against the oracle) at the corresponding spin-orbital modes; the IP blocks are also
checked against F. Pawlowski, "IP-UHF-CCSD Equations" (alpha ionization, Tables 1-3).
EA has no reference tables: it is checked by the spin-orbital equality alone.

Conventions (user, 2026-12-03; as in the user's ip_uhf_com_functions.py): block
letters follow the written (Dirac) index order, occupied before virtual; the case
(spin) is applied afterwards. The index that carries the removed (IP) or added (EA)
electron is the first occupied (IP) or first virtual (EA) free index.

  alqemi/pipeline/spin.py
    spin_integrate(expr)
      Free indices: n_occ == n_virt: Step 12, unchanged. n_occ == n_virt + 1 (IP)
      or n_virt == n_occ + 1 (EA): the first occupied (IP) or first virtual (EA)
      free index by name is the LEAD; it gets spin sigma = ALPHA, then BETA (outer
      loop); the other free indices follow Step 12's rule (first k occupied and
      first k virtual ALPHA, k = n, ..., 0). The key spells the free indices in
      order, occupied by name then virtual by name:
        IP 1: "O", "o"            IP 2: "OOV", "Oov", "oOV", "oov"
        EA 1: "V", "v"            EA 2: "OVV", "oVv", "OvV", "ovv"
      Tensors: equal ranks must conserve spin (Step 12). A tensor whose ranks differ
      by one (R of IP/EA, or its left-hand partner) carries one electron's spin: its
      larger group's spins minus its smaller group's spins must be exactly {sigma}.
      Exact, by spin conservation of every other tensor.
      ValueError: free counts differing by more than one; a tensor whose ranks
      differ by more than one; an unequal-rank tensor when the free counts are equal
      (there is no sigma); and the Step 12 errors.

  alqemi/codegen/einsum.py
    Amplitude names of a SPIN tensor whose ranks differ by one: rank max(n_upper,
      n_lower), "{name}{rank}_{block}": r1_O, r2_OOV, r2_Oov, r2_oOV, r2_oov, r1_V,
      r2_OVV, r2_oVv, r2_OvV, r2_ovv. Spin-orbital names stay Step 11's
      "{name}{n_upper}_{n_lower}" (r0_1, r1_2): renaming them would change the
      Step 11 and Step 18 tests, which is the user's call (open question).
    Axes of such a spin amplitude: occupied first; in its larger group the index
      carrying the net spin sigma comes first, the rest alpha first (with the
      permutation's sign). So r^{B}_{iJ} (sigma = beta) is r2_oOV[i,J,B] and
      r^{b}_{Ij} is r2_Oov[I,j,b], as in the user's code.
    Output axes of an IP/EA block: in the block key's order (lead first): an "oOV"
      residual is r[i,J,A].
    Equal-rank tensors and spin-orbital input: unchanged.

  No new public names.
"""
import inspect
import itertools
import math
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest

from alqemi.builders import (
    attachment,
    attachment_operator,
    cluster,
    fluctuation_potential,
    hamiltonian,
    ionization,
    ionization_operator,
)
from alqemi.codegen.einsum import einsum_code
from alqemi.core.expr import Expr, Term, comm
from alqemi.core.indices import Index, Space, Spin
from alqemi.core.tensor import Swap, Tensor
from alqemi.pipeline.project import projection
from alqemi.pipeline.spin import spin_integrate

O, V = Space.OCC, Space.VIRT
SYM, NONE = Swap.SYMMETRIC, Swap.NONE
AL, BE = Spin.ALPHA, Spin.BETA

# ---- the UHF-like model ---------------------------------------------------------------
NOA, NOB, NVA, NVB = 3, 2, 2, 3
SPIN = [AL] * NOA + [BE] * NOB + [AL] * NVA + [BE] * NVB
NOCC, N = NOA + NOB, len(SPIN)
SL = {"O": slice(0, NOA), "o": slice(NOA, NOCC), "V": slice(NOCC, NOCC + NVA), "v": slice(NOCC + NVA, N)}
SO = {"O": slice(0, NOCC), "V": slice(NOCC, N)}
ERI_BLOCKS = (
    "OOOO OOOV OOVV OVOV OVVV VVVV oooo ooov oovv ovov ovvv vvvv "
    "OoOo OoOv oOoV OoVv OvOv oVoV OvVv oVvV VvVv"
).split()


def _antisym(arr, axes):
    out = np.zeros_like(arr)
    for perm in itertools.permutations(range(len(axes))):
        inv = sum(1 for x in range(len(perm)) for y in range(x) if perm[y] > perm[x])
        order = list(range(arr.ndim))
        for k, src in enumerate(perm):
            order[axes[k]] = axes[src]
        out = out + (-1.0) ** inv * arr.transpose(order)
    return out / math.factorial(len(axes))


def _mask(n_up, n_lo):
    """1 where the tensor conserves spin (equal ranks) or carries one electron's spin."""
    m = np.zeros((N,) * (n_up + n_lo))
    for idx in itertools.product(range(N), repeat=n_up + n_lo):
        up = Counter(SPIN[p] for p in idx[:n_up])
        lo = Counter(SPIN[p] for p in idx[n_up:])
        if n_up == n_lo:
            ok = up == lo
        else:
            big, small = (up, lo) if n_up > n_lo else (lo, up)
            ok = sum((big - small).values()) == 1 and not (small - big)
        m[idx] = float(ok)
    return m


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(1818)
    same = np.array([[float(SPIN[p] is SPIN[q]) for q in range(N)] for p in range(N)])
    g = rng.normal(size=(N,) * 4)
    g = g + g.transpose(1, 0, 2, 3)
    g = g + g.transpose(0, 1, 3, 2)
    g = g + g.transpose(2, 3, 0, 1)
    plain = (g * same[:, :, None, None] * same[None, None, :, :]).transpose(0, 2, 1, 3)
    v4 = plain - plain.transpose(0, 1, 3, 2)
    f = rng.normal(size=(N, N))
    f = (f + f.T) * same
    full = {"v": v4, "f": f}
    for name, n_up, n_lo in [("t", 1, 1), ("t", 2, 2), ("r", 0, 1), ("r", 1, 2), ("r", 1, 0), ("r", 2, 1)]:
        arr = rng.normal(size=(N,) * (n_up + n_lo))
        arr = _antisym(_antisym(arr, range(n_up)), range(n_up, n_up + n_lo))
        full[(name, n_up, n_lo)] = arr * _mask(n_up, n_lo)
    return full


def _sub(full, upper, lower, sl):
    """Block of a (upper..., lower...) array, axes occupied (lower) first."""
    sub = full[tuple(sl[ch] for ch in upper + lower)]
    nu, nl = len(upper), len(lower)
    return sub.transpose(list(range(nu, nu + nl)) + list(range(nu))).copy()


@pytest.fixture(scope="module")
def uhf_arrays(model):
    v4, f = model["v"], model["f"]
    out = {"moeris": SimpleNamespace(
        **{"g_" + b: v4[tuple(SL[c] for c in b)].copy() for b in ERI_BLOCKS},
        **{"f_" + b: f[SL[b[0]], SL[b[1]]].copy() for b in "OO oo OV ov VV vv".split()},
    )}
    for b in ["OV", "ov"]:
        out["t1_" + b] = _sub(model["t", 1, 1], b[1], b[0], SL)
    for b in ["OOVV", "OoVv", "oovv"]:
        out["t2_" + b] = _sub(model["t", 2, 2], b[2:], b[:2], SL)
    for b in ["O", "o"]:
        out["r1_" + b] = _sub(model["r", 0, 1], "", b, SL)
    for b in ["OOV", "Oov", "oOV", "oov"]:
        out["r2_" + b] = _sub(model["r", 1, 2], b[2], b[:2], SL)
    for b in ["V", "v"]:
        out["r1_" + b] = _sub(model["r", 1, 0], b, "", SL)
    for b in ["OVV", "oVv", "OvV", "ovv"]:
        out["r2_" + b] = _sub(model["r", 2, 1], b[1:], b[0], SL)
    return out


@pytest.fixture(scope="module")
def so_arrays(model):
    v4, f = model["v"], model["f"]
    out = {"moeris": SimpleNamespace(
        **{"g_" + b: v4[tuple(SO[c] for c in b)].copy() for b in "OOOO OOOV OOVV OVOV OVVV VVVV".split()},
        **{"f_" + b: f[SO[b[0]], SO[b[1]]].copy() for b in ["OO", "OV", "VV"]},
    )}
    out["t1"] = _sub(model["t", 1, 1], "V", "O", SO)
    out["t2"] = _sub(model["t", 2, 2], "VV", "OO", SO)
    return out


def call(src, arrays):
    namespace = {}
    exec(compile(src, "<generated>", "exec"), namespace)
    (fn,) = [v for v in namespace.values() if inspect.isfunction(v)]
    return np.asarray(fn(**{p: arrays[p] for p in inspect.signature(fn).parameters}))


def signature(src):
    (line,) = [ln for ln in src.splitlines() if ln.startswith("def ")]
    return line


# =========================================================================
# 1. Block keys
H = hamiltonian
R_IP = lambda: ionization_operator(1) + ionization_operator(2)  # noqa: E731
R_EA = lambda: attachment_operator(1) + attachment_operator(2)  # noqa: E731


class TestKeys:
    @pytest.mark.parametrize("rank,keys", [(1, ["O", "o"]), (2, ["OOV", "Oov", "oOV", "oov"])])
    def test_ip(self, rank, keys):
        assert list(spin_integrate(projection(ionization(rank), comm(H(), R_IP())))) == keys

    @pytest.mark.parametrize("rank,keys", [(1, ["V", "v"]), (2, ["OVV", "oVv", "OvV", "ovv"])])
    def test_ea(self, rank, keys):
        assert list(spin_integrate(projection(attachment(rank), comm(H(), R_EA())))) == keys

    def test_excitations_unchanged(self):
        assert list(spin_integrate(projection(1, H()))) == ["OV", "ov"]
        assert list(spin_integrate(projection(2, H()))) == ["OOVV", "OoVv", "oovv"]

    def test_free_names(self):
        blocks = spin_integrate(projection(ionization(2), comm(H(), R_IP())))
        names = sorted(ix.name for ix in blocks["oOV"].free_indices)
        assert names == ["A", "J", "i"]


class TestErrors:
    def test_free_counts_differ_by_two(self):
        i, j = Index("i", O), Index("j", O)
        x = Expr((Term(scalars=(Tensor("u", (), (i, j)),)),))
        with pytest.raises(ValueError):
            spin_integrate(x)

    def test_ranks_differ_by_two(self):
        i, j, a = Index("i", O), Index("j", O), Index("a", V)
        k = Index("k", O)
        x = Expr((Term(scalars=(Tensor("u", (), (i, j, k)), Tensor("w", (a,), ())), summed=frozenset({j, k})),))
        with pytest.raises(ValueError):
            spin_integrate(x)

    def test_unequal_tensor_without_sigma(self):
        i, a = Index("i", O), Index("a", V)
        x = Expr((Term(scalars=(Tensor("r", (), (i,)), Tensor("s", (a,), ()))),))
        with pytest.raises(ValueError):
            spin_integrate(x)


# =========================================================================
# 2. Code generation: names and axes
class TestCodegen:
    def test_spin_orbital_names(self):
        src = einsum_code(projection(ionization(2), comm(H(), R_IP())), "s2")
        assert signature(src) == "def s2(moeris, r0_1, r1_2):"  # Step 11, unchanged

    def test_ip_names_and_output(self):
        blocks = spin_integrate(projection(ionization(2), comm(H(), R_IP())))
        src = einsum_code(blocks["oOV"], "s")
        assert signature(src) == "def s(moeris, r1_o, r2_oOV, r2_oov):"
        assert all(ln.split('"')[1].endswith("->iJA") for ln in src.splitlines() if "einsum(" in ln)

    def test_ip_mixed_alpha(self):
        blocks = spin_integrate(projection(ionization(2), comm(H(), R_IP())))
        src = einsum_code(blocks["Oov"], "s")
        assert signature(src) == "def s(moeris, r1_O, r2_OOV, r2_Oov):"
        assert all(ln.split('"')[1].endswith("->Ija") for ln in src.splitlines() if "einsum(" in ln)

    def test_ea_names(self):
        blocks = spin_integrate(projection(attachment(2), comm(H(), R_EA())))
        assert signature(einsum_code(blocks["OvV"], "s")) == "def s(moeris, r1_v, r2_OvV, r2_ovv):"
        assert signature(einsum_code(blocks["oVv"], "s")) == "def s(moeris, r1_V, r2_OVV, r2_oVv):"


# =========================================================================
# 3. Exactness: every block equals the spin-orbital value at its spins
CASES = {
    "[H,R]": lambda R: comm(H(), R),
    "[[H,T1],R]": lambda R: comm(comm(H(), cluster(1)), R),
    "[[H,T2],R]": lambda R: comm(comm(H(), cluster(2)), R),
}


def _so_names(model, kind):
    """Spin-orbital r1, r2 arrays (all modes) for IP or EA."""
    if kind == "ip":
        return {"r0_1": _sub(model["r", 0, 1], "", "O", SO), "r1_2": _sub(model["r", 1, 2], "V", "OO", SO)}
    return {"r1_0": _sub(model["r", 1, 0], "V", "", SO), "r2_1": _sub(model["r", 2, 1], "VV", "O", SO)}


def _modes(key):
    """Spin-orbital positions of each block letter inside the SO (occupied-first) axes."""
    out = []
    for ch in key:
        sl = SL[ch]
        base = 0 if ch in "Oo" else NOCC
        out.append(slice(sl.start - base, sl.stop - base))
    return tuple(out)


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("kind,state,R", [("ip", ionization, R_IP), ("ea", attachment, R_EA)])
@pytest.mark.parametrize("rank", [1, 2])
def test_blocks_equal_spin_orbital(model, uhf_arrays, so_arrays, case, kind, state, R, rank):
    expr = projection(state(rank), CASES[case](R()))
    so = dict(so_arrays)
    so.update(_so_names(model, kind))
    full = call(einsum_code(expr, "so"), so)  # axes occupied first, by name
    for key, block in spin_integrate(expr).items():
        got = call(einsum_code(block, "b"), uhf_arrays) if len(block) else 0.0
        assert np.allclose(got, full[_modes(key)]), (case, kind, rank, key)


# =========================================================================
# 4. Pawlowski IP-UHF-CCSD Tables 1-3 (alpha ionization), written as printed.
#    Upper case: alpha, lower case: beta. <pq||rs>; R1 = R_I, R2 = R^B_IJ / R^b_Ij.
#    Printed expressions include the row's prefactor (1/2).
@pytest.fixture(scope="module")
def printed(model):
    """Slices of the full spin-orbital arrays by letters: occupied i-n, virtual a-h."""
    def sl(ch):
        alpha = ch.isupper()
        if ch.lower() in "ijklmn":
            return SL["O" if alpha else "o"]
        return SL["V" if alpha else "v"]

    def G(s):
        return model["v"][tuple(sl(c) for c in s)]

    def t1(occ, virt):  # t_occ^virt -> [occ, virt]
        return model["t", 1, 1][sl(virt), sl(occ)].T

    def t2(o1, o2, v1, v2):  # t_{o1 o2}^{v1 v2} -> [o1, o2, v1, v2]
        return model["t", 2, 2][sl(v1), sl(v2), sl(o1), sl(o2)].transpose(2, 3, 0, 1)

    def r1(occ):
        return model["r", 0, 1][sl(occ)]

    def r2(o1, o2, v):  # R^v_{o1 o2} -> [o1, o2, v]
        return model["r", 1, 2][sl(v), sl(o1), sl(o2)].transpose(1, 2, 0)

    return SimpleNamespace(G=G, t1=t1, t2=t2, r1=r1, r2=r2)


e = np.einsum


def _pij(x):
    return x - x.swapaxes(0, 1)


TABLES = {
    # Table 1: <_I|, output [I]
    ("O", "R2"): lambda P: -0.5 * e("JKIB,JKB->I", P.G("JKIB"), P.r2("J", "K", "B"))
    - e("JkIb,Jkb->I", P.G("JkIb"), P.r2("J", "k", "b")),
    ("O", "T1 R1"): lambda P: -e("JKIB,J,KB->I", P.G("JKIB"), P.r1("J"), P.t1("K", "B"))
    - e("JkIb,J,kb->I", P.G("JkIb"), P.r1("J"), P.t1("k", "b")),
    ("O", "T2 R1"): lambda P: -0.5 * e("JKBC,K,IJCB->I", P.G("JKBC"), P.r1("K"), P.t2("I", "J", "C", "B"))
    - e("KjCb,K,IjCb->I", P.G("KjCb"), P.r1("K"), P.t2("I", "j", "C", "b")),
    ("O", "T1 R2"): lambda P: e("JKBC,JB,IKC->I", P.G("JKBC"), P.t1("J", "B"), P.r2("I", "K", "C"))
    + e("KjCb,KC,Ijb->I", P.G("KjCb"), P.t1("K", "C"), P.r2("I", "j", "b"))
    + e("KjCb,jb,IKC->I", P.G("KjCb"), P.t1("j", "b"), P.r2("I", "K", "C"))
    + e("jkbc,jb,Ikc->I", P.G("jkbc"), P.t1("j", "b"), P.r2("I", "k", "c"))
    - 0.5 * e("JKBC,IC,KJB->I", P.G("JKBC"), P.t1("I", "C"), P.r2("K", "J", "B"))
    - e("KjCb,IC,Kjb->I", P.G("KjCb"), P.t1("I", "C"), P.r2("K", "j", "b")),
    ("O", "1/2 T1 T1 R1"): lambda P: -e("JKBC,K,JB,IC->I", P.G("JKBC"), P.r1("K"), P.t1("J", "B"), P.t1("I", "C"))
    - e("KjCb,K,jb,IC->I", P.G("KjCb"), P.r1("K"), P.t1("j", "b"), P.t1("I", "C")),
    # Table 2 (same spin): <^B_IJ|, output [I,J,B]
    ("OOV", "R1"): lambda P: -e("IJKB,K->IJB", P.G("IJKB"), P.r1("K")),
    ("OOV", "R2"): lambda P: 0.5 * e("IJKL,KLB->IJB", P.G("IJKL"), P.r2("K", "L", "B"))
    + _pij(e("KBIC,JKC->IJB", P.G("KBIC"), P.r2("J", "K", "C"))
           - e("IkBc,Jkc->IJB", P.G("IkBc"), P.r2("J", "k", "c"))),
    ("OOV", "T1 R1"): lambda P: e("IJKL,K,LB->IJB", P.G("IJKL"), P.r1("K"), P.t1("L", "B"))
    - _pij(e("KBIC,K,JC->IJB", P.G("KBIC"), P.r1("K"), P.t1("J", "C"))),
    # Table 3 (mixed spin): <^b_Ij|, output [I,j,b]
    ("Oov", "R1"): lambda P: -e("IjKb,K->Ijb", P.G("IjKb"), P.r1("K")),
    ("Oov", "R2"): lambda P: e("IjKl,Klb->Ijb", P.G("IjKl"), P.r2("K", "l", "b"))
    + e("KjCb,IKC->Ijb", P.G("KjCb"), P.r2("I", "K", "C"))
    - e("kbjc,Ikc->Ijb", P.G("kbjc"), P.r2("I", "k", "c"))
    - e("KbIc,Kjc->Ijb", P.G("KbIc"), P.r2("K", "j", "c")),
    ("Oov", "T1 R1"): lambda P: e("IjKl,K,lb->Ijb", P.G("IjKl"), P.r1("K"), P.t1("l", "b"))
    - e("KjCb,K,IC->Ijb", P.G("KjCb"), P.r1("K"), P.t1("I", "C"))
    - e("KbIc,K,jc->Ijb", P.G("KbIc"), P.r1("K"), P.t1("j", "c")),
    ("Oov", "T2 R1"): lambda P: -e("KbCd,K,IjCd->Ijb", P.G("KbCd"), P.r1("K"), P.t2("I", "j", "C", "d"))
    + e("lKjC,K,IlCb->Ijb", P.G("lKjC"), P.r1("K"), P.t2("I", "l", "C", "b"))
    - e("KLIC,K,LjCb->Ijb", P.G("KLIC"), P.r1("K"), P.t2("L", "j", "C", "b"))
    - e("KlIc,K,jlbc->Ijb", P.G("KlIc"), P.r1("K"), P.t2("j", "l", "b", "c")),
}


@pytest.mark.parametrize("row", list(TABLES))
def test_pawlowski_ip_uhf_tables(row, printed, uhf_arrays):
    key, ops = row
    factor = 0.5 if ops.startswith("1/2 ") else 1.0
    make = {"T1": lambda: cluster(1), "T2": lambda: cluster(2),
            "R1": lambda: ionization_operator(1), "R2": lambda: ionization_operator(2)}
    x = fluctuation_potential()
    for op in ops.replace("1/2 ", "").split():
        x = comm(x, make[op]())
    block = spin_integrate(projection(ionization(len(key) - 1 if len(key) > 1 else 1), x))[key]
    got = factor * call(einsum_code(block, "row"), uhf_arrays)
    assert np.allclose(got, TABLES[row](printed))
