#!/usr/bin/env python3
"""
Numerical verification for
  "Logarithmic Majorana Interfaces in a Unitary Bulk" (A. Vahedi, M. Hakami Shalamzari).

Every numerical statement of the paper is recomputed here and checked with an explicit
assertion. Where possible a statement is tested against an independent construction
(full lattice vs. reduced Gram matrices, Fock space vs. Gaussian formulas, lattice vs. continuum);
where a printed number is the claim, the script recomputes it and compares with the printed value.

Usage
    python3 verify_size3_lcft.py           # all suites (a few minutes)
    python3 verify_size3_lcft.py 5 7 10    # selected suites
Requires numpy, scipy and sympy. Suite 5 also compares two printed formulas with the LaTeX source
when it is present (set LCFT_TEX=/path/to/paper.tex); otherwise that comparison is skipped.

Conventions: t_hop = 0.5, mu = 2 t_hop = 1 (critical), lattice spacing a = 1, v = 2 t_hop a = 1,
g_J = J/(2 t_hop), eta = K/J, Majorana ordering (wire, site-Majorana), wire 2 = hub.
"""
import os
import re
import sys
import time
import numpy as np
from scipy.linalg import eigh, expm, svd, cholesky, solve_triangular, schur, null_space
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.environ.get("LCFT_TEX", os.path.join(HERE, "paper.tex"))   # optional: the paper's LaTeX source, for the printed-formula checks
t_hop = 0.5
mu_crit = 2.0 * t_hop


def check(name, cond, info=""):
    if not cond:
        raise AssertionError(f"FAILED: {name} {info}")
    print(f"   ok  {name} {info}")


# ---------------------------------------------------------------------------------------------
# common building blocks (same conventions as the paper)
# ---------------------------------------------------------------------------------------------
def build_H0(Ns, t_h=0.5, mu=1.0):
    H0 = np.zeros((2 * Ns, 2 * Ns), dtype=complex)
    for j in range(Ns):
        H0[2 * j, 2 * j + 1] = 1j * mu
        H0[2 * j + 1, 2 * j] = -1j * mu
        if j < Ns - 1:
            H0[2 * j + 1, 2 * j + 2] = 2j * t_h
            H0[2 * j + 2, 2 * j + 1] = -2j * t_h
    return H0


def build_Lambda(J, K, cos_phi=0.0):
    """Lambda_ab = i eps_abc v_c, v = J (1,0,0) + i K (cos phi, 0, sin phi)."""
    sin_phi = np.sqrt(max(0.0, 1.0 - cos_phi ** 2))
    v = np.array([J + 1j * K * cos_phi, 0.0, 1j * K * sin_phi], dtype=complex)
    Lam = np.array([[0, 1j * v[2], -1j * v[1]], [-1j * v[2], 0, 1j * v[0]], [1j * v[1], -1j * v[0], 0]], dtype=complex)
    return Lam, v


def build_H1(Ns, t_h=0.5, mu=1.0, J=0.6, K=0.6, cos_phi=0.0):
    H0 = build_H0(Ns, t_h, mu)
    B = np.zeros((2 * Ns, 2 * Ns), dtype=complex); B[0, 0] = 1.0
    Lam, _ = build_Lambda(J, K, cos_phi)
    return np.kron(np.eye(3), H0) + np.kron(Lam, B)


EPS3 = np.zeros((3, 3, 3))
for _a, _b, _c, _s in [(0, 1, 2, 1), (1, 2, 0, 1), (2, 0, 1, 1), (0, 2, 1, -1), (2, 1, 0, -1), (1, 0, 2, -1)]:
    EPS3[_a, _b, _c] = _s


def S_of_w(w):
    M = np.einsum('abc,c->ab', EPS3, w)
    return np.eye(3) + 2.0 / (1.0 + w @ w) * (M + M @ M), M


U_J = np.array([[-1.0, 0.0, 0.5], [0.0, 1.0, 0.0], [-1j, 0.0, -0.5j]], dtype=complex)
U_Ji = np.linalg.inv(U_J)
N3 = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=complex)


def frechet_blocks(Ns, f_fn, fp_fn, fpp_fn, J=0.6, t_h=0.5, mu=1.0):
    H0 = build_H0(Ns, t_h, mu)
    ev, U0 = eigh(H0)
    B = np.zeros((2 * Ns, 2 * Ns), dtype=complex); B[0, 0] = 1.0
    B_e = U0.conj().T @ B @ U0
    f0 = np.array([f_fn(e) for e in ev], dtype=complex)
    fp = np.array([fp_fn(e) for e in ev], dtype=complex)
    fpp = np.array([fpp_fn(e) for e in ev], dtype=complex)
    dim = 2 * Ns
    diff = ev[:, None] - ev[None, :]
    same = np.abs(diff) < 1e-12
    D1 = np.where(same, fp[:, None], (f0[:, None] - f0[None, :]) / np.where(same, 1.0, diff))
    F1_e = J * D1 * B_e
    F2_e = np.zeros((dim, dim), dtype=complex)
    for a in range(dim):
        for b in range(dim):
            if abs(ev[a] - ev[b]) > 1e-12:
                d2 = (D1[a, :] - D1[:, b]) / (ev[a] - ev[b])
            else:
                sm = np.abs(ev - ev[a]) < 1e-12
                d2 = np.where(sm, 0.5 * fpp[a], (fp[a] - D1[a, :]) / np.where(sm, 1.0, ev[a] - ev))
            F2_e[a, b] = (J ** 2) * np.sum(d2 * B_e[a, :] * B_e[:, b])
    return U0 @ np.diag(f0) @ U0.conj().T, U0 @ F1_e @ U0.conj().T, U0 @ F2_e @ U0.conj().T, ev, U0


def P_ep3(Ns, J):
    occ = lambda e: 1.0 if e < 0 else 0.0
    z = lambda e: 0.0
    F0, F1, F2, _, _ = frechet_blocks(Ns, occ, z, z, J)
    Z = np.zeros_like(F0); I = np.eye(2 * Ns)
    Pt = np.block([[F0, F1, F2], [Z, F0, F1], [Z, Z, F0]])
    return np.kron(U_J, I) @ Pt @ np.kron(U_Ji, I), F0, F1, F2


def schur_spaces(H):
    _, Qm, km = schur(H, output='complex', sort='lhp')
    _, Qp, kp = schur(H, output='complex', sort='rhp')
    return Qm[:, :km], Qp[:, :kp]


def hbin_arr(nu):
    nu = np.clip(np.real(nu), 1e-15, 1 - 1e-15)
    return float(-0.5 * np.sum(nu * np.log(nu) + (1 - nu) * np.log(1 - nu)))


def hbranch(nu, s=+1):
    """Pseudo-entropy on the cos(phi) = 0^{s} sheet: ln of a negative real number = ln|x| + s i pi."""
    S = 0j
    for v in nu:
        v = complex(v)
        if abs(v) < 1e-13 or abs(1 - v) < 1e-13:
            continue
        def lg(x):
            if abs(x.imag) < 1e-10 and x.real < 0:
                return np.log(abs(x)) + s * 1j * np.pi
            return np.log(x)
        S += -0.5 * (v * lg(v) + (1 - v) * lg(1 - v))
    return S


def _h_bin(f):
    if f <= 1e-15 or f >= 1.0 - 1e-15:
        return 0.0
    return -(f * np.log(f) + (1.0 - f) * np.log(1.0 - f))


def c1_mellin_exact(gv):
    T1 = 4.0 * gv ** 2 * (1.0 + gv ** 2)
    val, _ = quad(lambda u: _h_bin(0.5 * (1.0 - 1.0 / np.sqrt(1.0 + T1 / np.cosh(u) ** 2))), 0, 50, epsabs=1e-11, epsrel=1e-11, limit=400)
    return (6.0 / np.pi ** 2) * val


def c2_mellin_exact(gv):
    def f2(u):
        s2 = np.sinh(u) ** 2
        return 0.5 * (1.0 - np.sqrt((s2 + (2.0 * gv ** 2 - 1.0) ** 2) / (s2 + (2.0 * gv ** 2 + 1.0) ** 2)))
    val, _ = quad(lambda u: _h_bin(f2(u)), 0, 50, epsabs=1e-11, epsrel=1e-11, limit=400)
    return (6.0 / np.pi ** 2) * val


_RED = {}


def reduced(Ns, gv):
    """Exact reduced 4Ns x 2Ns construction of App. C: returns (S_1^Herm, S_2^Herm, |<GS_L|GS_R>|) at eta = 1."""
    key = (Ns, round(gv, 12))
    if key in _RED:
        return _RED[key]
    ev0, U0 = eigh(build_H0(Ns, 0.5, 1.0))
    U_occ, U_emp = U0[:, :Ns], U0[:, Ns:]
    e_occ, e_emp = ev0[:Ns], ev0[Ns:]
    b_occ, b_emp = U_occ[0, :].conj(), U_emp[0, :].conj()
    M1 = -gv * np.outer(b_emp, b_occ.conj()) / (e_emp[:, None] - e_occ[None, :])
    s_emp = np.sum((np.abs(b_emp) ** 2)[:, None] / (e_emp[:, None] - e_occ[None, :]), axis=0)
    s_occ = np.sum((np.abs(b_occ) ** 2)[None, :] / (e_emp[:, None] - e_occ[None, :]), axis=1)
    M2 = (-M1) * (gv * (s_emp[None, :] - s_occ[:, None]))
    M1hM1 = M1.conj().T @ M1
    I_N = np.eye(Ns, dtype=complex); Z_N = np.zeros((Ns, Ns), dtype=complex)
    G12 = np.block([[I_N + 2.0 * M1hM1, 2.0 * (M1.conj().T @ M2)],
                    [2.0 * (M2.conj().T @ M1), 0.5 * I_N + M1hM1 + 2.0 * (M2.conj().T @ M2)]])
    L = cholesky(G12, lower=True)
    H_w2 = np.block([[I_N, Z_N], [Z_N, M1hM1]])
    Y2 = solve_triangular(L, solve_triangular(L, H_w2, lower=True).conj().T, lower=True)
    S2 = hbin_arr(np.linalg.eigvalsh(Y2))
    A1A0 = np.block([[Z_N, I_N / np.sqrt(2.0)], [-np.sqrt(2.0) * M1, -np.sqrt(2.0) * M2]])
    R = solve_triangular(L, A1A0.conj().T, lower=True).conj().T
    P_w1 = 0.5 * (R @ R.conj().T); P_w1[:Ns, :Ns] += 0.5 * I_N
    S1 = hbin_arr(np.linalg.eigvalsh(P_w1))
    logdet_Gnorm = 2.0 * np.sum(np.log(np.real(np.diag(L)))) + Ns * np.log(2.0)   # det(D2 G12 D2)
    out = (S1, S2, float(np.exp(-0.5 * logdet_Gnorm)), float(np.exp(logdet_Gnorm)))
    _RED[key] = out
    return out


def herm_full(Ns, g, eta=1.0, cphi=0.0):
    """Independent full-lattice Hermitian entanglement of |GS_R> (projector onto im P*)."""
    J = 2 * t_hop * g
    Qm, _ = schur_spaces(build_H1(Ns, 0.5, 1.0, J, eta * J, cphi))
    G = Qm.conj() @ Qm.T
    n = 2 * Ns
    return [hbin_arr(np.linalg.eigvalsh(G[a * n:(a + 1) * n, a * n:(a + 1) * n])) for a in range(3)]


def overlap_full(Ns, g, eta=1.0):
    """|<GS_L|GS_R>| = |det(Q_W^dag Q_V)|^(1/2), V = im P, W = im P^dag = (ker P)^perp, full lattice."""
    J = 2 * t_hop * g
    Qm, Qp = schur_spaces(build_H1(Ns, 0.5, 1.0, J, eta * J))
    W = null_space(Qp.conj().T)
    return float(np.sqrt(abs(np.linalg.det(W.conj().T @ Qm)))), Qm, Qp, W


def majoranas(nm):
    n = nm // 2
    X = np.array([[0, 1], [1, 0]], complex); Y = np.array([[0, -1j], [1j, 0]]); Zm = np.diag([1.0, -1.0]); I2 = np.eye(2)
    out = []
    for k in range(n):
        for Pm in (X, Y):
            m = np.array([[1.0 + 0j]])
            for o in [Zm] * k + [Pm] + [I2] * (n - k - 1):
                m = np.kron(m, o)
            out.append(m)
    return out


def many_body(H1, gam):
    n = H1.shape[0]
    return sum(0.25 * H1[a, b] * gam[a] @ gam[b] for a in range(n) for b in range(n) if H1[a, b] != 0)


def jordan_nullities(M, lam, rad=1e-4, k=5):
    """Nullities of (M - lam)^p restricted to the spectral cluster |z - lam| < rad (Schur-reordered)."""
    T, Z, sdim = schur(M, output='complex', sort=lambda z: abs(z - lam) < rad)
    T11 = T[:sdim, :sdim] - lam * np.eye(sdim)
    out = []; P = np.eye(sdim, dtype=complex)
    for _ in range(k):
        P = P @ T11
        s = svd(P, compute_uv=False) if sdim else np.array([])
        out.append(int(sdim - np.sum(s > 1e-6)))
    return out


def printed_tex():
    if not os.path.exists(TEX):
        return ""
    return open(TEX, encoding="utf-8").read()


RES = {}


# =============================================================================================
def suite_1():
    """Sec. 2 and App. A: O(N,C) classification, gapped mediators, Dirac doubling, lift of Theorem 1."""
    rng = np.random.default_rng(2029)
    # (a) O(2,C): random elements of both determinants are diagonalizable
    n_ok = 0
    for _ in range(200):
        s = rng.normal() + 1j * rng.normal()
        R = np.array([[np.cos(s), -np.sin(s)], [np.sin(s), np.cos(s)]])
        for S in (R, R @ np.diag([1, -1])):
            assert np.linalg.norm(S.T @ S - np.eye(2)) < 1e-9 * max(1, np.linalg.norm(S) ** 2)
            ev, V = np.linalg.eig(S)
            assert np.linalg.matrix_rank(V, tol=1e-8) == 2
            n_ok += 1
    check("O(2,C): 400 random elements (det = +1 and -1) diagonalizable", n_ok == 400)
    # (b) SO(3,C): nonzero null w -> single J3(+1); w = 0 -> identity
    for _ in range(50):
        A = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); R = expm(A - A.T)
        w = (rng.normal() + 1j * rng.normal()) * (R @ np.array([1, 1j, 0]))
        S, M = S_of_w(w); N = S - np.eye(3)
        assert abs(w @ w) < 1e-10 and np.linalg.norm(S.T @ S - np.eye(3)) < 1e-8
        assert np.linalg.norm(N @ N @ N) < 1e-8 * max(1, np.linalg.norm(N) ** 3) and np.linalg.norm(N @ N) > 1e-6
    check("SO(3,C): nonzero null w gives (S-I)^3=0, (S-I)^2!=0; w=0 gives S=I", np.allclose(S_of_w(np.zeros(3))[0], np.eye(3)))
    # (c) gapped mediator, built from a full antisymmetric single-particle matrix (no symmetrization by hand)
    nu0 = 1.0 / (2 * t_hop)
    errs, mins = [], []
    for herm in (True, False):
        for _ in range(40):
            na = 4
            if herm:
                Areal = rng.normal(size=(na, na)); Ha = 1j * (Areal - Areal.T) + 3j * np.kron(np.eye(2), np.array([[0, 1], [-1, 0]]))
                V = 1j * rng.normal(size=(2, na))
            else:
                Ac = rng.normal(size=(na, na)) + 1j * rng.normal(size=(na, na)); Ha = (Ac - Ac.T) + 3j * np.kron(np.eye(2), np.array([[0, 1], [-1, 0]]))
                V = rng.normal(size=(2, na)) + 1j * rng.normal(size=(2, na))
            Hfull = np.block([[np.zeros((2, 2)), V], [-V.T, Ha]])
            assert np.linalg.norm(Hfull + Hfull.T) < 1e-12          # Majorana (antisymmetric) structure
            if herm:
                assert np.linalg.norm(Hfull - Hfull.conj().T) < 1e-12
            Sig = lambda om: Hfull[:2, 2:] @ np.linalg.inv(om * np.eye(na) - Hfull[2:, 2:]) @ Hfull[2:, :2]
            errs.append(max(np.linalg.norm(Sig(0.37).T + Sig(-0.37)), np.linalg.norm(Sig(0.0) + Sig(0.0).T)))
            M0 = -1j * nu0 * Sig(0.0)
            mins.append((herm, abs(np.linalg.det(np.eye(2) - M0))))
            if abs(np.linalg.det(np.eye(2) - M0)) > 1e-6:
                S = np.linalg.solve(np.eye(2) - M0, np.eye(2) + M0)
                assert np.linalg.norm(S.T @ S - np.eye(2)) < 1e-9 * max(1, np.linalg.norm(S) ** 2)
                assert np.linalg.matrix_rank(np.linalg.eig(S)[1], tol=1e-8) == 2
    check("mediator: Sigma(w)^T = -Sigma(-w) and Sigma(0) skew from the full model", max(errs) < 1e-10, f"(max {max(errs):.1e})")
    check("Hermitian mediators: det(I - M0) >= 1 (Cayley denominator never singular)", min(m for h, m in mins if h) >= 1 - 1e-12,
          f"(min {min(m for h, m in mins if h):.3f})")
    Mp = np.array([[0, 1j], [-1j, 0]])
    check("complex coupling M0 = [[0,i],[-i,0]]: M0^2 = I, det(I - M0) = 0 (Cayley pole)",
          np.linalg.norm(Mp @ Mp - np.eye(2)) < 1e-15 and abs(np.linalg.det(np.eye(2) - Mp)) < 1e-15)
    # defective, gapped, non-Hermitian mediator: complex antisymmetric 4x4 with J2(l) + J2(-l)
    a_, b_, c_, d_, e_ = 1.0 + 0.3j, 0.4j, 0.7, 0.2 - 0.5j, 1.1
    C0 = a_ * a_ + b_ * b_ + c_ * c_ + d_ * d_ + e_ * e_ + 2 * b_ * e_ - 2 * c_ * d_; f_ = a_ + np.sqrt(a_ * a_ - C0)
    hm = np.array([[0, a_, b_, c_], [-a_, 0, d_, e_], [-b_, -d_, 0, f_], [-c_, -e_, -f_, 0]], complex)
    evm = np.linalg.eigvals(hm); l1 = np.mean(evm[np.abs(evm - evm[0]) < 1e-3]); Am = hm - l1 * np.eye(4)
    nul = (4 - np.linalg.matrix_rank(Am, tol=1e-6), 4 - np.linalg.matrix_rank(Am @ Am, tol=1e-6))
    Vm = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
    Sgm = lambda om_, sc=1.0: (sc * Vm) @ np.linalg.inv(om_ * np.eye(4) - hm) @ (-(sc * Vm).T)
    M0d = -1j * nu0 * Sgm(0.0); Sd = np.linalg.solve(np.eye(2) - M0d, np.eye(2) + M0d)
    check("defective gapped non-Hermitian mediator (J2(l)+J2(-l), |l| = 1.52): Sigma(0) skew, Cayley S in O(2,C), diagonalizable",
          nul == (1, 2) and np.min(np.abs(evm)) > 1.5 and np.linalg.norm(Sgm(0.0) + Sgm(0.0).T) < 1e-13 and
          np.linalg.norm(Sd.T @ Sd - np.eye(2)) < 1e-12 and np.linalg.matrix_rank(np.linalg.eig(Sd)[1], tol=1e-8) == 2,
          f"(nullities {nul}, |l| = {np.min(np.abs(evm)):.2f})")
    ratios = []
    for sc in (0.5, 0.9, 1.3):
        Hb = np.block([[1j / nu0 * np.eye(2), sc * Vm], [-(sc * Vm).T, hm]]); Ms = -1j * nu0 * Sgm(0.0, sc)
        ratios.append(np.linalg.det(Hb) / (np.linalg.det(np.eye(2) - Ms) * np.linalg.det(hm)))
    s_res = np.sqrt(1j / M0d[0, 1]); Hres = np.block([[1j / nu0 * np.eye(2), s_res * Vm], [-(s_res * Vm).T, hm]])
    check("det(I - M0) = -det[[i/nu0, V], [-V^T, h_m]]/det(h_m): the Cayley pole is a zero-energy boundary resonance",
          np.allclose(ratios, -1, atol=1e-10) and abs(np.linalg.det(np.eye(2) + 1j * nu0 * Sgm(0.0, s_res))) < 1e-12 and
          np.min(np.abs(np.linalg.eigvals(Hres))) < 1e-12)
    om = np.array([1e-3, 2e-3, 4e-3])
    dS = [np.linalg.norm(Sig(o) - Sig(0.0)) for o in om]
    check("finite-frequency remainder Sigma(w) - Sigma(0) = O(w) (irrelevant h=2 operator)",
          abs(np.log(dS[2] / dS[0]) / np.log(4) - 1) < 0.01)
    # (d) U(1) Dirac embedding doubles Jordan blocks
    Au = np.array([[1, 0.7], [0, 1]], complex); E = np.zeros((4, 4), complex); E[:2, :2] = Au; E[2:, 2:] = np.linalg.inv(Au.T)
    Om4 = np.block([[np.zeros((2, 2)), np.eye(2)], [np.eye(2), np.zeros((2, 2))]])   # bilinear form in the (psi, psi^dag) basis
    check("Dirac embedding A + (A^T)^-1 of J2(1) preserves the form and is J2(1)+J2(1) in O(4,C)",
          np.linalg.norm(E.T @ Om4 @ E - Om4) < 1e-14 and np.linalg.matrix_rank(E - np.eye(4)) == 2 and
          np.linalg.matrix_rank((E - np.eye(4)) @ (E - np.eye(4))) == 0)
    # (e) lift of Theorem 1 (Lemma A.1): eigenspace pairing of the z-plane monodromy T = -S_rel
    worst_null, worst_pair, worst_on, n_R = 0.0, 1e9, 0.0, []
    for _ in range(100):
        sa, sb = [rng.normal() + 1j * rng.normal() for _ in range(2)]
        Ra = np.array([[np.cos(sa), -np.sin(sa)], [np.sin(sa), np.cos(sa)]])
        Rb = np.array([[np.cos(sb), -np.sin(sb)], [np.sin(sb), np.cos(sb)]])
        for Sa, Sb in ((Ra, Rb), (Ra @ np.diag([1, -1]), Rb)):
            T = -np.linalg.inv(Sb) @ Sa
            ev, V = np.linalg.eig(T)
            if abs(np.linalg.det(T) - 1) < 1e-8:      # det +1: reciprocal pair (t, 1/t), null eigenvectors
                worst_null = max(worst_null, max(abs(V[:, k] @ V[:, k]) / np.linalg.norm(V[:, k]) ** 2 for k in range(2)))
                worst_pair = min(worst_pair, abs(V[:, 0] @ V[:, 1]) / (np.linalg.norm(V[:, 0]) * np.linalg.norm(V[:, 1])))
                assert abs(ev[0] * ev[1] - 1) < 1e-8
            else:                                       # det -1: eigenvalues +-1, non-null, orthogonal eigenvectors
                assert np.allclose(np.sort(ev.real), [-1, 1], atol=1e-8)
                Wn = V / np.sqrt(np.array([V[:, k] @ V[:, k] for k in range(2)]))[None, :]
                worst_on = max(worst_on, np.linalg.norm(Wn.T @ Wn - np.eye(2)))
                n_R.append(int(np.sum(np.abs(ev + 1) < 1e-8)))   # t = -1 <-> S_rel = +1: Ramond component
    check("det T=+1, t != +-1: eigenvectors null, paired by the bilinear form (W^T W ~ sigma_x)", worst_null < 1e-8 and worst_pair > 1e-6,
          f"(max |u^T u|/|u|^2 = {worst_null:.1e})")
    check("det T=-1: eigenvalues +-1 with an orthonormal (W^T W = I) eigenbasis; exactly one Ramond component",
          worst_on < 1e-8 and set(n_R) == {1}, f"({worst_on:.1e})")
    # CAR for a reciprocal pair: b = f^T psi, c = e^T psi with e^T f = 1 obey {b, c} = 1, b^2 = c^2 = 0,
    # and N = c b is idempotent (diagonalizable). Represent psi by Majoranas on 4 modes.
    gam = majoranas(4)
    s = 0.4 + 0.9j; Rr = np.array([[np.cos(s), -np.sin(s)], [np.sin(s), np.cos(s)]])
    ev, V = np.linalg.eig(Rr); e = V[:, 0]; f = V[:, 1] / (V[:, 1] @ e)
    psi = [gam[0] / np.sqrt(2), gam[1] / np.sqrt(2)]               # two Majorana components with psi_a^2 = 1/2
    bop = f[0] * psi[0] + f[1] * psi[1]; cop = e[0] * psi[0] + e[1] * psi[1]
    Nop = cop @ bop; I4 = np.eye(4)
    check("paired modes: {b,c}=1, b^2=c^2=0, N=cb idempotent (L0 diagonal on monomials)",
          np.linalg.norm(bop @ cop + cop @ bop - I4) < 1e-12 and np.linalg.norm(bop @ bop) < 1e-12 and
          np.linalg.norm(cop @ cop) < 1e-12 and np.linalg.norm(Nop @ Nop - Nop) < 1e-12)


def suite_2():
    """Sec. 3.1: Rodrigues formula, S_EP3, PT, relative monodromy, scattering pole and bound state."""
    g = 0.6; J = 2 * g * t_hop
    S, M = S_of_w(np.array([g, 0, 1j * g]))
    Sx = np.array([[1 + 2 * g * g, 2j * g, 2j * g * g], [-2j * g, 1, 2 * g], [2j * g * g, -2 * g, 1 - 2 * g * g]])
    Lam_ep, _ = build_Lambda(J, J)
    M_lat = -1j * (1.0 / (2 * t_hop)) * Lam_ep
    check("S_EP3 = exp(2M) = Cayley(M) = explicit matrix, M = -i nu0 Lambda",
          np.linalg.norm(S - expm(2 * M)) < 1e-13 and np.linalg.norm(S - Sx) < 1e-13 and
          np.linalg.norm(S - np.linalg.solve(np.eye(3) - M_lat, np.eye(3) + M_lat)) < 1e-13 and np.linalg.norm(M - M_lat) < 1e-14)
    Sst, _ = S_of_w(np.array([1 / np.sqrt(2), 0, 1j / np.sqrt(2)])); S1, _ = S_of_w(np.array([1.0, 0, 1j]))
    check("S22 = 1, S33(1/sqrt2) = 0, S33(1) = -1", abs(S[1, 1] - 1) < 1e-14 and abs(Sst[2, 2]) < 1e-14 and abs(S1[2, 2] + 1) < 1e-14)
    Ns = 5
    for eta in (1.0, 1.2):
        H1 = build_H1(Ns, t_hop, mu_crit, J, eta * J)
        Pw = np.diag([1.0, 1.0, -1.0]); Sz = np.diag([(-1.0) ** k for k in range(2 * Ns)])
        Upt = np.kron(Pw, Sz)
        Se, _ = S_of_w(np.array([g, 0, 1j * g * eta]))
        assert np.linalg.norm(Upt @ H1.conj() @ Upt - H1) < 1e-13 and np.linalg.norm(Pw @ Se.conj() @ Pw - np.linalg.inv(Se)) < 1e-12
    check("PT: U_PT H* U_PT = H and P_w S* P_w = S^-1 (eta = 1, 1.2)", True)
    check("S_rel = S_b^-1 S_a = -S_EP3 for (S_EP3, -I)", np.allclose(np.linalg.inv(-np.eye(3)) @ S, -S))
    S0, _ = S_of_w(np.array([g, 0, 0]))
    ch = np.sqrt((1 + np.trace(np.linalg.inv(S0) @ S)) / 4)
    check("cos(theta_rel/2) = sqrt(1+g^2) for (S_EP3, S(eta=0))", abs(ch - np.sqrt(1 + g * g)) < 1e-12, f"({ch.real:.6f})")
    gp, etap = 0.8, 2.0; Om = gp * np.sqrt(etap ** 2 - 1)
    ev = np.linalg.eigvals(build_H1(60, t_hop, mu_crit, 2 * t_hop * gp, 2 * t_hop * gp * etap))
    Eb = np.max(np.abs(ev.imag)); pred = 2 * t_hop * (Om - 1 / Om)
    check("eta_pole(0.8) = 1.6008 and bound state E = +-i 2t(|Om| - 1/|Om|)", abs(np.sqrt(1 + 1 / gp ** 2) - 1.6008) < 1e-4 and
          abs(Eb - pred) < 1e-6, f"(lattice {Eb:.6f}, formula {pred:.6f})")
    # Cayley chart: S + I = 2 (I - M)^-1 is invertible; diag(-1,-1,1) only as |v| -> infinity; defective S has det(S+I) = 8
    rng = np.random.default_rng(7); worst = 0.0
    for _ in range(50):
        w = rng.normal(size=3) + 1j * rng.normal(size=3)
        Sw, Mw = S_of_w(w)
        worst = max(worst, np.linalg.norm(Sw + np.eye(3) - 2 * np.linalg.inv(np.eye(3) - Mw)))
    Sbig, _ = S_of_w(np.array([0, 0, 1e6])); Sdef, _ = S_of_w(np.array([g, 0, 1j * g]))
    check("Cayley chart: S + I = 2(I - M)^-1; diag(-1,-1,1) = lim |v|->inf along (0,0,1); defective S has det(S+I) = 8",
          worst < 1e-12 and np.linalg.norm(Sbig - np.diag([-1.0, -1.0, 1.0])) < 1e-5 and abs(np.linalg.det(Sdef + np.eye(3)) - 8) < 1e-12)
    # principal log needs spec(S) off (-inf, 0]: fails exactly for Omega^2 in (-inf, -1]
    S4, _ = S_of_w(np.array([0, 0, 2j]))                     # Omega^2 = -4
    ev4 = np.sort(np.linalg.eigvals(S4).real)
    ok = True
    for om2 in (-0.5, -0.99, 0.3 + 0.2j, -3.0 + 1e-3j, -1.5 - 0.1j):
        Sx_, _ = S_of_w(np.array([0, 0, np.sqrt(complex(om2))]))
        evx = np.linalg.eigvals(Sx_)
        ok &= not np.any((np.abs(evx.imag) < 1e-12) & (evx.real <= 0))
    for om2 in (-1.5, -4.0, -20.0):
        Sx_, _ = S_of_w(np.array([0, 0, np.sqrt(complex(om2))]))
        evx = np.linalg.eigvals(Sx_)
        ok &= np.any((np.abs(evx.imag) < 1e-9) & (evx.real < 0))
    check("principal log of S exists iff Omega^2 not in (-inf,-1]; Omega^2 = -4 gives spectrum {1, -3, -1/3}",
          ok and np.allclose(ev4, [-3, -1 / 3, 1]), f"({np.round(ev4, 4)})")


def suite_3():
    """Sec. 3.2-3.3: twist weight, h_bcc, Jordan basis, Gram signature, two-point matrix, ad(M)^4."""
    g = 0.6; J = 2 * g * t_hop
    Ns = 30; E1 = np.sort(np.linalg.eigvalsh(build_H0(Ns)))[Ns]; dE = 2 * E1
    devs = []
    for et in (0.5, 0.9, 1.1):
        ev = np.linalg.eigvals(build_H1(Ns, t_hop, mu_crit, J, et * J))
        tri = (ev[np.argsort(np.abs(ev - E1))[:3]] - E1) / dE
        if et < 1:
            ex = np.arctan(g * np.sqrt(1 - et ** 2)) / np.pi; lat = 0.5 * (tri.real.max() - tri.real.min())
        else:
            ex = np.arctanh(g * np.sqrt(et ** 2 - 1)) / np.pi; lat = 0.5 * (tri.imag.max() - tri.imag.min())
        devs.append(abs(lat / ex - 1))
    check("Delta h(eta) = +-(1/pi) arctan(g sqrt(1-eta^2)) vs lattice Ns=30 (eta = 0.5, 0.9, 1.1), < 0.4%", max(devs) < 0.004, f"(max {max(devs):.2%})")
    # Hurwitz regularization sum (n - 1/2 + a) = 1/24 - a^2/2, via zeta-function continuation (Hurwitz formula)
    for a in (0.13, 0.31):
        zeta_m1 = -(((0.5 + a) ** 2 - (0.5 + a) + 1 / 6) / 2)          # zeta(-1, x) = -B_2(x)/2
        assert abs(zeta_m1 - (1 / 24 - a * a / 2)) < 1e-15
    check("Hurwitz: zeta(-1, 1/2 + a) = 1/24 - a^2/2", True)
    # (3.x) E_gs(eta,L) - E_gs(1,L) = dE_b(eta) + (pi v/L_eff) h_bcc(eta) + o(1/L): boundary energy fitted, not subtracted
    def Egs(Ns, et):
        ev = np.linalg.eigvals(build_H1(Ns, t_hop, mu_crit, J, et * J)); return -0.5 * np.sum(ev[ev.real > 0]).real
    Nl = [20, 30, 40, 60, 80, 120, 160]; E_ep = {N: Egs(N, 1.0) for N in Nl}
    printed_fit = {0.0: (-0.07160, 0.0147956), 0.5: (-0.05451, 0.0116341), 0.9: (-0.01432, 0.0033150),
                   1.1: (0.01629, -0.0040348), 1.3: (0.05566, -0.0151671)}
    worst_rel = 0.0; worst_print = 0.0; naive05 = None
    for et, (pA, pB) in printed_fit.items():
        Dl = np.array([Egs(N, et) - E_ep[N] for N in Nl]); Le = np.array(Nl) + 0.5
        A_, B_ = np.linalg.lstsq(np.vstack([np.ones_like(Le), np.pi / Le, 1 / Le ** 2, 1 / Le ** 3]).T, Dl, rcond=None)[0][:2]
        hb = (np.arctan(g * np.sqrt(1 - et ** 2)) ** 2 if et < 1 else -np.arctanh(g * np.sqrt(et ** 2 - 1)) ** 2) / (2 * np.pi ** 2)
        worst_rel = max(worst_rel, abs(B_ / hb - 1)); worst_print = max(worst_print, abs(A_ - pA) / 1e-5, abs(B_ - pB) / 1e-7)
        if et == 0.5:
            naive05 = Dl[-1] * Le[-1] / np.pi
    check("boundary energy dE_b(eta) != 0 fitted with h_bcc: fitted h_bcc = (3.6) to < 4e-5 (eta = 0, .5, .9, 1.1, 1.3); printed table",
          worst_rel < 4e-5 and worst_print < 1.0, f"(max rel {worst_rel:.1e})")
    check("naive (unfitted) weight L[E(0.5) - E(1)]/pi at Ns = 160 = -2.77 instead of 0.0116", abs(naive05 + 2.773) < 5e-3, f"({naive05:.3f})")
    # W9: Delta h purely imaginary and h_bcc < 0 exactly for 1 < eta < eta_pole
    ep = np.sqrt(1 + 1 / g ** 2)
    ins = all(g * np.sqrt(e2 ** 2 - 1) < 1 for e2 in np.linspace(1.001, ep - 1e-6, 50))
    out = all(g * np.sqrt(e2 ** 2 - 1) > 1 for e2 in np.linspace(ep + 1e-6, 3 * ep, 50))
    dh_beyond = np.arctan(complex(g * np.sqrt(1 - 2.5 ** 2 + 0j))) / np.pi
    check("h_bcc < 0 with imaginary Delta h exactly for 1 < eta < eta_pole; beyond the pole Delta h has a real part",
          ins and out and abs(dh_beyond.real) > 1e-3, f"(eta_pole = {ep:.4f}, Delta h(2.5) = {dh_beyond:.4f})")
    # h_bcc = Tr(Mhat^2)/4 = Delta h^2 / 2 for eta < 1 (principal log), and 0 at eta = 1
    for et in (0.3, 0.7):
        Se, _ = S_of_w(np.array([g, 0, 1j * g * et]))
        Mh = (1 / (2j * np.pi)) * __import__('scipy.linalg', fromlist=['logm']).logm(Se)
        hb = 0.25 * np.trace(Mh @ Mh).real; dh = np.arctan(g * np.sqrt(1 - et ** 2)) / np.pi
        assert abs(hb - 0.5 * dh * dh) < 1e-10 and np.linalg.norm(Mh + Mh.T) < 1e-10
    Mh1 = -(1.0 / (2 * np.pi * t_hop)) * build_Lambda(J, J)[0]
    check("h_bcc = Tr(Mhat^2)/4 = Delta h^2/2 (eta = 0.3, 0.7), = 0 at eta = 1", abs(np.trace(Mh1 @ Mh1)) < 1e-14)
    Lam_ep = build_Lambda(J, J)[0]
    G = U_J.T @ U_J
    check("U^-1 Lambda U = J N3, Mhat U = -beta U N3, G = U^T U has eigenvalues {1, 1, -1}",
          np.linalg.norm(U_Ji @ Lam_ep @ U_J - J * N3) < 1e-14 and np.linalg.norm(Mh1 @ U_J + (J / (2 * np.pi * t_hop)) * U_J @ N3) < 1e-14 and
          np.allclose(np.sort(np.linalg.eigvalsh(G.real)), [-1, 1, 1]) and np.linalg.norm(G.imag) < 1e-15)
    beta = J / (2 * np.pi * t_hop); q = 3.0; Uq = U_J @ np.diag([q, 1, 1 / q])
    check("rescaling U -> U diag(q,1,1/q): G and u_1 invariant, beta -> beta/q",
          np.linalg.norm(Uq.T @ Uq - G) < 1e-14 and np.linalg.norm(Uq[:, 1] - U_J[:, 1]) < 1e-15 and
          np.linalg.norm(np.linalg.inv(Uq) @ Mh1.T @ Uq - (beta / q) * N3) < 1e-14)
    ell = 3.7
    C_num = U_J.T @ expm(ell * Mh1) @ U_J
    C_ana = np.array([[0, 0, -1], [0, 1, -beta * ell], [-1, beta * ell, -0.5 * (beta * ell) ** 2]], dtype=complex)
    check("U^T (z/w)^Mhat U = two-point matrix with ln and ln^2 entries", np.linalg.norm(C_num - C_ana) < 1e-14)
    Mg = -1j * Lam_ep / (2 * t_hop)
    ad = lambda X: Mg @ X - X @ Mg
    sym = []
    for a in range(3):
        for b in range(a, 3):
            E = np.zeros((3, 3), complex); E[a, b] = E[b, a] = 1
            if a == b:
                E -= np.eye(3) / 3
            sym.append(E)
    Bm = np.array([x.flatten() for x in sym]).T
    Q, _ = np.linalg.qr(Bm)
    A = np.array([[np.vdot(Q[:, i], ad(Q[:, j].reshape(3, 3)).flatten()) for j in range(Q.shape[1])] for i in range(Q.shape[1])])
    A4 = np.linalg.matrix_power(A, 4); A5 = np.linalg.matrix_power(A, 5)
    check("spin-2 bilinears: ||ad(M)^4||_F = 24 g^4, ad(M)^5 = 0 (size-five chain)",
          abs(np.linalg.norm(A4) - 24 * g ** 4) < 1e-12 and np.linalg.norm(A5) < 1e-13, f"({np.linalg.norm(A4):.4f})")


def suite_4():
    """Sec. 3.4 and Fig. 1c: splitting classes, slopes and the velocity tolerance (Ns = 25)."""
    Ns = 25; H0 = build_H0(Ns); E1 = np.sort(np.linalg.eigvalsh(H0))[Ns]; dE = 2 * E1
    B = np.zeros((2 * Ns, 2 * Ns), complex); B[0, 0] = 1.0
    B12 = np.zeros((2 * Ns, 2 * Ns), complex); B12[0, 1] = 1j; B12[1, 0] = -1j

    def split(H):
        ev = np.linalg.eigvals(H); tri = ev[np.argsort(np.abs(ev - E1))[:3]]
        return max(abs(tri[i] - tri[j]) for i in range(3) for j in range(3)) / dE
    J = 0.6
    eps = np.geomspace(3e-7, 1e-4, 7)
    sv, sc, ss, su = [], [], [], []
    for ep in eps:
        H = build_H1(Ns, t_hop, mu_crit, J, J); H[:2 * Ns, :2 * Ns] += ep * H0; sv.append(split(H))
        H = np.kron(np.eye(3), H0) + np.kron(build_Lambda(J, J * (1 + ep / (2 * t_hop)))[0], B); H[:2 * Ns, :2 * Ns] += ep * B12; sc.append(split(H))
        ss.append(split(build_H1(Ns, t_hop, mu_crit, J, J * (1 - ep))))
    slope = lambda y: np.polyfit(np.log(eps), np.log(y), 1)[0]
    s_v, s_c, s_s = slope(sv), slope(sc), slope(ss)
    check("Fig. 1c slopes (eps <= 1e-4): velocity 1/3, compensated detuning 1/3, arm-symmetric 1/2",
          abs(s_v - 1 / 3) < 0.005 and abs(s_c - 1 / 3) < 0.005 and abs(s_s - 0.5) < 0.005, f"({s_v:.3f}, {s_c:.3f}, {s_s:.3f})")
    eh = np.geomspace(3e-7, 2.5e-1, 16); eh = eh[eh >= 1e-2]     # the points of Fig. 1c
    for ep in eh:
        H = build_H1(Ns, t_hop, mu_crit, J, J); H[:2 * Ns, :2 * Ns] += ep * B12; su.append(split(H))
    s_u = np.polyfit(np.log(eh), np.log(su), 1)[0]
    check("uncompensated delta mu_1: high-eps slope ~ 0.47", abs(s_u - 0.47) < 0.005, f"({s_u:.3f})")
    # velocity mismatch formula (3.10) and tolerances at g = 0.3
    g = 0.3; Jg = 2 * t_hop * g; p = 2 / (2 * Ns + 1) * np.cos(np.pi / (2 * (2 * Ns + 1))) ** 2; b = Jg * p / (2 * E1)
    rat = []
    for ep in (1e-6, 1e-5, 1e-4):
        H = build_H1(Ns, t_hop, mu_crit, Jg, Jg); H[:2 * Ns, :2 * Ns] += ep * H0
        rat.append(split(H) / (np.sqrt(3) * (b * b * ep / 2) ** (1 / 3)))
    check("Delta E_max/(pi v/L) = sqrt3 (beta^2 eps/2)^(1/3) on the lattice", max(abs(np.array(rat) - 1)) < 0.01, f"({np.round(rat, 4)})")
    bc = g / np.pi
    tol5 = 2 * (0.05 / np.sqrt(3)) ** 3 / bc ** 2; tol10 = 2 * (0.10 / np.sqrt(3)) ** 3 / bc ** 2
    for tol_target, ep_pred in [(0.05, tol5), (0.10, tol10)]:
        H = build_H1(Ns, t_hop, mu_crit, Jg, Jg); H[:2 * Ns, :2 * Ns] += ep_pred * H0
        assert abs(split(H) - tol_target) < 0.002
    check("tolerances dv/v = 5.276e-3 (5%), 4.221e-2 (10%) at g = 0.3; lattice diameters match",
          abs(tol5 - 5.276e-3) < 1e-6 and abs(tol10 - 4.221e-2) < 1e-5, f"({tol5:.4e}, {tol10:.4e})")
    dV = U_Ji @ np.diag([1.0, 0, 0]) @ U_J; dV2 = U_Ji @ np.diag([0, 1.0, 0]) @ U_J; dV3 = U_Ji @ np.diag([0, 0, 1.0]) @ U_J
    check("(U^-1 E_a U)_{2,0} = -1, 0, +1 for wires 1, 2, 3", abs(dV[2, 0] + 1) < 1e-14 and abs(dV2[2, 0]) < 1e-14 and abs(dV3[2, 0] - 1) < 1e-14)


def suite_5():
    """Sec. 5.1-5.3: exact lattice tower (5.2) and the PRINTED beta_lat formula; Table 6 (App. F)."""
    tex = printed_tex()
    if tex:
        m = re.search(r"\\beta_{\\mathrm{lat}} = \\frac{J p}{2 E_1}(.*?)\\label{eq:beta_exact_proof}", tex, re.S)
        check("printed beta_lat equation found in the .tex", m is not None)
        body = m.group(1)
        check("printed middle prefactor is J/(4 t_hop) (not J/(2 t_hop))", r"\frac{J}{4\thop}" in body and r"\frac{J}{2\thop}" not in body)
    else:
        print("  (LaTeX source not found: printed-formula comparison skipped)")
    J = 0.6; devs = []; worst_tower = 0.0
    for Ns in (20, 40, 80, 160):
        ev, U0 = eigh(build_H0(Ns))
        pos = ev[ev > 1e-12]; n = np.arange(1, Ns + 1)
        En = 4 * t_hop * np.sin(np.pi * (n - 0.5) / (2 * Ns + 1))
        wn = 2 / (2 * Ns + 1) * np.cos(np.pi * (n - 0.5) / (2 * Ns + 1)) ** 2
        wl = np.array([abs(U0[0, Ns + k]) ** 2 for k in range(Ns)])
        worst_tower = max(worst_tower, np.max(abs(np.sort(pos) - En)), np.max(abs(wl - wn)))
        E1 = pos.min(); p = abs(U0[0, Ns]) ** 2
        exact = J * p / (2 * E1)
        th = np.pi / (2 * (2 * Ns + 1))
        printed = (J / (4 * t_hop)) * np.cos(th) ** 2 / ((2 * Ns + 1) * np.sin(th))
        assert abs(printed - exact) < 1e-14, (Ns, printed, exact)
        devs.append(abs(exact / (J / (2 * np.pi * t_hop)) - 1))
        RES[('bpole', Ns)] = exact
    check("lattice tower: E_n and |psi_n(0)|^2 of (5.2) exact (Ns = 20..160)", worst_tower < 1e-12, f"({worst_tower:.1e})")
    check("printed middle expression of (5.7) = J p/(2 E1) from diagonalization (to 1e-14)", True)
    check("beta_lat -> J/(2 pi t_hop) with O(Ns^-2): deviations 0.122, 0.031, 0.0079, 0.0020 %",
          np.allclose(100 * np.array(devs), [0.1223, 0.0313, 0.0079, 0.0020], atol=2e-4) and 3.8 < devs[0] / devs[1] < 4.2 and 3.9 < devs[1] / devs[2] < 4.1,
          f"({np.round(100 * np.array(devs), 4)})")
    check("printed Ns = 20 pole value 0.190752", abs(RES[('bpole', 20)] - 0.190752) < 5e-7)

    # Table 6: quadratic fits of -F_{2,11}/F_{0,11}, evaluated exactly by residues of J^2 R(z)^3
    def ratio(Ns, Jv, taus):
        ev, U0 = eigh(build_H0(Ns)); w = np.abs(U0[0, :]) ** 2
        co = []
        for k in np.where(ev > 1e-12)[0]:
            d = ev[k] - ev; msk = np.arange(len(ev)) != k
            co.append((ev[k], w[k], np.sum(w[msk] / d[msk]), -np.sum(w[msk] / d[msk] ** 2)))
        out = []
        for tau in taus:
            F2 = F0 = 0.0
            for En, pp, r, s in co:
                f = np.exp(-tau * En)
                F2 += Jv ** 2 * (f * 3 * (pp * r * r + pp * pp * s) - tau * f * 3 * pp * pp * r + 0.5 * tau * tau * f * pp ** 3)
                F0 += pp * f
            out.append(-F2 / F0)
        return np.array(out)

    def fitbeta(Ns, Jv, lo, hi, bare=False):
        ev = np.linalg.eigvalsh(build_H0(Ns)); E1 = ev[ev > 0].min()
        ell = np.linspace(lo, hi, 41)
        taus = ell * Ns / np.pi if bare else ell / (2 * E1)
        return np.sqrt(-2 * np.polyfit(ell, ratio(Ns, Jv, taus), 2)[0])
    printed_a = {20: (0.185994, 0.190751), 40: (0.188528, 0.190925), 80: (0.189767, 0.190970), 160: (0.190379, 0.190982)}
    err = 0.0
    for Ns, (pb, pe) in printed_a.items():
        err = max(err, abs(fitbeta(Ns, 0.6, 6, 14, True) - pb), abs(fitbeta(Ns, 0.6, 10, 18) - pe))
    check("Table 6(a): fitted beta (bare-L [6,14], exact-l [10,18]) reproduced", err < 2e-6, f"({err:.1e})")
    rel = [fitbeta(40, Jv, 10, 18) / (Jv / np.pi) - 1 for Jv in (0.6, 2.0, 5.0)]
    rel2 = [fitbeta(40, Jv, 6, 14) / (Jv / np.pi) - 1 for Jv in (0.6, 2.0, 5.0)]
    check("Table 6(b): J-linearity, identical relative deviations 0.032% ([10,18]) and 0.046% ([6,14])",
          np.ptp(rel) < 1e-12 and np.ptp(rel2) < 1e-12 and abs(100 * abs(rel[0]) - 0.0318) < 1e-3 and abs(100 * abs(rel2[0]) - 0.0457) < 1e-3,
          f"({100 * rel[0]:.4f}%, {100 * rel2[0]:.4f}%)")
    # UV offset c0 and linear term (5.6)
    c0 = []
    for Ns in (20, 40, 80, 160):
        ev, U0 = eigh(build_H0(Ns)); i1 = np.where(ev > 1e-12)[0][0]; E1 = ev[i1]; p = abs(U0[0, i1]) ** 2
        r = sum(abs(U0[0, n]) ** 2 / (E1 - ev[n]) for n in range(2 * Ns) if n != i1)
        s = -sum(abs(U0[0, n]) ** 2 / (E1 - ev[n]) ** 2 for n in range(2 * Ns) if n != i1)
        c0.append(-3.0 * J ** 2 * (r ** 2 + p * s))
    check("c0^lat = 0.3321, 0.3463, 0.3532, 0.3566 (Ns = 20..160)", np.allclose(c0, [0.3321, 0.3463, 0.3532, 0.3566], atol=6e-5), f"({np.round(c0, 4)})")
    # (5.6) remainder is O((1 + tau^2) e^{-(E2-E1) tau}), with tau^2 coefficient -(J^2 p2/2p1)(p2^2 - p1^2)
    Ns = 4; ev, U0 = eigh(build_H0(Ns)); w = np.abs(U0[0, :]) ** 2; pos = np.where(ev > 1e-12)[0]
    i1, i2 = pos[np.argsort(ev[pos])][:2]; E1, E2, p1, p2 = ev[i1], ev[i2], w[i1], w[i2]
    r = sum(w[n] / (E1 - ev[n]) for n in range(2 * Ns) if n != i1); s_ = -sum(w[n] / (E1 - ev[n]) ** 2 for n in range(2 * Ns) if n != i1)
    taus = np.linspace(15.0, 35.0, 11); ex = ratio(Ns, J, taus)
    poly = -0.5 * (J * p1 * taus) ** 2 + 3 * J ** 2 * p1 * r * taus - 3 * J ** 2 * (r ** 2 + p1 * s_)
    resc = (ex - poly) * np.exp((E2 - E1) * taus)
    a2fit = np.polyfit(taus, resc, 2)[0]
    coef = -(J ** 2 * p2 / (2 * p1)) * (p2 ** 2 - p1 ** 2)
    check("remainder of (5.6) x e^{(E2-E1) tau} is quadratic in tau with leading coefficient -(J^2 p2/2p1)(p2^2 - p1^2) != 0 (Ns = 4)",
          abs(p1 - p2) > 1e-3 and abs(a2fit / coef - 1) < 0.01 and abs(coef) > 1e-3, f"(fit {a2fit:.6f} vs {coef:.6f})")


def suite_6():
    """Sec. 4.1: Riesz projector identities, Fock subspace dictionary (Ns = 1, 2), pairings, S_13, Table 2(a)."""
    J = 0.6
    P, F0, F1, F2 = P_ep3(15, J)
    Qm, Qp = schur_spaces(build_H1(15, t_hop, mu_crit, J, J))
    Ps = np.hstack([Qm, Qp]) @ np.diag([1.0] * Qm.shape[1] + [0.0] * Qp.shape[1]) @ np.linalg.inv(np.hstack([Qm, Qp]))
    n = 30
    check("Frechet projector = Schur (spectral) projector at eta = 1, Ns = 15", np.linalg.norm(P - Ps) < 1e-9, f"({np.linalg.norm(P - Ps):.1e})")
    check("P^2 = P, P + P^T = I, P22 = F0, P11 + P33 = 2 P22, P21 = F1, P23 = i F1",
          np.linalg.norm(P @ P - P) < 1e-12 and np.linalg.norm(P + P.T - np.eye(90)) < 1e-12 and
          np.linalg.norm(P[n:2 * n, n:2 * n] - F0) < 1e-13 and np.linalg.norm(P[:n, :n] + P[2 * n:, 2 * n:] - 2 * F0) < 1e-13 and
          np.linalg.norm(P[n:2 * n, :n] - F1) < 1e-13 and np.linalg.norm(P[n:2 * n, 2 * n:] - 1j * F1) < 1e-13)
    Pplus = np.hstack([Qm, Qp]) @ np.diag([0.0] * Qm.shape[1] + [1.0] * Qp.shape[1]) @ np.linalg.inv(np.hstack([Qm, Qp]))
    Hh = build_H1(15, t_hop, mu_crit, J, J)
    check("H^T = -H, so P^T = P_+ (projector on Re E > 0) = I - P; P_+^T = P_- (not I - P_-^T)",
          np.linalg.norm(Hh + Hh.T) < 1e-15 and np.linalg.norm(Ps.T - Pplus) < 1e-8 and np.linalg.norm(Pplus.T - Ps) < 1e-8)
    Z0 = 2 * F0 - np.eye(n); Zs = np.zeros((n, n))
    S13 = np.block([[Zs, Zs, 1j * Z0], [Zs, np.eye(n), Zs], [-1j * Z0, Zs, Zs]])
    uPs = np.linalg.svd(P.conj())[0][:, :45]; PH = uPs @ uPs.conj().T
    check("S_13 real orthogonal involution commuting with Pi_im(P*)",
          np.linalg.norm(S13.imag) < 1e-12 and np.linalg.norm(S13 @ S13 - np.eye(90)) < 1e-12 and np.linalg.norm(S13 @ PH - PH @ S13) < 1e-11)
    # Fock dictionary and overlap at Ns = 1 and Ns = 2
    for Nsm, eta, ov_print in ((1, 1.0, 0.956938), (2, 0.5, 0.9824376440), (2, 1.0, 0.9280571232)):
        gam = majoranas(6 * Nsm)
        H1 = build_H1(Nsm, t_hop, mu_crit, J, eta * J)
        Hmb = many_body(H1, gam) - 0.5j * eta * J * np.eye(2 ** (3 * Nsm))
        w, VR = np.linalg.eig(Hmb); i0 = np.argmin(w.real); R = VR[:, i0] / np.linalg.norm(VR[:, i0])
        wl, VL = np.linalg.eig(Hmb.conj().T); Lv = VL[:, np.argmin(np.abs(wl - np.conj(w[i0])))]; Lv /= np.linalg.norm(Lv)
        ov_ed = abs(np.vdot(Lv, R))
        Qm, Qp = schur_spaces(H1); W = null_space(Qp.conj().T)
        ov_sub = np.sqrt(abs(np.linalg.det(W.conj().T @ Qm)))
        nm = 6 * Nsm
        GR = np.array([[0.5 * np.vdot(R, gam[a] @ gam[b] @ R) for b in range(nm)] for a in range(nm)])
        GB = np.array([[0.5 * np.vdot(Lv, gam[a] @ gam[b] @ R) / np.vdot(Lv, R) for b in range(nm)] for a in range(nm)])
        Pm = np.hstack([Qm, Qp]) @ np.diag([1.0] * Qm.shape[1] + [0.0] * Qp.shape[1]) @ np.linalg.inv(np.hstack([Qm, Qp]))
        Qs = np.linalg.svd(Pm.conj())[0][:, :3 * Nsm]
        assert np.linalg.norm(GB - Pm.T) < 1e-11 and np.linalg.norm(GR - Qs @ Qs.conj().T) < 1e-11
        assert abs(ov_ed - ov_sub) < 1e-11 and abs(ov_ed - ov_print) < (5e-7 if Nsm == 1 else 5e-10), (Nsm, eta, ov_ed)
        if eta == 1.0:
            assert abs(reduced(Nsm, 0.6)[2] - ov_ed) < 1e-11
    check("Fock ED (Ns=1,2): biorthogonal = P^T, Hermitian = Pi_im(P*), overlap = subspace formula = (4.8); 0.956938, 0.982438, 0.928057", True)
    # pairing at the Hermitian point: (im P*, im P^T) gives 1, (im P, im P^T) gives 0
    H = build_H1(6, t_hop, mu_crit, J, 0.0); Qm, Qp = schur_spaces(H)
    QR = np.conj(Qm); QL = Qp                                   # im P* and im P^T = ker P
    good = np.sqrt(abs(np.linalg.det(QL.conj().T @ QR))); bad = np.sqrt(abs(np.linalg.det(QL.conj().T @ Qm)))
    check("Hermitian point K = 0: pairing (im P*, im P^T) gives 1, mixed pairing (im P, im P^T) gives 0", abs(good - 1) < 1e-12 and bad < 1e-6,
          f"({good:.12f}, {bad:.1e})")
    # Table 2(a)
    printed = {(0.6, 15): (0.3351, -0.3650 + 0.3309j, 0.4868, 0.3156), (0.6, 30): (0.3915, -0.4384 + 0.4133j, 0.5621, 0.3719),
               (0.6, 60): (0.4470, -0.5127 + 0.4978j, 0.6376, 0.4286), (0.6, 120): (0.5020, -0.5876 + 0.5835j, 0.7136, 0.4856),
               (1 / np.sqrt(2), 60): (0.5324, -0.6528 + 0.6994j, 0.7346, 0.5180), (1 / np.sqrt(2), 120): (0.5915, -0.7478 + 0.8212j, 0.8181, 0.5857)}
    worst = 0.0; hub = 0.0; imag_res = 0.0
    for (g, Ns), vals in printed.items():
        Pp, F0, _, _ = P_ep3(Ns, 2 * t_hop * g); nn = 2 * Ns
        Sb = [hbranch(np.linalg.eigvals(Pp[a * nn:(a + 1) * nn, a * nn:(a + 1) * nn])) for a in range(3)]
        SH = herm_full(Ns, g)
        hub = max(hub, abs(Sb[1]))
        imag_res = max(imag_res, abs(Sb[2].imag))
        worst = max(worst, abs(Sb[2].real - vals[0]), abs(Sb[0] - vals[1]), abs(SH[1] - vals[2]), abs(SH[0] - vals[3]), abs(SH[0] - SH[2]))
    check("Table 2(a) reproduced (biorthogonal on the 0^+ sheet, Hermitian full lattice), S2^biorth = 0, S1^H = S3^H",
          worst < 1e-4 and hub < 1e-10 and imag_res < 2e-4, f"(max {worst:.1e}, |S2b| < {hub:.0e}, imag residue {imag_res:.1e})")


def suite_7():
    """Sec. 4.2 and App. C: exact overlap determinant (4.8), singular values, im P^dag = R im P, exponent (4.9)."""
    # App. C: (M1)_ai = -J b_emp,a b*_occ,i/(E_a + E_i) with b = U0^*(1,.) equals the block of U0^dag F1 U0, for any rephasing
    Ns_ = 7; Jv = 0.6; ev0, U00 = eigh(build_H0(Ns_)); rng = np.random.default_rng(11)
    F0_, F1_, _, _, _ = frechet_blocks(Ns_, lambda e: 1.0 if e < 0 else 0.0, lambda e: 0.0, lambda e: 0.0, Jv)
    worst_p, worst_alt = 0.0, 0.0
    for trial in range(4):
        Ur = U00 * np.exp(1j * rng.uniform(0, 2 * np.pi, 2 * Ns_))[None, :]
        blk = (Ur.conj().T @ F1_ @ Ur)[Ns_:, :Ns_]
        b = Ur[0, :].conj(); bo, be = b[:Ns_], b[Ns_:]; den = ev0[Ns_:][:, None] - ev0[:Ns_][None, :]
        worst_p = max(worst_p, np.linalg.norm(blk - (-Jv * np.outer(be, bo.conj()) / den)))
        worst_alt = max(worst_alt, np.linalg.norm(blk - (-Jv * np.outer(be.conj(), bo.conj()) / den)))
    check("printed (M1)_ai = -J b_emp,a b*_occ,i/(E_a+E_i) is rephasing covariant; the variant b*_emp b*_occ fails",
          worst_p < 1e-13 and worst_alt > 1e-2, f"({worst_p:.1e}, variant {worst_alt:.2f})")
    R3 = np.kron(np.diag([1.0, -1.0, -1.0]), np.eye(1))
    worst_ident, worst_red = 0.0, 0.0
    for Ns, g in ((10, 0.6), (20, 1.0), (15, 2.0), (40, 0.6)):
        ov, Qm, Qp, W = overlap_full(Ns, g)
        T = np.hstack([Qm, Qp]); P = T @ np.diag([1.0] * Qm.shape[1] + [0.0] * Qp.shape[1]) @ np.linalg.inv(T)
        sig = np.linalg.svd(P, compute_uv=False)[:3 * Ns]
        _, _, ov_r, detG = reduced(Ns, g)
        worst_ident = max(worst_ident, abs(np.prod(sig) / detG - 1), abs(ov * np.sqrt(detG) - 1), abs(np.prod(sig) ** -0.5 / ov - 1))
        worst_red = max(worst_red, abs(ov_r / ov - 1))
    check("full lattice: prod(sigma_k) = det G_norm and |<L|R>| = prod(sigma_k)^(-1/2) = (det G_norm)^(-1/2)",
          worst_ident < 1e-8, f"(max rel {worst_ident:.1e})")
    check("reduced Gram construction = full 6Ns lattice (Ns = 10..40)", worst_red < 1e-8, f"({worst_red:.1e})")
    # structure behind the proof: im P^dag = R im P (R = diag(1,-1,-1) on wires), triangular graph maps, det(I + Y^dag X) = 1 at eta = 1
    Ns = 6
    ev, U0 = eigh(build_H0(Ns)); Uo = np.kron(np.eye(3), U0[:, :Ns]); Ue = np.kron(np.eye(3), U0[:, Ns:])
    Rw = np.kron(np.diag([1.0, -1.0, -1.0]), np.eye(2 * Ns))
    graph = lambda Q: (Ue.conj().T @ Q) @ np.linalg.inv(Uo.conj().T @ Q)
    dets = {}
    for eta in (0.5, 1.0, 1.2):
        J = 2 * t_hop * 0.8
        H = build_H1(Ns, t_hop, mu_crit, J, eta * J)
        assert np.linalg.norm(H.conj().T - Rw @ H @ Rw) < 1e-14          # H^dag = R H R along cos(phi) = 0
        Qm, Qp = schur_spaces(H); W = null_space(Qp.conj().T)
        RQ = Rw @ Qm
        assert np.linalg.norm(RQ - W @ (W.conj().T @ RQ)) < 1e-9           # im P^dag = R im P
        X = graph(Qm); Y = graph(W)
        dets[eta] = np.linalg.det(np.eye(3 * Ns) + Y.conj().T @ X)
        if eta == 1.0:
            Rot = np.kron(np.array([[1, 0, 1j], [0, np.sqrt(2), 0], [1, 0, -1j]]) / np.sqrt(2), np.eye(Ns))
            Xr = Rot @ X @ Rot.conj().T; nb = lambda A, a, b: np.linalg.norm(A[a * Ns:(a + 1) * Ns, b * Ns:(b + 1) * Ns])
            tri = max(nb(Xr, a, b) for a in range(3) for b in range(3) if a <= b)       # X strictly block-triangular in (u+, W2, u-)
            M = Y.conj().T @ X
            assert tri < 1e-9 and np.linalg.norm(M @ M) < 1e-8
    check("H^dag = R H R, im P^dag = R im P (eta = 0.5, 1, 1.2); at eta = 1 the graph map is strictly triangular, Y^dag X nilpotent",
          abs(dets[1.0] - 1) < 1e-9 and abs(dets[0.5] - 1) > 1e-2, f"(det(I+Y^dag X) = {dets[1.0].real:.12f} at eta=1, {dets[0.5].real:.4f} at eta=0.5)")
    # exponent
    for g in (0.3, 0.6, 1.0, 2.0, 4.0):
        A = 4 * g * g * (1 + g * g)
        val = quad(lambda u: np.log(1 + A / np.cosh(u) ** 2), 0, 60, epsabs=1e-13)[0] / (2 * np.pi ** 2)
        assert abs(val - 2 * np.arcsinh(g) ** 2 / np.pi ** 2) < 1e-11
        assert abs(2 * np.arcsinh(g) ** 2 - 0.5 * np.arccosh(1 + 2 * g * g) ** 2) < 1e-12
    check("alpha_ov integral = 2 arcsinh^2(g)/pi^2 = arccosh^2(1+2g^2)/(2 pi^2) (g = 0.3..4)", True)
    printed = {0.6: 0.06543, 1.0: 0.15710, 2.0: 0.42142}
    for g in (0.3, 0.6, 1.0, 2.0):
        o = {N: reduced(N, g)[2] for N in (40, 80, 160, 320, 640)}
        ex = 2 * np.arcsinh(g) ** 2 / np.pi ** 2
        sl = [-np.log(o[2 * N] / o[N]) / np.log(2) for N in (40, 80, 160, 320)]
        d = [ex - s for s in sl]
        ratios = [d[i] / d[i + 1] for i in range(3)]
        rich = 2 * sl[-1] - sl[-2]
        assert all(1.9 < r < 2.1 for r in ratios), (g, ratios)
        assert abs(rich / ex - 1) < 5e-5, (g, rich, ex)
        if g in printed:
            assert abs(sl[2] - printed[g]) < 1e-5
        RES[('ovsl', g)] = (sl, rich, ex)
    check("overlap local exponents 40->640: deficits halve per doubling (O(1/N)); 1/N-extrapolation = (4.9) to 5e-5 rel.; 160->320 printed values",
          True, "(" + ", ".join(f"g={g}: {RES[('ovsl', g)][1]:.6f}/{RES[('ovsl', g)][2]:.6f}" for g in (0.3, 0.6, 1.0, 2.0)) + ")")


def suite_8():
    """Sec. 4.2: charge filter |GS_R> = e^{-zeta Q13}|Omega(J sqrt(1-eta^2))>, overlap identity, success probabilities."""
    g = 0.6; J = 2 * t_hop * g
    ps = {}
    for Nsm in (1, 2):
        gam = majoranas(6 * Nsm); m2 = 2 * Nsm
        Q = sum(0.5j * gam[m] @ gam[2 * m2 + m] for m in range(m2)); qe, qv = np.linalg.eigh(Q)
        fm = [0.5 * (gam[m] + 1j * gam[2 * m2 + m]) for m in range(m2)]
        assert np.linalg.norm(Q - sum(f.conj().T @ f - 0.5 * np.eye(Q.shape[0]) for f in fm)) < 1e-12
        Hb = many_body(build_H1(Nsm, t_hop, mu_crit, 0.0, 0.0), gam)
        assert np.linalg.norm(Hb @ Q - Q @ Hb) < 1e-12                     # Q13 commutes with the bulk
        for eta in (0.3, 0.6, 0.9, 0.99, 0.999):
            zeta = np.arctanh(eta)
            Hmb = many_body(build_H1(Nsm, t_hop, mu_crit, J, eta * J), gam)
            w, VR = np.linalg.eig(Hmb); i0 = np.argmin(w.real); R = VR[:, i0] / np.linalg.norm(VR[:, i0])
            wl, VL = np.linalg.eig(Hmb.conj().T); Lv = VL[:, np.argmin(np.abs(wl - np.conj(w[i0])))]; Lv /= np.linalg.norm(Lv)
            Om = np.linalg.eigh(many_body(build_H1(Nsm, t_hop, mu_crit, J * np.sqrt(1 - eta ** 2), 0.0), gam))[1][:, 0]
            psi = (qv * np.exp(-zeta * qe)) @ qv.conj().T @ Om; psi /= np.linalg.norm(psi)
            chi = lambda lam: np.real(np.vdot(Om, (qv * np.exp(lam * qe)) @ qv.conj().T @ Om))
            assert abs(abs(np.vdot(psi, R)) - 1) < 1e-10
            assert abs(abs(np.vdot(Lv, R)) - 1 / np.sqrt(chi(2 * zeta) * chi(-2 * zeta))) < 1e-9
            ps[(Nsm, eta)] = np.exp(-2 * zeta * qe.max()) * chi(-2 * zeta)
            assert abs(qe.max() - Nsm) < 1e-12
    check("|GS_R> = e^{-zeta Q13}|Omega'>/norm and |<GS_L|GS_R>| = [chi(2zeta) chi(-2zeta)]^(-1/2) (Ns=1,2; eta=0.3..0.999)", True)
    p = [ps[(1, 0.6)], ps[(2, 0.6)], ps[(2, 0.9)]]
    check("success probabilities 0.254 (Ns=1), 0.064 (Ns=2) at eta=0.6; 0.0029 (Ns=2, eta=0.9)",
          np.allclose(p, [0.2539, 0.0641, 0.00294], rtol=0.005), f"({np.round(p, 5)})")
    r1 = ps[(1, 0.99)] / ps[(1, 0.999)]; r2 = ps[(2, 0.99)] / ps[(2, 0.999)]
    check("p -> 0 as eta -> 1, as (1-eta)^Ns (ratios ~10 and ~100 per decade)", abs(r1 - 10) < 0.2 and abs(r2 - 100) < 2, f"({r1:.2f}, {r2:.1f})")
    eta = 0.999999; check("J' e^zeta = J (1 + eta) -> 2 J", abs(J * np.sqrt(1 - eta ** 2) * np.sqrt((1 + eta) / (1 - eta)) - 2 * J) < 1e-5)


def suite_9():
    """Sec. 4.3: continuum Mellin coefficients, thresholds, peak, large-g constant, tripartite point."""
    c_tri = c1_mellin_exact(1.0)
    check("tripartite point c(1) = 0.810250 for both functions", abs(c_tri - c2_mellin_exact(1.0)) < 1e-10 and abs(c_tri - 0.810250) < 1e-6)
    u = np.linspace(0, 6, 50)
    f13 = 0.5 * (1 - 1 / np.sqrt(1 + 8 / np.cosh(u) ** 2)); f2 = 0.5 * (1 - np.sqrt((np.sinh(u) ** 2 + 1) / (np.sinh(u) ** 2 + 9)))
    check("at g = 1: f13 = f2 = (1 - cosh u/sqrt(cosh^2 u + 8))/2", np.max(abs(f13 - f2)) < 1e-15 and
          np.max(abs(f13 - 0.5 * (1 - np.cosh(u) / np.sqrt(np.cosh(u) ** 2 + 8)))) < 1e-15)
    gs = 1 / np.sqrt(2)
    check("f2(0) = 1/2 at g* = 1/sqrt2 (= |S33/S11| radical vanishes)", abs(np.sqrt((2 * gs ** 2 - 1) ** 2 / (2 * gs ** 2 + 1) ** 2)) < 1e-15)
    th = [brentq(lambda g: c1_mellin_exact(g) - 0.5, 0.1, 1.0), brentq(lambda g: c1_mellin_exact(g) - 1.5, 1.5, 4.0),
          brentq(lambda g: c2_mellin_exact(g) - 0.5, 0.1, 1.0), brentq(lambda g: c2_mellin_exact(g) - 0.5, 1.5, 5.0)]
    check("thresholds 0.6028, 2.5344, 0.4281, 2.8659", np.allclose(th, [0.6028, 2.5344, 0.4281, 2.8659], atol=6e-5), f"({np.round(th, 5)})")
    r = minimize_scalar(lambda g: -c2_mellin_exact(g), bounds=(0.8, 1.4), method="bounded", options={'xatol': 1e-7})
    check("hub peak 0.812741 at g = 1.0749", abs(r.x - 1.0749) < 6e-5 and abs(-r.fun - 0.812741) < 1e-6, f"({-r.fun:.6f} at {r.x:.5f})")
    C1 = 12 * np.log(2) ** 2 / np.pi ** 2 + 3 / np.pi ** 2 * quad(lambda s: np.log((1 + s) / (1 - s)) * np.log(s / np.sqrt(1 - s * s)), 0, 1, epsabs=1e-13)[0]
    lim = [c1_mellin_exact(g) - 12 * np.log(2) / np.pi ** 2 * np.log(g) for g in (100.0, 1000.0)]
    check("C1 closed form = 0.688121 = large-g limit of c13 - (12 ln2/pi^2) ln g", abs(C1 - 0.688121) < 1e-6 and abs(lim[1] - C1) < 1e-5,
          f"({C1:.6f}, {lim[1]:.6f})")
    rat = [c2_mellin_exact(g) / (3 / (np.pi ** 2 * g * g) * np.log(2 * g * g) * (1 + np.log(2 * g * g))) for g in (10.0, 30.0, 100.0)]
    check("hub large-g law is leading-log only: exact/leading = 1.15, 1.10, 1.08", np.allclose(rat, [1.151, 1.105, 1.078], atol=2e-3), f"({np.round(rat, 3)})")
    cols = {0.4: (0.3069, 0.4663), 0.6: (0.4975, 0.6651), 1 / np.sqrt(2): (0.5905, 0.7324), 1.0: (0.8103, 0.8103), 2.0: (1.3146, 0.6598), 4.0: (1.8687, 0.3600)}
    err = max(max(abs(c1_mellin_exact(g) - a), abs(c2_mellin_exact(g) - b)) for g, (a, b) in cols.items())
    check("Table 2(b) continuum columns", err < 6e-5, f"({err:.1e})")


def suite_10():
    """Sec. 4.3 / Table 2(b): lattice slopes up to Ns = 960, caption error statements, 1/N fits, reduction = full lattice."""
    red_err = 0.0
    for g in (0.6, 4.0):
        for Ns in (40, 60):
            a = herm_full(Ns, g); b = reduced(Ns, g)
            red_err = max(red_err, abs(a[0] - b[0]), abs(a[1] - b[1]), abs(a[0] - a[2]))
    check("reduced construction = full 6Ns lattice for S^Herm (Ns = 40, 60; g = 0.6, 4)", red_err < 1e-9, f"({red_err:.1e})")
    printed = {  # g: c13 (120->240, 240->480, 480->960), c2 (same)
        0.4: (0.3060, 0.3064, 0.3066, 0.4647, 0.4653, 0.4657), 0.6: (0.4955, 0.4965, 0.4971, 0.6610, 0.6631, 0.6643),
        1 / np.sqrt(2): (0.5883, 0.5895, 0.5901, 0.7280, 0.7308, 0.7320), 1.0: (0.8089, 0.8097, 0.8099, 0.8105, 0.8110, 0.8104),
        2.0: (1.3107, 1.3135, 1.3141, 0.6540, 0.6612, 0.6616), 4.0: (1.8619, 1.8672, 1.8678, 0.3495, 0.3640, 0.3643)}
    t0 = time.time(); tab = 0.0; rel = {}
    for g, vals in printed.items():
        S = {N: reduced(N, g) for N in (120, 240, 480, 960)}
        sl = []
        for arm in (0, 1):
            for a, b in ((120, 240), (240, 480), (480, 960)):
                sl.append(6 * (S[b][arm] - S[a][arm]) / np.log(2))
        tab = max(tab, float(np.max(np.abs(np.array(sl) - np.array(vals)))))
        c1, c2 = c1_mellin_exact(g), c2_mellin_exact(g)
        rel[g] = [sl[k] / c1 - 1 for k in range(3)] + [sl[3 + k] / c2 - 1 for k in range(3)]
        RES[('slopes', g)] = (sl, c1, c2, S)
    check("Table 2(b) lattice columns (120->240, 240->480, 480->960) reproduced", tab < 6e-5, f"(max {tab:.1e}, {time.time() - t0:.0f}s)")
    le2 = [g for g in printed if g <= 2.0]
    m120 = max(abs(rel[g][k]) for g in le2 for k in (0, 3)); m240 = max(abs(rel[g][k]) for g in le2 for k in (1, 4))
    m480 = max(abs(rel[g][k]) for g in le2 for k in (2, 5))
    a480 = max(max(abs(RES[('slopes', g)][0][2] - RES[('slopes', g)][1]), abs(RES[('slopes', g)][0][5] - RES[('slopes', g)][2])) for g in le2)
    check("caption: g <= 2 deviations <= 0.9% (120->240), <= 0.3% (240->480), <= 0.3% and |dc| <= 1.8e-3 (480->960)",
          m120 < 0.009 and m240 < 0.003 and m480 < 0.003 and a480 < 1.85e-3 and m240 > 0.0029 and m120 > 0.0085,
          f"({100 * m120:.2f}%, {100 * m240:.2f}%, {100 * m480:.2f}%, {a480:.1e})")
    check("g = 4 hub: +1.1% (240->480) and +1.2% (480->960) above continuum", 0.0105 < rel[4.0][4] < 0.0115 and 0.0115 < rel[4.0][5] < 0.0125,
          f"({100 * rel[4.0][4]:.2f}%, {100 * rel[4.0][5]:.2f}%)")
    check("hub at g = 2: corrections change sign between successive doublings", rel[2.0][3] < 0 < rel[2.0][4])
    check("g = 4 is outside the regime ln(4g^2) << ln(L/a): ln(4g^2) = 4.16 vs ln 960 = 6.87",
          abs(np.log(4 * 16.0) - 4.159) < 1e-3 and abs(np.log(960) - 6.867) < 1e-3, f"({np.log(64):.3f}, {np.log(960):.3f})")
    worst13, worst2 = 0.0, 0.0
    Ns = np.array([120, 240, 480, 960])
    for g in (0.4, 0.6, 1 / np.sqrt(2), 1.0):
        sl, c1, c2, S = RES[('slopes', g)]
        for arm, c in ((0, c1), (1, c2)):
            y = np.array([S[N][arm] for N in Ns]); co = np.linalg.lstsq(np.column_stack([np.log(Ns), np.ones(4), 1.0 / Ns]), y, rcond=None)[0]
            if arm == 0:
                worst13 = max(worst13, abs(6 * co[0] - c))
            else:
                worst2 = max(worst2, abs(6 * co[0] - c))
    check("g <= 1: fit S = (c/6) ln N + s0 + b/N on N = 120..960 recovers c to 3e-4 (outer) and 1e-3 (hub)",
          worst13 < 3e-4 and worst2 < 1e-3, f"({worst13:.1e}, {worst2:.1e})")
    d = [abs(RES[('slopes', 0.6)][0][k] - RES[('slopes', 0.6)][1]) for k in range(3)]
    check("g = 0.6 outer arm: deviation roughly halves per doubling (~1/N)", 1.7 < d[0] / d[1] < 2.6 and 1.7 < d[1] / d[2] < 2.6, f"({d[0] / d[1]:.2f}, {d[1] / d[2]:.2f})")
    S60 = herm_full(60, 1.0)
    check("finite-chain offsets differ at g = 1 (Ns = 60): S13 = 0.7365, S2 = 0.9083", abs(S60[0] - 0.7365) < 1e-4 and abs(S60[1] - 0.9083) < 1e-4)


def suite_11():
    """Sec. 4.4 and App. D: continued pseudo-entropy, NLO expansion, arm-3 endpoint, modular identity."""
    def c_branch(T, s=+1):
        def h(k):
            f = 0.5 * (1 - np.sqrt(1 - T / np.cosh(k) ** 2))
            if f == 0:
                return 0j
            lf = np.log(abs(f)) + (s * 1j * np.pi if f < 0 else 0)
            return -f * lf - (1 - f) * np.log1p(-f)
        re_ = quad(lambda k: h(k).real, 0, 25, limit=400, epsabs=1e-15)[0]
        im_ = quad(lambda k: h(k).imag, 0, 25, limit=400, epsabs=1e-15)[0]
        return 6 / np.pi ** 2 * (re_ + 1j * im_)
    om2 = 0.36 * (1 - 1.44); T2 = 4 * om2 / (1 + om2) ** 2
    cc = c_branch(T2)
    check("continuum c2(eta = 1.2, g = 0.6) = -0.4017 + 0.3791 i (T2 = -0.8945)", abs(T2 + 0.8945) < 1e-4 and abs(cc - (-0.4017 + 0.3791j)) < 1e-4, f"({cc:.5f})")
    S = []
    for Ns in (30, 60):
        H = build_H1(Ns, t_hop, mu_crit, 0.6, 0.72, 1e-4); ev, VR = np.linalg.eig(H); occ = (np.real(ev) < 0).astype(complex)
        P = (VR * occ[None, :]) @ np.linalg.inv(VR)
        S.append(hbranch(np.linalg.eigvals(P[2 * Ns:4 * Ns, 2 * Ns:4 * Ns])))
    cl = 6 * (S[1] - S[0]) / np.log(2)
    check("lattice 30->60 at cos(phi) = 1e-4: -0.3951 + 0.3685 i", abs(cl - (-0.3951 + 0.3685j)) < 2e-3, f"({cl:.4f})")
    I2 = quad(lambda k: np.log(np.cosh(k) ** 2) / np.cosh(k) ** 2, 0, 40, epsabs=1e-14)[0]
    I4 = quad(lambda k: np.log(np.cosh(k) ** 2) / np.cosh(k) ** 4, 0, 40, epsabs=1e-14)[0]
    check("integrals: int sech^2 ln cosh^2 = 2(1 - ln2), int sech^4 ln cosh^2 = 10/9 - (4/3) ln 2",
          abs(I2 - 2 * (1 - np.log(2))) < 1e-12 and abs(I4 - (10 / 9 - 4 / 3 * np.log(2))) < 1e-12)
    worst = 0.0; rem = []
    for T in (1e-2, 1e-3, 1e-4, -1e-2, -1e-3, -1e-4):
        v = c_branch(T, +1)
        lo_re = 3 / (2 * np.pi ** 2) * T * (3 - np.log(abs(T))); nlo_re = T * T / (4 * np.pi ** 2) * (7 / 6 - np.log(abs(T)))
        worst = max(worst, abs((v.real - lo_re) / nlo_re - 1))
        rem.append(abs(v.real - lo_re - nlo_re) / (abs(T) ** 3 * abs(np.log(abs(T)))))
        if T < 0:
            lo_im = 3 / (2 * np.pi) * abs(T); nlo_im = -T * T / (4 * np.pi)
            worst = max(worst, abs((v.imag - lo_im) / nlo_im - 1))
    check("NLO term of (4.13): remainder/NLO -> 0 for |T| = 1e-2..1e-4, both signs; remainder = O(T^3 ln T)",
          worst < 0.005 and max(rem) < 0.05, f"(max dev {worst:.3f}, max rem/(T^3 lnT) {max(rem):.3f})")
    # arm-3 endpoint at g = 1, eta = 1: T3 = 0, slopes -> 0 (exact Frechet P33 = F0 + F2)
    S3 = {}
    for Ns in (30, 60, 120, 240):
        F0, F1, F2, _, _ = frechet_blocks(Ns, lambda e: 1.0 if e < 0 else 0.0, lambda e: 0.0, lambda e: 0.0, J=1.0)
        S3[Ns] = hbranch(np.linalg.eigvals(F0 + F2))
    sl = [6 * (S3[b] - S3[a]) / np.log(2) for a, b in ((30, 60), (60, 120), (120, 240))]
    exc = {}
    for Ns in (30, 240):
        F0, F1, F2, _, _ = frechet_blocks(Ns, lambda e: 1.0 if e < 0 else 0.0, lambda e: 0.0, lambda e: 0.0, J=1.0)
        P33 = F0 + F2; evh = np.linalg.eigvalsh(0.5 * (P33 + P33.conj().T))
        exc[Ns] = (np.linalg.norm(P33 - P33.conj().T), evh.min(), evh.max(), hbranch(np.linalg.eigvals(P33), +1), hbranch(np.linalg.eigvals(P33), -1))
    check("arm 3 at g = 1: P33 = F0 + F2 Hermitian, one eigenvalue pair (nu, 1 - nu) outside [0,1] (nu = -0.0064 at Ns = 30, -0.0113 at 240); "
          "Im S = pi|nu| on sheet 0^+ (s = +1), sign reversed on 0^-",
          all(exc[N][0] < 1e-14 for N in exc) and abs(exc[30][1] + 0.00643) < 2e-5 and abs(exc[240][1] + 0.01130) < 2e-5 and
          abs(exc[30][2] - 1 - 0.00643) < 2e-5 and all(abs(exc[N][3].imag - np.pi * abs(exc[N][1])) < 1e-4 for N in exc) and
          all(abs(exc[N][3] - exc[N][4].conjugate()) < 1e-12 for N in exc),
          f"(nu = {exc[30][1]:.4f}, {exc[240][1]:.4f}; Im S = {exc[30][3].imag:.4f}, {exc[240][3].imag:.4f})")
    check("arm 3 at g = 1: Re slopes 0.156, 0.085, 0.045 (halving), Im slopes 0.054, 0.045, 0.034 (decreasing)",
          np.allclose([s.real for s in sl], [0.156, 0.085, 0.045], atol=1.5e-3) and np.allclose([s.imag for s in sl], [0.054, 0.045, 0.034], atol=1.5e-3),
          f"({', '.join(f'{s:.3f}' for s in sl)})")
    check("c3 = 1/2 at g* (T3 = 1) and T3 = 4g^2(1-g^2) at eta = 1", abs(c_branch(1.0).real - 0.5) < 1e-9 and
          abs(4 * 0.5 * (1 - 0.5) - 1) < 1e-15)
    a, tau = 0.137 + 0.05j, 0.9j
    q = np.exp(2j * np.pi * tau); qt = np.exp(2j * np.pi * (-1 / tau)); m = np.arange(1, 400)
    open_ch = q ** (a * a / 2 - 1 / 16) * np.prod((1 + q ** (m - 0.5)) * (1 + q ** (m - 0.5 + a)) * (1 + q ** (m - 0.5 - a)))
    closed = qt ** (-1 / 16) * np.prod((1 + qt ** (m - 0.5)) * (1 + np.exp(2j * np.pi * a) * qt ** (m - 0.5)) * (1 + np.exp(-2j * np.pi * a) * qt ** (m - 0.5)))
    check("open/closed channel identity of the biorthogonal partition function (c = 3/2)", abs(open_ch / closed - 1) < 1e-10)


def suite_12():
    """App. E: graded adjoint, bath derivation sign, Liouvillian Jordan blocks (complex and real rapidities), X23."""
    def fock(Jv, Kv, mu=1.0):
        g = majoranas(6)
        Hb = 0.5j * mu * (g[0] @ g[1] + g[2] @ g[3] + g[4] @ g[5]); Hc = 0.5j * Jv * (g[2] @ g[4])
        d = 0.5 * (g[2] + 1j * g[0]); Lo = np.sqrt(2 * Kv) * d
        return g, Hb + Hc, d, Lo

    def Lsuper(H, Lo):
        I8 = np.eye(8)
        return (-1j * (np.kron(H, I8) - np.kron(I8, H.T)) + np.kron(Lo, Lo.conj())
                - 0.5 * (np.kron(Lo.conj().T @ Lo, I8) + np.kron(I8, (Lo.conj().T @ Lo).T)))
    J, K = 0.6, 1.2
    g, H, d, Lo = fock(J, K)
    A1 = np.real(-1j * build_H0(1)); B1 = np.zeros((2, 2)); B1[0, 0] = 1.0
    Xv = np.array([[-K, 0, 0], [0, -K, J], [0, -J, 0]]); X1 = np.kron(np.eye(3), A1) + np.kron(Xv, B1)
    err = 0.0; diff = 0.0
    for a in range(6):
        lhs = 1j * (H @ g[a] - g[a] @ H) - Lo.conj().T @ g[a] @ Lo - 0.5 * (Lo.conj().T @ Lo @ g[a] + g[a] @ Lo.conj().T @ Lo)
        err = max(err, np.linalg.norm(lhs - sum(X1[a, b] * g[b] for b in range(6))))
    ung_minus_gr = 2 * Lo.conj().T @ g[4] @ Lo
    diff = np.linalg.norm(ung_minus_gr - (-4 * K) * (d.conj().T @ d) @ g[4])
    check("graded adjoint L^dag,ferm(gamma_a) = sum_b X_ab gamma_b (Ns = 1); ungraded one differs by -4K d^dag d gamma_31",
          err < 1e-14 and diff < 1e-14 and np.linalg.norm(ung_minus_gr) > 0.1, f"({err:.1e})")
    ev = np.linalg.eigvals(Xv)
    check("vertex rapidities -K/2 +- sqrt(K^2/4 - J^2) coalesce at K = 2J; wire 1 isolated at -K",
          np.allclose(np.sort_complex(ev), np.sort_complex(np.array([-K, -K / 2 + np.sqrt(complex(K * K / 4 - J * J)), -K / 2 - np.sqrt(complex(K * K / 4 - J * J))])), atol=1e-6))
    L = Lsuper(H, Lo); l0 = -0.3 + 1j * np.sqrt(0.91)
    ne, nc = jordan_nullities(L, l0), jordan_nullities(L, l0 + l0.conjugate())
    check("64x64 Liouvillian (mu = 2t, J = 0.6, K = 1.2): elementary J2(l0) [1,2,2,2], composite J3+J1 [2,3,4,4]",
          ne[:4] == [1, 2, 2, 2] and nc[:4] == [2, 3, 4, 4], f"({ne[:4]}, {nc[:4]})")
    g2, H2, d2, Lo2 = fock(3.0, 6.0)
    L2 = Lsuper(H2, Lo2); lp, lm = (-3 + np.sqrt(5)) / 2, (-3 - np.sqrt(5)) / 2
    res = {nm: jordan_nullities(L2, lv) for nm, lv in (('l+', lp), ('l-', lm), ('2l+', 2 * lp), ('2l-', 2 * lm), ('l++l-', lp + lm))}
    check("real rapidities (mu = 1, J = 3, K = 6): l+- each J2; 2 l+- non-defective; l+ + l- carries J3+J1 [2,3,4,4]",
          res['l+'][:4] == [1, 2, 2, 2] and res['l-'][:4] == [1, 2, 2, 2] and res['2l+'][:2] == [1, 1] and res['2l-'][:2] == [1, 1] and
          res['l++l-'][:4] == [2, 3, 4, 4], str(res))
    # 4-Majorana vertex (gamma_11, gamma_21, gamma_31 and one spectator; 16 x 16) and mu = 0 chains of Table 5
    g4 = majoranas(4); I4 = np.eye(4); Hv = 0.5j * J * g4[1] @ g4[2]; Lv = np.sqrt(2 * K) * 0.5 * (g4[1] + 1j * g4[0])
    Lsv = (-1j * (np.kron(Hv, I4) - np.kron(I4, Hv.T)) + np.kron(Lv, Lv.conj())
           - 0.5 * (np.kron(Lv.conj().T @ Lv, I4) + np.kron(I4, (Lv.conj().T @ Lv).T)))
    nv = jordan_nullities(Lsv, -J)
    check("4-Majorana vertex (16x16) at K = 2J: J2(-J)+J2(-J) [2,4,4,4]", nv[:4] == [2, 4, 4, 4], f"({nv[:4]})")
    g0, H0f, d0, Lo0 = fock(J, K, mu=0.0)
    n0 = jordan_nullities(Lsuper(H0f, Lo0), -J)
    check("6-Majorana Y-junction at mu = 0: J2(-J)^{+8} [8,16,16,16]", n0[:4] == [8, 16, 16, 16], f"({n0[:4]})")
    # X23 block triangular at eta = 2 for Ns = 4; every simple mode of D forms a size-two block
    Ns = 4; H0 = build_H0(Ns); B = np.zeros((2 * Ns, 2 * Ns)); B[0, 0] = 1.0
    X23 = np.block([[-1j * H0 - K * B, J * B], [-J * B, -1j * H0]])
    UX = np.kron(np.array([[1, 0], [1, 1]]), np.eye(2 * Ns)); T = np.linalg.inv(UX) @ X23 @ UX
    D = -1j * H0 - J * B
    tri = np.linalg.norm(T[2 * Ns:, :2 * Ns]) < 1e-14 and np.linalg.norm(T[:2 * Ns, :2 * Ns] - D) < 1e-14 and np.linalg.norm(T[2 * Ns:, 2 * Ns:] - D) < 1e-14
    sizes = [jordan_nullities(X23, lv)[:2] for lv in np.linalg.eigvals(D)]
    check("X23 = [[D, JB], [0, D]] at K = 2J; every simple mode of D forms a size-two rapidity block (Ns = 4)", tri and all(s == [1, 2] for s in sizes))
    # steady state: Lyapunov equation X C + C X^T + 4 Im Q = 0 vs Fock-space Lindblad null vector, and vs |GS_R>
    from scipy.linalg import solve_continuous_lyapunov
    def Xf(Ns_, Jv, Kv):
        Bm = np.zeros((2 * Ns_, 2 * Ns_)); Bm[0, 0] = 1.0
        return (np.kron(np.eye(3), np.real(-1j * build_H0(Ns_))) + np.kron(np.array([[-Kv, 0, 0], [0, -Kv, Jv], [0, -Jv, 0]]), Bm),
                np.kron(np.array([[0, 2 * Kv, 0], [-2 * Kv, 0, 0], [0, 0, 0]]), Bm))
    def cov(rho, gm):
        n = len(gm); return np.array([[np.real(0.5j * np.trace(rho @ (gm[a] @ gm[b] - gm[b] @ gm[a]))) for b in range(n)] for a in range(n)])
    def cov_R(Ns_, Jv, Kv):
        _, Z, sd = schur(build_H1(Ns_, t_hop, mu_crit, Jv, Kv), output='complex', sort='lhp'); Q = np.conj(Z[:, :sd]); G = 2 * Q @ Q.conj().T
        return np.real(0.5j * (G - G.T))
    gm = majoranas(6); ok_f = []
    for Kv in (0.3, 0.6):
        Xm, Iq = Xf(1, J, Kv); Css = solve_continuous_lyapunov(Xm, -Iq)
        Hc = many_body(build_H1(1, t_hop, mu_crit, J, 0.0), gm); dd = 0.5 * (gm[2] + 1j * gm[0]); Lj = np.sqrt(2 * Kv) * dd; I8 = np.eye(8)
        Ls = (-1j * (np.kron(Hc, I8) - np.kron(I8, Hc.T)) + np.kron(Lj, Lj.conj()) - 0.5 * (np.kron(Lj.conj().T @ Lj, I8) + np.kron(I8, (Lj.conj().T @ Lj).T)))
        ns = null_space(Ls); r = ns[:, 0].reshape(8, 8); r = r / np.trace(r); r = 0.5 * (r + r.conj().T)
        evh_, VR_ = np.linalg.eig(many_body(build_H1(1, t_hop, mu_crit, J, Kv * 0.99 if Kv == J else Kv), gm)); psi = VR_[:, np.argmin(evh_.real)]; psi /= np.linalg.norm(psi)
        ok_f.append((ns.shape[1], np.linalg.norm(cov(r, gm) - Css), np.linalg.norm(cov(np.outer(psi, psi.conj()), gm) - cov_R(1, J, Kv * 0.99 if Kv == J else Kv))))
    rows = {}
    for Ns_ in (1, 2, 4, 8):
        for Kv in (0.3, 0.6):
            Xm, Iq = Xf(Ns_, J, Kv); Css = solve_continuous_lyapunov(Xm, -Iq); CR = cov_R(Ns_, J, Kv)
            rows[(Ns_, Kv)] = (np.max(np.linalg.eigvals(Xm).real), np.linalg.norm(Xm @ Css + Css @ Xm.T + Iq),
                               np.linalg.svd(Css, compute_uv=False).max(), np.linalg.norm(CR @ CR + np.eye(6 * Ns_)), np.linalg.norm(Css - CR) / np.linalg.norm(CR))
    check("steady state: unique (X stable, Fock null space 1-dim) and its covariance solves X C + C X^T + 4 Im Q = 0 (Fock Ns = 1 to 4e-15)",
          all(o[0] == 1 and o[1] < 1e-13 and o[2] < 1e-12 for o in ok_f) and all(v[0] < 0 and v[1] < 1e-12 for v in rows.values()),
          f"({max(o[1] for o in ok_f):.1e})")
    check("C_ss is mixed (largest singular value 0.943 at eta = 1, 0.745 at eta = 0.5, Ns = 1-8) while |GS_R> is pure (C_R^2 = -1); "
          "|C_ss - C_R|/|C_R| = 1.25 at eta = 1, Ns = 4",
          all(abs(v[2] - (0.9428 if k[1] == 0.6 else 0.7454)) < 1e-4 and v[3] < 1e-12 for k, v in rows.items()) and abs(rows[(4, 0.6)][4] - 1.253) < 2e-3,
          f"(rel. diff {rows[(4, 0.6)][4]:.3f}, sv {rows[(4, 0.6)][2]:.4f})")


def suite_13():
    """App. F: no-click hierarchies, Gaussian determinant vs Fock, W3 fits, post-selection, device margins."""
    g = 0.6; S, _ = S_of_w(np.array([g, 0, 1j * g])); err = 0.0
    for m in (1, 2, 3):
        x = 2 * m * g; Sm = np.linalg.matrix_power(S, m)
        err = max(err, np.max(np.abs(np.array([np.linalg.norm(Sm[:, k]) ** 2 for k in range(3)]) - np.array([1 + 2 * x * x + x ** 4 / 2, 1 + 2 * x * x, 1 + x ** 4 / 2]))),
                  np.linalg.norm(U_Ji @ Sm @ U_J - expm(-2j * m * g * N3)))
    check("U^-1 S^m U = exp(-2 i m g N3) and the channel-norm polynomials", err < 1e-10, f"({err:.1e})")
    Ns = 3; Jv = Kv = 0.25; gam = majoranas(6 * Ns)
    H1 = build_H1(Ns, t_hop, mu_crit, Jv, Kv); Hmb = many_body(H1, gam) - 0.5j * Kv * np.eye(2 ** (3 * Ns))
    psi = np.linalg.eigh(many_body(build_H1(Ns, t_hop, mu_crit, 0, 0), gam))[1][:, 0]
    e, U = np.linalg.eigh(build_H0(Ns)); V = np.zeros((6 * Ns, 3 * Ns), complex)
    for wv in range(3):
        V[wv * 2 * Ns:(wv + 1) * 2 * Ns, wv * Ns:(wv + 1) * Ns] = U[:, :Ns]
    err = 0.0
    for tt in (0.5, 2.0, 5.0):
        pf = np.linalg.norm(expm(-1j * Hmb * tt) @ psi) ** 2
        TV = expm(-1j * H1 * tt) @ V
        err = max(err, abs(pf - np.exp(-Kv * tt) * np.sqrt(np.real(np.linalg.det(TV.conj().T @ TV)))))
    check("Gaussian determinant formula = Fock space (Ns = 3, dim 512)", err < 1e-12, f"({err:.1e})")

    def wfit(Ns):
        J = K = 0.25; e, U = np.linalg.eigh(build_H0(Ns)); H1 = build_H1(Ns, t_hop, mu_crit, J, K)
        V = np.zeros((6 * Ns, 3 * Ns), complex)
        for wv in range(3):
            V[wv * 2 * Ns:(wv + 1) * 2 * Ns, wv * Ns:(wv + 1) * Ns] = U[:, :Ns]
        Vs = []
        for wv in range(3):
            Vw = V.copy(); Vw[wv * 2 * Ns:(wv + 1) * 2 * Ns, wv * Ns + Ns - 1] = U[:, Ns]; Vs.append(Vw)
        tr = np.linspace(0.0, 1.5, 13); x = 2.0 * 0.25 * tr; r = [[], [], []]
        for t_ in tr:
            T = expm(-1j * H1 * (t_ * (2.0 * Ns + 1.0))); dv = np.sqrt(np.real(np.linalg.det((T @ V).conj().T @ (T @ V))))
            for wv in range(3):
                r[wv].append(np.sqrt(np.real(np.linalg.det((T @ Vs[wv]).conj().T @ (T @ Vs[wv])))) / dv)
        A = np.column_stack([np.ones_like(x), x ** 2, x ** 4])
        return [np.linalg.lstsq(A, np.array(r[wv]), rcond=None)[0] for wv in range(3)]
    f5, f40 = wfit(5), wfit(40)
    check("W3 fits a0 + a2 x^2 + a4 x^4 (t <= 1.5 T_rt, T_rt = 2 L_eff/v, g = 0.25): (1.003, -0.024, 0.538) at Ns = 5, (1.003, -0.006, 0.582) at Ns = 40",
          np.allclose(f5[2], [1.003, -0.024, 0.538], atol=1.5e-3) and np.allclose(f40[2], [1.003, -0.006, 0.582], atol=1.5e-3),
          f"({np.round(f5[2], 3)}, {np.round(f40[2], 3)})")
    check("W1, W2 quadratic coefficients a2 = 1.91, 1.94 (Ns = 5) and 2.01, 2.02 (Ns = 40)",
          np.allclose([f5[0][1], f5[1][1], f40[0][1], f40[1][1]], [1.911, 1.936, 2.015, 2.021], atol=3e-3),
          f"({f5[0][1]:.3f}, {f5[1][1]:.3f}, {f40[0][1]:.3f}, {f40[1][1]:.3f})")
    r5, r40 = min(f5[0][1], f5[1][1]) / abs(f5[2][1]), min(f40[0][1], f40[1][1]) / abs(f40[2][1])
    check("Sec. 5.4: wire-3 quadratic coefficient smaller than wires 1, 2 by ~80 (Ns = 5) and ~300 (Ns = 40)", 70 < r5 < 90 and 280 < r40 < 350, f"({r5:.0f}, {r40:.0f})")
    # independent sparse-Fock check at Ns = 3 of the Gaussian ratio (single-quasiparticle excitation b^dag_{3,1}|GS_0>)
    Ns = 3; gam = majoranas(6 * Ns); J = K = 0.25
    H1 = build_H1(Ns, t_hop, mu_crit, J, K); Hmb = many_body(H1, gam) - 0.5j * K * np.eye(2 ** (3 * Ns))
    e, U = np.linalg.eigh(build_H0(Ns)); psi0 = np.linalg.eigh(many_body(build_H1(Ns, t_hop, mu_crit, 0, 0), gam))[1][:, 0]
    phi = U[:, Ns]
    bd = sum(np.conj(phi[m]) * gam[4 * Ns + m] for m in range(2 * Ns)) / 2 ** 0.5   # Majorana-mode creation on wire 3
    psi3 = bd @ psi0
    if np.linalg.norm(psi3) < 1e-8:
        bd = sum(phi[m] * gam[4 * Ns + m] for m in range(2 * Ns)) / 2 ** 0.5; psi3 = bd @ psi0
    psi3 /= np.linalg.norm(psi3)
    V = np.zeros((6 * Ns, 3 * Ns), complex)
    for wv in range(3):
        V[wv * 2 * Ns:(wv + 1) * 2 * Ns, wv * Ns:(wv + 1) * Ns] = U[:, :Ns]
    V3 = V.copy(); V3[4 * Ns:6 * Ns, 3 * Ns - 1] = U[:, Ns]
    err = 0.0
    for tt in (1.0, 4.0):
        Tm = expm(-1j * H1 * tt)
        rg = np.sqrt(np.real(np.linalg.det((Tm @ V3).conj().T @ (Tm @ V3)))) / np.sqrt(np.real(np.linalg.det((Tm @ V).conj().T @ (Tm @ V))))
        Ut = expm(-1j * Hmb * tt)
        rf = np.linalg.norm(Ut @ psi3) ** 2 / np.linalg.norm(Ut @ psi0) ** 2
        err = max(err, abs(rg - rf))
    check("survival ratio p0^W3/p0^vac: Gaussian determinant = Fock space (Ns = 3)", err < 1e-10, f"({err:.1e})")

    def surv(Ns, gJ, tt, wire=None):
        J = K = 2 * t_hop * gJ; e, U = np.linalg.eigh(build_H0(Ns)); V = np.zeros((6 * Ns, 3 * Ns), complex)
        for wv in range(3):
            V[wv * 2 * Ns:(wv + 1) * 2 * Ns, wv * Ns:(wv + 1) * Ns] = U[:, :Ns]
        if wire is not None:
            V[wire * 2 * Ns:(wire + 1) * 2 * Ns, wire * Ns + Ns - 1] = U[:, Ns]
        TV = expm(-1j * build_H1(Ns, t_hop, mu_crit, J, K) * tt) @ V
        return np.exp(-K * tt) * np.sqrt(np.real(np.linalg.det(TV.conj().T @ TV)))
    Trt5 = 2 * (5 + 0.5)        # T_rt = 2 L_eff / v with L_eff = (Ns + 1/2) a
    pv, pw, pv3 = surv(5, 0.25, 2 * Trt5), surv(5, 0.25, 2 * Trt5, 0), surv(5, 0.30, 2 * Trt5)
    check("Ns = 5 post-selection at 2 T_rt = 22: p0vac = 0.42%, p0W1 = 1.41% (g = 0.25); 0.14% (g = 0.30); ~7e4 shots",
          abs(100 * pv - 0.416) < 0.002 and abs(100 * pw - 1.408) < 0.002 and abs(100 * pv3 - 0.139) < 0.002 and 6.5e4 < 100 / pv3 < 7.5e4,
          f"({100 * pv:.3f}%, {100 * pw:.3f}%, {100 * pv3:.3f}%, {100 / pv3:.0f})")
    est = np.exp(-2 * 2 * 0.25 * 5.5)
    check("W1 label: p0^W1 is the uncoupled vacuum plus one quasiparticle in the lowest wire-1 mode (an excited state); "
          "estimate e^{-2 m g_J L_eff/a} = e^{-5.5} = 0.41% vs finite-chain p0^vac = 0.42% at t = 2 T_rt = 22",
          abs(100 * est - 0.409) < 1e-3 and abs(np.exp(-0.25 * 2 * Trt5) - est) < 1e-15 and pw > pv, f"({100 * est:.3f}%)")
    hbar = 658.2119569  # ueV ps
    check("T_rt = (Ns + 1/2) hbar/t_hop = 296-724 ps for t_hop = 5-10 ueV, Ns = 4-5",
          abs(4.5 * hbar / 10 - 296.2) < 0.1 and abs(5.5 * hbar / 5 - 724.0) < 0.1, f"({4.5 * hbar / 10:.0f}-{5.5 * hbar / 5:.0f} ps)")
    W_rep = 4 * 5 + 5 + 5
    check("bias window margins: W = 4t+J+K = 26-56 ueV; representative (t=J=K=5, eV=100): eV/W = 3.3, Delta/eV = 2.0-2.5; worst eV/W = 1.8, Delta/eV = 1.3",
          W_rep == 30 and abs(100 / W_rep - 3.33) < 0.01 and abs(100 / (4 * 10 + 8 + 8) - 1.79) < 0.01 and abs(200 / 150 - 1.33) < 0.01)


def suite_14():
    """Apps. G-H and Sec. 6: crossover F(x), sublattice weights, drain phase and amplitude errors, vertex equations of motion."""
    def F_exact(x):
        if abs(x + 1.0) < 1e-10:
            return 1.5
        if x > -1.0:
            y = brentq(lambda y_: y_ * np.cos(y_) + x * np.sin(y_), 1e-9, np.pi - 1e-9); return y ** 2 / (y ** 2 + x ** 2 + x)
        u = brentq(lambda u_: u_ * np.cosh(u_) + x * np.sinh(u_), 1e-9, max(25.0, 2.0 * abs(x))); return u ** 2 / (u ** 2 - x ** 2 - x)
    dF = (F_exact(1e-5) - F_exact(-1e-5)) / 2e-5
    check("F(0) = 1, F(-1) = 3/2 (continuous), F'(0) = -4/pi^2", abs(F_exact(0) - 1) < 1e-12 and abs(F_exact(-1 + 1e-6) - 1.5) < 1e-5 and
          abs(F_exact(-1 - 1e-6) - 1.5) < 1e-5 and abs(dF + 4 / np.pi ** 2) < 1e-6)
    lat = {}
    for N in (120, 240):
        for xv in (-6.0, 2.0):
            ev, U = eigh(build_H0(N, t_hop, 1.0 + xv / N)); lat[(N, xv)] = N * abs(U[0, np.where(ev > 1e-12)[0][0]]) ** 2
    check("lattice Ns = 240: 5.926 (x = -6), 0.470 (x = 2) vs F = 6.0007, 0.4662; O(a/L) convergence (ratio 2)",
          abs(lat[(240, -6.0)] - 5.926) < 1e-3 and abs(lat[(240, 2.0)] - 0.470) < 1e-3 and abs(F_exact(-6) - 6.0007) < 1e-4 and
          abs(F_exact(2) - 0.4662) < 1e-4 and abs((lat[(120, -6.0)] - F_exact(-6)) / (lat[(240, -6.0)] - F_exact(-6)) - 2) < 0.05)
    sub = []
    for N in (4, 5, 10, 20):
        ev, U = eigh(build_H0(N)); i1 = np.where(ev > 1e-12)[0][0]; sub.append(100 * abs(U[1, i1]) ** 2 / abs(U[0, i1]) ** 2)
    check("second-sublattice weights 12.1, 8.1, 2.2, 0.59 %", np.allclose(sub, [12.06, 8.10, 2.23, 0.59], atol=0.01), f"({np.round(sub, 2)})")
    g = majoranas(6); I8 = np.eye(8)
    worst = 0.0
    for dl in (0.0, 0.3, 1.1):
        dp = 0.5 * (g[2] + 1j * np.exp(1j * dl) * g[0])
        worst = max(worst, np.linalg.norm(dp.conj().T @ dp - 0.5 * (I8 - 1j * np.cos(dl) * g[0] @ g[2])))
    a_, b_ = 1.2, 0.8; dab = 0.5 * (a_ * g[2] + 1j * b_ * g[0])
    amp = np.linalg.norm(dab.conj().T @ dab - (0.25 * (a_ ** 2 + b_ ** 2) * I8 - 0.5j * a_ * b_ * g[0] @ g[2]))
    check("drain phase error (eps_d = 0): d'^dag d' = (1 - i cos(alpha) g11 g21)/2 (K -> K cos alpha); amplitudes (a,b): K -> abK, no Hermitian (1,2) term",
          worst < 1e-14 and amp < 1e-14)
    phase = 0.5 * (np.exp(1j * np.pi / 2) * g[0] + g[2])     # c_{1,1} + c_{2,1} projected, phi1 - phi2 = pi
    check("matched leads with phi1 - phi2 = pi give amplitudes differing by i: projection ~ gamma_21 + i gamma_11 = 2d",
          np.linalg.norm(phase - 0.5 * (g[2] + 1j * g[0])) < 1e-15)
    J, K, mu = 0.6, 0.45, 1.0
    Heff = (0.5j * mu * (g[0] @ g[1] + g[2] @ g[3] + g[4] @ g[5]) + 0.5j * J * (g[2] @ g[4])
            - 1j * K * (0.5 * (g[2] + 1j * g[0])).conj().T @ (0.5 * (g[2] + 1j * g[0])))
    c11 = Heff @ g[0] - g[0] @ Heff; c31 = Heff @ g[4] - g[4] @ Heff
    check("vertex EOM (Euclidean): d_tau g11 = -i mu g12 + K g21, d_tau g31 = -i mu g32 + i J g21",
          np.linalg.norm(c11 - (-1j * mu * g[1] + K * g[2])) < 1e-14 and np.linalg.norm(c31 - (-1j * mu * g[5] + 1j * J * g[2])) < 1e-14)


def _H1_vec(Ns, vv):
    """Lattice H^(1) for a general junction vector v (Lambda_ab = i eps_abc v_c) on site 1."""
    H0 = build_H0(Ns); B = np.zeros((2 * Ns, 2 * Ns), complex); B[0, 0] = 1
    Lam = np.array([[0, 1j * vv[2], -1j * vv[1]], [-1j * vv[2], 0, 1j * vv[0]], [1j * vv[1], -1j * vv[0], 0]], complex)
    return np.kron(np.eye(3), H0) + np.kron(Lam, B)


def _arm_biorth(H, a, Ns, s=+1):
    ev, VR = np.linalg.eig(H); occ = (ev.real < 0).astype(complex)
    P = (VR * occ) @ np.linalg.inv(VR); n = 2 * Ns
    return hbranch(np.linalg.eigvals(P[a * n:(a + 1) * n, a * n:(a + 1) * n]), s)


def _ceff_T(T, s=+1):
    """Interface integral (D.2) with principal branches; for real T < 0 the branch of ln f is fixed by s."""
    def h(k):
        f = 0.5 * (1 - np.sqrt(1 - T / np.cosh(k) ** 2 + 0j))
        if abs(f) < 1e-300:
            return 0j
        lf = (np.log(abs(f)) + s * 1j * np.pi) if (f.real < 0 and abs(f.imag) < 1e-15) else np.log(f)
        return -f * lf - (1 - f) * np.log(1 - f)
    return 6 / np.pi ** 2 * (quad(lambda k: h(k).real, 0, 30, limit=400)[0] + 1j * quad(lambda k: h(k).imag, 0, 30, limit=400)[0])


def suite_15():
    """Sec. 4.4 and App. D: single-arm cut depends only on S_aa; complement rotations; analytic domain; transmission zeros."""
    g = 0.6; J = 2 * t_hop * g
    # (a) lattice: complement rotation R in SO(2,C) (U_L = U_R) leaves P_aa and S_a^biorth exactly invariant
    z = 0.7 + 0.4j; Rt = np.eye(3, dtype=complex); Rt[:2, :2] = [[np.cos(z), -np.sin(z)], [np.sin(z), np.cos(z)]]
    Ns = 20; H = build_H1(Ns, t_hop, mu_crit, J, 0.8 * J); W = np.kron(Rt, np.eye(2 * Ns))
    Hr = W @ H @ W.T
    check("lattice complement rotation diag(1,R)xI, R in SO(2,C): bulk invariant, arm-3 pseudo-entropy unchanged",
          np.linalg.norm(W @ np.kron(np.eye(3), build_H0(Ns)) @ W.T - np.kron(np.eye(3), build_H0(Ns))) < 1e-13 and
          abs(_arm_biorth(H, 2, Ns) - _arm_biorth(Hr, 2, Ns)) < 1e-10)
    # (b) equal S_aa, non-similar S: arm 3 of S_EP3 vs Hermitian 2-3 link with the same S_33
    c = g / np.sqrt(1 - g ** 2); T3 = 4 * g ** 2 * (1 - g ** 2)
    Sa, _ = S_of_w(np.array([g, 0, 1j * g])); Sb, _ = S_of_w(np.array([c, 0, 0]))
    check("S_33 equal (1 - 2g^2), spectra differ (S_EP3 unipotent, link has e^{+-i theta})",
          abs(Sa[2, 2] - Sb[2, 2]) < 1e-14 and abs(np.trace(Sb) - 3) > 0.1 and abs(4 * c * c / (1 + c * c) ** 2 - T3) < 1e-14)
    A, Bv = {}, {}
    for N in (120, 240):
        Pp, _, _, _ = P_ep3(N, J); n = 2 * N
        A[N] = hbranch(np.linalg.eigvals(Pp[2 * n:, 2 * n:]))
        Hh = _H1_vec(N, np.array([2 * t_hop * c, 0, 0]))
        evh, Vh = np.linalg.eigh(Hh); Vo = Vh[:, evh < 0]; G = Vo.conj() @ Vo.T
        Bv[N] = hbin_arr(np.linalg.eigvalsh(G[2 * n:, 2 * n:]))
    sa = 6 * (A[240] - A[120]) / np.log(2); sb = 6 * (Bv[240] - Bv[120]) / np.log(2); cc = _ceff_T(T3).real
    check("arm 3: EP3 junction and Hermitian link with equal S_33: slopes 0.4730, 0.4720 (120->240) vs c_eff(0.9216) = 0.4702",
          abs(sa.real - 0.4730) < 2e-4 and abs(sb - 0.4720) < 2e-4 and abs(cc - 0.4702) < 1e-4 and abs(sa.imag) < 1e-3,
          f"({sa.real:.4f}, {sb:.4f}, {cc:.4f})")
    # (c) arm 1, T1 < 0: EP3 junction vs purely dissipative (1,3) coupling v' = (0, i a, 0) with the same S_11
    T1 = -4 * g ** 2 * (1 + g ** 2); a2 = g ** 2 / (1 + g ** 2)
    Sc, _ = S_of_w(np.array([0, 1j * np.sqrt(a2), 0]))
    A1, B1 = {}, {}
    for N in (60, 120):
        Pp, _, _, _ = P_ep3(N, J); n = 2 * N
        A1[N] = hbranch(np.linalg.eigvals(Pp[:n, :n]))
        B1[N] = _arm_biorth(_H1_vec(N, np.array([0, 1j * 2 * t_hop * np.sqrt(a2), 0])), 0, N)
    s1a = 6 * (A1[120] - A1[60]) / np.log(2); s1b = 6 * (B1[120] - B1[60]) / np.log(2); c1 = _ceff_T(T1)
    check("arm 1 (T1 = -1.958): equal S_11 = 1 + 2g^2; slopes -0.648+0.741i, -0.646+0.736i (60->120) vs -0.652+0.752i",
          abs(Sc[0, 0] - Sa[0, 0]) < 1e-13 and abs(T1 + 1.9584) < 1e-12 and abs(s1a - (-0.648 + 0.741j)) < 1.5e-3 and
          abs(s1b - (-0.646 + 0.736j)) < 1.5e-3 and abs(c1 - (-0.652 + 0.752j)) < 1e-3, f"({s1a:.4f}, {s1b:.4f}, {c1:.4f})")
    # (d) analytic domain: c(T) on the cut plane; boundary values T +- i0 are the two sheets; T <= 1 along cos(phi) = 0
    worst = 0.0
    for T in (-1.9584, -0.8945, -0.1):
        worst = max(worst, abs(_ceff_T(T + 1e-9j) - _ceff_T(T, +1)), abs(_ceff_T(T - 1e-9j) - _ceff_T(T, -1)))
    cont = abs(_ceff_T(0.3 + 0.2j) - _ceff_T(0.3 + 0.2000001j)) < 1e-5
    rngT = np.random.default_rng(3); tmax = -1.0
    for _ in range(2000):
        x = rngT.uniform(0, 9); y = x * rngT.uniform(0, 4) ** 2
        if abs(1 + x - y) < 1e-3:
            continue
        T1_ = -4 * x * (y / x) * (1 + x) / (1 + x - y) ** 2; T2_ = 4 * (x - y) / (1 + x - y) ** 2; T3_ = 4 * x * (1 - y) / (1 + x - y) ** 2
        tmax = max(tmax, T2_, T3_) if T1_ <= 0 else 9.0
    check("c_eff(T) analytic off (-inf,0] U [1,inf); c(T +- i0) = sheets cos(phi) = 0^+-; all T_a <= 1 along cos(phi) = 0",
          worst < 1e-5 and cont and tmax <= 1 + 1e-12, f"(max {worst:.1e}, max T {tmax:.6f})")
    # (e) transmission zeros: c -> 0 continuously; hub at eta = 1 and arm 3 at g = 1 have nonzero null off-diagonal rows
    small = [_ceff_T(t_).real / (1.5 / np.pi ** 2 * t_ * (3 - np.log(t_))) for t_ in (1e-3, 1e-4)]
    S1, _ = S_of_w(np.array([1.0, 0, 1j])); row2 = np.array([Sa[1, 0], Sa[1, 2]]); row3 = np.array([S1[2, 0], S1[2, 1]])
    check("T -> 0: c_eff -> 0 as (3/2pi^2) T (3 - ln T); hub row (S21, S23) and arm-3 row at g = 1 are nonzero null vectors",
          all(abs(x_ - 1) < 0.01 for x_ in small) and abs(row2 @ row2) < 1e-14 and np.linalg.norm(row2) > 0.5 and
          abs(row3 @ row3) < 1e-14 and np.linalg.norm(row3) > 0.5 and abs(Sa[1, 1] - 1) < 1e-14 and abs(S1[2, 2] + 1) < 1e-14)
    # (f) sheets for general eta < eta_pole: d T_a / d(cos phi) and d T_a / d(delta g) at 0 (symbolic), signs on a grid (numeric)
    import sympy as sp
    g_, e_, c_, d_ = sp.symbols('g eta c delta', real=True)
    def S_sym(w):
        M = sp.Matrix([[0, w[2], -w[1]], [-w[2], 0, w[0]], [w[1], -w[0], 0]]); return sp.eye(3) + 2 / (1 + sum(x * x for x in w)) * (M + M * M)
    O2 = g_ ** 2 * (1 - e_ ** 2); den = (1 + O2) ** 3
    pred_c = [8 * sp.I * e_ ** 3 * g_ ** 4 * (1 + g_ ** 2 + e_ ** 2 * g_ ** 2) / den, 8 * sp.I * e_ * g_ ** 2 * (1 - O2) / den,
              8 * sp.I * e_ * g_ ** 2 * (e_ ** 2 * g_ ** 2 - 1) * (g_ ** 2 + e_ ** 2 * g_ ** 2 - 1) / den]
    pred_d = [8 * sp.I * e_ * g_ * (1 + g_ ** 2) * (1 + g_ ** 2 + e_ ** 2 * g_ ** 2) / den, 8 * sp.I * e_ * g_ * (1 - O2) / den,
              8 * sp.I * e_ * g_ ** 3 * (g_ ** 2 + e_ ** 2 * g_ ** 2 - 1) / den]
    Sc_ = S_sym([g_ + sp.I * g_ * e_ * c_, 0, sp.I * g_ * e_ * sp.sqrt(1 - c_ ** 2)]); Sd_ = S_sym([g_, 0, sp.I * g_ * e_ + d_])
    sym_ok = all(sp.simplify(sp.diff(1 - Sc_[a, a] ** 2, c_).subs(c_, 0) - pred_c[a]) == 0 and
                 sp.simplify(sp.diff(1 - Sd_[a, a] ** 2, d_).subs(d_, 0) - pred_d[a]) == 0 for a in range(3))
    at1 = (sp.simplify(pred_d[0].subs(e_, 1) - 8 * sp.I * g_ * (1 + g_ ** 2) * (1 + 2 * g_ ** 2)) == 0 and
           sp.simplify(pred_d[2].subs(e_, 1) - 8 * sp.I * g_ ** 3 * (2 * g_ ** 2 - 1)) == 0)
    fn = sp.lambdify((g_, e_), pred_c + pred_d, 'numpy'); bad = 0; npts = 0
    for gv in np.linspace(0.05, 3.0, 40):
        ep = np.sqrt(1 + 1 / gv ** 2)
        for ev_ in np.linspace(0.01, ep * (1 - 1e-3), 60):
            x, y = gv * gv, gv * gv * ev_ * ev_; T = [-4 * y * (1 + x) / (1 + x - y) ** 2, 4 * (x - y) / (1 + x - y) ** 2, 4 * x * (1 - y) / (1 + x - y) ** 2]
            dv = fn(gv, ev_)
            for a in range(3):
                if T[a] < -1e-12:
                    npts += 1; bad += int(not (np.imag(dv[a]) > 0 and np.imag(dv[3 + a]) > 0))
    # finite-difference check of the cos(phi) derivative from the Cayley formula, and the exact rotation (J s, 0, iK + J c)
    gv, ev_, cc = 0.6, 1.3, 1e-6; T_fd = [(1 - S_of_w(np.array([gv + 1j * gv * ev_ * cc, 0, 1j * gv * ev_ * np.sqrt(1 - cc * cc)]))[0][a, a] ** 2
                                         - (1 - S_of_w(np.array([gv, 0, 1j * gv * ev_]))[0][a, a] ** 2)) / cc for a in range(3)]
    fd_ok = all(abs(T_fd[a] - complex(fn(gv, ev_)[a])) < 1e-5 * max(1, abs(complex(fn(gv, ev_)[a]))) for a in range(3))
    sn, cs = np.sqrt(1 - 0.3 ** 2), 0.3; vA = np.array([gv + 1j * 0.8 * cs, 0, 1j * 0.8 * sn]); Rr = np.array([[sn, 0, -cs], [0, 1, 0], [cs, 0, sn]])
    rot_ok = np.linalg.norm(Rr @ vA - np.array([gv * sn, 0, 1j * 0.8 + gv * cs])) < 1e-14
    check("sheets for all eta < eta_pole: Im dT1, Im dT2 (T2 < 0), Im dT3 (T3 < 0) > 0 for both cos(phi) = 0^+ and a coherent link (symbolic + grid); "
          "eta = 1 values of App. E; cos(phi) deformation = real rotation of (J sin phi, 0, iK + J cos phi), i.e. delta g = g cos phi only to first order",
          sym_ok and at1 and bad == 0 and npts > 1000 and fd_ok and rot_ok, f"({npts} negative-T points)")


def _H1_residual(Ns, J, K, eps, delta=0.0, t_h=0.5):
    """No-click H^(1) with L_d = sqrt(2K)(d + i eps d2), d = (g21 + i g11)/2, d2 = (g22 + i g12)/2, plus (i/2) delta g11 g21."""
    H = np.kron(np.eye(3), build_H0(Ns, t_h, 2 * t_h)).astype(complex)
    ix = lambda a, m: a * 2 * Ns + m
    H[ix(1, 0), ix(2, 0)] += 1j * J; H[ix(2, 0), ix(1, 0)] -= 1j * J
    H[ix(0, 0), ix(1, 0)] += 1j * delta; H[ix(1, 0), ix(0, 0)] -= 1j * delta
    l = np.zeros(6 * Ns, complex); c = np.sqrt(K / 2)
    l[ix(1, 0)] = c; l[ix(0, 0)] = 1j * c; l[ix(1, 1)] = 1j * eps * c; l[ix(0, 1)] = -eps * c
    return H + 2 * np.outer(l.conj(), l).imag, l


def _S_cluster(J, K, eps, delta, t_h, alpha=0.0):
    """Zero-energy gluing from the first unit cell (App. I, eq. S_cluster); alpha = drain phase error on wire 1."""
    mu = 2 * t_h; h = np.zeros((6, 6), complex)
    for a in range(3):
        h[2 * a, 2 * a + 1] = 1j * mu; h[2 * a + 1, 2 * a] = -1j * mu
    h[2, 4] += 1j * J; h[4, 2] -= 1j * J; h[0, 2] += 1j * delta; h[2, 0] -= 1j * delta
    c = np.sqrt(K / 2); l = np.zeros(6, complex); l[2] = c; l[0] = 1j * c * np.exp(1j * alpha); l[3] = 1j * eps * c; l[1] = -eps * c * np.exp(1j * alpha)
    h += 2 * np.outer(l.conj(), l).imag
    Sig = np.zeros((6, 6), complex)
    for a in range(3):
        Sig[2 * a + 1, 2 * a + 1] = -2j * t_h
    G = np.linalg.inv(-h - Sig)
    return np.eye(3) - 4j * t_h * G[1::2, 1::2]


def suite_16():
    """Sec. 5.5 and App. I: residual second-sublattice drain coupling: jump bilinear, zero-energy gluing (5.10), retuned EP, splitting."""
    J = 0.6
    # jump bilinear (I.1): Fock-space check at Ns = 1 (6 Majoranas)
    gm = majoranas(6); eps = 0.37; K = 0.45; c = np.sqrt(K / 2)
    lv = np.zeros(6, complex); lv[2] = c; lv[0] = 1j * c; lv[3] = 1j * eps * c; lv[1] = -eps * c
    Lop = sum(lv[a] * gm[a] for a in range(6)); d = 0.5 * (gm[2] + 1j * gm[0]); d2 = 0.5 * (gm[3] + 1j * gm[1])
    A = 2 * np.outer(lv.conj(), lv).imag
    rhs = -0.5j * np.sum(np.abs(lv) ** 2) * np.eye(8) + sum(0.25 * A[a, b] * gm[a] @ gm[b] for a in range(6) for b in range(6))
    check("L = sqrt(2K)(d + i eps d2), L^2 = 0, -(i/2)L^dag L = -(i/2)K(1+eps^2) + (1/4) g^T [2 Im(l* l^T)] g; cross-wire terms vanish",
          np.linalg.norm(Lop - np.sqrt(2 * K) * (d + 1j * eps * d2)) < 1e-14 and np.linalg.norm(Lop @ Lop) < 1e-14 and
          np.linalg.norm(-0.5j * Lop.conj().T @ Lop - rhs) < 1e-13 and abs(np.sum(np.abs(lv) ** 2) - K * (1 + eps ** 2)) < 1e-14 and
          abs(A[0, 1] - eps * K) < 1e-14 and abs(A[2, 3] - eps * K) < 1e-14 and abs(A[0, 3]) < 1e-14 and abs(A[1, 2]) < 1e-14 and
          abs(A[1, 3] + eps ** 2 * K) < 1e-14 and abs(A[0, 2] + K) < 1e-14)
    # zero-energy gluing: = Rodrigues at eps = 0; in SO(3,C); Omega^2_eff = (5.10) for several t_hop
    worst_rod, worst_orth, worst_form = 0.0, 0.0, 0.0
    for t_h in (0.5, 0.8, 1.0):
        nu = 1 / (2 * t_h)
        for (Jv, Kv, dl) in ((0.7, 0.4, 0.2), (0.6, 0.6, 0.0), (1.1, 0.3, -0.4)):
            w = nu * np.array([Jv, 0, 1j * Kv + dl]); Sr, _ = S_of_w(w)
            worst_rod = max(worst_rod, np.linalg.norm(_S_cluster(Jv, Kv, 0.0, dl, t_h) - Sr))
            for e_ in (0.05, 0.37, 1.0):
                S = _S_cluster(Jv, Kv, e_, dl, t_h); tr = np.trace(S)
                worst_orth = max(worst_orth, np.linalg.norm(S.T @ S - np.eye(3)), abs(np.linalg.det(S) - 1))
                form = nu ** 2 * ((Jv - Kv) - 1j * (e_ * nu * Jv * Kv - dl)) * ((Jv + Kv) - 1j * (e_ * nu * Jv * Kv + dl)) / (1 - 1j * e_ * nu * Kv * (2 + e_ * nu * dl)) ** 2
                worst_form = max(worst_form, abs((3 - tr) / (1 + tr) - form))
    check("cluster gluing = Rodrigues at eps = 0; S in SO(3,C) for eps != 0; Omega^2_eff = (5.10) (t = 0.5, 0.8, 1)",
          worst_rod < 1e-13 and worst_orth < 1e-12 and worst_form < 1e-12, f"({worst_rod:.1e}, {worst_orth:.1e}, {worst_form:.1e})")
    ok = True
    for t_h in (0.5, 1.0):
        nu = 1 / (2 * t_h)
        for e_ in (0.1, 1.0):
            S = _S_cluster(J, J, e_, e_ * nu * J * J, t_h); X = S - np.eye(3)
            ok &= np.linalg.norm(X @ X @ X) < 1e-12 and np.linalg.norm(X @ X) > 1e-2 and abs(S[1, 1] - 1) < 1e-12
            S0 = _S_cluster(J, J, e_, 0.0, t_h); X0 = S0 - np.eye(3)
            ok &= np.linalg.norm(X0 @ X0 @ X0) > 1e-3
    check("defective exactly at K = J, delta = eps nu0 J K (any eps): (S-I)^3 = 0 != (S-I)^2, S22 = 1; not defective at delta = 0", ok)
    # mixed strip: triplet Omega^2 -> (5.10) as 1/Ns; at the retuned point the splitting falls as Ns^(-1/3)
    def trip(Ns, e_, dl, K_=J):
        ev = np.linalg.eigvals(_H1_residual(Ns, J, K_, e_, dl)[0]); E1 = np.sort(np.linalg.eigvalsh(build_H0(Ns)))[Ns]
        tri = ev[np.argsort(np.abs(ev - E1))[:3]]; mu_ = tri - tri.mean(); dE = np.sqrt(0.5 * np.sum(mu_ ** 2))
        return np.tan(np.pi * dE / (2 * E1)) ** 2, np.max(np.abs(tri[:, None] - tri[None, :])) / (2 * E1)
    o160, _ = trip(160, 0.05, 0.0)
    worst2E = max(abs(2 * np.sort(np.linalg.eigvalsh(build_H0(N_)))[N_] - 8 * t_hop * np.sin(np.pi / (2 * (2 * N_ + 1)))) for N_ in (4, 5, 20))
    check("Table 7 units: 2E1 = 8 t sin[pi/(2(2Ns+1))] ~ pi v/L_eff (0.5% apart at Ns = 4)", worst2E < 1e-13 and
          abs(np.pi / 4.5 / (8 * t_hop * np.sin(np.pi / 18)) - 1.0051) < 1e-4)
    check("triplet Omega^2 at Ns = 160 (eps = 0.05, K = J, delta = 0) = 0.00222 - 0.02127 i vs (5.10) 0.00225 - 0.02141 i",
          abs(o160 - (0.00222 - 0.02127j)) < 2e-5, f"({o160:.5f})")
    printed = {0.1: {4: 0.144, 5: 0.134, 10: 0.107, 20: 0.0845, 40: 0.0668, 80: 0.0528, 160: 0.0418, 320: 0.0331},
               0.3: {20: 0.120, 40: 0.0943, 80: 0.0743, 160: 0.0586, 320: 0.0463},
               1.0: {4: 0.280, 5: 0.242, 10: 0.173, 20: 0.134, 40: 0.104, 80: 0.0819, 160: 0.0644, 320: 0.0508}}
    worst = 0.0; spl = {}
    for e_, row in printed.items():
        for Ns, val in row.items():
            om, sp = trip(Ns, e_, e_ * J * J)
            spl[(e_, Ns)] = (om, sp); worst = max(worst, abs(sp - val) / (1e-3 if val >= 0.1 else 1e-4))
    check("Table 7 (residual) splittings at the retuned point reproduced (Ns = 4..320)", worst <= 0.6, f"(max dev in last digit {worst:.2f})")
    loc = [np.log(spl[(0.1, a)][1] / spl[(0.1, b)][1]) / np.log(2) for a, b in ((20, 40), (40, 80), (80, 160))]
    amp = [spl[(e_, 160)][1] * (160 / e_) ** (1 / 3) for e_ in (0.1, 0.3)]
    om_ret = [abs(spl[(0.1, N)][0]) for N in (40, 80, 160)]
    check("retuned point: Omega^2 -> 0 as 1/Ns; splitting local exponents ~0.34; amplitude 0.48 (eps a/L)^(1/3) for eps <= 0.3",
          all(0.33 < x < 0.36 for x in loc) and all(abs(a_ - 0.48) < 0.015 for a_ in amp) and 1.8 < om_ret[0] / om_ret[1] < 2.2 and 1.8 < om_ret[1] / om_ret[2] < 2.2,
          f"(exponents {np.round(loc, 3)}, amplitudes {np.round(amp, 3)})")
    from scipy.optimize import minimize
    res = minimize(lambda x: trip(20, 0.1, x[1], x[0])[1], [J, 0.1 * J * J], method='Nelder-Mead', options={'xatol': 1e-8, 'fatol': 1e-10, 'maxiter': 2000})
    check("Nelder-Mead over (K, delta) at Ns = 20, eps = 0.1 lowers the splitting only from 0.0845 to 0.0817", abs(res.fun - 0.0817) < 5e-4, f"({res.fun:.4f})")
    # drain phase error alpha with eps != 0 (App. J, item 2): cross-sublattice terms -+ eps K sin(alpha); retuning and splitting
    from scipy.optimize import fsolve
    def om2_(S_): tr_ = np.trace(S_); return (3 - tr_) / (1 + tr_)
    cK = np.sqrt(J / 2); lv = np.array([1j * cK * np.exp(0.1j), -0.3 * cK * np.exp(0.1j), cK, 0.3j * cK, 0, 0]); Ax = 2 * np.outer(lv.conj(), lv).imag
    cross_ok = abs(Ax[0, 3] + 0.3 * J * np.sin(0.1)) < 1e-15 and abs(Ax[1, 2] - 0.3 * J * np.sin(0.1)) < 1e-15 and abs(Ax[0, 2] + J * np.cos(0.1)) < 1e-15
    eps0_ok = all(abs(om2_(_S_cluster(J, J / np.cos(al), 0.0, 0.0, 0.5, al))) < 1e-14 for al in (0.05, 0.2))
    shifts, defect_ok, naive = [], True, []
    def H1ra(Ns_, K_, e_, dl, al):
        H, _ = _H1_residual(Ns_, J, K_, e_, dl); ix = lambda a, m: a * 2 * Ns_ + m
        l = np.zeros(6 * Ns_, complex); c = np.sqrt(K_ / 2); l[ix(1, 0)] = c; l[ix(0, 0)] = 1j * c * np.exp(1j * al); l[ix(1, 1)] = 1j * e_ * c; l[ix(0, 1)] = -e_ * c * np.exp(1j * al)
        _, l0 = _H1_residual(Ns_, J, K_, e_, dl)
        return H - 2 * np.outer(l0.conj(), l0).imag + 2 * np.outer(l.conj(), l).imag
    def split(Ns_, K_, e_, dl, al):
        ev = np.linalg.eigvals(H1ra(Ns_, K_, e_, dl, al)); E1 = np.sort(np.linalg.eigvalsh(build_H0(Ns_)))[Ns_]
        tri = ev[np.argsort(np.abs(ev - E1))[:3]]; return np.max(np.abs(tri[:, None] - tri[None, :])) / (2 * E1)
    dsplit = 0.0
    for e_ in (0.1, 0.3, 1.0):
        for al in (0.01, 0.05, 0.1):
            K0 = J / np.cos(al); d0 = e_ * J * K0          # nu0 = 1: compensations of the ideal analysis
            naive.append(abs(om2_(_S_cluster(J, K0, e_, d0, 0.5, al))) / (e_ * al * al))
            fz = lambda x: [om2_(_S_cluster(J, x[0], e_, x[1], 0.5, al)).real, om2_(_S_cluster(J, x[0], e_, x[1], 0.5, al)).imag]
            sol = fsolve(fz, [K0, d0], xtol=1e-13); X = _S_cluster(J, sol[0], e_, sol[1], 0.5, al) - np.eye(3)
            defect_ok &= np.linalg.norm(X @ X @ X) < 1e-11 and np.linalg.norm(X @ X) > 1e-2
            shifts.append(max(abs(sol[0] - K0), abs(sol[1] - d0)) / (e_ * al * al))
            if e_ in (0.1, 1.0) and al == 0.1:
                dsplit = max(dsplit, abs(split(20, sol[0], e_, sol[1], al) / split(20, J, e_, e_ * J * J, 0.0) - 1))
    check("phase error alpha with eps != 0: cross-sublattice terms -+ eps K sin(alpha); K -> K cos(alpha) exact only at eps = 0; "
          "the gluing stays retunable to a defective point, with (K, delta) shifted by < 0.1 eps alpha^2 from (J/cos alpha, eps nu0 J K); "
          "Ns = 20 splitting changes by < 0.2% (alpha <= 0.1)",
          cross_ok and eps0_ok and defect_ok and max(shifts) < 0.1 and max(naive) < 0.15 and dsplit < 2e-3 and min(naive) > 1e-4,
          f"(max shift/(eps a^2) {max(shifts):.4f}, max |Om2|/(eps a^2) {max(naive):.3f}, splitting change {100 * dsplit:.2f}%)")


SUITES = {i: f for i, f in enumerate([suite_1, suite_2, suite_3, suite_4, suite_5, suite_6, suite_7, suite_8, suite_9, suite_10,
                                      suite_11, suite_12, suite_13, suite_14, suite_15, suite_16], start=1)}

if __name__ == "__main__":
    sel = [int(a) for a in sys.argv[1:]] or list(SUITES)
    T0 = time.time()
    for i in sel:
        t0 = time.time()
        print(f"[suite {i:2d}] {SUITES[i].__doc__.strip()}")
        SUITES[i]()
        print(f"[suite {i:2d}] PASSED ({time.time() - t0:.1f}s)")
    print(f"\nALL SELECTED SUITES PASSED: {sel} ({time.time() - T0:.0f}s)")
