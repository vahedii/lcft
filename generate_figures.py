import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.linalg import expm, eigh, eig, cholesky, solve_triangular
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import expm_multiply, eigsh

os.makedirs("figures", exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "font.size": 10.5,
    "axes.titlesize": 11.6,
    "axes.labelsize": 10.8,
    "legend.fontsize": 8.2,
    "xtick.labelsize": 9.6,
    "ytick.labelsize": 9.6,
    "axes.linewidth": 0.9,
    "lines.linewidth": 1.8,
})

def build_H0(Ns, t_hop=0.5, mu=1.0):
    dim = 2 * Ns
    H0 = np.zeros((dim, dim), dtype=complex)
    for j in range(Ns):
        H0[2*j, 2*j+1] = 1j * mu
        H0[2*j+1, 2*j] = -1j * mu
        if j < Ns - 1:
            H0[2*j+1, 2*j+2] = 2j * t_hop
            H0[2*j+2, 2*j+1] = -2j * t_hop
    return H0

def build_Lambda(J, K, cos_phi=0.0):
    sin_phi = np.sqrt(max(0.0, 1.0 - cos_phi**2))
    v = np.array([J + 1j * K * cos_phi, 0.0, 1j * K * sin_phi], dtype=complex)
    Lam = np.array([
        [0, 1j*v[2], -1j*v[1]],
        [-1j*v[2], 0, 1j*v[0]],
        [1j*v[1], -1j*v[0], 0]
    ], dtype=complex)
    return Lam, v

def build_H1(Ns, t_hop=0.5, mu=1.0, J=0.6, K=0.6, cos_phi=0.0):
    H0 = build_H0(Ns, t_hop, mu)
    B = np.zeros((2*Ns, 2*Ns), dtype=complex)
    B[0, 0] = 1.0
    Lam, _ = build_Lambda(J, K, cos_phi)
    return np.kron(np.eye(3), H0) + np.kron(Lam, B)

def build_X_full(Ns, t_hop=0.5, mu=1.0, J=0.6, K=0.6):
    H0 = build_H0(Ns, t_hop, mu)
    A = np.real(-1j * H0)
    B = np.zeros((2*Ns, 2*Ns), dtype=float)
    B[0, 0] = 1.0
    Xv = np.array([[-K, 0.0, 0.0], [0.0, -K, J], [0.0, -J, 0.0]], dtype=float)
    return np.kron(np.eye(3), A) + np.kron(Xv, B)

U_JORDAN = np.array([
    [-1.0, 0.0,  0.5],
    [ 0.0, 1.0,  0.0],
    [-1j,  0.0, -0.5j]
], dtype=complex)
U_JORDAN_INV = np.linalg.inv(U_JORDAN)

def frechet_blocks(Ns, f_func, fp_func, fpp_func, t_hop=0.5, mu=1.0, J=0.6):
    H0 = build_H0(Ns, t_hop, mu)
    ev, U0 = eigh(H0)
    B = np.zeros((2*Ns, 2*Ns), dtype=complex); B[0, 0] = 1.0
    B_e = U0.conj().T @ B @ U0
    f0 = np.array([f_func(e) for e in ev], dtype=complex)
    fp = np.array([fp_func(e) for e in ev], dtype=complex)
    fpp = np.array([fpp_func(e) for e in ev], dtype=complex)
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
            F2_e[a, b] = (J**2) * np.sum(d2 * B_e[a, :] * B_e[:, b])
    F0 = U0 @ np.diag(f0) @ U0.conj().T
    F1 = U0 @ F1_e @ U0.conj().T
    F2 = U0 @ F2_e @ U0.conj().T
    return F0, F1, F2, ev, U0

def ceff_cft(T_val, sign_imag=+1):
    def f_k(k):
        return 0.5 * (1.0 - np.sqrt(1.0 - T_val / (np.cosh(k)**2)))
    def re_int(k):
        fk = f_k(k)
        if abs(fk) < 1e-15 or abs(1.0 - fk) < 1e-15:
            return 0.0
        return (6.0 / np.pi**2) * (-fk * np.log(abs(fk)) - (1.0 - fk) * np.log(abs(1.0 - fk)))
    re_val, _ = quad(re_int, 0.0, 28.0, epsabs=1e-8, epsrel=1e-8)
    if T_val < 0:
        def im_int(k):
            return -(6.0 / np.pi) * f_k(k)
        im_val, _ = quad(im_int, 0.0, 28.0, epsabs=1e-8, epsrel=1e-8)
        im_val *= sign_imag
    else:
        im_val = 0.0
    return re_val, im_val

# ==============================================================================
# FIGURE 1 (Section 3: SO(3,C) Defect Manifold, Mixed-Strip Spectrum & Splitting)
# ==============================================================================
print("Generating Figure 1 (SO(3,C) defect manifold & mixed strip)...")
fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.30))

ax = axes[0]
et_g = np.linspace(0.0, 1.8, 220)
cp_g = np.linspace(-0.85, 0.85, 220)
ET, CP = np.meshgrid(et_g, cp_g)
inv_mag = np.sqrt((1.0 - ET**2)**2 + (2.0 * ET * CP)**2)
Z = np.log10(np.clip(inv_mag, 1e-2, None))
cf = ax.contourf(ET, CP, Z, levels=np.linspace(-1.5, 0.7, 18), cmap="PuBu_r", extend="both")
ax.contour(ET, CP, Z, levels=[-1.2, -0.8, -0.4, 0.0], colors="#333333", linewidths=0.5, alpha=0.55)
cb = plt.colorbar(cf, ax=ax, pad=0.02)
cb.set_label(r"$\log_{10}(|\mathbf{v}\cdot\mathbf{v}|/J^2)$", fontsize=9.2)
ax.plot([0.0, 1.0], [0.0, 0.0], color="#1565C0", lw=2.8, label=r"Unitary-like $SO(3)$ slice")
ax.plot([1.0, 1.8], [0.0, 0.0], "--", color="#6A1B9A", lw=2.6, label=r"Hyperbolic $SO(3,\mathbb{C})$")
ax.plot(1.0, 0.0, "o", ms=8.5, mfc="#B71C1C", mec="white", mew=1.4, zorder=6, label=r"Defective locus ($\mathbf{v}\cdot\mathbf{v}=0,\mathbf{v}\neq\mathbf{0}$)")
eta_p = np.sqrt(1.0 + (2.0/1.6)**2)
ax.plot(eta_p, 0.0, "D", ms=7.2, mfc="#E65100", mec="white", mew=1.0, zorder=6)
ax.annotate(r"Pole ($g_J=0.8$)", xy=(eta_p, 0.03), xytext=(1.42, 0.42),
            fontsize=8.3, fontweight="bold", color="#BF360C", ha="center",
            arrowprops=dict(arrowstyle="->", color="#BF360C", lw=1.2))
ax.text(0.42, 0.25, r"$\mathcal{PT}$-unbroken" + "\n" + r"$(\Delta h \in \mathbb{R})$",
        ha="center", va="center", fontsize=8.4, color="#0D47A1", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#90CAF9", alpha=0.88))
ax.text(1.42,-0.34, r"$\mathcal{PT}$-broken" + "\n" + r"$(\Delta h \in \mathrm{i}\mathbb{R})$",
        ha="center", va="center", fontsize=8.4, color="#4A148C", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CE93D8", alpha=0.88))
ax.set_xlim(0.0, 1.8); ax.set_ylim(-0.85, 0.85)
ax.set_xlabel(r"Dissipation Ratio $\eta = |\mathbf{K}|/|\mathbf{J}|$")
ax.set_ylabel(r"Vector Alignment $\cos\phi = \hat{\mathbf{J}}\cdot\hat{\mathbf{K}}$")
ax.set_title(r"(a) $SO(3,\mathbb{C})$ Defect Manifold", pad=8)
ax.legend(loc="upper left", fontsize=7.6, frameon=True, framealpha=0.92)

ax = axes[1]
Ns_2b = 30; t_hop = 0.5; J_2b = 0.6; g_2b = J_2b / (2*t_hop)
eta_c = np.linspace(0.0, 1.55, 400)
dh_re = np.where(eta_c <= 1.0, np.arctan(g_2b * np.sqrt(np.maximum(0.0, 1.0 - eta_c**2))) / np.pi, 0.0)
dh_im = np.where(eta_c >= 1.0, np.arctanh(g_2b * np.sqrt(np.maximum(0.0, eta_c**2 - 1.0))) / np.pi, 0.0)
ax.plot(eta_c,  dh_re, color="#1565C0", lw=2.2, label=r"CFT $\mathrm{Re}\,\Delta h(\eta)$")
ax.plot(eta_c, -dh_re, color="#1565C0", lw=2.2)
ax.plot(eta_c,  dh_im, "--", color="#B71C1C", lw=2.2, label=r"CFT $\mathrm{Im}\,\Delta h(\eta)$")
ax.plot(eta_c, -dh_im, "--", color="#B71C1C", lw=2.2)
ax.axhline(0.0, color="#666666", ls=":", lw=1.2)
ax.axvline(1.0, color="#333333", ls=":", lw=1.1)

H0_30 = build_H0(Ns_2b, t_hop, 2*t_hop)
ev0_30 = np.sort(np.linalg.eigvalsh(H0_30))
E1_30 = ev0_30[ev0_30 > 0][0]
dE_30 = 2.0 * E1_30
eta_pts = [0.0, 0.25, 0.50, 0.70, 0.85, 0.95, 1.0, 1.05, 1.15, 1.25, 1.40, 1.52]
lat_re, lat_im, lat_0 = [], [], []
for et in eta_pts:
    H1 = build_H1(Ns_2b, t_hop, 2*t_hop, J_2b, et*J_2b)
    ev = np.linalg.eigvals(H1)
    idx = np.argsort(np.abs(ev - E1_30))[:3]
    tri = (ev[idx] - E1_30) / dE_30
    if et <= 1.0:
        r_vals = np.sort(np.real(tri))
        lat_re.append((et, r_vals[0], r_vals[2]))
        lat_0.append((et, r_vals[1]))
    else:
        im_vals = np.sort(np.imag(tri))
        lat_im.append((et, im_vals[0], im_vals[2]))
        lat_0.append((et, np.real(tri[np.argmin(np.abs(np.imag(tri)))])))
for i, (et, lo, hi) in enumerate(lat_re):
    ax.plot([et, et], [lo, hi], "o", ms=5.0, color="#1565C0", label=(r"UV lattice ($N_s=30, g_J=0.6$)" if i==0 else None))
for i, (et, lo, hi) in enumerate(lat_im):
    ax.plot([et, et], [lo, hi], "^", ms=5.2, color="#B71C1C")
for i, (et, z0) in enumerate(lat_0):
    ax.plot(et, z0, "s", ms=4.0, color="#78909C", label=(r"Invariant ($\Delta h=0$)" if i==0 else None))
ax.plot(1.0, 0.0, "o", ms=7.2, color="#B71C1C", zorder=6)
ax.annotate("Size-3 Jordan\nmultiplet", xy=(1.0, 0.015), xytext=(0.66, 0.24),
            ha="center", fontsize=8.3, fontweight="bold", color="#8E1B1B",
            arrowprops=dict(arrowstyle="->", color="#8E1B1B", lw=1.2))
ax.set_xlim(0.0, 1.55); ax.set_ylim(-0.34, 0.34)
ax.set_xlabel(r"Dissipation Ratio $\eta = K/J$")
ax.set_ylabel(r"Conformal Weight Shift $\Delta h$")
ax.set_title("(b) Mixed-Strip Virasoro Triplet Spectrum", pad=8)
ax.legend(loc="lower left", fontsize=7.6, frameon=True, framealpha=0.92)

ax = axes[2]
Ns_2c = 25; t_hop = 0.5; J_2c = 0.6
H0_25 = build_H0(Ns_2c, t_hop, 2*t_hop)
E1_25 = np.sort(np.linalg.eigvalsh(H0_25))[Ns_2c]
dE_25 = 2.0 * E1_25
eps_arr = np.geomspace(3e-7, 2.5e-1, 16)
B25 = np.zeros((2*Ns_2c, 2*Ns_2c), dtype=complex); B25[0, 0] = 1.0
B12 = np.zeros((2*Ns_2c, 2*Ns_2c), dtype=complex); B12[0, 1] = 1j; B12[1, 0] = -1j

def get_split(Hmat):
    ev = np.linalg.eigvals(Hmat)
    idx = np.argsort(np.abs(ev - E1_25))[:3]
    tri = ev[idx]
    return max(abs(tri[0]-tri[1]), abs(tri[1]-tri[2]), abs(tri[0]-tri[2])) / dE_25

sp_vel, sp_loc, sp_comp, sp_sym = [], [], [], []
Lam_ep, _ = build_Lambda(J_2c, J_2c)
for ep in eps_arr:
    H_vel = np.kron(np.eye(3), H0_25) + np.kron(Lam_ep, B25)
    H_vel[:2*Ns_2c, :2*Ns_2c] += ep * H0_25
    sp_vel.append(get_split(H_vel))
    H_loc = np.kron(np.eye(3), H0_25) + np.kron(Lam_ep, B25)
    H_loc[:2*Ns_2c, :2*Ns_2c] += ep * B12
    sp_loc.append(get_split(H_loc))
    Lam_c, _ = build_Lambda(J_2c, J_2c * (1.0 + ep / (2*t_hop)))
    H_cmp = np.kron(np.eye(3), H0_25) + np.kron(Lam_c, B25)
    H_cmp[:2*Ns_2c, :2*Ns_2c] += ep * B12
    sp_comp.append(get_split(H_cmp))
    Lam_s, _ = build_Lambda(J_2c, J_2c * (1.0 - ep))
    H_sym = np.kron(np.eye(3), H0_25) + np.kron(Lam_s, B25)
    sp_sym.append(get_split(H_sym))

fit_mask = eps_arr <= 1e-4
s_vel = np.polyfit(np.log10(eps_arr[fit_mask]), np.log10(np.array(sp_vel)[fit_mask]), 1)[0]
s_cmp = np.polyfit(np.log10(eps_arr[fit_mask]), np.log10(np.array(sp_comp)[fit_mask]), 1)[0]
s_sym = np.polyfit(np.log10(eps_arr[fit_mask]), np.log10(np.array(sp_sym)[fit_mask]), 1)[0]

ax.loglog(eps_arr, sp_vel, "o-", ms=4.8, color="#B71C1C", label=rf"$\delta v_1/v=\epsilon$ (slope {s_vel:.3f})")
s_loc_hi = np.polyfit(np.log10(eps_arr[eps_arr>=1e-2]), np.log10(np.array(sp_loc)[eps_arr>=1e-2]), 1)[0]
ax.loglog(eps_arr, sp_loc, "^:", ms=4.8, color="#E65100", label=rf"$\delta\mu_1=\epsilon$ uncomp. (hi: {s_loc_hi:.2f})")
ax.loglog(eps_arr, sp_comp, "v-.", ms=4.8, color="#1B6E2D", label=rf"Comp. $K/J=1+\epsilon/2t_{{\mathrm{{hop}}}}$ ({s_cmp:.3f})")
ax.loglog(eps_arr, sp_sym, "s--", ms=4.5, color="#1565C0", label=rf"Arm-sym. $\eta=1-\epsilon$ ({s_sym:.3f})")
ax.axvline((1.0/Ns_2c)**2, color="#607D8B", ls=":", lw=1.2)
ax.text((1.0/Ns_2c)**2 * 0.68, 1.3e-1, r"$(a/L)^2$", rotation=90, va="center", ha="right", fontsize=8.4, color="#455A64")
ax.set_xlabel(r"Detuning Parameter $\epsilon$ (fit: $\epsilon \leq 10^{-4}$)")
ax.set_ylabel(r"Triplet Splitting $\Delta E_{\max} / (\pi v / L_{\mathrm{eff}})$")
ax.set_title(r"(c) Anisotropic Splitting: $\epsilon^{1/3}$ vs. $\epsilon^{1/2}$ ($N_s=25$)", pad=8)
ax.legend(loc="lower right", fontsize=7.5, frameon=True, framealpha=0.93)

plt.tight_layout(w_pad=1.6)
plt.savefig("figures/fig1_so3c_spectrum_anisotropic.png", dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 2 (Sections 3 & 4: Signed Rank-3 Correlators, Biorthogonal vs.
#           Unitary-Ceiling-Exceeding Hermitian Entanglement, & Complex Defect Pseudo-Entropy)
# ==============================================================================
print("Generating Figure 2 (Size-3 correlators & entanglement structure)...")
fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.45))

# --- Panel 2(a): Signed Rank-3 Correlators ---
ax = axes[0]
Ns_3a = 20; t_hop = 0.5; J_3a = 0.6
beta_ex = J_3a / (2.0 * np.pi * t_hop)
H0_20 = build_H0(Ns_3a, t_hop, 2*t_hop)
ev20, U20 = eigh(H0_20)
idx1_20 = np.where(ev20 > 1e-12)[0][0]
E1_20 = ev20[idx1_20]
p_20 = abs(U20[0, idx1_20])**2
r_20 = sum(abs(U20[0, n])**2 / (E1_20 - ev20[n]) for n in range(2*Ns_3a) if n != idx1_20)
s_20 = -sum(abs(U20[0, n])**2 / (E1_20 - ev20[n])**2 for n in range(2*Ns_3a) if n != idx1_20)
c0_20 = -3.0 * (J_3a**2) * (r_20**2 + p_20 * s_20)

ell_pts = np.linspace(2.0, 14.0, 13)
c02, c12, c22 = [], [], []
for ell in ell_pts:
    tau = ell / (2.0 * E1_20)
    f_fn = lambda e, t_=tau: np.exp(-t_*e) if e > 0 else 0.0
    fp_fn = lambda e, t_=tau: -t_*np.exp(-t_*e) if e > 0 else 0.0
    fpp_fn = lambda e, t_=tau: (t_**2)*np.exp(-t_*e) if e > 0 else 0.0
    F0, F1, F2, _, _ = frechet_blocks(Ns_3a, f_fn, fp_fn, fpp_fn, t_hop, 2*t_hop, J_3a)
    norm = p_20 * np.exp(-E1_20 * tau)
    c02.append(np.real(-F0[0, 0] / norm))
    c12.append(np.real( F1[0, 0] / norm))
    c22.append(np.real(-F2[0, 0] / norm))

ell_c = np.linspace(1.5, 14.2, 200)
ax.axhline(0.0, color="#666666", lw=0.8, ls="-")
ax.plot(ell_c, np.zeros_like(ell_c), ":", color="#78909C", lw=1.4, label=r"$\langle\Phi_0\Phi_0\rangle=\langle\Phi_0\Phi_1\rangle=0$")
ax.plot(ell_c, -np.ones_like(ell_c), "-", color="#1565C0", lw=1.8, label=r"$\langle\Phi_0\Phi_2\rangle=-\langle\Phi_1\Phi_1\rangle=-1$")
ax.plot(ell_c, -beta_ex * ell_c, "--", color="#1B6E2D", lw=1.9, label=r"$\langle\Phi_1\Phi_2\rangle=-\beta\ell$ (antisym.)")
ax.plot(ell_c, -0.5 * (beta_ex**2) * ell_c**2, ":", color="#6A1B9A", lw=1.8, label=r"Canonical ($c_0=0$): $-\frac{1}{2}\beta^2\ell^2$")
ax.plot(ell_c, -0.5 * (beta_ex**2) * ell_c**2 + c0_20, "-.", color="#B71C1C", lw=2.0, label=rf"UV-shifted $\Phi_2^{{\mathrm{{lat}}}}$: $+\,c_0\approx{c0_20:.3f}$")

ax.plot(ell_pts, c02, "o", ms=4.5, color="#1565C0")
ax.plot(ell_pts, c12, "s", ms=4.5, color="#1B6E2D")
ax.plot(ell_pts, c22, "^", ms=4.8, color="#B71C1C")
ax.annotate("Zero crossing\n(non-universal UV $c_0$)", xy=(np.sqrt(2*c0_20)/beta_ex, 0.0), xytext=(6.6, 0.92),
            fontsize=7.8, color="#8E1B1B", ha="center",
            arrowprops=dict(arrowstyle="->", color="#8E1B1B", lw=1.1))
ax.set_xlim(1.5, 14.2); ax.set_ylim(-3.6, 1.55)
ax.set_xlabel(r"Conformal Coordinate $\ell = \ln(|z|/a) = 2E_1\tau$")
ax.set_ylabel(r"Signed Normalized $\langle\Phi_a\Phi_b\rangle\,\mathrm{e}^{E_1\tau}/|\psi_1(0)|^2$")
ax.set_title(r"(a) Signed Size-3 Correlators ($N_s=20, g_J=0.6$)", pad=8)
ax.legend(loc="lower left", fontsize=7.3, frameon=True, framealpha=0.93)

# --- Panel 2(b): Exact Mellin Continuum Hermitian Entanglement & Hub Pinch ---
ax = axes[1]
def _h_bin(f):
    if f <= 1e-15 or f >= 1.0 - 1e-15:
        return 0.0
    return -(f * np.log(f) + (1.0 - f) * np.log(1.0 - f))

def c1_herm_exact(gv):
    T1 = 4.0 * gv**2 * (1.0 + gv**2)
    val, _ = quad(lambda u: _h_bin(0.5 * (1.0 - 1.0 / np.sqrt(1.0 + T1 / np.cosh(u)**2))), 0, 45, epsabs=1e-9, epsrel=1e-9)
    return (6.0 / np.pi**2) * val

def c2_herm_exact(gv):
    def f2(u):
        s2 = np.sinh(u)**2
        return 0.5 * (1.0 - np.sqrt((s2 + (2.0 * gv**2 - 1.0)**2) / (s2 + (2.0 * gv**2 + 1.0)**2)))
    val, _ = quad(lambda u: _h_bin(f2(u)), 0, 45, epsabs=1e-9, epsrel=1e-9)
    return (6.0 / np.pi**2) * val

# Precompute H0 eigen-decompositions & unit-J Cauchy-Hilbert kernels ONCE for Ns = 240, 480
_cache_N = {}
for _Ns in (240, 480):
    _ev0, _U0 = eigh(build_H0(_Ns, 0.5, 1.0))
    _U_occ, _U_emp = _U0[:, :_Ns], _U0[:, _Ns:]
    _e_occ, _e_emp = _ev0[:_Ns], _ev0[_Ns:]
    _b_occ = _U_occ[0, :].conj()
    _b_emp = _U_emp[0, :].conj()
    _K1 = -np.outer(_b_emp, _b_occ.conj()) / (_e_emp[:, None] - _e_occ[None, :])
    _s_emp = np.sum((np.abs(_b_emp)**2)[:, None] / (_e_emp[:, None] - _e_occ[None, :]), axis=0)
    _s_occ = np.sum((np.abs(_b_occ)**2)[None, :] / (_e_emp[:, None] - _e_occ[None, :]), axis=1)
    _K2 = (-_K1) * (_s_emp[None, :] - _s_occ[:, None])
    _cache_N[_Ns] = (_K1, _K2)

def fast_ceff_herm(gv):
    out = []
    for Ns in (240, 480):
        K1, K2 = _cache_N[Ns]
        M1 = gv * K1
        M2 = (gv**2) * K2
        M1hM1 = M1.conj().T @ M1
        I_N = np.eye(Ns, dtype=complex)
        Z_N = np.zeros((Ns, Ns), dtype=complex)
        G00 = I_N + 2.0 * M1hM1
        G01 = 2.0 * (M1.conj().T @ M2)
        G11 = 0.5 * I_N + M1hM1 + 2.0 * (M2.conj().T @ M2)
        L = cholesky(np.block([[G00, G01], [G01.conj().T, G11]]), lower=True)
        H_w2 = np.block([[I_N, Z_N], [Z_N, M1hM1]])
        X2 = solve_triangular(L, H_w2, lower=True)
        Y2 = solve_triangular(L, X2.conj().T, lower=True)
        e2 = np.clip(np.real(np.linalg.eigvalsh(Y2)), 1e-15, 1.0 - 1e-15)
        S2 = float(-0.5 * np.sum(e2*np.log(e2) + (1.0 - e2)*np.log(1.0 - e2)))
        A1A0 = np.block([[Z_N, I_N / np.sqrt(2.0)], [-np.sqrt(2.0)*M1, -np.sqrt(2.0)*M2]])
        R = solve_triangular(L, A1A0.conj().T, lower=True).conj().T
        P_w1 = 0.5 * (R @ R.conj().T)
        P_w1[:Ns, :Ns] += 0.5 * I_N
        e1 = np.clip(np.real(np.linalg.eigvalsh(P_w1)), 1e-15, 1.0 - 1e-15)
        S1 = float(-0.5 * np.sum(e1*np.log(e1) + (1.0 - e1)*np.log(1.0 - e1)))
        out.append((S1, S2))
    return 6.0*(out[1][0] - out[0][0])/np.log(2.0), 6.0*(out[1][1] - out[0][1])/np.log(2.0)

g_grid = np.linspace(0.02, 4.05, 95)
c1_curve = [c1_herm_exact(gv) for gv in g_grid]
c2_curve = [c2_herm_exact(gv) for gv in g_grid]
g_pts = [0.4, 0.6, 1.0/np.sqrt(2.0), 1.0, 1.5, 2.0, 3.0, 4.0]
c1_pts, c2_pts = zip(*[fast_ceff_herm(gv) for gv in g_pts])

ax.axhspan(0.0, 0.5, color="#E3F2FD", alpha=0.45)
ax.axhline(0.5, color="#455A64", ls="--", lw=1.1, label=r"Unitary 1-wire ceiling ($c=\frac{1}{2}$)")
ax.axhline(1.5, color="#78909C", ls=":", lw=1.0, label=r"Total bulk $c_{\mathrm{tot}}=\frac{3}{2}$")
ax.axhline(0.0, color="#6A1B9A", ls="-", lw=1.4, alpha=0.75, label=r"Hub biorth. $c_{\mathrm{eff}}^{(2)}\equiv 0$")
ax.axvline(1.0/np.sqrt(2.0), color="#1B6E2D", ls=":", lw=0.95, alpha=0.75)
ax.text(1.0/np.sqrt(2.0) + 0.06, 0.06, r"$g_{J,\star}$", fontsize=7.2, color="#1B6E2D", va="bottom")
ax.plot(g_grid, c1_curve, "-", color="#1565C0", lw=2.3, label=r"Exact $c_{\mathrm{eff}}^{(1,3),\mathrm{Herm}}(g_J)$")
ax.plot(g_grid, c2_curve, "-", color="#1B6E2D", lw=2.3, label=r"Exact $c_{\mathrm{eff}}^{(2),\mathrm{Herm}}(g_J)$")
ax.plot(g_pts, c1_pts, "s", ms=4.5, color="#1565C0", mfc="white", mew=1.4, label=r"Lattice W1,3 ($N_s\!=\!240\!\to\!480$)", zorder=5)
ax.plot(g_pts, c2_pts, "o", ms=4.5, color="#1B6E2D", mfc="white", mew=1.4, label=r"Lattice W2 ($N_s\!=\!240\!\to\!480$)", zorder=5)

c_cross = c1_herm_exact(1.0)
ax.plot(1.0, c_cross, "*", ms=10.5, color="#B71C1C", zorder=7)
ax.annotate("Tripartite crossing\n" + r"$g_J\!=\!1,\; c_{\mathrm{eff}}\!=\!0.810$",
            xy=(1.0, c_cross), xytext=(1.78, 0.90),
            fontsize=6.4, color="#8E1B1B", ha="center",
            bbox=dict(boxstyle="round,pad=0.17", fc="white", ec="#B71C1C", lw=0.7, alpha=0.95),
            arrowprops=dict(arrowstyle="->", color="#8E1B1B", lw=1.0))

ax.set_xlim(0.0, 4.18); ax.set_ylim(-0.08, 2.04)
ax.set_xlabel(r"Dimensionless Coupling $g_J = J/(2t_{\mathrm{hop}})$ at $\eta=1$")
ax.set_ylabel(r"Entanglement Coefficient $c_{\mathrm{eff}}^{(\alpha)}$")
ax.set_title(r"(b) Exact Mellin $c_{\mathrm{eff}}^{(\alpha),\mathrm{Herm}}(g_J)$ vs. Hub Pinch", pad=8)
ax.legend(loc="upper left", fontsize=6.1, frameon=True, framealpha=0.94, handlelength=1.4, labelspacing=0.20)

# Clean inset positioned in the open gap between c1(g_J) > 1.45 and c2(g_J) < 0.58 (g_J >= 2.5)
Ns_pinch = 25
et_p = np.linspace(0.2, 1.32, 23)
nu2_lo, nu2_hi = [], []
for et in et_p:
    if abs(et - 1.0) < 1e-3:
        F0, _, _, _, _ = frechet_blocks(Ns_pinch, lambda e: 1.0 if e < 0 else 0.0, lambda e: 0.0, lambda e: 0.0, 0.5, 1.0, 0.6)
        e2 = np.sort(np.real(np.linalg.eigvals(F0)))
    else:
        H1 = build_H1(Ns_pinch, 0.5, 1.0, 0.6, 0.6*et, 0.0)
        ev, VR = eig(H1); VL = np.linalg.inv(VR)
        occ = np.real(ev) < 0
        P = VR[:, occ] @ VL[occ, :]
        n1 = 2*Ns_pinch
        e2 = np.sort(np.real(np.linalg.eigvals(P[n1:2*n1, n1:2*n1])))
    nu2_lo.append(e2[Ns_pinch - 1] if et <= 1.0 else e2[0])
    nu2_hi.append(e2[Ns_pinch] if et <= 1.0 else e2[-1])

ax_in = ax.inset_axes([0.615, 0.365, 0.362, 0.250])
ax_in.axhline(0.0, color="#666666", ls="--", lw=0.6)
ax_in.axhline(1.0, color="#666666", ls="--", lw=0.6)
ax_in.axvline(1.0, color="#B71C1C", ls=":", lw=0.9)
ax_in.plot(et_p, nu2_lo, "-", color="#6A1B9A", lw=1.6)
ax_in.plot(et_p, nu2_hi, "-", color="#6A1B9A", lw=1.6)
ax_in.plot([1.0, 1.0], [0.0, 1.0], "o", ms=3.8, color="#B71C1C", zorder=5)
ax_in.set_xlim(0.2, 1.32); ax_in.set_ylim(-0.22, 1.22)
ax_in.set_title(r"Hub biorth. $\nu_k^{(2)}(\eta)$ pinch", fontsize=6.2, pad=2.0)
ax_in.set_xlabel(r"$\eta$", fontsize=6.1, labelpad=0.3)
ax_in.set_yticks([0.0, 1.0])
ax_in.set_xticks([0.2, 0.6, 1.0])
ax_in.tick_params(labelsize=5.8)

# --- Panel 2(c): Complex Defect Pseudo-Entropy Continuation ---
ax = axes[2]
eta_c3 = np.linspace(0.0, 1.38, 85)
g_c3 = 0.6
re_c2, im_c2_p, im_c2_m, re_c3, re_c1 = [], [], [], [], []
for et in eta_c3:
    om2 = (g_c3**2) * (1.0 - et**2)
    T1 = -4.0 * (g_c3**2) * (et**2) * (1.0 + g_c3**2) / (1.0 + om2)**2
    T2 =  4.0 * om2 / (1.0 + om2)**2
    T3 =  4.0 * (g_c3**2) * (1.0 - (g_c3**2)*(et**2)) / (1.0 + om2)**2
    r2, i2p = ceff_cft(T2, +1)
    _,  i2m = ceff_cft(T2, -1)
    r3, _   = ceff_cft(T3, +1)
    r1, _   = ceff_cft(T1, +1)
    re_c2.append(r2); im_c2_p.append(i2p); im_c2_m.append(i2m); re_c3.append(r3); re_c1.append(r1)

ax.axhline(0.0, color="#555555", lw=0.8)
ax.axvline(1.0, color="#B71C1C", ls=":", lw=1.2)
ax.plot(eta_c3, re_c2, "-", color="#1565C0", lw=2.2, label=r"CFT $\mathrm{Re}\,c_{\mathrm{eff}}^{(2)}(\mathcal{T}_2)$")
ax.plot(eta_c3, im_c2_p, "--", color="#E65100", lw=2.0, label=r"CFT $\mathrm{Im}\,c_{\mathrm{eff}}^{(2)}$ ($\cos\phi=0^+$)")
ax.plot(eta_c3, im_c2_m, ":", color="#E65100", lw=1.6, label=r"Opposite branch ($\cos\phi=0^-$)")
ax.plot(eta_c3, re_c3, "-.", color="#1B6E2D", lw=1.6, label=r"Coherent (W3) $\mathrm{Re}\,c_{\mathrm{eff}}^{(3)}$")
ax.plot(eta_c3, re_c1, ":", color="#B71C1C", lw=1.7, label=r"Drain (W1) $\mathrm{Re}\,c_{\mathrm{eff}}^{(1)}$")

def compute_S_arm(Ns, et, cos_phi=1e-5, g_val=0.6):
    t_h = 0.5; J_v = 2*g_val*t_h; K_v = et*J_v
    if abs(et - 1.0) < 1e-12 and abs(cos_phi) < 1e-12:
        f_occ = lambda e: 1.0 if e < 0 else 0.0
        z_fn = lambda e: 0.0
        F0, _, F2, _, _ = frechet_blocks(Ns, f_occ, z_fn, z_fn, t_h, 2*t_h, J_v)
        Ps = [F0 - F2, F0, F0 + F2]
    else:
        H1 = build_H1(Ns, t_h, 2*t_h, J_v, K_v, cos_phi)
        ev, VR = eig(H1)
        VL = np.linalg.inv(VR)
        occ = np.real(ev) < 0
        P = VR[:, occ] @ VL[occ, :]
        n1 = 2*Ns
        Ps = [P[0:n1, 0:n1], P[n1:2*n1, n1:2*n1], P[2*n1:3*n1, 2*n1:3*n1]]
    Ss = []
    for Pa in Ps:
        nuk = np.linalg.eigvals(Pa)
        S = 0.0j
        for v in nuk:
            if abs(v) > 1e-13 and abs(1.0 - v) > 1e-13:
                v_reg = v + (1e-15j if (abs(v.imag) < 1e-13 and v.real < 0) else 0.0)
                omv_reg = (1.0 - v) + (1e-15j if (abs(v.imag) < 1e-13 and (1.0 - v.real) < 0) else 0.0)
                S += -0.5 * (v * np.log(v_reg) + (1.0 - v) * np.log(omv_reg))
        Ss.append(S)
    return Ss

eta_lat = [0.0, 0.30, 0.60, 0.80, 0.92, 1.00, 1.08, 1.20, 1.32]
lat_c2_re, lat_c2_im, lat_res = [], [], []
for et in eta_lat:
    cp = 0.0 if abs(et-1.0) < 1e-12 else 1e-5
    S30 = compute_S_arm(30, et, cp, g_c3)
    S60 = compute_S_arm(60, et, cp, g_c3)
    c2_ext = 6.0 * (S60[1] - S30[1]) / np.log(60.0 / 30.0)
    lat_c2_re.append(c2_ext.real)
    lat_c2_im.append(c2_ext.imag)
    om2 = (g_c3**2)*(1.0 - et**2)
    T2 = 4.0 * om2 / (1.0 + om2)**2
    r2_ex, _ = ceff_cft(T2, +1)
    lat_res.append(c2_ext.real - r2_ex)

ax.plot(eta_lat, lat_c2_re, "o", ms=5.0, color="#4A148C", label=r"Hub $N_s=30\to 60$ $\mathrm{Re}\,c_{\mathrm{eff}}^{(2)}$")
ax.plot(eta_lat, lat_c2_im, "D", ms=4.5, color="#E65100")
ax.set_xlim(0.0, 1.38); ax.set_ylim(-1.12, 1.18)
ax.set_xlabel(r"Dissipation Ratio $\eta = K/J$")
ax.set_ylabel(r"Pseudo-Entropy Coefficient $c_{\mathrm{eff}}^{(\alpha)}$")
ax.set_title(r"(c) Hub Pinch, Both Branches & Residuals ($g_J=0.6$)", pad=8)
ax.legend(loc="lower left", fontsize=7.3, frameon=True, framealpha=0.93)

ax_r = ax.inset_axes([0.16, 0.77, 0.42, 0.19])
ax_r.axhline(0.0, color="#666666", lw=0.7)
ax_r.plot(eta_lat, lat_res, "o-", ms=3.5, lw=1.1, color="#4A148C")
ax_r.set_xlim(0.55, 1.36); ax_r.set_ylim(-0.025, 0.025)
ax_r.set_title(r"$\mathrm{Re}\,c_{\mathrm{eff}}^{(2)}$ resid. ($30\to 60$)", fontsize=7.0, pad=1.5)
ax_r.tick_params(labelsize=6.5)

plt.tight_layout(w_pad=1.6)
plt.savefig("figures/fig2_correlators_pseudoentropy.png", dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 3 (Section 5: UV Completion — Passive-Loss Kitaev Y-Junction,
#           Critical Gap Closing & 1:2 Conditional-vs.-Unconditional Locus)
# ==============================================================================
print("Generating Figure 3 (Kitaev UV completion & 1:2 locus)...")
fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.35))

ax = axes[0]
ax.set_xlim(-1.18, 1.18); ax.set_ylim(-1.15, 1.15); ax.axis("off")
ax.set_title(r"(a) Passive-Loss Y-Junction & Mixed Strip", pad=8)

ax.text(0.0, 1.01, r"Mixed strip: $x=0\; (S_{\mathrm{EP3}})$ to $x=L\; (-\mathbb{I}_3$, NS)",
        ha="center", va="center", fontsize=8.6, fontweight="bold", color="#124076",
        bbox=dict(boxstyle="round,pad=0.28", fc="#EEF4FB", ec="#2B5B84", lw=1.0))

w1_pts = [(-0.22, 0.24), (-0.42, 0.44), (-0.62, 0.64), (-0.82, 0.78)]
w3_pts = [( 0.22, 0.24), ( 0.42, 0.44), ( 0.62, 0.64), ( 0.82, 0.78)]
w2_pts = [( 0.00,-0.12), ( 0.00,-0.38), ( 0.00,-0.64), ( 0.00,-0.88)]

for pts, col in [(w1_pts, "#1B4F9C"), (w3_pts, "#6A1B9A"), (w2_pts, "#1B6E2D")]:
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=col, lw=8, alpha=0.18, solid_capstyle="round")
    ax.plot(xs, ys, color=col, lw=2.3)
    for k, (x, y) in enumerate(pts):
        if k == 0:
            ax.plot(x, y, "o", ms=9.5, mfc="white", mec=col, mew=2.1, zorder=5)
        else:
            ax.plot(x, y, "o", ms=5.0, mfc=col, mec=col, zorder=5)

ax.text(-0.82, 0.88, r"$x=L$ (free $-\mathbb{I}_3$)", fontsize=7.6, color="#1B4F9C", ha="center")
ax.text( 0.82, 0.88, r"$x=L$ (free $-\mathbb{I}_3$)", fontsize=7.6, color="#6A1B9A", ha="center")
ax.text( 0.00,-1.02, r"$x=L$ (free $-\mathbb{I}_3$, opp. sublattice)", fontsize=7.6, color="#1B6E2D", ha="center")

ax.text(-0.88, 0.26, "Wire 1 (Drain)\n" + r"$(c=\frac{1}{2})$", fontsize=8.8, fontweight="bold", color="#1B4F9C", ha="center")
ax.text( 0.88, 0.26, "Wire 3 (Coherent)\n" + r"$(c=\frac{1}{2})$", fontsize=8.8, fontweight="bold", color="#6A1B9A", ha="center")
ax.text( 0.58,-0.58, "Wire 2 (Hub)\n" + r"$(c=\frac{1}{2})$", fontsize=8.8, fontweight="bold", color="#1B6E2D", ha="center")

ax.text(-0.24, 0.37, r"$\gamma_{1,1}$", fontsize=8.8, color="#1B4F9C", ha="center")
ax.text( 0.24, 0.37, r"$\gamma_{3,1}$", fontsize=8.8, color="#6A1B9A", ha="center")
ax.text( 0.14,-0.16, r"$\gamma_{2,1}$", fontsize=8.8, color="#1B6E2D", ha="left")

ax.annotate("", xy=(-0.18, 0.17), xytext=(-0.03,-0.05),
            arrowprops=dict(arrowstyle="<->", color="#A31515", lw=2.0, ls="--"))
ax.annotate("", xy=( 0.18, 0.17), xytext=( 0.03,-0.05),
            arrowprops=dict(arrowstyle="<->", color="#1B6E2D", lw=2.0))
ax.text(-0.56,-0.06, "Passive loss $K$\n" + r"$L_{\mathrm{d}}=\sqrt{2K}\,d$", fontsize=8.3, color="#A31515", fontweight="bold", ha="center")
ax.text( 0.58,-0.06, "Coherent $J$\n" + r"$\frac{\mathrm{i}}{2}J\gamma_{2,1}\gamma_{3,1}$", fontsize=8.3, color="#1B6E2D", fontweight="bold", ha="center")

ax.annotate("", xy=(-0.55,-0.52), xytext=(-0.14, 0.04),
            arrowprops=dict(arrowstyle="->", color="#A31515", lw=1.4, ls=":"))
ax.text(-0.63,-0.68, "Biased Normal Drain\n" + r"$d=\frac{1}{2}(\gamma_{2,1}+\mathrm{i}\gamma_{1,1})$" + "\n" + r"$eV \gg 4t_{\mathrm{hop}}+J+K$",
        ha="center", va="center", fontsize=7.6, color="#7A1111",
        bbox=dict(boxstyle="round,pad=0.30", fc="#FDF2F2", ec="#A31515", lw=1.0))

ax = axes[1]
Ns_b = 18; t_hop = 0.5
mus = np.linspace(0.05, 1.55, 80)
E_levels = np.zeros((len(mus), 4))
for i, m in enumerate(mus):
    H0 = build_H0(Ns_b, t_hop, m)
    ev = np.sort(np.linalg.eigvalsh(H0))
    E_levels[i, :] = ev[Ns_b:Ns_b+4]
ax.axvspan(0.05, 1.0, color="#E8F5E9", alpha=0.55)
ax.axvspan(1.0, 1.55, color="#F3E5F5", alpha=0.45)
ax.axvline(1.0, color="#A31515", ls="--", lw=1.6)
ax.plot(mus, np.abs(1.0 - mus), ":", color="#333333", lw=1.5, label=r"Bulk gap $|2t_{\mathrm{hop}}-\mu|$")
ax.plot(mus, E_levels[:, 0], color="#B71C1C", lw=2.3, label=r"Lowest triplet ($n=1$)")
for k, alp in [(1, 0.95), (2, 0.65), (3, 0.42)]:
    ax.plot(mus, E_levels[:, k], color="#1565C0", lw=1.7, alpha=alp, label=(r"Virasoro tower ($n\geq 2$)" if k==1 else None))
ax.set_xlim(0.05, 1.55); ax.set_ylim(-0.02, 1.06)
ax.set_xlabel(r"Bulk Chemical Potential $\mu / (2t_{\mathrm{hop}})$")
ax.set_ylabel(r"Triplet Energies $E_n / (2t_{\mathrm{hop}})$")
ax.set_title("(b) Critical Gap Closing & Virasoro Tower", pad=8)
ax.text(0.50, 0.92, "Topological Bulk\n(0D MZM Triplet)", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.80))
ax.text(1.33, 0.92, "Trivial\nGapped", ha="center", va="top", fontsize=8.4, fontweight="bold", color="#4A148C",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="none", alpha=0.80))
ax.annotate("Critical Size-3 Sector\n" + r"($E_1 \simeq \pi v / 2L$)",
            xy=(1.0, E_levels[np.argmin(np.abs(mus-1.0)), 0]), xytext=(0.45, 0.30),
            fontsize=8.2, fontweight="bold", color="#8E1B1B", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#8E1B1B", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#8E1B1B", lw=1.3, connectionstyle="arc3,rad=0.18"))
ax.legend(loc="lower left", frameon=True, framealpha=0.92, fontsize=8.0)

ax = axes[2]
etas = np.linspace(0.0, 2.6, 500)
ep3_re = np.where(etas <= 1.0, np.sqrt(np.maximum(0.0, 1.0 - etas**2)), 0.0)
ep2_im = np.where(etas <= 2.0, np.sqrt(np.maximum(0.0, 1.0 - (etas/2.0)**2)), 0.0)
ep2_re1 = np.where(etas <= 2.0, etas/2.0, etas/2.0 + np.sqrt(np.maximum(0.0, (etas/2.0)**2 - 1.0)))
ep2_re2 = np.where(etas <= 2.0, etas/2.0, etas/2.0 - np.sqrt(np.maximum(0.0, (etas/2.0)**2 - 1.0)))
ax.plot(etas, ep3_re, color="#B71C1C", lw=2.3, label=r"No-click $|\mathrm{Re}\,E_\pm|/J$ (1-p. $\mathrm{EP3}$ at $\eta=1$)")
ax.plot(etas, ep2_im, "--", color="#1565C0", lw=2.2, label=r"Rapidity $|\mathrm{Im}\,\lambda_X|/J$ ($\mathrm{rEP2}$ at $\eta=2$)")
ax.plot(etas, ep2_re1, "-.", color="#1B6E2D", lw=1.7, label=r"Vertex decay $-\mathrm{Re}\,\lambda_X/J$")
ax.plot(etas, ep2_re2, "-.", color="#1B6E2D", lw=1.7)
ax.axvline(1.0, color="#B71C1C", ls=":", lw=1.2)
ax.axvline(2.0, color="#1565C0", ls=":", lw=1.2)
ax.plot(1.0, 0.0, "o", ms=7, color="#B71C1C", zorder=6)
ax.plot(2.0, 0.0, "o", ms=7, color="#1565C0", zorder=6)
ax.annotate("No-click 1-p. EP3\n" + r"($\eta=1$)", xy=(1.0, 0.02), xytext=(0.48, 0.38),
            ha="center", fontsize=8.2, fontweight="bold", color="#8E1B1B",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#8E1B1B", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#8E1B1B", lw=1.2))
ax.annotate("Rapidity rEP2\n" + r"($\eta=2$)", xy=(2.0, 0.02), xytext=(1.55, 0.35),
            ha="center", fontsize=8.2, fontweight="bold", color="#124076",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#124076", lw=0.9),
            arrowprops=dict(arrowstyle="->", color="#124076", lw=1.2))
ax.set_xlim(0.0, 2.6); ax.set_ylim(-0.05, 2.35)
ax.set_xlabel(r"Dissipation Ratio $\eta = K/J$")
ax.set_ylabel(r"Vertex Spectrum $|\lambda|/J$")
ax.set_title("(c) 1-p. EP3 vs. Rapidity rEP2 (1:2 Locus)", pad=8)
ax.legend(loc="upper left", frameon=True, framealpha=0.92, fontsize=7.8)

plt.tight_layout(w_pad=1.6)
plt.savefig("figures/fig3_architecture_tpt_lindblad.png", dpi=300, bbox_inches="tight")
plt.close()

# ==============================================================================
# FIGURE 4 (Section 5: Real-Time No-Click vs. Retarded Dynamics, Many-Body
#           No-Click Survival Ratios, & Finite-Gap Scaling Function F(x))
# ==============================================================================
print("Generating Figure 4 (Real-time dynamics & finite-gap scaling)...")
fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.45))

# --- Panel 4(a): Real-Time Conditional (Mode-1) vs. Physical Wire-Basis Retarded G^R ---
ax = axes[0]
Ns_3b = 12; t_hop = 0.5; J_3b = 0.6; K_3b = 0.6
T_rt_12 = 2.0 * (Ns_3b + 0.5) / (2.0 * t_hop)  # 2 L_eff / v = 25.0
t_phys = np.linspace(0.0, 6.0 * T_rt_12, 240)
X_12 = build_X_full(Ns_3b, t_hop, 2*t_hop, J_3b, K_3b)
H0_12 = build_H0(Ns_3b, t_hop, 2*t_hop)
ev0_12, U0_12 = eigh(H0_12)
idx1_12 = np.where(ev0_12 > 1e-12)[0][0]
psi1_12 = U0_12[:, idx1_12]
p_12 = abs(psi1_12[0])**2
B12_mat = np.zeros((2*Ns_3b, 2*Ns_3b), dtype=complex); B12_mat[0, 0] = 1.0
n1 = 2*Ns_3b
H_tilde = np.zeros((6*Ns_3b, 6*Ns_3b), dtype=complex)
H_tilde[0:n1, 0:n1] = H0_12
H_tilde[n1:2*n1, n1:2*n1] = H0_12
H_tilde[2*n1:3*n1, 2*n1:3*n1] = H0_12
H_tilde[0:n1, n1:2*n1] = J_3b * B12_mat
H_tilde[n1:2*n1, 2*n1:3*n1] = J_3b * B12_mat

P_psi1 = np.zeros((6*Ns_3b, 3), dtype=complex)
for k_ch in range(3):
    P_psi1[k_ch*n1:(k_ch+1)*n1, k_ch] = psi1_12

g00_c, g01_c, g02_c, gR23_mode, gR23_site = [], [], [], [], []
evX, VX = eig(X_12)
VX_inv = np.linalg.inv(VX)
dt_4a = t_phys[1] - t_phys[0]
E_step = expm(-1j * H_tilde * dt_4a)
E_ht = np.eye(6*Ns_3b, dtype=complex)
for idx_tp, tp in enumerate(t_phys):
    if idx_tp > 0:
        E_ht = E_ht @ E_step
    sub_c = P_psi1.conj().T @ E_ht @ P_psi1
    g00_c.append(abs(sub_c[0, 0]))
    g01_c.append(abs(sub_c[0, 1]))
    g02_c.append(abs(sub_c[0, 2]))
    E_X = VX @ np.diag(np.exp(evX * tp)) @ VX_inv
    gR23_mode.append(abs(psi1_12.conj().T @ E_X[n1:2*n1, 2*n1:3*n1] @ psi1_12))
    gR23_site.append(abs(E_X[n1, 2*n1]))

t_rt = t_phys / T_rt_12
x_sec = J_3b * p_12 * t_phys
ax.plot(t_rt, g00_c, color="#1565C0", lw=2.0, label=r"No-click $|G^{\mathrm{cond},(1)}_{00}| = 1$")
ax.plot(t_rt, g01_c, color="#1B6E2D", lw=2.1, label=r"No-click $|G^{\mathrm{cond},(1)}_{01}| \simeq Jp\,t_{\mathrm{phys}}$")
ax.plot(t_rt, g02_c, color="#B71C1C", lw=2.2, label=r"No-click $|G^{\mathrm{cond},(1)}_{02}| \simeq \frac{1}{2}(Jp\,t_{\mathrm{phys}})^2$")
ax.plot(t_rt, x_sec, "--", color="#111111", lw=1.1, alpha=0.75)
ax.plot(t_rt, 0.5 * x_sec**2, ":", color="#111111", lw=1.2, alpha=0.80, label=r"Exact guides: $Jp\,t_{\mathrm{phys}}$, $\frac{1}{2}(Jp\,t_{\mathrm{phys}})^2$")
ax.set_xlim(0.0, 6.0); ax.set_ylim(-0.5, 28.0)
ax.set_xlabel(r"Real Time $t_{\mathrm{phys}} / T_{\mathrm{rt}}$ ($T_{\mathrm{rt}}=2L_{\mathrm{eff}}/v$)")
ax.set_ylabel(r"Conditional Mode-1 $|G^{\mathrm{cond},(1)}_{0k}|$ ($U$-basis)")
ax.set_title(r"(a) No-Click $\mathcal{O}(t_{\mathrm{phys}}^2)$ vs. Retarded $G^R$", pad=8)
ax.legend(loc="upper left", fontsize=7.0, frameon=True, framealpha=0.93)

ax_in = ax.inset_axes([0.13, 0.34, 0.52, 0.31])
mask_in = t_rt <= 4.0
ax_in.plot(t_rt[mask_in], np.array(gR23_mode)[mask_in], color="#111111", lw=1.5, label=r"Mode-1")
ax_in.plot(t_rt[mask_in], np.array(gR23_site)[mask_in], color="#607D8B", lw=1.0, alpha=0.85, label=r"Site $j=1$")
ax_in.set_xlim(0.0, 4.0); ax_in.set_ylim(0.0, 0.68)
ax_in.set_title(r"Uncond. wire $|G^R_{23}(t_{\mathrm{phys}})|/2$ (damped)", fontsize=6.7, pad=2)
ax_in.set_xlabel(r"$t_{\mathrm{phys}}/T_{\mathrm{rt}}$", fontsize=6.8, labelpad=0.8)
ax_in.tick_params(labelsize=6.5)
ax_in.legend(loc="upper right", fontsize=5.8, frameon=True, framealpha=0.90)
for m_mark in [1, 2, 3]:
    ax_in.axvline(m_mark, color="#90A4AE", ls=":", lw=0.8)

# --- Panel 4(b): Exact Many-Body Fock & Gaussian Determinant Survival Ratios ---
ax = axes[1]
def build_sparse_fock(Ns, t_h=0.5, mu=1.0, J=0.25, K=0.25):
    M = 3 * Ns; dim = 1 << M
    states = np.arange(dim, dtype=np.int64)
    rows, cols, data = [], [], []
    diag = np.full(dim, -0.5j * K, dtype=complex)
    def jw_p(st, p):
        x = st & ((1 << p) - 1)
        cnt = np.zeros_like(x)
        for b in range(p): cnt += (x >> b) & 1
        return np.where((cnt & 1) == 0, 1.0, -1.0)
    for p in range(M): diag += mu * (((states >> p) & 1) - 0.5)
    for w in range(3):
        base = w * Ns
        for j in range(Ns - 1):
            p, q = base + j, base + j + 1
            bp, bq = (states >> p) & 1, (states >> q) & 1
            for mask in [(bp == 0) & (bq == 1), (bp == 0) & (bq == 0)]:
                src = states[mask]; dst = src ^ (1 << p) ^ (1 << q)
                rows.extend([dst, src]); cols.extend([src, dst])
                data.extend([np.full(len(src), -t_h, dtype=complex), np.full(len(src), -t_h, dtype=complex)])
    for pa, pb, coeff in [(Ns, 2*Ns, 0.5j*J), (0, Ns, -0.5*K)]:
        sgn = jw_p(states, pa) * jw_p(states, pb)
        rows.append(states ^ (1 << pa) ^ (1 << pb)); cols.append(states); data.append(coeff * sgn)
    rows.append(states); cols.append(states); data.append(diag)
    return csr_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(dim, dim))

def apply_maj_fock(psi, wire, m_idx, Ns):
    M = 3 * Ns; p = wire * Ns + (m_idx // 2); dim = 1 << M
    states = np.arange(dim, dtype=np.int64)
    x = states & ((1 << p) - 1)
    cnt = np.zeros_like(x)
    for b in range(p): cnt += (x >> b) & 1
    sgn = np.where((cnt & 1) == 0, 1.0, -1.0)
    dst = states ^ (1 << p)
    out = np.zeros_like(psi)
    if (m_idx % 2) == 0:
        out[dst] = sgn * psi
    else:
        occ = (states >> p) & 1
        out[dst] = np.where(occ == 0, 1j, -1j) * sgn * psi
    return out

Ns_mb = 5; g_mb = 0.25; J_mb = K_mb = 2*g_mb*0.5; T_rt_5 = 2*(Ns_mb + 0.5)/1.0  # 2 L_eff / v
H_b5 = build_sparse_fock(Ns_mb, 0.5, 1.0, 0.0, 0.0)
H_e5 = build_sparse_fock(Ns_mb, 0.5, 1.0, J_mb, K_mb)
_, evc5 = eigsh(H_b5, k=2, which='SA')
psi0_5 = evc5[:, 0].astype(complex); psi0_5 /= np.linalg.norm(psi0_5)
H0_5 = build_H0(Ns_mb, 0.5, 1.0)
ev5, U5 = eigh(H0_5)
phi1_5 = U5[:, np.where(ev5 > 1e-12)[0][0]]
def mk_m5(psi, w, phi):
    out = np.zeros_like(psi)
    for m, c in enumerate(phi):
        if abs(c) > 1e-14: out += c * apply_maj_fock(psi, w, m, Ns_mb)
    return out
phi_c5 = phi1_5.conj() if np.linalg.norm(mk_m5(psi0_5, 0, phi1_5)) < 1e-8 else phi1_5
psi_w5 = [mk_m5(psi0_5, w, phi_c5) for w in range(3)]
psi_w5 = [v / np.linalg.norm(v) for v in psi_w5]

t_mb = np.linspace(0.0, 2.0 * T_rt_5, 65)
p0_vac5 = np.sum(np.abs(expm_multiply(-1j * H_e5, psi0_5, start=0, stop=2.0*T_rt_5, num=65))**2, axis=1)
p0_w5 = [np.sum(np.abs(expm_multiply(-1j * H_e5, v, start=0, stop=2.0*T_rt_5, num=65))**2, axis=1) for v in psi_w5]
tr_mb = t_mb / T_rt_5

Ns_g40 = 40; T_rt_40 = 2.0 * (Ns_g40 + 0.5)  # 2 L_eff / v
H0_40 = build_H0(Ns_g40, 0.5, 1.0)
ev40, U40 = eigh(H0_40)
H1_40 = build_H1(Ns_g40, 0.5, 1.0, J_mb, K_mb)
V_neg40 = U40[:, :Ns_g40]
V_vac40 = np.zeros((6*Ns_g40, 3*Ns_g40), dtype=complex)
for w in range(3):
    V_vac40[w*2*Ns_g40:(w+1)*2*Ns_g40, w*Ns_g40:(w+1)*Ns_g40] = V_neg40
V_exc40 = []
for w in range(3):
    Vw = V_vac40.copy()
    Vw[w*2*Ns_g40:(w+1)*2*Ns_g40, w*Ns_g40 + (Ns_g40 - 1)] = U40[:, Ns_g40]
    V_exc40.append(Vw)

tr_40 = np.linspace(0.0, 2.0, 17)
rat40 = np.zeros((3, len(tr_40)))
for idx_t, tr in enumerate(tr_40):
    T_mat = expm(-1j * H1_40 * (tr * T_rt_40))
    TV_v = T_mat @ V_vac40
    dv = np.sqrt(np.real(np.linalg.det(TV_v.conj().T @ TV_v)))
    for w in range(3):
        TV_w = T_mat @ V_exc40[w]
        dw = np.sqrt(np.real(np.linalg.det(TV_w.conj().T @ TV_w)))
        rat40[w, idx_t] = dw / dv

x_ideal = 2.0 * g_mb * tr_mb
ax.plot(tr_mb, p0_w5[0]/p0_vac5, "-",  color="#B71C1C", lw=2.1, label=r"Fock $N_s=5$ W1")
ax.plot(tr_mb, p0_w5[1]/p0_vac5, "--", color="#1565C0", lw=2.0, label=r"Fock $N_s=5$ W2")
ax.plot(tr_mb, p0_w5[2]/p0_vac5, "-.", color="#1B6E2D", lw=2.1, label=r"Fock $N_s=5$ W3 (no $x^2$)")
ax.plot(tr_40, rat40[0], "o", ms=4.2, color="#B71C1C", mfc="white", mew=1.3, label=r"Gauss det $N_s=40$ ($2^{120}$)")
ax.plot(tr_40, rat40[1], "s", ms=3.9, color="#1565C0", mfc="white", mew=1.3)
ax.plot(tr_40, rat40[2], "^", ms=4.2, color="#1B6E2D", mfc="white", mew=1.3)
ax.plot(tr_mb, 1.0 + 2*x_ideal**2 + 0.5*x_ideal**4, ":", color="#B71C1C", lw=1.2, alpha=0.75)
ax.plot(tr_mb, 1.0 + 2*x_ideal**2, ":", color="#1565C0", lw=1.2, alpha=0.75)
ax.plot(tr_mb, 1.0 + 0.5*x_ideal**4, ":", color="#1B6E2D", lw=1.2, alpha=0.75)
ax.set_xlim(0.0, 2.0); ax.set_ylim(0.92, 3.65)
ax.set_xlabel(r"Real Time $t_{\mathrm{phys}} / T_{\mathrm{rt}}$ ($g_J=0.25$, $T_{\mathrm{rt}}=2L_{\mathrm{eff}}/v$)")
ax.set_ylabel(r"No-Click Ratio $p_0^{\mathrm{W}\alpha}(t_{\mathrm{phys}}) / p_0^{\mathrm{vac}}(t_{\mathrm{phys}})$")
ax.set_title(r"(b) Many-Body No-Click: Fock & Gauss Det.", pad=8)
ax.legend(loc="upper left", fontsize=7.3, frameon=True, framealpha=0.92)
ax.text(1.94, 1.56, r"Dotted: ideal $3$-ch." + "\n" + r"W3: $1+\frac{1}{2}x^4$",
        ha="right", va="center", fontsize=7.6, color="#37474F",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CFD8DC", alpha=0.92))

# --- Panel 4(c): Universal Critical-Fan Scaling Function F(x) ---
ax = axes[2]
def F_exact(x):
    if abs(x + 1.0) < 1e-10:
        return 1.5
    elif x > -1.0:
        y = brentq(lambda y_: y_*np.cos(y_) + x*np.sin(y_), 1e-9, np.pi - 1e-9)
        return y**2 / (y**2 + x**2 + x)
    else:
        u = brentq(lambda u_: u_*np.cosh(u_) + x*np.sinh(u_), 1e-9, max(20.0, 2.0*abs(x)))
        return u**2 / (u**2 - x**2 - x)

xs_c = np.linspace(-6.0, 6.0, 300)
Fs_c = [F_exact(xv) for xv in xs_c]
ax.axvspan(-1.0, 1.0, color="#FFF8E1", alpha=0.85, label=r"Critical fan ($|x|\leq 1$)")
ax.axvline(0.0, color="#B71C1C", ls="--", lw=1.2)
ax.axvline(-1.0, color="#1B6E2D", ls=":", lw=1.2)
ax.axhline(1.0, color="#90A4AE", ls=":", lw=1.0)
ax.plot(xs_c, Fs_c, "-", color="#B71C1C", lw=2.3, label=r"Continuum $\mathcal{F}(x)$")

xs_pts = np.linspace(-6.0, 6.0, 25)
for Ns_f, mk, col in [(20, "o", "#1565C0"), (40, "s", "#1B6E2D"), (80, "^", "#E65100")]:
    vals = []
    for xv in xs_pts:
        mu_v = 1.0 + xv / Ns_f
        H0_f = build_H0(Ns_f, 0.5, mu_v)
        ev_f, U_f = eigh(H0_f)
        idx_f = np.where(ev_f > 1e-12)[0][0]
        vals.append(Ns_f * abs(U_f[0, idx_f])**2)
    ax.plot(xs_pts, vals, mk, ms=4.3, color=col, label=rf"Lattice $N_s={Ns_f}$")

ax.plot(-1.0, 1.5, "D", ms=6.8, color="#1B6E2D", zorder=6)
ax.plot( 0.0, 1.0, "o", ms=6.5, color="#B71C1C", zorder=6)
ax.annotate(r"Threshold $x=-1,\;\mathcal{F}=\frac{3}{2}$", xy=(-1.0, 1.5), xytext=(-3.5, 1.55),
            fontsize=7.9, fontweight="bold", color="#1B5E20", ha="center",
            bbox=dict(boxstyle="round,pad=0.22", fc="#F1F8E9", ec="#2E7D32", lw=0.8),
            arrowprops=dict(arrowstyle="->", color="#1B5E20", lw=1.1))
ax.text(-3.5, 5.25, "Topological\n" + r"($\mathcal{F}\sim|x|=L/\xi$)", ha="center", fontsize=8.0, fontweight="bold", color="#1B5E20",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#2E7D32", alpha=0.88))
ax.text( 3.6, 2.45, "Trivial Gapped\n" + r"($\mathcal{F}\sim\pi^2/x^2$)", ha="center", fontsize=8.0, fontweight="bold", color="#4A148C",
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#6A1B9A", alpha=0.88))
ax.set_xlim(-6.2, 6.2); ax.set_ylim(-0.05, 6.35)
ax.set_xlabel(r"Scaling Variable $x = (\mu - 2t_{\mathrm{hop}})L/v = \pm L/\xi$")
ax.set_ylabel(r"Normalized Coupling $\beta_1(\mu,L)/\beta_{\mathrm{CFT}}$")
ax.set_title("(c) Finite-Gap Scaling Collapse", pad=8)
ax.legend(loc="upper right", fontsize=7.6, frameon=True, framealpha=0.92)

plt.tight_layout(w_pad=1.6)
plt.savefig("figures/fig4_realtime_and_fan.png", dpi=300, bbox_inches="tight")
plt.close()

print("All four figures generated.")
