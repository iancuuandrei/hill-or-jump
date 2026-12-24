"""Numerical certificates for docs/MATHEMATICAL_MODEL.md (float64, CPU, no training)."""
# ruff: noqa: E731, E741, B023, I001

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from numpy.polynomial import Polynomial
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expi, lambertw


@pytest.fixture(scope="module", autouse=True)
def _fp64_module_scope():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


E1 = math.e


# ---------- shared closed forms ----------
def d_alpha(alpha):
    """D_alpha > 1 solving exp(D-1)/D = alpha."""
    return -lambertw(-1.0 / (E1 * alpha), -1).real


def rho_c(alpha):
    """Critical width ratio sigma/b (Thm 1.1)."""
    return (2.0 * (1.0 + d_alpha(alpha))) ** -0.5


def E_b(u, kappa, b):
    return 0.5 * kappa * u**2 * torch.exp(-(u**2) / b**2)


def dE_b(u, kappa, b):
    return kappa * u * (1 - u**2 / b**2) * np.exp(-(u**2) / b**2)


def hill(q, a):
    return a * torch.exp(-0.5 * q)


def grad_hess(f, x):
    x = torch.as_tensor(x, dtype=torch.float64)
    return torch.func.grad(f)(x), torch.func.hessian(f)(x)


def flow(field, z0, T, event=None):
    return solve_ivp(lambda t, z: -field(z), (0, T), np.asarray(z0, float), method="LSODA",
                     rtol=1e-10, atol=1e-12, events=event)


# ---------- 1. Theorem 1.1 + Corollary 1.2 ----------
def test_thm1_critical_width_and_golden_ratio_hill():
    for alpha in (1.05, 1.5, 2.0, 5.0):
        def needed(D):  # max_{x in [0,1]} (1-x) e^{Dx}, computed numerically
            r = minimize_scalar(lambda x: -(1 - x) * math.exp(D * x), bounds=(0, 1), method="bounded",
                                options={"xatol": 1e-13})
            return max(1.0, -r.fun)
        D_num = brentq(lambda D: needed(D) - alpha, 1.0 + 1e-9, 50, xtol=1e-13)
        assert abs((2 * (1 + D_num)) ** -0.5 - rho_c(alpha)) < 1e-7
    assert abs(rho_c(1.5) - 0.3959761556) < 1e-9
    # minimum-height hill: sigma/b = 1/(sqrt2*phi), height = (e^phi/phi^3) * barrier height
    phi = (1 + 5**0.5) / 2
    def height(s):  # units kappa = b = 1
        D = 1 / (2 * s * s) - 1
        return s * s * (math.exp(D - 1) / D if D > 1 else 1.0)
    r = minimize_scalar(height, bounds=(0.25, 0.9), method="bounded", options={"xatol": 1e-12})
    assert abs(r.x - 1 / (math.sqrt(2) * phi)) < 1e-6
    assert abs(r.fun / (1 / (2 * E1)) - math.exp(phi) / phi**3) < 1e-10


# ---------- 2. Theorem 1.1(iii) + Corollary 1.3 ----------
def test_thm1_spurious_minimum_below_threshold_and_lifetime():
    kappa, b, alpha = 3.0, 0.7, 1.5
    s = 0.85 * rho_c(alpha) * b
    D = b**2 / (2 * s**2) - 1
    arg = -alpha * D * math.exp(-D)
    x1 = 1 + lambertw(arg, -1).real / D
    x2 = 1 + lambertw(arg, 0).real / D
    assert 0 < x1 < 1 - 1 / D < x2 < 1
    F = lambda u: E_b(u, kappa, b) + hill(u**2 / s**2, alpha * kappa * s**2)
    g0, h0 = grad_hess(F, 0.0)
    assert abs(g0) < 1e-12 and abs(h0 - (1 - alpha) * kappa) < 1e-12  # origin strictly unstable
    for x, sign in ((x1, 1), (x2, -1)):
        g, h = grad_hess(F, b * math.sqrt(x))
        assert abs(g) < 1e-10
        assert abs(h - 2 * kappa * x * math.exp(-x) * (D * (1 - x) - 1)) < 1e-9 and sign * h > 0
    dF = lambda u, sg: dE_b(u, kappa, b) - alpha * kappa * u * np.exp(-(u**2) / (2 * sg**2))
    end = flow(lambda z: dF(z, s), [1e-3], 200).y[0, -1]
    assert abs(end - b * math.sqrt(x1)) < 1e-6 and end < b  # trapped before the ridge
    grid = np.linspace(1e-6, b, 200001)
    assert dF(grid, 1.001 * rho_c(alpha) * b).max() < 0 < dF(grid, 0.999 * rho_c(alpha) * b).max()
    # decaying hill: lifetime tau from Cor. 1.3 suffices to cross u = b
    sg, u0 = 0.6 * b, 1e-3
    Dg = b**2 / (2 * sg**2) - 1
    K = kappa * (math.exp(Dg - 1) / Dg if Dg > 1 else 1.0)
    beta0, bmin = 2 * K, 1.5 * K
    T_cross = 0.5 * (expi(b**2 / (2 * sg**2)) - expi(u0**2 / (2 * sg**2))) / (bmin - K)
    tau = T_cross / math.log(beta0 / bmin)
    sol = solve_ivp(lambda t, u: -(dE_b(u, kappa, b) - beta0 * math.exp(-t / tau) * u
                                   * np.exp(-(u**2) / (2 * sg**2))),
                    (0, T_cross), [u0], rtol=1e-10, atol=1e-12)
    assert sol.y[0, -1] >= b


# ---------- 3. Theorem 1.4 + 1.5 ----------
def test_thm1_inertia_leakage_and_valley_reduction():
    rng = np.random.default_rng(0)
    for d, r in ((5, 1), (6, 2), (6, 4)):
        Q = np.linalg.qr(rng.normal(size=(d, d)))[0]
        H = Q @ np.diag(rng.uniform(0.5, 6.0, d)) @ Q.T
        L, mu = rng.normal(size=(d, r)), rng.normal(size=d)
        tH, tL, tmu = map(torch.as_tensor, (H, L, mu))
        for a in (0.05, 0.5, 2.0, 10.0):
            F = lambda z: 0.5 * (z - tmu) @ tH @ (z - tmu) + hill(((z - tmu) @ tL).pow(2).sum(), a)
            _, HF = grad_hess(F, mu)
            assert np.abs(HF.numpy() - (H - a * L @ L.T)).max() < 1e-10
            index = int((np.linalg.eigvalsh(HF.numpy()) < 0).sum())
            assert index == int((np.linalg.eigvalsh(a * L.T @ np.linalg.solve(H, L)) > 1).sum()) <= r
            z = mu + rng.normal(size=d) * 0.3  # off-centre closed-form derivatives
            w, amp = L.T @ (z - mu), a * math.exp(-0.5 * ((L.T @ (z - mu)) ** 2).sum())
            g, h = grad_hess(lambda q: hill(((q - tmu) @ tL).pow(2).sum(), a), z)
            assert np.abs(g.numpy() + amp * L @ w).max() < 1e-10
            assert np.abs(h.numpy() - amp * L @ (np.outer(w, w) - np.eye(r)) @ L.T).max() < 1e-10
        v = L[:, 0] / np.linalg.norm(L[:, 0])
        beta_c = 1 / (v @ np.linalg.solve(H, v))
        assert beta_c <= v @ H @ v + 1e-12
        assert abs(np.linalg.eigvalsh(H - beta_c * np.outer(v, v))[0]) < 1e-10
        lam, W = np.linalg.eigh(H - 1.7 * (v @ H @ v) * np.outer(v, v))
        B = np.linalg.qr(np.column_stack([v, rng.normal(size=(d, d - 1))]))[0][:, 1:]
        t = np.linalg.solve(B.T @ H @ B - lam[0] * np.eye(d - 1), B.T @ H @ v)
        w1 = W[:, 0]
        assert abs(np.linalg.norm(B.T @ w1) / abs(v @ w1) - np.linalg.norm(t)) < 1e-9
    # valley reduction: v = e_u is NOT an eigenvector, yet the 1D threshold is exact
    kappa, b, m, c, alpha = 2.0, 1.0, 5.0, 0.8, 1.5
    H0 = grad_hess(lambda z: E_b(z[0], kappa, b) + 0.5 * m * (z[1] - c * z[0]) ** 2, np.zeros(2))[1].numpy()
    assert abs(H0[0, 1]) > 1 and abs(1 / np.linalg.inv(H0)[0, 0] - kappa) < 1e-10
    def field(z, s):
        w = z[1] - c * z[0]
        return np.array([dE_b(z[0], kappa, b) - alpha * kappa * z[0] * np.exp(-z[0] ** 2 / (2 * s * s))
                         - m * c * w, m * w])
    for ratio, escapes in ((0.95, False), (1.05, True)):
        s = ratio * rho_c(alpha) * b
        ev = lambda t, z: z[0] - 1.05 * b
        ev.terminal = True
        sol = flow(lambda z: field(z, s), 1e-2 * np.array([1.0, c]), 400, ev)  # kick along H^{-1} v
        assert (len(sol.t_events[0]) > 0) is escapes


# ---------- 4. Proposition 1.6 ----------
def test_thm1_required_strength_probe_certificates():
    rng = np.random.default_rng(1)
    for _ in range(20):
        d, n = 4, 6
        Wm, cf = rng.normal(size=(n, d)), rng.normal(size=n)  # E = sum c_i cos(w_i.z), grad E(0) = 0
        nw = np.linalg.norm(Wm, axis=1)
        L1, L2 = (np.abs(cf) * nw**2).sum(), (np.abs(cf) * nw**3).sum()
        v = rng.normal(size=d)
        v /= np.linalg.norm(v)
        r, s = 1.2, 0.8
        p = Wm @ v
        g = lambda t: -(cf * p * np.sin(np.multiply.outer(t, p))).sum(-1)
        psi = lambda t: np.maximum(g(t), 0) / t * np.exp(t**2 / (2 * s * s))
        K = max(psi(np.linspace(1e-6, r, 400001)).max(), 0.0)
        for N in (8, 32, 128):
            t = np.linspace(0, r, N + 1)[1:]
            D, ex = r / N, np.exp(t**2 / (2 * s * s))
            K_hat, K2 = psi(t).max(), (psi(t) + 0.5 * L2 * D * ex).max()
            K1 = max(L1 * ex[0], (np.minimum(L1, (np.maximum(g(t[1:]), 0) + L1 * D) / t[:-1]) * ex[1:]).max())
            assert K_hat <= K + 1e-9 and K <= K2 + 1e-9 and K <= K1 + 1e-9
            assert K2 - K_hat <= 0.5 * L2 * D * ex[-1] + 1e-12
    b, s, kap = 1.0, 0.33, 2.0  # on E_b the functional equals kappa*exp(D-1)/D
    D = b**2 / (2 * s * s) - 1
    t = np.linspace(1e-6, b, 2_000_001)
    assert abs((np.maximum(dE_b(t, kap, b), 0) / t * np.exp(t**2 / (2 * s * s))).max()
               - kap * math.exp(D - 1) / D) < 1e-6


# ---------- shared landscape of Theorem 2 ----------
A, R1, B, R2, G = -1.0, 0.0, 1.0, 2.25, 4.0
DU = 0.1 * Polynomial.fromroots([A, R1, B, R2, G])
U = DU.integ()


def critical_points(dF, lo, hi, n=40000):
    x = np.linspace(lo, hi, n + 1) + 1e-9
    f = dF(x)
    return [(brentq(dF, x[i], x[i + 1], xtol=1e-14), "min" if f[i] < 0 else "max")
            for i in np.flatnonzero(f[:-1] * f[1:] < 0)]


def lowest_exit(F, dF, m):
    """Oracle escape: cross the lower adjacent ridge of F, return the next minimum."""
    cp = critical_points(dF, A - 1.0, G + 1.0)
    i = min((k for k, (_, t) in enumerate(cp) if t == "min"), key=lambda k: abs(cp[k][0] - m))
    left = F(cp[i - 1][0]) if i > 0 else np.inf
    right = F(cp[i + 1][0]) if i + 1 < len(cp) else np.inf
    return cp[i - 2][0] if left < right else cp[i + 2][0]


# ---------- 5. Theorem 2(i)-(iii) ----------
def test_thm2_recoil_cycle_and_retained_hill():
    c, m = 1.0, 4.0
    def field(z, a, s):
        w = z[1] - c * z[0]
        dV = -a * (z[0] - A) / s**2 * np.exp(-((z[0] - A) ** 2) / (2 * s * s))
        return np.array([DU(z[0]) + dV - m * c * w, m * w])
    land = lambda l, a=0.0, s=1.0, mm=None: flow(lambda z: field(z, a, s), [A + l, c * A], 300).y[0, -1]
    l_sep = brentq(lambda l: land(l) - R1, 1.01, 1.99, xtol=1e-3)
    assert 1.1 * (R1 - A) < l_sep < (1 + c * c) * (R1 - A)      # non-empty recoil window
    assert abs(land((1 + c * c) * (R1 - A)) - B) < 1e-6         # Thm 2(i-a): exact escape bound
    s, a = 0.6, 1.3
    K = 3.25                                                     # U''(A); sup attained as s -> 0+
    t = np.linspace(1e-6, R1 - A, 200001)
    assert (np.maximum(DU(A + t), 0) / t * np.exp(t**2 / (2 * s * s))).max() < K + 1e-4 < a / s**2
    F = lambda u, a=a, s=s: U(u) + a * np.exp(-((u - A) ** 2) / (2 * s * s))
    dF = lambda u, a=a, s=s: DU(u) - a * (u - A) / s**2 * np.exp(-((u - A) ** 2) / (2 * s * s))
    B1 = next(x for x, k in critical_points(dF, A + 1e-3, G + 1) if k == "min")
    for l in (0.05, 0.6, 1.2, 0.98 * l_sep, B1 - A):
        u_mem, u_nomem = land(l, a, s), land(l)
        assert abs(u_mem - B1) < 1e-6                            # retained: every impulse reaches B'
        assert l > l_sep or abs(u_nomem - A) < 1e-6              # erased: falls back to A
    # memoryless oracle 2-cycle A -> B -> A -> B
    orbit = [A]
    for _ in range(6):
        orbit.append(lowest_exit(U, DU, orbit[-1]))
    assert np.allclose(orbit, [A, B, A, B, A, B, A], atol=1e-9)
    assert U(R1) < U(R2)
    # same oracle, hill at A retained -> goal; critical amplitude is sharp
    G1 = lowest_exit(F, dF, B1)
    assert G1 > R2 and abs(flow(lambda z: DU(z), [G1], 50).y[0, -1] - G) < 1e-8
    s2, g = 0.35, np.linspace(B, G, 200001)
    a_c = brentq(lambda q: U(A) + q - F(g, q, s2).max(), 0.0, 5.0, xtol=1e-12)
    gap = U(R2) - U(A)
    assert gap - 1e-9 <= a_c <= gap / (1 - math.exp(-((B - A) ** 2) / (2 * s2**2))) + 1e-9
    t = np.linspace(1e-6, R1 - A, 200001)
    K2 = (np.maximum(DU(A + t), 0) / t * np.exp(t**2 / (2 * s2**2))).max()
    assert K2 * s2**2 < 0.97 * a_c                               # both signs lie in the erased regime
    for fac, side in ((0.97, -1), (1.03, 1)):
        Fq, dFq = (lambda u: F(u, fac * a_c, s2)), (lambda u: dF(u, fac * a_c, s2))
        assert side * (lowest_exit(Fq, dFq, B) - B) > 1


# ---------- 6. Theorem 2(iv)-(v) ----------
def test_thm2_log_odds_and_width_window():
    T, s = 0.05, 0.6
    ph = lambda u: np.exp(-((u - A) ** 2) / (2 * s * s))
    I = lambda a, lo, hi, w=lambda u: 1.0: quad(lambda u: w(u) * math.exp((U(u) + a * ph(u) - 0.3) / T),
                                                lo, hi, epsabs=0, epsrel=1e-12, limit=400)[0]
    logit = lambda a, x=B: math.log(I(a, A, x) / I(a, x, G))
    for a in (0.0, 0.1, 0.3):
        h = 1e-4
        fd = (-logit(a + 2 * h) + 8 * logit(a + h) - 8 * logit(a - h) + logit(a - 2 * h)) / (12 * h)
        exact = (I(a, A, B, ph) / I(a, A, B) - I(a, B, G, ph) / I(a, B, G)) / T
        assert exact > 0 and abs(fd - exact) < 1e-6 * exact
    assert logit(0.3) > logit(0.1) > logit(0.0)
    # width window: corridor half-width w, stiffness k, hill centre (x, -d) relative to the wall frame
    beta, k, w, d, x = 6.0, 4.0, 0.15, 0.5, 0.8
    R = math.hypot(x, w + d)
    s_max = R / math.sqrt(2 * math.log(beta * (w + d) / (k * w)))
    assert s_max > (w + d) / math.sqrt(3)
    Et = lambda n, s: 0.5 * k * n**2 + hill((x**2 + (n + d) ** 2) / s**2, beta * s**2)
    g_n = lambda n, s: float(torch.func.grad(Et)(torch.tensor(n), s))
    assert abs(g_n(w, s_max)) < 1e-10                             # wall contact exactly at sigma_max
    n_star = brentq(lambda n: g_n(n, 0.98 * s_max), 0.0, w)
    assert 0 < n_star < w
    assert max(g_n(float(n), 1.02 * s_max) for n in np.linspace(0, w, 400)) < 0
    assert abs(g_n(0.0, 0.05)) < 1e-12                            # hill far narrower than R: no residual force


# ---------- 7. Proposition 3 ----------
def test_prop3_mode_dichotomy():
    q = 1.6
    kap = lambda s: 4 * q * (2 * q * s * s - 1) * np.exp(-q * s * s)
    gate = lambda z, s: torch.exp(-q * (z - s) ** 2) + torch.exp(-q * (z + s) ** 2)
    for s in (0.73, 0.93, 1.38, 1.73):
        assert abs(grad_hess(lambda z: gate(z, s), 0.0)[1] - kap(s)) < 1e-12
    r = minimize_scalar(lambda s: -kap(s), bounds=(0.6, 1.6), method="bounded", options={"xatol": 1e-12})
    assert abs(r.x - math.sqrt(3 / (2 * q))) < 1e-6
    S = np.linspace(0, 1, 2001)
    closed, wide, narrow = kap(0.73 + 0.20 * S), kap(1.38 + 0.35 * S), kap(1.04 + 0.22 * S)
    assert closed.min() > wide.max()                              # lambda_max == closed gate, always
    p_narrow = (np.searchsorted(np.sort(narrow), closed) / narrow.size).mean()
    assert abs(p_narrow - 0.5564) < 2e-3                          # ordering nearly uninformative
    # same 2-jet, opposite escape coordinate; one gradient probe at r > b separates them
    k, b = np.array([5.0, 1.0]), 0.5
    fam = [lambda z, i=i: E_b(z[i], k[i], b) + 0.5 * k[1 - i] * z[1 - i] ** 2 for i in (0, 1)]
    for f in fam:
        g, H = grad_hess(f, np.zeros(2))
        assert g.abs().max() < 1e-12 and (H - torch.diag(torch.as_tensor(k))).abs().max() < 1e-12
    for i, f in enumerate(fam):
        for j in (0, 1):
            z = 1.3 * b * np.eye(2)[j]
            gr = lambda y: torch.func.grad(f)(torch.as_tensor(y)).numpy()
            assert (gr(z)[j] < 0) == (i == j)
            assert (np.abs(flow(gr, z, 40).y[:, -1]).max() > b) == (i == j)
    # displacement-budget minimax value n/d with n = ceil(l^2/b^2) - 1
    rng, d = np.random.default_rng(2), 5
    for l in (1.05, 1.5, 2.1):
        n = math.ceil(l * l) - 1
        V = rng.normal(size=(20000, d)) * rng.exponential(size=(20000, d))
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        assert (np.abs(V) * l > 1).sum(1).max() <= n and l / math.sqrt(n) > 1


# ---------- 8. Proposition 4 ----------
def test_prop4_eqm_field_invariance_and_covariance_bridge():
    # (a)-(b) population EqM field for c(gamma) = 1-gamma is lam*(x - D(x)); in general not a gradient
    Y, lam = torch.tensor([[1.0, 0.0], [-0.4, 0.9], [-0.2, -1.3]]), 2.0
    gx, gw = map(torch.as_tensor, np.polynomial.legendre.leggauss(400))
    gam, gw = 0.5 * (gx + 1), 0.5 * gw
    def f_star(x, direct=False):
        s = 1 - gam[:, None]
        diff = x - gam[:, None, None] * Y                                     # (nodes, data, d)
        w = gw[:, None] * s ** (-x.numel()) * torch.exp(-diff.pow(2).sum(-1) / (2 * s**2))
        w = w / w.sum()
        if direct:                                                            # E[(eps-y) c(gamma) | x]
            return lam * (w[..., None] * (diff / s[..., None] - Y) * s[..., None]).sum((0, 1))
        return lam * (x - (w.sum(0)[:, None] * Y).sum(0))
    x = torch.tensor([0.25, 0.1])
    assert (f_star(x) - f_star(x, True)).abs().max() < 1e-12
    J = torch.func.jacrev(f_star)(x)
    assert (J[0, 1] - J[1, 0]).abs() > 1e-2                                    # Helmholtz gap is real
    torch.manual_seed(0)
    K, M = 6, 4
    net = torch.nn.Sequential(torch.nn.Linear(4, 32), torch.nn.SiLU(), torch.nn.Linear(32, 1))
    def energy(z, c, rad):                                                    # SE(2)-invariant scalars only
        e, rel = z[1:] - z[:-1], c[None] - z[:-1, None]
        ee = e[:, None].expand_as(rel)
        feats = torch.stack([rel.pow(2).sum(-1), (rel * ee).sum(-1), ee[..., 0] * rel[..., 1]
                             - ee[..., 1] * rel[..., 0], rad.expand(K - 1, M)], -1)
        return net(feats).sum() + e.pow(2).sum()
    z, c, rad = torch.randn(K, 2), torch.randn(M, 2), torch.rand(M)
    th, tr = 0.83, torch.tensor([3.0, -7.0])
    R = torch.tensor([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    g, H = grad_hess(lambda q: energy(q.view(K, 2), c, rad), z.reshape(-1))
    zg, cg = z @ R.T + tr, c @ R.T + tr
    g2, H2 = grad_hess(lambda q: energy(q.view(K, 2), cg, rad), zg.reshape(-1))
    RR = torch.block_diag(*[R] * K)
    assert (energy(z, c, rad) - energy(zg, cg, rad)).abs() < 1e-9
    assert (H - H.T).abs().max() < 1e-10                                       # conservative field
    assert (g2 - RR @ g).abs().max() < 1e-9 and (H2 - RR @ H @ RR.T).abs().max() < 1e-9
    # (c) InfoNCE margin certificate
    Ep, En = torch.tensor(0.3), torch.tensor([1.9, 2.7, 4.0])
    loss = -torch.log_softmax(-torch.cat([Ep[None], En]), 0)[0]
    assert (En - Ep).min() >= -torch.log(torch.expm1(loss)) - 1e-12
    # (d) exact exponential-tilt covariance identity at every lambda
    rng = np.random.default_rng(3)
    p, Qv, Rv = (torch.as_tensor(rng.random(7)) for _ in range(3))
    tilt = lambda l: torch.softmax(torch.log(p) - l * Rv, 0)
    for l in (0.0, 0.9):
        pl = tilt(torch.tensor(l))
        cov = (pl * Qv * Rv).sum() - (pl * Qv).sum() * (pl * Rv).sum()
        assert (torch.func.grad(lambda t: (tilt(t) * Qv).sum())(torch.tensor(l)) + cov).abs() < 1e-12
    # (e) Gaussian kernel: Doob tilt q shifts the mean by exactly 2Th E[grad q]/E[q]
    Tmp, h, x0, slope = 0.7, 0.05, 0.4, 1.3
    nodes, wts = np.polynomial.hermite_e.hermegauss(80)
    wts, xp = wts / wts.sum(), x0 + math.sqrt(2 * Tmp * h) * nodes
    q = 1 / (1 + np.exp(-slope * xp))
    shift = (wts * q * xp).sum() / (wts * q).sum() - x0
    assert abs(shift - 2 * Tmp * h * (wts * slope * q * (1 - q)).sum() / (wts * q).sum()) < 1e-10
    # (f) generator identity: conditioning on success == adding V_h = -2T log q  (E = mu*x, finite horizon)
    mu, thr, Tf = 0.6, 0.5, 1.0
    std = torch.distributions.Normal(0.0, 1.0)
    qf = lambda x, t: std.cdf((x - mu * (Tf - t) - thr) / torch.sqrt(2 * Tmp * (Tf - t)))
    phi = lambda x, t: torch.sin(1.7 * x) + t * x**2
    d = torch.func.grad
    def gen(f, drift):
        return lambda x, t: d(f, 1)(x, t) + drift(x, t) * d(f)(x, t) + Tmp * d(d(f))(x, t)
    base = lambda x, t: -mu * torch.ones_like(x)
    V_h = lambda x, t: -2 * Tmp * torch.log(qf(x, t))
    xx, tt = torch.tensor(0.2), torch.tensor(0.35)
    assert gen(qf, base)(xx, tt).abs() < 1e-10
    lhs = gen(lambda x, t: qf(x, t) * phi(x, t), base)(xx, tt) / qf(xx, tt)
    assert (lhs - gen(phi, lambda x, t: base(x, t) - d(V_h)(x, t))(xx, tt)).abs() < 1e-9


# ---------- 9. Theorem 2.5 (Adaptive Forgetting Dominance) & Proposition 4.6 (Fisher Info) ----------
def test_thm25_adaptive_forgetting_dominance_and_prop46_fisher_fp64():
    """FP64 verification of Theorem 2.5(i)-(iv) and Proposition 4.6 Fisher identity."""
    # (i) Pathwise dominance on a 1D folded-route triple well under shared Gaussian noise.
    # Drift b(x) = -U'(x) has traps at A=-1, B=1, goal G=4, ridges r1=0, r2=2.25.
    # A folded-route hill exerts positive escape push near [A, B] and opposing push near [B, r2].
    def r_mem(x: np.ndarray) -> np.ndarray:
        return 1.35 * np.exp(-0.5 * ((x + 0.55) / 0.55) ** 2) - 1.65 * np.exp(
            -0.5 * ((x - 1.85) / 0.50) ** 2
        )

    eta = 0.025
    # Verify monotone step map condition on [-1.5, 4.5]: d/dx [x + eta * (b(x) + max(r(x), 0))] > 0
    grid = np.linspace(-1.5, 4.5, 6001)
    step_map = grid + eta * (-DU(grid) + np.maximum(r_mem(grid), 0.0))
    assert np.all(np.diff(step_map) > 0.0), "Sign-gate step map must be strictly monotone!"

    rng = np.random.default_rng(20261225)
    n_paths, n_steps = 256, 220
    noises = rng.normal(0.0, 0.14, size=(n_steps, n_paths))
    x0 = np.full(n_paths, B, dtype=np.float64)

    def _sim(mode: str, lam_const: float = 0.0, tau: float = 35.0) -> tuple[np.ndarray, np.ndarray]:
        xs = np.empty((n_steps + 1, n_paths), dtype=np.float64)
        xs[0] = x0
        for t in range(n_steps):
            x = xs[t]
            rm = r_mem(x)
            if mode == "sign_gate":
                lam = (rm >= 0.0).astype(np.float64)
            elif mode == "const":
                lam = np.full_like(x, lam_const)
            elif mode == "exp":
                lam = np.full_like(x, math.exp(-t / tau))
            else:
                raise ValueError(mode)
            xs[t + 1] = np.clip(x + eta * (-DU(x) + lam * rm) + noises[t], -1.45, 4.45)
        # Success-before-return: hits x >= G - 0.35 before returning to x <= A + 0.35
        hit_g = np.argmax(xs >= G - 0.35, axis=0)
        any_g = np.any(xs >= G - 0.35, axis=0)
        hit_a = np.argmax(xs <= A + 0.35, axis=0)
        any_a = np.any(xs <= A + 0.35, axis=0)
        ok = any_g & (~any_a | (hit_g < hit_a))
        return xs, ok

    y_sg, ok_sg = _sim("sign_gate")
    for label, mode, val in [
        ("erase", "const", 0.0),
        ("half", "const", 0.5),
        ("constant", "const", 1.0),
        ("exp_fast", "exp", 15.0),
        ("exp_slow", "exp", 60.0),
    ]:
        x_cmp, ok_cmp = _sim(mode, lam_const=val, tau=val)
        # Exact pathwise dominance: y_n >= x_n everywhere (zero violations!)
        assert np.all(y_sg >= x_cmp - 1e-12), f"Pathwise dominance violated against {label}!"
        # Success-before-return inclusion: every path solved by cmp is solved by sign_gate
        assert np.all(ok_sg[ok_cmp]), f"Success inclusion violated against {label}!"
        assert float(ok_sg.mean()) >= float(ok_cmp.mean())

    # (iii)-(iv) Macrostate separation & predetermined exponential lifetime iff
    u_gap = U(R2) - U(A)
    a_hill = 1.3
    lam_guard = u_gap / a_hill
    assert 0.0 < lam_guard < 1.0
    # Narrow corridor ceiling lam_corr = k*w / f(w) < lam_guard for small w
    k_corr, f_wall = 4.0, 2.5
    w_narrow = 0.15
    lam_corr = (k_corr * w_narrow) / f_wall
    assert 0.0 < lam_corr < lam_guard
    # No constant lambda satisfies both lambda > lam_guard and lambda <= lam_corr
    lams = np.linspace(0.0, 1.0, 1001)
    assert not np.any((lams > lam_guard) & (lams <= lam_corr))
    # Exponential lifetime feasibility iff t_B * ln(1/lam_corr) < t_C * ln(1/lam_guard)
    t_b, t_c_fast, t_c_slow = 10.0, 11.0, 40.0
    assert not (t_b * math.log(1.0 / lam_corr) < t_c_fast * math.log(1.0 / lam_guard))
    assert t_b * math.log(1.0 / lam_corr) < t_c_slow * math.log(1.0 / lam_guard)
    tau_mid = 0.5 * (t_b / math.log(1.0 / lam_guard) + t_c_slow / math.log(1.0 / lam_corr))
    assert math.exp(-t_b / tau_mid) > lam_guard and math.exp(-t_c_slow / tau_mid) <= lam_corr

    # Proposition 4.6: d^2/dlambda^2 log Z(beta * lambda) = beta^2 * Var_{p_lambda}[B] >= 0 (exact FP64 AD)
    beta = 1.75
    p_base_t = torch.tensor([0.12, 0.25, 0.18, 0.30, 0.15], dtype=torch.float64)
    b_vals_t = torch.tensor([0.4, 1.8, 0.1, 2.6, 1.1], dtype=torch.float64)

    def log_z_t(lam_t: torch.Tensor) -> torch.Tensor:
        return torch.log(torch.sum(p_base_t * torch.exp(-beta * lam_t * b_vals_t)))

    for lam_v in (0.0, 0.35, 0.9):
        w = p_base_t * torch.exp(-beta * lam_v * b_vals_t)
        w = w / w.sum()
        mean_b = float((w * b_vals_t).sum().item())
        var_b = float((w * (b_vals_t - mean_b).pow(2)).sum().item())
        d1_t, d2_t = grad_hess(log_z_t, lam_v)
        assert abs(float(d1_t.item()) - (-beta * mean_b)) < 1e-12
        assert abs(float(d2_t.item()) - (beta * beta * var_b)) < 1e-12
        assert float(d2_t.item()) >= 0.0
