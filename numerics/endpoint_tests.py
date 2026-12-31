#!/usr/bin/env python3
"""Numerical tests for "Coefficient asymptotics for Chenevier's weight and
related Jacobi-type weights".

Regenerates Table 1 and the constants quoted in Section 7 of the paper.
Needs only numpy. Uses the platform's long double (80-bit on x86-64 Linux).

    python3 endpoint_tests.py            full run, about a minute
    python3 endpoint_tests.py --quick    small sizes, a few seconds

Derivatives in q are exact: every step of the Stieltjes recurrence is
differentiated along with the weights. No finite differences enter the
table; one central difference is computed only to cross-check that code.

The power operator is not applied to long doubles. On some platforms it is
accurate only to about double precision for them (reported for macOS on
x86-64), and the recursion for r_n amplifies such errors. Squares and cubes
are written as products; the powers that remain are of integers. The second
line of the output reports what the operator does on this machine.

Output on other platforms. The first two lines describe the machine. The
lines "control", the two "Lemma 4" lines, the first "Proposition 9" line and
the first "Proposition 10" line are at the level of rounding error, and their
digits vary. The matrices H and DH are symmetric, so the index pair at which
a supremum is reported can come out transposed. Where the long double has a
64-bit significand, as the first line reports, every other number should
reproduce as printed.

Measures:  (1-x)^lam * ((arcsin x)/x)^q dx on (-1,1),  lam = 0, 1.
In the angle x = cos(theta) the weight is exp(q*W(theta)) times a Jacobi
density, with W(theta) = log(t/sin t), t = pi/2 - theta.

The last block tests Theorem A and the remark after it on other weights of
the class: Jacobi exponents (-1/2,-1/2), (1/2,-1/2), (0,0), (1,0), (3/2,1/2)
with W(theta) = sin(theta) and W(theta) = exp(theta/2) - theta^2/3.
"""
import platform
import sys
import time
from fractions import Fraction

import numpy as np

LD = np.longdouble
PI = LD("3.14159265358979323846264338327950288")
EULER = LD("0.57721566490153286060651209008240243")
LOG2 = LD("0.69314718055994530941723212145817657")
PI2 = PI * PI
A_SLOPE = 2 / PI          # a = -U'(0) for this profile; b = U'(pi/2) = 0
QSTEP = LD("1e-3")        # step of the one central difference used as a cross-check


# ----------------------------------------------------------------- quadrature
def gauss_legendre(npts=16):
    """Gauss-Legendre nodes and weights on [-1, 1], refined in long double."""
    x = np.polynomial.legendre.leggauss(npts)[0].astype(LD)

    def p_and_dp(x):
        p0, p1 = np.ones_like(x), x.copy()
        for k in range(1, npts):
            p0, p1 = p1, ((2 * k + 1) * x * p1 - k * p0) / (k + 1)
        return p1, npts * (x * p1 - p0) / (x * x - 1)

    for _ in range(4):
        p, dp = p_and_dp(x)
        x = x - p / dp
    p, dp = p_and_dp(x)
    return x, 2 / ((1 - x * x) * dp * dp)


XG, WG = gauss_legendre(16)


def rule(lo, hi, panels):
    """Composite 16-point Gauss-Legendre rule on [lo, hi]."""
    edges = lo + (hi - lo) * np.arange(panels + 1, dtype=LD) / panels
    left = edges[:-1, None]
    h = (edges[1:] - edges[:-1])[:, None]
    return (left + h * (XG[None, :] + 1) / 2).ravel(), (h / 2 * WG[None, :]).ravel()


# -------------------------------------------------------------------- profile
def profile(theta):
    """W(theta) = log(t / sin t) with t = pi/2 - theta."""
    t = PI / 2 - theta
    t2 = t * t
    t4 = t2 * t2
    small = np.abs(t) < LD("1e-2")
    series = 1 - t2 / 6 + t4 / 120 - t4 * t2 / 5040 + t4 * t4 / 362880
    ratio = np.where(small, series, np.sin(t) / np.where(small, 1, t))
    return -np.log(ratio)


def g_regular(v):
    """W_*'(v) - a on [0, pi/2], where W_*(v) = -sin(v) U'(v) and U = W."""
    t = PI / 2 - v
    t2 = t * t
    t4 = t2 * t2
    small = np.abs(t) < LD("5e-2")
    ts = np.where(small, 1, t)
    # A = 1/t - cot t,  B = 1/sin^2 t - 1/t^2, with series near t = 0
    a_series = t * (LD(1) / 3 + t2 / 45 + 2 * t4 / 945 + t4 * t2 / 4725 + 2 * t4 * t4 / 93555)
    b_series = LD(1) / 3 + t2 / 15 + 2 * t4 / 189 + t4 * t2 / 675 + 2 * t4 * t4 / 10395
    a_part = np.where(small, a_series, 1 / ts - np.cos(ts) / np.sin(ts))
    sin_ts = np.sin(ts)
    b_part = np.where(small, b_series, 1 / (sin_ts * sin_ts) - 1 / (ts * ts))
    return np.sin(t) * a_part - np.cos(t) * b_part - A_SLOPE


# ------------------------------------------------------- recurrence coefficients
def measure(lam, q, nmax):
    """Nodes x, weights w, profile values V and theta-density for one measure."""
    theta, wq = rule(LD(0), PI, int(0.9 * nmax) + 200)
    x = np.cos(theta)
    V = profile(theta)
    dens = np.sin(theta) * np.exp(LD(q) * V)
    if lam == 1:
        half = np.sin(theta / 2)
        dens = dens * 2 * half * half                 # 1 - cos(theta)
    return x, wq * dens, V, dens


def other_measure(ea, ed, W, q, nmax):
    """Nodes, weights and profile values for
    (1-x)^alpha (1+x)^delta exp(q W(arccos x)) dx,  2 alpha + 1 = ea,  2 delta + 1 = ed.

    ea and ed are nonnegative integers, so that the density in the angle,
    sin(theta/2)^ea cos(theta/2)^ed exp(q W(theta)) up to a constant factor,
    is analytic. The constant does not affect the recurrence coefficients.
    """
    theta, wq = rule(LD(0), PI, int(0.9 * nmax) + 200)
    s, c = np.sin(theta / 2), np.cos(theta / 2)
    dens = np.ones_like(theta)
    for _ in range(ea):
        dens = dens * s
    for _ in range(ed):
        dens = dens * c
    V = W(theta)
    return np.cos(theta), wq * dens * np.exp(LD(q) * V), V


def stieltjes(x, w, n, V=None, keep=0, dens=None, nsup=None, deriv=False):
    """Orthonormal recurrence for the discrete measure (x, w).

    x p_k = a_{k+1} p_{k+1} + b_k p_k + a_k p_{k-1},  a_0 = 0.
    Returns a[0..n], b[0..n-1], the mass mu0, and on request the diagonal
    H_kk = sum w V p_k^2, the first `keep` polynomials at the nodes, and
    sup over k < nsup of max p_k^2 * dens.

    With deriv=True (needs V) the weights depend on a parameter q through
    dw/dq = V w. The derivatives da, db and ddiag in q are then returned too.
    They come from differentiating each line of the recurrence, so they are
    exact for the discrete measure up to rounding.
    """
    a = np.zeros(n + 1, dtype=LD)
    b = np.zeros(n, dtype=LD)
    da = np.zeros(n + 1, dtype=LD) if deriv else None
    db = np.zeros(n, dtype=LD) if deriv else None
    ddiag = np.zeros(n, dtype=LD) if deriv else None
    mu0 = w.sum()
    p_prev = np.zeros_like(x)
    p = np.full_like(x, 1 / np.sqrt(mu0))
    if deriv:
        dw = w * V
        dp_prev = np.zeros_like(x)
        dp = np.full_like(x, -dw.sum() / (2 * mu0 * np.sqrt(mu0)))
    diag = np.zeros(n, dtype=LD) if V is not None else None
    P = np.zeros((keep, x.size)) if keep else None
    sup = LD(0)
    for k in range(n):
        wp = w * p
        if V is not None:
            diag[k] = np.dot(wp * V, p)
        if k < keep:
            P[k] = p.astype(float)
        if dens is not None and (nsup is None or k < nsup):
            sup = max(sup, (p * p * dens).max())
        b[k] = np.dot(wp * x, p)
        v = (x - b[k]) * p - a[k] * p_prev
        a[k + 1] = np.sqrt(np.dot(w * v, v))
        p_next = v / a[k + 1]
        if deriv:
            dwp = dw * p
            ddiag[k] = np.dot(dwp * V, p) + 2 * np.dot(wp * V, dp)
            db[k] = np.dot(dwp * x, p) + 2 * np.dot(wp * x, dp)
            dv = (x - b[k]) * dp - db[k] * p - da[k] * p_prev - a[k] * dp_prev
            da[k + 1] = (np.dot(dw * v, v) + 2 * np.dot(w * v, dv)) / (2 * a[k + 1])
            dp_prev, dp = dp, (dv - p_next * da[k + 1]) / a[k + 1]
        p_prev, p = p, p_next
    return dict(a=a, b=b, mu0=mu0, diag=diag, P=P, sup=sup, da=da, db=db, ddiag=ddiag)


def endpoint_parameters(rec):
    """r_n = Q_{n+1}(1)/Q_n(1) for the monic polynomials and d_n = 1 - 2 r_n.

    Where the recurrence carries derivatives in q, the third value is dr_n/dq,
    from the differentiated recursion for r_n; otherwise it is None.
    """
    a, b, da, db = rec["a"], rec["b"], rec["da"], rec["db"]
    r = np.zeros(b.size, dtype=LD)
    dr = np.zeros(b.size, dtype=LD) if da is not None else None
    r[0] = 1 - b[0]
    if dr is not None:
        dr[0] = -db[0]
    for k in range(1, b.size):
        a2 = a[k] * a[k]
        r[k] = (1 - b[k]) - a2 / r[k - 1]
        if dr is not None:
            dr[k] = -db[k] - 2 * a[k] * da[k] / r[k - 1] + a2 * dr[k - 1] / (r[k - 1] * r[k - 1])
    return r, 1 - 2 * r, dr


def log_monic_norms(rec):
    """log h_n, h_n the squared norm of the monic polynomial of degree n."""
    a = rec["a"]
    return np.log(rec["mu0"]) + 2 * np.concatenate(([LD(0)], np.cumsum(np.log(a[1:-1]))))


# ------------------------------------------------------------------ small tools
def span(values):
    lo, hi = float(np.min(values)), float(np.max(values))
    return f"{lo:+.4g} to {hi:+.4g}"


def legendre_values(m, x):
    p0, p1 = np.ones_like(x), x.copy()
    if m == 0:
        return p0
    for k in range(1, m):
        p0, p1 = p1, ((2 * k + 1) * x * p1 - k * p0) / (k + 1)
    return p1


# --------------------------------------------- exact check of the identity (Lemma 5)
def poly_mul(p, q):
    out = [Fraction(0)] * (len(p) + len(q) - 1)
    for i, pi in enumerate(p):
        for j, qj in enumerate(q):
            out[i + j] += pi * qj
    return out


def poly_add(p, q, sq=1):
    n = max(len(p), len(q))
    p = p + [Fraction(0)] * (n - len(p))
    q = q + [Fraction(0)] * (n - len(q))
    return [pi + sq * qi for pi, qi in zip(p, q)]


def poly_der(p):
    return [k * c for k, c in enumerate(p)][1:] or [Fraction(0)]


def poly_int(p):
    """Integral over [-1, 1]."""
    return sum(2 * c / (k + 1) for k, c in enumerate(p) if k % 2 == 0)


def div_one_minus_x(p):
    """Exact quotient p / (1 - x); raises if (1 - x) does not divide p."""
    assert sum(p) == 0
    out, acc = [], Fraction(0)
    for c in p[:-1]:
        acc += c
        out.append(acc)
    return out


def legendre_exact(m):
    p0, p1 = [Fraction(1)], [Fraction(0), Fraction(1)]
    if m == 0:
        return p0
    for k in range(1, m):
        nxt = poly_add([Fraction(0)] + [(2 * k + 1) * c for c in p1], [k * c for c in p0], -1)
        p0, p1 = p1, [c / (k + 1) for c in nxt]
    return p1


def identity_check(mmax=8):
    """Exact test, m = 0..mmax, of the two facts used in the proof of Lemma 5."""
    ok = True
    for m in range(mmax + 1):
        pm, pn = legendre_exact(m), legendre_exact(m + 1)
        diff = poly_add(pm, pn, -1)
        quot = div_one_minus_x(diff)
        ok &= poly_int(poly_mul(diff, quot)) == Fraction(2, m + 1)
        lhs = poly_add([(m + 1) ** 2 * c for c in poly_mul(diff, quot)],
                       [(m + 1) * (2 * m + 1) * c for c in poly_mul(pm, pm)], -1)
        even = [c if k % 2 == 0 else Fraction(0) for k, c in enumerate(lhs)]
        d_sq = poly_der(poly_mul(pm, pm))
        inner = poly_add(d_sq, [Fraction(0), Fraction(0)] + d_sq, -1)      # (1 - x^2)(P_m^2)'
        rhs = [c / 2 for c in poly_der(inner)]
        n = max(len(even), len(rhs))
        even += [Fraction(0)] * (n - len(even))
        rhs += [Fraction(0)] * (n - len(rhs))
        ok &= even == rhs
    return ok


# ------------------------------------------------------------------------ main
def main(quick=False):
    t0 = time.time()
    n_big = 420 if quick else 2001      # degrees for the endpoint parameters
    n_diag = 400 if quick else 1601     # degrees for the diagonal of H
    n_mat = 120 if quick else 400       # size of the matrix H
    lo = 50
    hi = n_diag - 1
    idx = np.arange(lo, hi + 1)
    nn = idx.astype(LD)
    nn2 = nn * nn
    nn3 = nn2 * nn
    Lfun = 1 + np.log(nn)
    print(f"long double: {np.finfo(LD).nmant + 1}-bit significand, eps = {float(np.finfo(LD).eps):.2e}"
          f" | python {sys.version.split()[0]}, numpy {np.__version__}, {platform.machine()}")
    zs = np.array([LD("0.5000018261604793367"), PI, LD(1) / 3, LD("1.7")], dtype=LD)
    dev_scalar = max(abs(float((z ** 2 - z * z) / (z * z))) for z in zs)
    dev_array = float(np.max(np.abs((zs ** 2 - zs * zs) / (zs * zs))))
    print(f"power operator on long doubles (not used below): relative deviation of x**2 from x*x"
          f" = {dev_scalar:.1e} for scalars, {dev_array:.1e} for arrays")
    print(f"sizes: endpoint n <= {n_big - 1}, diagonal n <= {hi}, matrix {n_mat} x {n_mat}")
    print()

    # constants of the profile
    th, wq = rule(LD(0), PI, 600)
    w0 = np.dot(wq, profile(th)) / PI
    v, wv = rule(LD(0), PI / 2, 600)
    I_U = np.dot(wv, g_regular(v) / np.sin(v))
    C_lin = (EULER + 4 * LOG2) / PI2 + I_U / (2 * PI)
    print(f"hat W_0 (mean of the profile)    = {float(w0):.12f}")
    print(f"I_U                              = {float(I_U):.11f}")
    print(f"C_lin                            = {float(C_lin):.13f}")
    print()

    # exact identity of Lemma 5
    print(f"Lemma 5, exact check for m = 0..8: {'exact' if identity_check(8) else 'FAILED'}")

    # Lemma 6
    ms = [10**2, 10**3, 10**4] if quick else [10**2, 10**3, 10**4, 10**5]
    mmax = max(ms)
    j = np.arange(mmax, dtype=LD)
    tj = (2 * j + 1) / (2 * j + 2)
    bj = np.concatenate(([LD(1)], np.cumprod(tj * tj)))
    vals = []
    for m in ms:
        Bm = np.dot(bj[: m + 1], bj[m::-1])
        Mm = np.log(LD(m)) + EULER + 4 * LOG2
        vals.append((Bm - 2 * Mm / (PI2 * m)) * LD(m * m) / np.log(LD(m)))
    print(f"Lemma 6, (B_m - 2M_m/(pi^2 m)) m^2/log m, m = {ms}: "
          + ", ".join(f"{float(x):+.4f}" for x in vals))

    # Lemma 7
    ms = [20, 40, 80, 160] if quick else [20, 40, 80, 160, 320, 640, 1280]
    v, wv = rule(LD(0), PI / 2, int(0.9 * max(ms)) + 200)
    gv = g_regular(v)
    xv = np.cos(v)
    vals = []
    for m in ms:
        pm = legendre_values(m, xv)
        vals.append((m * np.dot(wv * gv * pm, pm) - I_U / PI) * m)
    print(f"Lemma 7, (m R_m - I_U/pi) m, m = {ms}: " + ", ".join(f"{float(x):+.4f}" for x in vals))
    print()

    # matrices H at q = 0, 1, -1: decay and first simultaneous differences.
    # Each supremum is given over i, j < N for three sizes N, with the place
    # where the largest one is attained.
    ii, jj = np.meshgrid(np.arange(n_mat), np.arange(n_mat), indexing="ij")
    dd = 1 + np.abs(ii - jj)
    mm = 1 + np.minimum(ii, jj)
    MM = 1 + np.maximum(ii, jj)
    sizes = (n_mat // 4, n_mat // 2, n_mat)
    print(f"matrix suprema over i, j < N for N = {sizes}")
    for lam in (0, 1):
        for q in (0, 1, -1):
            x, w, V, dens = measure(lam, q, n_mat + 1)
            rec = stieltjes(x, w, n_mat + 1, keep=n_mat + 1, dens=dens if q == 0 else None, nsup=n_mat)
            P = rec["P"]
            H = (P * (w * V).astype(float)) @ P.T          # indices 0..n_mat
            A = dd**2 * np.abs(H[:-1, :-1])
            DH = H[1:, 1:] - H[:-1, :-1]                   # (DH)_ij for all i, j < n_mat
            B = np.abs(DH) * mm * MM**2 / (1 + np.log(mm))
            ia = np.unravel_index(np.argmax(A), A.shape)
            ib = np.unravel_index(np.argmax(B), B.shape)
            decay = ", ".join(f"{A[:s, :s].max():.4f}" for s in sizes)
            diff = ", ".join(f"{B[:s, :s].max():.4f}" for s in sizes)
            print(f"lam={lam} q={q:+d}: sup d^2|H_ij| = {decay} at (i,j) = ({ia[0]},{ia[1]});  "
                  f"sup |DH_ij| m M^2/L(m) = {diff} at ({ib[0]},{ib[1]})")
            if q == 0:
                print(f"lam={lam} q=+0: sup p_n^2 x density in the angle, n < {n_mat}: {float(rec['sup']):.4f}")
            if lam == 1 and q == 0:
                off1 = np.diag(H, 1).copy()                # H_(n-1,n), n = 1..n_mat
                a1 = np.asarray(rec["a"][1:n_mat + 1], dtype=float)
    print()

    # diagonals of H and endpoint parameters; derivatives in q are exact
    one = LD(1)
    recs = {}
    for lam, nmax in ((0, n_big), (1, n_diag)):
        for name, q in (("0", LD(0)), ("1", one)):
            x, w, V, _ = measure(lam, q, nmax)
            recs[lam, name] = stieltjes(x, w, nmax, V=V, deriv=True)
    far = {"1/2": LD("0.5"), "-1": LD(-1)}
    for name, q in far.items():
        x, w, V, _ = measure(0, q, n_big)
        recs[0, name] = stieltjes(x, w, n_big)

    for lam in (0, 1):
        for name in ("0", "1"):
            val = (recs[lam, name]["diag"][idx] - w0) * nn2 / Lfun
            der = recs[lam, name]["ddiag"][idx] * nn3 / (Lfun * Lfun)
            print(f"lam={lam} q={name}: (H_nn - hat W_0) n^2/L(n) in {span(val)};  "
                  f"dH_nn/dq n^3/L(n)^2 in {span(der)}   ({lo} <= n <= {hi})")
    print()

    r, d, dr = {}, {}, {}
    for name in ("0", "1", "1/2", "-1"):
        r[name], d[name], dr[name] = endpoint_parameters(recs[0, name])
    nfull = np.arange(n_big).astype(LD)
    print(f"control: max |d_n(0) + 1/(2n+1)| = {float(np.max(np.abs(d['0'] + 1 / (2 * nfull + 1)))):.2e}")
    ddot = -2 * dr["0"]                  # derivative of d_n at q = 0

    # cross-check of the exact derivative against one central difference
    ncheck = 200
    fd = []
    for q in (QSTEP, -QSTEP):
        x, w, V, _ = measure(0, q, ncheck)
        fd.append(endpoint_parameters(stieltjes(x, w, ncheck))[1])
    kk = np.arange(1, ncheck)
    dev = np.abs(ddot[kk] - (fd[0][kk] - fd[1][kk]) / (2 * QSTEP)) * (kk * kk).astype(LD)
    print(f"derivative code: max n^2 |exact - central difference| for d'_n(0), n < {ncheck}: {float(dev.max()):.1e}")

    # Lemma 4 at q = 1
    lh0, lh1 = log_monic_norms(recs[0, "1"]), log_monic_norms(recs[1, "1"])
    rel = np.abs(np.exp(lh1[: hi + 1] - lh0[: hi + 1]) / r["1"][: hi + 1] - 1)
    print(f"Lemma 4, q=1: max relative error of h1_n = r_n h0_n, n <= {hi}: {float(rel.max()):.2e}")
    i10 = np.arange(10, hi + 1)
    dlogr = dr["1"] / r["1"]
    gap = np.abs(dlogr[i10] - (recs[1, "1"]["diag"][i10] - recs[0, "1"]["diag"][i10])) * (i10 * i10).astype(LD)
    print(f"Lemma 4, q=1: max n^2 |d/dq log r_n - (H1_nn - H0_nn)|, 10 <= n <= {hi}: {float(gap.max()):.2e}")
    print()

    # Proposition 8 and the remainder of Theorem 1
    Hstar = A_SLOPE * (np.log(nn) + EULER + 4 * LOG2) + I_U
    print(f"Proposition 8: (2 pi n^2 d'_n(0) - H*_n) n/log n in "
          f"{span((2 * PI * nn2 * ddot[idx] - Hstar) * nn / np.log(nn))}   ({lo} <= n <= {hi})")
    for name, q in (("1", one), ("1/2", far["1/2"]), ("-1", far["-1"])):
        rem = d[name] - d["0"] - q * ddot
        logn = np.log(nn)
        scaled = rem[idx] * nn3 / (q * q * logn * logn)
        y = np.asarray(rem[idx] * nn3 / (q * q), dtype=float)
        ln = np.log(idx.astype(float))
        coef = np.linalg.lstsq(np.column_stack([ln * ln, ln, np.ones_like(ln)]), y, rcond=None)[0]
        print(f"remainder, q={name}: N_n n^3/(q^2 log^2 n) in {span(scaled)};  "
              f"fit A log^2 n + B log n + C: A = {coef[0]:+.4f}, B = {coef[1]:+.4f}, C = {coef[2]:+.4f}")
    print(f"(-2/pi^4 = {float(-2 / (PI2 * PI2)):+.4f})")
    if not quick:
        n = 2000
        gapn = LD(n * n) * (d["1"][n] + LD(1) / (2 * n + 1)) - np.log(LD(n)) / PI2 - C_lin
        first = float((2 * PI * LD(n * n) * ddot[n] - (A_SLOPE * (np.log(LD(n)) + EULER + 4 * LOG2) + I_U)) / (2 * PI))
        rem1 = float((d["1"][n] - d["0"][n] - ddot[n]) * LD(n * n))
        print(f"n = 2000, q = 1: n^2 (d_n + 1/(2n+1)) - log n/pi^2 - C_lin = {float(gapn):+.3e}"
              f"  (first variation {first:+.2e}, remainder {rem1:+.2e})")
    print()

    # Proposition 9: the entries next to the diagonal of H for lam = 1 at q = 0.
    # The identity a~_n H_(n-1,n) = dr_n/dq is checked against the matrix, and
    # then used to reach the larger n.
    nq = np.arange(1, n_mat + 1)
    dev = np.abs(a1 * off1 - np.asarray(dr["0"][nq], dtype=float)) * nq * nq
    print(f"Proposition 9, q=0: max n^2 |a~_n H1_(n-1,n) - dr_n/dq|, n <= {n_mat}: {dev.max():.1e}")
    nall = np.arange(1, n_big).astype(LD)
    offdiag = dr["0"][1:] * (2 * nall + 1) / np.sqrt(nall * (nall + 1))    # offdiag[n-1] = H1_(n-1,n)
    marks = [n for n in (99, 199, 399, 999, 1999) if n < n_big - 1]
    vals = [float((offdiag[n] - offdiag[n - 1]) * n * (n + 1) * (n + 1) / (1 + np.log(LD(n)))) for n in marks]
    print(f"Proposition 9, q=0: (DH1)_(n-1,n) m M^2/L(m) at n = {marks}: "
          + ", ".join(f"{v:.4f}" for v in vals) + f"   (limit 2/pi^2 = {float(2 / PI2):.4f})")
    marks = [n for n in (100, 200, 400, 800, 1600) if n < n_diag]
    vals = [float(recs[1, "0"]["db"][n] * LD(n * n * n) - np.log(LD(n)) / PI2) for n in marks]
    print(f"Theorem A, sharpness: lam=1, n^3 db_n/dq(0) - log n/pi^2 at n = {marks}: "
          + ", ".join(f"{v:+.4f}" for v in vals))

    # Proposition 10: the coefficients of (1-x) e^{q Phi} from the endpoint parameters, q = 1
    k = np.arange(1, n_diag - 1)
    a1q, b1q, d1q = recs[1, "1"]["a"], recs[1, "1"]["b"], d["1"]
    dev_a = float(np.max(np.abs(a1q[k] * a1q[k] - (1 - d1q[k] * d1q[k]) / 4)))
    dev_b = float(np.max(np.abs(b1q[k] - (d1q[k] - d1q[k + 1]) / 2)))
    print(f"Proposition 10, q=1: max |a~_n^2 - (1 - d_n^2)/4| = {dev_a:.1e},  max |b~_n - (d_n - d_(n+1))/2| = {dev_b:.1e},  n <= {n_diag - 2}")
    vals = [float((a1q[n] - recs[1, "0"]["a"][n]) * LD(n * n * n) - np.log(LD(n)) / (4 * PI2)) for n in marks]
    print(f"Proposition 10, q=1: n^3 (a~_n(1) - a~_n(0)) - log n/(4 pi^2) at n = {marks}: "
          + ", ".join(f"{v:+.4f}" for v in vals) + f"   (limit C_lin/4 = {float(C_lin / 4):.4f})")
    vals = [float((b1q[n] - recs[1, "0"]["b"][n]) * LD(n * n * n) - np.log(LD(n)) / PI2) for n in marks]
    print(f"Proposition 10, q=1: n^3 (b~_n(1) - b~_n(0)) - log n/pi^2 at n = {marks}: "
          + ", ".join(f"{v:+.4f}" for v in vals))
    print()

    # Theorem A and the remark after it, for weights other than Chenevier's
    def w_sin(th):
        return np.sin(th)

    def w_exp(th):
        return np.exp(th / 2) - th * th / 3

    nA = 402 if quick else 802
    ia = np.arange(50, nA - 1)
    na = ia.astype(LD)
    na3 = na * na * na
    sc = na3 / (1 + np.log(na))
    marks = [n for n in (100, 200, 400, 800) if n < nA - 1]
    pos = [n - 50 for n in marks]
    growth = {}
    print(f"Theorem A: sup over q = +1, -1 and 50 <= n <= {nA - 2} of |a_n(q) - a_n(0)| n^3/L(n) and |b_n(q) - b_n(0)| n^3/L(n)")
    for ea, ed, lab in ((0, 0, "(-1/2,-1/2)"), (2, 0, "(1/2,-1/2)"), (1, 1, "(0,0)"), (3, 1, "(1,0)"), (4, 2, "(3/2,1/2)")):
        parts = []
        for wname, Wf in (("sin(theta)", w_sin), ("exp(theta/2)-theta^2/3", w_exp)):
            x, w, _ = other_measure(ea, ed, Wf, 0, nA)
            base = stieltjes(x, w, nA)
            sa = sb = 0.0
            for q in (1, -1):
                x, w, _ = other_measure(ea, ed, Wf, q, nA)
                rec = stieltjes(x, w, nA)
                da = rec["a"][ia] - base["a"][ia]
                sa = max(sa, float(np.max(np.abs(da) * sc)))
                sb = max(sb, float(np.max(np.abs(rec["b"][ia] - base["b"][ia]) * sc)))
                if q == 1 and wname == "sin(theta)":
                    growth[lab] = [float(da[k] * na3[k]) for k in pos]
            parts.append(f"W = {wname}: a {sa:.4f}, b {sb:.4f}")
        print(f"  exponents {lab}: " + ";  ".join(parts))
    for lab in ("(-1/2,-1/2)", "(0,0)"):
        print(f"  exponents {lab}, W = sin(theta), q = +1: (a_n(q) - a_n(0)) n^3 at n = {marks}: "
              + ", ".join(f"{v:+.4f}" for v in growth[lab]))

    # the formula of the remark after Theorem A for W = sin(theta): a = -1, I_U = 2
    ib = np.arange(50, n_big)
    nb = ib.astype(LD)
    logb = np.log(nb)
    pred = (-(logb + EULER + 4 * LOG2) + 2) / (2 * PI * nb * nb)
    parts = []
    for name, q in (("1", LD(1)), ("-1", LD(-1)), ("1/2", LD("0.5"))):
        x, w, _ = other_measure(1, 1, w_sin, q, n_big)
        dq = endpoint_parameters(stieltjes(x, w, n_big))[1]
        err = (dq[ib] + 1 / (2 * nb + 1) - q * pred) * nb * nb * nb / (logb * logb)
        parts.append(f"q={name}: {span(err)}")
    print(f"remark after Theorem A, W = sin(theta): error of the formula times n^3/log^2 n, 50 <= n <= {n_big - 1}: "
          + ";  ".join(parts))
    print()
    print(f"elapsed: {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
