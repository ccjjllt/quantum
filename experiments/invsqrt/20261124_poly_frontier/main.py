"""QCC invsqrt poly frontier (cycle 2 of the poly design screen (private Kaggle CPU kernel; exact integer model, no simulation).

WHAT IS BEING SCREENED (qcc-invsqrt-poly, turn 1)
-------------------------------------------------
The 37Q baseline 6b592145 costs C = 1646.69 = 1406.31 mean Toffoli-like + 1.38 T/4 +
239.00 rotation-equivalent (33 rotations) -> score 37*C = 60,927.56.

Its arithmetic is the "leading-one table + per-segment quadratic" family.  With
    b = bitlen(x), q = (b-1)//2, xn = x << 2*(10-q) in [2^20, 2^22), M = xn/2^20 in [1,4),
    a = (M >= 2), nu = M/2^a in [1,2),   1/sqrt(x) = 2^-q * 2^(-a/2) * g(nu)
the family splits nu into an address of WH0+a bits under the leading 1 plus a residual t
of the remaining NT = 20-WH0 bits (so t is exact, no input bits are dropped), fits a
per-address polynomial scale_a*(c0 + c1 t + ... + cd t^d), and evaluates it with a
column-truncated product stage.  The table has 2^WH0 + 2^(WH0+1) = 3*2^WH0 rows
(WH0=6 -> 192 rows, i.e. the 198-of-256 occupancy the incumbent reports).

Questions:
  Q1  WH0 and degree: which (WH0, d) pair meets the tolerance, and what does each cost
      in (multiplier ANDs + QROM table rows)?
  Q2  is the incumbent's (WH0=6, d=2) really the AND-minimum of the family?
  Q3  is a linear seed + one truncated Newton-Raphson step cheaper?
  Q4  how far is the incumbent tape (1406 mean / 1553 static Toffoli-like) above the
      family's AND floor - i.e. is there any slack left inside the family?

MODEL (bit exact)
-----------------
Error metric: the verifier tolerance is exactly a RELATIVE 2^-24
(tol(x) = 2^-24 beta/sqrt(x)), so
    ratio(x) = |Y/2^F*2^-qw - 1/sqrt(M)| / (1/sqrt(M)) / 2^-24
and a design passes iff max ratio < 1; 1 - max ratio is the phase margin.

Arithmetic: column-truncated schoolbook multiplier, one Toffoli per surviving
(coefficient bit, t bit) pair, each row rounded half up (the tape's "free carry-in",
`invsqrt_sw_model.product` rounds each row: (C + 2^(s-1)) >> s).  The accumulator keeps
g guard bits below the delivered word F (`Params.glo`), and the delivered word is
rounded half up at 2^-F.

Table cost: unary-iteration QROM, one multi-controlled AND per row, word XORs are CNOTs.
Reported as `ands_table = (deg+1) * rows`; an ESTIMATE, used only for the ranking.

Verification level of everything here: (a) static/count analysis plus an exact full-domain
arithmetic error check.  No circuit, no simulator, no verifier run.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

MAX_X = 3133452
TOL_REL = 2.0**-24
OUT = Path("/kaggle/working")
try:
    OUT.mkdir(parents=True, exist_ok=True)
except OSError:                                    # local smoke test only
    OUT = Path(__file__).resolve().parent

T0 = time.time()


def log(msg):
    print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)


# --------------------------------------------------------------------------- domain
def decompose(xs):
    b = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64) + 1
    assert ((1 << (b - 1)) <= xs).all() and (xs < (1 << b)).all()
    q = (b - 1) // 2
    xn = xs << (2 * (10 - q))
    assert ((1 << 20) <= xn).all() and (xn < (1 << 22)).all()
    a = ((xn >> 21) & 1).astype(np.int64)
    return q, xn, a


def addr_t(xn, a, wh):
    """address (wh bits for a=0, wh+1 bits for a=1, under the leading 1) and the exact
    residual t (NT = 20-wh bits): nu = 1 + (idx + t/2^NT) / 2^(wh+a)."""
    nt = 20 - wh
    naddr = wh + a                                  # address width per input
    idx = np.zeros_like(xn)
    for k in range(1, wh + 2):                      # k = 1..wh+1
        sh = 20 + a - k
        bit = np.where(sh >= 0, (xn >> np.maximum(sh, 0)) & 1, 0)
        idx += bit * (k <= naddr) * (sh >= 0) * (1 << np.maximum(naddr - k, 0))
    t = np.zeros_like(xn)
    for j in range(nt):                             # t bit j (weight 2^(j-nt))
        k = naddr + nt - j
        sh = 20 + a - k
        bit = np.where(sh >= 0, (xn >> np.maximum(sh, 0)) & 1, 0)
        t += bit * (sh >= 0) * (1 << j)
    return idx, t, nt


# --------------------------------------------------------------------------- fits
def fit_segment(seg_width_exp, deg, i, npts=200, iters=100):
    """relative-error minimax polynomial in t on nu in [1+i*h, 1+(i+1)*h), h=2^-seg_width_exp.

    Lawson's iteratively reweighted least squares (no scipy): converges to
    min_c max_t |p(t) - g(t)| / g(t).
    """
    h = 2.0**-seg_width_exp
    t = 0.5 - 0.5 * np.cos(np.pi * np.arange(npts) / (npts - 1))
    g = 1.0 / np.sqrt(1.0 + i * h + t * h)
    V = np.stack([t**k for k in range(deg + 1)], axis=1)
    w = np.ones(npts)
    best, bestc = np.inf, None
    for _ in range(iters):
        W = w / (g * g)
        c = np.linalg.solve(V.T @ (V * W[:, None]), V.T @ (W * g))
        r = (V @ c - g) / g
        if not np.all(np.isfinite(r)):
            break
        e = np.abs(r).max()
        if e < best:
            best, bestc = e, c
        w = w * (np.abs(r) + 1e-18)
        w /= w.sum()
    return bestc, float(best)


def coef_widths(deg, wh, F):
    return [F] + [F + wh * k + 2 for k in range(1, deg + 1)]


# --------------------------------------------------------------------------- product
def mul(m_a, na, sa, m_b, nb, sb, out_lsb, rnd=True):
    """R with value R*2^-out_lsb ~ (m_a 2^-sa)(m_b 2^-sb), column truncated.

    rnd: round every row half up (a constant add, the tape's free carry-in).
    Returns (R, and_terms): one Toffoli per surviving (a-bit, b-bit) pair.
    """
    R = np.zeros_like(m_a)
    ands = 0
    for k in range(nb):
        bit = (m_b >> k) & 1
        e = k - sb + out_lsb - sa
        if e >= 0:
            contrib = m_a << e
        else:
            sh = -e
            contrib = (m_a + (1 << (sh - 1))) >> sh if rnd else (m_a >> sh)
        R += bit * contrib
        lo = sa + sb - out_lsb - k
        ands += max(0, na - max(0, lo))
    return R, ands


# --------------------------------------------------------------------------- family
def build_family(wh, deg, F):
    """per-parity coefficient tables (a=0: 2^wh rows, a=1: 2^(wh+1) rows) + widths."""
    tabs, errs = [], []
    widths = None
    for a in (0, 1):
        segw = wh + a
        rows = 1 << segw
        coefs, T = [], 0.0
        for i in range(rows):
            c, tmin = fit_segment(segw, deg, i, npts=min(400, 60 + (1 << (6 + deg))))
            coefs.append(c)
            T = max(T, tmin)
        w = coef_widths(deg, segw, F)
        widths = widths or w
        tab = np.zeros((deg + 1, rows), dtype=np.int64)
        sc = 2.0**-0.5 if a else 1.0
        for k in range(deg + 1):
            tab[k] = np.rint(np.array([sc * c[k] for c in coefs]) * 2.0**widths[k]).astype(np.int64)
        tabs.append(tab)
        errs.append(T)
    return tabs, widths, errs


def eval_family(wh, deg, F, g, dom, tabs, widths, rnd=True):
    """evaluate the family over the whole domain; returns the error/cost record."""
    nt = 20 - wh
    w_acc = F + g
    ands = 0
    Y = np.zeros_like(dom["xn"])
    for a in (0, 1):
        sel = dom["a"] == a
        idx = dom["idx"][a][sel]
        t = dom["t"][a][sel]
        tab = tabs[a]
        ya = tab[0][idx] << g
        for k in range(1, deg + 1):
            c_int = tab[k][idx]
            if k == 1:
                mb, nb, sb = t, nt, nt
            else:
                mb, nb, sb = t**k, nt * k, nt * k
            s, na = mul(c_int, widths[k] + 1, widths[k], mb, nb, sb, w_acc, rnd)
            ya = ya + s
            ands += na
        Y[sel] = ya
    exact = dom["f"]
    approx = Y.astype(np.float64) * 2.0**-w_acc
    ratio = np.abs(approx - exact) / exact / TOL_REL
    Yd = ((Y + (1 << (g - 1))) >> g) if g else Y
    approx_d = Yd.astype(np.float64) * 2.0**-F
    ratio_d = np.abs(approx_d - exact) / exact / TOL_REL
    rows = (1 << wh) + (1 << (wh + 1))
    return dict(family=f"poly{deg}", wh=wh, deg=deg, F=F, g=g, nt=nt,
                worst_ratio=float(ratio_d.max()),
                worst_ratio_acc=float(ratio.max()),
                n_viol=int((ratio_d > 1).sum()),
                worst_x=int(dom["xs"][int(np.argmax(ratio_d))]),
                q9999=float(np.quantile(ratio_d, 0.9999)),
                ands_mult=int(ands),
                ands_table=int((deg + 1) * rows),
                rows=rows, rotations=int(F + 1),
                coef_bits=[int(x) for x in widths])


def eval_nr(wh, F0, F, g, dom, tabs, widths):
    """linear seed at F0 bits, then one truncated Newton-Raphson step to F bits:
       y1 = y0 (3 - M y0^2) / 2."""
    nt = 20 - wh
    Y0 = np.zeros_like(dom["xn"])
    ands = 0
    for a in (0, 1):
        sel = dom["a"] == a
        idx, t, tab = dom["idx"][a][sel], dom["t"][a][sel], tabs[a]
        y = tab[0][idx]
        s, na = mul(tab[1][idx], widths[1] + 1, widths[1], t, nt, nt, F0)
        Y0[sel] = y + s
        ands += na
    sq, a2 = mul(Y0, F0 + 1, F0, Y0, F0 + 1, F0, F + 2)      # top bits of y0^2
    prod, a3 = mul(sq, F + 3, F + 2, dom["xn"], 22, 20, F - 1)  # M*y0^2
    z = (3 << (F - 1)) - prod
    Y, a4 = mul(Y0, F0 + 1, F0, z, F + 2, F - 1, F)          # y0*z  (value y0 z)
    exact = dom["f"]
    approx = Y.astype(np.float64) * 2.0**-(F + 1)            # y1 = y0 z / 2
    ratio = np.abs(approx - exact) / exact / TOL_REL
    rows = (1 << wh) + (1 << (wh + 1))
    return dict(family="lin+NR", wh=wh, deg="1+NR", F0=F0, F=F, nt=nt,
                worst_ratio=float(ratio.max()), n_viol=int((ratio > 1).sum()),
                worst_x=int(dom["xs"][int(np.argmax(ratio))]),
                q9999=float(np.quantile(ratio, 0.9999)),
                ands_mult=int(ands + a2 + a3 + a4),
                ands_table=int(2 * rows), rows=rows, rotations=int(F + 1),
                coef_bits=[int(x) for x in widths],
                parts=dict(seed=int(ands), sq=int(a2), prod=int(a3), final=int(a4)))


def preflight():
    """Kernel-environment sanity: competition mounts, baseline ZIP sha, kickmix import."""
    import hashlib
    import sys
    try:
        root = Path("/kaggle/input")
        ver = next(root.rglob("verify_submission_invsqrt.py"))
        kick = ver.parents[1].parent / "kickmix"
        sys.path.insert(0, str(kick))
        sys.path.insert(1, str(ver.parents[1]))
        import kickmix as km                    # noqa: F401   (Linux build on Kaggle)
        zp = next(p for p in root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
        sha = hashlib.file_digest(zp.open("rb"), "sha256").hexdigest()
        ok = sha == "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"
        log(f"preflight: verifier {ver} kickmix ok zip sha {sha[:12]} expected={ok}")
    except Exception as ex:                     # the screen itself needs no competition data
        log(f"preflight skipped: {type(ex).__name__}: {ex}")


def main():
    """Frontier: for each (WH0, degree, F) find the guard bits g that leave the largest
    phase margin, and price the resulting rotation word.  The answer word of F+1 bits is
    the widest object in the tape (the incumbent rotates 33), so F is the width lever."""
    preflight()
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    q, xn, a = decompose(xs)
    f = 1.0 / np.sqrt(xn.astype(np.float64) / 2.0**20)
    view = {}
    for wh in (5, 6, 7):
        idx, t, nt = addr_t(xn, a, wh)
        view[wh] = dict(idx=[idx, idx], t=[t, t])
    log(f"domain ready ({MAX_X} inputs)")

    rows = []
    for wh in (6, 7):
        for deg in (2, 3):
            for F in (26, 27, 28, 29, 30):
                tabs, widths, errs = build_family(wh, deg, F)
                log(f"family deg{deg} wh{wh} F{F}: fit a0 2^{math.log2(errs[0]):.2f} "
                    f"a1 2^{math.log2(errs[1]):.2f}")
                best = None
                for g in (0, 1, 2, 3):
                    r = eval_family(wh, deg, F, g, dict(xs=xs, xn=xn, a=a, f=f,
                                                        idx=view[wh]["idx"],
                                                        t=view[wh]["t"]), tabs, widths)
                    r["fit_err_a0"], r["fit_err_a1"] = errs
                    r["ands_total"] = r["ands_mult"] + r["ands_table"]
                    r["word_bits"] = F + 1
                    r["half_word"] = (F + 2) // 2
                    r["pass"] = r["worst_ratio"] < 1.0
                    rows.append(r)
                    log(f"  g{g}: ratio {r['worst_ratio']:7.3f} viol {r['n_viol']:>7d} "
                        f"ands {r['ands_mult']}+{r['ands_table']}={r['ands_total']}")
                    if best is None or r["worst_ratio"] < best["worst_ratio"]:
                        best = r
                log(f"  BEST deg{deg} wh{wh} F{F}: g{best['g']} ratio {best['worst_ratio']:.3f} "
                    f"ands {best['ands_total']} rot {best['rotations']}")

    for wh in (5, 6):
        for F0 in (14, 15):
            for F in (28, 30):
                tabs, widths, errs = build_family(wh, 1, F0)
                r = eval_nr(wh, F0, F, 4, dict(xs=xs, xn=xn, a=a, f=f,
                                               idx=view[wh]["idx"], t=view[wh]["t"]),
                            tabs, widths)
                r["ands_total"] = r["ands_mult"] + r["ands_table"]
                r["word_bits"] = F + 1
                r["pass"] = r["worst_ratio"] < 1.0
                rows.append(r)
                log(f"lin+NR wh{wh} F0{F0} F{F}: ratio {r['worst_ratio']:.3f} "
                    f"viol {r['n_viol']} ands {r['ands_total']} {r['parts']}")

    ok = [r for r in rows if r["pass"]]
    front = []
    for F in sorted({r["F"] for r in ok}):
        cand = [r for r in ok if r["F"] == F]
        front.append(min(cand, key=lambda r: (r["ands_total"], r["worst_ratio"])))
    summary = dict(max_x=MAX_X, tol_rel=TOL_REL, wall_s=round(time.time() - T0, 1),
                   baseline=dict(qubits=37, mean_toffoli=1406.3121123285118, static=1553,
                                 rotations=33, cost=60927.56295465577,
                                 worst_ratio=0.9994717987127908),
                   n_rows=len(rows), n_passing=len(ok), frontier=front,
                   ranked=sorted(ok, key=lambda r: r["ands_total"])[:20])
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    (OUT / "all.json").write_text(json.dumps(rows, indent=1))
    log(f"passing {len(ok)} / {len(rows)}")
    print("\n=== margin/cost frontier (best g per (deg, wh, F)) ===", flush=True)
    for F in sorted({r["F"] for r in rows}):
        for (deg, wh) in sorted({(r["deg"], r["wh"]) for r in rows}):
            cand = [r for r in rows if r["F"] == F and r["deg"] == deg and r["wh"] == wh]
            if not cand:
                continue
            b = min(cand, key=lambda r: r["worst_ratio"])
            tag = "PASS" if b["worst_ratio"] < 1 else "FAIL"
            print(f"F{F:2d} rot{b['rotations']:3d} deg{deg} wh{wh} g{b['g']}: {tag} "
                  f"ratio {b['worst_ratio']:7.3f} margin {1-min(b['worst_ratio'],1.0):6.3f} "
                  f"AND {b['ands_total']:5d} (mult {b['ands_mult']:4d} tab {b['ands_table']:4d}) "
                  f"word {b['word_bits']:2d} half {b['half_word']:2d}", flush=True)


if __name__ == "__main__":
    main()
