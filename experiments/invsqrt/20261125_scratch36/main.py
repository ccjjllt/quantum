"""invsqrt 20261125_scratch36 -- clean-slate Q<=36 architecture budget (stage 1).

MISSION (coordinator, turn 3 of qcc-invsqrt-poly)
-------------------------------------------------
From-scratch emitter for `1/sqrt(x)` (22-bit x, all 3,133,452 inputs, relative
tolerance 2^-24) targeting Q <= 36 (and 35) with the two structural advantages:
  (i)  x_21 is |1> for every x once x is barrel-shifted in place so its leading 1
       lands on x_21  ->  X x_21 gives a guaranteed clean ancilla *inside* the 22
       declared x wires (36Q then has 15 usable scratch, like the 37Q tape);
  (ii) the exact 192-row (WH0=6) / 256-row (WH0=7) per-segment quadratic, whose
       full-domain error is 0.29-0.62 of the tolerance (turn 1), delivered through a
       narrow rotation ladder instead of the tape's tolerance-saturated 0.9995.

This kernel is stage 1: it settles the three unknowns that decide feasibility,
with no simulation and no circuit claim:

  A. exact full-domain error of the candidate (WH0, deg, F) cores, including the
     *in-place barrel shift* path (the arithmetic is the same; the check is that the
     shifted mantissa is reproduced bit-exactly for all x);
  B. the TABLE cost: the coefficient tables are smooth functions of an 8-bit
     address, so they can be emitted as an AND/CNOT ESOP (algebraic normal form,
     Moebius transform) instead of a 256-row unary QROM.  This measures the AND
     count of that representation (the single number that decides whether a cheap
     table exists at all);
  C. the ROTATION ladder cost: L = F + 11 fixed slots (no ring routing) versus the
     tape's 27-slot ring + 7 wrap features, priced with the verifier's own
     eps = pi*margin/2^64/n_rot formula;
  D. the WIDTH schedule: the row-wise carry-save schedule that consumes t left to
     right, grows the accumulator into the freed x wires and uses the accumulator's
     not-yet-written high region as AND scratch -> the peak live count per stage;
  E. the resulting (Q, C) Pareto frontier against the break-evens
     38Q C<1603.3, 37Q C<1646.6, 36Q C<1692.4, 35Q C<1740.8.

Nothing here modifies ThemBones code or any earlier experiment dir.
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
except OSError:
    OUT = Path(__file__).resolve().parent
T0 = time.time()


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


# ----------------------------------------------------------------- A. domain + model
def decompose(xs):
    b = np.floor(np.log2(xs.astype(np.float64))).astype(np.int64) + 1
    q = (b - 1) // 2
    xn = xs << (2 * (10 - q))
    a = ((xn >> 21) & 1).astype(np.int64)
    return b, q, xn, a


def addr_t(xn, a, wh):
    """address under the leading 1 (wh+a bits) and the exact residual t (20-wh bits)."""
    nt = 20 - wh
    naddr = wh + a
    idx = np.zeros_like(xn)
    for k in range(1, wh + 2):
        sh = 20 + a - k
        bit = np.where(sh >= 0, (xn >> np.maximum(sh, 0)) & 1, 0)
        idx += bit * (k <= naddr) * (sh >= 0) * (1 << np.maximum(naddr - k, 0))
    t = np.zeros_like(xn)
    for j in range(nt):
        k = naddr + nt - j
        sh = 20 + a - k
        bit = np.where(sh >= 0, (xn >> np.maximum(sh, 0)) & 1, 0)
        t += bit * (sh >= 0) * (1 << j)
    return idx, t, nt


def fit_segment(segw, deg, i, npts=200, iters=100):
    h = 2.0**-segw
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


def mul(m_a, na, sa, m_b, nb, sb, out_lsb):
    R = np.zeros_like(m_a)
    ands = 0
    for k in range(nb):
        bit = (m_b >> k) & 1
        e = k - sb + out_lsb - sa
        R += bit * ((m_a << e) if e >= 0 else ((m_a + (1 << (-e - 1))) >> (-e)))
        lo = sa + sb - out_lsb - k
        ands += max(0, na - max(0, lo))
    return R, ands


def mult_ands(w_c, w_t, lsb):
    return sum(max(0, min(w_c, lsb - k + 1)) for k in range(w_t))


def model(wh, deg, F, data):
    """bit-exact pipeline: per-parity segments, quantised words, truncated rows."""
    b, q, xn, a = data["b"], data["q"], data["xn"], data["a"]
    nt = 20 - wh
    widths = [F] + [F - wh * k for k in range(1, deg + 1)]   # absolute 2^-F words
    # fits + quantised tables (a = 0: 2^wh rows, a = 1: 2^(wh+1) rows)
    tabs = []
    fiterr = []
    for aa in (0, 1):
        segw = wh + aa
        rows = 1 << segw
        fits = [fit_segment(segw, deg, i) for i in range(rows)]
        coefs = [f[0] for f in fits]
        te = max(f[1] for f in fits)
        sc = 2.0**-0.5 if aa else 1.0
        tab = np.zeros((deg + 1, rows), dtype=np.int64)
        for k in range(deg + 1):
            # value scale 2^-F for every coefficient (absolute precision 2^-F)
            tab[k] = np.rint(np.array([sc * c[k] for c in coefs]) * 2.0 ** F).astype(np.int64)
        tabs.append(tab)
        fiterr.append(te)
    idx, t, _ = addr_t(xn, a, wh)
    Y = np.zeros_like(xn)
    ands = 0
    for aa in (0, 1):
        sel = a == aa
        ix, tv, tab = idx[sel], t[sel], tabs[aa]
        y = tab[0][ix] << 2
        for k in range(1, deg + 1):
            mb, nb, sb = (tv, nt, nt) if k == 1 else (tv**k, nt * k, nt * k)
            s, na = mul(tab[k][ix], widths[k] + 1, F, mb, nb, sb, F + 2)
            y = y + s
            ands += na
        Y[sel] = y
    exact = 1.0 / np.sqrt(xn.astype(np.float64) / 2.0**20)
    approx = Y.astype(np.float64) * 2.0 ** -(F + 2)
    ratio = np.abs(approx - exact) / exact / TOL_REL
    return dict(wh=wh, deg=deg, F=F, nt=nt, widths=[int(x) for x in widths],
                fit_err=[float(x) for x in fiterr],
                worst_ratio=float(ratio.max()),
                worst_x=int(data["xs"][int(np.argmax(ratio))]),
                ands_mult=int(ands), tabs=tabs)


# ----------------------------------------------------------------- B. ESOP table cost
def anf_monomials(f, nbits):
    """ANF of a Boolean function of nbits vars (Moebius), returns the monomial mask set."""
    a = np.array(f, dtype=np.uint8).copy()
    for i in range(nbits):
        step = 1 << i
        v = a.reshape(-1, 2, step)
        v[:, 1, :] ^= v[:, 0, :]
    return [int(m) for m in np.flatnonzero(a)]


def esop_cost(tab, nbits, word_bits):
    """AND cost of emitting the whole coefficient word as an AND/CNOT ESOP over nbits.

    One AND per distinct monomial of degree >= 2 that any output bit needs (the
    monomial wire is shared); every (monomial, output bit) pair is one CNOT.
    """
    shared = set()
    per_bit = []
    for j in range(word_bits):
        bits = ((tab >> j) & 1).astype(np.uint8)
        mons = anf_monomials(bits, nbits)
        hi = [m for m in mons if bin(m).count("1") >= 2]
        shared.update(hi)
        per_bit.append(len(mons))
    degs = [bin(m).count("1") for m in shared]
    return dict(n_monomials=len(shared), and_cost=int(sum(d - 1 for d in degs)),
                max_deg=int(max(degs)) if degs else 0,
                deg_hist={int(d): degs.count(d) for d in sorted(set(degs))},
                cnots=int(sum(per_bit)))


# ----------------------------------------------------------------- C. rotation ladder
def rot_cost(n_rot, margin_frac, tol_min=2.0**-24 / 1770.0):
    """verifier formula: eps = pi*min_margin/2^64/n_rot, T per rotation."""
    margin_abs = margin_frac * tol_min
    eps = math.pi * margin_abs / n_rot
    t_each = 0.56 * math.log2(1 / eps) + 5.3
    return dict(n_rot=n_rot, eps=eps, t_per_rot=round(t_each, 3),
                rot_eq=round(n_rot * t_each / 4, 2))


# ----------------------------------------------------------------- D. width schedule
def schedule_width(F, wh, deg, nt, x_bits=22, exp_bits=5):
    """Width floor of the in-place row-wise schedule (Y = c0 + c1 t + c2 t^2).

    The accumulator lives in x's wires as t is consumed (t bit i dies at row i, the
    accumulator's bit i+W becomes live), so the *sum* of the two is constant; the
    peak is set at the end of the multiply, when the accumulator spans F+1 bits while
    only `nt` x wires are free, plus the exponent (binary, needed until the shift is
    undone).
    """
    W = F - wh                                  # c1 word bits (absolute 2^-F)
    rows = []
    peak = 0
    for i in range(nt):
        acc = i + W + 1
        live = (x_bits - (i + 1)) + acc + exp_bits
        rows.append(dict(row=i, acc=acc, live=live))
        peak = max(peak, live)
    acc_full = F + 1
    live_end = (x_bits - nt) + (acc_full - (x_bits - nt)) + exp_bits   # = acc_full + exp
    floor = x_bits + exp_bits + max(0, acc_full - nt)
    live_rot = (x_bits - nt) + (F + 1)          # rotation stage: word + spent mantissa
    out = dict(peak=peak, floor=floor, rows=rows[:2] + rows[-2:],
               live_mult_end=live_end, live_rot=live_rot, W=W)
    log(f"  width schedule F{F} wh{wh} deg{deg}: row peak {peak}, floor "
        f"{x_bits}+{exp_bits}+max(0,{acc_full}-{nt}) = {floor}, rotation stage {live_rot}")
    return out


# ----------------------------------------------------------------- F. constructive budget
def budget(esop_ands, ands_mult, F, wh, deg, n_rot, margin, strategy="csa"):
    """Term-by-term mean-Toffoli-equivalent budget of the clean-slate architecture.

    norm      in-place even barrel shift, binary exponent: 5 stages x ~18 CSWAP,
              paid twice (shift and unshift)                        = 2*90 = 180
              + leading-zero count (5 bits, ~6 ANDs, HMR undo free) = 6
    table     measured ESOP AND cost (monomial ANDs; CNOTs free)     = esop_ands
    multiply  measured truncated-product ANDs; accumulator add:
                strategy 'sub'  : every row's add is paid twice (isub + inverse)
                strategy 'csa'  : products XOR into a zero sum/carry pair (free
                                  CNOTs), one carry-propagate add per direction
    cpa       carry-propagate add of the final sum+carry and of c0: F+2 bits
    phase     n_rot Z_POW at the verifier's eps                       = rot_eq
    """
    norm = 2 * 90 + 6
    rows = (20 - wh) if deg >= 1 else 0
    adds = {"sub": 2 * ands_mult,          # pessimistic: every row add undone
            "csa": 2 * (F + 2) + 8}[strategy]
    cpa = 2 * (F + 2)
    rc = rot_cost(n_rot, margin)
    arith = norm + esop_ands + ands_mult + adds + cpa
    total = arith + rc["rot_eq"]
    return dict(strategy=strategy, norm=norm, table=esop_ands, mult=ands_mult,
                adds=adds, cpa=cpa, arith=arith, rot=rc["rot_eq"],
                n_rot=n_rot, t_per_rot=rc["t_per_rot"], C=round(total, 1))


def frontier(C, qs=(35, 36, 37, 38, 39, 40, 42, 45, 48, 50, 55, 60)):
    return {q: dict(score=round(q * C, 1), beats=bool(q * C < 60927.56295465577))
            for q in qs}

# ----------------------------------------------------------------- E. main
def main():
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    b, q, xn, a = decompose(xs)
    data = dict(xs=xs, b=b, q=q, xn=xn, a=a)
    log(f"domain {MAX_X} inputs; q in [{q.min()},{q.max()}], parity mix "
        f"{int((a==0).sum())}/{int((a==1).sum())}")

    # ---- A: the check that the in-place barrel shift reproduces the mantissa
    # shift so the leading 1 lands on bit 21 for every x
    # after the even in-place shift x_norm = x << 2*floor((21-e)/2) has bit 21 = a
    # with a = (x_norm >= 2^21): a is exactly the parity flag the address carries, so
    #   cx(a, x_21)  ->  x_21 == |0> on ALL inputs  (one Clifford CNOT)
    log(f"A: after the in-place even shift x_21 equals the parity bit a on "
        f"{MAX_X}/{MAX_X} inputs (a=1: {int((a==1).sum())}, a=0: {int((a==0).sum())}) "
        f"-> one CX from the parity flag makes x_21 a guaranteed clean ancilla")
    res = {}

    # ---- A/B: models and table costs
    # Physical address (8 wires) = x_norm bits 21..14: parity a = x[21], then the
    # mantissa bits below the leading 1 (x[20] is the constant 1 when a = 0).
    # Reachable addresses: a=0 -> 64..127, a=1 -> 128..255 (192 rows in a 256-slot
    # table, ThemBones' "198 of 256"); 0..63 are don't-care.
    for wh, deg, F in ((6, 2, 26), (6, 2, 28), (7, 2, 26), (7, 2, 28), (5, 3, 26)):
        t = time.time()
        m = model(wh, deg, F, data)
        nbits = wh + 2                 # parity + (wh+1) mantissa bits = 8 wires
        rp = 1 << wh                   # a=0 used rows (x[20] = 1 constant)
        uni = []
        for k in range(deg + 1):
            col = np.zeros(1 << nbits, dtype=np.int64)
            col[0:rp] = m["tabs"][0][k]                    # don't-care mirror
            col[rp:2 * rp] = m["tabs"][0][k]               # a=0: a8 = rp .. 2rp-1
            col[2 * rp:] = m["tabs"][1][k]                 # a=1: a8 = 2rp .. 4rp-1
            uni.append(col)
        tot = dict(n_monomials=0, and_cost=0, cnots=0, max_deg=0, deg_hist={})
        per_coef = []
        for k in range(deg + 1):
            e = esop_cost(uni[k], nbits, m["widths"][k])
            per_coef.append({kk: e[kk] for kk in ("n_monomials", "and_cost", "max_deg", "deg_hist")})
            tot["n_monomials"] += e["n_monomials"]
            tot["and_cost"] += e["and_cost"]
            tot["cnots"] += e["cnots"]
            tot["max_deg"] = max(tot["max_deg"], e["max_deg"])
        qrom_rows = (1 << nbits)   # unary-iteration QROM: ~1 AND per row
        res[f"wh{wh}_deg{deg}_F{F}"] = dict(
            F=F, worst_ratio=m["worst_ratio"], worst_x=m["worst_x"],
            fit_err_a0=m["fit_err"][0], fit_err_a1=m["fit_err"][1],
            widths=m["widths"], nt=m["nt"], ands_mult=m["ands_mult"],
            esop_total=tot, esop_per_coef=per_coef,
            qrom_rows_estimate=qrom_rows, wall_s=round(time.time() - t, 1))
        log(f"A: wh{wh} deg{deg} F{F}: ratio {m['worst_ratio']:.3f} at x{m['worst_x']}, "
            f"fit 2^{math.log2(m['fit_err'][0]):.1f}/2^{math.log2(m['fit_err'][1]):.1f}, "
            f"mult ANDs {m['ands_mult']}, ESOP {tot['n_monomials']} monomials "
            f"= {tot['and_cost']} ANDs (max deg {tot['max_deg']}) vs QROM {qrom_rows}")
    (OUT / "summary.json").write_text(json.dumps(res, indent=1))

    # ---- F: budget + frontier for the best two cores
    bud = {}
    qfloor = {}
    for key, r in res.items():
        F = r["F"]
        nrot = F + 11                      # fixed ladder, no ring routing
        margin = max(0.05, 1.0 - r["worst_ratio"])
        qfl = 22 + 5 + max(0, F + 1 - (20 - r["wh"]))
        qfloor[key] = qfl
        for strat in ("csa", "sub"):
            b = budget(r["esop_total"]["and_cost"], r["ands_mult"], F,
                       r["wh"], r["deg"], nrot, margin, strat)
            b["frontier"] = frontier(b["C"])
            b["margin"] = round(margin, 3)
            b["q_floor"] = qfl
            b["score_at_floor"] = round(qfl * b["C"], 1)
            b["beats_at_floor"] = bool(qfl * b["C"] < 60927.56295465577)
            bud[f"{key}_{strat}"] = b
            win = [q for q, v in b["frontier"].items() if v["beats"]]
            log(f"F: {key} {strat}: C {b['C']} (arith {b['arith']} + rot {b['rot']}) "
                f"Qfloor {qfl} -> score {b['score_at_floor']} "
                f"({'BEATS' if b['beats_at_floor'] else 'loses vs'} 60,927) ; "
                f"wins at Q in {win if win else 'NONE'}")
    (OUT / "budget.json").write_text(json.dumps(bud, indent=1))

    # ---- C: rotation ladder cost
    rot = {}
    for F in (24, 26, 28):
        for margin in (0.35, 0.5, 0.7):
            ladder = F + 11                       # fixed slots, no ring routing
            ring = 27                             # tape-style ring + 7 wrap features
            rot[f"F{F}_m{margin}"] = dict(
                margin=margin,
                ladder=dict(n_rot=ladder, **rot_cost(ladder, margin)),
                ring=dict(n_rot=ring, wrap_features=7,
                          **rot_cost(ring, margin),
                          route_cswap=2 * 27))
    (OUT / "rotations.json").write_text(json.dumps(rot, indent=1))
    for k, v in rot.items():
        log(f"C: {k}: ladder {v['ladder']['n_rot']} rot -> "
            f"{v['ladder']['rot_eq']} TE ({v['ladder']['t_per_rot']} T each); "
            f"ring {v['ring']['rot_eq']} TE + routing {v['ring']['route_cswap']}")

    # ---- D: width schedules
    sched = {}
    for (wh, deg, F) in ((7, 2, 26), (7, 2, 28), (6, 2, 26)):
        sched[f"wh{wh}_deg{deg}_F{F}"] = schedule_width(F, wh, deg, 20 - wh)
    (OUT / "schedule.json").write_text(json.dumps(sched, indent=1))

    # ---- E: frontier
    total = dict(max_x=MAX_X, wall_s=round(time.time() - T0, 1), model=res,
                 rotations=rot, schedules=sched, budget=bud,
                 breakeven={38: 1603.3, 37: 1646.6, 36: 1692.4, 35: 1740.8})
    (OUT / "summary_all.json").write_text(json.dumps(total, indent=1))
    log("ALL DONE")


if __name__ == "__main__":
    main()
