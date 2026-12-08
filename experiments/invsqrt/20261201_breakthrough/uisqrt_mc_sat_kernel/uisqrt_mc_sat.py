#!/usr/bin/env python3
"""
uisqrt_mc_sat.py -- EXACT Multiplicative-Complexity (MC) SAT synthesis for the
invsqrt "uisqrt" tail blocks (20261201_breakthrough / uisqrt_mc_sat_v1).

Model (AND-XOR / MC model, constants allowed):
  wires w_0..w_{n-1} are the n inputs (bit j of X[s]); wire w_{n+t} = g_t.
  For each gate t = 0..k-1:
      L_t = L_{t,-1} ^ XOR_{j<n+t} L_{t,j} & w_j
      R_t = R_{t,-1} ^ XOR_{j<n+t} R_{t,j} & w_j
      g_t = L_t & R_t
  For each output bit b = 0..m-1:
      O_b = O_{b,-1} ^ XOR_{j<n+k} O_{b,j} & w_j
  and every care row s must satisfy O_b(s) = bit b of Y[s] for all b.

  The target is a PARTIAL function on the care rows only (48 rows for n=6,
  192 rows for n=11/10); all other states are don't-cares.

Symmetry breaking, per gate (AND is commutative, so L<->R is a symmetry):
  the highest nonzero coefficient index of L_t is strictly greater than the
  highest nonzero coefficient index of R_t, and R_t is non-constant.  Gate 0 is
  exempt when fix_first_gate is given (it is fully fixed).
  This is the "strict-max" pivot break.  It removes the L<->R swap symmetry;
  in the rare case max(L_t) == max(R_t) (both sides touch the newest wire) it
  also removes those solutions.  Every record carries "pivot": "strict-max" so
  the scope of an UNSAT answer stays explicit.  Degenerate (constant-side)
  gates are excluded; any such gate can be inlined/rewritten without changing
  feasibility for k >= 1, so this does not change the minimal MC.

Exit statuses per task:
  SAT     -> exact (L,R,O) extracted AND re-verified in pure Python on 100% of rows
  UNSAT   -> cadical195 proved none (under the pivot break above)
  TIMEOUT -> worker terminated after the per-task budget
  ERROR   -> exception in the worker (traceback recorded)
  BAD     -> solver said SAT but the extracted coefficients failed verification
"""
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from queue import Empty

T0 = time.time()


def log(msg):
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


log("installing python-sat ...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "python-sat"])
from pysat.formula import IDPool  # noqa: E402
from pysat.solvers import Solver  # noqa: E402


# ============================================================================
# Embedded care-set data (exact copy of uisqrt_mc_data.json).
# keys -> {"n": int, "m": int, "X": [int,...], "Y": [int,...]}
# ============================================================================
DATA = {"s12_fwd": {"n": 6, "m": 4, "X": [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63], "Y": [7, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 9, 10, 10, 10, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 13, 14, 14, 14, 14, 15, 15, 15, 15, 8, 8, 8, 8, 9, 9, 9]}, "s12_inv": {"n": 6, "m": 4, "X": [31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 39, 40, 41, 42, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 55, 56, 57, 58, 59, 60, 61, 62, 63, 32, 33, 34, 35, 36, 37, 38], "Y": [4, 4, 4, 4, 5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7, 7, 8, 8, 8, 8, 9, 9, 9, 9, 10, 10, 10, 10, 11, 11, 11, 11, 12, 12, 12, 12, 13, 13, 13, 13, 14, 14, 14, 14, 15, 15, 15, 15]}, "s23_inv_tail": {"n": 11, "m": 2, "X": [1111, 1112, 1113, 1114, 1315, 1316, 1317, 1318, 1575, 1576, 1577, 1578, 1835, 1836, 1837, 1838, 47, 48, 49, 50, 307, 308, 309, 310, 567, 568, 569, 570, 827, 828, 829, 830, 1087, 1024, 1025, 1026, 1283, 1284, 1285, 1286, 1543, 1544, 1545, 1546, 1803, 1804, 1805, 1806, 15, 16, 17, 18, 275, 276, 277, 278, 535, 536, 537, 538, 795, 796, 797, 798, 1159, 1160, 1161, 1162, 1419, 1420, 1421, 1422, 1679, 1680, 1681, 1682, 1939, 1940, 1941, 1942, 103, 104, 105, 106, 363, 364, 365, 366, 623, 624, 625, 626, 883, 884, 885, 886, 1143, 1144, 1145, 1146, 1403, 1404, 1405, 1406, 1663, 1600, 1601, 1602, 1859, 1860, 1861, 1862, 71, 72, 73, 74, 331, 332, 333, 334, 591, 592, 593, 594, 851, 852, 853, 854, 1263, 1264, 1265, 1266, 1523, 1524, 1525, 1526, 1783, 1784, 1785, 1786, 2043, 2044, 2045, 2046, 255, 192, 193, 194, 451, 452, 453, 454, 711, 712, 713, 714, 971, 972, 973, 974, 1231, 1232, 1233, 1234, 1451, 1452, 1453, 1454, 1711, 1712, 1713, 1714, 1971, 1972, 1973, 1974, 183, 184, 185, 186, 443, 444, 445, 446, 703, 640, 641, 642, 899, 900, 901, 902], "Y": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]}, "s123_inv_tail": {"n": 11, "m": 3, "X": [87, 88, 89, 90, 291, 292, 293, 294, 551, 552, 553, 554, 811, 812, 813, 814, 1071, 1072, 1073, 1074, 1331, 1332, 1333, 1334, 1591, 1592, 1593, 1594, 1851, 1852, 1853, 1854, 63, 0, 1, 2, 259, 260, 261, 262, 519, 520, 521, 522, 779, 780, 781, 782, 1039, 1040, 1041, 1042, 1299, 1300, 1301, 1302, 1559, 1560, 1561, 1562, 1819, 1820, 1821, 1822, 135, 136, 137, 138, 395, 396, 397, 398, 655, 656, 657, 658, 915, 916, 917, 918, 1127, 1128, 1129, 1130, 1387, 1388, 1389, 1390, 1647, 1648, 1649, 1650, 1907, 1908, 1909, 1910, 119, 120, 121, 122, 379, 380, 381, 382, 639, 576, 577, 578, 835, 836, 837, 838, 1095, 1096, 1097, 1098, 1355, 1356, 1357, 1358, 1615, 1616, 1617, 1618, 1875, 1876, 1877, 1878, 239, 240, 241, 242, 499, 500, 501, 502, 759, 760, 761, 762, 1019, 1020, 1021, 1022, 1279, 1216, 1217, 1218, 1475, 1476, 1477, 1478, 1735, 1736, 1737, 1738, 1995, 1996, 1997, 1998, 207, 208, 209, 210, 427, 428, 429, 430, 687, 688, 689, 690, 947, 948, 949, 950, 1207, 1208, 1209, 1210, 1467, 1468, 1469, 1470, 1727, 1664, 1665, 1666, 1923, 1924, 1925, 1926], "Y": [2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7]}, "s23_fwd_tail": {"n": 10, "m": 3, "X": [816, 49, 50, 51, 52, 309, 310, 311, 312, 569, 570, 571, 572, 829, 830, 831, 832, 65, 66, 67, 68, 325, 326, 327, 328, 585, 586, 587, 588, 845, 846, 847, 848, 81, 82, 83, 84, 341, 342, 343, 344, 601, 602, 603, 604, 861, 862, 863, 864, 97, 98, 99, 100, 357, 358, 359, 360, 617, 618, 619, 620, 877, 878, 879, 496, 753, 754, 755, 756, 1013, 1014, 1015, 1016, 249, 250, 251, 252, 509, 510, 511, 768, 1, 2, 3, 4, 261, 262, 263, 264, 521, 522, 523, 524, 781, 782, 783, 784, 17, 18, 19, 20, 277, 278, 279, 280, 537, 538, 539, 540, 797, 798, 799, 800, 33, 34, 35, 36, 293, 294, 295, 296, 553, 554, 555, 556, 813, 814, 815, 432, 689, 690, 691, 692, 949, 950, 951, 952, 185, 186, 187, 188, 445, 446, 447, 448, 705, 706, 707, 708, 965, 966, 967, 968, 201, 202, 203, 204, 461, 462, 463, 464, 721, 722, 723, 724, 981, 982, 983, 984, 217, 218, 219, 220, 477, 478, 479, 480, 737, 738, 739, 740, 997, 998, 999, 1000, 233, 234, 235, 236, 493, 494, 495], "Y": [5, 5, 5, 5, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 6, 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 6, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 0, 0, 0, 0, 0, 0, 0]}}


# ============================================================================
# CNF builder
# ============================================================================
def _build_mc_cnf(X, Y, n, m, k, fix_first_gate, pivot="strict-max"):
    """Encode the exact k-gate MC synthesis problem on the care rows.

    Returns (clauses, ctx) where ctx holds the variable ids needed for model
    extraction.  Clause growth is O(rows * k * (n+k)).
    """
    pool = IDPool()
    cls = []
    T = pool.id()
    F = -T
    cls.append([T])

    def xor2(a, b):
        if a == F:
            return b
        if b == F:
            return a
        if a == T:
            return -b
        if b == T:
            return -a
        if a == b:
            return F
        if a == -b:
            return T
        c = pool.id()
        cls.append([-a, -b, -c])
        cls.append([a, b, -c])
        cls.append([a, -b, c])
        cls.append([-a, b, c])
        return c

    def and2(a, b):
        if a == F or b == F:
            return F
        if a == T:
            return b
        if b == T:
            return a
        if a == b:
            return a
        if a == -b:
            return F
        c = pool.id()
        cls.append([-c, a])
        cls.append([-c, b])
        cls.append([c, -a, -b])
        return c

    def xor_list(lits):
        acc = F
        for lit in lits:
            acc = xor2(acc, lit)
        return acc

    # ---- design variables -------------------------------------------------
    coefL, coefR, constL, constR = [], [], [], []
    for t in range(k):
        w = n + t
        coefL.append([pool.id() for _ in range(w)])
        coefR.append([pool.id() for _ in range(w)])
        constL.append(pool.id())
        constR.append(pool.id())
    out = []  # out[b] = [const, c_0 .. c_{n+k-1}]
    for _b in range(m):
        out.append([pool.id() for _ in range(1 + n + k)])

    # ---- gate 0 pinned by the caller -------------------------------------
    if fix_first_gate is not None:
        if k == 0:
            raise ValueError("fix_first_gate given with k=0")
        lm, rm, lc, rc = fix_first_gate
        for j in range(n):
            cls.append([coefL[0][j]] if (lm >> j) & 1 else [-coefL[0][j]])
            cls.append([coefR[0][j]] if (rm >> j) & 1 else [-coefR[0][j]])
        cls.append([constL[0]] if lc else [-constL[0]])
        cls.append([constR[0]] if rc else [-constR[0]])

    # ---- per-gate pivot symmetry break -----------------------------------
    # maxL > maxR  <=>  exists j with L_j = 1 and no R at index >= j.
    # (clause [-L_j, -suffixR_j] for all j would be WRONG: it also kills
    #  lower L bits when a higher R bit exists -- hence the q_j variables.)
    first_free = 1 if (fix_first_gate is not None and k > 0) else 0
    if pivot is not None:
        for t in range(first_free, k):
            w = n + t
            r = coefR[t]
            suf = [0] * w
            s = r[-1]
            suf[w - 1] = s
            for j in range(w - 2, -1, -1):
                nv = pool.id()
                cls.append([-r[j], nv])
                cls.append([-s, nv])
                cls.append([r[j], s, -nv])
                s = nv
                suf[j] = s
            cls.append([suf[0]])  # R_t has >= 1 nonzero variable index
            qs = []
            for j in range(w):
                q = pool.id()
                cls.append([-q, coefL[t][j]])
                cls.append([-q, -suf[j]])
                cls.append([q, -coefL[t][j], suf[j]])
                qs.append(q)
            cls.append(qs)  # some q_j: highest L index beats every R index

    # ---- care rows --------------------------------------------------------
    for x, y in zip(X, Y):
        bits = [(x >> j) & 1 for j in range(n)]
        on = [j for j in range(n) if bits[j]]
        g = []
        for t in range(k):
            lt = [constL[t]]
            rt = [constR[t]]
            for j in on:
                lt.append(coefL[t][j])
                rt.append(coefR[t][j])
            for h in range(t):
                lt.append(and2(g[h], coefL[t][n + h]))
                rt.append(and2(g[h], coefR[t][n + h]))
            g.append(and2(xor_list(lt), xor_list(rt)))
        for b in range(m):
            ob = out[b]
            ot = [ob[0]]
            for j in on:
                ot.append(ob[1 + j])
            for h in range(k):
                ot.append(and2(g[h], ob[1 + n + h]))
            ov = xor_list(ot)
            cls.append([ov] if ((y >> b) & 1) else [-ov])

    ctx = {
        "coefL": coefL,
        "coefR": coefR,
        "constL": constL,
        "constR": constR,
        "out": out,
        "nvars": pool.top,
        "nclauses": len(cls),
    }
    return cls, ctx


# ============================================================================
# Extraction and pure-Python verification
# ============================================================================
def _extract(ctx, model, n, m, k):
    coefL, coefR = ctx["coefL"], ctx["coefR"]
    gates = []
    for t in range(k):
        gates.append({
            "left": [j for j in range(n + t) if coefL[t][j] in model],
            "right": [j for j in range(n + t) if coefR[t][j] in model],
            "l_const": 1 if ctx["constL"][t] in model else 0,
            "r_const": 1 if ctx["constR"][t] in model else 0,
        })
    outputs = []
    for b in range(m):
        ob = ctx["out"][b]
        outputs.append({
            "coeffs": [j for j in range(n + k) if ob[1 + j] in model],
            "const": 1 if ob[0] in model else 0,
        })
    return gates, outputs


def _eval_bits(gates, outputs, x, n):
    """Pure-Python evaluator for one input pattern (index 0..n-1 = inputs)."""
    vals = [(x >> j) & 1 for j in range(n)]
    for gd in gates:
        lv = gd["l_const"] & 1
        for j in gd["left"]:
            lv ^= vals[j]
        rv = gd["r_const"] & 1
        for j in gd["right"]:
            rv ^= vals[j]
        vals.append(lv & rv)
    got = 0
    for b, od in enumerate(outputs):
        v = od["const"] & 1
        for j in od["coeffs"]:
            v ^= vals[j]
        got |= (v & 1) << b
    return got


def _check_structure(gates, outputs, n, m, k, fix_first_gate, pivot):
    """Structural checks: index ranges, non-degenerate sides, pivot, pin."""
    for t, gd in enumerate(gates):
        lim = n + t
        for j in gd["left"] + gd["right"]:
            if not (0 <= j < lim):
                return f"gate {t}: coefficient index {j} outside 0..{lim - 1}"
        if not gd["right"]:
            return f"gate {t}: R_t is constant (R must be non-constant)"
        if not (fix_first_gate is not None and t == 0):
            if not gd["left"]:
                return f"gate {t}: L_t is constant"
            if pivot is not None and max(gd["left"]) <= max(gd["right"]):
                return f"gate {t}: pivot break violated (maxL={max(gd['left'])} <= maxR={max(gd['right'])})"
    for b, od in enumerate(outputs):
        for j in od["coeffs"]:
            if not (0 <= j < n + k):
                return f"output {b}: coefficient index {j} outside 0..{n + k - 1}"
    if fix_first_gate is not None and k > 0:
        lm, rm, lc, rc = fix_first_gate
        g0 = gates[0]
        want_l = {j for j in range(n) if (lm >> j) & 1}
        want_r = {j for j in range(n) if (rm >> j) & 1}
        if set(g0["left"]) != want_l or set(g0["right"]) != want_r:
            return "gate 0 does not match fix_first_gate masks"
        if g0["l_const"] != (lc & 1) or g0["r_const"] != (rc & 1):
            return "gate 0 does not match fix_first_gate constants"
    return None


def _verify(gates, outputs, X, Y, n, m, k, fix_first_gate, pivot):
    """Re-evaluate the extracted circuit on 100% of the care rows."""
    problem = _check_structure(gates, outputs, n, m, k, fix_first_gate, pivot)
    if problem is not None:
        return False, problem
    for i, (x, y) in enumerate(zip(X, Y)):
        got = _eval_bits(gates, outputs, x, n)
        if got != y:
            return False, f"row {i}: X={x} expected Y={y} got {got}"
    return True, ""


# ============================================================================
# Worker
# ============================================================================
def _solver_name_for(preferred="cadical195"):
    for name in (preferred, "cadical153", "glucose3", "minisat22"):
        try:
            Solver(name=name).delete()
            return name
        except Exception:
            continue
    raise RuntimeError("no usable pysat solver")


def _solve_worker(q, tag, X, Y, n, m, k, timeout_s, fix_first_gate, pivot):
    t0 = time.time()
    rec = {
        "tag": tag, "n": n, "m": m, "k": k, "rows": len(X),
        "timeout_s": timeout_s,
        "fix_first_gate": list(fix_first_gate) if fix_first_gate is not None else None,
        "pivot": pivot,
    }
    try:
        cls, ctx = _build_mc_cnf(X, Y, n, m, k, fix_first_gate, pivot)
        rec["nvars"] = ctx["nvars"]
        rec["nclauses"] = ctx["nclauses"]
        name = _solver_name_for()
        rec["solver"] = name
        s = Solver(name=name, bootstrap_with=cls)
        try:
            sat = s.solve()
            elapsed = time.time() - t0
            if sat:
                model = set(s.get_model() or [])
                gates, outputs = _extract(ctx, model, n, m, k)
                ok, why = _verify(gates, outputs, X, Y, n, m, k, fix_first_gate, pivot)
                rec.update({
                    "status": "SAT" if ok else "BAD",
                    "time": elapsed,
                    "verified": ok,
                    "verify_detail": why,
                    "gates": gates,
                    "outputs": outputs,
                    "mc_gates": k,
                })
            else:
                rec.update({"status": "UNSAT", "time": elapsed})
        finally:
            s.delete()
    except Exception as exc:
        rec.update({
            "status": "ERROR",
            "time": time.time() - t0,
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc()[-2000:],
        })
    try:
        q.put(rec)
    except Exception:
        pass


# ============================================================================
# Parallel scheduler: 4 workers, per-task wall-clock timeout
# ============================================================================
def _fmt_side(idxs, const, n):
    parts = [(f"w{j}" if j < n else f"g{j - n}") for j in idxs]
    if const:
        parts.append("1")
    return "0" if not parts else " ^ ".join(parts)


def _fmt_gate(gd, n):
    return f"({_fmt_side(gd['left'], gd['l_const'], n)}) & ({_fmt_side(gd['right'], gd['r_const'], n)})"


def _fmt_out(od, n, k):
    return _fmt_side(od["coeffs"], od["const"], n)


def _log_result(rec):
    tag = rec.get("tag", "?")
    st = rec.get("status", "?")
    el = rec.get("time", 0.0)
    extra = ""
    if rec.get("nvars"):
        extra = f" | {rec['nvars']} vars / {rec['nclauses']} clauses"
    log(f"  [{tag:22s}] -> {st:7s} ({el:6.2f}s){extra}")
    if st in ("SAT", "BAD"):
        n = rec["n"]
        for t, gd in enumerate(rec.get("gates") or []):
            log(f"      g{t} = {_fmt_gate(gd, n)}")
        for b, od in enumerate(rec.get("outputs") or []):
            log(f"      y{b} = {_fmt_out(od, n, rec['k'])}")
        log(f"      verified={rec.get('verified')} {rec.get('verify_detail', '')}")


def run_pool(jobs, max_workers=4):
    pending = list(jobs)
    active = []
    results = []
    while pending or active:
        while pending and len(active) < max_workers:
            job = pending.pop(0)
            q = mp.Queue()
            p = mp.Process(
                target=_solve_worker,
                args=(q, job["tag"], job["X"], job["Y"], job["n"], job["m"],
                      job["k"], job["timeout"], job["fix_first_gate"], job["pivot"]),
                daemon=False,
            )
            p.start()
            log(f"launch [{job['idx']}] {job['tag']:22s} n={job['n']} m={job['m']} "
                f"k={job['k']} rows={len(job['X'])} budget={job['timeout']:.0f}s "
                f"fix={job['fix_first_gate']}")
            active.append({"job": job, "p": p, "q": q, "t0": time.time()})
        now = time.time()
        still = []
        for a in active:
            job, p, q = a["job"], a["p"], a["q"]
            if not p.is_alive():
                p.join()
                try:
                    rec = q.get(timeout=20)
                except Empty:
                    rec = {
                        "tag": job["tag"], "n": job["n"], "m": job["m"], "k": job["k"],
                        "rows": len(job["X"]), "status": "ERROR",
                        "error": "worker exited without posting a result",
                        "time": time.time() - a["t0"],
                    }
                rec["idx"] = job["idx"]
                rec["note"] = job.get("note", "")
                rec["elapsed_wall"] = round(time.time() - a["t0"], 2)
                results.append(rec)
                _log_result(rec)
            elif now - a["t0"] > job["timeout"]:
                p.terminate()
                p.join(3.0)
                if p.is_alive():
                    p.kill()
                    p.join()
                try:
                    rec = q.get_nowait()  # finished right at the deadline
                except Empty:
                    rec = {
                        "tag": job["tag"], "n": job["n"], "m": job["m"], "k": job["k"],
                        "rows": len(job["X"]), "status": "TIMEOUT",
                        "timeout_s": job["timeout"],
                        "fix_first_gate": list(job["fix_first_gate"]) if job["fix_first_gate"] is not None else None,
                        "pivot": job["pivot"], "verified": False,
                        "time": round(time.time() - a["t0"], 2),
                    }
                rec["idx"] = job["idx"]
                rec["note"] = job.get("note", "")
                rec["elapsed_wall"] = rec["time"]
                results.append(rec)
                _log_result(rec)
            else:
                still.append(a)
        active = still
        if active:
            time.sleep(0.25)
    results.sort(key=lambda r: r["idx"])
    return results


# ============================================================================
# Task list (exact, in order)
# ============================================================================
PIVOT = "strict-max"

TASKS = [
    {"idx": 1, "tag": "CTRL_s12_inv_k4", "data": "s12_inv", "k": 4, "timeout": 30.0,
     "fix_first_gate": None,
     "note": "positive control (n=6,m=4,k=4); MUST be SAT"},
    {"idx": 2, "tag": "S12_FWD_k4_fix0", "data": "s12_fwd", "k": 4, "timeout": 90.0,
     "fix_first_gate": (1, 2, 0, 0),
     "note": "gate0 pinned to w0 & w1 = x16 & x17"},
    {"idx": 3, "tag": "S12_FWD_k4_gen", "data": "s12_fwd", "k": 4, "timeout": 180.0,
     "fix_first_gate": None,
     "note": "general 4-gate search"},
    {"idx": 4, "tag": "S23_INV_TAIL_k3", "data": "s23_inv_tail", "k": 3, "timeout": 180.0,
     "fix_first_gate": None,
     "note": "3 gates for (s1_19,s1_20) -> 6 total vs 7"},
    {"idx": 5, "tag": "S23_INV_TAIL_k2", "data": "s23_inv_tail", "k": 2, "timeout": 90.0,
     "fix_first_gate": None,
     "note": "2-gate lower bound probe"},
    {"idx": 6, "tag": "S123_INV_TAIL_k3", "data": "s123_inv_tail", "k": 3, "timeout": 180.0,
     "fix_first_gate": None,
     "note": "3 gates for (s1_19..s1_21) -> 6 total vs 9"},
    {"idx": 7, "tag": "S123_INV_TAIL_k4", "data": "s123_inv_tail", "k": 4, "timeout": 240.0,
     "fix_first_gate": None,
     "note": "4 gates for (s1_19..s1_21) -> 7 total vs 9"},
    {"idx": 8, "tag": "S23_FWD_TAIL_k4", "data": "s23_fwd_tail", "k": 4, "timeout": 240.0,
     "fix_first_gate": None,
     "note": "4 gates for the 3-bit forward tail -> 6 total vs 7"},
]


def main():
    log("=" * 78)
    log("uisqrt MC SAT synthesis -- exact, care-set constrained, 4 workers")
    for name, ds in DATA.items():
        log(f"  data {name:14s} n={ds['n']:2d} m={ds['m']} rows={len(ds['X']):3d}")
    log(f"  pivot symmetry break: {PIVOT} (gate 0 exempt when pinned)")

    jobs = []
    for spec in TASKS:
        ds = DATA[spec["data"]]
        jobs.append({
            "idx": spec["idx"],
            "tag": spec["tag"],
            "note": spec["note"],
            "X": list(ds["X"]),
            "Y": list(ds["Y"]),
            "n": ds["n"],
            "m": ds["m"],
            "k": spec["k"],
            "timeout": spec["timeout"],
            "fix_first_gate": spec["fix_first_gate"],
            "pivot": PIVOT,
        })

    log("-" * 78)
    results = run_pool(jobs, max_workers=4)

    totals = {"SAT": 0, "UNSAT": 0, "TIMEOUT": 0, "ERROR": 0, "BAD": 0}
    for r in results:
        totals[r["status"]] = totals.get(r["status"], 0) + 1

    log("=" * 78)
    log("SUMMARY")
    for r in results:
        extra = ""
        if r["status"] == "SAT":
            extra = f" k={r['k']} verified={r['verified']}"
        log(f"  [{r['idx']}] {r['tag']:22s} {r['status']:7s} {r.get('time', 0.0):7.2f}s{extra}")
    log(f"  SAT={totals['SAT']} UNSAT={totals['UNSAT']} TIMEOUT={totals['TIMEOUT']} "
        f"ERROR={totals['ERROR']} BAD={totals['BAD']}")
    ctrl = next((r for r in results if r["tag"] == "CTRL_s12_inv_k4"), None)
    if ctrl is not None:
        if ctrl["status"] == "SAT" and ctrl.get("verified"):
            log("  CONTROL OK: s12_inv k=4 SAT + 100% verified -> encoding is sound")
        else:
            log(f"  CONTROL FAILED ({ctrl['status']}) -> treat all other results with care!")
    for r in results:
        if r["status"] == "SAT" and not r.get("verified"):
            log(f"  WARNING: {r['tag']} SAT but verification failed: {r.get('verify_detail')}")

    blob = {
        "meta": {
            "script": "uisqrt_mc_sat.py",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "python": sys.version.split()[0],
            "workers": 4,
            "pivot": PIVOT,
            "model": "w_{n+t} = (L_t ^ sum L_tj w_j) & (R_t ^ sum R_tj w_j); "
                     "outputs affine over w_0..w_{n+k-1}",
            "verification": "pure-Python re-evaluation on 100% of care rows",
            "totals": totals,
            "wall_s": round(time.time() - T0, 1),
        },
        "results": results,
    }
    out_path = Path("uisqrt_mc_sat_results.json")
    out_path.write_text(json.dumps(blob, indent=2))
    log(f"wrote {out_path.resolve()} ({out_path.stat().st_size} bytes)")
    log(f"DONE in {time.time() - T0:.1f}s")


if __name__ == "__main__":
    main()
