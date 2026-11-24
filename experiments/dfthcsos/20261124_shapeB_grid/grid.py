"""shapeB local grid: official heuristic_costs + projected ANGLES cost.

Cheap arithmetic only (no simulation).  Projection model:
  T_total   = heuristic_toffoli + 2 * 3357 * rows/1219     (linear ANGLES model)
  Q_total   = heur_persistent + angles_persistent + max(heur_temporary, 82)
  angles_persistent = 35 for an 11-bit selection table (rows > 1024), 34 for 10 bits.
Baseline reproduces 6500 heurT, 405 Q, 13214 T, cost 251,089,554.74 exactly.
"""
import json
import sys
import importlib.util
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum")
spec = importlib.util.spec_from_file_location(
    "cp", ROOT / "data/competition/verifiers/dfthcsos/scoreinfra/costs_prepare.py")
_m = importlib.util.module_from_spec(spec)
sys.modules["cp"] = _m
spec.loader.exec_module(_m)
KEEP_BITS = 10

N = 76
BASE_ROWS = 1219
BASE_PER_PASS = 3357.0
BASE_LAM = 46.917981628218214
BASE = 251089554.74
ANG_TEMP = 82


def hc(R, B, C, brot):
    x = _m.SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=KEEP_BITS, beta=brot)
    o = x.outer_state_prep_qubit_cost()
    i = x.inner_state_prep_qubit_cost()
    return dict(outer=x.outer_state_prep(), inner=x.inner_state_prep(),
                giv=x.givens_rotations(),
                tof=x.outer_state_prep() + x.inner_state_prep() + x.givens_rotations(),
                pers=o["persistent"] + i["persistent"],
                temp=max(o["temporary"], i["temporary"]))


def project(R, B, C, brot=7, lam=BASE_LAM, angles_per_pass=None):
    h = hc(R, B, C, brot)
    rows = N + R * B
    per_pass = BASE_PER_PASS * rows / BASE_ROWS if angles_per_pass is None else angles_per_pass
    tA = 2.0 * per_pass
    a_pers = 35 if rows > 1024 else 34
    q = h["pers"] + a_pers + max(h["temp"], ANG_TEMP)
    t = h["tof"] + tA
    return dict(R=R, B=B, C=C, brot=brot, rows=rows, RC=R * C,
                heurT=h["tof"], heurQ=h["pers"] + h["temp"],
                anglesT=round(tA, 1), loader_per_pass=round(per_pass, 1),
                Q=q, T=round(t, 1), cost=lam * t * q, ratio=(lam * t * q) / BASE)


if __name__ == "__main__":
    print("baseline:", project(9, 127, 46))
    pts = []
    for R, Bs in ((9, (95, 99, 103, 105, 106, 107, 111, 113, 118, 121, 127)),
                  (8, (95, 103, 107, 111, 118, 124, 127))):
        for B in Bs:
            for C in (42, 44, 45, 46, 47, 48, 49, 52):
                pts.append((R, B, C))
    rows = [project(*p) for p in pts]
    rows.sort(key=lambda r: r["cost"])
    print(f"{'R':>2} {'B':>4} {'C':>3} {'rows':>5} {'RC':>4} {'heurT':>6} {'aT':>7} {'T':>8} "
          f"{'Q':>4} {'cost':>15} {'vsbase':>8}")
    for r in rows:
        print(f"{r['R']:>2} {r['B']:>4} {r['C']:>3} {r['rows']:>5} {r['RC']:>4} {r['heurT']:>6} "
              f"{r['anglesT']:>7.1f} {r['T']:>8.1f} {r['Q']:>4} {r['cost']:>15,.0f} "
              f"{r['ratio']:>8.4f}")
    Path("grid.json").write_text(json.dumps(rows, indent=1))
