"""Exact bottom-up budget for the two Wave-4 paths (pure arithmetic on measured numbers).

Inputs are the measured values from
  * `summary.json` of kernel qingyu1232/qcc-invsqrt-arch-stage1-20261125 (microbenchmarks + stage table)
  * `20261125_scratch36/main_stage2.py` (NORM/CPA reference blocks)
  * the official 1-pass control of the 39Q generator (C = 1617.3016).
Run: python3 budget.py
"""
import json
from pathlib import Path

BASE = 60927.56295465577          # 37Q public tape, score = Q*C
CONTROL_C = 1617.3016002430138    # 39Q generator, official 1-pass
MICRO = json.loads((Path(__file__).parent / "summary.json").read_text())["micro"]

MUL = MICRO["muls"]
TABLE = MICRO["lookup"]["8"]["tof"]          # real init_lookup, 8 address bits
NORM = 230                                    # stage-2 measured, forward+inverse
CPA = 52                                      # stage-2 measured, both directions

prod = sum(MUL[k]["products"]["tof"] for k in MUL)
carry = sum(MUL[k]["carries"] for k in MUL)
fwd = sum(MUL[k]["isub_forward"]["tof"] for k in MUL)
assert fwd == prod + carry

DISCIPLINES = {
    # compute + uncompute of the same multiply-accumulate block
    "A_full_mirror": 2 * fwd,                    # every AND paid in both directions
    "C_products_early": fwd + prod,              # products del_and'd, recomputed in the undo
    "B_all_kept_oneway": fwd,                    # one-way: every AND kept live to the undo
}
# measured qubits needed by the block that keeps every AND live (impossible at 40Q)
Q_B = max(MUL[k]["gidney_keep_products"]["q"] for k in MUL)

print(f"products {prod}  carries {carry}  forward {fwd}   (NORM {NORM}, CPA {CPA}, table {TABLE})")
print(f"all-kept block needs {Q_B} qubits -> Q_B is infeasible inside a 40Q layout\n")

ROT37 = 258.0       # 37 rotation slots, margin 0.25 (stage-2 convention)
ROT33 = 239.0       # 33 slots (the generator's phase window)
ROT28 = 201.0       # 28 slots, F=27, margin 0.069 (all-x fit); 193.7 at margin 0.25

rows = []
for name, mulcost in DISCIPLINES.items():
    arith = NORM + mulcost + CPA
    for rotname, rot in (("rot37", ROT37), ("rot33", ROT33), ("rot28", ROT28)):
        C = arith + TABLE + rot
        rows.append((name, rotname, arith, round(C, 1), {q: round(q * C) for q in (36, 38, 40, 42)}))
        print(f"{name:20s} {rotname}: arith {arith:5d} + table {TABLE} + rot {rot:5.1f} "
              f"= C {C:7.1f}  score@36 {36*C:8.0f} @38 {38*C:8.0f} @40 {40*C:8.0f} @42 {42*C:8.0f}")

print()
for q in (36, 37, 38, 40, 42):
    print(f"break-even C at Q={q}: {BASE/q:.1f}")
print(f"\nPath B best (impossible) C = NORM+{fwd}+CPA+{TABLE}+{ROT33} = "
      f"{NORM+fwd+CPA+TABLE+ROT33:.1f} -> score@40 {40*(NORM+fwd+CPA+TABLE+ROT33):.0f}")
print(f"that is {NORM+fwd+CPA+TABLE+ROT33 - BASE/40:.0f} C above the 40Q break-even "
      f"({(NORM+fwd+CPA+TABLE+ROT33)/(BASE/40)-1:+.0%})\n")

print("Path A: 39Q control", CONTROL_C, "->", round(39 * CONTROL_C, 2))
for q in (38, 37, 36):
    print(f"  at Q={q}: need C < {BASE/q:.1f}; control slack {BASE/q - CONTROL_C:+.1f}")
print("  measured cap price (20261125_src_refactor): +214.9 (39->38), +162.9 (38->37), width unchanged")
