"""Turn 5 — exact shape cost table (official SpinFreeData_V1) + SVD-merge warm-start prototype.

All arithmetic only: no simulator, no chemistry tensor.  The e2 damage of a B-reduction is
measured by ||A_new^T A_new - A_ref^T A_ref||_F in the 2926-dim packed-pair space (a lower
bound on |de2|; the exact e2 needs the FCIDUMP and is measured on Kaggle).
"""
import math
import sys
import numpy as np

VER = "/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/verifiers"
sys.path.insert(0, VER)
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402

N = 76
V21 = dict(lam=46.91430370584927, T=13114, Q=405, cost=249169842.41, tpass=3307)
SHAPES = [
    ("v21 baseline", 9, 127, 46, 7),
    ("brot6", 9, 127, 46, 6),
    ("B112", 9, 112, 46, 7),
    ("B105", 9, 105, 46, 7),
    ("B96", 9, 96, 46, 7),
    ("R8 B127", 8, 127, 46, 7),
    ("R10 B94", 10, 94, 46, 7),
    ("C42", 9, 127, 42, 7),
]


def heur(R, B, C, brot):
    sf = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    T = int(sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations())
    op, ip = sf.outer_state_prep_qubit_cost(), sf.inner_state_prep_qubit_cost()
    Qp = op["persistent"] + ip["persistent"] + 5 * brot
    Qt = max(op["temporary"], ip["temporary"])
    parts = dict(outer=int(sf.outer_state_prep()), inner=int(sf.inner_state_prep()),
                 givens=int(sf.givens_rotations()), Q=int(Qp + Qt),
                 qpers=int(Qp), qtemp=int(Qt))
    return T, parts


def loader_T(rows, brot, f_products, banks_ref=77, prod_ref=1780, cache_ref=1526):
    """Loader T/pass model anchored on v21: products scale with the ANF mass (2^(sel-1) per
    column, i.e. f_products) and caches with the bank count ceil(rows/16)."""
    banks = math.ceil(rows / 16)
    cols = 15 * 5 * brot / (15 * 5 * 7)          # column count factor vs brot=7
    return int(round(prod_ref * f_products * cols + cache_ref * banks / banks_ref))


print(f"{'shape':12s} {'rows':>5s} {'sel':>3s} {'hT':>5s} {'Q':>4s} {'hT*Q':>9s} "
      f"{'Tload_lo':>8s} {'Tload_hi':>8s} {'Ttot_lo':>7s} {'Ttot_hi':>7s} "
      f"{'lam_be':>8s} {'cost@v21_lam':>13s}")
rows_out = {}
for name, R, B, C, brot in SHAPES:
    rows = N + R * B
    sel = math.ceil(math.log2(rows))
    hT, parts = heur(R, B, C, brot)
    f_lo = 2.0 ** (sel - 11) if sel <= 11 else 1.0        # ANF mass halves per sel bit
    f_hi = 1.0 if sel >= 11 else 0.75                     # pessimistic: mass only -25%
    Tl_lo = loader_T(rows, brot, f_lo)
    Tl_hi = loader_T(rows, brot, f_hi)
    Tt_lo = hT + 2 * Tl_lo
    Tt_hi = hT + 2 * Tl_hi
    lam_be = V21["cost"] / (Tt_lo * parts["Q"])           # lam that exactly ties v21 (low T)
    cost_v21lam = V21["lam"] * Tt_lo * parts["Q"]
    rows_out[name] = dict(rows=rows, sel=sel, hT=hT, Q=parts["Q"], parts=parts,
                          Tl_lo=Tl_lo, Tl_hi=Tl_hi, Tt_lo=Tt_lo, Tt_hi=Tt_hi,
                          lam_break_even=lam_be, cost_at_v21_lam=cost_v21lam)
    print(f"{name:12s} {rows:5d} {sel:3d} {hT:5d} {parts['Q']:4d} {hT*parts['Q']:9d} "
          f"{Tl_lo:8d} {Tl_hi:8d} {Tt_lo:7d} {Tt_hi:7d} {lam_be:8.3f} {cost_v21lam:13.0f}")

print("\ncomponent breakdown (outer/inner/givens) and Q parts:")
for name, R, B, C, brot in SHAPES:
    p = rows_out[name]["parts"]
    print(f"  {name:12s} outer {p['outer']:5d} inner {p['inner']:5d} givens {p['givens']:5d} "
          f"| Q {p['Q']} = qpers {p['qpers']} + qtemp {p['qtemp']}")
