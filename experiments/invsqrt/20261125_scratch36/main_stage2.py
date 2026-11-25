"""invsqrt 20261125_scratch36 stage 2 -- MEASURED stage costs of the clean-slate core.

Stage 1 (`.../20261125_scratch36/main.py`) priced the architecture analytically; the
dominant uncertainty was the truncated multiply-add (702 mean Toffoli-equivalent, 55 %
of the arithmetic).  This kernel removes it: it builds the real blocks with kickmix and
counts them, using the competition's own `nr_reference_circuit` helpers
(`_add_row`, `_normalize`) - no ThemBones code.

Measured blocks:
  NORM   in-place unary-flag normalisation on the 22 x wires, forward and inverse
         (the price of landing the leading 1 on x_21);
  MUL1   c1 * t   : 14 rows of `init_and(t_i, c1 bits) -> scratch` + one truncated
                    isub, for the F=26 word (c1 = 20 bits, weights 2^-7..2^-26);
  MUL2a  c2 * t   : c2 = 14 bits (2^-13..2^-26);
  MUL2b  (c2 t) * t : 14 rows against the intermediate;
  CPA    one 27-bit carry-propagate add, one and both directions.

The QROM table is reported as a formula, not built: unary iteration costs ~1 AND per
row (255 for 8 address bits) but needs the unary mask wires, while the tree/multi-
controlled form (no wide mask, what a 40-wire design must use) costs
sum_r (popcount(row_r) - 1) ~ 765 for 8 bits.  Both are given.

No candidate: microbenchmarks, not a submission.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from pathlib import Path

T0 = time.time()
input_root = Path("/kaggle/input")
OUT = Path("/kaggle/working")
OUT.mkdir(parents=True, exist_ok=True)
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
sys.path.insert(0, str(verifiers_dir.parent / "kickmix"))
sys.path.insert(1, str(verifiers_dir))
import kickmix as km                                       # noqa: E402
import invsqrt.nr_reference_circuit as NR                    # noqa: E402

with (next(p for p in input_root.rglob("submission.zip")
           if "qcc-v4-portfolio" in p.as_posix())).open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == \
        "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"


def log(m):
    print(f"[{time.time()-T0:6.1f}s] {m}", flush=True)


def count(b):
    c = b.finish_circuit()
    st = c.operation_statistics()
    return dict(toffoli=int(st.num_toffoli_like), qubits=int(c.num_qubits), ops=len(c))


def rot_cost(n_rot, margin_frac, tol_min=2.0**-24 / 1770.0):
    eps = math.pi * margin_frac * tol_min / n_rot
    t_each = 0.56 * math.log2(1 / eps) + 5.3
    return dict(n_rot=n_rot, eps=eps, t_per_rot=round(t_each, 3),
                rot_eq=round(n_rot * t_each / 4, 2))


def measure_norm():
    b = km.CircuitBuilder()
    x = b.create_quantum_register(22, name="x")
    flags = b.alloc_qubits(10)
    NR._normalize(b, False, x, flags)
    fwd = count(b)
    b2 = km.CircuitBuilder()
    x2 = b2.create_quantum_register(22, name="x")
    fl2 = b2.alloc_qubits(10)
    NR._normalize(b2, False, x2, fl2)
    NR._normalize(b2, True, x2, fl2)
    both = count(b2)
    log(f"NORM forward {fwd} | forward+inverse {both}")
    return dict(forward=fwd, both=both)


def measure_mul(F, weights, nt, label):
    """sum_i t_i * (c << i) into an accumulator whose bit 0 is 2^-F (truncated)."""
    W = F + 2
    b = km.CircuitBuilder()
    t = b.alloc_qubits(nt)
    cw = b.alloc_qubits(len(weights))
    acc = b.alloc_qubits(W)
    scr = b.alloc_qubits(W)
    for i in range(nt):
        terms = []
        for idx, j in enumerate(weights):
            k = F - i - j
            if k >= 0:
                terms.append((cw[idx], k))
        if terms:
            NR._add_row(b, False, t[i], terms, acc, scr, subtract=True)
    st = count(b)
    log(f"{label}: F{F} c-bits {len(weights)} nt{nt} -> {st}")
    return st


def measure_cpa(W):
    b = km.CircuitBuilder()
    a = b.alloc_qubits(W)
    t = b.alloc_qubits(W)
    b.isub(a, target=t)
    one = count(b)
    b2 = km.CircuitBuilder()
    a2 = b2.alloc_qubits(W)
    t2 = b2.alloc_qubits(W)
    b2.isub(a2, target=t2)
    b2.iadd(a2, target=t2)
    both = count(b2)
    log(f"CPA W{W}: one direction {one} | both {both}")
    return dict(one=one, both=both)


def qrom_cost(addr_bits):
    n = 1 << addr_bits
    unary = n - 1                                   # one CCX per row, wide mask
    tree = sum(max(0, bin(r).count("1") - 1) for r in range(n))
    return dict(unary_ands=unary, tree_ands=tree, rows=n)


STAGE1 = {   # from the stage-1 kernel log (full domain, all 3,133,452 x)
    "wh6_deg2_F26": dict(ratio=0.897, ands_mult=702, qrom=256),
    "wh6_deg2_F28": dict(ratio=0.651, ands_mult=828, qrom=256),
    "wh7_deg2_F26": dict(ratio=0.838, ands_mult=596, qrom=512),
    "wh7_deg2_F28": dict(ratio=0.227, ands_mult=710, qrom=512),
    "wh5_deg3_F26": dict(ratio=1.107, ands_mult=998, qrom=128),
}


def main():
    S = {"stage1": STAGE1}
    S["norm"] = measure_norm()
    S["mul1"] = measure_mul(26, [7 + k for k in range(20)], 14, "MUL1 c1*t (20 bits)")
    S["mul2a"] = measure_mul(26, [13 + k for k in range(14)], 14, "MUL2a c2*t (14 bits)")
    S["mul2b"] = measure_mul(26, [13 + k for k in range(14)], 13, "MUL2b (c2 t)*t")
    S["cpa"] = measure_cpa(27)
    S["qrom"] = qrom_cost(8)
    log(f"QROM 8 addr bits: unary {S['qrom']['unary_ands']} ANDs (wide mask), "
        f"tree {S['qrom']['tree_ands']} ANDs (no mask)")

    rot26 = rot_cost(37, 0.25)      # F=26 ladder (37 slots), 0.750 of tolerance
    rot28 = rot_cost(39, 0.37)      # F=28 ladder (39 slots), 0.625 of tolerance
    S["rot"] = dict(F26=rot26, F28=rot28)

    for tag, rot, qfl, F in (("F26", rot26, 40, 26), ("F28", rot28, 42, 28)):
        base = (S["norm"]["both"]["toffoli"] + S["mul1"]["toffoli"]
                + S["mul2a"]["toffoli"] + S["mul2b"]["toffoli"]
                + S["cpa"]["both"]["toffoli"])
        out = {}
        for tname, tands in (("qrom_unary", S["qrom"]["unary_ands"]),
                             ("qrom_tree", S["qrom"]["tree_ands"]),
                             ("none", 0)):
            C = base + tands + rot["rot_eq"]
            out[tname] = dict(table=tands, arith=base + tands, C=round(C, 1),
                              score_at_floor=round(qfl * C, 1),
                              beats_floor=bool(qfl * C < 60927.56295465577),
                              frontier={q: round(q * C, 1)
                                        for q in (36, 37, 38, 39, 40, 42, 45, 50)},
                              q_max_beating=max([q for q in range(30, 61)
                                                 if q * C < 60927.56295465577] or [0]))
            log(f"== {tag}/{tname}: arith {base+tands} + rot {rot['rot_eq']} "
                f"= C {C:.1f} ; at Q{qfl} score {qfl*C:.0f} ; widest Q that still "
                f"beats 60,927: {out[tname]['q_max_beating']}")
        S[tag] = dict(q_floor=qfl, F=F, variants=out, stages=dict(
            norm=S["norm"]["both"]["toffoli"], mul1=S["mul1"]["toffoli"],
            mul2a=S["mul2a"]["toffoli"], mul2b=S["mul2b"]["toffoli"],
            cpa=S["cpa"]["both"]["toffoli"], rot=rot["rot_eq"]))
    S["wall_s"] = round(time.time() - T0, 1)
    (OUT / "summary.json").write_text(json.dumps(S, indent=1))
    log("ALL DONE")


if __name__ == "__main__":
    main()
