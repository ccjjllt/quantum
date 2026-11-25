"""Local GF(2) analysis of the same-shot state pair (1024 shots).

Tests whether each 900Q work bit is an affine function of the 890Q state
(840 syndrome + 50 work), and whether the syndrome registers match.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ART = HERE / "artifacts"


def unpack(path):
    z = np.load(path)
    vals = np.unpackbits(z["vals"], axis=1)
    return vals, list(map(int, z["syn"])), list(map(int, z["mbuc"])) if "mbuc" in z else []


def solve_gf2(rows, nvars):
    """rows: list of ints, bit j = coefficient of x_j, bit nvars = rhs.
    Returns (solution_bits or None)."""
    piv = {}
    for r in rows:
        coeff = r & ((1 << nvars) - 1)
        rhs = (r >> nvars) & 1
        while coeff:
            i = coeff.bit_length() - 1
            if i in piv:
                pr = piv[i]
                coeff ^= pr & ((1 << nvars) - 1)
                rhs ^= (pr >> nvars) & 1
            else:
                piv[i] = coeff | (rhs << nvars)
                break
        if coeff == 0 and rhs == 1:
            return None
    # back-substitute
    x = 0
    for i in sorted(piv, reverse=True):
        r = piv[i]
        coeff = r & ((1 << nvars) - 1)
        rhs = (r >> nvars) & 1
        # bits above i are already resolved in x
        val = rhs ^ (bin(coeff & x).count("1") & 1)
        if val:
            x |= 1 << i
    return x


def main():
    v900, syn900, _ = unpack(ART / "sigs900.npz")
    v890, syn890, _ = unpack(ART / "sigs890.npz")
    shots = v900.shape[1]
    work900 = sorted(set(range(900)) - set(syn900))
    work890 = list(range(840, 890))
    # syndrome comparison
    mism = 0
    for a, b in zip(syn900, syn890):
        mism += int(np.count_nonzero(v900[a] != v890[b]))
    # source matrix: 1 + 840 S + 50 work
    src_ids = list(syn890) + work890
    nvars = 1 + len(src_ids)
    # equation rows: for each shot i, coefficients of source bits plus rhs target bit
    src = np.zeros((shots, len(src_ids)), dtype=np.uint8)
    for j, q in enumerate(src_ids):
        src[:, j] = v890[q]
    results = {}
    for w in work900:
        y = v900[w]
        rows = []
        for i in range(shots):
            coeff = 0
            for j in range(len(src_ids)):
                if src[i, j]:
                    coeff |= 1 << (j + 1)
            if y[i]:
                coeff |= 1 << nvars
            rows.append(coeff)
        sol = solve_gf2(rows, nvars)
        results[str(w)] = None if sol is None else {
            "weight": bin(sol).count("1"),
            "const": bool(sol & 1),
            "sources": bin(sol >> 1).count("1"),
        }
    # work-only map: 1 + 50 work bits
    nvars2 = 1 + len(work890)
    src2 = np.zeros((shots, len(work890)), dtype=np.uint8)
    for j, q in enumerate(work890):
        src2[:, j] = v890[q]
    results_work = {}
    for w in work900:
        y = v900[w]
        rows = []
        for i in range(shots):
            coeff = 0
            for j in range(len(work890)):
                if src2[i, j]:
                    coeff |= 1 << (j + 1)
            if y[i]:
                coeff |= 1 << nvars2
            rows.append(coeff)
        sol = solve_gf2(rows, nvars2)
        results_work[str(w)] = None if sol is None else {
            "weight": bin(sol).count("1"), "const": bool(sol & 1),
            "sources": bin(sol >> 1).count("1"),
        }
    out = {"shots": shots, "syndrome_bit_mismatches": mism,
           "work900": work900, "work890": work890,
           "solvable_all890": {k: v for k, v in results.items() if v is not None},
           "unsolvable_all890": [k for k, v in results.items() if v is None],
           "solvable_work50": {k: v for k, v in results_work.items() if v is not None},
           "unsolvable_work50": [k for k, v in results_work.items() if v is None]}
    (ART / "pair_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: (len(v) if isinstance(v, dict) else v) for k, v in out.items()}, indent=1))
    print("unsolvable_all890", out["unsolvable_all890"])
    print("unsolvable_work50", out["unsolvable_work50"])


if __name__ == "__main__":
    main()
