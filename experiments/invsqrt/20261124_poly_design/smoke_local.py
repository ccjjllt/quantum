"""Local smoke test of the poly-design model on a TINY input slice (no heavy compute).

Runs 2,048 x-values (plus the 8 endpoints) through the same functions main.py uses, for
three configurations, and prints the model's worst ratio so the kernel run cannot fail
on a plumbing bug.  This is NOT a result: the real screen is the Kaggle kernel.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import main as M


def slice_data():
    xs = np.unique(np.concatenate([np.arange(1, 1025),
                                   np.arange(M.MAX_X - 1023, M.MAX_X + 1)]))
    q, xn, a = M.decompose(xs)
    f = 1.0 / np.sqrt(xn.astype(np.float64) / 2.0**20)
    data = dict(xs=xs, xn=xn, a=a, f={}, idx={}, t={}, tpow={})
    for wh in (4, 5, 6, 7):
        for nt in (11, 12, 13, 14, 15, 16):
            if wh + nt > 22:
                continue
            i, t = M.address_bits(xn, a, wh, nt)
            data["idx"][(wh, nt)] = i
            data["t"][(wh, nt)] = t
            data["f"][(wh, nt)] = f
            for k in (2, 3):
                data["tpow"][(wh, nt, k)] = t ** k
    return xs, data


def main():
    xs, data = slice_data()
    print(f"slice: {len(xs)} inputs, x in [{xs.min()}, {xs.max()}]")
    for (wh, deg, nt, F) in ((4, 2, 13, 26), (6, 2, 14, 26), (7, 2, 14, 26), (6, 3, 14, 26)):
        segs = [M.fit_segment(wh, deg, i)[0] for i in range(1 << wh)]
        T = max(M.fit_segment(wh, deg, i)[1] for i in range(1 << wh))
        tabs, w = M.quantize(wh, deg, F, segs)
        r = M.eval_poly(wh, nt, deg, F, data, tabs, w)
        ta = (deg + 1) * (1 << (wh + 1))
        print(f"poly{deg} wh{wh} nt{nt} F{F}: fit T {T:.3e} (2^{np.log2(T):.1f}) "
              f"worst ratio {r['worst_ratio']:.3f} (half-lsb {r['worst_ratio_half_lsb']:.3f}) "
              f"viol {r['n_viol']} mult ANDs {r['ands_mult']} table ANDs {ta} "
              f"coef bits {w}")
    # linear seed + NR
    for (wh, nt, F0) in ((5, 14, 13), (6, 14, 13)):
        segs = [M.fit_segment(wh, 1, i)[0] for i in range(1 << wh)]
        tabs, w = M.quantize(wh, 1, F0, segs)
        r = M.eval_nr(wh, nt, F0, 26, data, tabs, w)
        print(f"lin+NR wh{wh} nt{nt} F0{F0}: worst ratio {r['worst_ratio']:.3f} "
              f"viol {r['n_viol']} mult ANDs {r['ands_mult']} rows {[x['ands'] for x in r['rows']]}")
    print("SMOKE OK")


if __name__ == "__main__":
    main()
