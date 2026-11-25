"""Don't-care ANF-mass minimisation for the 525 loaded bit planes (pure GF(2)).

The verifier only ever simulates addresses a < 1219 = N+R*B, so the 829 remaining
points of the 11-bit cube are free.  The loader's cost model is ANF monomial mass
per Toffoli (20261124_loader_opt §5), so we greedily minimise that mass over the
free points: flipping v[a] toggles exactly the ANF coefficients m >= a, so the
weight change is 2^(11-|a|) - 2*w_a with w_a = #ones among {c[m] : m >= a}.
"""
import numpy as np
from pathlib import Path
import json, time

D = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_gpu_coopt/v17")
aw = np.asarray(np.load(D / "submission.npz", allow_pickle=False)["angle_words"], np.int64)
NA, NC = aw.shape
NB = 11
NQ = 1 << NB
sub = np.zeros((NQ, NB), bool)
for i in range(NB):
    sub[:, i] = (np.arange(NQ) >> i) & 1
superset_mask = np.array([[(m & a) == a for a in range(NQ)] for m in range(NQ)], bool)  # [m,a]
free = np.arange(NA, NQ)


def anf(v):
    c = v.copy()
    for i in range(NB):
        lo = np.arange(NQ)[(np.arange(NQ) >> i) & 1 == 0]
        hi = lo | (1 << i)
        c[hi] ^= c[lo]
    return c


def superset_sums(c):
    w = c.astype(np.int32)
    for i in range(NB):
        lo = np.arange(NQ)[(np.arange(NQ) >> i) & 1 == 0]
        hi = lo | (1 << i)
        w[lo] += w[hi]
    return w


def greedy_min(v, max_steps=400):
    c = anf(v)
    v = v.copy()
    n0 = int(c.sum())
    for _ in range(max_steps):
        w = superset_sums(c)
        size = np.array([1 << (NB - bin(a).count("1")) for a in free])
        delta = size - 2 * w[free]
        j = int(np.argmin(delta))
        if delta[j] >= 0:
            break
        a = int(free[j])
        c[superset_mask[:, a]] ^= True
        v[a] ^= True
    return v, int(c.sum()), n0


t0 = time.time()
mass0 = np.zeros((NC, 7), np.int64)
mass1 = np.zeros((NC, 7), np.int64)
for b in range(7):
    for col in range(NC):
        v = np.zeros(NQ, bool)
        v[:NA] = (aw[:, col] >> b) & 1
        c0 = anf(v)
        mass0[col, b] = c0.sum()
        _, m1, _ = greedy_min(v)
        mass1[col, b] = m1
print(f"greedy time {time.time()-t0:.1f}s")
print("zero-padded mass  per bit:", mass0.sum(axis=0).tolist(), "total", int(mass0.sum()))
print("greedy don't-care per bit:", mass1.sum(axis=0).tolist(), "total", int(mass1.sum()))
print(f"reduction {100*(1-mass1.sum()/mass0.sum()):.1f}%")
print("per-column reduction: min %.2f median %.2f max %.2f" % tuple(
    1 - mass1.sum(axis=1) / mass0.sum(axis=1)) if False else
      "per-column reduction min/med/max: %.3f %.3f %.3f" % (
      1 - (mass1.sum(axis=1) / mass0.sum(axis=1)).max(),
      float(np.median(1 - mass1.sum(axis=1) / mass0.sum(axis=1))),
      1 - (mass1.sum(axis=1) / mass0.sum(axis=1)).min()))
# implied loader T at the measured conversion rate 3357 / 538020
rate = 3357 / float(mass0.sum())
print(f"implied T/pass at shipped rate {rate:.6f}: {mass1.sum()*rate:.0f} (from 3357)")
json.dump({"mass0": int(mass0.sum()), "mass1": int(mass1.sum()),
           "per_bit0": mass0.sum(axis=0).tolist(), "per_bit1": mass1.sum(axis=0).tolist()},
          open("/tmp/ocproj/dontcare.json", "w"))
