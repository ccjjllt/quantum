"""ANF monomial mass per (slot,bit) of the loaded word table (pure GF(2), no chemistry)."""
import numpy as np
from pathlib import Path

D = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_gpu_coopt/v17")
aw = np.asarray(np.load(D / "submission.npz", allow_pickle=False)["angle_words"], np.int64)
NA, NC = aw.shape           # 1219, 75
NQ = 2048
J = 5

bits = np.zeros((NQ, NC), np.uint8)
for a in range(NA):
    bits[a] = (aw[a][None, :] >> np.arange(7)[:, None]).T.reshape(-1)[:NC] * 0  # placeholder
# proper: per bit plane separately
mass = np.zeros((NC, 7), np.int64)
for b in range(7):
    F = np.zeros((NQ, NC), np.uint8)
    F[:NA] = ((aw >> b) & 1).astype(np.uint8)
    # Mobius transform over the 11 address bits
    H = F.copy()
    for i in range(11):
        idx = np.arange(NQ)
        hi = (idx >> i) & 1
        H[hi == 1] ^= H[hi == 0]
    mass[:, b] = H.sum(axis=0)

print("total monomial instances (zero-padded):", int(mass.sum()))
print("per-bit mass:", mass.sum(axis=0).tolist())
print("per-slot mass:")
for j in range(J):
    cols = [j + J * k for k in range(15)]
    print(f" slot {j}:", mass[cols].sum(axis=0).tolist(), "sum", int(mass[cols].sum()))
print("\ncumulative mass fraction of low bit planes:")
tot = mass.sum()
run = 0
for b in range(6):
    run += int(mass[:, b].sum())
    print(f" bits 0..{b}: {run} ({100*run/tot:.2f}% of mass) -> predicted T = {(tot-run)/ (tot/3357):.0f}")
print("\nper-column mass (sum over bits) sorted desc, top 12:")
cm = mass.sum(axis=1)
order = np.argsort(-cm)
for i in order[:12]:
    print(f" col {i:2d} (slot {i%5}, batch {i//5}): mass {cm[i]:6d} per-bit {mass[i].tolist()}")
print("mass stats: min", cm.min(), "median", int(np.median(cm)), "max", cm.max())
