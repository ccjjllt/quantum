"""Local per-bit census of the v17 (.kmb) family + free-freedom analysis.

Reads the downloaded v17 circuits with kickmix (macOS native), reports CCX cost per
(word slot, bit) and per circuit, checks whether bit planes are constant, and
measures the within-block permutation/sign freedom (X-invariant).
Pure static parsing / GF(2) algebra; no simulation, no chemistry.
"""
import sys, json
sys.path.insert(0, "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261124_loader_opt/artifacts")
from lift2 import body_of, ADDR, ALL, NA
import kickmix as km
from pathlib import Path
from collections import Counter
import numpy as np

D = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_gpu_coopt/v17")
npz = np.load(D / "submission.npz", allow_pickle=False)
aw = np.asarray(npz["angle_words"], np.int64)
J, K = 5, 15
T = {}
per_bit = {}
tot = 0
for k in range(K):
    c = km.Circuit.from_file(D / f"angle_k_{k}.kmb")
    regs = {kk: [q.id for q in v] for kk, v in c.register_data.items()}
    words = [regs[f"word_{j}"] for j in range(J)]
    qmap = {(j, b): words[j][b] for j in range(J) for b in range(7)}
    inv = {q: jb for jb, q in qmap.items()}
    cnt = Counter(); ctrl0 = 0; nccx = 0
    for line in body_of(c):
        p = line.split(); op = p[0]
        if op == "CX":
            s_, t = int(p[1][1:]), int(p[2][1:])
            if t in inv: cnt["cxw", inv[t]] += 1
            if inv.get(s_) == (0, 0): ctrl0 += 1
        elif op == "CCX":
            a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:]); nccx += 1
            if t in inv: cnt["ccx", inv[t]] += 1
            if inv.get(a) == (0, 0) or inv.get(b) == (0, 0): ctrl0 += 1
    T[k] = nccx
    tot += nccx
    per_bit[k] = {(j, b): cnt["ccx", (j, b)] for j in range(J) for b in range(7)}
    print(f"k={k:2d} CCX={nccx:3d}", end="  ")
    print("slotCCX=", [[per_bit[k][(j, b)] for b in range(7)] for j in range(J)], flush=True)
print("TOTAL", tot, "per-pass", tot)

print("\nper-bit CCX, all 15:", [sum(per_bit[k][(j, b)] for k in range(K)) for j in range(J) for b in range(7)])
for j in range(J):
    print(f" slot {j}:", [sum(per_bit[k][(j, b)] for k in range(K)) for b in range(7)])
CA = (0, 1, 5, 7, 11)
print("class A (0,1,5,7,11) per bit:")
for j in range(J):
    print(f" slot {j}:", [sum(per_bit[k][(j, b)] for k in CA) for b in range(7)])
print("class B per bit:")
for j in range(J):
    print(f" slot {j}:", [sum(per_bit[k][(j, b)] for k in range(K) if k not in CA) for b in range(7)])

csum = [0] * 7
for j in range(J):
    for b in range(7):
        csum[b] += sum(per_bit[k][(j, b)] for k in range(K))
print("\ncumulative saving if low bits are made constant (per pass, then T_total):")
run = 0
for b in range(6):
    run += csum[b]
    print(f" bits 0..{b}: -{run} / pass  -> T_total {6500 + 2*(tot-run)}  ({100*(1-(6500+2*(tot-run))/(6500+2*tot)):.2f}%)")

# words census
print("\nwords: shape", aw.shape, "even frac", float((aw % 2 == 0).mean()))
print("per-column constant columns:", int(sum(1 for c in range(75) if len(set(aw[:, c].tolist())) == 1)))
print("per-column distinct counts (min/median/max):",
      int(np.min([len(set(aw[:, c].tolist())) for c in range(75)])),
      float(np.median([len(set(aw[:, c].tolist())) for c in range(75)])),
      int(np.max([len(set(aw[:, c].tolist())) for c in range(75)])))
json.dump({"T": T, "per_bit": {f"{k}": {f"{j}_{b}": v for (j, b), v in per_bit[k].items()} for k in range(K)}},
          open("/tmp/ocproj/v17_census.json", "w"), indent=0)
