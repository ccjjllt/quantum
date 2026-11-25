"""Check whether word bits (esp. bit 0) are used as controls, and by what."""
import sys, json
sys.path.insert(0, "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261124_loader_opt/artifacts")
from lift2 import body_of
import kickmix as km
from pathlib import Path
from collections import Counter

d = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_gpu_coopt/v17")
agg = {}
for k in range(15):
    c = km.Circuit.from_file(d / f"angle_k_{k}.kmb")
    regs = {kk: [q.id for q in v] for kk, v in c.register_data.items()}
    words = [regs[f"word_{j}"] for j in range(5)]
    qmap = {(j, b): words[j][b] for j in range(5) for b in range(7)}
    inv = {q: jb for jb, q in qmap.items()}
    ctrl = Counter()
    for line in body_of(c):
        p = line.split(); op = p[0]
        if op == "CX":
            s_, t = int(p[1][1:]), int(p[2][1:])
            if s_ in inv: ctrl[inv[s_]] += 1
        elif op == "CCX":
            a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            for q in (a, b):
                if q in inv: ctrl[inv[q]] += 1
    agg[k] = {f"{j}_{b}": ctrl[(j, b)] for j in range(5) for b in range(7)}
    print(f"k={k:2d} wordbit-as-control per bit:", [ctrl[(j, b)] for j in range(5) for b in range(7)], flush=True)

print("\nTOTAL controls on word bits (over 15):")
for j in range(5):
    print(f"slot {j}:", [sum(agg[k][f"{j}_{b}"] for k in range(15)) for b in range(7)])
