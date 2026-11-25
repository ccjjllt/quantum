"""Exact GF(2) test: does deleting all word-bit-0 writes leave 'words with bit0 cleared'?

Symbolic lifter validated by 20261124_loader_opt (bad=0 on all 15 circuits).
Pure big-int algebra on 1219-bit masks: no chemistry, no simulator.
"""
import sys
sys.path.insert(0, "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261124_loader_opt/artifacts")
from lift2 import body_of, ADDR, ALL, NA
import kickmix as km
from pathlib import Path
import numpy as np

d = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_gpu_coopt/v17")
npz = np.load(d / "submission.npz", allow_pickle=False)
aw = np.asarray(npz["angle_words"], np.int64)
J, K = 5, 15


def planes(table, col):
    return [sum(1 << a for a in range(NA) if (int(table[a, col]) >> b) & 1) for b in range(7)]


def run_k(k, table, drop_bits=frozenset()):
    c = km.Circuit.from_file(d / f"angle_k_{k}.kmb")
    regs = {kk: [q.id for q in v] for kk, v in c.register_data.items()}
    words = [regs[f"word_{j}"] for j in range(J)]
    drop = {words[j][b] for j in range(J) for b in drop_bits}
    val = [0] * c.num_qubits
    for i in range(11):
        val[i] = ADDR[i]
    if k > 0:
        for j in range(J):
            pl = planes(table, (k - 1) * J + j)
            for b in range(7):
                if b in drop_bits:
                    continue
                val[words[j][b]] = pl[b]
    nd = 0
    for line in body_of(c):
        p = line.split(); op = p[0]
        if op == "CX":
            s_, t = int(p[1][1:]), int(p[2][1:])
            if t in drop:
                continue
            val[t] ^= val[s_]
        elif op == "CCX":
            a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            if t in drop:
                nd += 1
                continue
            val[t] ^= val[a] & val[b]
        elif op == "X":
            val[int(p[1][1:])] ^= ALL
        elif op == "HMR":
            val[int(p[1][1:])] = 0
        elif op in ("CZ", "Z"):
            pass
        else:
            raise ValueError(line)
    got = np.zeros((NA, J), np.int64)
    for a in range(NA):
        for j in range(J):
            got[a, j] = sum(1 << b for b in range(7) if (val[words[j][b]] >> a) & 1)
    return got, nd


bad0 = 0
for k in range(K):
    got, _ = run_k(k, aw)
    bad0 += int((got != aw[:, k * J:(k + 1) * J]).sum())
print("baseline mismatches (must be 0):", bad0, flush=True)

for label, drop_bits in (("bit0", frozenset({0})), ("bits01", frozenset({0, 1})), ("bits012", frozenset({0, 1, 2}))):
    tbl = aw.copy()
    for b in drop_bits:
        tbl &= ~(1 << b)
    total_bad = 0
    dropped = 0
    per_k = []
    for k in range(K):
        got, nd = run_k(k, tbl, drop_bits=drop_bits)
        b = int((got != tbl[:, k * J:(k + 1) * J]).sum())
        total_bad += b
        dropped += nd
        per_k.append(b)
    print(f"drop {label}: mismatched words={total_bad} per-k={per_k} dropped_ccx={dropped}", flush=True)

for b in range(7):
    print("bit", b, "one-fraction", round(float(((aw >> b) & 1).mean()), 4))
