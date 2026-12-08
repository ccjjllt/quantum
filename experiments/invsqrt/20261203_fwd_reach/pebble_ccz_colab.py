#!/usr/bin/env python3
"""Exact Quantum Measurement Pebbling DP WITH ancilla-free CCZ phase leaf for n=7..13, k=2,3,4 on Colab inv_dp!"""
from itertools import combinations
import time

def solve_qpebble_ccz(n, k, allow_ccz_leaf=True):
    t0 = time.time()
    peb_list = []
    for r in range(k + 1):
        for comb in combinations(range(n), r):
            peb_list.append(sum(1 << i for i in comb))
    mask_n = (1 << n) - 1
    def clean_pend(peb, pend):
        return pend & ~((peb << 1) & mask_n)

    # Note: for n=10..12, instead of enumerating all 2^(n-1) pending masks,
    # only reachable pending masks occur! Wait: how many states for n=10, k=3?
    # C(10,<=3) = 176 * 512 * 2 = 180k (still < 2s if vectorized or sparse Bellman-Ford / backward DP!).
    # Wait: even better, solve rch=1 FIRST (monotone in |pend|? No, you compute pebbles to clear pend!),
    # actually BFS from GOAL or sparse value iteration on reachable states from (0,0,0)!
    # Notice: in any optimal policy, you NEVER create more than (k+2) pending bits, actually let us do exact value iteration for n<=11!
    INF = 1e9
    V = {}
    states = []
    for peb in peb_list:
        for pend_hi in range(1 << max(0, n - 1)):
            pend = pend_hi << 1
            if clean_pend(peb, pend) != pend: continue
            states.append((peb, pend))
    # First solve rch = 1 (goal = (0, 0)), then rch = 0!
    V1 = {st: (0.0 if st == (0, 0) else INF) for st in states}
    for it in range(80):
        ch = 0.0
        for st in states:
            peb, pend = st
            if peb == 0 and pend == 0: continue
            best = V1[st]
            pc = peb.bit_count()
            if pc < k:
                for i in range(n):
                    if not (peb & (1 << i)) and (i == 0 or (peb & (1 << (i - 1)))):
                        np = peb | (1 << i)
                        v = 1.0 + V1[(np, clean_pend(np, pend))]
                        if v < best - 1e-12: best = v; ch = max(ch, V1[st] - v)
            if allow_ccz_leaf and pend:
                for i in range(1, n):
                    if pend & (1 << i):
                        if i == 1 or (peb & (1 << (i - 2))):
                            v = 1.0 + V1[(peb, pend ^ (1 << i))]
                            if v < best - 1e-12: best = v; ch = max(ch, V1[st] - v)
            for i in range(n):
                if peb & (1 << i):
                    np = peb ^ (1 << i)
                    if i == 0 or (peb & (1 << (i - 1))):
                        v = V1[(np, pend)]
                    else:
                        v = 0.5 * (V1[(np, pend)] + V1[(np, pend | (1 << i))])
                    if v < best - 1e-12: best = v; ch = max(ch, V1[st] - v)
            V1[st] = best
        if ch < 1e-12: break

    V0 = {st: INF for st in states}
    for st in states:
        if st[0] & (1 << (n - 1)):
            V0[st] = 1.0 + V1[st]
    for it in range(80):
        ch = 0.0
        for st in states:
            peb, pend = st
            best = V0[st]
            pc = peb.bit_count()
            if pc < k:
                for i in range(n):
                    if not (peb & (1 << i)) and (i == 0 or (peb & (1 << (i - 1)))):
                        np = peb | (1 << i)
                        v = 1.0 + V0[(np, clean_pend(np, pend))]
                        if v < best - 1e-12: best = v; ch = max(ch, V0[st] - v)
            if allow_ccz_leaf and pend:
                for i in range(1, n):
                    if pend & (1 << i):
                        if i == 1 or (peb & (1 << (i - 2))):
                            v = 1.0 + V0[(peb, pend ^ (1 << i))]
                            if v < best - 1e-12: best = v; ch = max(ch, V0[st] - v)
            for i in range(n):
                if peb & (1 << i):
                    np = peb ^ (1 << i)
                    if i == 0 or (peb & (1 << (i - 1))):
                        v = V0[(np, pend)]
                    else:
                        v = 0.5 * (V0[(np, pend)] + V0[(np, pend | (1 << i))])
                    if v < best - 1e-12: best = v; ch = max(ch, V0[st] - v)
            V0[st] = best
        if ch < 1e-12: break
    return V0[(0, 0)] - (n + 1), time.time() - t0

for k in (2, 3, 4):
    print(f"\n=== k = {k} ancillas (n up to 11!) ===", flush=True)
    for n in range(max(k, 7), 12):
        old, t1 = solve_qpebble_ccz(n, k, False)
        new, t2 = solve_qpebble_ccz(n, k, True)
        print(f"  n={n:2d} ({n+1:2d}-bit): old={old:8.4f} TE | NEW_CCZ_LEAF={new:8.4f} TE | DELTA = {new - old:+.4f} TE ({t1+t2:.1f}s)", flush=True)
