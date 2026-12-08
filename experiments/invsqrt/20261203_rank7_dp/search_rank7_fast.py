#!/usr/bin/env python3
"""
Fast Exact Bellman DP for Rank-7 (2-CCX decoder, -4.0 CCX!) vs Rank-8 (3-CCX decoder, -3.0 CCX!).

Runs Rank-7 FIRST (dim=5, super fast!) with:
  - Fixed wire cuts vs ALL CX-rotated cuts (codim-1 hyperplanes)
  - Sparse-U exact payment cost (d=1, 2, 3)
  - Standard F[j] rebuilds (rec=0, 1, 2, 3) AND general quadratic x&y rebuilds!
  - Plus Rank-8 exact calibration (7.125) and Rank-8 with sparse-U & CX-cuts on dim<=5!
"""
import heapq
import time
from functools import lru_cache

N = 11
FULL = (1 << N) - 1
F = [FULL ^ ((1 << i) - 1) for i in range(N)]
F1 = F[1]

X8 = F[2] ^ F[10]
Y8 = F[3] ^ F[9]
Z8 = F[5] ^ F[7]
INIT_R8 = (X8, Y8, Z8, F[4], F[6], F[8])

A7 = F[2] ^ F[6] ^ F[10]
B7 = F[3] ^ F[6] ^ F[9]
C7 = F[5] ^ F[6] ^ F[7]
INIT_R7 = (A7, B7, C7, F[4], F[8])


def span(cols):
    v = [0]
    seen = {0}
    for x in cols:
        if x not in seen:
            nxt = [a ^ x for a in v]
            v.extend(nxt)
            seen.update(nxt)
    return v


def reduce_vec(v, basis):
    for x in basis:
        y = x ^ v
        if y < v:
            v = y
    return v


def rref(cols):
    v = []
    for c in cols:
        r = reduce_vec(c, v)
        if r:
            v = sorted([x if (x ^ r) > x else (x ^ r) for x in v] + [r], reverse=True)
    return tuple(v)


FIXED_BASE = rref([FULL, F1])


def canon_state(s):
    rem = []
    for x in s:
        r = reduce_vec(x, FIXED_BASE)
        if r:
            rem.append(r)
    return rref(rem)


@lru_cache(None)
def info(state, max_d=2):
    base = [FULL, F1, *state]
    S = tuple(span(base))
    free = rref([a & b for i, a in enumerate(base) for b in base[i:]])
    reps = tuple(sorted({reduce_vec(x, free) for x in range(FULL + 1)}))
    pay = {}
    for L in S:
        if not L:
            continue
        bits = [b for b in range(N) if (L >> b) & 1]
        if bits[0] == 0:
            continue
        for d in range(1, min(max_d, len(bits) - 1) + 1):
            cost = 2 * d - 1
            sub_bits = bits[:d]
            for mask in range(1, 1 << d):
                ev = 0
                for j in range(d):
                    if (mask >> j) & 1:
                        ev |= (1 << sub_bits[j])
                r = reduce_vec(ev, free)
                if r and (r not in pay or pay[r][0] > cost):
                    pay[r] = (cost, ev, L, tuple(sub_bits))
    return S, free, reps, pay


def run_dp(init_flags, name, max_rec=2, cx_cut_max_dim=5, allow_general_rec=False, max_d=2,
           keep_named_wires=False):
    """
    If keep_named_wires=True: state is sorted tuple of actual wire values (like tail_rank8_search.py).
    Else: state is canonical RREF quotient subspace, allowing CX cuts whenever len(state) <= cx_cut_max_dim!
    """
    t0 = time.time()
    init_state = tuple(sorted(init_flags)) if keep_named_wires else canon_state(init_flags)
    print(f"\n=== [{name}] dim={len(init_state)} rec={max_rec} cx_max_dim={cx_cut_max_dim} gen_rec={allow_general_rec} d={max_d} ===", flush=True)
    actions = {}

    @lru_cache(None)
    def solve(state, remaining):
        S, free, reps, pay = info(state, max_d)
        val = {a: (1e6 if (state or a) else 0.0) for a in reps}
        act = {a: ('done',) for a in reps}

        if state:
            k = len(state)
            if (not keep_named_wires) and k <= cx_cut_max_dim:
                seen_sub = set()
                for dual in range(1, 1 << k):
                    p = (dual & -dual).bit_length() - 1
                    v = state[p]
                    sub_vecs = [state[i] ^ (v if ((dual >> i) & 1) else 0) for i in range(k) if i != p]
                    sub = rref(sub_vecs)
                    if sub in seen_sub:
                        continue
                    seen_sub.add(sub)
                    cost = solve(sub, remaining)
                    for a in reps:
                        n = 0.5 * (cost[a] + cost[a ^ v])
                        if n < val[a] - 1e-12:
                            val[a] = n
                            act[a] = ('cut', v, sub)
            else:
                for i, v in enumerate(state):
                    sub = state[:i] + state[i+1:] if keep_named_wires else rref(state[:i] + state[i+1:])
                    cost = solve(sub, remaining)
                    for a in reps:
                        n = 0.5 * (cost[a] + cost[a ^ v])
                        if n < val[a] - 1e-12:
                            val[a] = n
                            act[a] = ('cut', v, sub)

        if remaining > 0 and len(state) < 9:
            S_set = set(S)
            prods = set()
            for i, x in enumerate(S):
                for y in S[i+1:]:
                    prods.add(x & y)
            seen_sup = set()
            if allow_general_rec:
                cand_ws = sorted(p for p in prods if p not in S_set)
            else:
                cand_ws = []
                for j in range(2, N):
                    fj = F[j]
                    if fj not in S_set and any((p ^ fj) in S_set for p in prods):
                        cand_ws.append(fj)
            for w in cand_ws:
                if keep_named_wires:
                    # Also try replacing interval pair if matching!
                    sup = tuple(sorted(state + (w,)))
                else:
                    sup = canon_state(state + (w,))
                if sup == state or sup in seen_sup:
                    continue
                seen_sup.add(sup)
                cost = solve(sup, remaining - 1)
                for a in reps:
                    n = cost[a] + 1.0
                    if n < val[a] - 1e-12:
                        val[a] = n
                        act[a] = ('rec', w, sup)

        pq = [(v, r) for r, v in val.items() if v < 1e5]
        heapq.heapify(pq)
        charges = list(pay.items())
        while pq:
            v, r = heapq.heappop(pq)
            if v > val[r] + 1e-12:
                continue
            for q, (w, ev, L, sbits) in charges:
                t = r ^ q
                if v + w < val[t] - 1e-12:
                    val[t] = v + w
                    act[t] = ('pay', ev, L, sbits, r)
                    heapq.heappush(pq, (v + w, t))

        out = [val[reduce_vec(x, free)] for x in range(FULL + 1)]
        actions[(state, remaining)] = act
        return out

    ans = solve(init_state, max_rec)[0]
    dec_save = -3.0 if "R8" in name else -4.0
    net = ans + dec_save
    delta = net - 4.125
    flag = " <<<< WIN!!!!" if delta < -1e-9 else ""
    print(f"  RESULT [{name}]: tail={ans:.6f} TE | NET={net:.6f} TE (vs R8 4.125 -> {delta:+.6f} TE = {delta*36:+.2f} cost){flag} | cache={solve.cache_info().currsize} wall={time.time()-t0:.2f}s", flush=True)
    if delta < 0.01:
        def show(state, rem, phase, depth=0, ind="    "):
            if depth > 4: return
            S, free, reps, pay = info(state, max_d)
            r = reduce_vec(phase, free)
            a = actions[(state, rem)][r]
            if a[0] == 'done': print(f"{ind}DONE", flush=True)
            elif a[0] == 'cut':
                _, v, sub = a
                print(f"{ind}CUT v={v} bits={[b for b in range(N) if (v>>b)&1]} -> dim={len(sub)}", flush=True)
                show(sub, rem, r, depth+1, ind+"  0:")
                show(sub, rem, r^v, depth+1, ind+"  1:")
            elif a[0] == 'rec':
                _, w, sup = a
                print(f"{ind}REC w={w} bits={[b for b in range(N) if (w>>b)&1]} -> dim={len(sup)} rem={rem-1}", flush=True)
                show(sup, rem-1, r, depth+1, ind+"  ")
            elif a[0] == 'pay':
                _, ev, L, sbits, _ = a
                print(f"{ind}PAY ev={[b for b in range(N) if (ev>>b)&1]} via L={L} sbits={sbits}", flush=True)
                show(state, rem, r^ev, depth+1, ind+"  ")
        show(init_state, max_rec, 0)
    return ans, net


def main():
    # 1. Rank-7 FAST (named wires first, then CX cuts on dim<=5!)
    run_dp(INIT_R7, "R7_named_rec0_d2", max_rec=0, keep_named_wires=True, max_d=2)
    run_dp(INIT_R7, "R7_named_rec1_d2", max_rec=1, keep_named_wires=True, max_d=2)
    run_dp(INIT_R7, "R7_named_rec2_d2", max_rec=2, keep_named_wires=True, max_d=2)
    run_dp(INIT_R7, "R7_named_rec3_d2", max_rec=3, keep_named_wires=True, max_d=2)
    run_dp(INIT_R7, "R7_named_rec3_d3", max_rec=3, keep_named_wires=True, max_d=3)

    # 2. Rank-7 WITH CX-ROTATED CUTS on dim <= 5 (all 31 hyperplanes!)
    run_dp(INIT_R7, "R7_cx5_rec0_d2", max_rec=0, cx_cut_max_dim=5, max_d=2)
    run_dp(INIT_R7, "R7_cx5_rec1_d2", max_rec=1, cx_cut_max_dim=5, max_d=2)
    run_dp(INIT_R7, "R7_cx5_rec2_d2", max_rec=2, cx_cut_max_dim=5, max_d=2)
    run_dp(INIT_R7, "R7_cx5_rec2_d3", max_rec=2, cx_cut_max_dim=5, max_d=3)
    run_dp(INIT_R7, "R7_cx5_rec3_d2", max_rec=3, cx_cut_max_dim=5, max_d=2)

    # 3. Rank-7 with GENERAL 1-CCX rebuilds (any x & y in S!)
    run_dp(INIT_R7, "R7_cx5_genrec1_d2", max_rec=1, cx_cut_max_dim=5, allow_general_rec=True, max_d=2)
    run_dp(INIT_R7, "R7_cx4_genrec2_d2", max_rec=2, cx_cut_max_dim=4, allow_general_rec=True, max_d=2)

    # 4. Rank-8 calibration + sparse-U + CX cuts on dim<=5!
    run_dp(INIT_R8, "R8_named_rec3_d2", max_rec=3, keep_named_wires=True, max_d=2)
    run_dp(INIT_R8, "R8_named_rec3_d3", max_rec=3, keep_named_wires=True, max_d=3)
    run_dp(INIT_R8, "R8_cx5_rec2_d2", max_rec=2, cx_cut_max_dim=5, max_d=2)
    run_dp(INIT_R8, "R8_cx5_rec3_d2", max_rec=3, cx_cut_max_dim=5, max_d=2)


if __name__ == "__main__":
    main()
