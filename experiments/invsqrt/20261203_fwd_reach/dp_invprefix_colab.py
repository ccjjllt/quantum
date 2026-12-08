#!/usr/bin/env python3
"""Exact branching Bellman DP for 07c_InvPrefixAND (L34587..L39473, currently 7.125 TE!) — runs on Colab inv_ho1."""
from functools import lru_cache
import heapq
import time

t0 = time.time()
ALL1 = (1 << 11) - 1
P11 = {k: sum(1 << e for e in range(k, 11)) for k in range(1, 11)}

def rref_basis(vecs):
    b = []
    for v in vecs:
        for bv in b:
            v = min(v, v ^ bv)
        if v:
            b.append(v)
            b.sort(reverse=True)
    return tuple(b)

def reduce_vec(v, b):
    for bv in b:
        v = min(v, v ^ bv)
    return v

@lru_cache(None)
def get_deg2_basis(live_rref):
    sp = {0}
    for b in list(live_rref) + [P11[1], ALL1]:
        sp |= {x ^ b for x in sp}
    sp_l = list(sp)
    gens = set()
    for i in range(len(sp_l)):
        u = sp_l[i]
        for j in range(i, len(sp_l)):
            gens.add(u & sp_l[j])
    return rref_basis(gens), tuple(sorted(sp)), tuple(sorted(gens))

@lru_cache(None)
def get_atoms(live_rref):
    b0, sp, gens = get_deg2_basis(live_rref)
    atoms = {} # v -> (min_cost, desc)
    def upd(v, c, desc):
        v = reduce_vec(v, b0)
        if v and (v not in atoms or c < atoms[v][0]):
            atoms[v] = (c, desc)

    # Cost 1: u & g_k (CCZ u (~q)(~q))
    for u in sp:
        for k in range(2, 11):
            if (u & ((1 << (k - 1)) - 1)) == 0:
                v1 = u & ~(1 << (k - 1))
                upd(v1, 1, f"CCZ(u={u:#x},g{k})")
                if k + 1 <= 10:
                    v2 = v1 & ~(1 << k)
                    upd(v2, 3, f"2CCX(g{k},g{k+1})+CCZ(u={u:#x})")
                    upd(v1 ^ v2, 3, f"2CCX(g{k},~g{k+1})+CCZ(u={u:#x})")
                if k + 2 <= 10:
                    v3 = v1 & ~(1 << k) & ~(1 << (k + 1))
                    for mask, lbl in [(v3, "g+2"), (v3^v1, "g+2^g"), (v3^v2, "g+2^g+1"), (v3^v1^v2, "g+2^g+1^g")]:
                        upd(mask, 5, f"5T({lbl},u={u:#x},k={k})")
    # Cost 1: u & v & w (CCZ u v w)
    for i in range(len(sp)):
        for j in range(i + 1, len(sp)):
            uv = sp[i] & sp[j]
            for l in range(j + 1, len(sp)):
                upd(uv & sp[l], 1, "CCZ(u,v,w)")
    # Cost 2: a & g_k (CCX(u,v->a) + CCZ(a, g_k))
    for a in gens:
        for k in range(2, 11):
            if (a & ((1 << (k - 1)) - 1)) == 0:
                v1 = a & ~(1 << (k - 1))
                upd(v1, 2, f"CCX(a={a:#x})+CCZ(g{k})")
                if k + 1 <= 10:
                    v2 = v1 & ~(1 << k)
                    upd(v2, 4, f"CCX(a={a:#x})+2CCX+CCZ(g{k},g{k+1})")
                    upd(v1 ^ v2, 4, f"CCX(a={a:#x})+2CCX+CCZ(g{k},~g{k+1})")
    return atoms

@lru_cache(None)
def min_phase_cost(p, live_rref):
    b0, _, _ = get_deg2_basis(live_rref)
    p = reduce_vec(p, b0)
    if p == 0:
        return 0, ()
    atoms = get_atoms(live_rref)
    if p in atoms and atoms[p][0] <= 2:
        return atoms[p][0], (atoms[p][1],)
    items = [(c, v, desc) for v, (c, desc) in atoms.items()]
    items.sort()
    dist = {0: (0, ())}
    pq = [(0, 0)]
    while pq:
        d, cur = heapq.heappop(pq)
        if d > dist[cur][0]: continue
        if cur == p: return d, dist[cur][1]
        if d >= 7: continue
        for c, v, desc in items:
            nd = d + c
            if nd > 7 or nd >= dist.get(p, (99,))[0]: continue
            nxt = cur ^ v
            if nd < dist.get(nxt, (99,))[0]:
                dist[nxt] = (nd, dist[cur][1] + (desc,))
                heapq.heappush(pq, (nd, nxt))
    return dist.get(p, (8, (">=8",)))

# First, run FAST DP on the natural basis (all subsets of {P2^P10, P3^P9, P4, P5^P7, P6, P8, P7, P9, P10})
# + all 0-TE basis drops (measuring one vector of current list) + 1-CCX splits (P7, P9, P10)!
init_vecs = (
    P11[2] ^ P11[10],  # q33
    P11[3] ^ P11[9],   # q28
    P11[4],            # q26
    P11[5] ^ P11[7],   # q29
    P11[6],            # q25
    P11[8],            # q27
)

# Restrict to measuring one of the current basis vectors (plus optional splits into {P7,P9,P10,P2,P3,P5}) FIRST!
print("=== STAGE 1: Adaptive Branching DP (standard basis + splits P7/P9/P10 + deferred phase p!) ===", flush=True)
@lru_cache(None)
def dp_fast(live_rref, p_mask, splits_left=3):
    b0, sp, gens = get_deg2_basis(live_rref)
    p = reduce_vec(p_mask, b0)
    if not live_rref:
        c, desc = min_phase_cost(p, live_rref)
        return float(c), ("PAY_END", p, c, desc)
    best_c = 1e9
    best_a = None

    # Option 0: Pay full p right now (or any cost-1/2 atom strictly reducing popcount(p))
    if p != 0:
        c_pay, desc_pay = min_phase_cost(p, live_rref)
        sc, _ = dp_fast(live_rref, 0, splits_left)
        if c_pay + sc < best_c:
            best_c = c_pay + sc
            best_a = ("PAY_ALL", p, c_pay, desc_pay)
        atoms = get_atoms(live_rref)
        for v, (ac, adesc) in atoms.items():
            if ac <= 2 and bin(p ^ v).count("1") < bin(p).count("1"):
                sc, _ = dp_fast(live_rref, p ^ v, splits_left)
                if ac + sc < best_c:
                    best_c = ac + sc
                    best_a = ("PAY_ATOM", ac, adesc, p ^ v)

    # Option 1: Measure any basis vector from live_rref
    d = len(live_rref)
    for i in range(d):
        u_meas = live_rref[i]
        rem = live_rref[:i] + live_rref[i+1:]
        c0, _ = dp_fast(rem, p, splits_left)
        c1, _ = dp_fast(rem, p ^ u_meas, splits_left)
        tot = 0.5 * (c0 + c1)
        if tot < best_c:
            best_c = tot
            best_a = ("HMR", u_meas, rem, c0, c1)

    # Option 2: 1-CCX split creating P7, P9, or P10 (monotone: splits_left - 1!)
    if splits_left > 0 and d < 7:
        for k in (7, 9, 10):
            w = P11[k]
            if w in gens and reduce_vec(w, live_rref) != 0:
                new_lr = rref_basis(list(live_rref) + [w])
                sc, _ = dp_fast(new_lr, p, splits_left - 1)
                if 1.0 + sc < best_c:
                    best_c = 1.0 + sc
                    best_a = ("SPLIT_CCX", k, new_lr)
    return best_c, best_a

init_rref = rref_basis(init_vecs)
c1, a1 = dp_fast(init_rref, 0, 3)
print(f"Stage 1 (rref drops + P7/P9/P10 splits + deferred phase): {c1:.6f} TE (vs 7.125000 TE!) in {time.time()-t0:.2f}s (cache={dp_fast.cache_info().currsize})", flush=True)
print("  root action:", a1, flush=True)

print("\n=== STAGE 2: Exact Subspace DP (dual wt<=2 codim-1 drops + P7/P9/P10 splits + deferred phase!) ===", flush=True)
t1 = time.time()
@lru_cache(None)
def dp_full(live_rref, p_mask, splits_left=3):
    b0, sp, gens = get_deg2_basis(live_rref)
    p = reduce_vec(p_mask, b0)
    if not live_rref:
        c, desc = min_phase_cost(p, live_rref)
        return float(c), ("PAY_END", p, c, desc)
    best_c = 1e9
    best_a = None

    if p != 0:
        c_pay, desc_pay = min_phase_cost(p, live_rref)
        sc, _ = dp_full(live_rref, 0, splits_left)
        if c_pay + sc < best_c:
            best_c = c_pay + sc
            best_a = ("PAY_ALL", p, c_pay, desc_pay)
        atoms = get_atoms(live_rref)
        for v, (ac, adesc) in atoms.items():
            if ac <= 2 and bin(p ^ v).count("1") < bin(p).count("1"):
                sc, _ = dp_full(live_rref, p ^ v, splits_left)
                if ac + sc < best_c:
                    best_c = ac + sc
                    best_a = ("PAY_ATOM", ac, adesc, p ^ v)

    d = len(live_rref)
    seen_H = set()
    for dual in range(1, 1 << d):
        if bin(dual).count("1") > 2 and d >= 5:
            continue
        piv = (dual & -dual).bit_length() - 1
        u_meas = live_rref[piv]
        H_basis = [live_rref[j] ^ u_meas if ((dual >> j) & 1) else live_rref[j] for j in range(d) if j != piv]
        H_rref = rref_basis(H_basis)
        if H_rref in seen_H: continue
        seen_H.add(H_rref)
        c0, _ = dp_full(H_rref, p, splits_left)
        c1, _ = dp_full(H_rref, p ^ u_meas, splits_left)
        tot = 0.5 * (c0 + c1)
        if tot < best_c:
            best_c = tot
            best_a = ("HMR", u_meas, H_rref, c0, c1)

    if splits_left > 0 and d < 7:
        for k in (7, 9, 10):
            w = P11[k]
            if w in gens and reduce_vec(w, live_rref) != 0:
                new_lr = rref_basis(list(live_rref) + [w])
                sc, _ = dp_full(new_lr, p, splits_left - 1)
                if 1.0 + sc < best_c:
                    best_c = 1.0 + sc
                    best_a = ("SPLIT_CCX", k, new_lr)
    return best_c, best_a

c2, a2 = dp_full(init_rref, 0, 3)
print(f"Stage 2 (dual wt<=2 + splits + deferred phase): {c2:.6f} TE (vs 7.125000 TE!! DELTA = {c2-7.125:+.6f} TE = {(c2-7.125)*36:+.2f} COST!!) in {time.time()-t1:.2f}s (cache={dp_full.cache_info().currsize})", flush=True)

def dump_tree(live_rref, p_mask, splits_left=3, indent=0, max_depth=8):
    if indent > max_depth: return
    c, a = dp_full(live_rref, p_mask, splits_left)
    pad = "  " * indent
    b0, _, _ = get_deg2_basis(live_rref)
    p = reduce_vec(p_mask, b0)
    if a[0] == "PAY_END":
        print(f"{pad}PAY_END p={a[1]:#x} cost={a[2]} {a[3]}")
    elif a[0] == "PAY_ALL":
        print(f"{pad}PAY_ALL p={a[1]:#x} cost={a[2]} {a[3]} (tot={c:.4f})")
        dump_tree(live_rref, 0, splits_left, indent + 1, max_depth)
    elif a[0] == "PAY_ATOM":
        print(f"{pad}PAY_ATOM c={a[1]} {a[2]} (tot={c:.4f})")
        dump_tree(live_rref, a[3], splits_left, indent + 1, max_depth)
    elif a[0] == "SPLIT_CCX":
        print(f"{pad}SPLIT_CCX P_{a[1]} (+1.0, tot={c:.4f})")
        dump_tree(a[2], p, splits_left - 1, indent + 1, max_depth)
    elif a[0] == "HMR":
        print(f"{pad}HMR u={a[1]:#x} (tot={c:.4f}: b=0 -> {a[3]:.4f}, b=1 -> {a[4]:.4f})")
        print(f"{pad}  [b=0]:")
        dump_tree(a[2], p, splits_left, indent + 2, max_depth)
        print(f"{pad}  [b=1]:")
        dump_tree(a[2], p ^ a[1], splits_left, indent + 2, max_depth)

if c2 < 7.125:
    print("\n*** BEAT 7.125 TE!! OPTIMAL TREE (top 5 levels): ***", flush=True)
    dump_tree(init_rref, 0, 3, 0, 5)
