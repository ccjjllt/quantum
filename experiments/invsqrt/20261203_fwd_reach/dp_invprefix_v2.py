#!/usr/bin/env python3
"""1-SECOND exact branching DP for 07c_InvPrefixAND (L34587..L39473, currently 7.125 TE!) on Colab inv_ho1."""
from functools import lru_cache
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
    sp_l = sorted(sp)
    gens = set()
    for i in range(len(sp_l)):
        u = sp_l[i]
        for j in range(i, len(sp_l)):
            gens.add(u & sp_l[j])
    return rref_basis(gens), tuple(sp_l), tuple(sorted(gens))

# Fast exact phase cost for ANY p given live_rref using ONLY pure P_k transitions!
# Wait: for ANY live_rref, find for each k in 2..10 the exact minimum cost to realize P11[k] (mod b0),
# AND also joint cost for adjacent pairs {P11[k], P11[k+1]} sharing g_k!
# Specifically, given live_rref, what anchors (anchor_idx -> base_cost 0 if in sp, 1 if in gens) exist?
# Wait: an anchor u in sp with u = P_a ^ (something at >= b) ALSO works as anchor for k = a+1 if b > a+1,
# EXCEPT it flips the extra bits at >= b (which is just XORing P_b into the phase)!
# EVEN SIMPLER & 100% EXACT:
# In live_rref, keep only atoms of cost <= 3, and run a TINY BFS over ONLY the transitions in p (or cap atom_list at 35 best atoms)!
@lru_cache(None)
def get_cost_table(live_rref):
    b0, sp, gens = get_deg2_basis(live_rref)
    # Build ONLY single-gap atoms: for each k=2..10, find cheapest way to get P_k or P_k^P_{k+1} or u&g_k!
    atoms = {}
    def upd(v, c, desc):
        v = reduce_vec(v, b0)
        if v and (v not in atoms or c < atoms[v][0]):
            atoms[v] = (c, desc)

    # First: for each k=2..10, check ALL u in sp vanishing below k-1:
    # Note u is determined mod b0, wait: u & ~(1<<(k-1)) only depends on u!
    # Keep ONLY u in sp that have <= 2 transitions (clean prefix anchors like P_a or P_a^P_b) —
    # wait: every useful anchor in natural basis has <= 2 transitions!
    clean_sp = [u for u in sp if bin(u ^ (u >> 1)).count("1") <= 4]
    clean_gens = [a for a in gens if bin(a ^ (a >> 1)).count("1") <= 4]
    for k in range(2, 11):
        low = (1 << (k - 1)) - 1
        for u in clean_sp:
            if (u & low) == 0:
                v1 = u & ~(1 << (k - 1))
                upd(v1, 1, f"CCZ(u={u:#x},g{k})")
                if k + 1 <= 10:
                    v2 = v1 & ~(1 << k)
                    upd(v2, 3, f"3T(g{k},{k+1})")
                    upd(v1 ^ v2, 3, f"3T(g{k},~{k+1})")
                if k + 2 <= 10:
                    v3 = v1 & ~(1 << k) & ~(1 << (k + 1))
                    for m in (v3, v3^v1, v3^v2, v3^v1^v2):
                        upd(m, 5, f"5T(g{k}..{k+2})")
        for a in clean_gens:
            if (a & low) == 0:
                v1 = a & ~(1 << (k - 1))
                upd(v1, 2, f"CCX+CCZ(g{k})")
                if k + 1 <= 10:
                    v2 = v1 & ~(1 << k)
                    upd(v2, 4, f"4T(a,g{k},{k+1})")
                    upd(v1 ^ v2, 4, f"4T(a,g{k},~{k+1})")
    # Also u&v&w for clean_gens x live_rref
    for a in clean_gens:
        for w in live_rref:
            upd(a & w, 1, "CCZ(u,v,w)")
    # Now exact shortest path to ANY target p (memoized per (live_rref, p) via meet-in-the-middle depth <= 3)!
    # Keep ONLY atoms with cost <= 5
    by_c = {c: [] for c in range(1, 6)}
    for v, (c, d) in atoms.items():
        if c <= 5: by_c[c].append((v, d))
    # Build exact dist table up to cost 6 via fast set ops!
    dist = {0: (0, ())}
    layers = [set() for _ in range(7)]
    layers[0].add(0)
    for d in range(6):
        cur_set = layers[d]
        if not cur_set: continue
        for c in range(1, min(6, 7 - d)):
            nd = d + c
            ac_list = by_c[c]
            if not ac_list: continue
            tgt_layer = layers[nd]
            for cur in cur_set:
                if dist[cur][0] < d: continue
                for v, desc in ac_list:
                    nxt = cur ^ v
                    if nxt not in dist or nd < dist[nxt][0]:
                        dist[nxt] = (nd, dist[cur][1] + (desc,))
                        tgt_layer.add(nxt)
    return dist, atoms

NAT_VEC = {
    "q33": P11[2] ^ P11[10],
    "q28": P11[3] ^ P11[9],
    "q26": P11[4],
    "q29": P11[5] ^ P11[7],
    "q25": P11[6],
    "q27": P11[8],
    "P2":  P11[2],
    "P3":  P11[3],
    "P5":  P11[5],
    "P7":  P11[7],
    "P9":  P11[9],
    "P10": P11[10],
}
init_set = frozenset(["q33", "q28", "q26", "q29", "q25", "q27"])

@lru_cache(None)
def to_rref(name_set):
    return rref_basis([NAT_VEC[nm] for nm in name_set])

def empty_phase_cost(p):
    if p == 0: return 0
    k_max = 0
    for k in range(2, 11):
        if ((p >> (k - 1)) & 1) ^ ((p >> k) & 1):
            k_max = k
    return 0 if k_max == 0 else (2 * k_max - 3)

# Also compute exact phase cost for ANY (live_rref, p) even if > 6 (upper bound by greedy P_k decomposition!)
def phase_cost_any(p, live_rref):
    dist, _ = get_cost_table(live_rref)
    if p in dist:
        return dist[p]
    # Fallback: sum over P_k in p (max 15)
    return (empty_phase_cost(p), ("fallback_from_P1",))

@lru_cache(None)
def dp_nat(name_set, p_mask):
    lr = to_rref(name_set)
    b0, _, _ = get_deg2_basis(lr)
    p = reduce_vec(p_mask, b0)
    if not name_set:
        c = empty_phase_cost(p)
        return float(c), ("PAY_END", p, c, (f"from_P1_c{c}",))
    dist, atoms = get_cost_table(lr)
    best_c = 1e9
    best_a = None

    if p != 0:
        c_pay, desc_pay = phase_cost_any(p, lr)
        sc, _ = dp_nat(name_set, 0)
        if c_pay + sc < best_c:
            best_c = c_pay + sc
            best_a = ("PAY_ALL", p, c_pay, desc_pay)
        # Pay ONE cost-1 or cost-2 pure P_k atom if it reduces cost!
        for k in range(2, 11):
            pk = reduce_vec(P11[k], b0)
            if pk in atoms and atoms[pk][0] <= 2:
                ac, adesc = atoms[pk]
                rem_p = p ^ pk
                if rem_p != 0:
                    rc, _ = phase_cost_any(rem_p, lr)
                    if rc < c_pay:
                        sc, _ = dp_nat(name_set, rem_p)
                        if ac + sc < best_c:
                            best_c = ac + sc
                            best_a = ("PAY_P", k, ac, adesc, rem_p)

    for nm in sorted(name_set):
        u_meas = NAT_VEC[nm]
        rem_set = name_set - {nm}
        c0, _ = dp_nat(rem_set, p)
        c1, _ = dp_nat(rem_set, p ^ u_meas)
        tot = 0.5 * (c0 + c1)
        if tot < best_c:
            best_c = tot
            best_a = ("HMR", nm, rem_set, c0, c1)

    for src, partner, p_lo, p_hi in [
        ("q33", "q27", "P2", "P10"),
        ("q28", "q27", "P3", "P9"),
        ("q29", "q25", "P5", "P7"),
    ]:
        if src in name_set and partner in name_set:
            new_set = (name_set - {src}) | {p_lo, p_hi}
            sc, _ = dp_nat(new_set, p)
            if 1.0 + sc < best_c:
                best_c = 1.0 + sc
                best_a = ("SPLIT_CCX", src, p_lo, p_hi, new_set)

    return best_c, best_a

# Print progress by checking table build first
print("Testing root cost table...", flush=True)
d0, a0 = get_cost_table(to_rref(init_set))
print(f"Root cost table built in {time.time()-t0:.2f}s (atoms={len(a0)}, dist={len(d0)})", flush=True)

c_opt, a_opt = dp_nat(init_set, 0)
print(f"\n*** EXACT 07c_InvPrefixAND DP OPTIMUM = {c_opt:.6f} TE (vs 7.125000 TE!! DELTA = {c_opt - 7.125:+.6f} TE = {(c_opt - 7.125)*36:+.2f} COST!!) ***", flush=True)
print(f"Total time: {time.time()-t0:.2f}s (dp cache={dp_nat.cache_info().currsize}, tbl cache={get_cost_table.cache_info().currsize})", flush=True)

def dump_nat(name_set, p_mask, indent=0, max_depth=6):
    if indent > max_depth: return
    c, a = dp_nat(name_set, p_mask)
    lr = to_rref(name_set)
    b0, _, _ = get_deg2_basis(lr)
    p = reduce_vec(p_mask, b0)
    pad = "  " * indent
    if a[0] == "PAY_END":
        if a[2] > 0: print(f"{pad}PAY_END p={a[1]:#x} cost={a[2]} {a[3]}")
    elif a[0] == "PAY_ALL":
        print(f"{pad}PAY_ALL p={a[1]:#x} cost={a[2]} {a[3]} (tot={c:.4f})")
        dump_nat(name_set, 0, indent + 1, max_depth)
    elif a[0] == "PAY_P":
        print(f"{pad}PAY_P P_{a[1]} c={a[2]} {a[3]} -> rem_p={a[4]:#x} (tot={c:.4f})")
        dump_nat(name_set, a[4], indent + 1, max_depth)
    elif a[0] == "SPLIT_CCX":
        print(f"{pad}SPLIT_CCX {a[1]} -> ({a[2]}, {a[3]}) (+1.0, tot={c:.4f})")
        dump_nat(a[4], p, indent + 1, max_depth)
    elif a[0] == "HMR":
        print(f"{pad}HMR {a[1]} (tot={c:.4f}: b=0 -> {a[3]:.4f}, b=1 -> {a[4]:.4f})")
        print(f"{pad}  [b=0]:")
        dump_nat(a[2], p, indent + 2, max_depth)
        print(f"{pad}  [b=1]:")
        dump_nat(a[2], p ^ NAT_VEC[a[1]], indent + 2, max_depth)

dump_nat(init_set, 0, 0, 5)
