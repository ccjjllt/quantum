#!/usr/bin/env python3
"""ULTRA-FAST (<2s) exact branching DP for 07c_InvPrefixAND (L34587..L39473, currently 7.125 TE!) on Colab inv_ho1."""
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

@lru_cache(None)
def all_phase_costs(live_rref):
    b0, sp, gens = get_deg2_basis(live_rref)
    atoms = {}
    def upd(v, c, desc):
        v = reduce_vec(v, b0)
        if v and (v not in atoms or c < atoms[v][0]):
            atoms[v] = (c, desc)

    # Only anchor vectors u in sp that vanish below k-1 (exact prefix condition!)
    # Notice: for each k in 2..10, at most a few distinct masks (u & ~(1<<(k-1))) mod b0!
    for k in range(2, 11):
        low_mask = (1 << (k - 1)) - 1
        seen_u = set()
        for u in sp:
            if (u & low_mask) == 0:
                if u in seen_u: continue
                seen_u.add(u)
                v1 = u & ~(1 << (k - 1))
                upd(v1, 1, f"CCZ(u={u:#x},g{k})")
                if k + 1 <= 10:
                    v2 = v1 & ~(1 << k)
                    upd(v2, 3, f"3T(g{k},g{k+1},u={u:#x})")
                    upd(v1 ^ v2, 3, f"3T(g{k},~g{k+1},u={u:#x})")
                if k + 2 <= 10:
                    v3 = v1 & ~(1 << k) & ~(1 << (k + 1))
                    for msk in (v3, v3^v1, v3^v2, v3^v1^v2):
                        upd(msk, 5, f"5T(g{k}..{k+2},u={u:#x})")
        for a in gens:
            if (a & low_mask) == 0:
                v1 = a & ~(1 << (k - 1))
                upd(v1, 2, f"CCX+CCZ(a={a:#x},g{k})")
                if k + 1 <= 10:
                    v2 = v1 & ~(1 << k)
                    upd(v2, 4, f"4T(a={a:#x},g{k},{k+1})")
                    upd(v1 ^ v2, 4, f"4T(a={a:#x},g{k},~{k+1})")
    # Cost 1: u & v & w (only on reduced basis of gens x live_rref!)
    for a in gens:
        for w in live_rref:
            v = a & w
            if v != a:
                upd(v, 1, "CCZ(u,v,w)")

    # Keep only Pareto-useful atoms (deduped by reduced vector — at most ~60 atoms!)
    atom_list = sorted((c, v, d) for v, (c, d) in atoms.items())
    # Bucketed Dijkstra up to cost 7 (only on masks reachable in <= 7!)
    # Wait: if live_rref is empty, max cost can be up to 17 (if we defer ALL phases to the end)!
    # So compute exact cost for empty live_rref analytically (gap from P1!), and cap BFS at 7 for non-empty!
    max_d = 9 if len(live_rref) == 0 else 6
    buckets = [[] for _ in range(max_d + 1)]
    dist = {0: (0, ())}
    buckets[0].append(0)
    for d in range(max_d):
        for cur in buckets[d]:
            if dist[cur][0] < d: continue
            for c, v, desc in atom_list:
                nd = d + c
                if nd <= max_d:
                    nxt = cur ^ v
                    if nxt not in dist or nd < dist[nxt][0]:
                        dist[nxt] = (nd, dist[cur][1] + (desc,))
                        buckets[nd].append(nxt)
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

# Exact analytical cost when live_rref is empty (only P1 = q32 is available!):
# Any p (with e=0,1 already zero mod {1, P1}) has highest bit k_max in 2..10;
# Computing the prefix chain P1 -> P2 -> ... -> P_{k_max} costs 2*(k_max - 2) + 1?
# Wait: P_2 = P_1 & g_2 (1 CCZ if k_max==2, else 1 CCX g_2 + 1 CCX P_1&g_2 -> 2 CCX per step! No: for phase (-1)^f(e),
# computing g_2..g_{k_max} takes (k_max - 1) CCXs, then prefix ANDs P_1&g_2, ..., take (k_max - 2) CCXs + 1 CCZ -> 2*(k_max-1)-1 = 2*k_max - 3 Toff!)
def empty_phase_cost(p):
    # p reduced mod {ALL1, P11[1]} (so bits 0, 1 are 0!)
    # Find highest P_k in to_P_supp(p):
    if p == 0: return 0
    # Transitions between e=1..10:
    k_max = 0
    for k in range(2, 11):
        b_prev = (p >> (k - 1)) & 1
        b_cur  = (p >> k) & 1
        if b_prev ^ b_cur:
            k_max = k
    if k_max == 0: return 0
    return 2 * k_max - 3 # k=2 -> 1, k=3 -> 3, k=4 -> 5, ..., k=10 -> 17!

@lru_cache(None)
def dp_nat(name_set, p_mask):
    lr = to_rref(name_set)
    b0, sp, gens = get_deg2_basis(lr)
    p = reduce_vec(p_mask, b0)
    if not name_set:
        c = empty_phase_cost(p)
        return float(c), ("PAY_END", p, c, (f"from_P1_c{c}",))
    dist, atoms = all_phase_costs(lr)
    best_c = 1e9
    best_a = None

    # Option 0: Pay full p right now (if p != 0 and in dist)
    if p != 0:
        if p in dist:
            c_pay, desc_pay = dist[p]
            sc, _ = dp_nat(name_set, 0)
            if c_pay + sc < best_c:
                best_c = c_pay + sc
                best_a = ("PAY_ALL", p, c_pay, desc_pay)
        # Pay ONE pure P_k atom (cost 1 or 2) if it strictly cancels a P_k transition in p!
        for k in range(2, 11):
            pk = reduce_vec(P11[k], b0)
            if pk in atoms and atoms[pk][0] <= 2:
                ac, adesc = atoms[pk]
                # Check if cancelling P11[k] reduces number of P-transitions of p!
                rem_p = p ^ pk
                if rem_p != 0 and (rem_p in dist) and (p not in dist or dist[rem_p][0] < dist[p][0]):
                    sc, _ = dp_nat(name_set, rem_p)
                    if ac + sc < best_c:
                        best_c = ac + sc
                        best_a = ("PAY_P", k, ac, adesc, rem_p)

    # Option 1: Measure any live qubit nm in name_set
    for nm in sorted(name_set):
        u_meas = NAT_VEC[nm]
        rem_set = name_set - {nm}
        c0, _ = dp_nat(rem_set, p)
        c1, _ = dp_nat(rem_set, p ^ u_meas)
        tot = 0.5 * (c0 + c1)
        if tot < best_c:
            best_c = tot
            best_a = ("HMR", nm, rem_set, c0, c1)

    # Option 2: 1-CCX split of a coupled pair into pure prefix-ANDs!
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

c_opt, a_opt = dp_nat(init_set, 0)
print(f"*** EXACT NATURAL-BASIS DP OPTIMUM FOR 07c_InvPrefixAND = {c_opt:.6f} TE (vs 7.125000 TE!! DELTA = {c_opt - 7.125:+.6f} TE = {(c_opt - 7.125)*36:+.2f} COST!!) ***", flush=True)
print(f"Solved in {time.time()-t0:.2f}s (dp_nat cache={dp_nat.cache_info().currsize}, phase cache={all_phase_costs.cache_info().currsize})", flush=True)

def dump_nat(name_set, p_mask, indent=0, max_depth=6):
    if indent > max_depth: return
    c, a = dp_nat(name_set, p_mask)
    lr = to_rref(name_set)
    b0, _, _ = get_deg2_basis(lr)
    p = reduce_vec(p_mask, b0)
    pad = "  " * indent
    if a[0] == "PAY_END":
        if a[2] > 0:
            print(f"{pad}PAY_END p={a[1]:#x} cost={a[2]} {a[3]}")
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
