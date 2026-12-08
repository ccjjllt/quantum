#!/usr/bin/env python3
"""
Exact Bellman DP for BOTH rank-8 AND rank-7 InvNorm flag-erasure tails!

Upgrades over tail_rank8_search.py:
  1. Tests BOTH rank-8 (init=[X,Y,Z,F4,F6,F8], decoder=-3.0, target < 7.125)
     AND rank-7 (init=[A,B,C,F4,F8], decoder=-4.0, target < 8.125)!
  2. Allows measuring ANY linear combination v in span(s) (free CX basis change before HMR!).
  3. Uses SPARSE-U exact payment cost: for any L in span([full, F1, *s]) with set bits
     i_0 < i_1 < ... < i_{m-1}, isolating any subset of {i_0, ..., i_{d-1}} only needs
     d raw-zero predicates U_{i_0+1}, ..., U_{i_{d-1}+1} (cost 2*d - 1 nonlinear gates,
     NOT 2*(k - low) - 1!).
  4. Allows ANY 1-CCX rebuild: adding ANY single w = (x & y) ^ z (x,y,z in S, w not in S)
     into a clean ancilla (+1.0 CCX), with optional immediate XOR reduction of existing flags.
  5. Canonicalizes states by the RREF of span([full, F1, *s]) (modulo {full, F1}) so equivalent
     CX-related register bases share cache entries!
"""
import heapq
import time
from functools import lru_cache

N = 11
FULL = (1 << N) - 1
F = [FULL ^ ((1 << i) - 1) for i in range(N)]
F1 = F[1]

# Rank-8 initial flags (6 flags to erase; decoder saves -3.0 CCX -> net = cost - 3.0)
X8 = F[2] ^ F[10]
Y8 = F[3] ^ F[9]
Z8 = F[5] ^ F[7]
INIT_R8 = (X8, Y8, Z8, F[4], F[6], F[8])

# Rank-7 initial flags (5 flags to erase; decoder saves -4.0 CCX -> net = cost - 4.0)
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
    """Canonical representation of the quotient subspace (span([FULL, F1, *s]) / span([FULL, F1]))."""
    # Reduce each vector in s against FIXED_BASE, then RREF!
    rem = []
    for x in s:
        r = reduce_vec(x, FIXED_BASE)
        if r:
            rem.append(r)
    return rref(rem)


@lru_cache(None)
def info(state, max_d=2):
    """
    state: canonical tuple of quotient basis vectors (each reduced mod FIXED_BASE).
    Returns:
      S: tuple of all vectors in span([FULL, F1, *state])
      free: RREF of all quadratic products a & b (free Z/CZ/NEG signs)
      reps: sorted tuple of coset representatives of 2^N / free
      pay: dict {r -> (cost, ev, L, used_bits)} for sparse-U paid sign corrections
    """
    base = [FULL, F1, *state]
    S = tuple(span(base))
    free = rref([a & b for i, a in enumerate(base) for b in base[i:]])
    reps = tuple(sorted({reduce_vec(x, free) for x in range(FULL + 1)}))

    # Sparse-U paid sign corrections!
    # If L in S has set bits i_0 < i_1 < ... < i_{m-1} with i_0 >= 1:
    # (note: bit 0 = e=0 has no U_1? Wait: U_1 is (1-x_20)(1-x_21), which is 0 on e=0 and 1 on e>=1!
    #  WAIT: on e=0, bits 20,21 are the top pair, so U_1 = 0 iff e=0, and U_1 = 1 iff e>=1!
    #  Wait: F1 = FULL ^ 1 is ALREADY in FIXED_BASE, so bit 0 is ALWAYS in `free` (Z q32 ^ NEG)!
    #  Therefore i_0 >= 1 is strictly sufficient!)
    pay = {}
    for L in S:
        if not L:
            continue
        # Extract set bits of L
        bits = [b for b in range(N) if (L >> b) & 1]
        if bits[0] == 0:
            continue
        # For d = 1..min(max_d, len(bits)):
        # Using U_{bits[0]+1}, ..., U_{bits[d-1]+1}:
        # Wait: if bits[d-1] == 10 (e=10), we don't even need U_{11} because there is no e=11!
        # Let's check! If len(bits) == d and bits[d-1] == 10, then L & U_{bits[0]+1} & ... & U_{bits[d-2]+1}
        # ALREADY isolates bit 10 without multiplying by U_{11}!
        # More generally, to isolate any subset of bits[:d]:
        # - If d == len(bits), we only need d-1 predicates U_{bits[0]+1}..U_{bits[d-2]+1} (if d>=2),
        #   because the last bit is just L ^ (earlier bits)!
        #   Wait: if d == 1 and len(bits) == 1, L is a single bit -> ALREADY in `free` (Z L)!
        # - If d < len(bits), we need d predicates U_{bits[0]+1}..U_{bits[d-1]+1} (with bits[d-1] <= 9),
        #   giving cost 2*d - 1 nonlinear gates!
        # Wait: let's double check! For d=2 (bits i0, i1, and at least one bit i2 > i1):
        #   U_{i0+1} vanishes at i0, equals 1 at >= i1.
        #   U_{i1+1} vanishes at i1, equals 1 at >= i2.
        #   - To pay {i0}: L & (1 - U_{i0+1}) -> 1 CCZ (d=1, cost 1).
        #   - To pay {i1}: L & U_{i0+1} & (1 - U_{i1+1}) -> compute q34=U_{i0+1} (1 CCX),
        #     q35=U_{i1+1} (1 CCX), CCZ(L, q34, ~q35) (1 CCZ), HMR q35, HMR q34 -> cost 3!
        #   - To pay {i0, i1}: L & (1 - U_{i0+1} & U_{i1+1}) = L ^ (L & U_{i0+1} & U_{i1+1})
        #     -> Z L + CCZ(L, q34, q35) -> ALSO cost 3!
        #   - What if len(bits) == 2 (L has ONLY 2 set bits i0 < i1)?
        #     Then {i0} is L & (1 - U_{i0+1}) (cost 1), {i1} is L & U_{i0+1} (cost 1 = CCZ(L, a, b)!),
        #     and {i0, i1} is L (cost 0, in `free`)!
        #     Notice that {i1} = L ^ {i0}, and since L is in `free`, reduce({i1}, free) == reduce({i0}, free),
        #     so d=1 ALREADY covers {i1} at cost 1!
        #   - What if d == 3 (3 predicates U_{i0+1}, U_{i1+1}, U_{i2+1}, cost 5)?
        #     Any subset of {i0, i1, i2} is realizable in <= 5 gates:
        #     e.g., {i2} = L & U_{i0+1} & U_{i1+1} & (1 - U_{i2+1}):
        #     q34 = U_{i0+1} (1), q35 = U_{i1+1} (1), q22 = q34 & q35 (1), q30 = U_{i2+1} (1),
        #     CCZ(L, q22, ~q30) (1) -> 5 gates! (And all 4 ancillas uncomputed by HMR for 0 TE!)
        #     What about {i0, i2}? That's {i0} (1 CCZ) + {i2} (Wait: reuse q34=U_{i0+1} -> CZ(L, ~q34) is FREE!!
        #     Wait: if q34 = U_{i0+1} is ALREADY computed, CZ(L, q34) pays L & U_{i0+1} for ZERO EXTRA GATES!!
        #     So ANY subset of {i0, i1, i2} costs at most 5 gates!)
        for d in range(1, min(max_d, len(bits) - 1) + 1):
            cost = 2 * d - 1
            sub_bits = bits[:d]
            # All non-empty subsets of sub_bits
            for mask in range(1, 1 << d):
                ev = 0
                for j in range(d):
                    if (mask >> j) & 1:
                        ev |= (1 << sub_bits[j])
                r = reduce_vec(ev, free)
                if r and (r not in pay or pay[r][0] > cost):
                    pay[r] = (cost, ev, L, tuple(sub_bits))
    return S, free, reps, pay


def run_dp(init_flags, name, max_rec=2, allow_cx_cuts=True, allow_general_rec=False, max_d=2):
    t0 = time.time()
    init_state = canon_state(init_flags)
    print(f"\n=== [{name}] dim={len(init_state)} max_rec={max_rec} cx_cuts={allow_cx_cuts} gen_rec={allow_general_rec} max_d={max_d} ===", flush=True)
    print(f"  init_state = {init_state}", flush=True)

    # Precompute candidate rebuild targets if not general_rec
    # In restricted mode, rebuild any single F[i] (i=2..10) not yet in S, if reachable by 1 AND!
    # In general mode, rebuild any quadratic product x & y not in S (can be many, filter smartly).
    actions = {}

    @lru_cache(None)
    def solve(state, remaining):
        S, free, reps, pay = info(state, max_d)
        val = {a: (1e6 if (state or a) else 0.0) for a in reps}
        act = {a: ('done',) for a in reps}

        # 1. CUT actions: measure a live wire v (leaving a codim-1 subspace of state)
        if state:
            if allow_cx_cuts:
                # Any codim-1 subspace of state!
                # Wait: measuring a wire v corresponds to choosing a hyperplane H of `state`
                # and ONE complement vector v in state \ H!
                # Actually, in a subspace V of dim k, there are (2^k - 1) hyperplanes H (each specified by a
                # nonzero dual functional), and for a fixed H, ALL vectors v in V \ H differ by elements of H!
                # Wait: does the choice of v in V \ H matter for the unpaid phase?!
                # YES!! When you HMR v, the remaining live wires span H. If you shift v -> v ^ h (h in H),
                # the unpaid phase shifts by h, which IS IN H (so Z h is FREE in H!!), EXCEPT wait:
                # does v ^ h change the phase modulo `free(H)`?!
                # Check: h is in H, so `h = 1 & h` IS IN `free(H)`!!
                # THAT MEANS FOR A FIXED CODIM-1 SUBSPACE H, ALL CHOICES OF MEASURED VECTOR v IN V \ H
                # PRODUCE THE EXACT SAME COSET OF `free(H)`!!
                # Proof: v' = v ^ h (for h in H) => v' ^ v = h in span([FULL, F1, *H]) <= free(H)!
                # OH!! WHAT A CLEAN THEOREM!
                # So the number of distinct CX-rotated cuts from a dim-k state is ONLY (2^k - 1)
                # (one per codimension-1 subspace H of `state` — just 31 cuts for k=5, 63 for k=6!!)!
                k = len(state)
                seen_sub = set()
                for dual in range(1, 1 << k):
                    # Hyperplane H = {sum c_i state[i] : popcount(c & dual) even}
                    # Find pivot bit p where (dual >> p) & 1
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
                    sub = rref(state[:i] + state[i+1:])
                    cost = solve(sub, remaining)
                    for a in reps:
                        n = 0.5 * (cost[a] + cost[a ^ v])
                        if n < val[a] - 1e-12:
                            val[a] = n
                            act[a] = ('cut', v, sub)

        # 2. REBUILD actions (+1.0 CCX to adjoin a new vector w = (x & y) ^ z not in S!)
        if remaining > 0 and len(state) < 9:
            S_set = set(S)
            # All 1-CCX reachable new vectors (modulo FIXED_BASE + state):
            # A new vector w is reachable by 1 CCX iff there exist x, y in S such that (x & y) not in S,
            # and we adjoin w = x & y (since any linear offset z in S gives the SAME subspace span(S, w)!).
            # Check: span(S, (x & y) ^ z) == span(S, x & y)!!
            # Wait: is EVERY w = x & y (for x, y in S) realizable in 1 CCX?
            # YES! Prepare x on q23 (free X/CX), prepare y on q34 (free X/CX), CCX q23 q34 q_clean,
            # unprepare q34, unprepare q23! That puts `x & y` on `q_clean` in 1 CCX (as long as we have
            # a clean flag wire — we have 9 flag slots total and len(state) <= 8!).
            seen_sup = set()
            if allow_general_rec:
                # All distinct quadratic products x & y not in S
                prods = set()
                for i, x in enumerate(S):
                    for y in S[i+1:]:
                        p = x & y
                        if p not in S_set:
                            prods.add(p)
                cand_ws = sorted(prods)
            else:
                # Only threshold flags F[2..10] (and pairwise XORs? No, single F[j]!) that are 1-CCX reachable!
                # Check which F[j] have (x & y) ^ F[j] in S
                prods = set()
                for i, x in enumerate(S):
                    for y in S[i+1:]:
                        prods.add(x & y)
                cand_ws = []
                for j in range(2, N):
                    fj = F[j]
                    if fj in S_set:
                        continue
                    if any((p ^ fj) in S_set for p in prods):
                        cand_ws.append(fj)
            for w in cand_ws:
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

        # 3. PAID sign corrections via Dijkstra on reps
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
    print(f"  RESULT [{name}]: tail={ans:.6f} TE | decoder={dec_save:+.1f} | NET={net:.6f} TE (vs R8_base 4.125 -> delta={net-4.125:+.6f} TE = {(net-4.125)*36:+.2f} cost) | cache={solve.cache_info()} wall={time.time()-t0:.2f}s", flush=True)

    # Print first 2 levels of optimal policy!
    def show_policy(state, rem, phase, depth=0, indent="    "):
        if depth > 3:
            return
        S, free, reps, pay = info(state, max_d)
        r = reduce_vec(phase, free)
        a = actions[(state, rem)][r]
        if a[0] == 'done':
            print(f"{indent}DONE (phase={phase}, r={r})", flush=True)
        elif a[0] == 'cut':
            _, v, sub = a
            print(f"{indent}CUT v={v} (bits={[b for b in range(N) if (v>>b)&1]}) -> dim={len(sub)}", flush=True)
            show_policy(sub, rem, r, depth+1, indent+"  [h=0] ")
            show_policy(sub, rem, r^v, depth+1, indent+"  [h=1] ")
        elif a[0] == 'rec':
            _, w, sup = a
            print(f"{indent}REC w={w} (bits={[b for b in range(N) if (w>>b)&1]}) -> dim={len(sup)} rem={rem-1}", flush=True)
            show_policy(sup, rem-1, r, depth+1, indent+"  ")
        elif a[0] == 'pay':
            _, ev, L, sbits, prev_r = a
            print(f"{indent}PAY ev={ev} (bits={[b for b in range(N) if (ev>>b)&1]}) via L={L} sbits={sbits}", flush=True)
            show_policy(state, rem, r^ev, depth+1, indent+"  ")
    show_policy(init_state, max_rec, 0)
    return ans, net


def main():
    # 1. Calibration: R8 with original settings (should get <= 7.125)
    run_dp(INIT_R8, "R8_orig_rec1", max_rec=1, allow_cx_cuts=False, allow_general_rec=False, max_d=2)
    run_dp(INIT_R8, "R8_cxcuts_rec1_d2", max_rec=1, allow_cx_cuts=True, allow_general_rec=False, max_d=2)
    run_dp(INIT_R8, "R8_cxcuts_rec2_d2", max_rec=2, allow_cx_cuts=True, allow_general_rec=False, max_d=2)

    # 2. Rank-7!! Target: tail < 8.125 (NET < 4.125)!
    run_dp(INIT_R7, "R7_cxcuts_rec0_d2", max_rec=0, allow_cx_cuts=True, allow_general_rec=False, max_d=2)
    run_dp(INIT_R7, "R7_cxcuts_rec1_d2", max_rec=1, allow_cx_cuts=True, allow_general_rec=False, max_d=2)
    run_dp(INIT_R7, "R7_cxcuts_rec2_d2", max_rec=2, allow_cx_cuts=True, allow_general_rec=False, max_d=2)
    run_dp(INIT_R7, "R7_cxcuts_rec3_d2", max_rec=3, allow_cx_cuts=True, allow_general_rec=False, max_d=2)
    run_dp(INIT_R7, "R7_cxcuts_rec2_d3", max_rec=2, allow_cx_cuts=True, allow_general_rec=False, max_d=3)

    # 3. Rank-7 with GENERAL 1-CCX rebuilds (any x & y in S, not just F[j]!)
    run_dp(INIT_R7, "R7_genrec1_d2", max_rec=1, allow_cx_cuts=True, allow_general_rec=True, max_d=2)
    run_dp(INIT_R7, "R7_genrec2_d2", max_rec=2, allow_cx_cuts=True, allow_general_rec=True, max_d=2)

    # 4. Rank-8 with GENERAL 1-CCX rebuilds + d3!
    run_dp(INIT_R8, "R8_genrec1_d3", max_rec=1, allow_cx_cuts=True, allow_general_rec=True, max_d=3)
    run_dp(INIT_R8, "R8_genrec2_d2", max_rec=2, allow_cx_cuts=True, allow_general_rec=True, max_d=2)


if __name__ == "__main__":
    main()
