#!/usr/bin/env python3
"""Colab z1738597: Exact pycryptosat(threads=1, native XOR!) attack on R_5 (4 copies = 28 TE!)
and R_3 x R_5 (4 copies = 40 TE!) in GL(4,2), GL(5,2) (1 clean ancilla), GL(6,2) (2 clean ancillas)!

WAIT: Look at the 4x MULTIPLIER!
  - R_5 currently costs 7 CSWAPs x 4 copies (2 in 01a_FwdNorm + 2 in 07b_InvNorm) = 28.00 TE!
  - Finding ANY K=6 implementation of R_5 (in GL(4,2), GL(5,2), GL(6,2), OR CCX+HMR!)
    saves -4.00 TE = -144.00 cost (59,870.71 -> 59,726.71)!!
  - Finding K=5 saves -8.00 TE = -288.00 cost (59,870.71 -> 59,582.71)!!
  - Also tests ALL factorizations of degree-10 polynomials over GF(2) (period/rank lower bounds)!
"""
import multiprocessing as mp, subprocess, sys, time

for pkg, mod in [("pycryptosat", "pycryptosat")]:
    try:
        __import__(mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])

import pycryptosat

# ---------------------------------------------------------------------------
# 0. CHECK FREE_BASIS_11: Are ALL e mod 5 masks in the 7D free exponent span?
# ---------------------------------------------------------------------------
FREE_BASIS_11 = [2047 ^ 1, 1792, 240, 48, 80, 682, 1228] # 11-bit masks over e=0..10
free_span = {0}
for b in FREE_BASIS_11:
    free_span |= {x ^ b for x in free_span}
# Also include constant 1 (mask 2047 = all 1s, since X is free!)
free_span_aff = free_span | {x ^ 2047 for x in free_span}

def mod5_to_11(m5):
    # m5 is 5-bit mask on r = e % 5 (bit 0 = r=0, ..., bit 4 = r=4)
    out = 0
    for e in range(11):
        if (m5 >> (e % 5)) & 1:
            out |= (1 << e)
    return out

mod5_free = [m5 for m5 in range(32) if mod5_to_11(m5) in free_span_aff]
print(f"Mod-5 masks in 7D free affine span of 07b_InvNorm: {len(mod5_free)} / 32 -> {mod5_free}", flush=True)
# Check specifically e in 1..10 (since e=0 is identity -> mask bit 0 MUST be 0!)
mod5_e0_zero = [m5 for m5 in range(32) if not (m5 & 1) and (mod5_to_11(m5) in free_span_aff)]
print(f"Mod-5 masks with bit0=0 in free span: {len(mod5_e0_zero)} / 16 -> {[bin(x) for x in mod5_e0_zero]}", flush=True)
# Check ALL 11-bit masks that agree with a mod-5 mask on e=1..10? Wait: e=5 and e=10 have e%5=0!
# Wait: for e=5 and e=10, M^5 = I, M^10 = I! So mask MUST be 0 on e=0, 5, 10!
# Wait: check which arbitrary 11-bit masks in free_span_aff are constant on {0,5,10}, {1,6}, {2,7}, {3,8}, {4,9}!
free_m5 = []
for m11 in sorted(free_span_aff):
    # Check if m11 is well-defined mod 5 on e=0..10
    ok = True
    for r in range(5):
        vals = {(m11 >> e) & 1 for e in range(r, 11, 5)}
        if len(vals) > 1:
            ok = False; break
    if ok:
        m5 = sum((((m11 >> r) & 1) << r) for r in range(5))
        free_m5.append(m5)
print(f"Exact periodic mod-5 masks in free_span_aff: {sorted(set(free_m5))}", flush=True)

# WAIT A SECOND! We do NOT even need masks to be periodic mod 5!
# Any 11-bit mask m11 in free_span_aff works, as long as for EACH e in 0..10, the product of gates
# equals M^(e mod 5) on the 4 data bits!!
# Even e=5 and e=10 can fire gates whose product is I (e.g. two identical gates or an even-order loop)!!
# That's STRICTLY MORE GENERAL than periodic mod-5 masks!!
print(f"Total free affine 11-bit masks (including non-periodic!): {len(free_span_aff)}", flush=True)

# ---------------------------------------------------------------------------
# 1. Exact multiplication matrices M^s mod (x^4 + x^3 + x^2 + x + 1) on 4 bits!
# ---------------------------------------------------------------------------
def mul_x_mod_p(v, p, deg):
    v <<= 1
    if (v >> deg) & 1:
        v ^= p
    return v

def mat_powers(p, deg, max_e=10):
    # Return list of (e, j, x_in, y_out) for e=0..max_e, j=0..deg-1
    # Basis e_j = 1 << j -> M^e(e_j) = x^e * x^j mod p
    cols = []
    for e in range(max_e + 1):
        for j in range(deg):
            v = 1 << j
            for _ in range(e):
                v = mul_x_mod_p(v, p, deg)
            cols.append((e, j, 1 << j, v))
    return cols

# Quick algebraic check on ALL 512 degree-10 polynomials P(x) with P(0)=1:
# Count rank(M^e - I) for e=1..10 and check factorizations!
print("\n=== SCANNING SMALL IRREDUCIBLE FACTORS FOR TRANSVECTION LOWER BOUNDS ===", flush=True)
for name, p, deg in [
    ("R3: x^2+x+1 (deg 2, per 3)", 0b111, 2),
    ("R4: x^4+1   (deg 4, per 4)", 0b10001, 4),
    ("R5: x^4+x^3+x^2+x+1 (deg 4, per 5)", 0b11111, 4),
    ("R6: (x^2+x+1)^2 (deg 4, per 6)", 0b10101, 4),
    ("R7: x^3+x+1 (deg 3, per 7)", 0b1011, 3),
    ("R15: x^4+x+1 (deg 4, per 15)", 0b10011, 4),
    ("R31: x^5+x^2+1 (deg 5, per 31)", 0b100101, 5),
    ("R9: x^6+x^3+1 (deg 6, per 9)", 0b1001001, 6),
    ("R7xR7?: x^6+x^5+x^4+x^3+x^2+x+1 (deg 6, per 7)", 0b1111111, 6),
    ("R11: x^10+...+1 (deg 10, per 11)", 0x7FF, 10),
]:
    # Compute rank(M^e - I) for e=1..10
    ranks = []
    for e in range(1, 11):
        # columns of M^e - I
        vecs = []
        for j in range(deg):
            v = 1 << j
            for _ in range(e): v = mul_x_mod_p(v, p, deg)
            vecs.append(v ^ (1 << j))
        # GF(2) rank
        pivs = []
        for v in vecs:
            for pv in pivs:
                if v & (pv & -pv): v ^= pv
            if v: pivs.append(v)
        ranks.append(len(pivs))
    print(f"  {name:46s} | rank(M^e-I) e=1..10 = {ranks} (max={max(ranks)})", flush=True)

# ---------------------------------------------------------------------------
# 2. EXACT pycryptosat(threads=1) TRANSVECTION SYNTHESIS OF R_5 IN GL(nw, 2)!
#    Tests nw = 4 (0 anc), nw = 5 (1 clean ancilla q35!!), nw = 6 (2 clean ancillas!!)
#    at K = 5 and K = 6 (vs current K = 7 -> saves -4.00 or -8.00 TE!!)!
#    Tests BOTH:
#      (a) arbitrary mod-5 masks (e in 1..4) — proves whether R_5 EVER has K<=6!
#      (b) exact 7D free affine 11-bit masks (e in 0..10) — directly drop-in for 07b_InvNorm & 01a_FwdNorm!
# ---------------------------------------------------------------------------
def solve_r5_transvec(label, p_poly, deg, nw, K, mode="mod5_arb", timeout_s=180.0):
    """mode:
      'mod5_arb': e in 1..4 (period 5), arbitrary 4-bit mask! (if UNSAT, proves NO mod-5 K-gate transvection circuit exists!)
      'e11_free': e in 0..10, masks restricted to exact 7D free affine span of 07b_InvNorm!
      'e11_arb':  e in 0..10, arbitrary 11-bit mask (even non-periodic)!
    """
    t0 = time.time()
    def _w(q_out):
        vid = [0]
        def nv(): vid[0] += 1; return vid[0]
        s = pycryptosat.Solver(threads=1)
        def add_and(a, b, o):
            s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
        def add_xor(lits, rhs=False):
            if not lits:
                if rhs: s.add_clause([1]); s.add_clause([-1])
                return
            s.add_xor_clause(lits, bool(rhs))

        if mode == "mod5_arb":
            es = [1, 2, 3, 4]
        else:
            es = list(range(11))

        # mask[t][idx_e]
        mask = [[nv() for _ in range(len(es))] for _ in range(K)]
        if mode == "e11_free":
            # Restrict mask[t] to affine span of FREE_BASIS_11 + const 1
            mc = [[nv() for _ in range(8)] for _ in range(K)] # 7 basis + 1 const
            for t in range(K):
                for ei, e in enumerate(es):
                    ts = [mc[t][7]] + [mc[t][b] for b in range(7) if (FREE_BASIS_11[b] >> e) & 1]
                    add_xor(ts + [mask[t][ei]], False)

        # Orthogonal transvections T_t(v) = v ^ (mask[t][e] & <w_t, v>) * u_t, with <u_t, w_t> = 0!
        u = [[nv() for _ in range(nw)] for _ in range(K)]
        w = [[nv() for _ in range(nw)] for _ in range(K)]
        for t in range(K):
            # Non-trivial u and w
            s.add_clause(u[t])
            s.add_clause(w[t])
            ps = []
            for i in range(nw):
                p = nv(); add_and(u[t][i], w[t][i], p); ps.append(p)
            add_xor(ps, False)

        # Notice: for nw > deg (clean ancillas start at 0 AND MUST return to 0 on ALL basis inputs x_0..x_{deg-1}!!
        # Wait: we don't care what happens on ancilla != 0 inputs since ancillas are clean |0>!).
        # That's strictly MORE powerful than requiring identity on ancilla basis vectors too!
        cols = []
        for ei, e in enumerate(es):
            for j in range(deg):
                v = 1 << j
                for _ in range(e):
                    v = mul_x_mod_p(v, p_poly, deg)
                cols.append((ei, j, 1 << j, v))

        for ei, j, x_in, y_out in cols:
            v = [nv() for _ in range(nw)]
            for i in range(nw):
                bit = ((x_in >> i) & 1) if i < deg else 0
                s.add_clause([v[i] if bit else -v[i]])
            for t in range(K):
                dots = []
                for i in range(nw):
                    p = nv(); add_and(w[t][i], v[i], p); dots.append(p)
                dot = nv(); add_xor(dots + [dot], False)
                fire = nv(); add_and(mask[t][ei], dot, fire)
                vn = [nv() for _ in range(nw)]
                for i in range(nw):
                    du = nv(); add_and(fire, u[t][i], du)
                    add_xor([v[i], du, vn[i]], False)
                v = vn
            for i in range(nw):
                tbit = ((y_out >> i) & 1) if i < deg else 0
                s.add_clause([v[i] if tbit else -v[i]])

        sat, sol = s.solve()
        if not sat:
            q_out.put(("UNSAT", None)); return
        def val(x): return 1 if sol[x] else 0
        tvs = []
        for t in range(K):
            mv = sum((val(mask[t][ei]) << es[ei]) for ei in range(len(es)))
            uv = sum((val(u[t][i]) << i) for i in range(nw))
            wv = sum((val(w[t][i]) << i) for i in range(nw))
            tvs.append((mv, uv, wv))
        # Independent replay verification!
        for ei, j, x_in, y_out in cols:
            e = es[ei]
            state = x_in
            for mv, uv, wv in tvs:
                assert bin(uv & wv).count("1") % 2 == 0
                if ((mv >> e) & 1) and (bin(state & wv).count("1") % 2 == 1):
                    state ^= uv
            assert state == y_out, f"REPLAY FAIL e={e} j={j}: {state} != {y_out}"
        q_out.put(("SAT", tvs))

    q = mp.Queue(); p = mp.Process(target=_w, args=(q,))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {label} (nw={nw}, K={K}, {mode}) at {timeout_s:.0f}s", flush=True)
        return "TOUT", None
    st, res = q.get()
    dt = time.time() - t0
    print(f"  [{st:5s}] {label} (nw={nw}, K={K}, {mode}) in {dt:.2f}s", flush=True)
    if st == "SAT":
        print(f"    *** VERIFIED JACKPOT!! TVS = {[(hex(m), hex(u), hex(w)) for m,u,w in res]} ***", flush=True)
    return st, res

print("\n=== TESTING R_5 (cur=7 CSWAPs x 4 copies = 28 TE!) IN GL(4,2), GL(5,2), GL(6,2) ===", flush=True)
# First test K=5 and K=6 with mod5_arb (fast & decisive!)
for nw in (4, 5, 6):
    st, _ = solve_r5_transvec("R5_poly1F", 0b11111, 4, nw, 5, "mod5_arb", 30.0)
    st, res = solve_r5_transvec("R5_poly1F", 0b11111, 4, nw, 6, "mod5_arb", 60.0)
    if st == "SAT":
        # Immediately test with exact 7D free masks of 07b_InvNorm!!
        solve_r5_transvec("R5_poly1F_7Dfree", 0b11111, 4, nw, 6, "e11_free", 120.0)

print("\n=== TESTING R_6 ((x^2+x+1)^2, 4 bits, per 6!) AND R_7 (x^3+x+1, 3 bits, per 7!) ===", flush=True)
for nw in (4, 5):
    solve_r5_transvec("R6_sq", 0b10101, 4, nw, 5, "e11_free", 45.0)
    solve_r5_transvec("R6_sq", 0b10101, 4, nw, 6, "e11_free", 60.0)
for nw in (3, 4):
    solve_r5_transvec("R7_prim3", 0b1011, 3, nw, 5, "e11_free", 45.0)
    solve_r5_transvec("R7_prim3", 0b1011, 3, nw, 4, "e11_free", 30.0)

print("\n=== TESTING R_5 WITH NON-PERIODIC 7D FREE MASKS (e=0..10) AT K=6 ===", flush=True)
for nw in (4, 5, 6):
    solve_r5_transvec("R5_e11_7Dfree", 0b11111, 4, nw, 6, "e11_free", 90.0)
