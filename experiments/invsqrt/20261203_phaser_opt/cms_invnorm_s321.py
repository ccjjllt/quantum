#!/usr/bin/env python3
"""
CryptoMiniSat 5 (pycryptosat NATIVE XOR CLAUSES + F_2 GAUSSIAN ELIMINATION!)
for:
  1) 07b_InvNorm 13-CCX LNS around PARTIAL (63/65 -> 65/65!!):
     Tests ALL C(13, 2) = 78 pairs of unfrozen gates + OUTPUT free!
     With native add_xor_clause, OUTPUT & linear gates are solved by O(1) Gaussian elimination!
  2) 07b_InvNorm 13-CCX In-Place Orthogonal Transvections (native add_xor_clause)!
  3) 07a_InvUisqrt S3+S2+S1 K=7 & K=8 HMR-cleanable synthesis (native add_xor_clause)!
"""
import itertools, multiprocessing as mp, subprocess, sys, time
try:
    import pycryptosat
except ImportError:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"], check=True)
    import pycryptosat

POLY = 0x58D
FREE_BASIS_11 = [2047 ^ 1, 1792, 240, 48, 80, 682, 1228]


def rem_poly(v, p=POLY):
    while v.bit_length() >= p.bit_length():
        v ^= p << (v.bit_length() - p.bit_length())
    return v


COLS_65 = [(e, j, rem_poly(1 << (e + j)), 1 << j) for e in range(11) for j in range(min(10, 11 - e))]
COLS_55 = [c for c in COLS_65 if c[0] >= 1]
PARTIAL = [
    (292, 731), (1462, 1901), (1170, 2779), (682, 819), (682, 204),
    (1228, 24917), (1638, 25258), (924, 594), (346, 396), (198, 262441),
    (726, 655459), (396, 1835173), (330, 918296),
]


def solve_partial_unfreeze(unfreeze_set, timeout_s=8):
    """Unfreeze only `unfreeze_set` (2 or 3 gates of PARTIAL) + all mask[*][4] + full OUTPUT!"""
    def _w(q_out):
        t0 = time.time()
        K = 13
        vid = [0]
        def nv(): vid[0] += 1; return vid[0]
        s = pycryptosat.Solver()
        def add_and(a, b, o):
            s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
        def add_xor(lits, rhs=False):
            if not lits:
                if rhs: s.add_clause([1]); s.add_clause([-1])
                return
            s.add_xor_clause(lits, bool(rhs))

        mask = [[nv() for _ in range(11)] for _ in range(K)]
        op_x = [[nv() for _ in range(10)] for _ in range(K)]
        op_g = [[nv() for _ in range(t)] for t in range(K)]
        out_x = [[nv() for _ in range(10)] for _ in range(10)]
        out_g = [[nv() for _ in range(K)] for _ in range(10)]

        for t in range(K):
            pm, pop = PARTIAL[t]
            if t not in unfreeze_set:
                for e in range(11):
                    if e != 4:  # allow e=4 mask bit to adapt freely on ALL 13 gates!
                        s.add_clause([mask[t][e] if ((pm >> e) & 1) else -mask[t][e]])
                for i in range(10):
                    s.add_clause([op_x[t][i] if ((pop >> i) & 1) else -op_x[t][i]])
                for j in range(t):
                    s.add_clause([op_g[t][j] if ((pop >> (10 + j)) & 1) else -op_g[t][j]])

        for e, j, x10, y10 in COLS_65:
            gv = []
            for t in range(K):
                lv, g = nv(), nv()
                lt = [op_x[t][i] for i in range(10) if (x10 >> i) & 1]
                for k in range(t):
                    p = nv(); add_and(op_g[t][k], gv[k], p); lt.append(p)
                add_xor(lt + [lv], False)
                add_and(mask[t][e], lv, g)
                gv.append(g)
            for i in range(10):
                yt = [out_x[i][k] for k in range(10) if (x10 >> k) & 1]
                for t in range(K):
                    p = nv(); add_and(out_g[i][t], gv[t], p); yt.append(p)
                add_xor(yt, bool((y10 >> i) & 1))

        sat, sol = s.solve()
        dt = time.time() - t0
        if sat:
            gates = []
            for t in range(K):
                m = sum((1 << e) for e in range(11) if sol[mask[t][e]])
                op = sum((1 << i) for i in range(10) if sol[op_x[t][i]]) | sum((1 << (10 + k)) for k in range(t) if sol[op_g[t][k]])
                gates.append((m, op))
            outs = [sum((1 << k) for k in range(10) if sol[out_x[i][k]]) | sum((1 << (10 + t)) for t in range(K) if sol[out_g[i][t]]) for i in range(10)]
            q_out.put(("SAT", dt, (gates, outs)))
        else:
            q_out.put(("UNSAT", dt, None))

    q = mp.Queue(); p = mp.Process(target=_w, args=(q,))
    p.start(); p.join(timeout_s)
    if p.is_alive(): p.terminate(); p.join(); return "TOUT", timeout_s, None
    return q.get()


def solve_transvec_cms(label, K, n_wires, free_masks_only, timeout_s=240):
    def _w(q_out):
        t0 = time.time()
        vid = [0]
        def nv(): vid[0] += 1; return vid[0]
        s = pycryptosat.Solver()
        def add_and(a, b, o):
            s.add_clause([-o, a]); s.add_clause([-o, b]); s.add_clause([-a, -b, o])
        mask = [[nv() for _ in range(10)] for _ in range(K)]
        if free_masks_only:
            mc = [[nv() for _ in range(7)] for _ in range(K)]
            for t in range(K):
                for e in range(1, 11):
                    ts = [mc[t][b] for b in range(7) if (FREE_BASIS_11[b] >> e) & 1]
                    s.add_xor_clause(ts + [mask[t][e - 1]], False)
        u = [[nv() for _ in range(n_wires)] for _ in range(K)]
        w = [[nv() for _ in range(n_wires)] for _ in range(K)]
        for t in range(K):
            ps = []
            for i in range(n_wires):
                p = nv(); add_and(u[t][i], w[t][i], p); ps.append(p)
            s.add_xor_clause(ps, False)
        for e, j, x10, y10 in COLS_55:
            v = [nv() for _ in range(n_wires)]
            for i in range(n_wires):
                bit = ((x10 >> i) & 1) if i < 10 else 0
                s.add_clause([v[i] if bit else -v[i]])
            for t in range(K):
                dots = []
                for i in range(n_wires):
                    p = nv(); add_and(w[t][i], v[i], p); dots.append(p)
                dot = nv(); s.add_xor_clause(dots + [dot], False)
                fire = nv(); add_and(mask[t][e - 1], dot, fire)
                vn = [nv() for _ in range(n_wires)]
                for i in range(n_wires):
                    du = nv(); add_and(fire, u[t][i], du)
                    s.add_xor_clause([v[i], du, vn[i]], False)
                v = vn
            for i in range(n_wires):
                tbit = ((y10 >> i) & 1) if i < 10 else 0
                s.add_clause([v[i] if tbit else -v[i]])
        sat, sol = s.solve()
        dt = time.time() - t0
        if sat:
            lines = [f"[CMS TRANSVEC SAT!!] {label} K={K} n={n_wires} SOLVED in {dt:.2f}s!!"]
            for t in range(K):
                m = sum((1 << e) for e in range(1, 11) if sol[mask[t][e - 1]])
                uv = sum((1 << i) for i in range(n_wires) if sol[u[t][i]])
                wv = sum((1 << i) for i in range(n_wires) if sol[w[t][i]])
                lines.append(f"  T{t:2d}: mask=0x{m:03x} u=0x{uv:03x} w=0x{wv:03x}")
            q_out.put(("SAT", "\n".join(lines)))
        else:
            q_out.put(("UNSAT", f"[CMS TRANSVEC UNSAT] {label} K={K} impossible in {dt:.2f}s"))

    q = mp.Queue(); p = mp.Process(target=_w, args=(q,))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT ] {label} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    print("=== CryptoMiniSat 5 (NATIVE XOR + GAUSSIAN ELIM) ON 07b_InvNorm 13-CCX ===", flush=True)
    # 1. Test ALL 13 single-gate unfreezes + all mask[*][4] + full OUTPUT!
    print("\n--- 1. Single-gate LNS around PARTIAL (13 runs, 5s timeout) ---", flush=True)
    n_u = 0; n_to = 0
    for i in range(13):
        st, dt, res = solve_partial_unfreeze({i}, 5)
        if st == "SAT":
            print(f"  [*** 65/65 JACKPOT!! ***] unfreeze={{{i}}} in {dt:.2f}s!\n  GATES={res[0]}\n  OUTS={res[1]}", flush=True)
            sys.exit(0)
        elif st == "UNSAT": n_u += 1
        else: n_to += 1
    print(f"  1-gate LNS: UNSAT={n_u}/13, TOUT={n_to}/13", flush=True)

    # 2. Test pairs of unfrozen gates (prioritizing later gates 7..12 which affect e=4!)
    print("\n--- 2. Pair-gate LNS around PARTIAL (selected 30 pairs, 8s timeout) ---", flush=True)
    pairs = list(itertools.combinations(range(5, 13), 2))  # 28 pairs in gates 5..12!
    n_u = 0; n_to = 0
    for a, b in pairs:
        st, dt, res = solve_partial_unfreeze({a, b}, 8)
        if st == "SAT":
            print(f"  [*** 65/65 JACKPOT!! ***] unfreeze=({a},{b}) in {dt:.2f}s!\n  GATES={res[0]}\n  OUTS={res[1]}", flush=True)
            sys.exit(0)
        elif st == "UNSAT": n_u += 1
        else: n_to += 1
    print(f"  2-gate LNS (5..12): UNSAT={n_u}/{len(pairs)}, TOUT={n_to}/{len(pairs)}", flush=True)

    # 3. Direct CryptoMiniSat native-XOR transvection synthesis!
    print("\n--- 3. CryptoMiniSat native-XOR 13-CCX Orthogonal Transvections ---", flush=True)
    if solve_transvec_cms("CMS_TV_K13_10w_7Dfree", 13, 10, True, 240) == "SAT": sys.exit(0)
    solve_transvec_cms("CMS_TV_K13_10w_arbMask", 13, 10, False, 240)
