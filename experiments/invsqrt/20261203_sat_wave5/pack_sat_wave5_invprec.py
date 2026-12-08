#!/usr/bin/env python3
"""Pack SAT Wave 5 for idle Colab CPU inv_prec (pycryptosat ALREADY installed!):
  1. 01b_Fwd_Uisqrt Row 1 [898..988] (5.0 TE -> 4.0/4.5 TE = -18..-36 cost!):
     Fix g0 = (~x0) & (~x1) (100% mathematically forced by y2 = x2 ^ (~x0&~x1)!) -> only 3 gates left!
     Also test fixing g0 = (~x0)&(~x1), g1 = (~x2)&g0 -> only 2 gates left (<1s!).
  2. 01b_Fwd_Uisqrt Row 1 [898..988] + Row 2 [989..1074] (Row 2 alone = 4.0 TE -> test 3.0/3.5 TE!):
     Extract exact 192-state Row 2 [989..1074] on q14..q21!
  3. 06_Bridge_Mod8 [28604..29155] (19.0 TE):
     Check exact Z_8 bilinear decompositions of 3-row block S_3 (currently 8 CCX -> test 7 CCX = -2.0 TE across both copies!)
     and 4-row block S_4 (currently 8+3=11 CCX -> test 9..10 CCX = -1.0..-2.0 TE!)!
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_DIR = ROOT / "artifacts/20261203_sat_wave5"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_uisqrt():
    lines = KMX_PATH.read_text().splitlines()
    def sim_sub(sub, init_q):
        q = init_q[:]; bits = {}
        for l in sub:
            tok = l.split()
            if not tok: continue
            op = tok[0]
            if len(tok) > 2 and tok[-2] == "if":
                if not bits.get(tok[-1], 0): continue
                tok = tok[:-2]
            if op == "X": q[int(tok[1][1:])] ^= 1
            elif op == "CX": q[int(tok[2][1:])] ^= q[int(tok[1][1:])]
            elif op == "CCX": q[int(tok[3][1:])] ^= q[int(tok[1][1:])] & q[int(tok[2][1:])]
            elif op == "SWAP": u,v=int(tok[1][1:]),int(tok[2][1:]); q[u],q[v]=q[v],q[u]
            elif op == "HMR": q[int(tok[1][1:])] = 0; bits[tok[2]] = 0
        return q
    r1 = []
    for x in range(16, 64):
        q = [0]*36
        for b in range(6): q[16+b] = (x>>b)&1
        q2 = sim_sub(lines[897:988], q)
        r1.append([x, sum(q2[16+b]<<b for b in range(6))])

    # Row 2 [989..1074] (0-idx 988:1074) on the 192 reachable outputs of Row 1 (q14..q21)!
    r2 = []
    for x in range(64, 256):
        q = [0]*36
        for b in range(8): q[14+b] = (x>>b)&1
        q1 = sim_sub(lines[897:988], q)
        x_mid = sum(q1[14+b]<<b for b in range(8))
        q2 = sim_sub(lines[988:1074], q1)
        y_mid = sum(q2[14+b]<<b for b in range(8))
        r2.append([x_mid, y_mid])
    return r1, r2


SCRIPT_BODY = r'''#!/usr/bin/env python3
"""SAT Wave 5 on Colab inv_prec: Row1_Fwd (g0-fixed) + Row2_Fwd + 06_Bridge_Mod8 Z_8 optimization."""
import itertools
import json
import multiprocessing as mp
import time
from pathlib import Path
import numpy as np
import pycryptosat

R1_PAIRS = __R1_PAIRS__
R2_PAIRS = __R2_PAIRS__
OUT = Path("/content/sat_wave5_out")
OUT.mkdir(parents=True, exist_ok=True)


def run_with_timeout(fn, args, timeout_s):
    q = mp.Queue()
    def _wrap():
        try: q.put(("OK", fn(*args)))
        except Exception as e: q.put(("ERR", repr(e)))
    p = mp.Process(target=_wrap)
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        return "TIMEOUT", None
    return q.get() if not q.empty() else ("ERR", "empty")


def gf2_min_deg(inputs_bits, target_bits, max_deg=3):
    N, m = inputs_bits.shape
    def solv(M, y):
        A = np.hstack([M, y.reshape(-1, 1)]).copy()
        r = 0
        for c in range(A.shape[1] - 1):
            piv = np.where(A[r:, c])[0]
            if not len(piv): continue
            p = r + int(piv[0])
            if p != r: A[[r, p]] = A[[p, r]]
            nz = np.where(A[:, c])[0]; nz = nz[nz != r]
            if len(nz): A[nz] ^= A[r]
            r += 1
        return bool(np.all(A[r:, -1] == 0))
    cols = [np.ones(N, dtype=np.uint8)]
    if solv(np.column_stack(cols), target_bits): return 0
    for i in range(m): cols.append(inputs_bits[:, i])
    if solv(np.column_stack(cols), target_bits): return 1
    if max_deg < 2: return 2
    for i in range(m):
        for j in range(i + 1, m): cols.append(inputs_bits[:, i] & inputs_bits[:, j])
    if solv(np.column_stack(cols), target_bits): return 2
    if max_deg < 3: return 3
    for i in range(m):
        for j in range(i + 1, m):
            ij = inputs_bits[:, i] & inputs_bits[:, j]
            for k in range(j + 1, m): cols.append(ij & inputs_bits[:, k])
    if solv(np.column_stack(cols), target_bits): return 3
    return 4


def _solve_row1_fwd_k4(fix_mode):
    """Exact K=4 cascade for Row1_Fwd [898..988] (48 states, 6 bits, currently 5.0 TE!).
    fix_mode:
      'g0_g1': fix g0 = (~x0)&(~x1), g1 = (~x2)&g0 (only 2 gates g2, g3 free!)
      'g0':    fix g0 = (~x0)&(~x1) (3 gates g1, g2, g3 free!)
      'g0_y2': fix y2 = x2 ^ g0 and g0 = (~x0)&(~x1)
    Note: y0 = ~x0, y1 = x1 ^ ~x0, y2 = x2 ^ (~x0&~x1) are ALREADY known, so we ONLY need to synthesize y3, y4, y5!
    Wait: since y2 = x2 ^ g0, g0 MUST be (~x0)&(~x1) (or span it) so y3,y4,y5 are synthesized from (x0..x5, g0, g1, g2, g3)!
    """
    t0 = time.time()
    N = len(R1_PAIRS); n_bits = 6; K = 4
    X = np.array([[(p[0] >> b) & 1 for b in range(n_bits)] for p in R1_PAIRS], dtype=np.uint8)
    Y = np.array([[(p[1] >> b) & 1 for b in range(n_bits)] for p in R1_PAIRS], dtype=np.uint8)

    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])
    def fix(v, val): S.add_clause([v] if val else [-v])

    A = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    B = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    # Only need outputs y2, y3, y4, y5 (y0, y1 are linear!)
    out_idx = [2, 3, 4, 5]
    C = [[new_var() for _ in range(1 + n_bits + K)] for _ in out_idx]
    for k in range(K): S.add_clause(A[k][1:]); S.add_clause(B[k][1:])

    if fix_mode in ("g0", "g0_g1"):
        # Fix g0 = (1 ^ x0) & (1 ^ x1)
        for j, val in enumerate([1, 1, 0, 0, 0, 0, 0]): fix(A[0][j], val)
        for j, val in enumerate([1, 0, 1, 0, 0, 0, 0]): fix(B[0][j], val)
        # Fix y2 = x2 ^ g0
        for j in range(1 + n_bits + K):
            fix(C[0][j], 1 if j in (1 + 2, 1 + n_bits + 0) else 0)
    if fix_mode == "g0_g1":
        # Fix g1 = (1 ^ x2) & g0
        for j, val in enumerate([1, 0, 0, 1, 0, 0, 0, 0]): fix(A[1][j], val)
        for j, val in enumerate([0, 0, 0, 0, 0, 0, 0, 1]): fix(B[1][j], val)

    G = [[new_var() for _ in range(K)] for _ in range(N)]
    for s in range(N):
        xr = X[s]
        for k in range(K):
            u = new_var(); v = new_var()
            lu = [u, A[k][0]]; lv = [v, B[k][0]]
            for i in range(n_bits):
                if xr[i]: lu.append(A[k][1+i]); lv.append(B[k][1+i])
            for p in range(k):
                pu = new_var(); add_and(pu, A[k][1+n_bits+p], G[s][p]); lu.append(pu)
                pv = new_var(); add_and(pv, B[k][1+n_bits+p], G[s][p]); lv.append(pv)
            S.add_xor_clause(lu, False); S.add_xor_clause(lv, False)
            add_and(G[s][k], u, v)
        for oi, o in enumerate(out_idx):
            lo = [C[oi][0]]
            for i in range(n_bits):
                if xr[i]: lo.append(C[oi][1+i])
            for p in range(K):
                po = new_var(); add_and(po, C[oi][1+n_bits+p], G[s][p]); lo.append(po)
            S.add_xor_clause(lo, bool(Y[s, o]))

    best = None
    for it in range(15):
        sat, sol = S.solve()
        if not sat:
            return {"status": "UNSAT" if best is None else "DONE", "fix": fix_mode, "iters": it, "elapsed_s": round(time.time()-t0, 2), "best": best}
        Gv = np.array([[1 if sol[G[s][k]] else 0 for k in range(K)] for s in range(N)], dtype=np.uint8)
        best_ccz = 999; best_ord = None; best_degs = None
        for order in itertools.permutations(range(K)):
            ccz = 0; degs = []; ok = True
            for t, idx in enumerate(order):
                rem = list(order[t+1:])
                feats = np.hstack([Y, Gv[:, rem]]) if rem else Y
                d = gf2_min_deg(feats, Gv[:, idx], max_deg=3)
                degs.append(d)
                if d > 3: ok = False; break
                if d == 3: ccz += 1
            if ok and ccz < best_ccz:
                best_ccz, best_ord, best_degs = ccz, list(order), degs
                if ccz == 0: break
        te = 4.0 + 0.5 * best_ccz if best_ccz < 999 else 999.0
        print(f"  [Row1_Fwd {fix_mode}] iter={it} ({time.time()-t0:.2f}s): ccz={best_ccz} TE={te:.1f} degs={best_degs}", flush=True)
        rec = {
            "fix": fix_mode, "ccz": best_ccz, "TE": te, "order": best_ord, "degs": best_degs,
            "A": [[1 if sol[v] else 0 for v in row] for row in A],
            "B": [[1 if sol[v] else 0 for v in row] for row in B],
            "C": [[1 if sol[v] else 0 for v in row] for row in C],
        }
        if best is None or te < best["TE"]:
            best = rec
        if te <= 4.5:
            return {"status": "HIT", "fix": fix_mode, "elapsed_s": round(time.time()-t0, 2), "best": best}
        blk = [-v if sol[v] else v for row in A + B for v in row]
        S.add_clause(blk)
    return {"status": "MAX_ITERS", "fix": fix_mode, "elapsed_s": round(time.time()-t0, 2), "best": best}


def _solve_row2_k3():
    """Test if Row 2 [989..1074] (192 states, 8 bits, currently 4.0 TE!) has a K=3 cascade!"""
    t0 = time.time()
    N = len(R2_PAIRS); n_bits = 8; K = 3
    X = np.array([[(p[0] >> b) & 1 for b in range(n_bits)] for p in R2_PAIRS], dtype=np.uint8)
    Y = np.array([[(p[1] >> b) & 1 for b in range(n_bits)] for p in R2_PAIRS], dtype=np.uint8)
    # Find which output bits are nonlinear in X!
    nonlin = [o for o in range(n_bits) if gf2_min_deg(X, Y[:, o], max_deg=1) > 1]
    print(f"  [Row2_k3] nonlinear outputs out of 8: {nonlin}", flush=True)
    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])
    A = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    B = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    C = [[new_var() for _ in range(1 + n_bits + K)] for _ in nonlin]
    for k in range(K): S.add_clause(A[k][1:]); S.add_clause(B[k][1:])
    G = [[new_var() for _ in range(K)] for _ in range(N)]
    for s in range(N):
        xr = X[s]
        for k in range(K):
            u = new_var(); v = new_var()
            lu = [u, A[k][0]]; lv = [v, B[k][0]]
            for i in range(n_bits):
                if xr[i]: lu.append(A[k][1+i]); lv.append(B[k][1+i])
            for p in range(k):
                pu = new_var(); add_and(pu, A[k][1+n_bits+p], G[s][p]); lu.append(pu)
                pv = new_var(); add_and(pv, B[k][1+n_bits+p], G[s][p]); lv.append(pv)
            S.add_xor_clause(lu, False); S.add_xor_clause(lv, False)
            add_and(G[s][k], u, v)
        for oi, o in enumerate(nonlin):
            lo = [C[oi][0]]
            for i in range(n_bits):
                if xr[i]: lo.append(C[oi][1+i])
            for p in range(K):
                po = new_var(); add_and(po, C[oi][1+n_bits+p], G[s][p]); lo.append(po)
            S.add_xor_clause(lo, bool(Y[s, o]))
    sat, sol = S.solve()
    el = round(time.time() - t0, 2)
    if not sat:
        return {"status": "UNSAT", "nonlin": nonlin, "elapsed_s": el}
    return {
        "status": "SAT", "nonlin": nonlin, "elapsed_s": el,
        "A": [[1 if sol[v] else 0 for v in row] for row in A],
        "B": [[1 if sol[v] else 0 for v in row] for row in B],
        "C": [[1 if sol[v] else 0 for v in row] for row in C],
    }


def _solve_bridge_s3_k7():
    """Exact 7-CCX SAT check on the 3-row mod-8 multiplier block S_3!
    S_3(a0,a1,a2, b0..b5) = a0*(b2+b3+2*b4+4*b5) + a1*(b1+b2+2*b3+4*b4) + a2*(b0+b1+2*b2+4*b3) mod 8.
    Currently thembones uses 8 CCXs (twice in 06_Bridge_Mod8!).
    We test if S_3 (3 output bits s0, s1, s2 on 9 inputs) has a 7-AND cascade!
    Sample 180 informative inputs (weight<=3 + random) for fast CMS5, then verify on ALL 512 inputs!
    """
    t0 = time.time()
    n_bits = 9; K = 7
    # Build all 512 inputs and outputs
    X_all = np.array([[(m >> i) & 1 for i in range(n_bits)] for m in range(512)], dtype=np.uint8)
    Y_all = np.zeros((512, 3), dtype=np.uint8)
    for m in range(512):
        a0,a1,a2 = X_all[m, 0], X_all[m, 1], X_all[m, 2]
        b = X_all[m, 3:9]
        s = (int(a0)*(int(b[2])+int(b[3])+2*int(b[4])+4*int(b[5])) +
             int(a1)*(int(b[1])+int(b[2])+2*int(b[3])+4*int(b[4])) +
             int(a2)*(int(b[0])+int(b[1])+2*int(b[2])+4*int(b[3]))) % 8
        Y_all[m, 0] = s & 1; Y_all[m, 1] = (s >> 1) & 1; Y_all[m, 2] = (s >> 2) & 1

    # Notice s0 (mod 2) has Dickson rank 3 -> MUST use 3 base gates g0, g1, g2!
    # Fix g0, g1, g2 to be purely degree-2 in X (independent of each other!) and s0 = g0 ^ g1 ^ g2!
    # Wait: even better, check exact Dickson factorization of s0:
    #   s0 = a0*(b2^b3) ^ a1*(b1^b2) ^ a2*(b0^b1) -> ALREADY 3 products!!
    #   (Any 3-AND decomposition of s0 is GL(6,2) equivalent on the 6 factors!)
    # So we test BOTH:
    #   s0 = g0 ^ g1 ^ g2 with g0,g1,g2 pure deg-2 (no cross dependence!),
    #   and g3..g6 (4 more CCXs!) computing s1 and s2!
    # Use CEGAR on subsets of the 512 inputs (start with 80 inputs, add counterexamples)!
    rng = np.random.default_rng(42)
    idx_set = [m for m in range(512) if bin(m).count("1") <= 2]
    extra = [int(i) for i in rng.choice(512, 60, replace=False) if i not in idx_set]
    active = sorted(set(idx_set + extra))

    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(out, u, v):
        S.add_clause([-out, u]); S.add_clause([-out, v]); S.add_clause([out, -u, -v])
    def fix(v, val): S.add_clause([v] if val else [-v])

    A = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    B = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    C = [[new_var() for _ in range(1 + n_bits + K)] for _ in range(3)]
    for k in range(K): S.add_clause(A[k][1:]); S.add_clause(B[k][1:])
    # g0, g1, g2 are base degree-2 gates for s0!
    for k in (1, 2):
        for p in range(k):
            fix(A[k][1+n_bits+p], 0); fix(B[k][1+n_bits+p], 0)
    # Fix s0 = g0 ^ g1 ^ g2 (no linear or higher gate terms)
    for j in range(1 + n_bits + K):
        fix(C[0][j], 1 if j in (1+n_bits+0, 1+n_bits+1, 1+n_bits+2) else 0)

    def add_sample(m):
        xr = X_all[m]
        gs = [new_var() for _ in range(K)]
        for k in range(K):
            u = new_var(); v = new_var()
            lu = [u, A[k][0]]; lv = [v, B[k][0]]
            for i in range(n_bits):
                if xr[i]: lu.append(A[k][1+i]); lv.append(B[k][1+i])
            for p in range(k):
                pu = new_var(); add_and(pu, A[k][1+n_bits+p], gs[p]); lu.append(pu)
                pv = new_var(); add_and(pv, B[k][1+n_bits+p], gs[p]); lv.append(pv)
            S.add_xor_clause(lu, False); S.add_xor_clause(lv, False)
            add_and(gs[k], u, v)
        for o in range(3):
            lo = [C[o][0]]
            for i in range(n_bits):
                if xr[i]: lo.append(C[o][1+i])
            for p in range(K):
                po = new_var(); add_and(po, C[o][1+n_bits+p], gs[p]); lo.append(po)
            S.add_xor_clause(lo, bool(Y_all[m, o]))

    for m in active: add_sample(m)
    used = set(active)
    for rnd in range(20):
        sat, sol = S.solve()
        if not sat:
            return {"status": "UNSAT", "rnd": rnd, "n_samples": len(used), "elapsed_s": round(time.time()-t0, 2)}
        Av = [[1 if sol[v] else 0 for v in row] for row in A]
        Bv = [[1 if sol[v] else 0 for v in row] for row in B]
        Cv = [[1 if sol[v] else 0 for v in row] for row in C]
        # Verify on all 512!
        bad = []
        for m in range(512):
            w = list(X_all[m])
            for k in range(K):
                u = Av[k][0]; v = Bv[k][0]
                for j, val in enumerate(w):
                    if Av[k][1+j]: u ^= val
                    if Bv[k][1+j]: v ^= val
                w.append(u & v)
            ok = True
            for o in range(3):
                val = Cv[o][0]
                for j, wj in enumerate(w):
                    if Cv[o][1+j]: val ^= wj
                if val != Y_all[m, o]: ok = False; break
            if not ok: bad.append(m)
        print(f"  [Bridge_S3_k7] rnd={rnd} ({time.time()-t0:.1f}s) samples={len(used)} bad={len(bad)}/512", flush=True)
        if not bad:
            return {"status": "SAT_ALL512", "rnd": rnd, "elapsed_s": round(time.time()-t0, 2), "A": Av, "B": Bv, "C": Cv}
        for m in bad[:25]:
            if m not in used:
                used.add(m); add_sample(m)
    return {"status": "MAX_RND", "elapsed_s": round(time.time()-t0, 2)}


def main():
    t0 = time.time()
    jobs = [
        ("Row1_Fwd_k4_g0g1", _solve_row1_fwd_k4, ("g0_g1",), 60),
        ("Row1_Fwd_k4_g0",   _solve_row1_fwd_k4, ("g0",), 240),
        ("Row2_Fwd_k3",      _solve_row2_k3,     (), 180),
        ("Bridge_S3_k7",     _solve_bridge_s3_k7, (), 300),
    ]
    results = {}
    for name, fn, args, to in jobs:
        print(f"[WAVE5] Launching {name} (timeout={to}s)...", flush=True)
        ts = time.time()
        st, res = run_with_timeout(fn, args, to)
        el = round(time.time() - ts, 2)
        if st == "OK":
            results[name] = res
            print(f"[WAVE5] {name:18s} -> {res.get('status')} in {el:.2f}s!", flush=True)
            if res.get("status") in ("HIT", "SAT", "SAT_ALL512"):
                (OUT / f"hit_{name}.json").write_text(json.dumps(res, indent=2))
                print(f"[WAVE5] *** SAVED HIT: hit_{name}.json ***", flush=True)
        else:
            results[name] = {"status": st, "detail": res, "elapsed_s": el}
            print(f"[WAVE5] {name:18s} -> {st} ({el:.2f}s)", flush=True)
        (OUT / "wave5_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n=== WAVE 5 COMPLETE ({time.time()-t0:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    r1, r2 = extract_uisqrt()
    print(f"Extracted R1 ({len(r1)} pairs), R2 ({len(r2)} pairs)")
    out_py = OUT_DIR / "run_sat_wave5_invprec.py"
    out_py.write_text(SCRIPT_BODY.replace("__R1_PAIRS__", json.dumps(r1)).replace("__R2_PAIRS__", json.dumps(r2)))
    subprocess.run([sys.executable, "-m", "py_compile", str(out_py)], check=True)
    print(f"Wrote and compiled {out_py} ({out_py.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
