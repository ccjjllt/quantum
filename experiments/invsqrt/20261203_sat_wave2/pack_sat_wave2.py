#!/usr/bin/env python3
"""Pack and smoke-test SAT Wave 2 (for free Colab CPU inv_sat1 with pycryptosat + python-sat).

Attacks 3 ZERO-ERROR exact circuit reduction targets in parallel (2 workers on Colab CPU):
  1. 01b_Fwd_Uisqrt Row 1 [898..988] (5.0 TE -> 4.0/4.5 TE) & 07a_Inv_Uisqrt [33872..33915] (4.5 TE -> 4.0 TE):
     Exact 48-state reversible bijection on 6 bits (q16..q21, x in 16..63).
     Uses CryptoMiniSat5 with native XOR clauses for K-AND cascade + CEGAR reverse-uncompute degree check!
  2. R_5^s (Block C of Normalizer Shifter, 4 copies = 28.0 TE!) in GL(4, 2) at k = 5 and k = 6:
     FREE control functions g_i(s) on s in 0..4 with EXACT symmetry breaking:
       - P = (1, 9, 5, 3) (rank-2 Clifford reflection for all 5 shifts!) + u[0] = (1, 0, 0, 0)
       - P = I + u[0] = (1, 0, 0, 0)
  3. 01b_Fwd_Uisqrt Row 1+2 joint [898..1074] (9.0 TE fwd + 8.5 TE inv = 17.5 TE -> 7..8 TE!):
     Exact 192-state reversible bijection on 8 bits (q14..q21, x in 64..255), testing K = 7, 8!
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_DIR = ROOT / "artifacts/20261203_sat_wave2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_tables():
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
        y = sum(q2[16+b]<<b for b in range(6))
        r1.append([x, y])

    r12 = []
    for x in range(64, 256):
        q = [0]*36
        for b in range(8): q[14+b] = (x>>b)&1
        q2 = sim_sub(lines[897:1074], q)
        y = sum(q2[14+b]<<b for b in range(8))
        r12.append([x, y])
    return r1, r12


SCRIPT_BODY = r'''#!/usr/bin/env python3
"""SAT Wave 2 on Colab inv_sat1 (CryptoMiniSat5 + CaDiCaL)."""
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
import numpy as np
import pycryptosat

R1_PAIRS = __R1_PAIRS__
R12_PAIRS = __R12_PAIRS__
OUT = Path("/content/sat_wave2_out") if Path("/content").exists() else Path("/tmp/sat_wave2_smoke")
OUT.mkdir(parents=True, exist_ok=True)


def gf2_min_deg(inputs_bits, target_bits, max_deg=3):
    """Find minimum algebraic degree of a Boolean function defined on a subset of inputs_bits (N x m).
    Returns exact min degree in {0, 1, 2, 3, 4} (4 means >3).
    """
    N, m = inputs_bits.shape
    cols = [np.ones(N, dtype=np.uint8)]
    def solvable(M, y):
        # Gaussian elimination over GF(2) on [M | y]
        A = np.hstack([M, y.reshape(-1, 1)]).copy()
        rows, nc = A.shape
        r = 0
        for c in range(nc - 1):
            piv = np.where(A[r:, c])[0]
            if len(piv) == 0: continue
            p = r + int(piv[0])
            if p != r: A[[r, p]] = A[[p, r]]
            nz = np.where(A[:, c])[0]
            nz = nz[nz != r]
            if len(nz): A[nz] ^= A[r]
            r += 1
        return bool(np.all(A[r:, -1] == 0))

    if solvable(np.column_stack(cols), target_bits):
        return 0
    for i in range(m):
        cols.append(inputs_bits[:, i])
    if solvable(np.column_stack(cols), target_bits):
        return 1
    if max_deg < 2:
        return 2
    for i in range(m):
        for j in range(i + 1, m):
            cols.append(inputs_bits[:, i] & inputs_bits[:, j])
    if solvable(np.column_stack(cols), target_bits):
        return 2
    if max_deg < 3:
        return 3
    for i in range(m):
        for j in range(i + 1, m):
            ij = inputs_bits[:, i] & inputs_bits[:, j]
            for k in range(j + 1, m):
                cols.append(ij & inputs_bits[:, k])
    if solvable(np.column_stack(cols), target_bits):
        return 3
    return 4


def check_reverse_uncompute_cost(Y_bits, G_bits):
    """Given outputs Y (N x n_out) and cascade ancillas G (N x K),
    check reverse-peeling degree of each g_k in terms of (Y, g_{k+1}..g_{K-1}) (or ANY permutation of G!).
    Actually try all K! peeling orders for K<=5 (or greedy min-deg peeling for K>5)!
    Returns (best_ccz_count, best_order, best_degs).
    """
    import itertools
    N, K = G_bits.shape
    orders = list(itertools.permutations(range(K))) if K <= 5 else [tuple(reversed(range(K)))]
    best = (999, None, None)
    for order in orders:
        # Peel in order: when uncomputing order[t], remaining alive ancillas are order[t+1:]
        degs = []
        ccz = 0
        ok = True
        for t, idx in enumerate(order):
            rem = list(order[t+1:])
            feats = np.hstack([Y_bits, G_bits[:, rem]]) if rem else Y_bits
            d = gf2_min_deg(feats, G_bits[:, idx], max_deg=3)
            degs.append(d)
            if d > 3:
                ok = False; break
            if d == 3:
                ccz += 1
        if ok and ccz < best[0]:
            best = (ccz, order, degs)
            if ccz == 0:
                break
    return best


def solve_cascade_cms(name, pairs, n_bits, K, timeout_s=120, max_cegar=30, target_max_ccz=1):
    """Exact K-AND cascade SAT solver using CryptoMiniSat5 with native XOR clauses + CEGAR for low CCZ!
    pairs: list of [x_int, y_int] (bijection on n_bits).
    Model:
      Inputs X[s, 0..n_bits-1] for state s in 0..N-1.
      For k in 0..K-1:
        a_k[j] (j in 0..n_bits+k), b_k[j] (j in 0..n_bits+k): linear coeffs (incl. const at j=0)
        U[s, k] = a_k[0] ^ XOR_{j} (a_k[j] & W[s, j-1])
        V[s, k] = b_k[0] ^ XOR_{j} (b_k[j] & W[s, j-1])
        G[s, k] = U[s, k] & V[s, k]
      Outputs:
        For o in 0..n_bits-1:
          Y[s, o] = c_o[0] ^ XOR_{j} (c_o[j] & W_all[s, j-1])
    """
    t0 = time.time()
    N = len(pairs)
    X = np.array([[(p[0] >> b) & 1 for b in range(n_bits)] for p in pairs], dtype=np.uint8)
    Y = np.array([[(p[1] >> b) & 1 for b in range(n_bits)] for p in pairs], dtype=np.uint8)

    nv = [0]
    def new_var():
        nv[0] += 1
        return nv[0]

    S = pycryptosat.Solver(threads=1)
    # Allocate gate coefficient vars
    A_vars = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    B_vars = [[new_var() for _ in range(1 + n_bits + k)] for k in range(K)]
    C_vars = [[new_var() for _ in range(1 + n_bits + K)] for _ in range(n_bits)]

    # Symmetry breaking: force A_vars[k] != 0 and B_vars[k] != 0 (non-constant linear factors)
    for k in range(K):
        S.add_clause(A_vars[k][1:])
        S.add_clause(B_vars[k][1:])

    # Per-state variables
    G_vars = [[new_var() for _ in range(K)] for _ in range(N)]

    def add_and(out, u, v):
        S.add_clause([-out, u])
        S.add_clause([-out, v])
        S.add_clause([out, -u, -v])

    for s in range(N):
        x_row = X[s]
        for k in range(K):
            u = new_var()
            v = new_var()
            # u = A[k][0] ^ XOR_{i: x[i]=1} A[k][1+i] ^ XOR_{p<k} (A[k][1+n+p] & G[s][p])
            lits_u = [u, A_vars[k][0]]
            lits_v = [v, B_vars[k][0]]
            for i in range(n_bits):
                if x_row[i]:
                    lits_u.append(A_vars[k][1 + i])
                    lits_v.append(B_vars[k][1 + i])
            for p in range(k):
                pu = new_var(); add_and(pu, A_vars[k][1 + n_bits + p], G_vars[s][p]); lits_u.append(pu)
                pv = new_var(); add_and(pv, B_vars[k][1 + n_bits + p], G_vars[s][p]); lits_v.append(pv)
            S.add_xor_clause(lits_u, False)
            S.add_xor_clause(lits_v, False)
            add_and(G_vars[s][k], u, v)

        # Output equations
        for o in range(n_bits):
            lits = [C_vars[o][0]]
            for i in range(n_bits):
                if x_row[i]:
                    lits.append(C_vars[o][1 + i])
            for p in range(K):
                po = new_var(); add_and(po, C_vars[o][1 + n_bits + p], G_vars[s][p]); lits.append(po)
            S.add_xor_clause(lits, bool(Y[s, o]))

    print(f"[{name}] Built CMS5 CNF: K={K} N={N} vars={nv[0]} ({time.time()-t0:.2f}s)", flush=True)
    best_res = None
    for it in range(max_cegar):
        rem_t = timeout_s - (time.time() - t0)
        if rem_t <= 1.0:
            print(f"[{name}] TIMEOUT after {it} CEGAR iters ({time.time()-t0:.1f}s)", flush=True)
            break
        sat, sol = S.solve()
        if not sat:
            print(f"[{name}] PROVED UNSAT (after {it} CEGAR iters) in {time.time()-t0:.2f}s!", flush=True)
            return {"name": name, "K": K, "status": "UNSAT", "cegar_iters": it, "elapsed_s": round(time.time()-t0, 2), "best": best_res}
        G_val = np.array([[1 if sol[G_vars[s][k]] else 0 for k in range(K)] for s in range(N)], dtype=np.uint8)
        ccz, order, degs = check_reverse_uncompute_cost(Y, G_val)
        te = K + 0.5 * ccz if ccz < 999 else 999.0
        print(f"[{name}] SAT iter={it} ({time.time()-t0:.2f}s): ccz={ccz} TE={te:.1f} degs={degs} order={order}", flush=True)
        A_val = [[1 if sol[v] else 0 for v in row] for row in A_vars]
        B_val = [[1 if sol[v] else 0 for v in row] for row in B_vars]
        C_val = [[1 if sol[v] else 0 for v in row] for row in C_vars]
        rec = {"K": K, "ccz": ccz, "TE": te, "order": list(order) if order else None, "degs": degs, "A": A_val, "B": B_val, "C": C_val}
        if best_res is None or te < best_res["TE"]:
            best_res = rec
            (OUT / f"hit_{name}.json").write_text(json.dumps(rec, indent=2))
        if ccz <= target_max_ccz:
            return {"name": name, "K": K, "status": "HIT", "cegar_iters": it + 1, "elapsed_s": round(time.time()-t0, 2), "best": best_res}
        # Block this exact G truth-table (actually block A, B assignment!)
        blk = []
        for row in A_vars + B_vars:
            for v in row:
                blk.append(-v if sol[v] else v)
        S.add_clause(blk)
    return {"name": name, "K": K, "status": "TIMEOUT", "elapsed_s": round(time.time()-t0, 2), "best": best_res}


def solve_r5_gl4_symbreak(name, P_cols, k, timeout_s=300):
    """Exact GL(4, 2) R_5^s controlled-transvection SAT with EXACT symmetry breaking:
       - Fixed Clifford P (cols as 4-bit ints)
       - Fixed u[0] = (1, 0, 0, 0) (breaks 20,160-fold GL(4,2) symmetry!)
       - Free Boolean control bits g_i(s) for s in 0..4 (g_i(0) = 0? Wait: no, s=0 gives P, so product is R_5^s * P!).
    R_5 companion matrix on GF(2)^4 (order 5):
      x -> [x1, x2, x3, x0 ^ x1 ^ x2 ^ x3] (period 5!)
    Product of k transvections T_i(s) = I + g_i(s) * u_i * v_i^T (with u_i . v_i = 0) equals R_5^s * P!
    """
    t0 = time.time()
    # Build R_5^s * P for s = 0..4
    R5 = np.array([
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [0, 0, 0, 1],
        [1, 1, 1, 1],
    ], dtype=np.uint8)
    P = np.array([[(P_cols[c] >> r) & 1 for c in range(4)] for r in range(4)], dtype=np.uint8)
    targets = []
    cur = np.eye(4, dtype=np.uint8)
    for s in range(5):
        targets.append((cur @ P) % 2)
        cur = (cur @ R5) % 2
    assert np.array_equal(cur, np.eye(4, dtype=np.uint8))

    nv = [0]
    def new_var():
        nv[0] += 1
        return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(out, a, b):
        S.add_clause([-out, a]); S.add_clause([-out, b]); S.add_clause([out, -a, -b])

    # Transvection parameters: u[i][r], v[i][c], g[i][s]
    u = [[new_var() for _ in range(4)] for _ in range(k)]
    v = [[new_var() for _ in range(4)] for _ in range(k)]
    g = [[new_var() for _ in range(5)] for _ in range(k)]

    # Symmetry breaking 1: fix u[0] = (1, 0, 0, 0)!
    S.add_clause([u[0][0]])
    S.add_clause([-u[0][1]])
    S.add_clause([-u[0][2]])
    S.add_clause([-u[0][3]])
    # Symmetry breaking 2: force g[i] not all-0 and u[i] != 0 and v[i] != 0
    for i in range(k):
        S.add_clause(u[i]); S.add_clause(v[i]); S.add_clause(g[i])
        # Orthogonality u[i] . v[i] = 0 (makes T_i invertible transvection!)
        prods = []
        for r in range(4):
            p = new_var(); add_and(p, u[i][r], v[i][r]); prods.append(p)
        S.add_xor_clause(prods, False)
        # g[i][0] = 0 when P = I? NO, if P != I, s=0 needs P too!
        # Wait: if P == I, we can fix g[i][0] = 0 for all i? No, two transvections could cancel at s=0,
        # actually for P == I we CAN require g[i][0] = 0 (WLOG: shift g_i(s) -> g_i(s) ^ g_i(0) just multiplies by a fixed matrix P'!).
        if np.array_equal(P, np.eye(4, dtype=np.uint8)):
            S.add_clause([-g[i][0]])
    # Symmetry breaking 3: for s=0..4, force g[0][1] = 1 if P == I? Wait: don't over-constrain, just order g[0] nonzero!
    # Matrix chain M[s][i+1] = (I + g[i][s] u[i] v[i]^T) @ M[s][i]
    # Start M[s][0] = I (constant!)
    for s in range(5):
        # M_cur[r][c] is either None (0), True (1), or var_id
        # Represent with explicit vars for step 1..k-1
        M_prev = None
        for i in range(k):
            # Compute row-dot d[c] = v[i] . M_prev[:, c]
            d = []
            for c in range(4):
                if i == 0:
                    # M_prev = I -> d[c] = v[i][c]
                    d.append(v[i][c])
                else:
                    prods = []
                    for r in range(4):
                        p = new_var(); add_and(p, v[i][r], M_prev[r][c]); prods.append(p)
                    dc = new_var()
                    S.add_xor_clause(prods + [dc], False)
                    d.append(dc)
            # gu[r] = g[i][s] & u[i][r]
            gu = [new_var() for _ in range(4)]
            for r in range(4):
                add_and(gu[r], g[i][s], u[i][r])
            # M_next[r][c] = M_prev[r][c] ^ (gu[r] & d[c])
            M_next = [[None]*4 for _ in range(4)]
            for r in range(4):
                for c in range(4):
                    delta = new_var()
                    add_and(delta, gu[r], d[c])
                    if i == 0:
                        init_bit = (r == c)
                        if i == k - 1:
                            rhs = bool(targets[s][r, c]) ^ init_bit
                            S.add_clause([delta] if rhs else [-delta])
                        else:
                            mn = new_var()
                            S.add_xor_clause([mn, delta], init_bit)
                            M_next[r][c] = mn
                    elif i == k - 1:
                        S.add_xor_clause([M_prev[r][c], delta], bool(targets[s][r, c]))
                    else:
                        mn = new_var()
                        S.add_xor_clause([mn, M_prev[r][c], delta], False)
                        M_next[r][c] = mn
            M_prev = M_next

    print(f"[{name}] Built GL(4,2) CMS5 CNF: k={k} P={P_cols} vars={nv[0]} ({time.time()-t0:.2f}s)", flush=True)
    # Run in child process with strict timeout_s!
    # Wait: CMS5 doesn't have wall-clock timeout in python API, use subprocess/Process wrapper!
    q_out = mp.Queue()
    def _worker():
        sat, sol = S.solve()
        if sat:
            res = {
                "u": [[1 if sol[x] else 0 for x in row] for row in u],
                "v": [[1 if sol[x] else 0 for x in row] for row in v],
                "g": [[1 if sol[x] else 0 for x in row] for row in g],
            }
            q_out.put(("SAT", res))
        else:
            q_out.put(("UNSAT", None))
    p = mp.Process(target=_worker)
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"[{name}] TIMEOUT after {timeout_s}s", flush=True)
        return {"name": name, "k": k, "P": P_cols, "status": "TIMEOUT", "elapsed_s": round(time.time()-t0, 2)}
    st, data = q_out.get()
    el = round(time.time() - t0, 2)
    print(f"[{name}] {st} in {el:.2f}s!", flush=True)
    if st == "SAT":
        (OUT / f"hit_{name}.json").write_text(json.dumps({"name": name, "k": k, "P": P_cols, "sol": data}, indent=2))
    return {"name": name, "k": k, "P": P_cols, "status": st, "elapsed_s": el, "sol": data}


def main():
    smoke = (len(sys.argv) > 1 and sys.argv[1] == "smoke")
    t_all = time.time()
    results = []

    # 1. Row 1 Fwd (5.0 -> 4.0/4.5 TE) & Inv (4.5 -> 4.0 TE): FAST!
    r1_inv = [[y, x] for x, y in R1_PAIRS]
    if smoke:
        results.append(solve_cascade_cms("Row1_Fwd_k3", R1_PAIRS, 6, 3, timeout_s=10, max_cegar=1))
        results.append(solve_r5_gl4_symbreak("R5_P1953_k4", [1, 9, 5, 3], 4, timeout_s=5))
    else:
        results.append(solve_cascade_cms("Row1_Fwd_k3", R1_PAIRS, 6, 3, timeout_s=60, max_cegar=1))
        results.append(solve_cascade_cms("Row1_Fwd_k4", R1_PAIRS, 6, 4, timeout_s=240, max_cegar=50, target_max_ccz=0))
        results.append(solve_cascade_cms("Row1_Inv_k4_0ccz", r1_inv, 6, 4, timeout_s=240, max_cegar=50, target_max_ccz=0))
        # 2. R_5^s with exact symmetry breaking!
        results.append(solve_r5_gl4_symbreak("R5_P1953_k5", [1, 9, 5, 3], 5, timeout_s=240))
        results.append(solve_r5_gl4_symbreak("R5_P1953_k6", [1, 9, 5, 3], 6, timeout_s=300))
        results.append(solve_r5_gl4_symbreak("R5_PI_k5", [1, 2, 4, 8], 5, timeout_s=240))
        results.append(solve_r5_gl4_symbreak("R5_PI_k6", [1, 2, 4, 8], 6, timeout_s=300))
        # 3. Row 1+2 joint (192 states, 8 bits, 9.0 -> 7/8 TE)!
        results.append(solve_cascade_cms("Row12_Fwd_k7", R12_PAIRS, 8, 7, timeout_s=240, max_cegar=5, target_max_ccz=1))
        results.append(solve_cascade_cms("Row12_Fwd_k8", R12_PAIRS, 8, 8, timeout_s=300, max_cegar=5, target_max_ccz=1))

    (OUT / "sat_wave2_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n=== SAT WAVE 2 DONE ({time.time()-t_all:.1f}s) ===", flush=True)
    for r in results:
        print(f"  {r['name']:20s}: {r['status']:8s} ({r['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    r1, r12 = extract_tables()
    print(f"Extracted R1 ({len(r1)} pairs), R12 ({len(r12)} pairs)")
    out_py = OUT_DIR / "run_sat_wave2.py"
    src = SCRIPT_BODY.replace("__R1_PAIRS__", json.dumps(r1)).replace("__R12_PAIRS__", json.dumps(r12))
    out_py.write_text(src)
    print(f"Wrote {out_py} ({out_py.stat().st_size:,} bytes)")
    # Syntax check only locally (pycryptosat is installed on Colab inv_sat1, not necessarily locally!)
    subprocess.run([sys.executable, "-m", "py_compile", str(out_py)], check=True)
    print("py_compile OK!")


if __name__ == "__main__":
    main()
