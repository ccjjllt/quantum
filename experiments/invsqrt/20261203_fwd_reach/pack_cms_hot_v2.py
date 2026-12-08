#!/usr/bin/env python3
"""Pack FIXED (CSWAP + threads=1 Gauss-Jordan + Depth-split) CryptoMiniSat hot-window cracker for Colab inv_dp."""
import base64
import pathlib
import zlib

KMX_PATH = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/"
    "20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
)
OUT_SCRIPT = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/"
    "invsqrt/20261203_fwd_reach/run_cms_hot_v2_colab.py"
)

raw = KMX_PATH.read_bytes()
b64 = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")

BODY = r'''#!/usr/bin/env python3
"""CryptoMiniSat 5 (threads=1 native XOR Gauss-Jordan) + Depth-split hot-window cracker."""
import base64, subprocess, sys, time, zlib
import numpy as np

try:
    import pycryptosat
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"])
    import pycryptosat

KMX_B64 = "__KMX_B64__"
lines = zlib.decompress(base64.b64decode(KMX_B64)).decode("ascii").splitlines()
print(f"Loaded {len(lines)} lines from invsqrt_joint_m8015625.kmx", flush=True)

def solve_mc_cms(X_rows, Y_rows, K, var_names=None, out_names=None, timeout_s=60.0,
                 force_dag=None, single_out_pruning=False):
    """
    Native-XOR CryptoMiniSat 5 (threads=1 => full Gauss-Jordan elimination!).
    force_dag: optional dict {(k, p): ('a', 0/1) or ('b', 0/1)} or list of constraints
               on previous-gate connections (e.g. parallel depth-2!).
    """
    t0 = time.time()
    R = len(X_rows)
    N = len(X_rows[0])
    M = len(Y_rows[0])
    if var_names is None: var_names = [f"x{i}" for i in range(N)]
    if out_names is None: out_names = [f"y{i}" for i in range(M)]

    nv = [0]
    def new_var():
        nv[0] += 1
        return nv[0]

    ac = [new_var() for _ in range(K)]
    bc = [new_var() for _ in range(K)]
    a = [[new_var() for _ in range(N + k)] for k in range(K)]
    b = [[new_var() for _ in range(N + k)] for k in range(K)]
    oc = [new_var() for _ in range(M)]
    ox = [[new_var() for _ in range(N)] for _ in range(M)]
    og = [[new_var() for _ in range(K)] for _ in range(M)]

    # threads=1 enables CryptoMiniSat 5 full Gauss-Jordan XOR elimination!
    s = pycryptosat.Solver(threads=1, time_limit=timeout_s)

    # Apply optional DAG constraints (e.g. parallel vs chain)
    fixed_zero = set()
    if force_dag:
        for (which, k, p, val) in force_dag:
            v = a[k][N + p] if which == "a" else b[k][N + p]
            s.add_clause([v if val else -v])
            if val == 0:
                fixed_zero.add((which, k, p))

    # Non-trivial gate constraints: each gate's L and R must depend on at least one variable
    for k in range(K):
        s.add_clause(a[k])
        s.add_clause(b[k])

    # Single-output pruning: last gate MUST feed output; every gate used somewhere
    if single_out_pruning and M == 1:
        s.add_clause([og[0][K - 1]])
        for p in range(K - 1):
            uses = [og[0][p]]
            for k in range(p + 1, K):
                if ("a", k, p) not in fixed_zero: uses.append(a[k][N + p])
                if ("b", k, p) not in fixed_zero: uses.append(b[k][N + p])
            s.add_clause(uses)

    def add_and(u, v, w):
        s.add_clause([-u, -v, w])
        s.add_clause([u, -w])
        s.add_clause([v, -w])

    for r in range(R):
        xr = X_rows[r]
        yr = Y_rows[r]
        ones_x = [j for j in range(N) if xr[j]]
        g_r = []
        for k in range(K):
            L_rk = new_var()
            R_rk = new_var()
            g_rk = new_var()
            l_xor = [L_rk, ac[k]] + [a[k][j] for j in ones_x]
            r_xor = [R_rk, bc[k]] + [b[k][j] for j in ones_x]
            for p in range(k):
                if ("a", k, p) not in fixed_zero:
                    pa = new_var()
                    add_and(a[k][N + p], g_r[p], pa)
                    l_xor.append(pa)
                if ("b", k, p) not in fixed_zero:
                    pb = new_var()
                    add_and(b[k][N + p], g_r[p], pb)
                    r_xor.append(pb)
            s.add_xor_clause(l_xor, False)
            s.add_xor_clause(r_xor, False)
            add_and(L_rk, R_rk, g_rk)
            g_r.append(g_rk)
        for m in range(M):
            o_xor = [oc[m]] + [ox[m][j] for j in ones_x]
            for k in range(K):
                pg = new_var()
                add_and(og[m][k], g_r[k], pg)
                o_xor.append(pg)
            s.add_xor_clause(o_xor, bool(yr[m]))

    sat, sol = s.solve()
    dt = time.time() - t0
    if sat is True:
        def val(v): return 1 if sol[v] else 0
        gates = []
        for k in range(K):
            gates.append((val(ac[k]), [val(a[k][j]) for j in range(N + k)],
                          val(bc[k]), [val(b[k][j]) for j in range(N + k)]))
        outs = [(val(oc[m]), [val(ox[m][j]) for j in range(N)], [val(og[m][k]) for k in range(K)])
                for m in range(M)]
        for r in range(R):
            xr = X_rows[r]
            gvals = []
            for k in range(K):
                ac_v, av, bc_v, bv = gates[k]
                lv = ac_v; rv = bc_v
                for j in range(N):
                    if av[j]: lv ^= xr[j]
                    if bv[j]: rv ^= xr[j]
                for p in range(k):
                    if av[N + p]: lv ^= gvals[p]
                    if bv[N + p]: rv ^= gvals[p]
                gvals.append(lv & rv)
            for m in range(M):
                oc_v, oxv, ogv = outs[m]
                v = oc_v
                for j in range(N):
                    if oxv[j]: v ^= xr[j]
                for k in range(K):
                    if ogv[k]: v ^= gvals[k]
                assert v == Y_rows[r][m], f"VERIFY FAIL row={r} out={m}"
        def fmt_lin(c, vec, en):
            ts = (["1"] if c else []) + [en[i] for i, bit in enumerate(vec) if bit]
            return " ^ ".join(ts) if ts else "0"
        desc = []
        for k in range(K):
            ac_v, av, bc_v, bv = gates[k]
            en = var_names + [f"g{p}" for p in range(k)]
            desc.append(f"  g{k} = ({fmt_lin(ac_v, av, en)}) & ({fmt_lin(bc_v, bv, en)})")
        en_all = var_names + [f"g{p}" for p in range(K)]
        for m in range(M):
            oc_v, oxv, ogv = outs[m]
            desc.append(f"  {out_names[m]} = {fmt_lin(oc_v, oxv + ogv, en_all)}")
        return "SAT", dt, "\n".join(desc), (gates, outs)
    elif sat is False:
        return "UNSAT", dt, "", None
    else:
        return "TOUT", dt, "", None

# ---------------------------------------------------------------------------
# Exact 3.13M vectorized simulator WITH CSWAP!
# ---------------------------------------------------------------------------
N_IN = 3133452
W = (N_IN + 63) // 64
t_sim0 = time.time()
xs = np.arange(1, N_IN + 1, dtype=np.uint32)
xs_pad = np.zeros(W * 64, dtype=np.uint32)
xs_pad[:N_IN] = xs
xs_2d = xs_pad.reshape(W, 64)
bit_shifts = (np.uint64(1) << np.arange(64, dtype=np.uint64))
valid_mask = np.full(W, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)
rem = N_IN % 64
if rem:
    valid_mask[-1] = (np.uint64(1) << np.uint64(rem)) - np.uint64(1)

st = [np.zeros(W, dtype=np.uint64) for _ in range(36)]
for b in range(22):
    bits = ((xs_2d >> np.uint32(b)) & np.uint32(1)).astype(np.uint64)
    st[b] = np.bitwise_or.reduce(bits * bit_shifts, axis=1)

def step_lines(st, start_0, end_0):
    depth = 0
    for i in range(start_0, end_0):
        ps = lines[i].split()
        if not ps: continue
        op = ps[0]
        if op == "PUSH_CONDITION": depth += 1; continue
        if op == "POP_CONDITION": depth -= 1; continue
        if depth > 0: continue
        if op == "X":
            st[int(ps[1][1:])] ^= valid_mask
        elif op == "CX":
            st[int(ps[2][1:])] ^= st[int(ps[1][1:])]
        elif op == "CCX":
            st[int(ps[3][1:])] ^= (st[int(ps[1][1:])] & st[int(ps[2][1:])])
        elif op == "CSWAP":
            c, a, b = int(ps[1][1:]), int(ps[2][1:]), int(ps[3][1:])
            diff = (st[a] ^ st[b]) & st[c]
            st[a] ^= diff
            st[b] ^= diff
        elif op == "SWAP":
            a, b = int(ps[1][1:]), int(ps[2][1:])
            st[a], st[b] = st[b].copy(), st[a].copy()
        elif op == "HMR":
            st[int(ps[1][1:])].fill(0)

def get_reach(st, qlist):
    pat = np.zeros(N_IN, dtype=np.uint32)
    for idx, q in enumerate(qlist):
        b = np.unpackbits(st[q].view(np.uint8), bitorder='little')[:N_IN]
        pat |= (b.astype(np.uint32) << np.uint32(idx))
    return [int(u) for u in np.unique(pat)]

def sim_small(seg, init_bits, qlist):
    s0 = {q: 0 for q in range(36)}
    for q, v in zip(qlist, init_bits): s0[q] = v
    for l in seg:
        ps = l.split()
        if not ps: continue
        op = ps[0]
        if op == "X": s0[int(ps[1][1:])] ^= 1
        elif op == "CX": s0[int(ps[2][1:])] ^= s0[int(ps[1][1:])]
        elif op == "CCX": s0[int(ps[3][1:])] ^= (s0[int(ps[1][1:])] & s0[int(ps[2][1:])])
        elif op == "CSWAP":
            c, a, b = int(ps[1][1:]), int(ps[2][1:]), int(ps[3][1:])
            if s0[c]: s0[a], s0[b] = s0[b], s0[a]
        elif op == "SWAP":
            a, b = int(ps[1][1:]), int(ps[2][1:])
            s0[a], s0[b] = s0[b], s0[a]
        elif op == "HMR": s0[int(ps[1][1:])] = 0
    return s0

# Simulate L0 -> L897 -> L6878 -> L9070 -> L9084 (ZERO conditional gates in L0..L11077!)
step_lines(st, 0, 897)
reach_897 = get_reach(st, [16,17,18,19,20,21])
print(f"L897 reach q16..21: {len(reach_897)}/64 (exact dom49: {reach_897 == [0]+list(range(16,64))})", flush=True)

step_lines(st, 897, 6878)
q6_ho = [17,18,19,20,21,34]
reach_6878 = get_reach(st, q6_ho)
print(f"L6878 reach q17..21,34: {len(reach_6878)}/64", flush=True)

step_lines(st, 6878, 9070)
reach_9070 = get_reach(st, q6_ho)
print(f"L9070 reach q17..21,34: {len(reach_9070)}/64", flush=True)

step_lines(st, 9070, 9084)
q7_9084 = [17,18,19,20,21,22,34]
reach_9084 = get_reach(st, q7_9084)
print(f"L9084 reach q17..22,34: {len(reach_9084)}/128 (sim done in {time.time()-t_sim0:.2f}s)", flush=True)

# ===========================================================================
# TEST A: 02c_HO1 [6878..6949] (4 -> 3 CCX, 47 rows, 6 vars -> 1 output, hext=0!!)
# Split by exact DAG topology for K=3 (EXHAUSTIVE over ALL K=3 circuits!):
#   1. Depth-1 (sum of 3 quadratics): a[1][6]=b[1][6]=a[2][6]=b[2][6]=a[2][7]=b[2][7]=0
#   2. Depth-2 parallel (g0,g1 indep -> g2 uses g0,g1): a[1][6]=b[1][6]=0
#   3. Depth-3 chain (g1 uses g0 on L1, i.e. a[1][6]=1, b[1][6]=0 -> g2 arbitrary!)
#   4. Depth-3 chain-both (a[1][6]=1, b[1][6]=1 -> redundant since (X^g0)&(Y^g0) = X&Y ^ g0&(1^X^Y), covered by (3)!)
# Wait: (X^g0)&(Y^g0) = g0&(1^X^Y) ^ X&Y, which uses g0 on BOTH sides; wait: is (X^g0)&(Y^g0) equivalent to (X'^g0)&Y'?
# Only when X&Y is separately available! So test ALL 3 cases:
#   Case 1 (g1 indep of g0): a[1][6]=0, b[1][6]=0  (includes Depth-1 & Depth-2!)
#   Case 2 (g1 uses g0 on 1 side): a[1][6]=1, b[1][6]=0
#   Case 3 (g1 uses g0 on both sides): a[1][6]=1, b[1][6]=1
# ===========================================================================
print("\n" + "="*70, flush=True)
print(f"TEST A: 02c_HO1 [6878..6949] q24_delta ({len(reach_6878)} rows, 6->1, curr=4 CCX -> K=3!)", flush=True)
print("="*70, flush=True)
X_ho = [[(m >> i) & 1 for i in range(6)] for m in reach_6878]
Y_ho = [[sim_small(lines[6878:6949], [(m >> i) & 1 for i in range(6)], q6_ho)[24]] for m in reach_6878]

# Sanity check K=4 with depth-2 (must be SAT in <1s?):
st_san, dt, desc, _ = solve_mc_cms(
    X_ho, Y_ho, K=4, var_names=[f"q{q}" for q in q6_ho], out_names=["q24_delta"],
    timeout_s=15.0,
    force_dag=[("a",1,0,0),("b",1,0,0),("a",2,0,0),("b",2,0,0),("a",2,1,0),("b",2,1,0)],
    single_out_pruning=True
)
print(f"  [Sanity] HO1 K=4 (g0,g1,g2 indep -> g3): {st_san} ({dt:.2f}s)", flush=True)

for cname, dag, tlim in [
    ("K=3 Depth-1 (3 quad)", [("a",1,0,0),("b",1,0,0),("a",2,0,0),("b",2,0,0),("a",2,1,0),("b",2,1,0)], 30.0),
    ("K=3 Depth-2 (g0,g1->g2)", [("a",1,0,0),("b",1,0,0)], 90.0),
    ("K=3 Depth-3 (g0->L1->g2)", [("a",1,0,1),("b",1,0,0)], 90.0),
    ("K=3 Depth-3 (g0->L1&R1->g2)", [("a",1,0,1),("b",1,0,1)], 90.0),
]:
    stat, dt, desc, _ = solve_mc_cms(
        X_ho, Y_ho, K=3, var_names=[f"q{q}" for q in q6_ho], out_names=["q24_delta"],
        timeout_s=tlim, force_dag=dag, single_out_pruning=True
    )
    print(f"  [TARGET] HO1 [6878..6949] {cname}: {stat} ({dt:.2f}s)", flush=True)
    if stat == "SAT":
        print(f"  *** BREAKTHROUGH HIT: HO1 [6878..6949] 4->3 CCX (-1.00 TE = -36 COST)!! ***\n" + desc, flush=True)
        break

# ===========================================================================
# TEST B: 03_Div2 [9084..9134) (4->3 CCX, 47 rows, r_nl=2) & [9070..9134) (5->4 CCX, 47 rows, r_nl=2)
# ===========================================================================
print("\n" + "="*70, flush=True)
print("TEST B: 03_Div2 [9084..9134) (4->3) & [9070..9134) (5->4), 47 rows!", flush=True)
print("="*70, flush=True)
for label, a, b, qin, reach_p, K, tlim in [
    ("Div2_9084_9134", 9084, 9134, q7_9084, reach_9084, 3, 90.0),
    ("Div2_9070_9134", 9070, 9134, q6_ho,   reach_9070, 4, 120.0),
]:
    X_w = [[(m >> i) & 1 for i in range(len(qin))] for m in reach_p]
    outs_q = [21, 22, 27, 34]
    Y_all = [[sim_small(lines[a:b], [(m >> i) & 1 for i in range(len(qin))], qin)[q] for q in outs_q]
             for m in reach_p]
    # Keep ONLY nonlinear outputs!
    A_mat = np.array([[1] + row for row in X_w], dtype=np.uint8)
    nl_q = []
    for oi, q in enumerate(outs_q):
        yc = np.array([row[oi] for row in Y_all], dtype=np.uint8)
        M_aug = np.hstack([A_mat, yc[:, None]]).copy()
        Rm, Cm = M_aug.shape; rp = 0
        for c in range(Cm - 1):
            piv = next((rr for rr in range(rp, Rm) if M_aug[rr, c]), None)
            if piv is None: continue
            if piv != rp: M_aug[[rp, piv]] = M_aug[[piv, rp]]
            mask = M_aug[:, c].astype(bool); mask[rp] = False
            M_aug[mask] ^= M_aug[rp]
            rp += 1
        if np.any(M_aug[rp:, -1]):
            nl_q.append((oi, q))
    Y_nl = [[row[oi] for oi, _ in nl_q] for row in Y_all]
    print(f"  {label}: |R|={len(qin)}, reach={len(reach_p)}, nl_outs={[q for _,q in nl_q]}, testing K={K}...", flush=True)
    stat, dt, desc, _ = solve_mc_cms(
        X_w, Y_nl, K=K, var_names=[f"q{q}" for q in qin],
        out_names=[f"o{q}" for _, q in nl_q], timeout_s=tlim
    )
    print(f"  [TARGET] {label} K={K}: {stat} ({dt:.2f}s)", flush=True)
    if stat == "SAT":
        print(f"  *** BREAKTHROUGH HIT: {label} K={K}!! ***\n" + desc, flush=True)

print("\nDONE V2!", flush=True)
'''

OUT_SCRIPT.write_text(BODY.replace("__KMX_B64__", b64))
print(f"Wrote {OUT_SCRIPT} ({OUT_SCRIPT.stat().st_size} bytes)")
