#!/usr/bin/env python3
"""Pack CryptoMiniSat 5 (native XOR) hot-window cracker for Colab inv_ho1."""
import base64
import pathlib
import zlib

KMX_PATH = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/artifacts/"
    "20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
)
OUT_SCRIPT = pathlib.Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt/experiments/"
    "invsqrt/20261203_fwd_reach/run_cms_hot_colab.py"
)

raw = KMX_PATH.read_bytes()
b64 = base64.b64encode(zlib.compress(raw, 9)).decode("ascii")

BODY = r'''#!/usr/bin/env python3
"""CryptoMiniSat 5 (native add_xor_clause) synthesis on hottest forward & inverse windows."""
import base64, json, subprocess, sys, time, zlib
import numpy as np

try:
    import pycryptosat
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"])
    import pycryptosat

KMX_B64 = "__KMX_B64__"
lines = zlib.decompress(base64.b64decode(KMX_B64)).decode("ascii").splitlines()
print(f"Loaded {len(lines)} lines from invsqrt_joint_m8015625.kmx", flush=True)

# ---------------------------------------------------------------------------
# 1. Native-XOR CryptoMiniSat 5 Multiplicative Complexity (MC) solver
# ---------------------------------------------------------------------------
def solve_mc_cms(X_rows, Y_rows, K, var_names=None, out_names=None, timeout_s=60.0,
                 max_restarts=None, require_linear_indep=False):
    """
    Find K sequential AND gates g_0..g_{K-1} over F_2:
      L_k = ac_k ^ sum_{j<N} a_{k,j} x_j ^ sum_{p<k} a_{k,N+p} g_p
      R_k = bc_k ^ sum_{j<N} b_{k,j} x_j ^ sum_{p<k} b_{k,N+p} g_p
      g_k = L_k & R_k
    such that for every output m=0..M-1 and every row r=0..R-1:
      Y[r][m] == oc_m ^ sum_{j<N} ox_{m,j} x_j ^ sum_{k<K} og_{m,k} g_k
    Uses CryptoMiniSat 5 native add_xor_clause (Gaussian elimination)!
    """
    t0 = time.time()
    R = len(X_rows)
    N = len(X_rows[0])
    M = len(Y_rows[0])
    if var_names is None:
        var_names = [f"x{i}" for i in range(N)]
    if out_names is None:
        out_names = [f"y{i}" for i in range(M)]

    nv = [0]
    def new_var():
        nv[0] += 1
        return nv[0]

    # Allocate circuit parameter vars
    ac = [new_var() for _ in range(K)]
    bc = [new_var() for _ in range(K)]
    a = [[new_var() for _ in range(N + k)] for k in range(K)]
    b = [[new_var() for _ in range(N + k)] for k in range(K)]
    oc = [new_var() for _ in range(M)]
    ox = [[new_var() for _ in range(N)] for _ in range(M)]
    og = [[new_var() for _ in range(K)] for _ in range(M)]

    s = pycryptosat.Solver(threads=2, time_limit=timeout_s)

    def add_and(u, v, w):
        # w == u & v
        s.add_clause([-u, -v, w])
        s.add_clause([u, -w])
        s.add_clause([v, -w])

    # Per-row evaluation
    for r in range(R):
        xr = X_rows[r]
        yr = Y_rows[r]
        ones_x = [j for j in range(N) if xr[j]]
        g_r = []
        for k in range(K):
            L_rk = new_var()
            R_rk = new_var()
            g_rk = new_var()
            # L_rk = ac[k] ^ XOR_{j in ones_x} a[k][j] ^ XOR_{p<k} (a[k][N+p] & g_r[p])
            l_xor = [L_rk, ac[k]] + [a[k][j] for j in ones_x]
            r_xor = [R_rk, bc[k]] + [b[k][j] for j in ones_x]
            for p in range(k):
                pa = new_var()
                add_and(a[k][N + p], g_r[p], pa)
                l_xor.append(pa)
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
        # Decode and verify on ALL rows!
        def val(v): return 1 if sol[v] else 0
        gates = []
        for k in range(K):
            ac_v = val(ac[k])
            bc_v = val(bc[k])
            av = [val(a[k][j]) for j in range(N + k)]
            bv = [val(b[k][j]) for j in range(N + k)]
            gates.append((ac_v, av, bc_v, bv))
        outs = []
        for m in range(M):
            outs.append((val(oc[m]), [val(ox[m][j]) for j in range(N)], [val(og[m][k]) for k in range(K)]))
        # Exact verification
        for r in range(R):
            xr = X_rows[r]
            gvals = []
            for k in range(K):
                ac_v, av, bc_v, bv = gates[k]
                lv = ac_v
                rv = bc_v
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
                assert v == Y_rows[r][m], f"Verification failed at row {r} out {m}"
        # Format nicely
        def fmt_lin(c, vec, ext_names):
            ts = (["1"] if c else []) + [ext_names[i] for i, bit in enumerate(vec) if bit]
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
# 2. Vectorized simulator across ALL 3,133,452 inputs (up to any line)
# ---------------------------------------------------------------------------
def parse_ops(line_list):
    ops = []
    for idx, l in enumerate(line_list):
        ps = l.split()
        if not ps: continue
        op = ps[0]
        if op == "X": ops.append((0, int(ps[1][1:]), -1, -1))
        elif op == "CX": ops.append((1, int(ps[1][1:]), int(ps[2][1:]), -1))
        elif op == "CCX": ops.append((2, int(ps[1][1:]), int(ps[2][1:]), int(ps[3][1:])))
        elif op == "SWAP": ops.append((3, int(ps[1][1:]), int(ps[2][1:]), -1))
        elif op == "HMR": ops.append((4, int(ps[1][1:]), -1, -1))
        # ignore Z, CZ, CCZ, Z_POW, NEG, BIT_*, PUSH/POP_CONDITION (check conditional CCX!)
        elif op in ("PUSH_CONDITION", "POP_CONDITION"):
            ops.append((5 if op == "PUSH_CONDITION" else 6, -1, -1, -1))
    return ops

# Build exact packed bit-vectors for ALL x in 1..3133452 (word-packed uint64, 48961 words!)
N_IN = 3133452
W = (N_IN + 63) // 64
print(f"Building packed bitvectors for {N_IN} inputs ({W} uint64 words)...", flush=True)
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

def init_state():
    st = [np.zeros(W, dtype=np.uint64) for _ in range(36)]
    for b in range(22):
        bits = ((xs_2d >> np.uint32(b)) & np.uint32(1)).astype(np.uint64)
        st[b] = np.bitwise_or.reduce(bits * bit_shifts, axis=1)
    return st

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
            q = int(ps[1][1:])
            st[q] ^= valid_mask
        elif op == "CX":
            c, t = int(ps[1][1:]), int(ps[2][1:])
            st[t] ^= st[c]
        elif op == "CCX":
            c1, c2, t = int(ps[1][1:]), int(ps[2][1:]), int(ps[3][1:])
            st[t] ^= (st[c1] & st[c2])
        elif op == "SWAP":
            a, b = int(ps[1][1:]), int(ps[2][1:])
            st[a], st[b] = st[b].copy(), st[a].copy()
        elif op == "HMR":
            q = int(ps[1][1:])
            st[q].fill(0)

def get_reachable_patterns(st, qlist):
    # Pack len(qlist) bits per input into uint32 and take unique!
    k = len(qlist)
    assert k <= 16
    # Unpack words -> bit arrays of length W*64, take [:N_IN]
    pat = np.zeros(N_IN, dtype=np.uint32)
    for idx, q in enumerate(qlist):
        # unpack 64 bits per word
        w = st[q]
        # fast unpack via view(uint8) + unpackbits(..., bitorder='little')
        b = np.unpackbits(w.view(np.uint8), bitorder='little')[:N_IN]
        pat |= (b.astype(np.uint32) << np.uint32(idx))
    uniq = np.unique(pat)
    return [int(u) for u in uniq]

def sim_small(seg, init_bits, qlist):
    st = {q: 0 for q in range(36)}
    for q, v in zip(qlist, init_bits): st[q] = v
    for l in seg:
        ps = l.split()
        if not ps: continue
        op = ps[0]
        if op == "X": st[int(ps[1][1:])] ^= 1
        elif op == "CX": st[int(ps[2][1:])] ^= st[int(ps[1][1:])]
        elif op == "CCX": st[int(ps[3][1:])] ^= (st[int(ps[1][1:])] & st[int(ps[2][1:])])
        elif op == "SWAP":
            a, b = int(ps[1][1:]), int(ps[2][1:])
            st[a], st[b] = st[b], st[a]
        elif op == "HMR": st[int(ps[1][1:])] = 0
    return st

# ===========================================================================
# TEST 1: 01b_FwdUisqrt S1+S2 (L898..L988, 5.00 TE -> 4.00 TE!!)
# ===========================================================================
print("\n" + "="*70, flush=True)
print("TEST 1: 01b_FwdUisqrt S1+S2 (L898..L988, curr=5.00 TE)", flush=True)
print("="*70, flush=True)
dom49 = [0] + list(range(16, 64))
q6_u = [16, 17, 18, 19, 20, 21]
X_u49 = [[(m >> i) & 1 for i in range(6)] for m in dom49]
Y_u49_all = []
Y_u49_nl = []
for m in dom49:
    st = sim_small(lines[897:988], [(m >> i) & 1 for i in range(6)], q6_u)
    Y_u49_all.append([st[q] for q in q6_u])
    Y_u49_nl.append([st[18], st[19], st[20], st[21]])

# Sanity check K=5 first (must be SAT!)
st_k5, dt, desc, _ = solve_mc_cms(X_u49, Y_u49_nl, K=5,
                                  var_names=[f"q{q}" for q in q6_u],
                                  out_names=["o18","o19","o20","o21"], timeout_s=15.0)
print(f"  [Sanity] S1+S2 K=5: {st_k5} ({dt:.2f}s)", flush=True)

# NOW TEST K=4!!
st_k4, dt, desc, _ = solve_mc_cms(X_u49, Y_u49_nl, K=4,
                                  var_names=[f"q{q}" for q in q6_u],
                                  out_names=["o18","o19","o20","o21"], timeout_s=60.0)
print(f"  [TARGET] S1+S2 K=4 (49 rows, 6->4 nl): {st_k4} ({dt:.2f}s)", flush=True)
if st_k4 == "SAT":
    print("  *** BREAKTHROUGH HIT: 01b_FwdUisqrt S1+S2 K=4!! ***\n" + desc, flush=True)

# Also test 5-var core (c2, q18, q19, q20, q21) -> (s3, s4, o5) at K=3 (1+3 = 4.00 TE!)
rows25 = {}
for m in dom49:
    q16,q17,q18,q19,q20,q21 = [(m>>i)&1 for i in range(6)]
    c2 = q16 | q17
    o5 = 1 if 16 <= m <= 35 else 0
    om5 = (m + (7 if o5 else 15)) % 32
    s3 = (om5 >> 3) & 1
    s4 = (om5 >> 4) & 1
    rows25[(c2,q18,q19,q20,q21)] = (s3, s4, o5)
X25 = [list(k) for k in sorted(rows25)]
Y25 = [list(rows25[k]) for k in sorted(rows25)]
st_25, dt, desc, _ = solve_mc_cms(X25, Y25, K=3,
                                  var_names=["c2","q18","q19","q20","q21"],
                                  out_names=["s3","s4","o5"], timeout_s=45.0)
print(f"  [TARGET] S1+S2 5-var core K=3 (25 rows -> 1+3=4 CCX): {st_25} ({dt:.2f}s)", flush=True)
if st_25 == "SAT":
    print("  *** BREAKTHROUGH HIT: S1+S2 5-var core K=3!! ***\n" + desc, flush=True)

# Also check if ANY 3 of the 4 outputs (o18,o19,o20,o21) can be done in K=3 (leaving 1 output for 0.5 CCZ? No, we need all 4!)
# Also test inverse 07a_InvUisqrt inv(S2+S1) (om -> m) at K=4 (verify it IS SAT at K=4 -> inspect if in-place!)
X_inv49 = Y_u49_all
Y_inv49_nl = [[(m >> i) & 1 for i in range(2, 6)] for m in dom49]
st_i4, dt, desc, _ = solve_mc_cms(X_inv49, Y_inv49_nl, K=4,
                                  var_names=[f"o{q}" for q in q6_u],
                                  out_names=["m18","m19","m20","m21"], timeout_s=30.0)
print(f"  [Check] inv(S2+S1) om->m K=4: {st_i4} ({dt:.2f}s)", flush=True)
if st_i4 == "SAT":
    print(desc, flush=True)

# ===========================================================================
# Extract exact 3.13M reachable states at L6878, L9070, L25908, L25914!
# ===========================================================================
print("\nRunning 3.13M-input vectorized sim to extract exact care tables...", flush=True)
st = init_state()
# Checkpoint 1: L897 (verify S1+S2 care set == dom49!)
step_lines(st, 0, 897)
reach_897 = get_reachable_patterns(st, q6_u)
print(f"  L897 reach on q16..q21: {len(reach_897)} states (matches dom49: {reach_897 == dom49})", flush=True)

# Checkpoint 2: L6878 (02c_HO1 Block 4 [6878..6949], 4 CCXs!)
step_lines(st, 897, 6878)
q6_ho = [17, 18, 19, 20, 21, 34]
reach_6878 = get_reachable_patterns(st, q6_ho)
print(f"  L6878 reach on q17..q21,q34: {len(reach_6878)}/64 states", flush=True)

# Checkpoint 3: L9070 (03_Div2 end [9070..9139], 5-6 CCXs!)
step_lines(st, 6878, 9070)
q6_d2 = [17, 18, 19, 20, 21, 34]
reach_9070 = get_reachable_patterns(st, q6_d2)
print(f"  L9070 reach on q17..q21,q34: {len(reach_9070)}/64 states", flush=True)

# Checkpoint 4: L25908 & L25914 (06_InvDiv1 [25908..25984], 5 CCXs, hext=0!)
step_lines(st, 9070, 25908)
q_25908 = [19, 20, 21, 22, 25, 31, 34] # check exact R_W below!
# Actually determine R_W dynamically for [25908..25984) and [25914..25984)
def get_RW(a, b):
    reads = set(); written = set()
    for i in range(a, b):
        ps = lines[i].split()
        if not ps: continue
        op = ps[0]
        if op == "X":
            q = int(ps[1][1:])
            if q not in written: reads.add(q)
            written.add(q)
        elif op == "CX":
            c, t = int(ps[1][1:]), int(ps[2][1:])
            if c not in written: reads.add(c)
            if t not in written: reads.add(t)
            written.add(t)
        elif op == "CCX":
            c1, c2, t = int(ps[1][1:]), int(ps[2][1:]), int(ps[3][1:])
            for q in (c1, c2, t):
                if q not in written: reads.add(q)
            written.add(t)
        elif op == "HMR":
            q = int(ps[1][1:])
            if q not in written: reads.add(q)
            written.add(q)
    return sorted(reads), sorted(written)

rw_25908, wr_25908 = get_RW(25908, 25984)
# filter out qubits that are always 0 at 25908
rw_25908_nz = [q for q in rw_25908 if np.any(st[q])]
reach_25908 = get_reachable_patterns(st, rw_25908_nz)
print(f"  L25908 R_W_nz={rw_25908_nz}, reach={len(reach_25908)}/{1<<len(rw_25908_nz)}", flush=True)

step_lines(st, 25908, 25914)
rw_25914, wr_25914 = get_RW(25914, 25984)
rw_25914_nz = [q for q in rw_25914 if np.any(st[q])]
reach_25914 = get_reachable_patterns(st, rw_25914_nz)
print(f"  L25914 R_W_nz={rw_25914_nz}, reach={len(reach_25914)}/{1<<len(rw_25914_nz)} (sim done in {time.time()-t_sim0:.2f}s)", flush=True)

# ===========================================================================
# TEST 2: 02c_HO1 [6878..6949] (4 CCX -> 3 CCX! Single 6-var output, <=47 rows!)
# ===========================================================================
print("\n" + "="*70, flush=True)
print(f"TEST 2: 02c_HO1 [6878..6949] q24_delta ({len(reach_6878)} rows, 6 vars -> 1 bit, curr=4 CCX)", flush=True)
print("="*70, flush=True)
X_ho = [[(m >> i) & 1 for i in range(6)] for m in reach_6878]
Y_ho = []
for m in reach_6878:
    s_out = sim_small(lines[6878:6949], [(m >> i) & 1 for i in range(6)], q6_ho)
    Y_ho.append([s_out[24]])
for K in (2, 3):
    stat, dt, desc, _ = solve_mc_cms(X_ho, Y_ho, K=K,
                                     var_names=[f"q{q}" for q in q6_ho],
                                     out_names=["q24_delta"], timeout_s=60.0)
    print(f"  [TARGET] HO1 [6878..6949] K={K}: {stat} ({dt:.2f}s)", flush=True)
    if stat == "SAT":
        print(f"  *** BREAKTHROUGH HIT: HO1 [6878..6949] 4-> {K} CCX (-{4-K}.00 TE = -{(4-K)*36} COST)!! ***\n" + desc, flush=True)
        break

# ===========================================================================
# TEST 3: 03_Div2 [9070..9134) (5->4 CCX) and [9070..9139) (6->5 CCX), 47 rows!
# ===========================================================================
print("\n" + "="*70, flush=True)
print(f"TEST 3: 03_Div2 [9070..9134) & [9070..9139) ({len(reach_9070)} rows, 6 vars)", flush=True)
print("="*70, flush=True)
for a, b, wlen, K in [(9070, 9134, 5, 4), (9070, 9139, 6, 5)]:
    X_d2 = [[(m >> i) & 1 for i in range(6)] for m in reach_9070]
    outs_q = [21, 22, 27, 34]
    Y_d2 = []
    for m in reach_9070:
        s_out = sim_small(lines[a:b], [(m >> i) & 1 for i in range(6)], q6_d2)
        Y_d2.append([s_out[q] for q in outs_q])
    # Filter non-linear outputs only!
    stat, dt, desc, _ = solve_mc_cms(X_d2, Y_d2, K=K,
                                     var_names=[f"q{q}" for q in q6_d2],
                                     out_names=[f"o{q}" for q in outs_q], timeout_s=90.0)
    print(f"  [TARGET] Div2 [{a}..{b}) wlen={wlen}->K={K}: {stat} ({dt:.2f}s)", flush=True)
    if stat == "SAT":
        print(f"  *** HIT: Div2 [{a}..{b}) {wlen}->{K} CCX!! ***\n" + desc, flush=True)

# ===========================================================================
# TEST 4: 06_InvDiv1 [25914..25984) (4->3 CCX) & [25908..25984) (5->4 CCX), hext=0!
# ===========================================================================
print("\n" + "="*70, flush=True)
print("TEST 4: 06_InvDiv1 [25914..25984) (4->3) & [25908..25984) (5->4), hext=0!", flush=True)
print("="*70, flush=True)
for label, a, b, rw_nz, reach_pats, wlen, K in [
    ("InvDiv1_25914", 25914, 25984, rw_25914_nz, reach_25914, 4, 3),
    ("InvDiv1_25908", 25908, 25984, rw_25908_nz, reach_25908, 5, 4),
]:
    # Find live modified outputs
    _, wr = get_RW(a, b)
    X_w = [[(m >> i) & 1 for i in range(len(rw_nz))] for m in reach_pats]
    # Keep outputs that are non-constant/nonlinear (actually test all written non-zero outputs!)
    Y_full = []
    for m in reach_pats:
        s_out = sim_small(lines[a:b], [(m >> i) & 1 for i in range(len(rw_nz))], rw_nz)
        Y_full.append([s_out[q] for q in wr])
    # Filter out outputs that are identically 0 or affine in X_w!
    # Quick GF(2) check for affine outputs
    A_mat = np.array([[1] + row for row in X_w], dtype=np.uint8)
    nl_idx = []
    for oi, q in enumerate(wr):
        y_col = np.array([row[oi] for row in Y_full], dtype=np.uint8)
        # Check if y_col in colspace(A_mat) over GF(2)
        M_aug = np.hstack([A_mat, y_col[:, None]]).copy()
        R_m, C_m = M_aug.shape
        r_piv = 0
        for c in range(C_m - 1):
            piv = None
            for rr in range(r_piv, R_m):
                if M_aug[rr, c]: piv = rr; break
            if piv is None: continue
            if piv != r_piv: M_aug[[r_piv, piv]] = M_aug[[piv, r_piv]]
            mask = M_aug[:, c].astype(bool); mask[r_piv] = False
            M_aug[mask] ^= M_aug[r_piv]
            r_piv += 1
        in_span = not np.any(M_aug[r_piv:, -1])
        if not in_span:
            nl_idx.append((oi, q))
    Y_nl = [[row[oi] for oi, _ in nl_idx] for row in Y_full]
    out_q = [q for _, q in nl_idx]
    print(f"  {label} [{a}..{b}): |R|={len(rw_nz)}, reach={len(reach_pats)}, nl_outs={out_q}, testing K={K}...", flush=True)
    stat, dt, desc, _ = solve_mc_cms(X_w, Y_nl, K=K,
                                     var_names=[f"q{q}" for q in rw_nz],
                                     out_names=[f"o{q}" for q in out_q], timeout_s=90.0)
    print(f"  [TARGET] {label} {wlen}->K={K}: {stat} ({dt:.2f}s)", flush=True)
    if stat == "SAT":
        print(f"  *** BREAKTHROUGH HIT: {label} {wlen}->{K} CCX!! ***\n" + desc, flush=True)

print("\nALL HOT-WINDOW CMS TESTS COMPLETE!", flush=True)
'''

OUT_SCRIPT.write_text(BODY.replace("__KMX_B64__", b64))
print(f"Wrote {OUT_SCRIPT} ({OUT_SCRIPT.stat().st_size} bytes)")
