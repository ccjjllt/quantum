#!/usr/bin/env python3
"""Pack and push private 4-core Kaggle CPU kernel:
   ccjjllt/qcc-inv-wave15-cpu-20261203

Synthesizes minimal CSWAP+GL(n,F2) circuits for the L34112..34379 28-CSWAP barrel uncomputation:
  - Worker 0: b4 (4 wires {4,6,8,10}, curr=4 -> K=3) & b02 (2 wires + q35=0, curr=3 -> K=2)
  - Worker 1: b12 (4 wires {12,14,16,18} + q35=0, curr=7 -> K=4,5,6 with linear controls AND arbitrary 5-state controls)
  - Worker 2: joint 10-wire {0,2,4,6,8,10,12,14,16,18} + q35=0 (curr=14 -> K=10,11,12,13)
  - Worker 3: P4_7rot k=9 (with tighter row-canonical symbreak) & s678_reach K=5 (exact 2-ancilla schedule search)
"""
import base64
import gzip
import json
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
ARTS = ROOT / "artifacts"
KDIR = ARTS / "20261203_wave15_cpu/kaggle_wave15_cpu"
ODIR = ARTS / "20261203_wave15_cpu/kaggle_wave15_cpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

ho_care_b64 = base64.b64encode(gzip.compress((ARTS / "20261202_joint_row_audit/kaggle_ho_q35_synth_out/ho_care_base.json").read_bytes(), 9)).decode("ascii")
cs28_audit_b64 = base64.b64encode(gzip.compress((ARTS / "20261203_wave14_cpu/kaggle_wave14_cpu_out/cs28_audit.json").read_bytes(), 9)).decode("ascii")

CSWAP_SOLVER_HELPER = r'''
import multiprocessing as mp, time
import pycryptosat

# Exact 11 reachable states at PC=34110 (q23 always 0 -> bits: 1, q25, q26, q28, q29, q31, q32, q33):
REACH_11 = [
    (2,   [1, 1,0,0,0,0,0,0]),
    (4,   [1, 0,1,0,0,0,0,0]),
    (56,  [1, 0,0,1,1,1,0,0]),
    (64,  [1, 0,0,0,0,0,1,0]),
    (68,  [1, 0,1,0,0,0,1,0]),
    (88,  [1, 0,0,1,1,0,1,0]),
    (128, [1, 0,0,0,0,0,0,1]),
    (132, [1, 0,1,0,0,0,0,1]),
    (168, [1, 0,0,1,0,1,0,1]),
    (192, [1, 0,0,0,0,0,1,1]),
    (200, [1, 0,0,1,0,0,1,1]),
]

def _solve_cswap_gl(label, n_data, n_anc, targets_per_group, group_of_11, K, linear_ctrl, allow_anc_dirty_linear, q_out):
    """
    Find K CSWAPs(0, 1) interleaved with GL(n, F2) invertible CX layers L_0..L_K (n = n_data + n_anc)
    such that starting from [I_{n_data}; 0_{n_anc x n_data}], for each unique target group g in 0..G-1:
      - output on data wires 0..n_data-1 equals targets_per_group[g] (n_data x n_data matrix, row i = output wire i mask)
      - output on ancilla wires n_data..n-1 equals a fixed (g-independent!) linear mask (all 0 if not allow_anc_dirty_linear)
      - if linear_ctrl=True, each swap control c[g][t] agrees with a single linear form alpha_t(st) across all 11 states!
    """
    t0 = time.time()
    n = n_data + n_anc
    G = len(targets_per_group)
    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(o, a, b): S.add_clause([-o, a]); S.add_clause([-o, b]); S.add_clause([o, -a, -b])
    def add_ite(sel, t_val, f_val, out):
        # out = sel ? t_val : f_val  <=> out = f_val ^ (sel & (t_val ^ f_val))
        d = new_var(); S.add_xor_clause([d, t_val, f_val], False)
        p = new_var(); add_and(p, sel, d)
        S.add_xor_clause([out, f_val, p], False)

    def make_gl():
        L = [[new_var() for _ in range(n)] for _ in range(n)]
        R = [[new_var() for _ in range(n)] for _ in range(n)]
        for i in range(n):
            for j in range(n):
                prods = []
                for m in range(n):
                    p = new_var(); add_and(p, L[i][m], R[m][j]); prods.append(p)
                S.add_xor_clause(prods, bool(i == j))
        return L, R

    Ls = []
    for t in range(K + 1):
        L, _ = make_gl()
        Ls.append(L)

    # Controls
    if linear_ctrl:
        alpha = [[new_var() for _ in range(8)] for _ in range(K)]
        ctrl_st = [[new_var() for _ in range(K)] for _ in range(len(REACH_11))]
        for si, (_, bits) in enumerate(REACH_11):
            for t in range(K):
                S.add_xor_clause([ctrl_st[si][t]] + [alpha[t][j] for j in range(8) if bits[j]], False)
        ctrl = [[new_var() for _ in range(K)] for _ in range(G)]
        for si in range(len(REACH_11)):
            g = group_of_11[si]
            for t in range(K):
                S.add_xor_clause([ctrl[g][t], ctrl_st[si][t]], False)
    else:
        ctrl = [[new_var() for _ in range(K)] for _ in range(G)]
        # WLOG fix group 0 (identity!) to have ctrl[0][t] = 0? Not forced if L_0 * ... * L_K = I, actually let solver choose freely!

    # Ancilla final mask (state-independent)
    if allow_anc_dirty_linear:
        anc_mask = [[new_var() for _ in range(n_data)] for _ in range(n_anc)]
    else:
        anc_mask = None

    # Propagate n x n_data state matrix for each group g!
    for g in range(G):
        # M[i][j] after L_0: since start is [I_{n_data}; 0], M_0[i][j] is literally L_0[i][j] (first n_data cols)!
        M = [[Ls[0][i][j] for j in range(n_data)] for i in range(n)]
        for t in range(K):
            # Swap wires 0 and 1 if ctrl[g][t]
            c = ctrl[g][t]
            M_sw = [M[i][:] for i in range(n)]
            M_sw[0] = []
            M_sw[1] = []
            for j in range(n_data):
                v0 = new_var(); add_ite(c, M[1][j], M[0][j], v0); M_sw[0].append(v0)
                v1 = new_var(); add_ite(c, M[0][j], M[1][j], v1); M_sw[1].append(v1)
            # Multiply by L_{t+1}: M_next[i][j] = XOR_m L_{t+1}[i][m] & M_sw[m][j]
            M_next = []
            L_nxt = Ls[t + 1]
            for i in range(n):
                row = []
                for j in range(n_data):
                    v = new_var()
                    ps = [v]
                    for m in range(n):
                        p = new_var(); add_and(p, L_nxt[i][m], M_sw[m][j]); ps.append(p)
                    S.add_xor_clause(ps, False)
                    row.append(v)
                M_next.append(row)
            M = M_next
        # Match data targets!
        tar = targets_per_group[g]
        for i in range(n_data):
            for j in range(n_data):
                bit_val = bool((tar[i] >> j) & 1)
                S.add_clause([M[i][j]] if bit_val else [-M[i][j]])
        # Match ancilla targets!
        for ai in range(n_anc):
            for j in range(n_data):
                if allow_anc_dirty_linear:
                    S.add_xor_clause([M[n_data + ai][j], anc_mask[ai][j]], False)
                else:
                    S.add_clause([-M[n_data + ai][j]])

    sat, sol = S.solve()
    dt = time.time() - t0
    if sat:
        out = [f"[SAT!!] {label} K={K} lin={linear_ctrl} anc_dirty={allow_anc_dirty_linear} SOLVED in {dt:.2f}s!!"]
        for t in range(K):
            L = [[1 if sol[Ls[t][i][j]] else 0 for j in range(n)] for i in range(n)]
            out.append(f"  L{t}: {L}")
            if linear_ctrl:
                bnames = ["1","q25","q26","q28","q29","q31","q32","q33"]
                cf = [bnames[j] for j in range(8) if sol[alpha[t][j]]]
                out.append(f"  CSWAP#{t}(0,1) if ({' ^ '.join(cf) or '0'})")
            else:
                cs = [int(bool(sol[ctrl[g][t]])) for g in range(G)]
                out.append(f"  CSWAP#{t}(0,1) ctrls={cs}")
        LK = [[1 if sol[Ls[K][i][j]] else 0 for j in range(n)] for i in range(n)]
        out.append(f"  L_end: {LK}")
        q_out.put(("SAT", "\n".join(out)))
    else:
        q_out.put(("UNSAT", f"[UNSAT] {label} K={K} lin={linear_ctrl} anc_dirty={allow_anc_dirty_linear} impossible in {dt:.2f}s"))

def run_cswap(label, nd, na, targs, grp, K, lin, dirty, to):
    q = mp.Queue()
    p = mp.Process(target=_solve_cswap_gl, args=(label, nd, na, targs, grp, K, lin, dirty, q))
    p.start(); p.join(to)
    if p.is_alive():
        p.terminate(); p.join(); print(f"  [TOUT] {label} K={K} lin={lin} dirty={dirty} @ {to}s", flush=True); return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st
'''

W0_SRC = f'''#!/usr/bin/env python3
"""Worker 0: Exact CSWAP+GL(n,F2) synthesis for b4 (curr=4 -> K=3) and b02 (curr=3 -> K=2)."""
{CSWAP_SOLVER_HELPER}

if __name__ == "__main__":
    # b4 groups across REACH_11:
    # st=2,4,56 -> grp 0 (I: 0001, 0010, 0100, 1000)
    # st=64,68,88 -> grp 1 (S: 0010, 0100, 1000, 0001)
    # st=128,132,168 -> grp 2 (S^2: 0100, 1000, 0001, 0010)
    # st=192,200 -> grp 3 (S^3: 1000, 0001, 0010, 0100)
    b4_targs = [
        [1, 2, 4, 8],
        [2, 4, 8, 1],
        [4, 8, 1, 2],
        [8, 1, 2, 4],
    ]
    b4_grp = [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3]
    print("=== W0a: b4 (curr=4 -> K=3) ===", flush=True)
    run_cswap("b4_0anc", 4, 0, b4_targs, b4_grp, 3, True, False, 60)
    run_cswap("b4_1anc", 4, 1, b4_targs, b4_grp, 3, True, False, 180)
    run_cswap("b4_1anc_arb", 4, 1, b4_targs, b4_grp, 3, False, False, 180)

    # b02 groups across REACH_11:
    # st=2,68,168,192 -> (0,0,0) -> ['01','10'] = [1, 2] -> grp 0
    # st=4,88,128 -> (1,0,1) -> ['10','11'] = [2, 3] -> grp 1
    # st=56,64,132,200 -> (0,1,1)/(1,1,0) -> ['11','01'] = [3, 1] -> grp 2
    b02_targs = [
        [1, 2],
        [2, 3],
        [3, 1],
    ]
    b02_grp = [0, 1, 2, 2, 0, 1, 1, 2, 0, 0, 2]
    print("\\n=== W0b: b02 (curr=3 -> K=2) ===", flush=True)
    run_cswap("b02_1anc_clean", 2, 1, b02_targs, b02_grp, 2, True, False, 60)
    run_cswap("b02_1anc_dirty", 2, 1, b02_targs, b02_grp, 2, True, True, 60)
    run_cswap("b02_1anc_arb_dirty", 2, 1, b02_targs, b02_grp, 2, False, True, 60)
    run_cswap("b02_2anc_clean", 2, 2, b02_targs, b02_grp, 2, True, False, 120)
'''

W1_SRC = f'''#!/usr/bin/env python3
"""Worker 1: Exact CSWAP+GL(5,F2) synthesis for b12 (curr=7 -> K=4,5,6)."""
{CSWAP_SOLVER_HELPER}

if __name__ == "__main__":
    # b12 groups across REACH_11:
    # st=2,88,132 -> I: [1, 2, 4, 8] -> grp 0
    # st=4,192    -> M1: ['1100','0100','0101','0110'] -> bit-order (q12=bit0..q18=bit3) -> [3, 2, 10, 6]? Wait check exact int!
    # Earlier print used bin(vec[q])[2:].zfill(4):
    # '1100'=12, '0100'=4, '0101'=5, '0110'=6
    # '1000'=8,  '1001'=9, '1010'=10, '1100'=12
    # '0011'=3,  '0101'=5, '1001'=9,  '0001'=1
    # '0110'=6,  '1010'=10,'0010'=2,  '0011'=3
    b12_targs = [
        [1, 2, 4, 8],     # 0: st=2,88,132
        [12, 4, 5, 6],    # 1: st=4,192
        [8, 9, 10, 12],   # 2: st=56,68
        [3, 5, 9, 1],     # 3: st=64,168
        [6, 10, 2, 3],    # 4: st=128,200
    ]
    # REACH_11 order: [2, 4, 56, 64, 68, 88, 128, 132, 168, 192, 200]
    b12_grp = [0, 1, 2, 3, 2, 0, 4, 0, 3, 1, 4]
    print("=== W1: b12 (5 matrices on 4 wires + q35=0, curr=7 -> K=4,5,6) ===", flush=True)
    for K in (4, 5, 6):
        st = run_cswap("b12_1anc_lin_clean", 4, 1, b12_targs, b12_grp, K, True, False, 240)
        if st == "SAT": break
        st = run_cswap("b12_1anc_lin_dirty", 4, 1, b12_targs, b12_grp, K, True, True, 240)
        if st == "SAT": break
        st = run_cswap("b12_1anc_arb_clean", 4, 1, b12_targs, b12_grp, K, False, False, 240)
        if st == "SAT": break
'''

W2_SRC = f'''#!/usr/bin/env python3
"""Worker 2: Joint 10-wire CSWAP+GL(11,F2) synthesis (curr=14 -> K=10,11,12,13) from cs28_audit.json."""
import base64, gzip, json
{CSWAP_SOLVER_HELPER}

CS28_B64 = "{cs28_audit_b64}"

if __name__ == "__main__":
    d = json.loads(gzip.decompress(base64.b64decode(CS28_B64)).decode("utf-8"))
    st_to_idx = {{st: i for i, (st, _) in enumerate(REACH_11)}}
    grp = [0] * len(REACH_11)
    targs = []
    for gi, um in enumerate(d["unique_maps"]):
        targs.append(um["mat"])
        for st, _ in um["states"]:
            grp[st_to_idx[st]] = gi
    print(f"=== W2: Joint 10-wire (curr=14 -> K=11,12,13, G={{len(targs)}}) ===", flush=True)
    for K in (11, 12, 13):
        st = run_cswap("joint10_1anc_lin", 10, 1, targs, grp, K, True, False, 480)
        if st == "SAT": break
'''

W3_SRC = r'''#!/usr/bin/env python3
"""Worker 3: 2-ancilla schedule search directly for s678_reach K=5/6 + P4_7rot 2-anc k=9 via pycryptosat."""
import base64, gzip, json, multiprocessing as mp, time
import numpy as np
import pycryptosat

# Check ONLY P4_7rot k=9 bilinear WITH stronger symbreak:
# Fix p_0..p_{k-1} ordered by output usage bitmask of (y0..y6) FIRST, PLUS c[0][t] <= ...?
# Actually: y0 = v*(a0^d0) has rank 1! What if we just check y0..y6 for k=9 fixing y0 to use p0 (either y0=p0 or y0=p0^p1)?
# Even cleaner: test BOTH (A) s678_reach K=5/6 in pycryptosat allowing 2 intermediate chained gates g_{K-2}, g_{K-1} (g0..g2 deg-2!)
HO_CARE_B64 = "__HO_CARE_B64__"

def load_s678():
    d = json.loads(gzip.decompress(base64.b64decode(HO_CARE_B64)).decode("utf-8"))
    rows = d["rows"]; N = len(rows)
    masks = np.array([r[0] for r in rows], dtype=np.uint32)
    J_exp = np.array([r[1] for r in rows], dtype=np.uint8)
    def bit(k): return ((masks >> k) & 1).astype(np.uint8)
    q2=bit(0); q3=bit(1); q4=bit(2); q5=bit(3); q6=bit(4); q7=bit(5)
    q9=bit(7); q10=bit(8); q11=bit(9); q12=bit(10); q13=bit(11); q14=bit(12)
    q24=bit(13); q26=bit(14)
    h0=q11^q26; h1=q12^q26; h2=q13^q26; h3=q14^q26
    nq2=1^q2; nq3=1^q3; nq4=1^q4; nq5=1^q5; nq24=1^q24
    def maj(a, b, c): return (a & b) ^ ((a ^ b) & c)
    v2 = h3 & (1 ^ h1 ^ h2)
    c0a = maj(nq3, nq2, h0); s0 = nq3 ^ nq2 ^ h0; h13 = h1 ^ h3
    w4 = (1^q9) & (1^q10) & q26 & nq24
    c0b_w4 = maj(s0, h13, 1 ^ w4 ^ (w4 & (1 ^ q4 ^ q6 ^ h0 ^ h2 ^ v2)))
    c1a_w4 = maj(nq4 ^ h2 ^ w4, c0a, c0b_w4)
    c2a_w4 = maj(nq5 ^ v2 ^ nq24, c1a_w4, maj(nq4, h2, w4))
    m = {}
    for i in range(N):
        k = (int(q5[i]), int(q6[i]), int(q7[i]), int(q24[i]), int(h2[i]), int(h3[i]), int(v2[i]), int(c2a_w4[i]))
        m[k] = int(J_exp[i])
    return ["q5","q6","q7","q24","h2","h3","v2","c2a"], np.array(list(m.keys()), dtype=np.uint8), np.array(list(m.values()), dtype=np.uint8)

def _solve_s678(label, vn, X, y, K, allow_chain, q_out):
    t0 = time.time(); N, n_in = X.shape; nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(o, a, b): S.add_clause([-o, a]); S.add_clause([-o, b]); S.add_clause([o, -a, -b])
    a_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    b_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    c_sel = [new_var() for _ in range(1 + n_in + K)]
    for i in range(K):
        S.add_clause(a_sel[i][1:]); S.add_clause(b_sel[i][1:])
        if i not in allow_chain:
            for u in range(i): S.add_clause([-a_sel[i][1+n_in+u]]); S.add_clause([-b_sel[i][1+n_in+u]])
    for r in range(N):
        xr = X[r]; gv = [new_var() for _ in range(K)]
        for i in range(K):
            lv, rv = new_var(), new_var()
            lu = [lv, a_sel[i][0]]; lr = [rv, b_sel[i][0]]
            for j in range(n_in):
                if xr[j]: lu.append(a_sel[i][1+j]); lr.append(b_sel[i][1+j])
            for u in range(i):
                if i in allow_chain:
                    pl = new_var(); add_and(pl, a_sel[i][1+n_in+u], gv[u]); lu.append(pl)
                    pr = new_var(); add_and(pr, b_sel[i][1+n_in+u], gv[u]); lr.append(pr)
            S.add_xor_clause(lu, False); S.add_xor_clause(lr, False); add_and(gv[i], lv, rv)
        lo = [c_sel[0]] + [c_sel[1+j] for j in range(n_in) if xr[j]]
        for u in range(K): po = new_var(); add_and(po, c_sel[1+n_in+u], gv[u]); lo.append(po)
        S.add_xor_clause(lo, bool(y[r]))
    sat, sol = S.solve()
    dt = time.time() - t0
    if sat:
        nm = ["1"] + list(vn) + [f"g{u}" for u in range(K)]
        out = [f"[SAT!!] {label} K={K} chain={allow_chain} in {dt:.2f}s!!"]
        for i in range(K):
            la = [nm[j] for j in range(1+n_in+i) if sol[a_sel[i][j]]]
            lb = [nm[j] for j in range(1+n_in+i) if sol[b_sel[i][j]]]
            out.append(f"  g{i} = ({' ^ '.join(la)}) & ({' ^ '.join(lb)})")
        out.append(f"  out = {' ^ '.join([nm[j] for j in range(1+n_in+K) if sol[c_sel[j]]])}")
        q_out.put(("SAT", "\n".join(out)))
    else:
        q_out.put(("UNSAT", f"[UNSAT] {label} K={K} chain={allow_chain} impossible in {dt:.2f}s"))

if __name__ == "__main__":
    vn, X, y = load_s678()
    for lbl, K, ch, to in [("s678_K5_c234", 5, {2,3,4}, 360), ("s678_K6_c345", 6, {3,4,5}, 480)]:
        q = mp.Queue(); p = mp.Process(target=_solve_s678, args=(lbl, vn, X, y, K, ch, q))
        p.start(); p.join(to)
        if p.is_alive(): p.terminate(); p.join(); print(f"  [TOUT] {lbl} @ {to}s", flush=True)
        else: print(q.get()[1], flush=True)
'''.replace("__HO_CARE_B64__", ho_care_b64)

PAYLOAD = {"w0_b4_b02": W0_SRC, "w1_b12": W1_SRC, "w2_joint10": W2_SRC, "w3_s678": W3_SRC}
PAYLOAD_B64 = {k: base64.b64encode(gzip.compress(v.encode("utf-8"), 9)).decode("ascii") for k, v in PAYLOAD.items()}

KERNEL_SCRIPT = '''#!/usr/bin/env python3
"""Wave-15 4-core CPU bundle: CSWAP+GL(n,F2) synthesis on L34112..34379 (28 CSWAPs)."""
import base64, gzip, json, multiprocessing as mp, subprocess, sys, time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"], check=False)

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP = Path("/tmp/wave15_scripts")
TMP.mkdir(parents=True, exist_ok=True)
PAYLOAD_B64 = __PAYLOAD_JSON__

for name, b64 in PAYLOAD_B64.items():
    (TMP / f"{name}.py").write_bytes(gzip.decompress(base64.b64decode(b64)))


def run_worker(wid, name):
    t0 = time.time()
    log_p = OUT / f"{name}.log"
    print(f"[W{wid}] START {name}", flush=True)
    with open(log_p, "w") as lf:
        p = subprocess.Popen([sys.executable, str(TMP / f"{name}.py")], stdout=lf, stderr=subprocess.STDOUT, text=True)
        rc = p.wait()
    print(f"[W{wid}] DONE {name} rc={rc} wall={time.time()-t0:.1f}s", flush=True)


def main():
    jobs = [(0, "w0_b4_b02"), (1, "w1_b12"), (2, "w2_joint10"), (3, "w3_s678")]
    ps = [mp.Process(target=run_worker, args=j) for j in jobs]
    for p in ps: p.start()
    for p in ps: p.join()
    print("[WAVE15] ALL 4 WORKERS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
'''.replace("__PAYLOAD_JSON__", json.dumps(PAYLOAD_B64))

(KDIR / "wave15_cpu.py").write_text(KERNEL_SCRIPT)
(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-wave15-cpu-20261203",
    "title": "qcc-inv-wave15-cpu-20261203",
    "code_file": "wave15_cpu.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
}, indent=2))
print(f"Packed {KDIR} cleanly ({len(KERNEL_SCRIPT)} bytes)")
