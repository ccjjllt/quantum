#!/usr/bin/env python3
"""Pack and push private 4-core Kaggle CPU kernel:
   ccjjllt/qcc-inv-wave14-cpu-20261203

  - Worker 0: cs28_audit (fixed PUSH_CONDITION!) -> exact 3.13M control states + 10x10 linear maps of L34024..34505 (28 CSWAP = 28 TE)
  - Worker 1: p4_suffix_cms -> P4 suffixes y3..y6 (curr=6 -> k=5), y2..y6 (curr=8 -> k=7), y1..y6 (curr=9 -> k=8), y0..y6 (curr=10 -> k=9)
  - Worker 2: s678_k5_shallow -> s678_reach K=5 with 2-ancilla/cheap-uncompute constraints (<= 1 or 2 chained gates!)
  - Worker 3: phc_p1_p2_and_ho_wp -> PhC_pair1 K=3 (curr=4), P2_full K=7 (curr=8), P3b_full K=3 (curr=4), w2_Q_2anc K=2 using pycryptosat!
"""
import base64
import gzip
import json
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
ARTS = ROOT / "artifacts"
KDIR = ARTS / "20261203_wave14_cpu/kaggle_wave14_cpu"
ODIR = ARTS / "20261203_wave14_cpu/kaggle_wave14_cpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

KMX_LINES = (ARTS / "20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx").read_text().splitlines()
cs28_prefix_b64 = base64.b64encode(gzip.compress(("\n".join(KMX_LINES[:34112]) + "\n").encode("utf-8"), 9)).decode("ascii")
cs28_tail_b64 = base64.b64encode(gzip.compress(("\n".join(KMX_LINES[34023:34505]) + "\n").encode("utf-8"), 9)).decode("ascii")
ho_care_b64 = base64.b64encode(gzip.compress((ARTS / "20261202_joint_row_audit/kaggle_ho_q35_synth_out/ho_care_base.json").read_bytes(), 9)).decode("ascii")

W0_CS28_SRC = r'''#!/usr/bin/env python3
"""Exact 3.13M reachable control-state audit of L34024..34505 (28 CSWAPs) + sub-block factorization."""
import base64, gzip, json, struct, subprocess, time
from pathlib import Path

CS28_PREFIX_B64 = "__CS28_PREFIX_B64__"
CS28_TAIL_B64 = "__CS28_TAIL_B64__"
TMP = Path("/tmp/w0_cs28")
TMP.mkdir(parents=True, exist_ok=True)

C_CS28 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef struct { int32_t op, a0, a1, a2, g, pad; } Op;
#define NW 1024
#define CHUNK (NW * 64)
static const int W8[8] = {23, 25, 26, 28, 29, 31, 32, 33};
int main(int argc, char **argv) {
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0; fread(&nops, 4, 1, fi);
    Op *ops = malloc((size_t)nops * sizeof(Op));
    fread(ops, sizeof(Op), (size_t)nops, fi); fclose(fi);
    uint32_t counts[256] = {0};
    for (uint32_t start = 1; start <= 3133452U; start += CHUNK) {
        int n = (int)(3133452U - start + 1U); if (n > CHUNK) n = CHUNK;
        static uint64_t q[36][NW], bits[4096][NW], stk[16][NW], mask[NW];
        int nw = (n + 63) >> 6;
        memset(q, 0, sizeof(q)); memset(bits, 0, sizeof(bits));
        for (int i = 0; i < n; i++) {
            uint32_t x = start + (uint32_t)i; int w = i >> 6, b = i & 63; uint64_t bit = 1ULL << b;
            for (int k = 0; k < 22; k++) if ((x >> k) & 1U) q[k][w] |= bit;
        }
        int sp = 0;
        for (int w = 0; w < nw; w++) stk[0][w] = ~0ULL;
        if (n & 63) stk[0][nw - 1] = (1ULL << (n & 63)) - 1ULL;
        for (int pc = 0; pc < nops; pc++) {
            const Op *o = &ops[pc];
            if (o->g >= 0) { for (int w=0;w<nw;w++) mask[w]=stk[sp][w]&bits[o->g][w]; }
            else memcpy(mask, stk[sp], (size_t)nw*8);
            switch (o->op) {
                case 9: sp++; memcpy(stk[sp], mask, (size_t)nw*8); break;
                case 10: sp--; break;
                case 7: for(int w=0;w<nw;w++) bits[o->a0][w]^=mask[w]; break;
                case 8: for(int w=0;w<nw;w++) bits[o->a0][w]&=~mask[w]; break;
                case 6: for(int w=0;w<nw;w++){uint64_t m=mask[w]; bits[o->a1][w]&=~m; q[o->a0][w]&=~m;} break;
                case 1: for(int w=0;w<nw;w++) q[o->a0][w]^=mask[w]; break;
                case 2: for(int w=0;w<nw;w++) q[o->a1][w]^=q[o->a0][w]&mask[w]; break;
                case 3: for(int w=0;w<nw;w++) q[o->a2][w]^=q[o->a0][w]&q[o->a1][w]&mask[w]; break;
                case 4: for(int w=0;w<nw;w++){uint64_t d=(q[o->a0][w]^q[o->a1][w])&mask[w]; q[o->a0][w]^=d; q[o->a1][w]^=d;} break;
                case 5: for(int w=0;w<nw;w++){uint64_t d=(q[o->a1][w]^q[o->a2][w])&q[o->a0][w]&mask[w]; q[o->a1][w]^=d; q[o->a2][w]^=d;} break;
                default: break;
            }
        }
        for (int i = 0; i < n; i++) {
            int w = i >> 6, b = i & 63, st = 0;
            for (int k = 0; k < 8; k++) if ((q[W8[k]][w] >> b) & 1ULL) st |= (1 << k);
            counts[st]++;
        }
    }
    for (int i = 0; i < 256; i++) if (counts[i]) printf("ST %d %u\n", i, counts[i]);
    return 0;
}
"""

def main():
    t0 = time.time()
    op_map = {"X":1,"CX":2,"CCX":3,"SWAP":4,"CSWAP":5,"HMR":6,"BIT_INVERT":7,"BIT_STORE0":8,"PUSH_CONDITION":9,"POP_CONDITION":10}
    lines = gzip.decompress(base64.b64decode(CS28_PREFIX_B64)).decode("utf-8").splitlines()
    ops = []
    for ln in lines[:34109]:
        tok = ln.split()
        if not tok or tok[0].startswith(("REGISTER","APPEND","#")): continue
        g = -1
        if len(tok) > 2 and tok[-2] == "if":
            g = int(tok[-1][1:]); tok = tok[:-2]
        op = tok[0]
        if op not in op_map: continue
        oc = op_map[op]; a0 = a1 = a2 = 0
        if op == "X": a0 = int(tok[1][1:])
        elif op in ("CX","SWAP"): a0, a1 = int(tok[1][1:]), int(tok[2][1:])
        elif op in ("CCX","CSWAP"): a0, a1, a2 = int(tok[1][1:]), int(tok[2][1:]), int(tok[3][1:])
        elif op == "HMR": a0, a1 = int(tok[1][1:]), int(tok[2][1:])
        elif op in ("BIT_INVERT","BIT_STORE0"): a0 = int(tok[1][1:])
        elif op == "PUSH_CONDITION" and len(tok) > 1: g = int(tok[1][1:])
        ops.append((oc, a0, a1, a2, g))
    ob = TMP / "cs28_ops.bin"
    with open(ob, "wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for o in ops:
            f.write(struct.pack("<6i", o[0], o[1], o[2], o[3], o[4], 0))
    cf, bf = TMP / "cs28.c", TMP / "cs28"
    cf.write_text(C_CS28)
    subprocess.run(["gcc", "-O3", "-march=native", str(cf), "-o", str(bf)], check=True)
    out = subprocess.check_output([str(bf), str(ob)], text=True)
    reach = []
    for ln in out.splitlines():
        if ln.startswith("ST "):
            _, st, cnt = ln.split()
            reach.append((int(st), int(cnt)))
    print(f"[CS28] Reachable control states of [23,25,26,28,29,31,32,33] at PC=34110: {len(reach)} / 256 (in {time.time()-t0:.2f}s)", flush=True)
    for st, cnt in reach:
        bits = {q: (st >> k) & 1 for k, q in enumerate([23,25,26,28,29,31,32,33])}
        print(f"  st={st:3d} ({st:08b}) cnt={cnt:8d} {bits}", flush=True)

    tail = gzip.decompress(base64.b64decode(CS28_TAIL_B64)).decode("utf-8").splitlines()
    even = [0,2,4,6,8,10,12,14,16,18]
    def sim_even(st):
        vec = {q: (1 << idx) for idx, q in enumerate(even)}
        vec[35] = 0
        c23 = {q: (st >> k) & 1 for k, q in enumerate([23,25,26,28,29,31,32,33])}
        mats = {}
        for idx_l, ln in enumerate(tail):
            lno = 34024 + idx_l
            tok = ln.split()
            if not tok: continue
            op = tok[0]
            if op == "X" and tok[1] == "q23": c23[23] ^= 1
            elif op == "CX":
                a, b = int(tok[1][1:]), int(tok[2][1:])
                if b == 23: c23[23] ^= c23[a]
                elif a in vec and b in vec: vec[b] ^= vec[a]
            elif op == "SWAP":
                a, b = int(tok[1][1:]), int(tok[2][1:])
                if a in vec and b in vec: vec[a], vec[b] = vec[b], vec[a]
            elif op == "CSWAP":
                a, b = int(tok[2][1:]), int(tok[3][1:])
                if c23[23] and a in vec and b in vec:
                    vec[a], vec[b] = vec[b], vec[a]
            if lno in (34137, 34176, 34298):
                mats[lno] = (tuple(vec[q] for q in even), vec[35])
        mats[34505] = (tuple(vec[q] for q in even), vec[35])
        return mats
    u37, u76, u98, u05 = set(), set(), set(), set()
    # Also track subblock tuple values (q0,q2), (q4,q6,q8,q10), (q12,q14,q16,q18) right after their CSWAPs!
    for st, _ in reach:
        m = sim_even(st)
        u37.add(m[34137]); u76.add(m[34176]); u98.add(m[34298]); u05.add(m[34505])
    print(f"Distinct linear maps across all {len(reach)} states: @34137={len(u37)} @34176={len(u76)} @34298={len(u98)} @34505={len(u05)}", flush=True)
    # Dump sub-block (0,2), (4..10), (12..18) distinct 10-bit actions AND full 10x10 maps!
    seen_05 = {}
    for st, cnt in reach:
        m = sim_even(st)[34505]
        seen_05.setdefault(m, []).append((st, cnt))
    print(f"Unique @34505 maps: {len(seen_05)}:", flush=True)
    for idx_m, (m, slist) in enumerate(seen_05.items()):
        tot = sum(c for _, c in slist)
        rows_str = ["".join(str((r>>b)&1) for b in range(10)) for r in m[0]]
        print(f"  map#{idx_m:2d} tot_cnt={tot:8d} n_st={len(slist):2d} q35={m[1]} rows={rows_str}", flush=True)
    # Also save JSON for downstream CSWAP synthesis!
    out_d = {"reach": reach, "unique_maps": [{"tot_cnt": sum(c for _, c in sl), "states": sl, "mat": list(m[0]), "q35": m[1]} for m, sl in seen_05.items()]}
    Path("/kaggle/working/cs28_audit.json").write_text(json.dumps(out_d))

if __name__ == "__main__":
    main()
'''.replace("__CS28_PREFIX_B64__", cs28_prefix_b64).replace("__CS28_TAIL_B64__", cs28_tail_b64)

W1_P4_SUFFIX_SRC = r'''#!/usr/bin/env python3
"""Check P4 suffixes y3..y6 (curr=6->k=5), y2..y6 (curr=8->k=7), y1..y6 (curr=9->k=8), and y0..y6 (curr=10->k=9) with pycryptosat."""
import multiprocessing as mp, time
import pycryptosat

D_NAMES = ["a0", "d0", "d1", "d2", "d3", "d4", "E1"]
MATS_A7 = [
    [0, 0, 0, 0, 0, 0, 0],
    [1, 0, 1, 0, 0, 0, 0],
    [0, 1, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 1, 0, 0],
    [0, 0, 0, 1, 0, 1, 0],
    [0, 0, 0, 0, 1, 0, 1],
    [0, 0, 0, 0, 0, 1, 0],
]
MATS_B7 = [
    [1, 1, 0, 0, 0, 0, 0],
    [0, 1, 1, 0, 0, 0, 0],
    [0, 0, 1, 1, 0, 0, 0],
    [0, 0, 0, 1, 1, 0, 0],
    [0, 0, 0, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 1],
    [0, 0, 0, 0, 0, 0, 1],
]

def _worker(name, mats_A, mats_B, k, q_out):
    t0 = time.time()
    nt, nd = len(mats_A), len(mats_A[0])
    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(o, a, b): S.add_clause([-o, a]); S.add_clause([-o, b]); S.add_clause([o, -a, -b])
    su = [new_var() for _ in range(k)]
    sv = [new_var() for _ in range(k)]
    w = [[new_var() for _ in range(nd)] for _ in range(k)]
    c = [[new_var() for _ in range(k)] for _ in range(nt)]
    for t in range(k):
        S.add_clause([su[t], sv[t]])
        S.add_clause(w[t])
    uw = [[new_var() for _ in range(nd)] for _ in range(k)]
    vw = [[new_var() for _ in range(nd)] for _ in range(k)]
    for t in range(k):
        for j in range(nd):
            add_and(uw[t][j], su[t], w[t][j])
            add_and(vw[t][j], sv[t], w[t][j])
    for m in range(nt):
        for j in range(nd):
            ta, tb = [], []
            for t in range(k):
                pa = new_var(); add_and(pa, c[m][t], uw[t][j]); ta.append(pa)
                pb = new_var(); add_and(pb, c[m][t], vw[t][j]); tb.append(pb)
            S.add_xor_clause(ta, bool(mats_A[m][j]))
            S.add_xor_clause(tb, bool(mats_B[m][j]))
    sat, sol = S.solve()
    dt = time.time() - t0
    if sat:
        lines = [f"[BILIN SAT!!] {name} k={k} SOLVED in {dt:.2f}s!!"]
        for t in range(k):
            sel = "u^v" if (sol[su[t]] and sol[sv[t]]) else ("u" if sol[su[t]] else "v")
            wv = [D_NAMES[j] for j in range(nd) if sol[w[t][j]]]
            lines.append(f"  p{t} = ({sel}) & ({' ^ '.join(wv)})")
        for m in range(nt):
            cm = [f"p{t}" for t in range(k) if sol[c[m][t]]]
            lines.append(f"  y{m} = {' ^ '.join(cm)}")
        q_out.put(("SAT", "\n".join(lines)))
    else:
        q_out.put(("UNSAT", f"[BILIN UNSAT] {name} k={k} impossible in {dt:.2f}s"))

def run(name, mA, mB, k, to):
    q = mp.Queue(); p = mp.Process(target=_worker, args=(name, mA, mB, k, q))
    p.start(); p.join(to)
    if p.is_alive():
        p.terminate(); p.join(); print(f"  [TOUT] {name} k={k} @ {to}s", flush=True); return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st

if __name__ == "__main__":
    print("=== W1: P4 SUFFIX BILINEAR RANK (NO SYMBREAK OVERHEAD) ===", flush=True)
    # y5..y6 (curr=3 -> k=2)
    run("P4_y56", [r[4:] for r in MATS_A7[5:]], [r[4:] for r in MATS_B7[5:]], 2, 60)
    # y4..y6 (curr=5 -> k=4)
    run("P4_y456", [r[3:] for r in MATS_A7[4:]], [r[3:] for r in MATS_B7[4:]], 4, 120)
    # y3..y6 (curr=6 -> k=5)
    run("P4_y3..6", [r[2:] for r in MATS_A7[3:]], [r[2:] for r in MATS_B7[3:]], 5, 180)
    # y2..y6 (curr=8 -> k=7)
    run("P4_y2..6", [r[1:] for r in MATS_A7[2:]], [r[1:] for r in MATS_B7[2:]], 7, 300)
    # y1..y6 (curr=9 -> k=8)
    run("P4_y1..6", MATS_A7[1:], MATS_B7[1:], 8, 300)
    # y0..y6 (curr=10 -> k=9) without symbreak clauses
    run("P4_y0..6_nosym", MATS_A7, MATS_B7, 9, 450)
'''

W2_S678_K5_SHALLOW_SRC = r'''#!/usr/bin/env python3
"""Test s678_reach K=5 with <=1 chained gate (<=6.5 TE total!) and w2_p/w2_c0b K=2,3 on pure 1-depth / 1-chain."""
import base64, gzip, json, multiprocessing as mp, random, time
import numpy as np
import pycryptosat

HO_CARE_B64 = "__HO_CARE_B64__"

def load_s678():
    d = json.loads(gzip.decompress(base64.b64decode(HO_CARE_B64)).decode("utf-8"))
    wires = d["wires"]; rows = d["rows"]; N = len(rows)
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
    c0a = maj(nq3, nq2, h0)
    s0 = nq3 ^ nq2 ^ h0; h13 = h1 ^ h3
    w4 = (1^q9) & (1^q10) & q26 & nq24
    c0b_w4 = maj(s0, h13, 1 ^ w4 ^ (w4 & (1 ^ q4 ^ q6 ^ h0 ^ h2 ^ v2)))
    c1a_w4 = maj(nq4 ^ h2 ^ w4, c0a, c0b_w4)
    c2a_w4 = maj(nq5 ^ v2 ^ nq24, c1a_w4, maj(nq4, h2, w4))
    m = {}
    for i in range(N):
        k = (int(q5[i]), int(q6[i]), int(q7[i]), int(q24[i]), int(h2[i]), int(h3[i]), int(v2[i]), int(c2a_w4[i]))
        m[k] = int(J_exp[i])
    return ["q5","q6","q7","q24","h2","h3","v2","c2a"], np.array(list(m.keys()), dtype=np.uint8), np.array(list(m.values()), dtype=np.uint8)

def _solve(label, vn, X, y, K, allow_chain_indices, q_out):
    t0 = time.time()
    N, n_in = X.shape
    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(o, a, b): S.add_clause([-o, a]); S.add_clause([-o, b]); S.add_clause([o, -a, -b])
    a_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    b_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    c_sel = [new_var() for _ in range(1 + n_in + K)]
    for i in range(K):
        S.add_clause(a_sel[i][1:]); S.add_clause(b_sel[i][1:])
        if i not in allow_chain_indices:
            for u in range(i):
                S.add_clause([-a_sel[i][1 + n_in + u]])
                S.add_clause([-b_sel[i][1 + n_in + u]])
    for r in range(N):
        xr = X[r]; gv = [new_var() for _ in range(K)]
        for i in range(K):
            lv, rv = new_var(), new_var()
            lu = [lv, a_sel[i][0]]; lr = [rv, b_sel[i][0]]
            for j in range(n_in):
                if xr[j]: lu.append(a_sel[i][1+j]); lr.append(b_sel[i][1+j])
            for u in range(i):
                if i in allow_chain_indices:
                    pl = new_var(); add_and(pl, a_sel[i][1+n_in+u], gv[u]); lu.append(pl)
                    pr = new_var(); add_and(pr, b_sel[i][1+n_in+u], gv[u]); lr.append(pr)
            S.add_xor_clause(lu, False); S.add_xor_clause(lr, False); add_and(gv[i], lv, rv)
        lo = [c_sel[0]]
        for j in range(n_in):
            if xr[j]: lo.append(c_sel[1+j])
        for u in range(K):
            po = new_var(); add_and(po, c_sel[1+n_in+u], gv[u]); lo.append(po)
        S.add_xor_clause(lo, bool(y[r]))
    sat, sol = S.solve()
    dt = time.time() - t0
    if sat:
        nm = ["1"] + list(vn) + [f"g{u}" for u in range(K)]
        out = [f"[SAT!!] {label} K={K} chain={allow_chain_indices} SOLVED in {dt:.2f}s!!"]
        for i in range(K):
            la = [nm[j] for j in range(1+n_in+i) if sol[a_sel[i][j]]]
            lb = [nm[j] for j in range(1+n_in+i) if sol[b_sel[i][j]]]
            out.append(f"  g{i} = ({' ^ '.join(la)}) & ({' ^ '.join(lb)})")
        lo = [nm[j] for j in range(1+n_in+K) if sol[c_sel[j]]]
        out.append(f"  out = {' ^ '.join(lo)}")
        q_out.put(("SAT", "\n".join(out)))
    else:
        q_out.put(("UNSAT", f"[UNSAT] {label} K={K} chain={allow_chain_indices} impossible in {dt:.2f}s"))

def run(label, vn, X, y, K, chain, to):
    q = mp.Queue(); p = mp.Process(target=_solve, args=(label, vn, X, y, K, chain, q))
    p.start(); p.join(to)
    if p.is_alive():
        p.terminate(); p.join(); print(f"  [TOUT] {label} K={K} chain={chain} @ {to}s", flush=True); return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st

if __name__ == "__main__":
    vn, X, y = load_s678()
    print(f"=== W2: s678_reach (N={len(X)}, curr=7.1875 TE) shallow K=5 / K=6 ===", flush=True)
    # K=5, only g4 chained (0 CCX backward -> 5.00 TE!)
    run("s678_K5_c4", vn, X, y, 5, {4}, 240)
    # K=5, g3 and g4 chained (g0,g1,g2 deg-2! -> ~6.0 TE!)
    run("s678_K5_c34", vn, X, y, 5, {3, 4}, 360)
    # K=6, only g5 chained (0 CCX backward -> 6.00 TE! Saves -1.1875 TE = -42.75 cost!!)
    run("s678_K6_c5", vn, X, y, 6, {5}, 360)
    # K=6, only g4 and g5 chained (if g4 is uncomp by g3, or HMR -> ~6.5 TE)
    run("s678_K6_c45", vn, X, y, 6, {4, 5}, 360)
'''.replace("__HO_CARE_B64__", ho_care_b64)

W3_PHASER_REST_SRC = r'''#!/usr/bin/env python3
"""Test remaining Phaser small blocks with pycryptosat: PhC_pair1 K=3 (curr=4), P3b_full K=3 (curr=4), P3a_full K=4 (curr=5)."""
import multiprocessing as mp, time
import pycryptosat

def parse_4b(s): return [(int(w[0]), int(w[1]), int(w[2]), int(w[3])) for w in s.split()]
S4_10617 = parse_4b("0000 1000 0100 0010 1010 0110 0001 1001 0101 0011 0111")
S4_10751 = parse_4b("0000 1000 0100 0010 1010 0110 0001 1001 0101 1011 0111")

def _solve_dag(label, rows, ys, in_names, K, q_out):
    t0 = time.time()
    M, n, nt = len(rows), len(in_names), len(ys)
    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(o, a, b): S.add_clause([-o, a]); S.add_clause([-o, b]); S.add_clause([o, -a, -b])
    ac = [new_var() for _ in range(K)]; bc = [new_var() for _ in range(K)]
    ax = [[new_var() for _ in range(n)] for _ in range(K)]
    bx = [[new_var() for _ in range(n)] for _ in range(K)]
    ag = [[new_var() for _ in range(t)] for t in range(K)]
    bg = [[new_var() for _ in range(t)] for t in range(K)]
    oc = [new_var() for _ in range(nt)]
    ox = [[new_var() for _ in range(n)] for _ in range(nt)]
    og = [[new_var() for _ in range(K)] for _ in range(nt)]
    for t in range(K): S.add_clause(ax[t]+ag[t]); S.add_clause(bx[t]+bg[t])
    for r in range(M):
        x = rows[r]; g = []
        for t in range(K):
            lv, rv, gv = new_var(), new_var(), new_var()
            lt = [lv, ac[t]] + [ax[t][i] for i in range(n) if x[i]]
            rt = [rv, bc[t]] + [bx[t][i] for i in range(n) if x[i]]
            for j in range(t):
                p1 = new_var(); add_and(p1, ag[t][j], g[j]); lt.append(p1)
                p2 = new_var(); add_and(p2, bg[t][j], g[j]); rt.append(p2)
            S.add_xor_clause(lt, False); S.add_xor_clause(rt, False); add_and(gv, lv, rv); g.append(gv)
        for m in range(nt):
            yt = [oc[m]] + [ox[m][i] for i in range(n) if x[i]]
            for j in range(K):
                po = new_var(); add_and(po, og[m][j], g[j]); yt.append(po)
            S.add_xor_clause(yt, bool(ys[m][r]))
    sat, sol = S.solve()
    dt = time.time() - t0
    if sat:
        out = [f"[SAT!!] {label} K={K} (M={M}) SOLVED in {dt:.2f}s!!"]
        for t in range(K):
            L = (["1"] if sol[ac[t]] else []) + [in_names[i] for i in range(n) if sol[ax[t][i]]] + [f"g{j}" for j in range(t) if sol[ag[t][j]]]
            R = (["1"] if sol[bc[t]] else []) + [in_names[i] for i in range(n) if sol[bx[t][i]]] + [f"g{j}" for j in range(t) if sol[bg[t][j]]]
            out.append(f"  g{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
        for m in range(nt):
            O = (["1"] if sol[oc[m]] else []) + [in_names[i] for i in range(n) if sol[ox[m][i]]] + [f"g{j}" for j in range(K) if sol[og[m][j]]]
            out.append(f"  y{m} = {' ^ '.join(O) or '0'}")
        q_out.put(("SAT", "\n".join(out)))
    else:
        q_out.put(("UNSAT", f"[UNSAT] {label} K={K} (M={M}) impossible in {dt:.2f}s"))

def run(label, rows, ys, names, K, to):
    q = mp.Queue(); p = mp.Process(target=_solve_dag, args=(label, rows, ys, names, K, q))
    p.start(); p.join(to)
    if p.is_alive():
        p.terminate(); p.join(); print(f"  [TOUT] {label} K={K} @ {to}s", flush=True); return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st

if __name__ == "__main__":
    # 1. P3a_full [10617..10648) (curr=5 CCX -> K=4): vars (u, v, E1, a, b), M = 3 * 2 * 4 = 24 rows!
    rows3a, y3a0, y3a1 = [], [], []
    seen = set()
    for u, v, w32, w33 in S4_10617:
        for q21 in (0, 1):
            E1 = w33 ^ (w32 & w33 & (1 ^ q21))
            for a in (0, 1):
                for b in (0, 1):
                    k = (u, v, E1, a, b)
                    if k in seen: continue
                    seen.add(k); rows3a.append(k)
                    y3a0.append(1 ^ (u & b) ^ (v & E1))
                    y3a1.append(1 ^ E1 ^ (u & (a ^ E1)) ^ (v & (b ^ E1)))
    run("P3a_full_DAG", rows3a, [y3a0, y3a1], ["u","v","E1","a","b"], 4, 180)

    # 2. P3b_full [10743..10775) (curr=4 CCX from q19=q32&q33 -> K=3): vars (u, v, w32, w33, q21, a, b)
    rows3b, y3b0, y3b1 = [], [], []
    for u, v, w32, w33 in S4_10751:
        for q21 in (0, 1):
            E2 = w32 ^ (q21 & w33)
            for a in (0, 1):
                for b in (0, 1):
                    rows3b.append((u, v, w32, w33, q21, a, b))
                    y3b0.append(1 ^ (u & b) ^ (v & E2))
                    y3b1.append(1 ^ E2 ^ (u & (a ^ E2)) ^ (v & (b ^ E2)))
    run("P3b_full_DAG", rows3b, [y3b0, y3b1], ["u","v","w32","w33","q21","a","b"], 3, 240)

    # 3. PhC_pair1 [10918..10956) (curr=4 CCX -> K=3): vars (u, v, q25, q2, q6, q10) with u&v==0 (3*16=48 rows)
    rows_c1, yc10, yc11 = [], [], []
    for u, v in [(0,0),(1,0),(0,1)]:
        for m in range(16):
            q25, q2, q6, q10 = [(m>>k)&1 for k in range(4)]
            rows_c1.append((u, v, q25, q2, q6, q10))
            q18 = (u^v)&(q2^q10); q19 = u&(q25^q6); q18 ^= q19; q19 ^= v&(q18^q6^q10)
            yc10.append(1 ^ q19 ^ q6); yc11.append(1 ^ q18 ^ q19 ^ q10)
    run("PhC_pair1_DAG", rows_c1, [yc10, yc11], ["u","v","q25","q2","q6","q10"], 3, 240)
'''

PAYLOAD = {
    "w0_cs28": W0_CS28_SRC,
    "w1_p4": W1_P4_SUFFIX_SRC,
    "w2_s678": W2_S678_K5_SHALLOW_SRC,
    "w3_ph": W3_PHASER_REST_SRC,
}
PAYLOAD_B64 = {k: base64.b64encode(gzip.compress(v.encode("utf-8"), 9)).decode("ascii") for k, v in PAYLOAD.items()}

KERNEL_SCRIPT = '''#!/usr/bin/env python3
"""Wave-14 4-core CPU bundle."""
import base64, gzip, json, multiprocessing as mp, subprocess, sys, time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"], check=False)

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP = Path("/tmp/wave14_scripts")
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
    jobs = [(0, "w0_cs28"), (1, "w1_p4"), (2, "w2_s678"), (3, "w3_ph")]
    ps = [mp.Process(target=run_worker, args=j) for j in jobs]
    for p in ps: p.start()
    for p in ps: p.join()
    print("[WAVE14] ALL 4 WORKERS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
'''.replace("__PAYLOAD_JSON__", json.dumps(PAYLOAD_B64))

(KDIR / "wave14_cpu.py").write_text(KERNEL_SCRIPT)
(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-wave14-cpu-20261203",
    "title": "qcc-inv-wave14-cpu-20261203",
    "code_file": "wave14_cpu.py",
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
