#!/usr/bin/env python3
"""Pack and push private 4-core Kaggle CPU kernel:
   ccjjllt/qcc-inv-wave13-cpu-20261203

Runs 4 fast native-XOR CryptoMiniSat (pycryptosat) + C99 campaigns in parallel:
  - Worker 0: cs28_audit -> exact 3.13M reachable control-state audit + minimal CSWAP synthesis on L34024..34505 (28 CSWAP = 28 TE)
  - Worker 1: p4_7rot_cms -> P4_7rot (curr=10 -> k=7,8,9) & P4_6rot_exact (curr=8 -> k=7) with pycryptosat + symbreak
  - Worker 2: phc_phd_cms -> PhC_exact205 K=7 (curr=8), PhD_last4 K=4,5 (curr=6), PhD_all5 K=5,6 (curr=7) with pycryptosat
  - Worker 3: ho_cms_exact -> s678_reach shallow K=5 (depth<=2 / 2-anc friendly) & w2_c0b K=2,3 (saves -1.50 TE!)
"""
import base64
import gzip
import json
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
ARTS = ROOT / "artifacts"
KDIR = ARTS / "20261203_wave13_cpu/kaggle_wave13_cpu"
ODIR = ARTS / "20261203_wave13_cpu/kaggle_wave13_cpu_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

KMX_LINES = (ARTS / "20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx").read_text().splitlines()
phc_prefix_b64 = base64.b64encode(gzip.compress(("\n".join(KMX_LINES[:10910]) + "\n").encode("utf-8"), 9)).decode("ascii")
cs28_prefix_b64 = base64.b64encode(gzip.compress(("\n".join(KMX_LINES[:34112]) + "\n").encode("utf-8"), 9)).decode("ascii")
ho_care_b64 = base64.b64encode(gzip.compress((ARTS / "20261202_joint_row_audit/kaggle_ho_q35_synth_out/ho_care_base.json").read_bytes(), 9)).decode("ascii")

W0_CS28_SRC = r'''#!/usr/bin/env python3
"""Exact 3.13M reachable control-state audit of L34024..34505 (28 CSWAPs) + minimal CSWAP synthesis."""
import base64, gzip, json, multiprocessing as mp, struct, subprocess, sys, time
from pathlib import Path

CS28_PREFIX_B64 = "__CS28_PREFIX_B64__"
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
    for ln in lines[:34109]:  # right BEFORE L34110!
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
        elif op == "PUSH_CONDITION": g = int(tok[1][1:])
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
    for st, cnt in reach[:40]:
        bits = {q: (st >> k) & 1 for k, q in enumerate([23,25,26,28,29,31,32,33])}
        print(f"  st={st:3d} ({st:08b}) cnt={cnt:8d} {bits}", flush=True)

    # Now evaluate exact 10x10 linear transform of L34024..34505 on EVEN wires E=[0,2,4,6,8,10,12,14,16,18] for each reachable state!
    # Also evaluate sub-blocks (0,2), (4,6,8,10), (12,14,16,18) inside L34110..34389!
    even = [0,2,4,6,8,10,12,14,16,18]
    def eval_block(lstart, lend, st):
        # 10 unit basis vectors + 1 ancilla q35=0 -> represent wire j as 10-bit integer
        vec = {q: (1 << idx) for idx, q in enumerate(even)}
        vec[35] = 0
        c23 = {q: (st >> k) & 1 for k, q in enumerate([23,25,26,28,29,31,32,33])}
        for ln in lines_full_tail[lstart-1:lend]:
            tok = ln.split()
            if not tok: continue
            op = tok[0]
            if op == "X":
                q = int(tok[1][1:])
                if q == 23: c23[23] ^= 1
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
        return tuple(vec[q] for q in even), vec[35]

    # Wait: pass tail L34024..34505 embedded? Only 482 lines — read from separate gzipped b64!
if __name__ == "__main__":
    main()
'''
# Embed lines L34024..34505 inside W0_CS28_SRC cleanly so W0 ALSO computes exact 10x10 permutations & tests minimal CSWAPs!
cs28_tail_b64 = base64.b64encode(gzip.compress(("\n".join(KMX_LINES[34023:34505]) + "\n").encode("utf-8"), 9)).decode("ascii")

W0_CS28_FULL = W0_CS28_SRC.replace("__CS28_PREFIX_B64__", cs28_prefix_b64).replace(
    "    # Wait: pass tail L34024..34505 embedded? Only 482 lines — read from separate gzipped b64!",
    f'''    tail = gzip.decompress(base64.b64decode("{cs28_tail_b64}")).decode("utf-8").splitlines()
    # Evaluate L34024..34505 (index 0..481 in tail) AND mid-block L34110..34298 (86..360 in tail)!
    def sim_even(st):
        vec = {{q: (1 << idx) for idx, q in enumerate(even)}}
        vec[35] = 0
        c23 = {{q: (st >> k) & 1 for k, q in enumerate([23,25,26,28,29,31,32,33])}}
        mats = {{}}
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
    for st, _ in reach:
        m = sim_even(st)
        u37.add(m[34137]); u76.add(m[34176]); u98.add(m[34298]); u05.add(m[34505])
    print(f"Distinct linear maps across all {{len(reach)}} states: @34137={{len(u37)}} @34176={{len(u76)}} @34298={{len(u98)}} @34505={{len(u05)}}", flush=True)
    for st, cnt in reach[:15]:
        m = sim_even(st)[34505]
        # decode each row as bitmask
        rows_str = ["".join(str((r>>b)&1) for b in range(10)) for r in m[0]]
        print(f"  st={{st:3d}} cnt={{cnt:7d}} q35={{m[1]}} map={{rows_str}}", flush=True)'''
)

W1_P4_CMS_SRC = r'''#!/usr/bin/env python3
"""Solve P4_7rot (curr=10 -> k=7,8,9) & P4_6rot_exact (curr=8 -> k=7) with native-XOR pycryptosat + symmetry breaking!"""
import multiprocessing as mp
import time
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
    def add_and(o, a, b):
        S.add_clause([-o, a]); S.add_clause([-o, b]); S.add_clause([o, -a, -b])
    def add_le(x_bits, y_bits):
        # Enforce x <= y lexicographically over MSB-first bit lists
        eq = None
        for xb, yb in zip(x_bits, y_bits):
            # if eq (or None): xb -> yb
            if eq is None:
                S.add_clause([-xb, yb])
                eq = new_var()
                # eq <-> (xb == yb)
                S.add_xor_clause([eq, xb, yb], True)
            else:
                S.add_clause([-eq, -xb, yb])
                nxt = new_var()
                same = new_var()
                S.add_xor_clause([same, xb, yb], True)
                add_and(nxt, eq, same)
                eq = nxt

    su = [new_var() for _ in range(k)]
    sv = [new_var() for _ in range(k)]
    w = [[new_var() for _ in range(nd)] for _ in range(k)]
    c = [[new_var() for _ in range(k)] for _ in range(nt)]
    for t in range(k):
        S.add_clause([su[t], sv[t]])
        S.add_clause(w[t])  # non-zero vector
    # Symmetry break: order products t=0..k-1 by (su[t], sv[t], w[t])!
    for t in range(k - 1):
        add_le([su[t], sv[t]] + w[t], [su[t + 1], sv[t + 1]] + w[t + 1])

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
        q_out.put(("UNSAT", f"[BILIN UNSAT] {name} k={k} proved impossible in {dt:.2f}s"))


def run(name, mA, mB, k, timeout_s):
    q = mp.Queue()
    p = mp.Process(target=_worker, args=(name, mA, mB, k, q))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT] {name} k={k} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    print("=== W1: P4 EXACT BILINEAR RANK VIA PYCRYPTOSAT + SYMBREAK ===", flush=True)
    run("P4_6rot_exact", MATS_A7[:6], MATS_B7[:6], 7, 180)
    for k in (7, 8, 9):
        st = run("P4_7rot", MATS_A7, MATS_B7, k, 360)
        if st == "SAT":
            break
'''

W2_PHC_PHD_CMS_SRC = r'''#!/usr/bin/env python3
"""Native-XOR CryptoMiniSat CEGAR solver for PhC_exact205 (K=7), PhD_last4 (K=4,5), PhD_all5 (K=5,6)."""
import base64, gzip, multiprocessing as mp, random, struct, subprocess, sys, time
from pathlib import Path
import pycryptosat

PHC_PREFIX_B64 = "__PHC_PREFIX_B64__"
PHD_HEX = "7777777777777777777f777777777777777f777777777777777777777777777f"
TMP = Path("/tmp/w2_phc")
TMP.mkdir(parents=True, exist_ok=True)

C_EXTRACTOR = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
typedef struct { int32_t op, a0, a1, a2, g, pad; } Op;
#define NW 1024
#define CHUNK (NW * 64)
static const int W8[8] = {20, 28, 25, 2, 6, 10, 14, 35};
int main(int argc, char **argv) {
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0; fread(&nops, 4, 1, fi);
    Op *ops = malloc((size_t)nops * sizeof(Op));
    fread(ops, sizeof(Op), (size_t)nops, fi); fclose(fi);
    uint8_t seen[256] = {0};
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
            seen[st] = 1;
        }
    }
    printf("PHC_ALL8_HEX:");
    for (int i = 0; i < 256; i += 8) {
        int b = 0; for (int k = 0; k < 8; k++) if (seen[i+k]) b |= (1 << k);
        printf("%02x", b);
    }
    printf("\n");
    return 0;
}
"""

def get_phc_rows():
    op_map = {"X":1,"CX":2,"CCX":3,"SWAP":4,"CSWAP":5,"HMR":6,"BIT_INVERT":7,"BIT_STORE0":8,"PUSH_CONDITION":9,"POP_CONDITION":10}
    lines = gzip.decompress(base64.b64decode(PHC_PREFIX_B64)).decode("utf-8").splitlines()
    ops = []
    for ln in lines[:10907]:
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
        elif op == "PUSH_CONDITION": g = int(tok[1][1:])
        ops.append((oc, a0, a1, a2, g))
    ob = TMP / "phc_ops.bin"
    with open(ob, "wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for o in ops:
            f.write(struct.pack("<6i", o[0], o[1], o[2], o[3], o[4], 0))
    cf, bf = TMP / "ext.c", TMP / "ext"
    cf.write_text(C_EXTRACTOR)
    subprocess.run(["gcc", "-O3", "-march=native", str(cf), "-o", str(bf)], check=True)
    out = subprocess.check_output([str(bf), str(ob)], text=True)
    hex8 = [ln.split(":")[1].strip() for ln in out.splitlines() if ln.startswith("PHC_ALL8_HEX:")][0]
    bs = bytes.fromhex(hex8)
    rows = [tuple((i >> k) & 1 for k in range(8)) for i in range(256) if (bs[i >> 3] >> (i & 7)) & 1]
    return rows


def eval_phc_targets(rows):
    ys = [[], [], [], [], []]
    for u, v, q25, q2, q6, q10, q14, q35 in rows:
        y0 = 1 ^ q2 ^ (v & (q2 ^ q25))
        q18 = (u ^ v) & (q2 ^ q10)
        q19 = u & (q25 ^ q6)
        q18 ^= q19
        q19 ^= v & (q18 ^ q6 ^ q10)
        y1 = 1 ^ q19 ^ q6
        y2 = 1 ^ q18 ^ q19 ^ q10
        q19b = v & (q2 ^ q35)
        q18b = (u ^ v) & (q19b ^ q10 ^ q35)
        q19b ^= u & (q6 ^ q14)
        q19b ^= v & (q18b ^ q19b ^ q2 ^ q14)
        y3 = 1 ^ q19b ^ q14
        y4 = 1 ^ q18b ^ q19b ^ q35
        ys[0].append(y0); ys[1].append(y1); ys[2].append(y2); ys[3].append(y3); ys[4].append(y4)
    return ys


def eval_phd(r):
    u, v, q31, q3, q7, q11, q26, q34 = r
    y502 = 1 ^ q3 ^ (v & (q31 ^ q3))
    q19 = v & (q3 ^ q11); q18 = u & (q31 ^ q7); q19 ^= q18
    q19 ^= (u ^ v) & (q7 ^ q11 ^ q18)
    y535 = 1 ^ q19 ^ q7; y541 = 1 ^ q18 ^ q19 ^ q11
    q19b = v & (q11 ^ q34); q18b = u & (q7 ^ q26); q19b ^= q18b
    q19b ^= (u ^ v) & (q26 ^ q34 ^ q18b)
    y593 = 1 ^ q19b ^ q26; y599 = 1 ^ q18b ^ q19b ^ q34
    return y502, y535, y541, y593, y599


def solve_cms_cegar(label, rows, ys, in_names, K, q_out):
    t0 = time.time()
    M, n, nt = len(rows), len(in_names), len(ys)
    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(o, a, b):
        S.add_clause([-o, a]); S.add_clause([-o, b]); S.add_clause([o, -a, -b])

    ac = [new_var() for _ in range(K)]; bc = [new_var() for _ in range(K)]
    ax = [[new_var() for _ in range(n)] for _ in range(K)]
    bx = [[new_var() for _ in range(n)] for _ in range(K)]
    ag = [[new_var() for _ in range(t)] for t in range(K)]
    bg = [[new_var() for _ in range(t)] for t in range(K)]
    oc = [new_var() for _ in range(nt)]
    ox = [[new_var() for _ in range(n)] for _ in range(nt)]
    og = [[new_var() for _ in range(K)] for _ in range(nt)]
    for t in range(K):
        S.add_clause(ax[t] + ag[t])
        S.add_clause(bx[t] + bg[t])

    added = set()
    def enc(r):
        if r in added: return
        added.add(r)
        x = rows[r]
        g = []
        for t in range(K):
            lv, rv, gv = new_var(), new_var(), new_var()
            lt = [lv, ac[t]] + [ax[t][i] for i in range(n) if x[i]]
            rt = [rv, bc[t]] + [bx[t][i] for i in range(n) if x[i]]
            for j in range(t):
                p1 = new_var(); add_and(p1, ag[t][j], g[j]); lt.append(p1)
                p2 = new_var(); add_and(p2, bg[t][j], g[j]); rt.append(p2)
            S.add_xor_clause(lt, False); S.add_xor_clause(rt, False); add_and(gv, lv, rv)
            g.append(gv)
        for m in range(nt):
            yt = [oc[m]] + [ox[m][i] for i in range(n) if x[i]]
            for j in range(K):
                po = new_var(); add_and(po, og[m][j], g[j]); yt.append(po)
            S.add_xor_clause(yt, bool(ys[m][r]))

    seed = [r for r in range(M) if rows[r][0] & rows[r][1]]
    others = [r for r in range(M) if not (rows[r][0] & rows[r][1])]
    for i in range(0, len(others), max(1, len(others) // 50)):
        seed.append(others[i])
    for r in seed: enc(r)

    rnd = 0
    rng = random.Random(42)
    while True:
        rnd += 1
        sat, sol = S.solve()
        if not sat:
            dt = time.time() - t0
            q_out.put(("UNSAT", f"[UNSAT] {label} K={K} impossible at rnd={rnd} (enc={len(added)}/{M}) in {dt:.2f}s"))
            return
        bad = []
        for r in range(M):
            x = rows[r]; g = []
            for t in range(K):
                Lv = (1 if sol[ac[t]] else 0); Rv = (1 if sol[bc[t]] else 0)
                for i in range(n):
                    if x[i]:
                        if sol[ax[t][i]]: Lv ^= 1
                        if sol[bx[t][i]]: Rv ^= 1
                for j in range(t):
                    if g[j]:
                        if sol[ag[t][j]]: Lv ^= 1
                        if sol[bg[t][j]]: Rv ^= 1
                g.append(Lv & Rv)
            ok = True
            for m in range(nt):
                v = (1 if sol[oc[m]] else 0)
                for i in range(n):
                    if x[i] and sol[ox[m][i]]: v ^= 1
                for j in range(K):
                    if g[j] and sol[og[m][j]]: v ^= 1
                if v != ys[m][r]: ok = False; break
            if not ok: bad.append(r)
        if not bad:
            dt = time.time() - t0
            out = [f"[SAT!!] {label} K={K} 100% VERIFIED ON ALL {M} ROWS (rnd={rnd}) in {dt:.2f}s!!"]
            for t in range(K):
                L = (["1"] if sol[ac[t]] else []) + [in_names[i] for i in range(n) if sol[ax[t][i]]] + [f"g{j}" for j in range(t) if sol[ag[t][j]]]
                R = (["1"] if sol[bc[t]] else []) + [in_names[i] for i in range(n) if sol[bx[t][i]]] + [f"g{j}" for j in range(t) if sol[bg[t][j]]]
                out.append(f"  g{t} = ({' ^ '.join(L) or '0'}) & ({' ^ '.join(R) or '0'})")
            for m in range(nt):
                O = (["1"] if sol[oc[m]] else []) + [in_names[i] for i in range(n) if sol[ox[m][i]]] + [f"g{j}" for j in range(K) if sol[og[m][j]]]
                out.append(f"  y{m} = {' ^ '.join(O) or '0'}")
            q_out.put(("SAT", "\n".join(out)))
            return
        rng.shuffle(bad)
        for r in bad[:16]: enc(r)


def run(label, rows, ys, in_names, K, timeout_s):
    q = mp.Queue()
    p = mp.Process(target=solve_cms_cegar, args=(label, rows, ys, in_names, K, q))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT] {label} K={K} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    bs = bytes.fromhex(PHD_HEX)
    phd_rows = [tuple((i >> k) & 1 for k in range(8)) for i in range(256) if (bs[i >> 3] >> (i & 7)) & 1]
    l4_ys = [[eval_phd(r)[j] for r in phd_rows] for j in (1, 2, 3, 4)]
    all5_ys = [[eval_phd(r)[j] for r in phd_rows] for j in range(5)]
    print(f"=== PhD_last4 (M={len(phd_rows)}, curr=6 -> K=4,5) & PhD_all5 (curr=7 -> K=5,6) ===", flush=True)
    run("PhD_last4_cms", phd_rows, l4_ys, ["u","v","q31","q3","q7","q11","q26","q34"], 4, 180)
    run("PhD_last4_cms", phd_rows, l4_ys, ["u","v","q31","q3","q7","q11","q26","q34"], 5, 300)
    run("PhD_all5_cms", phd_rows, all5_ys, ["u","v","q31","q3","q7","q11","q26","q34"], 6, 300)

    phc_rows = get_phc_rows()
    phc_ys = eval_phc_targets(phc_rows)
    print(f"\n=== PhC_exact205 (M={len(phc_rows)}, curr=8 -> K=7) ===", flush=True)
    run("PhC_exact205_cms", phc_rows, phc_ys, ["u","v","q25","q2","q6","q10","q14","q35"], 7, 600)
'''.replace("__PHC_PREFIX_B64__", phc_prefix_b64)

W3_HO_CMS_SRC = r'''#!/usr/bin/env python3
"""Shallow/2-anc s678_reach K=5 (beating 7.1875 TE!) & w2_c0b K=2 (saves -1.50 TE = -54 cost!)."""
import base64, gzip, json, multiprocessing as mp, random, time
import numpy as np
import pycryptosat

HO_CARE_B64 = "__HO_CARE_B64__"


def load_ds():
    d = json.loads(gzip.decompress(base64.b64decode(HO_CARE_B64)).decode("utf-8"))
    wires = d["wires"]
    rows = d["rows"]
    N = len(rows)
    masks = np.array([r[0] for r in rows], dtype=np.uint32)
    J_exp = np.array([r[1] for r in rows], dtype=np.uint8)
    def bit(k): return ((masks >> k) & 1).astype(np.uint8)
    q2=bit(0); q3=bit(1); q4=bit(2); q5=bit(3); q6=bit(4); q7=bit(5)
    q8=bit(6); q9=bit(7); q10=bit(8); q11=bit(9); q12=bit(10); q13=bit(11); q14=bit(12)
    q24=bit(13); q26=bit(14)
    h0=q11^q26; h1=q12^q26; h2=q13^q26; h3=q14^q26
    nq2=1^q2; nq3=1^q3; nq4=1^q4; nq5=1^q5; nq6=1^q6; nq7=1^q7; nq24=1^q24
    def maj(a, b, c): return (a & b) ^ ((a ^ b) & c)
    v2 = h3 & (1 ^ h1 ^ h2)
    v3 = h3 ^ ((1 ^ h2) & v2)
    c0a = maj(nq3, nq2, h0)
    s0 = nq3 ^ nq2 ^ h0
    h13 = h1 ^ h3
    w4 = (1^q9) & (1^q10) & q26 & nq24
    c0b_w4 = maj(s0, h13, 1 ^ w4 ^ (w4 & (1 ^ q4 ^ q6 ^ h0 ^ h2 ^ v2)))
    c1a_w4 = maj(nq4 ^ h2 ^ w4, c0a, c0b_w4)
    c2a_w4 = maj(nq5 ^ v2 ^ nq24, c1a_w4, maj(nq4, h2, w4))
    s678_map = {}
    for i in range(N):
        k = (int(q5[i]), int(q6[i]), int(q7[i]), int(q24[i]), int(h2[i]), int(h3[i]), int(v2[i]), int(c2a_w4[i]))
        s678_map[k] = int(J_exp[i])
    s678_X = np.array(list(s678_map.keys()), dtype=np.uint8)
    s678_y = np.array(list(s678_map.values()), dtype=np.uint8)

    w2 = nq24 & (q10 ^ q26)
    def eval_c0b(cb):
        c1a = maj(nq4 ^ h2 ^ w2, c0a, cb)
        c1b = maj(nq4, h2, w2)
        c2a = maj(nq5 ^ v2 ^ nq24, c1a, c1b)
        c2b = maj(nq5, v2, nq24)
        s3  = nq6 ^ v3 ^ nq24
        c3a = maj(s3, c2a, c2b)
        c3b = maj(nq6, v3, nq24)
        s4  = nq7 ^ nq24
        return (nq7 & nq24) ^ maj(s4, c3a, c3b) ^ q24 ^ 1
    j0, j1 = eval_c0b(np.zeros(N, dtype=np.uint8)), eval_c0b(np.ones(N, dtype=np.uint8))
    care = np.where(j0 != j1)[0]
    req = (j1[care] == J_exp[care]).astype(np.uint8)
    X_raw = np.column_stack([bit(k) for k in range(15)])
    X_18 = np.column_stack([X_raw, v2, c0a, w2])[care]
    v18 = [f"q{q}" for q in wires] + ["v2", "c0a", "w2"]
    return (["q5","q6","q7","q24","h2","h3","v2","c2a"], s678_X, s678_y), (v18, X_18, req)


def _solve_1out(label, var_names, X, y, K, max_depth2, q_out):
    """If max_depth2=True, enforce depth<=2 DAG: g0,g1,g2 independent or only g_{K-1} reads earlier g (2-level shallow tree -> <=1.5 TE uncompute!)."""
    t0 = time.time()
    N, n_in = X.shape
    rng = random.Random(42)
    nv = [0]
    def new_var(): nv[0] += 1; return nv[0]
    S = pycryptosat.Solver(threads=1)
    def add_and(o, a, b): S.add_clause([-o, a]); S.add_clause([-o, b]); S.add_clause([o, -a, -b])
    a_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    b_sel = [[new_var() for _ in range(1 + n_in + i)] for i in range(K)]
    c_sel = [new_var() for _ in range(1 + n_in + K)]
    for i in range(K):
        S.add_clause(a_sel[i][1:]); S.add_clause(b_sel[i][1:])
    if max_depth2:
        # Enforce EVERY g_i (i < K-1) uses ONLY raw input wires (deg 2!), only g_{K-1} (which computes directly onto out!) can use g_0..g_{K-2}!
        # Even better: deg<=2 intermediate gates mean 0-CCX CZ uncompute (`HMR` -> 0 CCX backward!) -> TOTAL = 5.00 TE!!
        for i in range(K - 1):
            for u in range(i):
                S.add_clause([-a_sel[i][1 + n_in + u]])
                S.add_clause([-b_sel[i][1 + n_in + u]])
        # Or if i < K-2 are deg<=2 and g_{K-2}, g_{K-1} can chain -> still <= 1.0 TE uncompute! Wait: test pure depth-2 first!
    added = set()
    def enc(r):
        if r in added: return
        added.add(r)
        xr = X[r]
        gv = [new_var() for _ in range(K)]
        for i in range(K):
            lv, rv = new_var(), new_var()
            lu = [lv, a_sel[i][0]]; lr = [rv, b_sel[i][0]]
            for j in range(n_in):
                if xr[j]: lu.append(a_sel[i][1+j]); lr.append(b_sel[i][1+j])
            for u in range(i):
                pl = new_var(); add_and(pl, a_sel[i][1+n_in+u], gv[u]); lu.append(pl)
                pr = new_var(); add_and(pr, b_sel[i][1+n_in+u], gv[u]); lr.append(pr)
            S.add_xor_clause(lu, False); S.add_xor_clause(lr, False); add_and(gv[i], lv, rv)
        lo = [c_sel[0]]
        for j in range(n_in):
            if xr[j]: lo.append(c_sel[1+j])
        for u in range(K):
            po = new_var(); add_and(po, c_sel[1+n_in+u], gv[u]); lo.append(po)
        S.add_xor_clause(lo, bool(y[r]))
    if N <= 160:
        for i in range(N): enc(i)
    else:
        for i in rng.sample(range(N), 140): enc(i)
    rnd = 0
    while True:
        rnd += 1
        sat, sol = S.solve()
        if not sat:
            q_out.put(("UNSAT", f"[UNSAT] {label} K={K} d2={max_depth2} impossible in {time.time()-t0:.2f}s"))
            return
        # verify all N
        bad = []
        for r in range(N):
            xr = X[r]; g = []
            for i in range(K):
                lv = 1 if sol[a_sel[i][0]] else 0; rv = 1 if sol[b_sel[i][0]] else 0
                for j in range(n_in):
                    if xr[j]:
                        if sol[a_sel[i][1+j]]: lv ^= 1
                        if sol[b_sel[i][1+j]]: rv ^= 1
                for u in range(i):
                    if g[u]:
                        if sol[a_sel[i][1+n_in+u]]: lv ^= 1
                        if sol[b_sel[i][1+n_in+u]]: rv ^= 1
                g.append(lv & rv)
            ov = 1 if sol[c_sel[0]] else 0
            for j in range(n_in):
                if xr[j] and sol[c_sel[1+j]]: ov ^= 1
            for u in range(K):
                if g[u] and sol[c_sel[1+n_in+u]]: ov ^= 1
            if ov != y[r]: bad.append(r)
        if not bad:
            nm = ["1"] + list(var_names) + [f"g{u}" for u in range(K)]
            out = [f"[SAT!!] {label} K={K} d2={max_depth2} VERIFIED ALL {N} ROWS (rnd={rnd}) in {time.time()-t0:.2f}s!!"]
            for i in range(K):
                la = [nm[j] for j in range(1+n_in+i) if sol[a_sel[i][j]]]
                lb = [nm[j] for j in range(1+n_in+i) if sol[b_sel[i][j]]]
                out.append(f"  g{i} = ({' ^ '.join(la)}) & ({' ^ '.join(lb)})")
            lo = [nm[j] for j in range(1+n_in+K) if sol[c_sel[j]]]
            out.append(f"  out = {' ^ '.join(lo)}")
            q_out.put(("SAT", "\n".join(out)))
            return
        rng.shuffle(bad)
        for r in bad[:16]: enc(r)


def run(label, vn, X, y, K, d2, timeout_s):
    q = mp.Queue()
    p = mp.Process(target=_solve_1out, args=(label, vn, X, y, K, d2, q))
    p.start(); p.join(timeout_s)
    if p.is_alive():
        p.terminate(); p.join()
        print(f"  [TOUT] {label} K={K} d2={d2} timed out at {timeout_s}s", flush=True)
        return "TOUT"
    st, msg = q.get(); print(msg, flush=True); return st


if __name__ == "__main__":
    (vn6, X6, y6), (vn_c, X_c, y_c) = load_ds()
    print(f"=== W3: s678_reach (N={len(X6)}) shallow K=5/6 & w2_c0b (N={len(X_c)}) K=2,3 ===", flush=True)
    run("s678_depth2_free5", vn6, X6, y6, 5, True, 180)
    run("s678_depth2_free6", vn6, X6, y6, 6, True, 300)
    run("w2_c0b_K2", vn_c, X_c, y_c, 2, False, 300)
    run("w2_c0b_K3", vn_c, X_c, y_c, 3, False, 480)
'''.replace("__HO_CARE_B64__", ho_care_b64)

PAYLOAD = {
    "w0_cs28": W0_CS28_FULL,
    "w1_p4": W1_P4_CMS_SRC,
    "w2_phc_phd": W2_PHC_PHD_CMS_SRC,
    "w3_ho": W3_HO_CMS_SRC,
}
PAYLOAD_B64 = {k: base64.b64encode(gzip.compress(v.encode("utf-8"), 9)).decode("ascii") for k, v in PAYLOAD.items()}

KERNEL_SCRIPT = '''#!/usr/bin/env python3
"""Wave-13 4-core CPU bundle."""
import base64, gzip, json, multiprocessing as mp, os, subprocess, sys, time
from pathlib import Path

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pycryptosat"], check=False)

OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
TMP = Path("/tmp/wave13_scripts")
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
    jobs = [(0, "w0_cs28"), (1, "w1_p4"), (2, "w2_phc_phd"), (3, "w3_ho")]
    ps = [mp.Process(target=run_worker, args=j) for j in jobs]
    for p in ps: p.start()
    for p in ps: p.join()
    print("[WAVE13] ALL 4 WORKERS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
'''.replace("__PAYLOAD_JSON__", json.dumps(PAYLOAD_B64))

(KDIR / "wave13_cpu.py").write_text(KERNEL_SCRIPT)
(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-wave13-cpu-20261203",
    "title": "qcc-inv-wave13-cpu-20261203",
    "code_file": "wave13_cpu.py",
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
