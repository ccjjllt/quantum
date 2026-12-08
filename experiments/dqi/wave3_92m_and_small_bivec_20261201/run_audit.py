"""Wave-3 Strike A (v2 - fixed reduce_all):
1. Deep dissection of:
   - @92130891 (35 x 84 = 2,883 CCX ping-pong chain: full L/R/Out/shared-scalar structure!)
   - @82967889 (1,260 CCX), @130239068 (1,428 CCX), @85657195 (1,218 CCX), @82811735 (84), @89928026 (198)
     (picking LARGEST pure block in each window!)
2. Fixed 4-core OpenMP C bivector flip-graph + Sp(4,2) + Plus-1 search on:
   - w115478_stg1 (r0=13, din=8, dout=8 -> 18+ instances = 486+ exec T/shot!)
   - w114416_12T  (r0=12, din=12, dout=6 -> 8 instances = 95 exec T/shot!)
   - w114655_14T  (r0=14, din=12, dout=6 -> 1 instance = 14 exec T/shot!)
   - gf8_k2       (r0=12, din=9, dout=6 -> shared-scalar GF(8) k=2 -> if <=11, cuts w92130_2883 35x84 by -245 T!)
   - gf16_k2      (r0=18, din=12, dout=8 -> shared-scalar GF(16) k=2 -> if <=16, cuts 2x42 by -4 T/site!)
   - gf8_deg1x1   (r0=18, din=12, dout=9 -> deg-1 x deg-1 over GF(8)!)
"""
import collections
import gc
import glob
import json
import lzma
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/w3_92m_v2")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers")]
import kickmix as km

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log("Exported 3fb3bafb.kmx")


def rref_vecs(vecs):
    basis = {}
    for v in vecs:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in basis: x ^= basis[p]
            else: basis[p] = x; break
    pivs = sorted(basis.keys())
    for p in pivs:
        for q in pivs:
            if q > p and ((basis[q] >> p) & 1):
                basis[q] ^= basis[p]
    return tuple(basis[p] for p in reversed(pivs))


WINDOWS = {
    "w82811_84":    (82811730, 82830000),
    "w82967_1260":  (82967880, 83060000),
    "w85657_1218":  (85657190, 85800000),
    "w89928_198":   (89928020, 89955000),
    "w92130_2883":  (92130885, 92166200),
    "w114416_12T":  (114416338, 114416560),
    "w114655_14T":  (114655126, 114655374),
    "w115478_stg1": (115478716, 115478980),
    "w130239_1428": (130239060, 130420000),
}
captured = {k: [] for k in WINDOWS}
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82811730: continue
        if L > 130420000: break
        for k, (lo, hi) in WINDOWS.items():
            if lo <= L < hi:
                captured[k].append((L, raw.rstrip()))
kmx_3fb.unlink()
log("Captured all 9 target windows!")

report = {"windows": {}, "bivector": {}}


# 1. Deep dissection of w92130_2883!
def dissect_92m(lines):
    dirty = set()
    sub = []
    subs = []
    for L, s in lines:
        p = s.split()
        if not p: continue
        op = p[0]
        if op not in ("CX", "X", "CCX") or "if" in p:
            if sub: subs.append(sub); sub = []; dirty = set()
            continue
        if op == "CX":
            if p[1] in dirty: dirty.add(p[2])
            sub.append((L, op, p[1:]))
        elif op == "X":
            sub.append((L, op, p[1:]))
        elif op == "CCX":
            a, b, t = p[1], p[2], p[3]
            if a in dirty or b in dirty:
                subs.append(sub); sub = []; dirty = set()
            sub.append((L, op, p[1:]))
            dirty.add(t)
    if sub: subs.append(sub)
    log(f"=== w92130_2883: {len(subs)} pure sublayers ===")
    rows = []
    for idx, sl in enumerate(subs):
        ccxs = [x for x in sl if x[1] == "CCX"]
        if len(ccxs) < 10: continue
        lin, nl, Ls, Rs = {}, {}, [], []
        for L, op, args in sl:
            if op == "CX":
                c, t = int(args[0][1:]), int(args[1][1:])
                lin[t] = lin.get(t, 1 << t) ^ lin.get(c, 1 << c)
                nl[t] = nl.get(t, 0) ^ nl.get(c, 0)
            elif op == "CCX":
                a, b, t = int(args[0][1:]), int(args[1][1:]), int(args[2][1:])
                Ls.append(lin.get(a, 1 << a)); Rs.append(lin.get(b, 1 << b))
                nl[t] = nl.get(t, 0) ^ (1 << (len(Ls) - 1))
        bL, bR = rref_vecs(Ls), rref_vecs(Rs)
        out_qs = sorted(q for q, m in nl.items() if m)
        l_qs = sorted(q for q in range(900) if any((v >> q) & 1 for v in bL))
        r_qs = sorted(q for q in range(900) if any((v >> q) & 1 for v in bR))
        # Check if 84 CCX splits into TWO 42-CCX chunks sharing the SAME 12-dim R subspace!
        chunk_info = None
        if len(Ls) == 84:
            c0L, c0R = rref_vecs(Ls[:42]), rref_vecs(Rs[:42])
            c1L, c1R = rref_vecs(Ls[42:]), rref_vecs(Rs[42:])
            chunk_info = {
                "c0_dims": [len(c0L), len(c0R)], "c1_dims": [len(c1L), len(c1R)],
                "same_R": (c0R == c1R), "same_L": (c0L == c1L),
                "c0_out_n": sum(1 for q, m in nl.items() if m & ((1 << 42) - 1)),
                "c1_out_n": sum(1 for q, m in nl.items() if m >> 42),
                "out_overlap": sum(1 for q, m in nl.items() if (m & ((1 << 42) - 1)) and (m >> 42)),
            }
        rec = {
            "idx": idx, "start_L": sl[0][0], "end_L": sl[-1][0], "n_ccx": len(Ls),
            "rkL": len(bL), "rkR": len(bR), "n_out": len(out_qs),
            "n_lqs": len(l_qs), "n_rqs": len(r_qs),
            "l_qs": l_qs, "r_qs": r_qs, "out_qs": out_qs,
            "chunk_info": chunk_info,
        }
        rows.append(rec)
        if idx < 8 or idx >= len(subs) - 3:
            log(f"  sub#{idx:2d} [@{sl[0][0]}]: n={len(Ls):3d} rkL={len(bL):2d} rkR={len(bR):2d} out={len(out_qs):2d} | L_qs({len(l_qs)})={l_qs[:8]} | R_qs={r_qs} | out={out_qs} | chunk={chunk_info}")
    # Check distinct L_qs, R_qs, and common out_qs across the n=84 sublayers!
    r_sets = collections.Counter(tuple(r["r_qs"]) for r in rows if r["n_ccx"] == 84)
    l_sets = collections.Counter(tuple(r["l_qs"]) for r in rows if r["n_ccx"] == 84)
    out_freq = collections.Counter(q for r in rows if r["n_ccx"] == 84 for q in r["out_qs"])
    log(f"  84-CCX count={sum(1 for r in rows if r['n_ccx']==84)} | distinct R_qs={len(r_sets)} ({list(r_sets.values())}) | distinct L_qs={len(l_sets)} (top5={list(l_sets.values())[:5]})")
    log(f"  Most frequent out_qs across 84-CCX sublayers: {out_freq.most_common(16)}")
    report["windows"]["w92130_2883"] = {
        "n_subs": len(rows), "n_84": sum(1 for r in rows if r["n_ccx"] == 84),
        "distinct_R": len(r_sets), "distinct_L": len(l_sets),
        "top_out_qs": out_freq.most_common(24),
        "sample_subs": rows[:8] + rows[-3:],
    }


dissect_92m(captured["w92130_2883"])


# 2. Dissect LARGEST pure block in each multiblock window!
def dissect_largest(name, lines):
    blks = []
    cur = []
    ccx_cnt = 0
    for L, s in lines:
        p = s.split()
        if not p: continue
        op = p[0]
        if op in ("CX", "X", "CCX") and "if" not in p:
            cur.append((L, op, p[1:]))
            if op == "CCX": ccx_cnt += 1
        else:
            if ccx_cnt >= 20: blks.append((ccx_cnt, cur))
            cur = []; ccx_cnt = 0
    if ccx_cnt >= 20: blks.append((ccx_cnt, cur))
    blks.sort(key=lambda x: -x[0])
    log(f"=== {name}: top pure blocks={[b[0] for b in blks[:5]]} ===")
    if not blks: return
    _, blk = blks[0]
    lin, nl, ccxs, deps = {}, {}, [], 0
    for L, op, args in blk:
        if op == "CX":
            c, t = int(args[0][1:]), int(args[1][1:])
            lin[t] = lin.get(t, 1 << t) ^ lin.get(c, 1 << c)
            nl[t] = nl.get(t, 0) ^ nl.get(c, 0)
        elif op == "CCX":
            a, b, t = int(args[0][1:]), int(args[1][1:]), int(args[2][1:])
            dep = bool(nl.get(a, 0) or nl.get(b, 0))
            if dep: deps += 1
            ccxs.append((L, lin.get(a, 1 << a), lin.get(b, 1 << b), dep))
            nl[t] = nl.get(t, 0) ^ (1 << (len(ccxs) - 1))
    n = len(ccxs)
    bL, bR = rref_vecs([x[1] for x in ccxs]), rref_vecs([x[2] for x in ccxs])
    out_qs = sorted(q for q, m in nl.items() if m)
    info = {"start_L": blk[0][0], "end_L": blk[-1][0], "n_ccx": n, "deps": deps, "rkL": len(bL), "rkR": len(bR), "n_out": len(out_qs)}
    log(f"  largest @{blk[0][0]}..{blk[-1][0]}: n_ccx={n}, deps={deps}, rkL={len(bL)}, rkR={len(bR)}, n_out={len(out_qs)}")
    if n >= 84 and deps == 0:
        for step in (42, 99):
            if n % step == 0:
                subL, subR = collections.Counter(), collections.Counter()
                dims, out_counts = [], []
                for off in range(0, n, step):
                    sl = ccxs[off:off+step]
                    slL, slR = rref_vecs([x[1] for x in sl]), rref_vecs([x[2] for x in sl])
                    dims.append((len(slL), len(slR)))
                    subL[slL] += 1; subR[slR] += 1
                    mask = ((1 << step) - 1) << off
                    out_counts.append(sum(1 for q, m in nl.items() if m & mask))
                log(f"  step={step}: {n//step} chunks | dims[:8]={dims[:8]} | out_per_chunk[:8]={out_counts[:8]} | unique_L={len(subL)} top={[c for _,c in subL.most_common(5)]} | unique_R={len(subR)} top={[c for _,c in subR.most_common(5)]}")
                info[f"step_{step}"] = {"n_chunks": n//step, "unique_L": len(subL), "unique_R": len(subR), "top_L": [c for _,c in subL.most_common(5)], "top_R": [c for _,c in subR.most_common(5)], "out_per_chunk": out_counts[:10]}
    report["windows"][name] = info


for nm in ("w82967_1260", "w130239_1428", "w85657_1218", "w82811_84", "w89928_198"):
    dissect_largest(nm, captured[nm])


# 3. Extract small tensors + synthetic GF(8)/GF(16) shared-scalar/poly tensors!
def extract_small(lines):
    qmap = {}
    def qid(q):
        i = qmap.get(q)
        if i is None: i = len(qmap); qmap[q] = i
        return i
    lin, nl, Ls, Rs = [], [], [], []
    for L, s in lines:
        p = s.split()
        if not p: continue
        op = p[0]
        if op == "CX":
            c, t = qid(int(p[1][1:])), qid(int(p[2][1:]))
            while len(lin) < len(qmap): i=len(lin); lin.append(1<<i); nl.append(0)
            lin[t] ^= lin[c]; nl[t] ^= nl[c]
        elif op == "CCX":
            a, b, t = qid(int(p[1][1:])), qid(int(p[2][1:])), qid(int(p[3][1:]))
            while len(lin) < len(qmap): i=len(lin); lin.append(1<<i); nl.append(0)
            assert nl[a] == 0 and nl[b] == 0
            Ls.append(lin[a]); Rs.append(lin[b]); nl[t] ^= (1 << (len(Ls) - 1))
    in_b = rref_vecs(Ls + Rs)
    pivs = [v.bit_length() - 1 for v in in_b]
    def enc(v):
        c = 0; x = v
        for i, (bv, p) in enumerate(zip(in_b, pivs)):
            if (x >> p) & 1: x ^= bv; c |= (1 << i)
        assert x == 0; return c
    Lc = [enc(v) for v in Ls]; Rc = [enc(v) for v in Rs]
    out_vecs = [m for m in nl if m]
    br, sel = [], []
    for m in out_vecs:
        x = m
        for bv in br:
            if (x >> (bv.bit_length() - 1)) & 1: x ^= bv
        if x: br.append(x); br.sort(reverse=True); sel.append(m)
    Oc = [sum(((sel[j] >> t) & 1) << j for j in range(len(sel))) for t in range(len(Ls))]
    return len(Ls), len(in_b), len(sel), Lc, Rc, Oc


def gf_mul_poly(a, b, mod, m):
    res = 0
    for i in range(m):
        if (a >> i) & 1: res ^= (b << i)
    for i in range(2 * m - 2, m - 1, -1):
        if (res >> i) & 1: res ^= (mod << (i - m))
    return res


def make_gf8_shared_k2():
    # GF(8) = GF(2)[x]/(x^3+x+1), mod=0b1011. Rank-6 bilinear scheme for 1 mult, duplicated for k=2 targets sharing a (bits 0..2), b0 (3..5), b1 (6..8)!
    # Use schoolbook (9 terms -> reduce_all or direct rank-6 known scheme)!
    # Explicit rank-6 GF(8) mult:
    # m0=a0*b0, m1=a1*b1, m2=a2*b2, m3=(a0+a1)*(b0+b1), m4=(a0+a2)*(b0+b2), m5=(a1+a2)*(b1+b2)
    # p0=m0, p1=m3+m0+m1, p2=m4+m0+m2+m1, p3=m5+m1+m2, p4=m2 -> mod (x^3+x+1):
    # x^3=x+1, x^4=x^2+x -> c0=p0+p3, c1=p1+p3+p4, c2=p2+p4
    # c0=m0+m5+m1+m2; c1=m3+m0+m1+m5+m1+m2+m2=m3+m0+m5; c2=m4+m0+m2+m1+m2=m4+m0+m1
    L6 = [0b001, 0b010, 0b100, 0b011, 0b101, 0b110]
    R6 = [0b001, 0b010, 0b100, 0b011, 0b101, 0b110]
    O6 = [0b111, 0b101, 0b001, 0b010, 0b100, 0b011] # verify!
    for a in range(8):
        for b in range(8):
            acc = 0
            for l, r, o in zip(L6, R6, O6):
                if (bin(a & l).count("1") & 1) & (bin(b & r).count("1") & 1): acc ^= o
            assert acc == gf_mul_poly(a, b, 0b1011, 3), (a, b, acc)
    Ls, Rs, Os = [], [], []
    for k in range(2):
        for l, r, o in zip(L6, R6, O6):
            Ls.append(l); Rs.append(r << (3 + 3 * k)); Os.append(o << (3 * k))
    return 12, 9, 6, Ls, Rs, Os


def make_gf8_deg1x1():
    # (a0 + a1 y)(b0 + b1 y) over GF(8): c0 = a0 b0, c2 = a1 b1, c1 = (a0+a1)(b0+b1) + a0 b0 + a1 b1 (18 CCX)
    L6 = [0b001, 0b010, 0b100, 0b011, 0b101, 0b110]
    R6 = [0b001, 0b010, 0b100, 0b011, 0b101, 0b110]
    O6 = [0b111, 0b101, 0b001, 0b010, 0b100, 0b011]
    Ls, Rs, Os = [], [], []
    # inputs: a0(0..2), a1(3..5), b0(6..8), b1(9..11); outs: c0(0..2), c1(3..5), c2(6..8)
    for (la, rb, oc) in [(1, 1, 0b011), (2, 2, 0b110), (3, 3, 0b010)]:
        for l, r, o in zip(L6, R6, O6):
            lv = (l if (la & 1) else 0) | ((l << 3) if (la & 2) else 0)
            rv = ((r << 6) if (rb & 1) else 0) | ((r << 9) if (rb & 2) else 0)
            ov = (o if (oc & 1) else 0) | ((o << 3) if (oc & 2) else 0) | ((o << 6) if (oc & 4) else 0)
            Ls.append(lv); Rs.append(rv); Os.append(ov)
    return 18, 12, 9, Ls, Rs, Os


def make_gf16_shared_k2():
    # GF(16) = GF(2)[x]/(x^4+x+1), mod=0b10011. Rank-9 Karatsuba over GF(4) or 4-bit Karatsuba:
    # Split a=aL+x^2 aH, b=bL+x^2 bH (each 2-bit: 3 mults per 2-bit -> 3x3 = 9 mults!)
    L3 = [0b01, 0b10, 0b11]
    # p0=l0, p2=l1, p1=l0+l1+l2 -> (m0, m1, m2) contributions to (p0, p1, p2) = (0b011, 0b110, 0b010)
    P3 = [0b011, 0b110, 0b010]
    # Combine 3 blocks (aL*bL -> deg 0..2, aH*bH -> deg 4..6, (aL+aH)(bL+bH) -> deg 2..4 + deg 0..2 + deg 4..6?
    # Wait: p(x) = A0 B0 + x^2((A0+A1)(B0+B1) + A0 B0 + A1 B1) + x^4 A1 B1
    def red4(poly7):
        res = poly7
        for i in range(6, 3, -1):
            if (res >> i) & 1: res ^= (0b10011 << (i - 4))
        return res
    L9, R9, O9 = [], [], []
    for (la, rb, sh_mask) in [(1, 1, [0, 2]), (2, 2, [4, 2]), (3, 3, [2])]:
        for l, r, p in zip(L3, L3, P3):
            lv = (l if (la & 1) else 0) | ((l << 2) if (la & 2) else 0)
            rv = (r if (rb & 1) else 0) | ((r << 2) if (rb & 2) else 0)
            ov = 0
            for sh in sh_mask: ov ^= red4(p << sh)
            L9.append(lv); R9.append(rv); O9.append(ov)
    for a in range(16):
        for b in range(16):
            acc = 0
            for l, r, o in zip(L9, R9, O9):
                if (bin(a & l).count("1") & 1) & (bin(b & r).count("1") & 1): acc ^= o
            assert acc == gf_mul_poly(a, b, 0b10011, 4), (a, b, acc)
    Ls, Rs, Os = [], [], []
    for k in range(2):
        for l, r, o in zip(L9, R9, O9):
            Ls.append(l); Rs.append(r << (4 + 4 * k)); Os.append(o << (4 * k))
    return 18, 12, 8, Ls, Rs, Os


C_SRC = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <omp.h>
typedef struct { uint64_t l, r, o; } Term;
typedef struct { uint64_t s[2]; } Rng;
static inline uint64_t xorshift128p(Rng *rng) {
    uint64_t s1 = rng->s[0], s0 = rng->s[1]; rng->s[0] = s0; s1 ^= s1 << 23;
    rng->s[1] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5); return rng->s[1] + s0;
}
static inline void canon_plane(Term *t) {
    uint64_t a = t->l, b = t->r, c = a ^ b, m1 = a, m2 = b;
    if (m2 < m1) { uint64_t tmp = m1; m1 = m2; m2 = tmp; }
    if (c < m1) { m2 = m1; m1 = c; } else if (c < m2) { m2 = c; }
    t->l = m1; t->r = m2;
}
static inline uint64_t plane_inter(const Term *x, const Term *y) {
    uint64_t xl = x->l, xr = x->r, xc = xl ^ xr, yl = y->l, yr = y->r, yc = yl ^ yr;
    if (xl == yl || xl == yr || xl == yc) return xl;
    if (xr == yl || xr == yr || xr == yc) return xr;
    if (xc == yl || xc == yr || xc == yc) return xc;
    return 0;
}
static inline uint64_t other_vec(const Term *x, uint64_t v) { return (x->l == v) ? x->r : x->l; }
static void compute_signature(const Term *ts, int n, int din, int dout, uint64_t *sig) {
    memset(sig, 0, (size_t)dout * (size_t)din * sizeof(uint64_t));
    for (int t = 0; t < n; t++) {
        uint64_t l = ts[t].l, r = ts[t].r, o = ts[t].o;
        for (int k = 0; k < dout; k++) if ((o >> k) & 1ULL) {
            uint64_t *mat = sig + (size_t)k * din, x = l;
            while (x) { int i = __builtin_ctzll(x); mat[i] ^= r; x &= x - 1; }
            x = r; while (x) { int i = __builtin_ctzll(x); mat[i] ^= l; x &= x - 1; }
        }
    }
}
static int reduce_all(Term *ts, int *pn) {
    int reduced = 0, changed = 1;
    while (changed) {
        changed = 0; int n = *pn;
        for (int i = 0; i < n; ) {
            if (ts[i].o == 0 || ts[i].l == 0 || ts[i].r == 0 || ts[i].l == ts[i].r) {
                ts[i] = ts[--n]; reduced = 1; changed = 1;
            } else { canon_plane(&ts[i]); i++; }
        }
        *pn = n;
        for (int i = 0; i < n && !changed; i++) for (int j = i + 1; j < n; j++) {
            if (ts[i].l == ts[j].l && ts[i].r == ts[j].r) {
                ts[i].o ^= ts[j].o; ts[j] = ts[--n]; *pn = n; reduced = 1; changed = 1; break;
            }
            if (ts[i].o == ts[j].o) {
                uint64_t v = plane_inter(&ts[i], &ts[j]);
                if (v) {
                    uint64_t ai = other_vec(&ts[i], v);
                    uint64_t aj = other_vec(&ts[j], v);
                    ts[i].l = v; ts[i].r = ai ^ aj;
                    ts[j] = ts[--n]; *pn = n; reduced = 1; changed = 1; break;
                }
            }
        }
    }
    return reduced;
}
static inline void sp4_resplit(Term *x, Term *y, uint64_t rnd) {
    uint64_t a = x->l, b = x->r, c = y->l, d = y->r;
    int mode = (int)(rnd & 3ULL);
    if ((rnd >> 2) & 1ULL) { uint64_t t = a; a = b; b = t; }
    if ((rnd >> 3) & 1ULL) { uint64_t t = c; c = d; d = t; }
    if ((rnd >> 4) & 1ULL) b ^= a;
    if ((rnd >> 5) & 1ULL) d ^= c;
    if (mode == 0) { x->l = a; x->r = b ^ c; y->l = a ^ d; y->r = c; }
    else if (mode == 1) { x->l = a ^ c; x->r = b; y->l = c; y->r = b ^ d; }
    else if (mode == 2) { x->l = a; x->r = b ^ d; y->l = a ^ c; y->r = d; }
    else { x->l = a ^ d; x->r = b; y->l = c ^ b; y->r = d; }
    canon_plane(x); canon_plane(y);
}
static int verify_exact(const Term *ts, int n, int din, int dout, const uint64_t *orig_sig) {
    uint64_t *sig = (uint64_t *)malloc((size_t)dout * (size_t)din * sizeof(uint64_t));
    compute_signature(ts, n, din, dout, sig);
    int ok = (memcmp(sig, orig_sig, (size_t)dout * (size_t)din * sizeof(uint64_t)) == 0);
    free(sig); return ok;
}
int main(int argc, char **argv) {
    FILE *fin = fopen(argv[1], "r"); double max_sec = atof(argv[2]);
    int n0, din, dout; if (fscanf(fin, "%d %d %d", &n0, &din, &dout) != 3) return 4;
    Term orig[64];
    for (int i = 0; i < n0; i++) {
        unsigned long long l, r, o; if (fscanf(fin, "%llu %llu %llu", &l, &r, &o) != 3) return 4;
        orig[i].l = l; orig[i].r = r; orig[i].o = o; canon_plane(&orig[i]);
    }
    fclose(fin);
    uint64_t *orig_sig = (uint64_t *)malloc((size_t)dout * (size_t)din * sizeof(uint64_t));
    compute_signature(orig, n0, din, dout, orig_sig);
    int global_best_n = n0; Term global_best[64]; memcpy(global_best, orig, (size_t)n0 * sizeof(Term));
    double t_start = omp_get_wtime(); uint64_t total_steps = 0;
    #pragma omp parallel reduction(+:total_steps)
    {
        int tid = omp_get_thread_num(); Rng rng;
        rng.s[0] = 0x9e3779b97f4a7c15ULL ^ (uint64_t)(tid + 1) * 0xbf58476d1ce4e5b9ULL ^ (uint64_t)time(NULL);
        rng.s[1] = 0x94d049bb133111ebULL ^ (uint64_t)(tid + 17) * 0x517cc1b727220a95ULL;
        for (int w = 0; w < 20; w++) xorshift128p(&rng);
        Term cur[64]; int cur_n = n0; memcpy(cur, orig, (size_t)n0 * sizeof(Term));
        int best_local = n0, idle = 0;
        while (omp_get_wtime() - t_start < max_sec) {
            if (idle > 50000 || cur_n > best_local + 2) {
                #pragma omp critical
                { cur_n = global_best_n; memcpy(cur, global_best, (size_t)cur_n * sizeof(Term)); best_local = global_best_n; }
                idle = 0;
            }
            int ci[512], cj[512], ck[512], nc = 0; uint64_t cv[512];
            for (int i = 0; i < cur_n && nc < 512; i++) for (int j = i + 1; j < cur_n && nc < 512; j++) {
                uint64_t v = plane_inter(&cur[i], &cur[j]);
                if (v) { ci[nc]=i; cj[nc]=j; ck[nc]=0; cv[nc]=v; nc++; }
                else if (cur[i].o == cur[j].o) { ci[nc]=i; cj[nc]=j; ck[nc]=1; cv[nc]=0; nc++; }
            }
            uint64_t r = xorshift128p(&rng);
            int do_plus = (nc == 0) || (cur_n <= best_local && (r & 63ULL) == 0) || (cur_n == best_local + 1 && (r & 255ULL) == 0);
            if (do_plus && cur_n < best_local + 2 && cur_n < 60) {
                int i = (int)((r >> 10) % (uint64_t)cur_n), j = (int)((r >> 22) % (uint64_t)(cur_n - 1));
                if (j >= i) j++;
                if ((r >> 9) & 1ULL) {
                    if (cur[j].o != cur[i].o) {
                        cur[cur_n] = (Term){cur[i].l, cur[i].r, cur[j].o}; cur[i].o ^= cur[j].o;
                        sp4_resplit(&cur[cur_n], &cur[j], xorshift128p(&rng)); cur_n++;
                    }
                } else {
                    int pk = (int)((r >> 34) % 3ULL);
                    uint64_t v = (pk==0)?cur[j].l:((pk==1)?cur[j].r:(cur[j].l^cur[j].r));
                    uint64_t a = ((r>>36)&1ULL)?cur[i].r:cur[i].l, b = (a==cur[i].l)?cur[i].r:cur[i].l;
                    if (v != a && v != b && v != (a^b)) {
                        cur[cur_n] = (Term){a^v, b, cur[i].o}; cur[i].l = v; cur[i].r = b;
                        uint64_t bj = other_vec(&cur[j], v); cur[i].o ^= cur[j].o; cur[j].l = v; cur[j].r = b ^ bj;
                        canon_plane(&cur[i]); canon_plane(&cur[j]); canon_plane(&cur[cur_n]); cur_n++;
                    }
                }
            } else if (nc > 0) {
                int c = (int)((r >> 8) % (uint64_t)nc), i = ci[c], j = cj[c];
                if (ck[c] == 0) {
                    uint64_t v = cv[c], a = other_vec(&cur[i], v), b = other_vec(&cur[j], v);
                    if ((r>>24)&1ULL) { cur[i].o ^= cur[j].o; cur[j].l = v; cur[j].r = a ^ b; }
                    else { cur[j].o ^= cur[i].o; cur[i].l = v; cur[i].r = a ^ b; }
                    canon_plane(&cur[i]); canon_plane(&cur[j]);
                } else sp4_resplit(&cur[i], &cur[j], xorshift128p(&rng));
            }
            total_steps++; idle++;
            if (reduce_all(cur, &cur_n) && cur_n < best_local) {
                if (verify_exact(cur, cur_n, din, dout, orig_sig)) {
                    #pragma omp critical
                    { if (cur_n < global_best_n) { global_best_n = cur_n; memcpy(global_best, cur, (size_t)cur_n * sizeof(Term));
                      printf("[%.1fs] HIT!! NEW RANK %d (was %d)\n", omp_get_wtime()-t_start, global_best_n, n0); fflush(stdout); }
                      best_local = global_best_n; }
                    idle = 0;
                } else { printf("BUG!\n"); exit(2); }
            }
        }
    }
    int ok = verify_exact(global_best, global_best_n, din, dout, orig_sig);
    printf("DONE: %d -> %d (ok=%d, steps=%llu)\n", n0, global_best_n, ok, (unsigned long long)total_steps);
    FILE *fout = fopen(argv[3], "w");
    fprintf(fout, "%d %d %d %d\n", global_best_n, din, dout, ok);
    for (int i = 0; i < global_best_n; i++) fprintf(fout, "%llu %llu %llu\n", (unsigned long long)global_best[i].l, (unsigned long long)global_best[i].r, (unsigned long long)global_best[i].o);
    fclose(fout); free(orig_sig); return ok ? 0 : 3;
}
"""
(TMP / "solver.c").write_text(C_SRC)
subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", str(TMP / "solver.c"), "-o", str(TMP / "solver")], check=True)

tasks = [
    ("w115478_stg1", 35, extract_small(captured["w115478_stg1"])),
    ("w114416_12T",  35, extract_small(captured["w114416_12T"])),
    ("w114655_14T",  35, extract_small(captured["w114655_14T"])),
    ("gf8_k2",       25, make_gf8_shared_k2()),
    ("gf16_k2",      25, make_gf16_shared_k2()),
    ("gf8_deg1x1",   25, make_gf8_deg1x1()),
]
for name, secs, (n0, din, dout, Lc, Rc, Oc) in tasks:
    inp = TMP / f"{name}_in.txt"
    outp = TMP / f"{name}_out.txt"
    inp.write_text(f"{n0} {din} {dout}\n" + "\n".join(f"{l} {r} {o}" for l, r, o in zip(Lc, Rc, Oc)) + "\n")
    log(f"=== Bivector search on {name} (n0={n0}, din={din}, dout={dout}, {secs}s) ===")
    proc = subprocess.run([str(TMP / "solver"), str(inp), str(secs), str(outp)], capture_output=True, text=True, check=True)
    log(" ", proc.stdout.strip())
    out_lines = outp.read_text().strip().splitlines()
    bn = int(out_lines[0].split()[0])
    report["bivector"][name] = {
        "r0": n0, "best_r": bn, "din": din, "dout": dout, "stdout": proc.stdout.strip(),
        "terms": [list(map(int, x.split())) for x in out_lines[1:]] if bn < n0 else None,
    }

(WORK / "wave3_92m_small_report.json").write_text(json.dumps(report, indent=2))
log("ALL DONE!")
