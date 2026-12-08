#!/usr/bin/env python3
"""Pack and self-check Kaggle CPU kernel:
   ccjjllt/qcc-inv-tightness-lp-20261203

Runs on invsqrt_joint_m8015625.kmx (d8c12135, 39,473 lines):
  1. Full 3,133,452-input x 8-transcript C99 tightness scan across ALL 39,473 lines:
     detects never-run gates, constant controls/targets, equal/complementary controls,
     always-0 HMR measurements, and constant Z/Z_POW gates!
  2. Full 3,133,452-input (x=1..3,133,452) exact HiGHS minimax LP (`invfit`) on all 33
     general Z_POW rotations + all 33 single-drop (33 -> 32) subsets!
"""
import base64
import gzip
import hashlib
import json
import math
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
KDIR = ROOT / "artifacts/20261203_tightness_lp/kaggle_tightness_lp"
ODIR = ROOT / "artifacts/20261203_tightness_lp/kaggle_tightness_lp_out"
KDIR.mkdir(parents=True, exist_ok=True)
ODIR.mkdir(parents=True, exist_ok=True)

kmx_bytes = KMX_PATH.read_bytes()
kmx_sha = hashlib.sha256(kmx_bytes).hexdigest()
kmx_b64 = base64.b64encode(gzip.compress(kmx_bytes, 9)).decode("ascii")

KERNEL_SCRIPT = r'''#!/usr/bin/env python3
"""Full 3.13M tightness scan + exact 33-rotation minimax LP (`invfit`) on d8c12135."""
import base64
import gzip
import hashlib
import json
import math
import struct
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

KMX_B64 = "__KMX_B64__"
KMX_SHA = "__KMX_SHA__"
MAX_X = 3_133_452
U64 = 1 << 64
MASK = U64 - 1
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")

C_AUDIT = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int32_t op;    /* 0=noop,1=X,2=CX,3=CCX,4=SWAP,5=CSWAP,6=HMR,7=BI,8=BS0,9=PUSH,10=POP,11=Z,12=CZ,13=CCZ,14=NEG,15=ZPOW_FIXED,16=ZPOW_ROT */
    int32_t a0, a1, a2;
    int32_t g, pad;
    uint64_t val;
} Op;

typedef struct {
    uint8_t ever_active;
    uint8_t a0_s0, a0_s1;
    uint8_t a1_s0, a1_s1;
    uint8_t a2_s0, a2_s1;
    uint8_t eq01, neq01;
} TightStat;

#define NW 1024
#define CHUNK (NW * 64)

static inline uint64_t splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline void sim_chunk(
    const Op *ops, int nops,
    uint32_t start_x, int n,
    int tr_mode, uint64_t seed_base,
    int record_phase,
    uint8_t *B_out, uint64_t *fix_out, uint32_t total_N,
    TightStat *stats
) {
    static uint64_t q[36][NW];
    static uint64_t bits[4096][NW];
    static uint64_t stk[16][NW];
    static uint64_t mask[NW];
    static uint64_t rot_b[33][NW];
    static uint64_t fix_v[CHUNK];

    int nwords = (n + 63) >> 6;
    memset(q, 0, sizeof(q));
    memset(bits, 0, sizeof(bits));
    if (record_phase) {
        memset(rot_b, 0, sizeof(rot_b));
        memset(fix_v, 0, (size_t)n * sizeof(uint64_t));
    }

    for (int i = 0; i < n; i++) {
        uint32_t x = start_x + (uint32_t)i;
        int w = i >> 6, b = i & 63;
        uint64_t bit = 1ULL << b;
        for (int k = 0; k < 22; k++) {
            if ((x >> k) & 1U) q[k][w] |= bit;
        }
    }

    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;
    uint64_t rng = seed_base ^ ((uint64_t)start_x * 0x9e3779b97f4a7c15ULL);

    for (int pc = 0; pc < nops; pc++) {
        const Op *o = &ops[pc];
        if (o->op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits[o->g];
            const uint64_t *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else {
            memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        }

        if (stats && o->op != 9 && o->op != 10) {
            TightStat *st = &stats[pc];
            uint64_t any_m = 0;
            for (int w = 0; w < nwords; w++) any_m |= mask[w];
            if (any_m) {
                st->ever_active = 1;
                if (o->op == 1 || o->op == 2 || o->op == 3 || o->op == 4 || o->op == 5 || o->op == 6 ||
                    o->op == 11 || o->op == 12 || o->op == 13 || o->op == 15 || o->op == 16) {
                    const uint64_t *p0 = q[o->a0];
                    uint64_t s0 = 0, s1 = 0;
                    for (int w = 0; w < nwords; w++) {
                        s0 |= (mask[w] & ~p0[w]);
                        s1 |= (mask[w] & p0[w]);
                    }
                    if (s0) st->a0_s0 = 1;
                    if (s1) st->a0_s1 = 1;
                }
                if (o->op == 2 || o->op == 3 || o->op == 4 || o->op == 5 || o->op == 12 || o->op == 13) {
                    const uint64_t *p0 = q[o->a0];
                    const uint64_t *p1 = q[o->a1];
                    uint64_t s0 = 0, s1 = 0, eq = 0, neq = 0;
                    for (int w = 0; w < nwords; w++) {
                        s0 |= (mask[w] & ~p1[w]);
                        s1 |= (mask[w] & p1[w]);
                        uint64_t d = (p0[w] ^ p1[w]) & mask[w];
                        neq |= d;
                        eq |= (mask[w] & ~d);
                    }
                    if (s0) st->a1_s0 = 1;
                    if (s1) st->a1_s1 = 1;
                    if (eq) st->eq01 = 1;
                    if (neq) st->neq01 = 1;
                }
                if (o->op == 3 || o->op == 5 || o->op == 13) {
                    const uint64_t *p2 = q[o->a2];
                    uint64_t s0 = 0, s1 = 0;
                    for (int w = 0; w < nwords; w++) {
                        s0 |= (mask[w] & ~p2[w]);
                        s1 |= (mask[w] & p2[w]);
                    }
                    if (s0) st->a2_s0 = 1;
                    if (s1) st->a2_s1 = 1;
                }
            }
        }

        switch (o->op) {
            case 9:
                sp++;
                if (sp >= 16) { fprintf(stderr, "sp overflow: %d\n", sp); exit(4); }
                memcpy(stk[sp], mask, (size_t)nwords * sizeof(uint64_t));
                break;
            case 10:
                if (sp <= 0) { fprintf(stderr, "sp underflow\n"); exit(5); }
                sp--;
                break;
            case 7: {
                uint64_t *d = bits[o->a0];
                for (int w = 0; w < nwords; w++) d[w] ^= mask[w];
                break;
            }
            case 8: {
                uint64_t *d = bits[o->a0];
                for (int w = 0; w < nwords; w++) d[w] &= ~mask[w];
                break;
            }
            case 6: {
                uint64_t *qw = q[o->a0];
                uint64_t *bw = bits[o->a1];
                for (int w = 0; w < nwords; w++) {
                    uint64_t m = mask[w];
                    uint64_t coin = 0;
                    if (tr_mode == 1) coin = ~0ULL;
                    else if (tr_mode >= 2) coin = splitmix64(&rng);
                    if (record_phase && (m & coin)) {
                        uint64_t f = m & coin & qw[w];
                        while (f) {
                            int b = __builtin_ctzll(f);
                            fix_v[(w << 6) + b] += (1ULL << 63);
                            f &= f - 1;
                        }
                    }
                    bw[w] = (bw[w] & ~m) | (m & coin);
                    qw[w] &= ~m;
                }
                break;
            }
            case 1: {
                uint64_t *d = q[o->a0];
                for (int w = 0; w < nwords; w++) d[w] ^= mask[w];
                break;
            }
            case 2: {
                const uint64_t *c0 = q[o->a0];
                uint64_t *d = q[o->a1];
                for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & mask[w];
                break;
            }
            case 3: {
                const uint64_t *c0 = q[o->a0], *c1 = q[o->a1];
                uint64_t *d = q[o->a2];
                for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & c1[w] & mask[w];
                break;
            }
            case 4: {
                uint64_t *u = q[o->a0], *v = q[o->a1];
                for (int w = 0; w < nwords; w++) {
                    uint64_t d = (u[w] ^ v[w]) & mask[w];
                    u[w] ^= d; v[w] ^= d;
                }
                break;
            }
            case 5: {
                const uint64_t *c0 = q[o->a0];
                uint64_t *u = q[o->a1], *v = q[o->a2];
                for (int w = 0; w < nwords; w++) {
                    uint64_t d = (u[w] ^ v[w]) & c0[w] & mask[w];
                    u[w] ^= d; v[w] ^= d;
                }
                break;
            }
            case 11: {
                if (record_phase) {
                    const uint64_t *c0 = q[o->a0];
                    for (int w = 0; w < nwords; w++) {
                        uint64_t f = c0[w] & mask[w];
                        while (f) { fix_v[(w << 6) + __builtin_ctzll(f)] += (1ULL << 63); f &= f - 1; }
                    }
                }
                break;
            }
            case 12: {
                if (record_phase) {
                    const uint64_t *c0 = q[o->a0], *c1 = q[o->a1];
                    for (int w = 0; w < nwords; w++) {
                        uint64_t f = c0[w] & c1[w] & mask[w];
                        while (f) { fix_v[(w << 6) + __builtin_ctzll(f)] += (1ULL << 63); f &= f - 1; }
                    }
                }
                break;
            }
            case 13: {
                if (record_phase) {
                    const uint64_t *c0 = q[o->a0], *c1 = q[o->a1], *c2 = q[o->a2];
                    for (int w = 0; w < nwords; w++) {
                        uint64_t f = c0[w] & c1[w] & c2[w] & mask[w];
                        while (f) { fix_v[(w << 6) + __builtin_ctzll(f)] += (1ULL << 63); f &= f - 1; }
                    }
                }
                break;
            }
            case 14: {
                if (record_phase) {
                    for (int w = 0; w < nwords; w++) {
                        uint64_t f = mask[w];
                        while (f) { fix_v[(w << 6) + __builtin_ctzll(f)] += (1ULL << 63); f &= f - 1; }
                    }
                }
                break;
            }
            case 15: {
                if (record_phase) {
                    const uint64_t *c0 = q[o->a0];
                    uint64_t addv = o->val;
                    for (int w = 0; w < nwords; w++) {
                        uint64_t f = c0[w] & mask[w];
                        while (f) { fix_v[(w << 6) + __builtin_ctzll(f)] += addv; f &= f - 1; }
                    }
                }
                break;
            }
            case 16: {
                if (record_phase) {
                    const uint64_t *c0 = q[o->a0];
                    uint64_t *dst = rot_b[o->val];
                    for (int w = 0; w < nwords; w++) dst[w] = c0[w] & mask[w];
                }
                break;
            }
            default: break;
        }
    }

    if (record_phase) {
        uint32_t base_i = start_x - 1U;
        memcpy(fix_out + base_i, fix_v, (size_t)n * sizeof(uint64_t));
        for (int r = 0; r < 33; r++) {
            uint8_t *row = B_out + (size_t)r * total_N + base_i;
            for (int i = 0; i < n; i++) {
                row[i] = (uint8_t)((rot_b[r][i >> 6] >> (i & 63)) & 1ULL);
            }
        }
    }
}

int main(int argc, char **argv) {
    /* argv: ops.bin total_N n_rand out_B.bin out_fix.bin out_stats.bin */
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0;
    if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);

    uint32_t total_N = (uint32_t)strtoul(argv[2], NULL, 10);
    int n_rand = atoi(argv[3]);

    uint8_t *B = malloc((size_t)33 * total_N);
    uint64_t *fix = malloc((size_t)total_N * sizeof(uint64_t));
    TightStat *stats = calloc((size_t)nops, sizeof(TightStat));
    if (!B || !fix || !stats) return 3;

    /* Run transcript 0 (all-0 HMR) recording phase + stats */
    for (uint32_t start = 1; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U);
        if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, start, n, 0, 0ULL, 1, B, fix, total_N, stats);
    }
    /* Run transcript 1 (all-1 HMR) + n_rand random transcripts for tightness stats */
    for (int t = 1; t <= 1 + n_rand; t++) {
        int mode = (t == 1) ? 1 : 2;
        uint64_t sb = 0x123456789ABCDEF0ULL + (uint64_t)t * 1000003ULL;
        for (uint32_t start = 1; start <= total_N; start += CHUNK) {
            int n = (int)(total_N - start + 1U);
            if (n > CHUNK) n = CHUNK;
            sim_chunk(ops, nops, start, n, mode, sb, 0, NULL, NULL, total_N, stats);
        }
    }

    FILE *fb = fopen(argv[4], "wb"); fwrite(B, 1, (size_t)33 * total_N, fb); fclose(fb);
    FILE *ff = fopen(argv[5], "wb"); fwrite(fix, sizeof(uint64_t), total_N, ff); fclose(ff);
    FILE *fs = fopen(argv[6], "wb"); fwrite(stats, sizeof(TightStat), (size_t)nops, fs); fclose(fs);
    free(ops); free(B); free(fix); free(stats);
    return 0;
}
"""


def parse_ops(lines):
    op_map = {
        "X": 1, "CX": 2, "CCX": 3, "SWAP": 4, "CSWAP": 5,
        "HMR": 6, "BIT_INVERT": 7, "BIT_STORE0": 8,
        "PUSH_CONDITION": 9, "POP_CONDITION": 10,
        "Z": 11, "CZ": 12, "CCZ": 13, "NEG": 14,
    }
    ops = []
    angles = {}
    pcs = {}
    for pc, line in enumerate(lines):
        tok = line.split()
        if not tok:
            ops.append((0, 0, 0, 0, -1, 0))
            continue
        op = tok[0]
        g = -1
        if len(tok) > 2 and tok[-2] == "if":
            g = int(tok[-1][1:])
            tok = tok[:-2]
        if op == "Z_POW":
            w = int(tok[1][1:])
            theta = Fraction(tok[2]) / 2 % 1
            units = theta * (U64 ** 2)
            assert units.denominator == 1
            cb = int(units)
            if (theta * 8).denominator == 1:
                ticks = int(theta * U64) % U64
                ops.append((15, w, 0, 0, g, ticks))
            else:
                power = round(math.log2((1 - theta) * U64))
                ridx = power - 28
                angles[power] = cb
                pcs[power] = pc
                ops.append((16, w, 0, 0, g, ridx))
        elif op in op_map:
            code = op_map[op]
            args = [0, 0, 0]
            for idx, t in enumerate(tok[1:4]):
                args[idx] = int(t[1:])
            ops.append((code, args[0], args[1], args[2], g, 0))
        else:
            ops.append((0, 0, 0, 0, -1, 0))
    assert sorted(angles) == list(range(28, 61))
    return ops, angles, pcs


def signed64(u):
    return u - U64 if u >= (1 << 63) else u


def rprice(m, count):
    if m is None or m <= 0:
        return None
    return count * (0.56 * math.log2(count * (2 ** 64) / (math.pi * m)) + 5.3) / 4.0


def compute_tar_tol_full(total_N):
    tar = np.empty(total_N, dtype=np.uint64)
    tol = np.empty(total_N, dtype=np.int64)
    c130 = 1 << 130
    for i in range(total_N):
        r = math.isqrt(c130 // (i + 1))
        tar[i] = ((r + 1) >> 1) & MASK
        tol[i] = min(r >> 25, 1 << 63)
    return tar, tol


def fit_lp(B, initial, tol, keep, max_rounds=35):
    scale = 2.0 ** 28
    cap = 1 << 45
    k = len(keep)
    total_N = len(tol)
    m0 = tol - np.abs(initial)
    def minima(a, count):
        c = min(count, len(a) - 1)
        return np.argpartition(a, c)[:c + 1]
    wits = [w - 1 for w in (1, 2, 3, 64, 484, 1395, 1274250, 1422462, 1434149, 1518773, 1572670, 2934197, 3133452) if 1 <= w <= total_N]
    active = np.unique(np.r_[minima(m0, 256), np.array(wits, dtype=np.int64),
                             np.linspace(0, total_N - 1, min(512, total_N), dtype=np.int64)])
    best, best_delta, best_x, upper = -(2 ** 62), None, None, float("inf")
    for step in range(1, max_rounds + 1):
        vals = B[np.ix_(keep, active)].T.astype(np.float64)
        n = len(active)
        A = np.column_stack((np.vstack((vals, -vals)), np.ones(2 * n)))
        rhs = np.r_[tol[active] - initial[active], tol[active] + initial[active]] / scale
        res = linprog([0] * k + [-1], A_ub=A, b_ub=rhs,
                      bounds=[(-cap / scale, cap / scale)] * k + [(None, None)],
                      method="highs",
                      options={"primal_feasibility_tolerance": 1e-9,
                               "dual_feasibility_tolerance": 1e-9})
        if not res.success:
            return dict(margin=int(best), worst_x=int(best_x) if best_x is not None else -1, delta=None, lp_status=res.message)
        upper = min(upper, float(res.x[-1] * scale))
        delta = np.rint(res.x[:k] * scale).astype(np.int64)
        err = initial.copy()
        for j, v in zip(keep, delta):
            if v:
                err += B[j].astype(np.int64) * v
        margin = tol - np.abs(err)
        ix = int(np.argmin(margin))
        if int(margin[ix]) > best:
            best, best_x, best_delta = int(margin[ix]), ix + 1, delta.copy()
        if upper - best <= k + 5:
            break
        nxt = np.unique(np.concatenate([active, minima(margin, 384)]))
        if len(nxt) == len(active):
            break
        active = nxt
    return dict(margin=int(best), worst_x=int(best_x) if best_x is not None else -1,
                delta=[int(v) for v in best_delta] if best_delta is not None else None,
                upper=float(upper), rounds=step)


def main():
    t0 = time.time()
    raw = gzip.decompress(base64.b64decode(KMX_B64))
    assert hashlib.sha256(raw).hexdigest() == KMX_SHA
    lines = raw.decode("ascii").splitlines()
    ops, base_angles, base_pcs = parse_ops(lines)
    if "--self-check" in sys.argv:
        print(f"SELF-CHECK OK: lines={len(lines)}, rots={len(base_angles)}, sha={KMX_SHA[:12]}")
        return

    work = OUT / "work_tight"
    work.mkdir(parents=True, exist_ok=True)
    c_src = work / "audit.c"
    exe = work / "audit"
    c_src.write_text(C_AUDIT)
    subprocess.run(["gcc", "-O3", "-march=native", str(c_src), "-o", str(exe)], check=True)

    ops_bin = work / "ops.bin"
    with ops_bin.open("wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for o in ops:
            f.write(struct.pack("<5i4xQ", *o))

    b_bin = work / "B.bin"
    f_bin = work / "fix.bin"
    s_bin = work / "stats.bin"
    subprocess.run([str(exe), str(ops_bin), str(MAX_X), "6", str(b_bin), str(f_bin), str(s_bin)], check=True)
    print(f"Simulated 8 x 3,133,452 full-circuit shots in {time.time()-t0:.2f}s!", flush=True)

    # 1. Analyze Tightness across ALL 39,473 lines!
    stat_dt = np.dtype([
        ("ever_active", np.uint8), ("a0_s0", np.uint8), ("a0_s1", np.uint8),
        ("a1_s0", np.uint8), ("a1_s1", np.uint8), ("a2_s0", np.uint8), ("a2_s1", np.uint8),
        ("eq01", np.uint8), ("neq01", np.uint8),
    ])
    stats = np.fromfile(s_bin, dtype=stat_dt)
    findings = []
    for pc, line in enumerate(lines):
        toks = line.split()
        if not toks: continue
        op = toks[0]
        if op in ("PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "BIT_STORE0", "NEG"):
            continue
        st = stats[pc]
        reasons = []
        if not st["ever_active"]:
            reasons.append("NEVER_ACTIVE")
        else:
            if op in ("CCX", "CSWAP", "CCZ", "CZ", "Z", "CX", "X", "Z_POW", "HMR"):
                if not st["a0_s1"]: reasons.append("a0_ALWAYS_0")
                elif not st["a0_s0"]: reasons.append("a0_ALWAYS_1")
            if op in ("CCX", "CSWAP", "CCZ", "CZ", "CX"):
                if not st["a1_s1"]: reasons.append("a1_ALWAYS_0")
                elif not st["a1_s0"]: reasons.append("a1_ALWAYS_1")
                if not st["neq01"]: reasons.append("a0_EQ_a1")
                elif not st["eq01"]: reasons.append("a0_NEQ_a1")
            if op in ("CCX", "CSWAP", "CCZ"):
                if not st["a2_s1"]: reasons.append("a2_ALWAYS_0")
                elif not st["a2_s0"]: reasons.append("a2_ALWAYS_1")
        if reasons:
            # Skip expected always-0 HMR targets? Still report all HMR a0_ALWAYS_0 separately!
            findings.append({"pc": pc, "line": line, "op": op, "reasons": reasons})

    tof_findings = [f for f in findings if f["op"] in ("CCX", "CSWAP", "CCZ")]
    hmr_zero = [f for f in findings if f["op"] == "HMR" and "a0_ALWAYS_0" in f["reasons"]]
    zpow_const = [f for f in findings if f["op"] == "Z_POW"]
    print(f"[TIGHTNESS] Total flagged={len(findings)} | Toffoli-like={len(tof_findings)} | HMR_always0={len(hmr_zero)} | Z_POW_const={len(zpow_const)}", flush=True)
    for f in tof_findings[:40]:
        print(f"  [TOF] L{f['pc']+1}: {f['line']} -> {f['reasons']}", flush=True)
    for f in zpow_const:
        print(f"  [ZPOW] L{f['pc']+1}: {f['line']} -> {f['reasons']}", flush=True)

    # 2. Exact full-domain (x=1..3,133,452) invfit Minimax LP + ALL 33 single drops!
    tar, tol = compute_tar_tol_full(MAX_X)
    B = np.fromfile(b_bin, dtype=np.uint8).reshape(33, MAX_X)
    fix = np.fromfile(f_bin, dtype=np.uint64)
    center = np.array([signed64((base_angles[p] + U64 // 2) // U64) + (1 << p) for p in range(28, 61)], dtype=np.int64)
    nom = fix.copy()
    for j in range(33):
        nom -= B[j].astype(np.uint64) * np.uint64(1 << (28 + j))
    initial = (nom - tar).view(np.int64)
    for j, off in enumerate(center):
        initial += B[j].astype(np.int64) * off

    m_orig = int((tol - np.abs(initial)).min())
    wx_orig = int(np.argmin(tol - np.abs(initial))) + 1
    rp_orig = rprice(m_orig, 33)
    print(f"\n[INVFIT] Orig all-x margin = {m_orig:,} at x={wx_orig} | rot_TE={rp_orig:.6f}", flush=True)

    lp_33 = fit_lp(B, initial, tol, list(range(33)), max_rounds=40)
    rp_33 = rprice(lp_33["margin"], 33) if lp_33["margin"] > 0 else None
    print(f"[INVFIT] LP-33 margin = {lp_33['margin']:,} at x={lp_33['worst_x']} | rot_TE={rp_33:.6f} | dCost={(rp_33 - rp_orig)*36:+.4f}", flush=True)

    drop_results = []
    for drop_j in range(33):
        p = 28 + drop_j
        err = initial + B[drop_j].astype(np.int64) * ((1 << p) - center[drop_j])
        keep = [j for j in range(33) if j != drop_j]
        res = fit_lp(B, err, tol, keep, max_rounds=30)
        rp = rprice(res["margin"], 32) if res["margin"] > 0 else None
        dc = (rp - rp_orig) * 36.0 if rp else None
        drop_results.append({
            "drop_p": p, "pc": base_pcs[p], "margin": res["margin"], "worst_x": res["worst_x"],
            "rot_te": rp, "delta_cost": dc,
            "delta": res["delta"] if res["margin"] > 0 else None,
        })
        if res["margin"] > 0:
            print(f"  [DROP p={p} L{base_pcs[p]+1}] FEASIBLE!! margin={res['margin']:,} rot_TE={rp:.4f} dCost={dc:+.2f}", flush=True)

    report = {
        "kmx_sha": KMX_SHA,
        "tightness_counts": {
            "total": len(findings), "toffoli_like": len(tof_findings),
            "hmr_always0": len(hmr_zero), "zpow_const": len(zpow_const),
        },
        "tof_findings": tof_findings,
        "hmr_always0": hmr_zero[:100],
        "zpow_const": zpow_const,
        "other_findings": [f for f in findings if f["op"] not in ("CCX", "CSWAP", "CCZ", "HMR", "Z_POW")][:200],
        "invfit_orig": {"margin": m_orig, "worst_x": wx_orig, "rot_te": rp_orig},
        "invfit_lp33": lp_33,
        "invfit_lp33_rot_te": rp_33,
        "drop1_results": drop_results,
    }
    (OUT / "tightness_lp_report.json").write_text(json.dumps(report, indent=2))
    print(f"DONE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
'''

(KDIR / "run_tightness_lp.py").write_text(
    KERNEL_SCRIPT.replace("__KMX_B64__", kmx_b64).replace("__KMX_SHA__", kmx_sha)
)
(KDIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-tightness-lp-20261203",
    "title": "qcc-inv-tightness-lp-20261203",
    "code_file": "run_tightness_lp.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}, indent=2))
print(f"Packed {KDIR / 'run_tightness_lp.py'} ({(KDIR / 'run_tightness_lp.py').stat().st_size} bytes)")
subprocess.run([sys.executable, str(KDIR / "run_tightness_lp.py"), "--self-check"], check=True)
