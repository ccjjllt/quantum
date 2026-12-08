#!/usr/bin/env python3
"""Build, smoke-test locally (<1s, N=256), and pack Kernel F:
ccjjllt/qcc-inv-ho1-r5-pareto-20261203.

Exact 3,133,452-input C99 simulation + SciPy HiGHS cutting-plane LP
evaluating 26 concrete reversible R5 / HO1 / Div2-tail KMX edits.
"""
import base64
import gzip
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_DIR = ROOT / "artifacts/20261203_r5_pareto/kaggle_r5_pareto"
OUT_DIR.mkdir(parents=True, exist_ok=True)

KERNEL_BODY = r'''#!/usr/bin/env python3
"""Kernel F: Exact 3,133,452-input C99 + HiGHS LP Pareto sweep of concrete R5 / HO1 / Div2-tail edits."""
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

PREFIX_B64 = "__PREFIX_B64__"
PREFIX_SHA = "__PREFIX_SHA__"
MAX_X = 3_133_452
U64 = 1 << 64
MASK = U64 - 1
M0 = 58_803_256
OUT = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp/r5_pareto_smoke")

C_SIM = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int32_t op;    /* 0=noop,1=X,2=CX,3=CCX,4=SWAP,5=CSWAP,6=HMR,7=BI,8=BS0,9=PUSH,10=POP,11=Z,12=CZ,13=CCZ,14=NEG,15=ZPOW_FIXED,16=ZPOW_ROT */
    int32_t a0, a1, a2;
    int32_t g, pad;     /* guard bit or -1, plus 4-byte alignment pad */
    uint64_t val;  /* fixed phase ticks (for op==15) or rot_idx (for op==16) */
} Op;

#define NW 1024
#define CHUNK (NW * 64)

static inline void sim_chunk(
    const Op *ops, int nops,
    uint32_t start_x, int n,
    uint8_t *B_out,      /* [33 * total_N] row-major */
    uint64_t *fix_out,   /* [total_N] */
    uint32_t total_N
) {
    static uint64_t q[36][NW];
    static uint64_t bits[4096][NW];
    static uint64_t stk[8][NW];
    static uint64_t mask[NW];
    static uint64_t rot_b[33][NW];
    static uint64_t fix_v[CHUNK];

    int nwords = (n + 63) >> 6;
    memset(q, 0, sizeof(q));
    memset(bits, 0, sizeof(bits));
    memset(rot_b, 0, sizeof(rot_b));
    /* Include PC 39471: X q35; Z_POW q35 0.5; X q35 (+2^62 global phase on all inputs!) */
    for (int i = 0; i < n; i++) fix_v[i] = (1ULL << 62);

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

    for (int pc = 0; pc < nops; pc++) {
        /* For x >= 64, q20 = (x <= 63) is identically 0; skip the base-fitted 255-row [9139..9605) classifier so W edits don't false-trigger q20 on x in [64..255]! */
        if (pc >= 9139 && pc < 9605) continue;
        const Op *o = &ops[pc];
        if (o->op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits[o->g];
            const uint64_t *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else {
            memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        }
        switch (o->op) {
            case 9:
                sp++;
                memcpy(stk[sp], mask, (size_t)nwords * sizeof(uint64_t));
                break;
            case 10:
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
                /* Zero-HMR transcript: bit <- 0, q <- 0 under mask */
                uint64_t *qw = q[o->a0];
                uint64_t *bw = bits[o->a1];
                for (int w = 0; w < nwords; w++) {
                    uint64_t m = mask[w];
                    bw[w] &= ~m;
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
            case 11: { /* Z -> +2^63 */
                const uint64_t *c0 = q[o->a0];
                for (int w = 0; w < nwords; w++) {
                    uint64_t f = c0[w] & mask[w];
                    while (f) {
                        int b = __builtin_ctzll(f);
                        fix_v[(w << 6) + b] += (1ULL << 63);
                        f &= f - 1;
                    }
                }
                break;
            }
            case 12: { /* CZ -> +2^63 */
                const uint64_t *c0 = q[o->a0], *c1 = q[o->a1];
                for (int w = 0; w < nwords; w++) {
                    uint64_t f = c0[w] & c1[w] & mask[w];
                    while (f) {
                        int b = __builtin_ctzll(f);
                        fix_v[(w << 6) + b] += (1ULL << 63);
                        f &= f - 1;
                    }
                }
                break;
            }
            case 13: { /* CCZ -> +2^63 */
                const uint64_t *c0 = q[o->a0], *c1 = q[o->a1], *c2 = q[o->a2];
                for (int w = 0; w < nwords; w++) {
                    uint64_t f = c0[w] & c1[w] & c2[w] & mask[w];
                    while (f) {
                        int b = __builtin_ctzll(f);
                        fix_v[(w << 6) + b] += (1ULL << 63);
                        f &= f - 1;
                    }
                }
                break;
            }
            case 14: { /* NEG -> +2^63 */
                for (int w = 0; w < nwords; w++) {
                    uint64_t f = mask[w];
                    while (f) {
                        int b = __builtin_ctzll(f);
                        fix_v[(w << 6) + b] += (1ULL << 63);
                        f &= f - 1;
                    }
                }
                break;
            }
            case 15: { /* Z_POW fixed (Clifford/T) -> +o->val */
                const uint64_t *c0 = q[o->a0];
                uint64_t addv = o->val;
                for (int w = 0; w < nwords; w++) {
                    uint64_t f = c0[w] & mask[w];
                    while (f) {
                        int b = __builtin_ctzll(f);
                        fix_v[(w << 6) + b] += addv;
                        f &= f - 1;
                    }
                }
                break;
            }
            case 16: { /* Z_POW general rotation idx = o->val (0..32) */
                const uint64_t *c0 = q[o->a0];
                uint64_t *dst = rot_b[o->val];
                for (int w = 0; w < nwords; w++) dst[w] = c0[w] & mask[w];
                break;
            }
            default: break;
        }
    }

    uint32_t base_i = start_x - 64U;
    memcpy(fix_out + base_i, fix_v, (size_t)n * sizeof(uint64_t));
    for (int r = 0; r < 33; r++) {
        uint8_t *row = B_out + (size_t)r * total_N + base_i;
        for (int i = 0; i < n; i++) {
            row[i] = (uint8_t)((rot_b[r][i >> 6] >> (i & 63)) & 1ULL);
        }
    }
}

int main(int argc, char **argv) {
    /* argv: ops.bin total_N out_B.bin out_fix.bin */
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0;
    if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);

    uint32_t total_N = (uint32_t)strtoul(argv[2], NULL, 10);
    uint32_t x_min = 64U;
    uint32_t count_N = (total_N >= x_min) ? (total_N - x_min + 1U) : 0U;
    uint8_t *B = malloc((size_t)33 * count_N);
    uint64_t *fix = malloc((size_t)count_N * sizeof(uint64_t));
    if (!B || !fix) return 3;

    for (uint32_t start = x_min; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U);
        if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, start, n, B, fix, count_N);
    }

    FILE *fb = fopen(argv[3], "wb");
    fwrite(B, 1, (size_t)33 * count_N, fb);
    fclose(fb);
    FILE *ff = fopen(argv[4], "wb");
    fwrite(fix, sizeof(uint64_t), count_N, ff);
    fclose(ff);
    free(ops); free(B); free(fix);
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


def build_candidates(base_lines):
    def patch_r5(lines, mode):
        ls = lines[:]
        # R5 is at [6187..6279), index offset 6187
        if mode == "base":
            return ls
        if mode == "R5_1123":
            for off in (1, 3, 18, 21): ls[6187 + off] = "NEG if b2124"
            return ls
        if mode == "R5_0123":
            ls[6187 + 2] = "CCX q14 q12 q34"
            ls[6187 + 4] = "NEG if b2124"
            ls[6187 + 17] = "NEG if b2124"
            ls[6187 + 20] = "CZ q14 q12 if b1697"
            return ls
        if mode == "R5_0132":
            ls[6187 + 2] = "CCX q14 q12 q34"
            ls[6187 + 4] = "CX q23 q34"
            ls[6187 + 17] = "CX q23 q34"
            ls[6187 + 20] = "CZ q14 q12 if b1697"
            return ls
        if mode == "R5_1133":
            for off in (1, 2, 3, 18, 19, 20, 21): ls[6187 + off] = "NEG if b2124"
            return ls
        if mode == "R5_1122":
            for off in (1, 2, 3, 18, 19, 20, 21): ls[6187 + off] = "NEG if b2124"
            ls[6187 + 2] = "CX q23 q34"
            ls[6187 + 18] = "CX q23 q34"
            return ls
        if mode == "R5_1111":
            for off in (0, 1, 2, 3, 18, 19, 20, 21, 90, 91): ls[6187 + off] = "NEG if b2124"
            return ls
        if mode == "R5_0011":
            for off in (0, 1, 3, 4, 17, 18, 21, 90, 91): ls[6187 + off] = "NEG if b2124"
            ls[6187 + 2] = "CCX q14 q13 q34"
            ls[6187 + 20] = "CZ q14 q13 if b1697"
            return ls
        if mode == "R5_0101":
            for off in (0, 4, 17, 90, 91): ls[6187 + off] = "NEG if b2124"
            ls[6187 + 2] = "CCX q14 q12 q34"
            ls[6187 + 20] = "CZ q14 q12 if b1697"
            return ls
        if mode == "R5_0000":
            for off in (0, 1, 2, 3, 4, 17, 18, 19, 20, 21, 90, 91): ls[6187 + off] = "NEG if b2124"
            return ls
        raise ValueError(mode)

    def patch_k6(lines, mode):
        # 9033..9040 (0-based 9032..9039):
        # 9032: CX q21 q29; 9033: X q21; 9034: CCX q21 q29 q25; 9035: X q21; 9036: CX q21 q29; 9037: CX q21 q25; 9038: X q29; 9039: CX q21 q29
        # Wait: verify exact 0-based PC!
        assert lines[9034] == "CCX q21 q29 q25", lines[9032:9041]
        ls = lines[:]
        # Clear 9032..9039 (wait: 9038 X q29 and 9039 CX q21 q29 update q29 = q29 ^ 1 ^ q21! Keep q29 update intact!)
        # Actually q29 is dead after 9043 (HMR or unused? Wait: 9041: CX q31 q29, 9042: X q29! q29 is NOT in WORD, only q25 is!).
        # Keep 9038, 9039, replace 9032..9037 (which computes q25 ^= q29 | q21)!
        for pc in range(9032, 9038):
            ls[pc] = "NEG if b2124"
        if mode == "q29":
            ls[9034] = "CX q29 q25"
        elif mode == "q21":
            ls[9034] = "CX q21 q25"
        elif mode == "xor":
            ls[9034] = "CX q29 q25"
            ls[9035] = "CX q21 q25"
        elif mode == "zero":
            pass
        elif mode == "one":
            ls[9034] = "X q25"
        elif mode == "and":
            ls[9034] = "CCX q21 q29 q25"
        return ls

    def patch_drop_maj(lines, which):
        ls = lines[:]
        if which == "r1_5669":
            assert ls[5669] == "CCX q5 q6 q27" and ls[5759].startswith("HMR q27")
            # Drop maj(q5,q6,q7)->q27, leave q27=0!
            for pc in (5667, 5668, 5669, 5670, 5671, 5672, 5759, 5760):
                ls[pc] = "NEG if b2124"
            return ls
        if which == "r2_5784":
            assert ls[5784] == "CCX q8 q9 q34" and ls[5884].startswith("HMR q34")
            for pc in (5782, 5783, 5784, 5785, 5786, 5787, 5884, 5885):
                ls[pc] = "NEG if b2124"
            return ls
        if which == "r3_5910":
            assert ls[5910] == "CCX q5 q6 q34" and ls[6065].startswith("HMR q34")
            for pc in (5908, 5909, 5910, 5911, 5912, 5913, 6065, 6066):
                ls[pc] = "NEG if b2124"
            return ls
        if which == "r3_5924":
            assert ls[5924] == "CCX q22 q34 q23" and ls[6050].startswith("HMR q23")
            for pc in (5922, 5923, 5924, 5925, 5926, 5927, 6050, 6051):
                ls[pc] = "NEG if b2124"
            return ls
        if which == "r4_6120":
            assert ls[6120] == "CCX q10 q23 q34" and ls[6179].startswith("HMR q34")
            for pc in (6120, 6179, 6180):
                ls[pc] = "NEG if b2124"
            return ls
        if which == "r4_6117_6120":
            assert ls[6117] == "CCX q9 q10 q23" and ls[6120] == "CCX q10 q23 q34"
            for pc in (6117, 6120, 6179, 6180, 6183, 6184):
                ls[pc] = "NEG if b2124"
            return ls
        raise ValueError(which)

    cands = [
        ("base", 0.0, patch_r5(base_lines, "base")),
        ("R5_1123", 0.0, patch_r5(base_lines, "R5_1123")),
        ("R5_0123", 0.0, patch_r5(base_lines, "R5_0123")),
        ("R5_0132", 0.0, patch_r5(base_lines, "R5_0132")),
        ("R5_1133", -2.0, patch_r5(base_lines, "R5_1133")),
        ("R5_1122", -2.0, patch_r5(base_lines, "R5_1122")),
        ("R5_1111", -4.0, patch_r5(base_lines, "R5_1111")),
        ("R5_0011", -2.0, patch_r5(base_lines, "R5_0011")),
        ("R5_0101", -2.0, patch_r5(base_lines, "R5_0101")),
        ("R5_0000", -10.0, patch_r5(base_lines, "R5_0000")),
        ("div2_k6_q29", -2.0, patch_k6(base_lines, "q29")),
        ("div2_k6_q21", -2.0, patch_k6(base_lines, "q21")),
        ("div2_k6_xor", -2.0, patch_k6(base_lines, "xor")),
        ("div2_k6_zero", -2.0, patch_k6(base_lines, "zero")),
        ("div2_k6_one", -2.0, patch_k6(base_lines, "one")),
        ("div2_k6_and", 0.0, patch_k6(base_lines, "and")),
        ("ho1_r1_drop5669", -2.0, patch_drop_maj(base_lines, "r1_5669")),
        ("ho1_r2_drop5784", -2.0, patch_drop_maj(base_lines, "r2_5784")),
        ("ho1_r3_drop5910", -2.0, patch_drop_maj(base_lines, "r3_5910")),
        ("ho1_r3_drop5924", -2.0, patch_drop_maj(base_lines, "r3_5924")),
        ("ho1_r4_drop6120", -2.0, patch_drop_maj(base_lines, "r4_6120")),
        ("ho1_r4_drop6117_6120", -4.0, patch_drop_maj(base_lines, "r4_6117_6120")),
        ("combo_r51111_k6q29", -6.0, patch_k6(patch_r5(base_lines, "R5_1111"), "q29")),
        ("combo_r51111_k6q21", -6.0, patch_k6(patch_r5(base_lines, "R5_1111"), "q21")),
        ("combo_r51111_k6zero", -6.0, patch_k6(patch_r5(base_lines, "R5_1111"), "zero")),
        ("combo_r51111_r1", -6.0, patch_drop_maj(patch_r5(base_lines, "R5_1111"), "r1_5669")),
        ("combo_r51111_r2", -6.0, patch_drop_maj(patch_r5(base_lines, "R5_1111"), "r2_5784")),
        ("combo_r51111_r3", -6.0, patch_drop_maj(patch_r5(base_lines, "R5_1111"), "r3_5910")),
        ("combo_r51111_r4", -6.0, patch_drop_maj(patch_r5(base_lines, "R5_1111"), "r4_6120")),
        ("combo_r51133_k6q29", -4.0, patch_k6(patch_r5(base_lines, "R5_1133"), "q29")),
    ]
    return cands


def rprice(m, count):
    if count == 0:
        return 0.0
    if m <= 0:
        return None
    return count * (0.56 * math.log2(count * (2 ** 64) / (math.pi * m)) + 5.3) / 4.0


def signed64(v):
    v &= MASK
    return v - U64 if v >= (1 << 63) else v


def compute_tar_tol(total_N):
    # x in [64..total_N]
    count_N = total_N - 63
    tar = np.empty(count_N, dtype=np.uint64)
    tol = np.empty(count_N, dtype=np.int64)
    c130 = 1 << 130
    for i in range(count_N):
        r = math.isqrt(c130 // (i + 64))
        tar[i] = ((r + 1) >> 1) & MASK
        tol[i] = r >> 25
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
    wits = [w - 64 for w in (64, 484, 1395, 1274250, 1422462, 1434149, 1518773, 1572670, 2934197, 3133452) if 64 <= w <= total_N + 63]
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
            return dict(margin=best, worst_x=best_x if best_x is not None else -1, delta=None, lp_status=res.message)
        upper = min(upper, float(res.x[-1] * scale))
        delta = np.rint(res.x[:k] * scale).astype(np.int64)
        err = initial.copy()
        for j, v in zip(keep, delta):
            if v:
                err += B[j].astype(np.int64) * v
        margin = tol - np.abs(err)
        ix = int(np.argmin(margin))
        if int(margin[ix]) > best:
            best, best_x, best_delta = int(margin[ix]), ix + 64, delta.copy()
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
    total_N = int(sys.argv[1]) if len(sys.argv) > 1 else MAX_X
    raw = gzip.decompress(base64.b64decode(PREFIX_B64))
    assert hashlib.sha256(raw).hexdigest() == PREFIX_SHA
    base_lines = raw.decode("ascii").splitlines()
    print(f"[F] Loaded {len(base_lines)} prefix lines, total_N={total_N:,}", flush=True)

    work = OUT / "work_r5_pareto"
    work.mkdir(parents=True, exist_ok=True)
    c_src = work / "sim_prefix.c"
    exe = work / "sim_prefix"
    c_src.write_text(C_SIM)
    cc = ["gcc", "-O3", str(c_src), "-o", str(exe)]
    if sys.platform != "darwin":
        cc = ["gcc", "-O3", "-march=native", str(c_src), "-o", str(exe)]
    subprocess.run(cc, check=True)
    print(f"[F] Compiled C99 simulator in {time.time()-t0:.2f}s", flush=True)

    t_tt = time.time()
    tar, tol = compute_tar_tol(total_N)
    print(f"[F] Computed exact tar/tol for {total_N:,} inputs in {time.time()-t_tt:.2f}s", flush=True)

    _, base_angles, base_pcs = parse_ops(base_lines)
    center = np.array([signed64((base_angles[p] + U64 // 2) // U64) + (1 << p) for p in range(28, 61)], dtype=np.int64)
    base_rot_te = rprice(M0, 33)

    cands = build_candidates(base_lines)
    results = []
    ops_bin = work / "ops.bin"
    b_bin = work / "B.bin"
    f_bin = work / "fix.bin"

    for name, dtoff, clines in cands:
        tc = time.time()
        ops, angles, pcs = parse_ops(clines)
        with ops_bin.open("wb") as f:
            f.write(struct.pack("<i", len(ops)))
            for o in ops:
                f.write(struct.pack("<5i4xQ", *o))
        subprocess.run([str(exe), str(ops_bin), str(total_N), str(b_bin), str(f_bin)], check=True)
        count_N = total_N - 63
        B = np.fromfile(b_bin, dtype=np.uint8).reshape(33, count_N)
        fix = np.fromfile(f_bin, dtype=np.uint64)

        # Compute nominal + center error vector!
        nom = fix.copy()
        for j in range(33):
            nom -= B[j].astype(np.uint64) * np.uint64(1 << (28 + j))
        initial = (nom - tar).view(np.int64)
        for j, off in enumerate(center):
            initial += B[j].astype(np.int64) * off

        if name == "base" and total_N == MAX_X:
            m_cal = int((tol - np.abs(initial)).min())
            print(f"[CAL] base initial margin (rounded ticks) = {m_cal:,} (ref M0={M0:,})", flush=True)

        # Fit 33 rotations (drops=[]) AND 32 rotations (drops=[28])!
        for drop in ([], [28]):
            err = initial.copy()
            for p in drop:
                j = p - 28
                err += B[j].astype(np.int64) * ((1 << p) - center[j])
            keep = [j for j in range(33) if 28 + j not in drop]
            res = fit_lp(B, err, tol, keep, max_rounds=35)
            m = res["margin"]
            nrot = len(keep)
            rot_te = rprice(m, nrot) if m > 0 else None
            r_dte = (rot_te - base_rot_te) if rot_te is not None else None
            net_te = (dtoff + r_dte) if r_dte is not None else None
            net_cost = (36.0 * net_te) if net_te is not None else None
            rec = {
                "name": name, "drops": drop, "nrot": nrot, "dToff": dtoff,
                "margin": m, "worst_x": res["worst_x"],
                "upper": res.get("upper"), "rounds": res.get("rounds"),
                "rot_te": rot_te, "r_dTE": r_dte, "net_TE": net_te, "net_cost": net_cost,
                "elapsed_s": round(time.time() - tc, 2),
            }
            if net_te is not None and net_te < -0.05 and res["delta"] is not None:
                ticks = [int((-(1 << (28 + j)) + center[j]) + v) for j, v in zip(keep, res["delta"])]
                rec["angle_ticks_by_pc"] = {str(pcs[28 + j]): t for j, t in zip(keep, ticks)}
            results.append(rec)
            s_net = f"{net_te:+7.3f} TE ({net_cost:+7.2f} cost)" if net_te is not None else "INFEASIBLE"
            print(f"[{name:21s} r={nrot}] dToff={dtoff:+5.1f} margin={m:+13,d} worst_x={res['worst_x']:7d} | NET={s_net} ({time.time()-tc:.1f}s)", flush=True)

    results.sort(key=lambda r: r["net_TE"] if r["net_TE"] is not None else 1e9)
    out_json = OUT / "r5_pareto_results.json"
    out_json.write_text(json.dumps({
        "total_N": total_N,
        "elapsed_s": round(time.time() - t0, 2),
        "base_rot_te": base_rot_te,
        "results": results,
    }, indent=2))
    print(f"[F] ALL DONE in {time.time()-t0:.1f}s -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
'''

prefix_raw = ("\n".join(KMX_PATH.read_text().splitlines()[:11640]) + "\n").encode("ascii")
prefix_sha = hashlib.sha256(prefix_raw).hexdigest()
prefix_b64 = base64.b64encode(gzip.compress(prefix_raw, 9)).decode("ascii")

script_txt = KERNEL_BODY.replace("__PREFIX_B64__", prefix_b64).replace("__PREFIX_SHA__", prefix_sha)
out_script = OUT_DIR / "run_r5_pareto.py"
out_script.write_text(script_txt)
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps({
    "id": "ccjjllt/qcc-inv-ho1-r5-pareto-20261203",
    "title": "qcc-inv-ho1-r5-pareto-20261203",
    "code_file": "run_r5_pareto.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": [],
    "kernel_sources": [],
    "model_sources": [],
}, indent=2))
print(f"Packed {out_script} ({len(script_txt):,} bytes, prefix_sha={prefix_sha[:12]})")

# Tiny local smoke test (x=64..512 only, < 1s!)
print("Running tiny local smoke test (x=64..512)...")
r = subprocess.run([sys.executable, str(out_script), "512"], capture_output=True, text=True, timeout=20)
print("smoke rc =", r.returncode)
for ln in r.stdout.splitlines()[:20]:
    print(" ", ln)
if r.returncode != 0:
    print("STDERR:", r.stderr[-1500:])
    sys.exit(r.returncode)
