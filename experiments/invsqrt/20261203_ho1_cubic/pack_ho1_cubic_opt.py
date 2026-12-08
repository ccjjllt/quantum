#!/usr/bin/env python3
"""
Packer for 02c_HO1 Exact Autopsy + Row-5 Cubic Table Optimizer (0 extra CCX!)
+ Fixed x>=64 Cubic-ACC/Cubic-Tail Evaluation + Full 02c_HO1 Polynomial Ceiling
on ALL 3,133,452 inputs of invsqrt_joint_m8015625.kmx!

Runs in ~45 seconds on Colab CPU via C99 + HiGHS LP.
"""
import base64
import gzip
import hashlib
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
OUT_SCRIPT = ROOT / "artifacts/20261203_ho1_cubic/run_ho1_cubic_opt.py"

SCRIPT_BODY = r'''#!/usr/bin/env python3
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
OUT = Path("/content/ho1_cubic_out") if Path("/content").exists() else Path("/tmp/ho1_cubic_smoke")
OUT.mkdir(parents=True, exist_ok=True)

C_HO1 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

typedef struct {
    int32_t op;
    int32_t a0, a1, a2;
    int32_t g, pad;
    uint64_t val;
} Op;

#define NW 1024
#define CHUNK (NW * 64)

/*
Mode:
  0: BASE (no modification) + optionally dump witness states at PC=5642 and PC=6279
  1: Replace Row-5 cubic 3-bit lookup table v(q14,q13,q12) (orig: 0,0,0,0,1,1,2,3) at PC=6187..6191!
     param[0..7] = v[0..7] (in 0..3 -> placed on (q34=bit0, q23=bit1) at PC=6191!)
     WAIT: Notice at PC=6187..6191:
       6187: CCX q14 q13 q23       -> q23 = bit1
       6188: X q12
       6189: CCX q23 q12 q34
       6190: X q12
       6191: CX q14 q34            -> q34 = bit0
     And later at PC=6204..6209 q34 is uncomputed, and at PC=6277..6278 q23 is uncomputed!
     So replacing PC=6187..6191 with ANY (bit0=q34, bit1=q23) function of (q14, q13, q12, q11)
     and resetting q34=0 at 6206 (HMR q34) and q23=0 at 6277 (HMR q23) is 100% physically exact!
  2: Add signed integer delta_ACC[i] (read from int16_t delta_arr[x-64]) directly into
     9-bit ACC = [q29, q25, q31, q0, q1, q2, q3, q4, q24] at PC=6279!
  3: Add signed integer delta_R8[i] (read from int16_t delta_arr[x-64]) directly into
     11-bit R8 = [q24, q29, q25, q31, q0, q1, q2, q3, q4, q5, q6] at PC=8415!
  4: Dump (q5..q14, q26, ACC_before_5642, ACC_after_6279) for ALL x=64..MAX_X!
*/

static const int ACC_W[9] = {29, 25, 31, 0, 1, 2, 3, 4, 24};
static const int R8_W[11] = {24, 29, 25, 31, 0, 1, 2, 3, 4, 5, 6};

static inline void add_signed_reg(uint64_t q[36][NW], const int *wires, int nbits, const int16_t *deltas, int n) {
    for (int i = 0; i < n; i++) {
        int d = (int)deltas[i];
        if (d == 0) continue;
        int w = i >> 6, b = i & 63;
        uint64_t bit = 1ULL << b;
        uint32_t cur = 0;
        for (int k = 0; k < nbits; k++) {
            if (q[wires[k]][w] & bit) cur |= (1U << k);
        }
        uint32_t nxt = (uint32_t)((int)cur + d) & ((1U << nbits) - 1U);
        uint32_t diff = cur ^ nxt;
        for (int k = 0; k < nbits; k++) {
            if ((diff >> k) & 1U) q[wires[k]][w] ^= bit;
        }
    }
}

static inline void sim_chunk(
    const Op *ops, int nops, int skip_s, int skip_e,
    int mode, const int vtab[16], int vbits,
    const int16_t *delta_arr,
    uint32_t start_x, int n,
    uint8_t *B_out, uint64_t *fix_out, uint32_t total_N,
    uint16_t *u1_out, uint8_t *sgn_out, uint16_t *acc_b_out, uint16_t *acc_a_out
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
    for (int i = 0; i < n; i++) fix_v[i] = (1ULL << 62);
    for (int i = 0; i < n; i++) {
        uint32_t x = start_x + (uint32_t)i;
        int w = i >> 6, b = i & 63;
        uint64_t bit = 1ULL << b;
        for (int k = 0; k < 22; k++) if ((x >> k) & 1U) q[k][w] |= bit;
    }
    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;

    uint32_t base_i = start_x - 64U;

    for (int pc = 0; pc < nops; pc++) {
        if (pc >= skip_s && pc < skip_e) continue;

        /* Dump at entry to 02c_HO1 (after CX q26 q5..q14 at pc=5651, BEFORE X q14 at 5652!) */
        if (mode == 4 && pc == 5652) {
            for (int i = 0; i < n; i++) {
                int w = i >> 6, b = i & 63;
                uint64_t bit = 1ULL << b;
                uint16_t u1 = 0;
                for (int k = 0; k < 10; k++) if (q[5 + k][w] & bit) u1 |= (uint16_t)(1U << k);
                uint16_t acc = 0;
                for (int k = 0; k < 9; k++) if (q[ACC_W[k]][w] & bit) acc |= (uint16_t)(1U << k);
                u1_out[base_i + i] = u1;
                sgn_out[base_i + i] = (q[26][w] & bit) ? 1 : 0;
                acc_b_out[base_i + i] = acc;
            }
        }
        /* Replace Row-5 cubic table at pc=6187..6191 (0-based)!
           Lines 6188..6192 (1-based) = pc 6187..6191 (0-based):
             6187: CCX q14 q13 q23
             6188: X q12
             6189: CCX q23 q12 q34
             6190: X q12
             6191: CX q14 q34
           Replace with arbitrary 2-bit table vtab[idx] -> q34 = v&1, q23 = (v>>1)&1! */
        if (mode == 1 && pc == 6187) {
            for (int w = 0; w < nwords; w++) {
                uint64_t b14 = q[14][w], b13 = q[13][w], b12 = q[12][w], b11 = q[11][w];
                uint64_t out0 = 0, out1 = 0;
                int lim = (vbits == 3) ? 8 : 16;
                for (int idx = 0; idx < lim; idx++) {
                    int v = vtab[idx];
                    if (v == 0) continue;
                    uint64_t m = ~0ULL;
                    if (vbits == 3) {
                        m &= (idx & 4) ? b14 : ~b14;
                        m &= (idx & 2) ? b13 : ~b13;
                        m &= (idx & 1) ? b12 : ~b12;
                    } else {
                        m &= (idx & 8) ? b14 : ~b14;
                        m &= (idx & 4) ? b13 : ~b13;
                        m &= (idx & 2) ? b12 : ~b12;
                        m &= (idx & 1) ? b11 : ~b11;
                    }
                    if (v & 1) out0 |= m;
                    if (v & 2) out1 |= m;
                }
                q[34][w] ^= out0;
                q[23][w] ^= out1;
            }
            pc = 6191; /* skip 6187..6191 */
            continue;
        }
        if (mode == 2 && pc == 6279) {
            add_signed_reg(q, ACC_W, 9, delta_arr + base_i, n);
        }
        if (mode == 4 && pc == 6279) {
            for (int i = 0; i < n; i++) {
                int w = i >> 6, b = i & 63;
                uint64_t bit = 1ULL << b;
                uint16_t acc = 0;
                for (int k = 0; k < 9; k++) if (q[ACC_W[k]][w] & bit) acc |= (uint16_t)(1U << k);
                acc_a_out[base_i + i] = acc;
            }
        }
        if (mode == 3 && pc == 8415) {
            add_signed_reg(q, R8_W, 11, delta_arr + base_i, n);
        }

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
            case 9: sp++; memcpy(stk[sp], mask, (size_t)nwords * sizeof(uint64_t)); break;
            case 10: sp--; break;
            case 7: { uint64_t *d = bits[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 8: { uint64_t *d = bits[o->a0]; for (int w = 0; w < nwords; w++) d[w] &= ~mask[w]; break; }
            case 6: {
                uint64_t *qw = q[o->a0], *bw = bits[o->a1];
                for (int w = 0; w < nwords; w++) { uint64_t m = mask[w]; bw[w] &= ~m; qw[w] &= ~m; }
                break;
            }
            case 1: { uint64_t *d = q[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 2: { const uint64_t *c0 = q[o->a0]; uint64_t *d = q[o->a1]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & mask[w]; break; }
            case 3: { const uint64_t *c0 = q[o->a0], *c1 = q[o->a1]; uint64_t *d = q[o->a2]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & c1[w] & mask[w]; break; }
            case 4: { uint64_t *u = q[o->a0], *v = q[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            case 5: { const uint64_t *c0 = q[o->a0]; uint64_t *u = q[o->a1], *v = q[o->a2]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & c0[w] & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            case 11: { const uint64_t *c0 = q[o->a0]; for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } } break; }
            case 12: { const uint64_t *c0 = q[o->a0], *c1 = q[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & c1[w] & mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } } break; }
            case 13: { const uint64_t *c0 = q[o->a0], *c1 = q[o->a1], *c2 = q[o->a2]; for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & c1[w] & c2[w] & mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } } break; }
            case 14: { for (int w = 0; w < nwords; w++) { uint64_t f = mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } } break; }
            case 15: { const uint64_t *c0 = q[o->a0]; uint64_t addv = o->val; for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += addv; f &= f-1; } } break; }
            case 16: { const uint64_t *c0 = q[o->a0]; uint64_t *dst = rot_b[o->val]; for (int w = 0; w < nwords; w++) dst[w] = c0[w] & mask[w]; break; }
            default: break;
        }
    }
    if (mode != 4) {
        memcpy(fix_out + base_i, fix_v, (size_t)n * sizeof(uint64_t));
        for (int r = 0; r < 33; r++) {
            uint8_t *row = B_out + (size_t)r * total_N + base_i;
            for (int i = 0; i < n; i++) row[i] = (uint8_t)((rot_b[r][i >> 6] >> (i & 63)) & 1ULL);
        }
    }
}

int main(int argc, char **argv) {
    /* argv: ops.bin skip_s skip_e total_N mode out_prefix [extra...] */
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0;
    if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);
    int skip_s = atoi(argv[2]), skip_e = atoi(argv[3]);
    uint32_t total_N = (uint32_t)strtoul(argv[4], NULL, 10);
    int mode = atoi(argv[5]);
    const char *pref = argv[6];
    uint32_t count_N = total_N - 63U;

    int vtab[16] = {0};
    int vbits = 3;
    int16_t *delta_arr = NULL;
    if (mode == 1) {
        vbits = atoi(argv[7]);
        int lim = (vbits == 3) ? 8 : 16;
        for (int k = 0; k < lim; k++) vtab[k] = atoi(argv[8 + k]);
    } else if (mode == 2 || mode == 3) {
        delta_arr = malloc((size_t)count_N * sizeof(int16_t));
        FILE *fd = fopen(argv[7], "rb");
        if (fread(delta_arr, 2, count_N, fd) != count_N) return 9;
        fclose(fd);
    }

    uint8_t *B = (mode != 4) ? malloc((size_t)33 * count_N) : NULL;
    uint64_t *fix = (mode != 4) ? malloc((size_t)count_N * sizeof(uint64_t)) : NULL;
    uint16_t *u1 = (mode == 4) ? malloc((size_t)count_N * sizeof(uint16_t)) : NULL;
    uint8_t *sgn = (mode == 4) ? malloc((size_t)count_N) : NULL;
    uint16_t *acc_b = (mode == 4) ? malloc((size_t)count_N * sizeof(uint16_t)) : NULL;
    uint16_t *acc_a = (mode == 4) ? malloc((size_t)count_N * sizeof(uint16_t)) : NULL;

    for (uint32_t start = 64U; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U);
        if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, skip_s, skip_e, mode, vtab, vbits, delta_arr,
                  start, n, B, fix, count_N, u1, sgn, acc_b, acc_a);
    }

    char path[512];
    if (mode != 4) {
        snprintf(path, sizeof(path), "%s_B.bin", pref);
        FILE *fb = fopen(path, "wb"); fwrite(B, 1, (size_t)33 * count_N, fb); fclose(fb);
        snprintf(path, sizeof(path), "%s_fix.bin", pref);
        FILE *ff = fopen(path, "wb"); fwrite(fix, sizeof(uint64_t), count_N, ff); fclose(ff);
    } else {
        snprintf(path, sizeof(path), "%s_u1.bin", pref);
        FILE *f1 = fopen(path, "wb"); fwrite(u1, 2, count_N, f1); fclose(f1);
        snprintf(path, sizeof(path), "%s_sgn.bin", pref);
        FILE *f2 = fopen(path, "wb"); fwrite(sgn, 1, count_N, f2); fclose(f2);
        snprintf(path, sizeof(path), "%s_accb.bin", pref);
        FILE *f3 = fopen(path, "wb"); fwrite(acc_b, 2, count_N, f3); fclose(f3);
        snprintf(path, sizeof(path), "%s_acca.bin", pref);
        FILE *f4 = fopen(path, "wb"); fwrite(acc_a, 2, count_N, f4); fclose(f4);
    }
    free(ops); free(delta_arr); free(B); free(fix); free(u1); free(sgn); free(acc_b); free(acc_a);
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
    for line in lines:
        if line.startswith("#") or not line.strip():
            ops.append((0, 0, 0, 0, -1, 0))
            continue
        tok = line.split()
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
                ops.append((16, w, 0, 0, g, ridx))
        elif op in op_map:
            code = op_map[op]
            args = [0, 0, 0]
            for idx, t in enumerate(tok[1:4]):
                args[idx] = int(t[1:])
            ops.append((code, args[0], args[1], args[2], g, 0))
        else:
            ops.append((0, 0, 0, 0, -1, 0))
    return ops, angles

def rprice(m, count):
    if m is None or m <= 0: return None
    return count * (0.56 * math.log2(count * (2 ** 64) / (math.pi * m)) + 5.3) / 4.0

def signed64(v):
    v &= MASK
    return v - U64 if v >= (1 << 63) else v

def compute_tar_tol(total_N):
    count_N = total_N - 63
    tar = np.empty(count_N, dtype=np.uint64)
    tol = np.empty(count_N, dtype=np.int64)
    c130 = 1 << 130
    for i in range(count_N):
        r = math.isqrt(c130 // (i + 64))
        tar[i] = ((r + 1) >> 1) & MASK
        tol[i] = r >> 25
    return tar, tol

def fit_lp(B, initial, tol, keep, max_rounds=30):
    scale = 2.0 ** 28
    cap = 1 << 46
    k = len(keep)
    total_N = len(tol)
    m0 = tol - np.abs(initial)
    def minima(a, count):
        c = min(count, len(a) - 1)
        return np.argpartition(a, c)[:c + 1]
    wits = [w - 64 for w in (64, 484, 1395, 1164540, 1274250, 1422462, 1518773, 2934197, 3133452) if 64 <= w <= total_N + 63]
    active = np.unique(np.r_[minima(m0, 256), np.array(wits, dtype=np.int64),
                             np.linspace(0, total_N - 1, min(512, total_N), dtype=np.int64)])
    best, best_x, best_delta, upper = -(2**62), -1, None, float("inf")
    for step in range(max_rounds):
        vals = B[np.ix_(keep, active)].T.astype(np.float64)
        n = len(active)
        A = np.column_stack((np.vstack((vals, -vals)), np.ones(2 * n)))
        rhs = np.r_[tol[active] - initial[active], tol[active] + initial[active]] / scale
        res = linprog([0] * k + [-1], A_ub=A, b_ub=rhs,
                      bounds=[(-cap / scale, cap / scale)] * k + [(None, None)],
                      method="highs",
                      options={"primal_feasibility_tolerance": 1e-9, "dual_feasibility_tolerance": 1e-9})
        if not res.success: return None, -1, None
        upper = min(upper, float(res.x[-1] * scale))
        delta = np.rint(res.x[:k] * scale).astype(np.int64)
        err = initial.copy()
        for ii, j in enumerate(keep):
            if delta[ii]: err += B[j].astype(np.int64) * int(delta[ii])
        marg = tol - np.abs(err)
        ix = int(np.argmin(marg))
        if int(marg[ix]) > best:
            best, best_x, best_delta = int(marg[ix]), ix + 64, delta.copy()
        if upper - best <= k + 10: break
        nxt = np.unique(np.concatenate([active, minima(marg, 384)]))
        if len(nxt) == len(active): break
        active = nxt
    return int(best), int(best_x), best_delta

def main():
    total_N = int(sys.argv[1]) if (len(sys.argv) > 1 and sys.argv[1].isdigit()) else MAX_X
    t0 = time.time()
    raw = gzip.decompress(base64.b64decode(PREFIX_B64))
    assert hashlib.sha256(raw).hexdigest() == PREFIX_SHA
    lines = raw.decode().splitlines()
    s_skip = [i for i, l in enumerate(lines) if l == "#SKIP_X63_START"][0]
    e_skip = [i for i, l in enumerate(lines) if l == "#SKIP_X63_END"][0]
    ops, angles = parse_ops(lines)
    center = np.array([signed64((angles[p] + U64 // 2) // U64) + (1 << p) for p in range(28, 61)], dtype=np.int64)

    ops_bin = OUT / "ops.bin"
    with open(ops_bin, "wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for o in ops:
            f.write(struct.pack("<6iQ", o[0], o[1], o[2], o[3], o[4], 0, o[5]))

    c_src, c_bin = OUT / "ho1_sim.c", OUT / "ho1_sim"
    c_src.write_text(C_HO1)
    cc = "gcc" if subprocess.run(["which", "gcc"], capture_output=True).returncode == 0 else "clang"
    subprocess.run([cc, "-O3", "-march=native", str(c_src), "-o", str(c_bin), "-lm"], check=True)
    print(f"[HO1_CUBIC] Built C99 in {time.time()-t0:.2f}s (N={total_N:,})", flush=True)

    tar, tol = compute_tar_tol(total_N)
    count_N = total_N - 63
    pref = str(OUT / "run")

    def eval_run(label, mode, extra_args, check_32=True):
        subprocess.run([str(c_bin), str(ops_bin), str(s_skip), str(e_skip), str(total_N), str(mode), pref] + extra_args, check=True)
        B = np.fromfile(pref + "_B.bin", dtype=np.uint8).reshape(33, count_N)
        fix = np.fromfile(pref + "_fix.bin", dtype=np.uint64)
        nom = fix.copy()
        for j in range(33): nom -= B[j].astype(np.uint64) * np.uint64(1 << (28 + j))
        init = (nom - tar).view(np.int64)
        for j, off in enumerate(center): init += B[j].astype(np.int64) * off
        if int(np.max(np.abs(init))) > 10**14:
            print(f"  [{label:34s}] WRAP max|init|={int(np.max(np.abs(init))):,}", flush=True)
            return None
        m33, wx33, _ = fit_lp(B, init, tol, list(range(33)))
        rp33 = rprice(m33, 33) if (m33 is not None and m33 > 0) else None
        save33 = (rp_base - rp33) if rp33 is not None else None
        s32 = ""
        m32, save32 = None, None
        if check_32 and (m33 is not None and m33 > 80_000_000):
            # Test dropping bit 28 (keep 1..32)!
            init32 = init + B[0].astype(np.int64) * ((1 << 28) - int(center[0]))
            m32, wx32, _ = fit_lp(B, init32, tol, list(range(1, 33)))
            rp32 = rprice(m32, 32) if (m32 is not None and m32 > 0) else None
            save32 = (rp_base - rp32) if rp32 is not None else None
            if save32 is not None:
                s32 = f" | 32r: m={m32:,} wx={wx32} GROSS={save32:+.3f} TE ({save32*36:+.1f}c)!!"
            else:
                s32 = f" | 32r: m={m32:,}"
        g33 = f"{save33:+.3f} TE ({save33*36:+.1f}c)" if save33 is not None else "INFEAS"
        print(f"  [{label:34s}] 33r: m={m33:+12,d} wx={wx33:7d} GROSS={g33}{s32}", flush=True)
        return {"label": label, "m33": m33, "wx33": wx33, "gross33": save33, "m32": m32, "gross32": save32}

    # 0. BASE
    rp_base = 0.0
    subprocess.run([str(c_bin), str(ops_bin), str(s_skip), str(e_skip), str(total_N), "0", pref], check=True)
    B0 = np.fromfile(pref + "_B.bin", dtype=np.uint8).reshape(33, count_N)
    fix0 = np.fromfile(pref + "_fix.bin", dtype=np.uint64)
    nom0 = fix0.copy()
    for j in range(33): nom0 -= B0[j].astype(np.uint64) * np.uint64(1 << (28 + j))
    init0 = (nom0 - tar).view(np.int64)
    for j, off in enumerate(center): init0 += B0[j].astype(np.int64) * off
    m_base, wx_base, _ = fit_lp(B0, init0, tol, list(range(33)))
    rp_base = rprice(m_base, 33)
    print(f"[BASE] m={m_base:,} wx={wx_base:,} rp={rp_base:.4f} TE", flush=True)

    # 1. DUMP 02c_HO1 (u1, sgn, acc_before, acc_after) across ALL 3,133,452 inputs!
    subprocess.run([str(c_bin), str(ops_bin), str(s_skip), str(e_skip), str(total_N), "4", pref], check=True)
    u1 = np.fromfile(pref + "_u1.bin", dtype=np.uint16)
    sgn = np.fromfile(pref + "_sgn.bin", dtype=np.uint8)
    acc_b = np.fromfile(pref + "_accb.bin", dtype=np.uint16)
    acc_a = np.fromfile(pref + "_acca.bin", dtype=np.uint16)
    F_ho1 = (acc_a.astype(np.int32) - acc_b.astype(np.int32)) & 511
    print(f"\n=== 02c_HO1 AUTOPSY (min F={F_ho1.min()}, max F={F_ho1.max()}, u1 range=[{u1.min()}..{u1.max()}]) ===", flush=True)
    # Check witnesses!
    xs_all = np.arange(64, total_N + 1, dtype=np.int64)
    e_all = 10 - np.searchsorted([4**j for j in range(1, 11)], xs_all, side="right")
    n_all = xs_all << (2 * e_all)
    d_all = (np.searchsorted(np.arange(513, dtype=np.int64)**2, n_all >> 4, side="right") - 1) | 1
    H_all = n_all - 16 * d_all * d_all
    u_all = H_all / (16.0 * d_all * d_all)
    for xw in (484, 1395, 1048576, 1164540, 1274250, 1518773, 2934197, 3133452):
        if xw > total_N: continue
        i = xw - 64
        u = u_all[i]
        q_u = (1 << 27) * (0.375 * u * u)
        c_u = (1 << 27) * (-0.3125 * u * u * u)
        print(f"  x={xw:7d} d={d_all[i]:3d} H={H_all[i]:+7d} u={u:+.6f} | u1={u1[i]:4d} (top3={u1[i]>>7}, top4={u1[i]>>6:2d}) sgn={sgn[i]} | acc:{acc_b[i]:3d}->{acc_a[i]:3d} F={F_ho1[i]:3d} | 3/8u2={q_u:7.1f} -5/16u3={c_u:+6.2f}", flush=True)

    # 2. TEST A: 02c_HO1 ROW-5 3-BIT & 4-BIT CUBIC TABLE OPTIMIZATION (0 EXTRA CCX OR LESS!!)
    print(f"\n=== TEST A: 02c_HO1 ROW-5 CUBIC TABLE v(q14,q13,q12[,q11]) ===", flush=True)
    tables_3 = [
        ("ORIG [0,0,0,0,1,1,2,3] (2ccx)",   [0,0,0,0, 1,1,2,3]),
        ("0CCX [0,0,0,0,0,0,0,0] (-4TE)",   [0,0,0,0, 0,0,0,0]),
        ("0CCX [0,0,0,0,1,1,1,1] (-4TE)",   [0,0,0,0, 1,1,1,1]),
        ("1CCX [0,0,0,0,0,0,1,1] (-2TE)",   [0,0,0,0, 0,0,1,1]),
        ("1CCX [0,0,0,0,1,1,2,2] (-2TE)",   [0,0,0,0, 1,1,2,2]),
        ("1CCX [0,0,0,0,1,1,3,3] (-2TE)",   [0,0,0,0, 1,1,3,3]),
        ("1CCX [0,0,0,1,1,1,1,2] (-2TE)",   [0,0,0,1, 1,1,1,2]),
        ("2CCX [0,0,0,1,1,1,2,3] (0TE)",    [0,0,0,1, 1,1,2,3]),
        ("2CCX [0,0,0,1,1,2,2,3] (0TE)",    [0,0,0,1, 1,2,2,3]),
        ("2CCX [0,0,0,1,1,2,3,3] (0TE)",    [0,0,0,1, 1,2,3,3]),
        ("2CCX [0,0,0,0,1,2,2,3] (0TE)",    [0,0,0,0, 1,2,2,3]),
        ("2CCX [0,0,0,0,1,2,3,3] (0TE)",    [0,0,0,0, 1,2,3,3]),
        ("2CCX [0,0,1,1,1,2,2,3] (0TE)",    [0,0,1,1, 1,2,2,3]),
        ("2CCX [0,0,0,0,0,1,2,3] (0TE)",    [0,0,0,0, 0,1,2,3]),
        ("2CCX [0,0,0,0,0,1,1,2] (0TE)",    [0,0,0,0, 0,1,1,2]),
        ("2CCX [0,0,0,0,0,0,1,2] (0TE)",    [0,0,0,0, 0,0,1,2]),
    ]
    res_all = []
    for name, tab in tables_3:
        r = eval_run(name, 1, ["3"] + [str(v) for v in tab])
        if r: res_all.append(r)

    # 4-bit tables using (q14,q13,q12,q11) (top 4 bits of |u_1|!)
    tables_4 = [
        ("4b [0*5,1*5,2*3,3*3]",  [0,0,0,0,0, 1,1,1,1,1, 2,2,2, 3,3,3]),
        ("4b [0*6,1*4,2*3,3*3]",  [0,0,0,0,0,0, 1,1,1,1, 2,2,2, 3,3,3]),
        ("4b [0*7,1*4,2*3,3*2]",  [0,0,0,0,0,0,0, 1,1,1,1, 2,2,2, 3,3]),
        ("4b [0*9,1*3,2*2,3*2]",  [0,0,0,0,0,0,0,0,0, 1,1,1, 2,2, 3,3]),
        ("4b [0*10,1*3,2*2,3*1]", [0,0,0,0,0,0,0,0,0,0, 1,1,1, 2,2, 3]),
    ]
    for name, tab in tables_4:
        r = eval_run(name, 1, ["4"] + [str(v) for v in tab])
        if r: res_all.append(r)

    # 3. TEST B: EXACT x>=64 CUBIC CORRECTION AT PC=6279 (ACC) AND PC=8415 (R8)!
    print(f"\n=== TEST B: FIXED x>=64 CUBIC CORRECTION AT PC=6279 (ACC) & PC=8415 (R8) ===", flush=True)
    dbar = (d_all // 16) * 16 + 8
    CUBIC_THRESH = {1: (5,), 2: (4, 6, 7), 3: (3, 5, 6, 6, 7, 7, 7)}
    d_bin = OUT / "delta.bin"
    for depth in (1, 2, 3):
        mc = np.zeros(count_N, dtype=np.int64)
        for a in CUBIC_THRESH[depth]:
            mc += (128 * np.abs(H_all) >= (2 * a - 1) * dbar * dbar)
        sign_h = np.where(H_all < 0, 1, np.where(H_all > 0, -1, 0))
        C_raw = sign_h * mc * (1 << (4 - depth))
        # Test into R8 at PC=8415 (both +C and -C!)
        for mult, mlbl in [(1, "+1"), (-1, "-1")]:
            arr = (C_raw * mult).astype(np.int16)
            arr.tofile(d_bin)
            r = eval_run(f"R8_8415 cubic_d{depth} ({mlbl})", 3, [str(d_bin)])
            if r: res_all.append(r)
        # Test into ACC at PC=6279 (scaled by 1/8, 1/4, 1/2, 1!)
        for div, dlbl in [(8, "/8"), (4, "/4"), (2, "/2"), (1, "/1")]:
            arr = np.rint(C_raw / div).astype(np.int16)
            arr.tofile(d_bin)
            r = eval_run(f"ACC_6279 cubic_d{depth} ({dlbl})", 2, [str(d_bin)])
            if r: res_all.append(r)

    # 4. TEST C: EXACT CONTINUOUS CUBIC & QUADRATIC RESIDUAL CEILING AT PC=6279 (ACC) & PC=8415 (R8)!
    print(f"\n=== TEST C: EXACT TAYLOR CEILING AT PC=8415 (R8) & PC=6279 (ACC) ===", flush=True)
    # Exact cubic term in U units = 2^27 * (-5/16 u^3 + 35/128 u^4)
    U_ho = (1 << 27) * (-0.3125 * (u_all ** 3) + (35.0 / 128.0) * (u_all ** 4))
    for mult, lbl in [(1.0, "R8 +exact_cubic"), (0.5, "R8 +0.5*cubic"), (2.0, "R8 +2.0*cubic")]:
        arr = np.rint(U_ho * mult).astype(np.int16)
        arr.tofile(d_bin)
        r = eval_run(lbl, 3, [str(d_bin)])
        if r: res_all.append(r)
    # Also test pure function of (u1, sgn) ONLY added to ACC at PC=6279!
    # Notice u ~ (1 - 2*sgn) * u1 / C_scale. Let's regress exact U_ho against u1^3 * (1 - 2*sgn) AND F_ho1 against u^2!
    u1_f = u1.astype(np.float64)
    s_f = np.where(sgn == 0, 1.0, -1.0)
    # Fit F_ho1 vs (u_all^2, u_all^3) to reveal EXACT scaling of ACC!
    X_fit = np.column_stack([np.ones(count_N), (1 << 27) * 0.375 * u_all**2, (1 << 27) * (-0.3125) * u_all**3])
    coef, *_ = np.linalg.lstsq(X_fit, F_ho1.astype(np.float64), rcond=None)
    print(f"  [FIT F_ho1 ~ a0 + a2*(3/8*2^27*u^2) + a3*(-5/16*2^27*u^3)]: coef = {coef}", flush=True)
    X_u1 = np.column_stack([np.ones(count_N), u1_f**2, s_f * (u1_f**3)])
    coef_u1, *_ = np.linalg.lstsq(X_u1, F_ho1.astype(np.float64), rcond=None)
    print(f"  [FIT F_ho1 ~ b0 + b2*u1^2 + b3*s*u1^3]: coef = {coef_u1}", flush=True)

    # Test pure |u1|-cubic adjustments of various amplitudes into ACC at PC=6279!
    # Wait: what is exact (1+u)^(-1/2) - (1 - u/2 + 3/8 u^2) vs F_ho1?
    # Let's test adding round(k * s_f * (u1/1024)^3) into ACC at PC=6279 for k in {-16,-8,-4,-2,+2,+4,+8,+16}!
    for amp in (-16, -8, -4, -2, 2, 4, 8, 16):
        arr = np.rint(amp * s_f * ((u1_f / 1024.0) ** 3)).astype(np.int16)
        arr.tofile(d_bin)
        r = eval_run(f"ACC_6279 amp={amp:+3d}*s*(u1/1024)^3", 2, [str(d_bin)])
        if r: res_all.append(r)

    # Test ideal oracle replacing F_ho1 by exact rounded polynomial of u!
    # If ACC unit = 1/coef[1] of U, then exact target F_star = round(coef[0] + coef[1]*2^27*(3/8 u^2 - 5/16 u^3 + 35/128 u^4))
    if abs(coef[1]) > 1e-6:
        U_ideal_ho = (1 << 27) * ((1.0 + u_all)**(-0.5) - (1.0 - 0.5 * u_all))
        for c_off in (-1, 0, 1):
            F_star = np.rint(coef[0] + c_off + coef[1] * U_ideal_ho).astype(np.int32)
            delta_acc = (F_star - F_ho1.astype(np.int32)).astype(np.int16)
            delta_acc.tofile(d_bin)
            r = eval_run(f"ACC_6279 IDEAL_F_star (off={c_off:+d})", 2, [str(d_bin)])
            if r: res_all.append(r)

    (OUT / "ho1_cubic_results.json").write_text(json.dumps(res_all, indent=2))
    print(f"\n[DONE] wall={time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
'''

def main():
    src_v2 = (ROOT / "artifacts/20261203_prec_upgrade/run_prec_upgrade_v2.py").read_text()
    b64_line = [l for l in src_v2.splitlines() if l.startswith('PREFIX_B64 = "')][0]
    sha_line = [l for l in src_v2.splitlines() if l.startswith('PREFIX_SHA = "')][0]
    prefix_b64 = b64_line.split('"')[1]
    prefix_sha = sha_line.split('"')[1]
    script = SCRIPT_BODY.replace("__PREFIX_B64__", prefix_b64).replace("__PREFIX_SHA__", prefix_sha)
    OUT_SCRIPT.parent.mkdir(parents=True, exist_ok=True)
    OUT_SCRIPT.write_text(script)
    print(f"Packed {OUT_SCRIPT} ({len(script):,} bytes)")

if __name__ == "__main__":
    main()
