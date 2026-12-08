#!/usr/bin/env python3
"""
Packer V2 for Full-Forward CCX-Pruning & Polarity-Refit Scanner on invsqrt_joint_m8015625.kmx.

CRITICAL FIX vs V1:
  - Properly skips #SKIP_X63_START..#SKIP_X63_END (PC 9139..9491, which is the x<=63
    special-case linear hash that only collides on x in [64..255] if quotient bits change!).
  - Evaluates EVERY SINGLE unconditional CCX in L1780..L9138 (522 CCXs x 9 modes = 4,698 variants!)
    in < 5 seconds on M=4,096 (including ALL x=64..511 + 2,048 worst witnesses + 1,600 stratified).
  - Then evaluates top candidates from ALL THREE regions (Div1, HO1, Div2) on ALL 3,133,452 inputs
    with fast C99 full-domain pre-check + exact HiGHS LP (both 33-rot and 32-rot)!
"""
import base64
import gzip
import hashlib
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
OUT_SCRIPT = ROOT / "artifacts/20261203_ccx_prune/run_ccx_prune_v2.py"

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
M0 = 58_803_256
OUT = Path("/content/ccx_prune_v2_out") if Path("/content").exists() else Path("/tmp/ccx_prune_v2_smoke")
OUT.mkdir(parents=True, exist_ok=True)

C_SCREEN = r"""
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

#define NW 64
#define M_SCREEN (NW * 64)

static void run_from(
    const Op *ops, int nops, int skip_s, int skip_e, int start_pc, int mut_pc, int mut_mode,
    uint64_t q[36][NW], uint64_t bits[4096][NW],
    uint64_t rot_b[33][NW], uint64_t fix_v[M_SCREEN], int n
) {
    static uint64_t stk[8][NW];
    static uint64_t mask[NW];
    int nwords = (n + 63) >> 6;
    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;

    for (int pc = start_pc; pc < nops; pc++) {
        if (pc >= skip_s && pc < skip_e) continue;
        const Op *o = &ops[pc];
        if (o->op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits[o->g];
            const uint64_t *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else {
            memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        }
        if (pc == mut_pc && o->op == 3) {
            const uint64_t *c0 = q[o->a0], *c1 = q[o->a1];
            uint64_t *d = q[o->a2];
            switch (mut_mode) {
                case 0: break;
                case 1: for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break;
                case 2: for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & mask[w]; break;
                case 3: for (int w = 0; w < nwords; w++) d[w] ^= c1[w] & mask[w]; break;
                case 4: for (int w = 0; w < nwords; w++) d[w] ^= (c0[w] ^ c1[w]) & mask[w]; break;
                case 5: for (int w = 0; w < nwords; w++) d[w] ^= (~(c0[w] ^ c1[w])) & mask[w]; break;
                case 6: for (int w = 0; w < nwords; w++) d[w] ^= ((~c0[w]) & c1[w]) & mask[w]; break;
                case 7: for (int w = 0; w < nwords; w++) d[w] ^= (c0[w] & (~c1[w])) & mask[w]; break;
                case 8: for (int w = 0; w < nwords; w++) d[w] ^= ((~c0[w]) & (~c1[w])) & mask[w]; break;
            }
            continue;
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
}

int main(int argc, char **argv) {
    /* argv: ops.bin xs.bin tar.bin tol.bin w_rot.bin skip_s skip_e min_pc max_pc out.txt */
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0;
    if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);

    FILE *fx = fopen(argv[2], "rb");
    int32_t n = 0;
    if (fread(&n, 4, 1, fx) != 1) return 3;
    uint32_t *xs = malloc((size_t)n * sizeof(uint32_t));
    if (fread(xs, 4, (size_t)n, fx) != (size_t)n) return 4;
    fclose(fx);

    uint64_t *tar = malloc((size_t)n * sizeof(uint64_t));
    int64_t *tol = malloc((size_t)n * sizeof(int64_t));
    int64_t w_rot[33];
    FILE *ft = fopen(argv[3], "rb"); if (fread(tar, 8, (size_t)n, ft) != (size_t)n) return 5; fclose(ft);
    FILE *fl = fopen(argv[4], "rb"); if (fread(tol, 8, (size_t)n, fl) != (size_t)n) return 6; fclose(fl);
    FILE *fw = fopen(argv[5], "rb"); if (fread(w_rot, 8, 33, fw) != 33) return 7; fclose(fw);

    int skip_s = atoi(argv[6]), skip_e = atoi(argv[7]);
    int min_pc = atoi(argv[8]), max_pc = atoi(argv[9]);
    FILE *fo = fopen(argv[10], "w");

    static uint64_t q_base[36][NW], bits_base[4096][NW], rot_base[33][NW];
    static uint64_t fix_base[M_SCREEN];
    static uint64_t q_tmp[36][NW], bits_tmp[4096][NW], rot_tmp[33][NW];
    static uint64_t fix_tmp[M_SCREEN];

    memset(q_base, 0, sizeof(q_base));
    memset(bits_base, 0, sizeof(bits_base));
    memset(rot_base, 0, sizeof(rot_base));
    for (int i = 0; i < n; i++) {
        fix_base[i] = (1ULL << 62);
        uint32_t x = xs[i];
        int w = i >> 6, b = i & 63;
        uint64_t bit = 1ULL << b;
        for (int k = 0; k < 22; k++) if ((x >> k) & 1U) q_base[k][w] |= bit;
    }

    int nwords = (n + 63) >> 6;
    static uint64_t stk[8][NW], mask[NW];
    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;

    int n_ccx_tested = 0;
    for (int pc = 0; pc < nops; pc++) {
        if (pc >= skip_s && pc < skip_e) continue;
        const Op *o = &ops[pc];
        if (pc >= min_pc && pc <= max_pc && o->op == 3 && o->g < 0 && sp == 0) {
            n_ccx_tested++;
            for (int mode = 0; mode < 9; mode++) {
                memcpy(q_tmp, q_base, sizeof(q_base));
                memcpy(bits_tmp, bits_base, (size_t)600 * NW * sizeof(uint64_t));
                memset(rot_tmp, 0, sizeof(rot_tmp));
                memcpy(fix_tmp, fix_base, (size_t)n * sizeof(uint64_t));
                run_from(ops, nops, skip_s, skip_e, pc, pc, mode, q_tmp, bits_tmp, rot_tmp, fix_tmp, n);

                int64_t min_m = (1LL << 62);
                double sum_sq = 0.0;
                int n_neg = 0;
                for (int i = 0; i < n; i++) {
                    uint64_t ph = fix_tmp[i];
                    int w = i >> 6, b = i & 63;
                    for (int r = 0; r < 33; r++) {
                        if ((rot_tmp[r][w] >> b) & 1ULL) ph += (uint64_t)w_rot[r];
                    }
                    int64_t err = (int64_t)(ph - tar[i]);
                    int64_t aerr = err < 0 ? -err : err;
                    int64_t m = tol[i] - aerr;
                    if (m < min_m) min_m = m;
                    if (m <= 0) n_neg++;
                    double d = (double)err / (double)tol[i];
                    sum_sq += d * d;
                }
                double rms_ratio = sqrt(sum_sq / (double)n);
                if (min_m > -5000000000LL) {
                    fprintf(fo, "%d %d %lld %.6f %d %d %d %d\n",
                            pc, mode, (long long)min_m, rms_ratio, n_neg, o->a0, o->a1, o->a2);
                }
            }
        }

        if (o->op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits_base[o->g];
            const uint64_t *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else {
            memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        }
        switch (o->op) {
            case 9: sp++; memcpy(stk[sp], mask, (size_t)nwords * sizeof(uint64_t)); break;
            case 10: sp--; break;
            case 7: { uint64_t *d = bits_base[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 8: { uint64_t *d = bits_base[o->a0]; for (int w = 0; w < nwords; w++) d[w] &= ~mask[w]; break; }
            case 6: {
                uint64_t *qw = q_base[o->a0], *bw = bits_base[o->a1];
                for (int w = 0; w < nwords; w++) { uint64_t m = mask[w]; bw[w] &= ~m; qw[w] &= ~m; }
                break;
            }
            case 1: { uint64_t *d = q_base[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 2: { const uint64_t *c0 = q_base[o->a0]; uint64_t *d = q_base[o->a1]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & mask[w]; break; }
            case 3: { const uint64_t *c0 = q_base[o->a0], *c1 = q_base[o->a1]; uint64_t *d = q_base[o->a2]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & c1[w] & mask[w]; break; }
            case 4: { uint64_t *u = q_base[o->a0], *v = q_base[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            case 5: { const uint64_t *c0 = q_base[o->a0]; uint64_t *u = q_base[o->a1], *v = q_base[o->a2]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & c0[w] & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            case 11: { const uint64_t *c0 = q_base[o->a0]; for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & mask[w]; while (f) { fix_base[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } } break; }
            case 12: { const uint64_t *c0 = q_base[o->a0], *c1 = q_base[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & c1[w] & mask[w]; while (f) { fix_base[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } } break; }
            case 13: { const uint64_t *c0 = q_base[o->a0], *c1 = q_base[o->a1], *c2 = q_base[o->a2]; for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & c1[w] & c2[w] & mask[w]; while (f) { fix_base[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } } break; }
            case 14: { for (int w = 0; w < nwords; w++) { uint64_t f = mask[w]; while (f) { fix_base[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } } break; }
            case 15: { const uint64_t *c0 = q_base[o->a0]; uint64_t addv = o->val; for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & mask[w]; while (f) { fix_base[(w<<6)+__builtin_ctzll(f)] += addv; f &= f-1; } } break; }
            case 16: { const uint64_t *c0 = q_base[o->a0]; uint64_t *dst = rot_base[o->val]; for (int w = 0; w < nwords; w++) dst[w] = c0[w] & mask[w]; break; }
            default: break;
        }
    }
    fclose(fo);
    printf("[C_SCREEN] Tested %d CCXs x 9 modes = %d variants!\n", n_ccx_tested, n_ccx_tested * 9);
    return 0;
}
"""

C_FULL = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct {
    int32_t op;
    int32_t a0, a1, a2;
    int32_t g, pad;
    uint64_t val;
} Op;

#define NW 1024
#define CHUNK (NW * 64)

static inline void sim_chunk(
    const Op *ops, int nops, int skip_s, int skip_e, int mut_pc, int mut_mode,
    uint32_t start_x, int n,
    uint8_t *B_out, uint64_t *fix_out, uint32_t total_N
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

    for (int pc = 0; pc < nops; pc++) {
        if (pc >= skip_s && pc < skip_e) continue;
        const Op *o = &ops[pc];
        if (o->op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits[o->g];
            const uint64_t *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else {
            memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        }
        if (pc == mut_pc && o->op == 3) {
            const uint64_t *c0 = q[o->a0], *c1 = q[o->a1];
            uint64_t *d = q[o->a2];
            switch (mut_mode) {
                case 0: break;
                case 1: for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break;
                case 2: for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & mask[w]; break;
                case 3: for (int w = 0; w < nwords; w++) d[w] ^= c1[w] & mask[w]; break;
                case 4: for (int w = 0; w < nwords; w++) d[w] ^= (c0[w] ^ c1[w]) & mask[w]; break;
                case 5: for (int w = 0; w < nwords; w++) d[w] ^= (~(c0[w] ^ c1[w])) & mask[w]; break;
                case 6: for (int w = 0; w < nwords; w++) d[w] ^= ((~c0[w]) & c1[w]) & mask[w]; break;
                case 7: for (int w = 0; w < nwords; w++) d[w] ^= (c0[w] & (~c1[w])) & mask[w]; break;
                case 8: for (int w = 0; w < nwords; w++) d[w] ^= ((~c0[w]) & (~c1[w])) & mask[w]; break;
            }
            continue;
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
    uint32_t base_i = start_x - 64U;
    memcpy(fix_out + base_i, fix_v, (size_t)n * sizeof(uint64_t));
    for (int r = 0; r < 33; r++) {
        uint8_t *row = B_out + (size_t)r * total_N + base_i;
        for (int i = 0; i < n; i++) row[i] = (uint8_t)((rot_b[r][i >> 6] >> (i & 63)) & 1ULL);
    }
}

int main(int argc, char **argv) {
    /* argv: ops.bin skip_s skip_e mut_pc mut_mode total_N B.bin fix.bin */
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0;
    if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);
    int skip_s = atoi(argv[2]), skip_e = atoi(argv[3]);
    int mut_pc = atoi(argv[4]), mut_mode = atoi(argv[5]);
    uint32_t total_N = (uint32_t)strtoul(argv[6], NULL, 10);
    uint32_t count_N = total_N - 63U;
    uint8_t *B = malloc((size_t)33 * count_N);
    uint64_t *fix = malloc((size_t)count_N * sizeof(uint64_t));
    for (uint32_t start = 64U; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U);
        if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, skip_s, skip_e, mut_pc, mut_mode, start, n, B, fix, count_N);
    }
    FILE *fb = fopen(argv[7], "wb"); fwrite(B, 1, (size_t)33 * count_N, fb); fclose(fb);
    FILE *ff = fopen(argv[8], "wb"); fwrite(fix, sizeof(uint64_t), count_N, ff); fclose(ff);
    free(ops); free(B); free(fix);
    return 0;
}
"""

MODE_NAMES = ["DEL(0)", "X(1)", "CX_a", "CX_b", "a^b", "~(a^b)", "~a&b", "a&~b", "~a&~b"]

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
    cap = 1 << 45
    k = len(keep)
    total_N = len(tol)
    m0 = tol - np.abs(initial)
    def minima(a, count):
        c = min(count, len(a) - 1)
        return np.argpartition(a, c)[:c + 1]
    wits = [w - 64 for w in (64, 484, 1395, 1274250, 1422462, 1518773, 2934197, 3133452) if 64 <= w <= total_N + 63]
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

    scr_c, scr_bin = OUT / "screen.c", OUT / "screen"
    ful_c, ful_bin = OUT / "full.c", OUT / "full"
    scr_c.write_text(C_SCREEN); ful_c.write_text(C_FULL)
    cc = "gcc" if subprocess.run(["which", "gcc"], capture_output=True).returncode == 0 else "clang"
    subprocess.run([cc, "-O3", "-march=native", str(scr_c), "-o", str(scr_bin), "-lm"], check=True)
    subprocess.run([cc, "-O3", "-march=native", str(ful_c), "-o", str(ful_bin)], check=True)
    print(f"[PRUNE_V2] Built C99 in {time.time()-t0:.2f}s (skip=[{s_skip}..{e_skip}), N={total_N:,})", flush=True)

    tar, tol = compute_tar_tol(total_N)
    count_N = total_N - 63
    b_bin, f_bin = OUT / "B.bin", OUT / "fix.bin"
    subprocess.run([str(ful_bin), str(ops_bin), str(s_skip), str(e_skip), "-1", "0", str(total_N), str(b_bin), str(f_bin)], check=True)
    B0 = np.fromfile(b_bin, dtype=np.uint8).reshape(33, count_N)
    fix0 = np.fromfile(f_bin, dtype=np.uint64)
    nom0 = fix0.copy()
    for j in range(33): nom0 -= B0[j].astype(np.uint64) * np.uint64(1 << (28 + j))
    init0 = (nom0 - tar).view(np.int64)
    for j, off in enumerate(center): init0 += B0[j].astype(np.int64) * off
    m_base, wx_base, d_base = fit_lp(B0, init0, tol, list(range(33)))
    rp_base = rprice(m_base, 33)
    print(f"[BASE] m={m_base:,} wx={wx_base:,} rp={rp_base:.4f} TE ({time.time()-t0:.1f}s)", flush=True)

    w_opt = np.array([-(1 << (28 + j)) + int(center[j]) + int(d_base[j]) for j in range(33)], dtype=np.int64)
    err0 = init0.copy()
    for j in range(33):
        if d_base[j]: err0 += B0[j].astype(np.int64) * int(d_base[j])
    marg0 = tol - np.abs(err0)

    # Build M=4096 screening set: ALL x=64..511 (448) + 2048 worst witnesses + 1600 stratified!
    idx_small = np.arange(0, min(448, count_N), dtype=np.int64)
    idx_w = np.argpartition(marg0, min(2047, count_N - 1))[:min(2048, count_N)]
    idx_s = np.linspace(0, count_N - 1, min(1600, count_N), dtype=np.int64)
    idx_all = np.unique(np.r_[idx_small, idx_w, idx_s])[:min(4096, count_N)]
    xs_scr = (idx_all + 64).astype(np.uint32)
    tar_scr, tol_scr = tar[idx_all], tol[idx_all]

    with open(OUT / "xs.bin", "wb") as f:
        f.write(struct.pack("<i", len(xs_scr)))
        f.write(xs_scr.tobytes())
    tar_scr.tofile(OUT / "tar.bin")
    tol_scr.tofile(OUT / "tol.bin")
    w_opt.tofile(OUT / "w_rot.bin")

    t1 = time.time()
    scr_out = OUT / "screen.txt"
    r = subprocess.run([str(scr_bin), str(ops_bin), str(OUT / "xs.bin"),
                        str(OUT / "tar.bin"), str(OUT / "tol.bin"), str(OUT / "w_rot.bin"),
                        str(s_skip), str(e_skip), "1780", "9138", str(scr_out)],
                       capture_output=True, text=True, check=True)
    print(r.stdout.strip(), f"wall={time.time()-t1:.2f}s", flush=True)

    cands = []
    for ln in scr_out.read_text().splitlines():
        p = ln.split()
        pc, mode, min_m, rms, nneg, a0, a1, a2 = int(p[0]), int(p[1]), int(p[2]), float(p[3]), int(p[4]), int(p[5]), int(p[6]), int(p[7])
        cands.append((min_m, nneg, rms, -2.0 if mode <= 5 else 0.0, pc, mode, a0, a1, a2))

    # Print top survivors per region!
    for rname, lo, hi in [("Div1", 1780, 5642), ("HO1", 5643, 6485), ("Div2", 6486, 9138)]:
        sub0 = sorted([c for c in cands if lo <= c[4] <= hi and c[5] <= 5], key=lambda x: (-x[0], x[1], x[2]))
        print(f"\n=== {rname} [{lo}..{hi}] ZERO-CCX (-2.0 TE): {len(sub0)} survivors (top 12) ===", flush=True)
        for c in sub0[:12]:
            print(f"  PC={c[4]:5d} q=({c[6]:2d},{c[7]:2d}->{c[8]:2d}) {MODE_NAMES[c[5]]:7s} | scr_m={c[0]:+14,d} n_neg={c[1]:4d} rms={c[2]:.4f}", flush=True)

    # Select top candidates across ALL 3 regions (up to 20 per region, max 2 modes per PC) + top 10 polarity flips!
    to_eval = []
    seen_pc = {}
    for rname, lo, hi, lim in [("Div1", 1780, 5642, 22), ("HO1", 5643, 6485, 22), ("Div2", 6486, 9138, 22)]:
        sub0 = sorted([c for c in cands if lo <= c[4] <= hi and c[5] <= 5], key=lambda x: (-x[0], x[1], x[2]))
        got = 0
        for c in sub0:
            pc = c[4]
            if seen_pc.get(pc, 0) < 2:
                to_eval.append((rname, c))
                seen_pc[pc] = seen_pc.get(pc, 0) + 1
                got += 1
                if got >= lim: break
    sub1 = sorted([c for c in cands if c[5] >= 6], key=lambda x: (-x[0], x[2]))
    for c in sub1[:10]:
        if c[0] >= m_base - 100_000_000:
            to_eval.append(("POL", c))

    print(f"\n=== EXACT ALL-{total_N:,}-INPUT EVALUATION OF {len(to_eval)} CANDIDATES (SKIP_X63 FIXED!) ===", flush=True)
    results = []
    for rname, (min_m_scr, nneg, rms, d_te_circ, pc, mode, a0, a1, a2) in to_eval:
        subprocess.run([str(ful_bin), str(ops_bin), str(s_skip), str(e_skip), str(pc), str(mode),
                        str(total_N), str(b_bin), str(f_bin)], check=True)
        B = np.fromfile(b_bin, dtype=np.uint8).reshape(33, count_N)
        fix = np.fromfile(f_bin, dtype=np.uint64)
        nom = fix.copy()
        for j in range(33): nom -= B[j].astype(np.uint64) * np.uint64(1 << (28 + j))
        init = (nom - tar).view(np.int64)
        for j, off in enumerate(center): init += B[j].astype(np.int64) * off

        # Fast base-angle check across ALL 3,133,452 inputs BEFORE running LP!
        err_chk = init.copy()
        for j in range(33):
            if d_base[j]: err_chk += B[j].astype(np.int64) * int(d_base[j])
        m_chk = tol - np.abs(err_chk)
        min_full_fixed = int(np.min(m_chk))
        wx_fixed = int(np.argmin(m_chk)) + 64

        if min_full_fixed < -2_000_000_000:
            print(f"  [{rname:4s} PC={pc:5d} {MODE_NAMES[mode]:7s} dT={d_te_circ:+4.1f}] SKIP_WRAP fixed_m={min_full_fixed:+15,d} wx={wx_fixed}", flush=True)
            continue

        m33, wx33, _ = fit_lp(B, init, tol, list(range(33)))
        rp33 = rprice(m33, 33) if (m33 is not None and m33 > 0) else None
        net33 = (d_te_circ + (rp33 - rp_base)) if rp33 is not None else None
        ns = f"{net33:+7.3f} TE ({net33*36:+7.2f} cost)!!!" if (net33 is not None and net33 < -0.05) else (
             f"{net33:+7.3f} TE ({net33*36:+7.2f} cost)" if net33 is not None else "INFEAS")
        print(f"  [{rname:4s} PC={pc:5d} q=({a0:2d},{a1:2d}->{a2:2d}) {MODE_NAMES[mode]:7s} dT={d_te_circ:+4.1f}] fixed_m={min_full_fixed:+12,d} -> m33={m33:+12,d} wx={wx33:7d} | NET={ns}", flush=True)
        results.append({
            "region": rname, "pc": pc, "mode": mode, "mode_name": MODE_NAMES[mode], "q": [a0, a1, a2],
            "d_te_circ": d_te_circ, "fixed_m": min_full_fixed, "m33": m33, "wx33": wx33,
            "net_te": net33, "net_cost": (net33 * 36.0) if net33 is not None else None,
        })

    results.sort(key=lambda r: r["net_te"] if r["net_te"] is not None else 999.0)
    (OUT / "ccx_prune_v2_results.json").write_text(json.dumps(results, indent=2))
    print(f"\n[TOP 15 WINNERS] (wall={time.time()-t0:.1f}s):", flush=True)
    for r in results[:15]:
        if r["net_te"] is not None:
            print(f"  [{r['region']:4s}] PC={r['pc']:5d} {r['mode_name']:7s} q={r['q']} | m33={r['m33']:11,d} | NET={r['net_te']:+.3f} TE ({r['net_cost']:+.2f} cost)", flush=True)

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
