#!/usr/bin/env python3
"""Pack and smoke-test Precision-Upgrade Wave 2 (EXACT k=6 bit-aligned 2-CCX + clean R5 + PostPhaser exact 3.13M spec).

Fixes two bugs from Wave 1:
  1. Div2 k=6 alignment: in k=6, shifted remainder is (q25=bit3/sign, q29=bit2, q24=bit1),
     divisor is (1=bit2, q21=bit1, q20=bit0)! So exact carry_1 = MAJ(cin, q21, q24)
     and q25 ^= MAJ(1, q29, carry_1) = q29 | carry_1, q29 ^= 1 ^ carry_1!
  2. R5 clean scratch: at PC 6186, clean ancillas are [23, 30, 34, 35] (NOT q24!). Use q30!
Also dumps the EXACT 3,133,452-input reachable set of 04d_PostPhaser [11670..12089] (7 data wires)!
"""
import base64
import gzip
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_DIR = ROOT / "artifacts/20261203_prec_upgrade"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCRIPT_BODY = r'''#!/usr/bin/env python3
"""Exact 3,133,452-input C99 + HiGHS LP Precision-Upgrade Wave 2 + PostPhaser Reachable Set."""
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
OUT = Path("/content/prec_upgrade_v2_out") if Path("/content").exists() else Path("/tmp/prec_upgrade_v2_smoke")
OUT.mkdir(parents=True, exist_ok=True)

C_SIM = r"""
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

static const int PP_WIRES[7] = {17, 21, 22, 27, 30, 34, 35};

static inline void sim_chunk(
    const Op *ops, int nops, int skip_start, int skip_end,
    uint32_t start_x, int n,
    uint8_t *B_out, uint64_t *fix_out, uint32_t total_N,
    int dump_pp, uint32_t pp_counts[128]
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
        for (int k = 0; k < 22; k++) {
            if ((x >> k) & 1U) q[k][w] |= bit;
        }
    }
    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;

    for (int pc = 0; pc < nops; pc++) {
        if (pc >= skip_start && pc < skip_end) continue;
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
            case 11: {
                const uint64_t *c0 = q[o->a0];
                for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } }
                break;
            }
            case 12: {
                const uint64_t *c0 = q[o->a0], *c1 = q[o->a1];
                for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & c1[w] & mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } }
                break;
            }
            case 13: {
                const uint64_t *c0 = q[o->a0], *c1 = q[o->a1], *c2 = q[o->a2];
                for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & c1[w] & c2[w] & mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } }
                break;
            }
            case 14: {
                for (int w = 0; w < nwords; w++) { uint64_t f = mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += (1ULL<<63); f &= f-1; } }
                break;
            }
            case 15: {
                const uint64_t *c0 = q[o->a0]; uint64_t addv = o->val;
                for (int w = 0; w < nwords; w++) { uint64_t f = c0[w] & mask[w]; while (f) { fix_v[(w<<6)+__builtin_ctzll(f)] += addv; f &= f-1; } }
                break;
            }
            case 16: {
                const uint64_t *c0 = q[o->a0]; uint64_t *dst = rot_b[o->val];
                for (int w = 0; w < nwords; w++) dst[w] = c0[w] & mask[w];
                break;
            }
            default: break;
        }
    }

    if (dump_pp) {
        for (int i = 0; i < n; i++) {
            int w = i >> 6, b = i & 63;
            int st = 0;
            for (int k = 0; k < 7; k++) {
                if ((q[PP_WIRES[k]][w] >> b) & 1ULL) st |= (1 << k);
            }
            pp_counts[st]++;
        }
    }

    if (start_x >= 64U) {
        uint32_t base_i = start_x - 64U;
        memcpy(fix_out + base_i, fix_v, (size_t)n * sizeof(uint64_t));
        for (int r = 0; r < 33; r++) {
            uint8_t *row = B_out + (size_t)r * total_N + base_i;
            for (int i = 0; i < n; i++) row[i] = (uint8_t)((rot_b[r][i >> 6] >> (i & 63)) & 1ULL);
        }
    }
}

int main(int argc, char **argv) {
    /* argv: ops.bin skip_start skip_end total_N out_B.bin out_fix.bin [out_pp.bin] */
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0;
    if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);

    int skip_start = atoi(argv[2]);
    int skip_end = atoi(argv[3]);
    uint32_t total_N = (uint32_t)strtoul(argv[4], NULL, 10);
    int dump_pp = (argc >= 8);
    uint32_t pp_counts[128] = {0};

    uint32_t x_min = 64U;
    uint32_t count_N = (total_N >= x_min) ? (total_N - x_min + 1U) : 0U;
    uint8_t *B = malloc((size_t)33 * count_N);
    uint64_t *fix = malloc((size_t)count_N * sizeof(uint64_t));
    if (!B || !fix) return 3;

    if (dump_pp) {
        /* Also cover x=1..63 for exact PostPhaser reachability! */
        sim_chunk(ops, nops, -1, -1, 1U, 63, B, fix, count_N, 1, pp_counts);
    }

    for (uint32_t start = x_min; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U);
        if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, skip_start, skip_end, start, n, B, fix, count_N, dump_pp, pp_counts);
    }

    FILE *fb = fopen(argv[5], "wb"); fwrite(B, 1, (size_t)33 * count_N, fb); fclose(fb);
    FILE *ff = fopen(argv[6], "wb"); fwrite(fix, sizeof(uint64_t), count_N, ff); fclose(ff);
    if (dump_pp) {
        FILE *fp = fopen(argv[7], "wb"); fwrite(pp_counts, sizeof(uint32_t), 128, fp); fclose(fp);
    }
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
    for line in lines:
        if line.startswith("#"):
            ops.append((0, 0, 0, 0, -1, 0))
            continue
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
    return ops, angles


def find_markers(lines):
    s = [i for i, l in enumerate(lines) if l == "#SKIP_X63_START"][0]
    e = [i for i, l in enumerate(lines) if l == "#SKIP_X63_END"][0]
    return s, e


def splice_lines(lines, idx_start, idx_end, new_block):
    return lines[:idx_start] + new_block + lines[idx_end:]


def maj_block(cin_mode, a, b, tgt):
    """Compute tgt ^= MAJ(cin, a, b) leaving a, b unchanged."""
    if cin_mode == "0":
        return [f"CCX {a} {b} {tgt}"]
    if cin_mode == "1":
        return [f"CX {a} {b}", f"X {a}", f"CCX {a} {b} {tgt}", f"X {a}", f"CX {a} {b}", f"CX {a} {tgt}"]
    if cin_mode.startswith("q"):
        c = cin_mode
        return [f"CX {c} {a}", f"CX {c} {b}", f"CCX {a} {b} {tgt}", f"CX {c} {b}", f"CX {c} {a}", f"CX {c} {tgt}"]
    if cin_mode.startswith("~q"):
        c = cin_mode[1:]
        return [f"X {c}", f"CX {c} {a}", f"CX {c} {b}", f"CCX {a} {b} {tgt}", f"CX {c} {b}", f"CX {c} {a}", f"CX {c} {tgt}", f"X {c}"]
    raise ValueError(cin_mode)


def patch_k6_exact(lines, mode, update_q29="base"):
    """EXACT bit-aligned Div2 k=6 patch:
    Shifted remainder is (q25=bit3/sign, q29=bit2, q24=bit1), divisor=(1=bit2, q21=bit1, q20=bit0).
    In base: c1 := q21 -> q25 ^= MAJ(1, q29, q21) = q29 | q21, q29 ^= 1 ^ q21.
    Exact 2-CCX (+2.0 TE total):
      q22 = MAJ(cin, q21, q24) [1 CCX]
      q25 ^= MAJ(1, q29, q22)  [1 CCX]
      q29 ^= 1 ^ (q22 or q21)
      HMR q22
    Also supports 0-TE c1=q24, c1=q21^q24, and +2.0 TE MUX(q31, q21, q20)!
    """
    idx = None
    for i in range(8800, 9300):
        if lines[i:i+7] == ["CX q31 q29", "X q29", "CX q31 q25", "X q25", "CX q21 q29", "X q21", "CCX q21 q29 q25"]:
            idx = i
            break
    assert idx is not None, "k6 anchor not found"
    assert lines[idx+14] == "CX q31 q25" and lines[idx+15] == "X q25"

    if mode == "0te_c1_q24":
        blk = [
            "CX q31 q24", "X q24",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "CX q24 q29", "X q24", "CCX q24 q29 q25", "X q24", "CX q24 q29", "CX q24 q25",
            "X q29", "CX q24 q29" if update_q29 == "exact" else "CX q21 q29",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "X q24", "CX q31 q24",
        ]
        return splice_lines(lines, idx, idx+16, blk)

    if mode == "0te_c1_q21xq24":
        blk = [
            "CX q31 q24", "X q24",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "CX q21 q22", "CX q24 q22",
            "CX q22 q29", "X q22", "CCX q22 q29 q25", "X q22", "CX q22 q29", "CX q22 q25",
            "X q29", "CX q22 q29" if update_q29 == "exact" else "CX q21 q29",
            "CX q24 q22", "CX q21 q22",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "X q24", "CX q31 q24",
        ]
        return splice_lines(lines, idx, idx+16, blk)

    if mode == "0te_maj0_q21_q29":
        # q25 ^= q21 & q29 (instead of q21 | q29)
        blk = [
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "CCX q21 q29 q25",
            "X q29", "CX q21 q29",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
        ]
        return splice_lines(lines, idx, idx+16, blk)

    if mode == "2ccx_mux_q31_q21_q20":
        # Same trick as Div1_P2 tail! q22 = MUX(q31, q21, q20) = q20 ^ (q31 & (q20^q21))
        blk = [
            "CX q21 q20", "CCX q31 q20 q22", "CX q21 q20", "CX q20 q22",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "CX q22 q29", "X q22", "CCX q22 q29 q25", "X q22", "CX q22 q29", "CX q22 q25",
            "X q29", "CX q22 q29" if update_q29 == "exact" else "CX q21 q29",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "HMR q22 b3999",
        ]
        return splice_lines(lines, idx, idx+16, blk)

    if mode.startswith("2ccx_cin_"):
        cin = mode[len("2ccx_cin_"):]
        blk = [
            "CX q31 q24", "X q24",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
        ] + maj_block(cin, "q21", "q24", "q22") + [
            "CX q22 q29", "X q22", "CCX q22 q29 q25", "X q22", "CX q22 q29", "CX q22 q25",
            "X q29", "CX q22 q29" if update_q29 == "exact" else "CX q21 q29",
            "HMR q22 b3999",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "X q24", "CX q31 q24",
        ]
        return splice_lines(lines, idx, idx+16, blk)

    if mode.startswith("2ccx_noflip24_cin_"):
        # Also test unflipped q24 just in case!
        cin = mode[len("2ccx_noflip24_cin_"):]
        blk = [
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
        ] + maj_block(cin, "q21", "q24", "q22") + [
            "CX q22 q29", "X q22", "CCX q22 q29 q25", "X q22", "CX q22 q29", "CX q22 q25",
            "X q29", "CX q22 q29" if update_q29 == "exact" else "CX q21 q29",
            "HMR q22 b3999",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
        ]
        return splice_lines(lines, idx, idx+16, blk)

    raise ValueError(mode)


def patch_r5_clean(lines, mode):
    """Patch 02c_HO1_Fwd R5 using CLEAN scratch q30 (verified 0 at PC 6186!).
    Base (1123): for q14=1, (q13,q12)=(00,01,10,11) -> (q23,q34) = [1, 1, 2, 3].
    """
    idx = None
    for i in range(6150, 6220):
        if lines[i:i+5] == ["CCX q14 q13 q23", "X q12", "CCX q23 q12 q34", "X q12", "CX q14 q34"]:
            idx = i
            break
    assert idx is not None, "R5 anchor not found"
    if mode == "R5_0123":
        # (00->0, 01->1, 10->2, 11->3): q23=q14&q13, q34=q14&q12 [2 CCX! 0.0 TE!]
        blk = ["CCX q14 q13 q23", "CCX q14 q12 q34"]
    elif mode == "R5_1113":
        # (00->1, 01->1, 10->1, 11->3): q23=q14&q13&q12, q34=q14 [2 CCX! 0.0 TE!]
        blk = ["CCX q14 q13 q30", "CCX q30 q12 q23", "HMR q30 b3998", "CX q14 q34"]
    elif mode == "R5_1122":
        # (00->1, 01->1, 10->2, 11->2): q23=q14&q13, q34=q14^q23 [1 CCX! -2.0 TE!]
        blk = ["CCX q14 q13 q23", "CX q14 q34", "CX q23 q34"]
    elif mode == "R5_2223":
        # (00->2, 01->2, 10->2, 11->3): q23=q14, q34=q14&q13&q12 [2 CCX! 0.0 TE!]
        blk = ["CX q14 q23", "CCX q14 q13 q30", "CCX q30 q12 q34", "HMR q30 b3998"]
    elif mode == "R5_1222":
        # (00->1, 01->2, 10->2, 11->2): q34=q14&~q13&~q12, q23=q14^q34 [2 CCX! 0.0 TE!]
        blk = ["X q13", "X q12", "CCX q14 q13 q30", "CCX q30 q12 q34", "X q12", "X q13", "HMR q30 b3998", "CX q14 q23", "CX q34 q23"]
    elif mode == "R5_1223":
        # (00->1, 01->2, 10->2, 11->3): [3 CCX! +2.0 TE!]
        blk = [
            "X q13", "X q12", "CCX q13 q12 q30", "X q12", "X q13",
            "CCX q14 q30 q23", "CX q14 q23", "HMR q30 b3998",
            "CX q13 q12", "X q12", "CCX q14 q12 q34", "X q12", "CX q13 q12",
        ]
    elif mode == "R5_1233":
        # (00->1, 01->2, 10->3, 11->3): [3 CCX! +2.0 TE!]
        blk = [
            "X q13", "X q12", "CCX q13 q12 q30", "X q12", "X q13",
            "CCX q14 q30 q23", "CX q14 q23", "HMR q30 b3998",
            "X q13", "CCX q14 q13 q30", "X q13", "CCX q30 q12 q34", "CX q14 q34", "HMR q30 b3997",
        ]
    else:
        raise ValueError(mode)
    ls = lines[:]
    ls = ls[:idx+17] + ["HMR q34 b1697"] + ls[idx+22:]
    ls = ls[:idx] + blk + ls[idx+5:]
    return ls


def rprice(m, count):
    if count == 0: return 0.0
    if m <= 0: return None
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


def fit_lp(B, initial, tol, keep, max_rounds=35):
    scale = 2.0 ** 28
    cap = 1 << 45
    k = len(keep)
    total_N = len(tol)
    m0 = tol - np.abs(initial)
    def minima(a, count):
        c = min(count, len(a) - 1)
        return np.argpartition(a, c)[:c + 1]
    wits = [w - 64 for w in (64, 484, 1395, 378578, 1274250, 1422462, 1434149, 1518773, 1572670, 2934197, 3133452) if 64 <= w <= total_N + 63]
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
            return None, -1, None
        upper = min(upper, float(res.x[-1] * scale))
        delta = np.rint(res.x[:k] * scale).astype(np.int64)
        err = initial.copy()
        for j, v in zip(keep, delta):
            if v: err += B[j].astype(np.int64) * v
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
    return int(best), int(best_x) if best_x is not None else -1, best_delta


def eval_variant(sim_bin, name, lines, d_te_circ, total_N, tar, tol, drop_sets, dump_pp=False):
    ops, angles = parse_ops(lines)
    s_skip, e_skip = find_markers(lines)
    center = np.array([signed64((angles[p] + U64 // 2) // U64) + (1 << p) for p in range(28, 61)], dtype=np.int64)
    ops_bin = OUT / "cur_ops.bin"
    b_bin = OUT / "cur_B.bin"
    f_bin = OUT / "cur_fix.bin"
    pp_bin = OUT / "cur_pp.bin"
    with open(ops_bin, "wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for o in ops:
            f.write(struct.pack("<6iQ", o[0], o[1], o[2], o[3], o[4], 0, o[5]))
    cmd = [str(sim_bin), str(ops_bin), str(s_skip), str(e_skip), str(total_N), str(b_bin), str(f_bin)]
    if dump_pp:
        cmd.append(str(pp_bin))
    subprocess.run(cmd, check=True)
    count_N = total_N - 63
    B = np.fromfile(b_bin, dtype=np.uint8).reshape(33, count_N)
    fix = np.fromfile(f_bin, dtype=np.uint64)

    if dump_pp:
        pp_counts = np.fromfile(pp_bin, dtype=np.uint32).tolist()
        reach = [st for st, cnt in enumerate(pp_counts) if cnt > 0]
        with open(OUT / "postphaser_spec.json", "w") as f:
            json.dump({"total_N": total_N, "n_reachable": len(reach), "reachable_states": reach, "counts": pp_counts}, f)
        print(f"[POSTPHASER] Exact reachable states on 1..{total_N}: {len(reach)} / 128 states! Saved postphaser_spec.json", flush=True)

    nom = fix.copy()
    for j in range(33):
        nom -= B[j].astype(np.uint64) * np.uint64(1 << (28 + j))
    initial = (nom - tar).view(np.int64)
    for j, off in enumerate(center):
        initial += B[j].astype(np.int64) * off

    base_rprice = rprice(M0, 33)
    rows = []
    for drops in drop_sets:
        err = initial.copy()
        for p in drops:
            j = p - 28
            err += B[j].astype(np.int64) * ((1 << p) - center[j])
        keep = [j for j in range(33) if 28 + j not in drops]
        m, wx, d_int = fit_lp(B, err, tol, keep, max_rounds=35)
        nrot = len(keep)
        rp = rprice(m, nrot) if (m is not None and m > 0) else None
        net_te = (d_te_circ + (rp - base_rprice)) if rp is not None else None
        rows.append({
            "name": name, "drops": drops, "nrot": nrot, "d_te_circ": d_te_circ,
            "margin": m, "worst_x": wx, "rprice": rp, "net_te": net_te,
            "net_cost": (net_te * 36.0) if net_te is not None else None,
        })
        ns = f"{net_te:+7.3f} TE ({net_te*36:+7.2f} cost)" if net_te is not None else "INFEASIBLE"
        ms = f"{m:13,d}" if m is not None else "         NONE"
        print(f"[{name:28s} d={str(drops):4s}] dT={d_te_circ:+4.1f} margin={ms} wx={str(wx):>7s} | NET={ns}", flush=True)
        if drops == [] and (m is None or m < 40_000_000):
            break
    return rows


def main():
    total_N = int(sys.argv[1]) if (len(sys.argv) > 1 and sys.argv[1].isdigit()) else MAX_X
    raw = gzip.decompress(base64.b64decode(PREFIX_B64))
    assert hashlib.sha256(raw).hexdigest() == PREFIX_SHA
    base_lines = raw.decode().splitlines()
    print(f"[PREC2] Loaded {len(base_lines)} prefix lines, total_N={total_N:,}", flush=True)

    c_src = OUT / "sim.c"
    sim_bin = OUT / "sim"
    c_src.write_text(C_SIM)
    t0 = time.time()
    subprocess.run(["gcc", "-O3", "-march=native", str(c_src), "-o", str(sim_bin)], check=True)
    print(f"[PREC2] Compiled C99 in {time.time()-t0:.2f}s", flush=True)
    tar, tol = compute_tar_tol(total_N)

    candidates = [
        ("base", base_lines, 0.0, [[], [28]], True),
        # Exact bit-aligned k=6 upgrades (+2.0 TE total = +1 CCX fwd + +1 CCX inv)!
        ("k6_2ccx_cin_0_q29base", patch_k6_exact(base_lines, "2ccx_cin_0", "base"), +2.0, [[], [28], [29]], False),
        ("k6_2ccx_cin_0_q29ex",   patch_k6_exact(base_lines, "2ccx_cin_0", "exact"), +2.0, [[], [28], [29]], False),
        ("k6_2ccx_cin_1_q29base", patch_k6_exact(base_lines, "2ccx_cin_1", "base"), +2.0, [[], [28], [29]], False),
        ("k6_2ccx_cin_1_q29ex",   patch_k6_exact(base_lines, "2ccx_cin_1", "exact"), +2.0, [[], [28], [29]], False),
        ("k6_2ccx_cin_q20_q29ex", patch_k6_exact(base_lines, "2ccx_cin_q20", "exact"), +2.0, [[], [28], [29]], False),
        ("k6_2ccx_cin_nq20_q29ex",patch_k6_exact(base_lines, "2ccx_cin_~q20", "exact"), +2.0, [[], [28], [29]], False),
        ("k6_2ccx_cin_q19_q29ex", patch_k6_exact(base_lines, "2ccx_cin_q19", "exact"), +2.0, [[], [28], [29]], False),
        ("k6_2ccx_mux_q31_q21_q20", patch_k6_exact(base_lines, "2ccx_mux_q31_q21_q20", "exact"), +2.0, [[], [28], [29]], False),
        # Also test unflipped q24 just in case!
        ("k6_2ccx_nf24_cin0_ex",  patch_k6_exact(base_lines, "2ccx_noflip24_cin_0", "exact"), +2.0, [[], [28]], False),
        ("k6_2ccx_nf24_cin1_ex",  patch_k6_exact(base_lines, "2ccx_noflip24_cin_1", "exact"), +2.0, [[], [28]], False),
        ("k6_2ccx_nf24_q20_ex",   patch_k6_exact(base_lines, "2ccx_noflip24_cin_q20", "exact"), +2.0, [[], [28]], False),
        # 0-TE exact k=6 variants!
        ("k6_0te_c1_q24_ex",      patch_k6_exact(base_lines, "0te_c1_q24", "exact"), 0.0, [[], [28]], False),
        ("k6_0te_c1_q21xq24_ex",  patch_k6_exact(base_lines, "0te_c1_q21xq24", "exact"), 0.0, [[], [28]], False),
        ("k6_0te_maj0_q21_q29",   patch_k6_exact(base_lines, "0te_maj0_q21_q29", "base"), 0.0, [[], [28]], False),
        # Clean R5 variants (scratch q30 verified clean at PC 6186!)
        ("R5_0123",               patch_r5_clean(base_lines, "R5_0123"), 0.0, [[], [28]], False),
        ("R5_1113",               patch_r5_clean(base_lines, "R5_1113"), 0.0, [[], [28]], False),
        ("R5_1122",               patch_r5_clean(base_lines, "R5_1122"), -2.0, [[], [28]], False),
        ("R5_2223",               patch_r5_clean(base_lines, "R5_2223"), 0.0, [[], [28]], False),
        ("R5_1222",               patch_r5_clean(base_lines, "R5_1222"), 0.0, [[], [28]], False),
        ("R5_1223",               patch_r5_clean(base_lines, "R5_1223"), +2.0, [[], [28]], False),
        ("R5_1233",               patch_r5_clean(base_lines, "R5_1233"), +2.0, [[], [28]], False),
    ]

    all_rows = []
    for name, ls, d_te, dsets, dump_pp in candidates:
        all_rows.extend(eval_variant(sim_bin, name, ls, d_te, total_N, tar, tol, dsets, dump_pp=dump_pp))

    # Automatically test top k6 + top R5 combo if both improved!
    feasible = [r for r in all_rows if r["net_te"] is not None]
    feasible.sort(key=lambda r: r["net_te"])
    print("\n=== TOP 10 BY NET COST (ALL INPUTS) ===", flush=True)
    for r in feasible[:10]:
        print(f"  {r['name']:28s} d={str(r['drops']):4s} m={r['margin']:13,d} dT={r['d_te_circ']:+4.1f} -> NET={r['net_te']:+7.3f} TE ({r['net_cost']:+7.2f} cost)", flush=True)
    with open(OUT / "prec_upgrade_v2_results.json", "w") as f:
        json.dump(all_rows, f, indent=2)
    print(f"[PREC2] Saved {OUT / 'prec_upgrade_v2_results.json'}", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    lines = KMX_PATH.read_text().splitlines()
    # Keep prefix up to PC 11669 (line 11669 = right BEFORE 04d_PostPhaser at L11670!)
    assert lines[11669] == "CX q27 q21", f"Unexpected L11670: {lines[11669]}"
    prefix = lines[:11669]
    s_idx = [i for i, l in enumerate(prefix) if l == "CCX q32 q33 q20"][0]
    e_idx = [i for i, l in enumerate(prefix) if l == "HMR q19 b473"][0] + 1
    assert 9130 <= s_idx <= 9160 and 9480 <= e_idx <= 9520, (s_idx, e_idx)
    marked = prefix[:s_idx] + ["#SKIP_X63_START"] + prefix[s_idx:e_idx] + ["#SKIP_X63_END"] + prefix[e_idx:]
    raw = ("\n".join(marked) + "\n").encode()
    sha = hashlib.sha256(raw).hexdigest()
    b64 = base64.b64encode(gzip.compress(raw, compresslevel=9)).decode("ascii")
    out_py = OUT_DIR / "run_prec_upgrade_v2.py"
    out_py.write_text(SCRIPT_BODY.replace("__PREFIX_B64__", b64).replace("__PREFIX_SHA__", sha))
    print(f"Packed {out_py} ({len(b64)} b64 chars, prefix={len(marked)} lines)")

    # Quick local smoke test on N=500 (< 1.5s!)
    rc = subprocess.run([sys.executable, str(out_py), "500"], check=False)
    print(f"Local smoke rc={rc.returncode}")
    # Clean up /tmp/prec_upgrade_v2_smoke immediately!
    import shutil
    shutil.rmtree("/tmp/prec_upgrade_v2_smoke", ignore_errors=True)
    sys.exit(rc.returncode)


if __name__ == "__main__":
    main()
