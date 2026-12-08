#!/usr/bin/env python3
"""Pack and smoke-test Precision-Upgrade + 32-Rotation Pareto Explorer (for free Colab CPU).

Tests 0-TE rounding/carry-in tweaks and +2..4 TE precision upgrades on:
  - 03_FwdDiv2 row k=6 (PC 9028..9043): 0-TE cin swaps + +2.0 TE exact 2-bit carry (k6_2ccx)
  - 03_FwdDiv2 row k=5 (PC 8993..9000): 0-TE cin swaps
  - 02b_FwdDiv1_P2 tail (PC 5607..5613): 0-TE cin swaps
  - 02c_HO1_Fwd R5 (PC 6187..6209): 0-TE table tweaks (1223, 1233, 2233, 0223)
  - Combos of top upgrades
Evaluated on ALL 3,133,452 inputs with exact C99 bit-packed sim + HiGHS LP at nrot=33 and nrot=32!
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
"""Exact 3,133,452-input C99 + HiGHS LP Precision-Upgrade & 32-Rotation Pareto Explorer."""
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
OUT = Path("/content/prec_upgrade_out") if Path("/content").exists() else Path("/tmp/prec_upgrade_smoke")
OUT.mkdir(parents=True, exist_ok=True)

C_SIM = r"""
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

#define NW 1024
#define CHUNK (NW * 64)

static inline void sim_chunk(
    const Op *ops, int nops, int skip_start, int skip_end,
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

    uint32_t base_i = start_x - 64U;
    memcpy(fix_out + base_i, fix_v, (size_t)n * sizeof(uint64_t));
    for (int r = 0; r < 33; r++) {
        uint8_t *row = B_out + (size_t)r * total_N + base_i;
        for (int i = 0; i < n; i++) row[i] = (uint8_t)((rot_b[r][i >> 6] >> (i & 63)) & 1ULL);
    }
}

int main(int argc, char **argv) {
    /* argv: ops.bin skip_start skip_end total_N out_B.bin out_fix.bin */
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0;
    if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);

    int skip_start = atoi(argv[2]);
    int skip_end = atoi(argv[3]);
    uint32_t total_N = (uint32_t)strtoul(argv[4], NULL, 10);
    uint32_t x_min = 64U;
    uint32_t count_N = (total_N >= x_min) ? (total_N - x_min + 1U) : 0U;
    uint8_t *B = malloc((size_t)33 * count_N);
    uint64_t *fix = malloc((size_t)count_N * sizeof(uint64_t));
    if (!B || !fix) return 3;

    for (uint32_t start = x_min; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U);
        if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, skip_start, skip_end, start, n, B, fix, count_N);
    }

    FILE *fb = fopen(argv[5], "wb"); fwrite(B, 1, (size_t)33 * count_N, fb); fclose(fb);
    FILE *ff = fopen(argv[6], "wb"); fwrite(fix, sizeof(uint64_t), count_N, ff); fclose(ff);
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
    skip_start = -1
    skip_end = -1
    for pc, line in enumerate(lines):
        if line == "CCX q32 q33 q20" and skip_start == -1:
            skip_start = pc
        if line == "HMR q19 b473" and skip_end == -1:
            skip_end = pc + 1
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
    # Find skip_end cleanly: PC after b473 phase fix right before q20_x63 ends (9605 in base)
    # Use marker: line "CX q17 q19" right before 9605? Even cleaner: tag lines with comments!
    return ops, angles, pcs


def find_markers(lines):
    s = [i for i, l in enumerate(lines) if l == "#SKIP_X63_START"][0]
    e = [i for i, l in enumerate(lines) if l == "#SKIP_X63_END"][0]
    return s, e


def splice_lines(lines, idx_start, idx_end, new_block):
    return lines[:idx_start] + new_block + lines[idx_end:]


def maj_block(cin_mode, a, b, tgt, scratch=None):
    """Compute tgt ^= MAJ(cin, a, b) leaving a, b unchanged.
    cin_mode: '0', '1', 'qN', '~qN', 'qA^qB', '~(qA^qB)'
    """
    if cin_mode == "0":
        return [f"CCX {a} {b} {tgt}"]
    if cin_mode == "1":
        return [f"CX {a} {b}", f"X {a}", f"CCX {a} {b} {tgt}", f"X {a}", f"CX {a} {b}", f"CX {a} {tgt}"]
    if cin_mode.startswith("q") and "^" not in cin_mode:
        c = cin_mode
        return [f"CX {c} {a}", f"CX {c} {b}", f"CCX {a} {b} {tgt}", f"CX {c} {b}", f"CX {c} {a}", f"CX {c} {tgt}"]
    if cin_mode.startswith("~q") and "^" not in cin_mode:
        c = cin_mode[1:]
        return [f"X {c}", f"CX {c} {a}", f"CX {c} {b}", f"CCX {a} {b} {tgt}", f"CX {c} {b}", f"CX {c} {a}", f"CX {c} {tgt}", f"X {c}"]
    if cin_mode == "q20^q24":
        # put q20^q24 into scratch (clean q27!)
        s = scratch
        return [f"CX q20 {s}", f"CX q24 {s}", f"CX {s} {a}", f"CX {s} {b}", f"CCX {a} {b} {tgt}", f"CX {s} {b}", f"CX {s} {a}", f"CX {s} {tgt}", f"CX q24 {s}", f"CX q20 {s}"]
    if cin_mode == "~(q20^q24)":
        s = scratch
        return [f"X {s}", f"CX q20 {s}", f"CX q24 {s}", f"CX {s} {a}", f"CX {s} {b}", f"CCX {a} {b} {tgt}", f"CX {s} {b}", f"CX {s} {a}", f"CX {s} {tgt}", f"CX q24 {s}", f"CX q20 {s}", f"X {s}"]
    if cin_mode == "q19^q18":
        s = scratch
        return [f"CX q19 {s}", f"CX q18 {s}", f"CX {s} {a}", f"CX {s} {b}", f"CCX {a} {b} {tgt}", f"CX {s} {b}", f"CX {s} {a}", f"CX {s} {tgt}", f"CX q18 {s}", f"CX q19 {s}"]
    raise ValueError(cin_mode)


def patch_k6(lines, mode):
    # Locate PC 9028..9044 via exact anchor!
    # Anchor: "CX q31 q29", "X q29", "CX q31 q25", "X q25", "CX q21 q29", "X q21", "CCX q21 q29 q25"
    idx = None
    for i in range(8800, 9300):
        if lines[i:i+7] == ["CX q31 q29", "X q29", "CX q31 q25", "X q25", "CX q21 q29", "X q21", "CCX q21 q29 q25"]:
            idx = i
            break
    assert idx is not None, "k6 anchor not found"
    # Replace lines[idx : idx+16] (which ends with CX q31 q25; X q25)
    assert lines[idx+14] == "CX q31 q25" and lines[idx+15] == "X q25"
    # Note: keep q29 update identical to base (X q29; CX q21 q29) so nothing else changes!
    if mode.startswith("0te_"):
        cin = mode[4:]
        # Flip q24 by ~q31 too so q24 is aligned with q29, q25!
        blk = [
            "CX q31 q24", "X q24",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
        ] + maj_block(cin, "q21", "q29", "q25", scratch="q27") + [
            "X q29", "CX q21 q29",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "X q24", "CX q31 q24",
        ]
        return splice_lines(lines, idx, idx+16, blk)
    if mode.startswith("2ccx_"):
        cin = mode[5:]
        # Exact 2-bit non-restoring step for k=6:
        # 1. Flip q24, q29, q25 by ~q31
        # 2. q22 = MAJ(cin, q20, q24)  [1 CCX]
        # 3. q25 ^= MAJ(q22, q21, q29) [1 CCX]
        # 4. HMR q22 b3999 (clean uncompute)
        # 5. Keep q29 update identical, unflip q24, q29, q25 by ~q31
        blk = [
            "CX q31 q24", "X q24",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
        ] + maj_block(cin, "q20", "q24", "q22", scratch="q27") + [
            "CX q22 q21", "CX q22 q29", "CCX q21 q29 q25", "CX q22 q29", "CX q22 q21", "CX q22 q25",
            "HMR q22 b3999",
            "X q29", "CX q21 q29",
            "CX q31 q29", "X q29",
            "CX q31 q25", "X q25",
            "X q24", "CX q31 q24",
        ]
        return splice_lines(lines, idx, idx+16, blk)
    raise ValueError(mode)


def patch_k5_cin(lines, cin):
    # Anchor PC 8993..9000:
    # CX q19 q20; CX q19 q24; CCX q20 q24 q27; CX q19 q24; CX q19 q20; CX q19 q27; CX q20 q24; CX q19 q24
    # Computes q27 = MAJ(q19, q20, q24) AND q24 ^= q20 ^ q19!
    # Note: we must also keep q24 ^= q20 ^ cin (exact sum bit 0 of k=5 -> used by k6_2ccx!)
    idx = None
    for i in range(8800, 9200):
        if lines[i:i+6] == ["CX q19 q20", "CX q19 q24", "CCX q20 q24 q27", "CX q19 q24", "CX q19 q20", "CX q19 q27"]:
            idx = i
            break
    assert idx is not None, "k5 anchor not found"
    assert lines[idx+6] == "CX q20 q24" and lines[idx+7] == "CX q19 q24"
    # Replace cin=q19 with cin (using scratch q22 which is 0 at PC 8993!)
    blk = maj_block(cin, "q20", "q24", "q27", scratch="q22") + ["CX q20 q24"]
    if cin == "1":
        blk.append("X q24")
    elif cin == "0":
        pass
    elif cin.startswith("q") and "^" not in cin:
        blk.append(f"CX {cin} q24")
    elif cin.startswith("~q") and "^" not in cin:
        blk.extend([f"CX {cin[1:]} q24", "X q24"])
    elif cin == "q19^q18":
        blk.extend(["CX q19 q24", "CX q18 q24"])
    return splice_lines(lines, idx, idx+8, blk)


def patch_p2_tail_cin(lines, cin):
    # Anchor PC 5607..5613:
    # CX q22 q27; X q22; CCX q22 q27 q29; X q22; CX q22 q27; CX q22 q29; X q27; CX q22 q27
    # Wait: q27 is HMR'd at 5642, so only q29 ^= MAJ(cin, q22, q27) matters!
    idx = None
    for i in range(5550, 5650):
        if lines[i:i+6] == ["CX q22 q27", "X q22", "CCX q22 q27 q29", "X q22", "CX q22 q27", "CX q22 q29"]:
            idx = i
            break
    assert idx is not None, "p2_tail anchor not found"
    blk = maj_block(cin, "q22", "q27", "q29", scratch="q24")
    return splice_lines(lines, idx, idx+6, blk)


def patch_r5_table(lines, mode):
    # Anchor PC 6187..6208:
    # 6187: CCX q14 q13 q23
    # 6188: X q12; 6189: CCX q23 q12 q34; 6190: X q12; 6191: CX q14 q34
    # Computes (q23, q34) for q14=1, (q13,q12)=(00,01,10,11): base is [1, 1, 2, 3]
    # Note: 6204..6208 uncomputes q34 back to 0 using HMR q34 b1697!
    # In our zero-HMR C99 sim, HMR just zeroes q34 cleanly, so we just replace 6187..6192 (5 lines) and keep 6204..6208 clean!
    idx = None
    for i in range(6150, 6220):
        if lines[i:i+5] == ["CCX q14 q13 q23", "X q12", "CCX q23 q12 q34", "X q12", "CX q14 q34"]:
            idx = i
            break
    assert idx is not None, "R5 anchor not found"
    # Replace lines[idx : idx+5] AND replace lines[idx+17 : idx+22] (uncompute of q34) with HMR q34 b1697 (0-HMR sim ignores CZ)
    # Wait: keep exact reversible circuits for each 2-CCX table:
    # base (1123): q23 = q14&q13, q34 = q14 ^ (q23 & ~q12)
    # 1223: (00->1, 01->2, 10->2, 11->3): q23 = q14 & (q13 | q12), q34 = q14 & ~(q13 ^ q12)  [2 CCX!]
    # 1233: (00->1, 01->2, 10->3, 11->3): q23 = q14 & (q13 | q12), q34 = q14 & (~q12 | q13) = q14 ^ (q14 & ~q13 & q12) [2 CCX!]
    # 2233: (00->2, 01->2, 10->3, 11->3): q23 = q14, q34 = q14 & q13 [1 CCX!! -2.0 TE!]
    # 2223: (00->2, 01->2, 10->2, 11->3): q23 = q14, q34 = q14 & q13 & q12 [2 CCX!]
    # 0223: (00->0, 01->2, 10->2, 11->3): q23 = q14 & (q13|q12), q34 = q14 & q13 & q12 [3 CCX -> +2.0 TE]
    if mode == "R5_1223":
        # q23 = q14 & (q13 | q12) = q14 ^ (q14 & ~q13 & ~q12)? Wait: needs 2 CCX for q14&~q13&~q12!
        # Wait: can we compute (q23, q34) = [1, 2, 2, 3] in 2 CCX?
        # Look: q14*(1 + q13 + q12): bit1 = q14&(q13|q12), bit0 = q14^(q14&(q13^q12))!
        # Compute t = q14 & (q13^q12) [1 CCX], q34 = q14 ^ t, q23 = t ^ (q14 & q13 & q12)? No, q13|q12 = (q13^q12) ^ (q13&q12)!
        # Compute u = q13 & q12 [1 CCX]? That's 2 CCX if q23 = q14 & (q13|q12) via q23 = (q14&q13) | (q14&q12) = 3 CCX!
        # Wait: exact 3-CCX (+2.0 TE): t1 = q14 & q13, t2 = q14 & q12 -> q23 = t1 | t2 (3rd CCX!), q34 = q14 ^ t1 ^ t2!
        # Even simpler: q34 = q14 & ~(q13^q12) [1 CCX], q23 = q14 & (q13|q12) [2 CCX: a = ~q13&~q12, q23 = q14 ^ q14&a] = 3 CCX!
        blk = [
            "X q13", "X q12", "CCX q13 q12 q24", "X q12", "X q13",
            "CCX q14 q24 q23", "CX q14 q23",
            "HMR q24 b3998",
            "CX q13 q12", "X q12", "CCX q14 q12 q34", "X q12", "CX q13 q12",
        ]
    elif mode == "R5_1233":
        # (00->1, 01->2, 10->3, 11->3):
        # q23 = q14 & (q13|q12) [2 CCX], q34 = q14 ^ (q14 & ~q13 & q12) [2 CCX]? Wait: 3 CCX!
        blk = [
            "X q13", "X q12", "CCX q13 q12 q24", "X q12", "X q13",
            "CCX q14 q24 q23", "CX q14 q23",
            "HMR q24 b3998",
            "X q13", "CCX q14 q13 q24", "X q13",
            "CCX q24 q12 q34", "CX q14 q34",
            "HMR q24 b3997",
        ]
    elif mode == "R5_2233":
        # (00->2, 01->2, 10->3, 11->3): q23 = q14, q34 = q14 & q13 [1 CCX! -2.0 TE!]
        blk = [
            "CX q14 q23",
            "CCX q14 q13 q34",
        ]
    elif mode == "R5_2223":
        # (00->2, 01->2, 10->2, 11->3): q23 = q14, q34 = q14 & q13 & q12 [2 CCX! 0.0 TE!]
        blk = [
            "CX q14 q23",
            "CCX q14 q13 q24", "CCX q24 q12 q34", "HMR q24 b3998",
        ]
    elif mode == "R5_1222":
        # (00->1, 01->2, 10->2, 11->2): q34 = q14 & ~q13 & ~q12, q23 = q14 ^ q34 [2 CCX! 0.0 TE!]
        blk = [
            "X q13", "X q12", "CCX q14 q13 q24", "CCX q24 q12 q34", "X q12", "X q13",
            "HMR q24 b3998",
            "CX q14 q23", "CX q34 q23",
        ]
    else:
        raise ValueError(mode)
    # Replace init block [idx : idx+5] and clean up HMR q34 uncompute [idx+17 : idx+22] (after offset)
    # Wait: in base, lines[idx+17:idx+22] is: CX q14 q34; X q12; HMR q34 b1697; CZ q23 q12 if b1697; X q12
    # And lines[idx+90:idx+92] is: HMR q23 b1698; CZ q14 q13 if b1698!
    # For zero-HMR sim, just replace lines[idx+17:idx+22] with ["HMR q34 b1697"] and leave 6277 HMR q23 b1698!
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
            return dict(margin=best, worst_x=best_x if best_x is not None else -1, delta=None, lp_status=res.message)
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
    return dict(margin=int(best), worst_x=int(best_x) if best_x is not None else -1,
                delta=[int(v) for v in best_delta] if best_delta is not None else None,
                upper=float(upper), rounds=step)


def main():
    t0 = time.time()
    total_N = int(sys.argv[1]) if len(sys.argv) > 1 else MAX_X
    raw = gzip.decompress(base64.b64decode(PREFIX_B64))
    assert hashlib.sha256(raw).hexdigest() == PREFIX_SHA
    raw_lines = raw.decode("ascii").splitlines()
    # Insert exact skip markers for [9139..9605)
    base_lines = raw_lines[:9139] + ["#SKIP_X63_START"] + raw_lines[9139:9605] + ["#SKIP_X63_END"] + raw_lines[9605:]
    print(f"[PREC] Loaded {len(raw_lines)} prefix lines, total_N={total_N:,}", flush=True)

    c_src = OUT / "sim_prefix.c"
    exe = OUT / "sim_prefix"
    c_src.write_text(C_SIM)
    cc = ["gcc", "-O3", str(c_src), "-o", str(exe)]
    if sys.platform != "darwin":
        cc = ["gcc", "-O3", "-march=native", str(c_src), "-o", str(exe)]
    subprocess.run(cc, check=True)
    print(f"[PREC] Compiled C99 in {time.time()-t0:.2f}s", flush=True)

    tar, tol = compute_tar_tol(total_N)
    _, base_angles, _ = parse_ops(base_lines)
    center = np.array([signed64((base_angles[p] + U64 // 2) // U64) + (1 << p) for p in range(28, 61)], dtype=np.int64)
    base_rot_te = rprice(M0, 33)

    cands = [
        ("base", 0.0, base_lines),
        # 0-TE k6 cin tweaks
        ("k6_0te_q24", 0.0, patch_k6(base_lines, "0te_q24")),
        ("k6_0te_nq24", 0.0, patch_k6(base_lines, "0te_~q24")),
        ("k6_0te_q20", 0.0, patch_k6(base_lines, "0te_q20")),
        ("k6_0te_nq20", 0.0, patch_k6(base_lines, "0te_~q20")),
        ("k6_0te_q20xq24", 0.0, patch_k6(base_lines, "0te_q20^q24")),
        ("k6_0te_nq20xq24", 0.0, patch_k6(base_lines, "0te_~(q20^q24)")),
        # +2.0 TE k6 exact 2-bit carry!
        ("k6_2ccx_cin0", 2.0, patch_k6(base_lines, "2ccx_0")),
        ("k6_2ccx_cin1", 2.0, patch_k6(base_lines, "2ccx_1")),
        ("k6_2ccx_cinq19", 2.0, patch_k6(base_lines, "2ccx_q19")),
        ("k6_2ccx_cinnq19", 2.0, patch_k6(base_lines, "2ccx_~q19")),
        # 0-TE k5 cin tweaks
        ("k5_0te_cin0", 0.0, patch_k5_cin(base_lines, "0")),
        ("k5_0te_cin1", 0.0, patch_k5_cin(base_lines, "1")),
        ("k5_0te_cinnq19", 0.0, patch_k5_cin(base_lines, "~q19")),
        ("k5_0te_cinq18", 0.0, patch_k5_cin(base_lines, "q18")),
        ("k5_0te_cinq19xq18", 0.0, patch_k5_cin(base_lines, "q19^q18")),
        # 0-TE Div1_P2 tail cin tweaks
        ("p2tail_0te_cin0", 0.0, patch_p2_tail_cin(base_lines, "0")),
        ("p2tail_0te_cinq19", 0.0, patch_p2_tail_cin(base_lines, "q19")),
        ("p2tail_0te_cinnq19", 0.0, patch_p2_tail_cin(base_lines, "~q19")),
        ("p2tail_0te_cinq20", 0.0, patch_p2_tail_cin(base_lines, "q20")),
        ("p2tail_0te_cinnq20", 0.0, patch_p2_tail_cin(base_lines, "~q20")),
        # HO1 R5 variants
        ("R5_2233", -2.0, patch_r5_table(base_lines, "R5_2233")),
        ("R5_2223", 0.0, patch_r5_table(base_lines, "R5_2223")),
        ("R5_1222", 0.0, patch_r5_table(base_lines, "R5_1222")),
        ("R5_1223", 2.0, patch_r5_table(base_lines, "R5_1223")),
        ("R5_1233", 2.0, patch_r5_table(base_lines, "R5_1233")),
        # Promising combos!
        ("combo_k6cin1_k5cin1", 2.0, patch_k6(patch_k5_cin(base_lines, "1"), "2ccx_1")),
        ("combo_k6cin1_k5cin0", 2.0, patch_k6(patch_k5_cin(base_lines, "0"), "2ccx_1")),
        ("combo_k6cin1_R5_1223", 4.0, patch_k6(patch_r5_table(base_lines, "R5_1223"), "2ccx_1")),
        ("combo_k6cin1_R5_1222", 2.0, patch_k6(patch_r5_table(base_lines, "R5_1222"), "2ccx_1")),
        ("combo_k6cin1_p2q19", 2.0, patch_k6(patch_p2_tail_cin(base_lines, "q19"), "2ccx_1")),
        ("combo_k6cin1_p20", 2.0, patch_k6(patch_p2_tail_cin(base_lines, "0"), "2ccx_1")),
    ]

    results = []
    ops_bin = OUT / "ops.bin"
    b_bin = OUT / "B.bin"
    f_bin = OUT / "fix.bin"

    for name, dtoff, clines in cands:
        tc = time.time()
        sk_s, sk_e = find_markers(clines)
        ops, angles, pcs = parse_ops(clines)
        with ops_bin.open("wb") as f:
            f.write(struct.pack("<i", len(ops)))
            for o in ops:
                f.write(struct.pack("<5i4xQ", *o))
        subprocess.run([str(exe), str(ops_bin), str(sk_s), str(sk_e), str(total_N), str(b_bin), str(f_bin)], check=True)
        count_N = total_N - 63
        B = np.fromfile(b_bin, dtype=np.uint8).reshape(33, count_N)
        fix = np.fromfile(f_bin, dtype=np.uint64)

        nom = fix.copy()
        for j in range(33):
            nom -= B[j].astype(np.uint64) * np.uint64(1 << (28 + j))
        initial = (nom - tar).view(np.int64)
        for j, off in enumerate(center):
            initial += B[j].astype(np.int64) * off

        # Test nrot=33, nrot=32 (drop 28), nrot=32 (drop 29), and nrot=32 (drop 32, saves 1 CCX!)
        drop_list = [([], 0.0), ([28], 0.0), ([29], 0.0), ([32], -1.0)]
        for drop, drop_ccx_bonus in drop_list:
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
            eff_dtoff = dtoff + drop_ccx_bonus
            net_te = (eff_dtoff + r_dte) if r_dte is not None else None
            net_cost = (36.0 * net_te) if net_te is not None else None
            rec = {
                "name": name, "drops": drop, "nrot": nrot, "dToff": eff_dtoff,
                "margin": m, "worst_x": res["worst_x"],
                "rot_te": rot_te, "r_dTE": r_dte, "net_TE": net_te, "net_cost": net_cost,
                "elapsed_s": round(time.time() - tc, 2),
            }
            results.append(rec)
            if drop == [] or m > -5_000_000 or name == "base":
                s_net = f"{net_te:+7.3f} TE ({net_cost:+7.2f} cost)" if net_te is not None else "INFEASIBLE"
                print(f"[{name:21s} d={str(drop):4s}] dT={eff_dtoff:+4.1f} margin={m:+13,d} wx={res['worst_x']:7d} | NET={s_net}", flush=True)

    results.sort(key=lambda r: r["net_TE"] if r["net_TE"] is not None else 1e9)
    out_json = OUT / "prec_upgrade_results.json"
    out_json.write_text(json.dumps({
        "total_N": total_N,
        "elapsed_s": round(time.time() - t0, 2),
        "base_rot_te": base_rot_te,
        "top20": results[:20],
        "results": results,
    }, indent=2))
    print(f"\n=== TOP 10 RESULTS (total {time.time()-t0:.1f}s) ===", flush=True)
    for r in results[:10]:
        s_net = f"{r['net_TE']:+7.3f} TE ({r['net_cost']:+7.2f} cost)" if r["net_TE"] is not None else "INFEASIBLE"
        print(f"  {r['name']:22s} d={str(r['drops']):4s} dT={r['dToff']:+4.1f} margin={r['margin']:+13,d} | {s_net}", flush=True)


if __name__ == "__main__":
    main()
'''

prefix_raw = ("\n".join(KMX_PATH.read_text().splitlines()[:11640]) + "\n").encode("ascii")
prefix_sha = hashlib.sha256(prefix_raw).hexdigest()
prefix_b64 = base64.b64encode(gzip.compress(prefix_raw, 9)).decode("ascii")
out_script = OUT_DIR / "run_prec_upgrade.py"
out_script.write_text(SCRIPT_BODY.replace("__PREFIX_B64__", prefix_b64).replace("__PREFIX_SHA__", prefix_sha))
print(f"Packed {out_script} ({out_script.stat().st_size:,} bytes)")

# Local 0.5s smoke test on x=64..512 only!
r = subprocess.run([sys.executable, str(out_script), "512"], capture_output=True, text=True, timeout=30)
print("smoke rc =", r.returncode)
for ln in r.stdout.splitlines()[:25]:
    print(" ", ln)
if r.returncode != 0:
    print("STDERR:", r.stderr[-1500:])
    sys.exit(r.returncode)
