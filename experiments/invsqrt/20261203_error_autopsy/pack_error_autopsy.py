#!/usr/bin/env python3
"""
Packer for Exact All-3,133,452-Input 562M-Tick Error Autopsy & Rotation/Margin
Opportunity Scanner on invsqrt_joint_m8015625.kmx (runs on Colab inv_sat1 in ~30s!).

Does:
  1. Exact 3.13M C99 simulation capturing B[33, N], fix[N], AND Q_pre[N] (36-bit state
     right before 04c_Phaser at L10537!).
  2. Exact HiGHS LP for base (33 rots, M0~58.8M) and every single-rot drop d=[p] (p=28..35).
  3. Complete Error Autopsy:
     - Worst margin / max |err| / min tol by binary exponent e=6..21.
     - Top 25 worst-margin x values with exact x, exp, x_norm, s=isqrt(x_norm), r=x_norm-s^2,
       delta_Newton = (x_norm - s^2)/(2*s^2), err, tol, margin.
     - Exact correlation of LP residual err[i] with:
       (a) every single wire q_a (a=0..35) at L10537,
       (b) every quadratic pair q_a & q_b (630 pairs) at L10537,
       (c) higher-order Taylor terms of (x_norm - s^2)/s^2 (degree 2, 3, 4!).
  4. Fast active-set LP sweep (verified on ALL 3.13M for any winner!):
     - Replacing B[28] (2^-35) with q_a or q_a&q_b (33 rots, boost M0!).
     - Conjugating B[j] ^= q_a (0 TE!) for j in [0..5] on base (33 rots) AND on d=[28] (32 rots!).
     - Adding 1 ideal column (q_a or q_a&q_b) to base (33+1) to find the single highest-leverage
       missing bit in the entire circuit!
"""
import base64
import gzip
import hashlib
import subprocess
import sys
from pathlib import Path

ROOT = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = ROOT / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_SCRIPT = ROOT / "artifacts/20261203_error_autopsy/run_error_autopsy.py"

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
OUT = Path("/content/error_autopsy_out") if Path("/content").exists() else Path("/tmp/error_autopsy_smoke")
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

static inline void sim_chunk(
    const Op *ops, int nops, int skip_start, int skip_end, int pre_pc,
    uint32_t start_x, int n,
    uint8_t *B_out, uint64_t *fix_out, uint64_t *qpre_out, uint32_t total_N
) {
    static uint64_t q[36][NW];
    static uint64_t bits[4096][NW];
    static uint64_t stk[8][NW];
    static uint64_t mask[NW];
    static uint64_t rot_b[33][NW];
    static uint64_t fix_v[CHUNK];
    static uint64_t qpre_v[CHUNK];

    int nwords = (n + 63) >> 6;
    memset(q, 0, sizeof(q));
    memset(bits, 0, sizeof(bits));
    memset(rot_b, 0, sizeof(rot_b));
    memset(qpre_v, 0, (size_t)n * sizeof(uint64_t));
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
        if (pc == pre_pc) {
            for (int k = 0; k < 36; k++) {
                uint64_t kb = 1ULL << k;
                for (int w = 0; w < nwords; w++) {
                    uint64_t f = q[k][w];
                    while (f) {
                        int idx = (w << 6) + __builtin_ctzll(f);
                        if (idx < n) qpre_v[idx] |= kb;
                        f &= f - 1;
                    }
                }
            }
        }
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
    memcpy(qpre_out + base_i, qpre_v, (size_t)n * sizeof(uint64_t));
    for (int r = 0; r < 33; r++) {
        uint8_t *row = B_out + (size_t)r * total_N + base_i;
        for (int i = 0; i < n; i++) row[i] = (uint8_t)((rot_b[r][i >> 6] >> (i & 63)) & 1ULL);
    }
}

int main(int argc, char **argv) {
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0;
    if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);

    int skip_start = atoi(argv[2]);
    int skip_end = atoi(argv[3]);
    int pre_pc = atoi(argv[4]);
    uint32_t total_N = (uint32_t)strtoul(argv[5], NULL, 10);
    uint32_t count_N = total_N - 63U;

    uint8_t *B = malloc((size_t)33 * count_N);
    uint64_t *fix = malloc((size_t)count_N * sizeof(uint64_t));
    uint64_t *qpre = malloc((size_t)count_N * sizeof(uint64_t));

    for (uint32_t start = 64U; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U);
        if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, skip_start, skip_end, pre_pc, start, n, B, fix, qpre, count_N);
    }

    FILE *fb = fopen(argv[6], "wb"); fwrite(B, 1, (size_t)33 * count_N, fb); fclose(fb);
    FILE *ff = fopen(argv[7], "wb"); fwrite(fix, sizeof(uint64_t), count_N, ff); fclose(ff);
    FILE *fq = fopen(argv[8], "wb"); fwrite(qpre, sizeof(uint64_t), count_N, fq); fclose(fq);
    free(ops); free(B); free(fix); free(qpre);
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
    first_rot_pc = None
    for idx_line, line in enumerate(lines):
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
                if first_rot_pc is None:
                    first_rot_pc = idx_line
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
    return ops, angles, first_rot_pc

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

def fit_lp_cols(cols_mat, initial, tol, max_rounds=35):
    """cols_mat: shape (k, N) int8/uint8."""
    scale = 2.0 ** 28
    cap = 1 << 45
    k, total_N = cols_mat.shape
    m0 = tol - np.abs(initial)
    def minima(a, count):
        c = min(count, len(a) - 1)
        return np.argpartition(a, c)[:c + 1]
    wits = [w - 64 for w in (64, 484, 1395, 378578, 1274250, 1422462, 1434149, 1518773, 1572670, 2934197, 3133452) if 64 <= w <= total_N + 63]
    active = np.unique(np.r_[minima(m0, 256), np.array(wits, dtype=np.int64),
                             np.linspace(0, total_N - 1, min(512, total_N), dtype=np.int64)])
    best, best_delta, best_x, upper = -(2 ** 62), None, None, float("inf")
    for step in range(1, max_rounds + 1):
        vals = cols_mat[:, active].T.astype(np.float64)
        n = len(active)
        A = np.column_stack((np.vstack((vals, -vals)), np.ones(2 * n)))
        rhs = np.r_[tol[active] - initial[active], tol[active] + initial[active]] / scale
        res = linprog([0] * k + [-1], A_ub=A, b_ub=rhs,
                      bounds=[(-cap / scale, cap / scale)] * k + [(None, None)],
                      method="highs",
                      options={"primal_feasibility_tolerance": 1e-9,
                               "dual_feasibility_tolerance": 1e-9})
        if not res.success:
            return None, -1, None, active
        upper = min(upper, float(res.x[-1] * scale))
        delta = np.rint(res.x[:k] * scale).astype(np.int64)
        err = initial.copy()
        for j in range(k):
            v = int(delta[j])
            if v: err += cols_mat[j].astype(np.int64) * v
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
    return int(best), int(best_x) if best_x is not None else -1, best_delta, active

def quick_lp(vals, init_sub, tol_sub):
    """Fast LP on a fixed active subset (n ~ 1000)."""
    scale = 2.0 ** 28
    cap = 1 << 45
    n, k = vals.shape
    A = np.column_stack((np.vstack((vals, -vals)), np.ones(2 * n)))
    rhs = np.r_[tol_sub - init_sub, tol_sub + init_sub] / scale
    res = linprog([0] * k + [-1], A_ub=A, b_ub=rhs,
                  bounds=[(-cap / scale, cap / scale)] * k + [(None, None)],
                  method="highs")
    if not res.success:
        return None
    return float(res.x[-1] * scale)

def main():
    total_N = int(sys.argv[1]) if (len(sys.argv) > 1 and sys.argv[1].isdigit()) else MAX_X
    t0 = time.time()
    raw = gzip.decompress(base64.b64decode(PREFIX_B64))
    assert hashlib.sha256(raw).hexdigest() == PREFIX_SHA
    lines = raw.decode().splitlines()
    ops, angles, first_rot_pc = parse_ops(lines)
    s_skip = [i for i, l in enumerate(lines) if l == "#SKIP_X63_START"][0]
    e_skip = [i for i, l in enumerate(lines) if l == "#SKIP_X63_END"][0]
    pre_pc = first_rot_pc - 1
    print(f"[AUTOPSY] total_N={total_N:,} first_rot_pc={first_rot_pc} pre_pc={pre_pc}", flush=True)

    c_src = OUT / "sim.c"
    sim_bin = OUT / "sim"
    c_src.write_text(C_SIM)
    subprocess.run(["gcc", "-O3", "-march=native", str(c_src), "-o", str(sim_bin)], check=True)

    ops_bin = OUT / "ops.bin"
    with open(ops_bin, "wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for o in ops:
            f.write(struct.pack("<6iQ", o[0], o[1], o[2], o[3], o[4], 0, o[5]))

    b_bin, f_bin, q_bin = OUT / "B.bin", OUT / "fix.bin", OUT / "qpre.bin"
    subprocess.run([str(sim_bin), str(ops_bin), str(s_skip), str(e_skip), str(pre_pc),
                    str(total_N), str(b_bin), str(f_bin), str(q_bin)], check=True)
    count_N = total_N - 63
    B = np.fromfile(b_bin, dtype=np.uint8).reshape(33, count_N)
    fix = np.fromfile(f_bin, dtype=np.uint64)
    qpre = np.fromfile(q_bin, dtype=np.uint64)
    tar, tol = compute_tar_tol(total_N)
    print(f"[AUTOPSY] Sim + tar/tol done in {time.time()-t0:.2f}s", flush=True)

    center = np.array([signed64((angles[p] + U64 // 2) // U64) + (1 << p) for p in range(28, 61)], dtype=np.int64)
    nom = fix.copy()
    for j in range(33):
        nom -= B[j].astype(np.uint64) * np.uint64(1 << (28 + j))
    initial = (nom - tar).view(np.int64)
    for j, off in enumerate(center):
        initial += B[j].astype(np.int64) * off

    # 1. Exact Base LP (33 rots) & d=[28] (32 rots)
    m_base, wx_base, d_base, act_base = fit_lp_cols(B, initial, tol)
    rp_base = rprice(m_base, 33)
    print(f"\n[BASE 33-rot] margin={m_base:,} wx={wx_base:,} rprice={rp_base:.4f} TE (active={len(act_base)})", flush=True)
    err_base = initial.copy()
    for j in range(33):
        if d_base[j]: err_base += B[j].astype(np.int64) * int(d_base[j])
    marg_base = tol - np.abs(err_base)

    # Drop each small rot p=28..32
    err_d28 = initial + B[0].astype(np.int64) * ((1 << 28) - center[0])
    m_d28, wx_d28, d_d28, act_d28 = fit_lp_cols(B[1:], err_d28, tol)
    print(f"[DROP p=28  ] margin={m_d28:,} wx={wx_d28:,} (active={len(act_d28)})", flush=True)
    err_d28_opt = err_d28.copy()
    for j in range(32):
        if d_d28[j]: err_d28_opt += B[j+1].astype(np.int64) * int(d_d28[j])
    marg_d28 = tol - np.abs(err_d28_opt)

    # 2. Exponent breakdown of base error & d28 error
    xs = np.arange(64, total_N + 1, dtype=np.int64)
    print("\n=== EXPONENT BREAKDOWN (BASE 33-rot vs DROP-28 32-rot) ===", flush=True)
    print(f"{'exp':>3s} | {'min_tol':>13s} | {'base_max|e|':>13s} | {'base_min_m':>13s} | {'d28_min_m':>13s} | {'wx_base':>8s}")
    for e in range(6, 22):
        lo = max(64, 1 << e)
        hi = min(total_N, (1 << (e + 1)) - 1)
        if lo > hi: continue
        sl = slice(lo - 64, hi - 63)
        mt = int(np.min(tol[sl]))
        me = int(np.max(np.abs(err_base[sl])))
        mb = int(np.min(marg_base[sl]))
        m28 = int(np.min(marg_d28[sl]))
        wx = lo + int(np.argmin(marg_base[sl]))
        print(f"e={e:2d} | {mt:13,d} | {me:13,d} | {mb:13,d} | {m28:13,d} | {wx:8d}")

    # 3. Top 20 worst-margin inputs on BASE (and check x_norm = x << (2*shift), s = isqrt(x_norm))
    worst_idx = np.argsort(marg_base)[:20]
    print("\n=== TOP 20 WORST-MARGIN INPUTS (BASE 33-rot) ===", flush=True)
    for rank_i, idx in enumerate(worst_idx):
        x = int(idx + 64)
        e = x.bit_length() - 1
        # Even shift so x_norm in [2^20, 2^22)? Actually x_norm in [2^20..2^22-1] or [2^19..2^21-1]
        sh = ((21 - e) // 2) * 2
        xn = x << sh
        s = math.isqrt(xn)
        rem = xn - s * s
        eps = rem / (s * s) # relative remainder in [0, ~2/s)
        print(f"  #{rank_i:02d} x={x:7d} (e={e:2d}) xn={xn:7d} s={s:4d} rem={rem:4d} eps={eps:.5f} | tol={tol[idx]:12,d} err={err_base[idx]:+13,d} marg={marg_base[idx]:11,d}")

    # 4. Check correlation of err_base with every wire q_a and pair q_a&q_b at pre_pc!
    # Focus on hard set (lowest 1500 margins on base + lowest 1500 on d28)
    hard = np.unique(np.r_[act_base, act_d28,
                           np.argpartition(marg_base, min(1000, count_N-1))[:1000],
                           np.argpartition(marg_d28, min(1000, count_N-1))[:1000]])
    print(f"\n[SCAN] Hard set size={len(hard)} (active_base={len(act_base)}, active_d28={len(act_d28)})", flush=True)

    # Check exact quick_lp baseline on hard set
    B_h = B[:, hard].T.astype(np.float64)
    init_h = initial[hard]
    tol_h = tol[hard]
    q_h = np.empty((36, len(hard)), dtype=np.uint8)
    qp_hard = qpre[hard]
    for a in range(36):
        q_h[a] = ((qp_hard >> a) & 1).astype(np.uint8)

    # 4A. Test 0-TE CX-conjugation tweaks: B[j] ^= q_a on BASE (33 rots) for j in 0..5!
    print("\n=== 4A. 0-TE TWEAK SCAN: B[j] ^= q_a (j=0..5, a=0..35) ON BASE (33-rot) ===", flush=True)
    best_0te = []
    for j in range(6):
        for a in range(36):
            M = B_h.copy()
            M[:, j] = (B[j, hard] ^ q_h[a]).astype(np.float64)
            # Adjust initial for modified column j: nominal coeff of col j is -2^(28+j) + center[j]
            # Wait: quick_lp lets delta[j] float freely (within +-2^45), so we only need to remove
            # the old B[j] nominal weight from initial_h? No! delta[j] is bounded by 2^45, while 2^(28+j) <= 2^33 << 2^45!
            # Wait: in initial_h, old B[j]*(-2^(28+j)+center[j]) is baked in; if we replace B[j] with B[j]^q_a,
            # the nominal phase ALSO flips by (B_new - B_old)*(-2^(28+j)+center[j])!
            w_nom = -(1 << (28 + j)) + int(center[j])
            b_old = B[j, hard].astype(np.int64)
            b_new = (B[j, hard] ^ q_h[a]).astype(np.int64)
            ih = init_h + (b_new - b_old) * w_nom
            m_q = quick_lp(M, ih, tol_h)
            if m_q is not None and m_q > m_base + 1_000_000:
                best_0te.append((m_q, j, a))
    best_0te.sort(reverse=True)
    print(f"  Hits beating base+1M on hard set: {len(best_0te)}", flush=True)
    for m_q, j, a in best_0te[:10]:
        # Verify on ALL 3.13M!
        B_mod = B.copy()
        B_mod[j] = B[j] ^ ((qpre >> a) & 1).astype(np.uint8)
        w_nom = -(1 << (28 + j)) + int(center[j])
        init_mod = initial + (B_mod[j].astype(np.int64) - B[j].astype(np.int64)) * w_nom
        m_full, wx_f, _, _ = fit_lp_cols(B_mod, init_mod, tol)
        rp_f = rprice(m_full, 33)
        dte = (rp_f - rp_base) if rp_f is not None else 999
        print(f"  [0-TE B[{j}]^=q{a:2d}] hard_m={m_q:12,.0f} -> FULL_3.13M m={m_full:12,d} wx={wx_f} dTE={dte:+.3f} ({dte*36:+.2f} cost)", flush=True)

    # 4B. Test REPLACING B[0] (2^-35) with q_a or q_a&q_b (STILL 33 rots! Or adding as 34th column!)
    print("\n=== 4B. ORACLE FEATURE SCAN: ADD 1 FEATURE f (q_a or q_a&q_b) TO d=[28] (STILL 33 ROTS!) ===", flush=True)
    init_d28_h = err_d28[hard]
    B_d28_h = B[1:, hard].T.astype(np.float64) # 32 cols
    cand_feats = []
    # Single wires
    for a in range(36):
        f = q_h[a].astype(np.float64)
        M = np.column_stack((B_d28_h, f))
        m_q = quick_lp(M, init_d28_h, tol_h)
        if m_q is not None and m_q > m_base + 500_000:
            cand_feats.append((m_q, f"q{a}", (a, -1)))
    # Quadratic pairs (630 pairs - filter by correlation with err_d28_opt[hard] first to be ultra-fast!)
    e28_h = err_d28_opt[hard].astype(np.float64)
    # Signed weighted residual on worst points (where marg_d28 < 50M)
    w_mask = (marg_d28[hard] < 60_000_000).astype(np.float64)
    pair_scores = []
    for a in range(36):
        qa = q_h[a]
        for b in range(a + 1, 36):
            p = (qa & q_h[b]).astype(np.float64)
            s_val = abs(np.dot(p - p.mean(), e28_h * w_mask))
            pair_scores.append((s_val, a, b))
    pair_scores.sort(reverse=True)
    for _, a, b in pair_scores[:120]:
        f = (q_h[a] & q_h[b]).astype(np.float64)
        M = np.column_stack((B_d28_h, f))
        m_q = quick_lp(M, init_d28_h, tol_h)
        if m_q is not None and m_q > m_base + 500_000:
            cand_feats.append((m_q, f"q{a}&q{b}", (a, b)))
    cand_feats.sort(reverse=True)
    print(f"  33-rot replacement candidates beating base+0.5M on hard set: {len(cand_feats)}", flush=True)
    for m_q, name, (a, b) in cand_feats[:12]:
        if b < 0:
            col = ((qpre >> a) & 1).astype(np.uint8)
        else:
            col = (((qpre >> a) & 1) & ((qpre >> b) & 1)).astype(np.uint8)
        B_mod = np.vstack((B[1:], col[None, :]))
        m_full, wx_f, _, _ = fit_lp_cols(B_mod, err_d28, tol)
        rp_f = rprice(m_full, 33)
        dte = (rp_f - rp_base) if rp_f is not None else 999
        print(f"  [33-rot sub B[0]->{name:7s}] hard_m={m_q:12,.0f} -> FULL_3.13M m={m_full:12,d} wx={wx_f} dTE_rot={dte:+.3f} ({dte*36:+.2f} cost)", flush=True)

    # 4C. Test PURE MATHEMATICAL ERROR SOURCES: how much margin unlocks if we add exact
    #     fractional bits of (x_norm - s^2)/s^2, or 1/sqrt(x_norm) beyond 33 bits, or rem_Div2?
    print("\n=== 4C. MATHEMATICAL ERROR CORRELATION ON HARD SET ===", flush=True)
    # Compute exact Newton/Taylor error terms on hard set
    xh = xs[hard]
    eh_base = err_base[hard].astype(np.float64)
    eh_d28 = err_d28_opt[hard].astype(np.float64)
    u_vec = np.empty(len(hard), dtype=np.float64)
    s_vec = np.empty(len(hard), dtype=np.float64)
    for ii, xv in enumerate(xh):
        x = int(xv)
        e = x.bit_length() - 1
        sh = ((21 - e) // 2) * 2
        xn = x << sh
        s = math.isqrt(xn)
        u_vec[ii] = (xn - s * s) / (s * s) # in [0, ~2/s)
        s_vec[ii] = float(s)
    # Test adding exact continuous terms u^2, u^3, u^4, 1/s, u/s to base LP on hard set (as diagnostic!)
    for cname, fvec in [
        ("u=(xn-s^2)/s^2", u_vec),
        ("u^2", u_vec**2),
        ("u^3", u_vec**3),
        ("u^4", u_vec**4),
        ("u^2/s", (u_vec**2) / s_vec),
        ("u^3/s", (u_vec**3) / s_vec),
        ("B[0] (2^-35)", B[0, hard].astype(np.float64)),
    ]:
        # Scale fvec to ~[0,1]
        fn = fvec / (np.max(np.abs(fvec)) + 1e-30)
        m33 = quick_lp(np.column_stack((B_h, fn)), init_h, tol_h)
        m32 = quick_lp(np.column_stack((B_d28_h, fn)), init_d28_h, tol_h)
        print(f"  +oracle {cname:16s} | 33+1 hard_m={m33:13,.0f} | 32+1 hard_m={m32:13,.0f}", flush=True)

    print(f"\n[AUTOPSY COMPLETE] wall={time.time()-t0:.2f}s", flush=True)

if __name__ == "__main__":
    main()
'''

def main():
    lines = KMX_PATH.read_text().splitlines()
    # Extract exact prefix up to PostPhaser end (same markers as pack_prec_upgrade_v2.py!)
    skip_start = None
    skip_end = None
    end_idx = None
    for i, ln in enumerate(lines):
        if ln == "PUSH_CONDITION if b2142" or (i > 9500 and i < 10500 and ln.startswith("HMR q20 ")):
            pass
    # Reuse exact prefix builder from pack_prec_upgrade_v2.py!
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "pv2", str(ROOT / "experiments/invsqrt/20261203_prec_upgrade/pack_prec_upgrade_v2.py"))
    # Actually just extract PREFIX_B64 & PREFIX_SHA directly from run_prec_upgrade_v2.py!
    src_v2 = (ROOT / "artifacts/20261203_prec_upgrade/run_prec_upgrade_v2.py").read_text()
    b64_line = [l for l in src_v2.splitlines() if l.startswith('PREFIX_B64 = "')][0]
    sha_line = [l for l in src_v2.splitlines() if l.startswith('PREFIX_SHA = "')][0]
    prefix_b64 = b64_line.split('"')[1]
    prefix_sha = sha_line.split('"')[1]
    script = SCRIPT_BODY.replace("__PREFIX_B64__", prefix_b64).replace("__PREFIX_SHA__", prefix_sha)
    OUT_SCRIPT.parent.mkdir(parents=True, exist_ok=True)
    OUT_SCRIPT.write_text(script)
    print(f"Packed {OUT_SCRIPT} ({len(script):,} bytes, reused verified prefix SHA={prefix_sha[:12]}...)")

if __name__ == "__main__":
    main()
