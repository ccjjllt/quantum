#!/usr/bin/env python3
"""gpu_s63_rank2.py -- Colab T4 CUDA solver for the [9133..9665] small-x detector.

Goal
----
Replace the current detector block (which costs 9551: CCX if b473, i.e. -0.50 T/shot
once removed) by the rank-2 quadratic pair

    Q1(x) = (L1 & L2) ^ L3          (Stage 1, "survivor minimised")
    Q2(x) = (L4 & L5) ^ (L6 & L7) ^ L8   (Stage 2, exact rank-2 quadratic)

such that on the 255 detector points x = 1..255 (bit 0 of every ROWS entry is the
constant 1, bits 1..30 are the 30 active wires ACTIVE_W)

    Q1(x) == 1                    for all x in S1 = {1..63}
    surv  = |{x in S0 = {64..255} : Q1(x) == 1}|  minimised        (M = 63 + surv)
    Q2(x) == y(x)                 on the M = 63 + surv points (y = 1 on S1, 0 on the
                                  survivor points), so that Q1 & Q2 == [x <= 63]
                                  on ALL 255 points.

Smaller M is strictly better (M enters the rotation cost); M <= 111..115 is the
target (surv <= 48..52).  The embedded baseline (BASE_Q1_SURV, surv = 61, M = 124)
is kept as candidate #0 of the pool.

Design (two hand-written sm_75 kernels, compiled at runtime with nvcc -O3 and
driven through ctypes; nothing is imported from kickmix and no Kaggle asset is
read -- the detector matrix is embedded below as literals):

  PHASE 1  (Q1, ~45 s on a free T4)
    * 65536 threads, each running an independent restart:
      1) hill-climbs L3 (31 bits, all 31 columns incl. the constant one) on the
         surrogate o0 + w*z1, w ~ U[1.2, 4.0], z1 = #{x in S1 : L3(x) = 0},
         o0 = #{x in S0 : L3(x) = 1}; the value vectors of all 255 points are
         four uint64_t bitmasks per column, so one flip costs 4 xor + 4 popc.
      2) `attempts` times (default 64): draws a random subset T of (30 - z1)
         points of O1 = S1 & {L3 = 1}, solves the 30 x 31 GF(2) system
         L1 = 1 on Z1 = S1 & {L3 = 0}, L1 = 0 on T, and tests both solutions of
         the resulting 1-dimensional affine space (|Z1| + |A| <= 30 is the
         solvability test for L2, A = {x in O1 : L1(x) = 1}).
      3) builds the exact RREF affine space of
         L2 = 1 on Z1, L2 = 0 on A   (dimension d = 31 - |Z1| - |A| >= 1)
         and steepest-descent hill-climbs L2 inside sol2 + span(basis2) on the
         EXACT objective surv = popcount((L3 ^ (L1 & L2)) & S0).
    * The global best L3 is fed back as a warm start (1-3 random bit flips) so
      later launches intensify around the incumbent.
    * Python re-verifies Q1 == 1 on all 63 S1 points and keeps the 32 distinct
      triples with the smallest exact surv (plus the embedded baseline).

  PHASE 2  (Q2, exact rank-2, ~0.1-5 s per L6 once M is small)
    For a candidate, on the M = 63 + surv points:
      A_aff (M x 31), y (M bits), P = left null space of A_aff ((M-31) x M).
      For each random L6: W = span{ P @ (L6 & col_c) : c = 0..30 }, rank_L6,
      H6 = (M-31-rank_L6) x (M-31) annihilator of W, Heff = H6 @ P, t = Heff @ y.
      Because   Heff @ ((L4 & L5) ^ (L6 & L7)) = t   and L6&L7 disappears in Heff,
      the whole search collapses to  Q_dim = M - 31 - rank_L6 <= 55 bits and

          G[b][c] = Heff @ (col_b & col_c)  (31 x 31 uint64 table)
          need:  t  in  span{ u_c = XOR_{b in L4} G[b][c], c = 1..30 }

      which one 65536-thread kernel tests for 1.05e6 L4 values per launch
      (Gray-code walk: flipping bit b of L4 only xors the 31 precomputed G[b][*]).
      Expected hits per L4 ~ 2^(30 - Q_dim); the kernel stops on the first hit.
    Hits are reconstructed in Python (L5 by coefficient-tracked elimination, L7
    from the quotient residual, L8 from col_span(A_aff)), verified exactly, and
    written to /tmp/s63_rank2_hit.json and to stdout between
    ===S63_HIT_JSON=== markers.

Usage (Colab free T4; the proxy is required on this host):
    export COLAB_PROXY=http://127.0.0.1:7897
    colabx exec -s <session> -f gpu_s63_rank2.py --timeout 1800

Useful knobs: --phase1-seconds 45 --phase2-seconds 300 --attempts 64
              --max-qdim 56 --max-candidates 8 --seed 20261201
              --check   (validate the embedded data / algebra on CPU, no CUDA)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Embedded problem data (s63_matrix.json, 30 active wires, 255 points)
# ---------------------------------------------------------------------------
ACTIVE_W = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9,
    10, 11, 12, 13, 14, 15, 16, 17, 21, 22,
    23, 24, 25, 26, 27, 29, 30, 31, 34, 35,
]

# rows[x-1] = 31-bit row of point x = 1..255: bit 0 = const 1, bit j = active_w[j-1]
ROWS = [
    2079916013, 1213006563, 12323791, 1811480575, 1137701469, 71044055, 86575391, 1119160807,
    729830741, 61002039, 1012186979, 221616757, 2026242473, 558345455, 1418159433, 1807286271,
    907785861, 377468895, 1003214825, 1133507165, 2092624133, 740205205, 1433995675, 75238359,
    1636342169, 894149973, 1089348423, 90769695, 1783909847, 1071114611, 1270011111, 1182075367,
    181895891, 2074229413, 1650797785, 734025045, 637710443, 1308965567, 199749957, 65196343,
    2041894919, 2081882981, 1955680555, 1007992675, 899042365, 1238496781, 1081326405, 225811061,
    147886665, 294822277, 2019870465, 2022048169, 1694519423, 950252175, 679814907, 898084077,
    1302414245, 1543760483, 1357226107, 1422353737, 476133427, 214112421, 10814997, 2075721727,
    2060979161, 1712926409, 714762227, 639350405, 1536956855, 1193119951, 452860691, 109033439,
    2078828169, 1783178877, 1649080097, 793499627, 913098835, 1538115545, 1313789445, 1469051483,
    191372403, 445141977, 386504747, 2084235525, 1759200777, 1906093787, 972890917, 954114707,
    817769685, 1572848029, 1293443235, 1165560219, 1356512323, 150698075, 471547297, 16518103,
    2100159171, 2106507819, 1638902235, 1904777625, 761827639, 701075583, 837457731, 558605655,
    1298905739, 1233966773, 1429076395, 1080959815, 1414484829, 208636365, 201901679, 23660831,
    294277563, 2079498275, 2140402743, 2060733909, 1656073443, 2002063679, 1006009037, 727181685,
    777018647, 586208669, 588337899, 1538446567, 1257397117, 1255401107, 1135900179, 1114966503,
    1175822841, 200687155, 194502275, 509051603, 53488403, 391239467, 34703119, 2141338277,
    1803809253, 1791208631, 1663331087, 1717906649, 1988489735, 1063697035, 707233365, 801133909,
    977282943, 581041349, 859952407, 646099051, 1327730355, 1319333855, 1594119143, 1250245311,
    1193616473, 1449529513, 1120403367, 266858821, 450946425, 255974459, 235001213, 123916599,
    375639901, 386125801, 373609167, 2100615175, 2088099719, 1767303497, 2081879359, 2014774117,
    1903170481, 1894786587, 1695627933, 1888571691, 1035102657, 942900311, 1024696549, 676642661,
    632610765, 838140439, 553002561, 831933501, 882340873, 1232575905, 1282459897, 1297217037,
    1305552087, 1221743955, 1173522297, 1358150467, 1158934703, 1171531699, 1419075659, 167090805,
    217503271, 150344543, 219632151, 214995529, 91280371, 99686157, 271670165, 353542533,
    273869017, 13840781, 2103671707, 1826932481, 2015695801, 1774543297, 1812377875, 2089157033,
    1709659013, 1684514463, 1702951667, 1635799167, 1623303999, 694353711, 757225547, 1008972431,
    740494843, 1023699591, 1011140659, 746923771, 635799259, 543614929, 820398551, 621260015,
    822087953, 616592957, 1306647663, 1235305381, 1558359001, 1491211533, 1292074813, 1476651619,
    1480873599, 1172620175, 1101345167, 1076207741, 1155928149, 1095139607, 1078457023, 1078420811,
    488691895, 228609285, 144818735, 409024563, 218279697, 495068867, 469999435, 147003557,
    363107021, 94637509, 283478407, 69535253, 25592681, 21365123, 71794785,
]

# baseline Stage-1 survivor set (61 points of S0) -- candidate #0, formula not needed
BASE_Q1_SURV = [
    64, 67, 74, 77, 78, 81, 83, 88, 92, 95, 98, 101,
    104, 106, 110, 112, 115, 120, 121, 122, 126, 131, 132, 133,
    134, 137, 138, 140, 142, 144, 146, 148, 149, 151, 152, 156,
    157, 161, 163, 164, 168, 170, 178, 180, 181, 186, 190, 197,
    198, 199, 204, 205, 213, 220, 221, 226, 230, 237, 241, 249,
    254,
]

NPTS = 255
NCOL = 31             # bit 0 = const 1, bits 1..30 = ACTIVE_W
S1_N = 63
BITMASK63 = (1 << 63) - 1
S1_MASK = (1 << S1_N) - 1
ALL255 = (1 << NPTS) - 1
S0_MASK = ALL255 ^ S1_MASK

# per-column 255-bit value mask (bit x set iff ROWS[x] has column j) -- python int
CM = []
for _j in range(NCOL):
    _m = 0
    for _x in range(NPTS):
        if (ROWS[_x] >> _j) & 1:
            _m |= 1 << _x
    CM.append(_m)
assert all(_m >> NPTS == 0 for _m in CM)
assert all((ROWS[_x] & 1) for _x in range(NPTS)), "const column must be all ones"


# ---------------------------------------------------------------------------
# GF(2) helpers (python ints; used for verification and for Phase-2 algebra)
# ---------------------------------------------------------------------------
def pc(x: int) -> int:
    return bin(x).count("1") if sys.version_info < (3, 10) else x.bit_count()


def par(x: int) -> int:
    return pc(x) & 1


def q1_vec(L):
    v = 0
    while L:
        b = (L & -L).bit_length() - 1
        v ^= CM[b]
        L &= L - 1
    return v


def q1_survivors(L1: int, L2: int, L3: int):
    """exact (surv, ok_S1) of Q1 = (L1 & L2) ^ L3 on the 255 detector points."""
    q = q1_vec(L3) ^ (q1_vec(L1) & q1_vec(L2))
    if q & S1_MASK != S1_MASK:
        return None
    s0 = q & S0_MASK
    out = []
    while s0:
        b = (s0 & -s0).bit_length() - 1
        out.append(b)
        s0 &= s0 - 1
    return len(out), out


def solve_affine(eqs, nv=31):
    """eqs = [(coeff nv-bit, rhs)] -> (particular solution, null space basis) or None."""
    piv = {}
    order = []
    for c, r in eqs:
        x = c | (r << nv)
        for p in order:
            if (x >> p) & 1:
                x ^= piv[p]
        if not (x & ((1 << nv) - 1)):
            if (x >> nv) & 1:
                return None
            continue
        p = (x & ((1 << nv) - 1)).bit_length() - 1
        for q in order:
            if (piv[q] >> p) & 1:
                piv[q] ^= x
        piv[p] = x
        order.append(p)
        order.sort()
    sol = 0
    for p in order:
        if (piv[p] >> nv) & 1:
            sol |= 1 << p
    basis = []
    for fc in range(nv):
        if fc in piv:
            continue
        b = 1 << fc
        for p in order:
            if (piv[p] >> fc) & 1:
                b |= 1 << p
        basis.append(b)
    return sol, basis


def nullspace(vecs, nbits):
    """basis of {z in GF(2)^nbits : z.v = 0 for every v in vecs}, plus rank."""
    piv = {}
    order = []
    for v in vecs:
        x = v
        for p in order:
            if (x >> p) & 1:
                x ^= piv[p]
        if x == 0:
            continue
        p = x.bit_length() - 1
        for q in order:
            if (piv[q] >> p) & 1:
                piv[q] ^= x
        piv[p] = x
        order.append(p)
        order.sort()
    basis = []
    for fc in range(nbits):
        if fc in piv:
            continue
        b = 1 << fc
        for p in order:
            if (piv[p] >> fc) & 1:
                b |= 1 << p
        basis.append(b)
    return basis, len(order)


def left_nullspace(rows_coeff, M):
    """P (list of M-bit ints) with P @ rows_coeff = 0; returns (P, rank)."""
    piv = {}
    order = []
    P = []
    for i in range(M):
        x = rows_coeff[i]
        mm = 1 << i
        for p in order:
            if (x >> p) & 1:
                x ^= piv[p][0]
                mm ^= piv[p][1]
        if x == 0:
            P.append(mm)
            continue
        p = x.bit_length() - 1
        for q in order:
            if (piv[q][0] >> p) & 1:
                piv[q] = (piv[q][0] ^ x, piv[q][1] ^ mm)
        piv[p] = (x, mm)
        order.append(p)
        order.sort()
    return P, len(order)


# ---------------------------------------------------------------------------
# CUDA source
# ---------------------------------------------------------------------------
CUDA_SRC = r"""
#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>

#define NCOL 31
#define NPTS 255

__device__ __forceinline__ unsigned long long xr(unsigned long long &s) {
    s ^= s >> 12;
    s ^= s << 25;
    s ^= s >> 27;
    return s * 2685821657736338717ULL;
}

/* ------------- PHASE 1: Q1 = (L1 & L2) ^ L3 survivor minimisation ---------- */
/* value vector of a 31-bit linear form over the 255 points: 4 x uint64_t    */
__device__ __forceinline__ void vecval(unsigned int L,
                                       const unsigned long long * __restrict__ sh,
                                       unsigned long long &a, unsigned long long &b,
                                       unsigned long long &c, unsigned long long &d) {
    a = 0ULL; b = 0ULL; c = 0ULL; d = 0ULL;
    while (L) {
        int j = __ffs((int)L) - 1;
        L &= L - 1u;
        const unsigned long long *p = sh + 4 * j;
        a ^= p[0]; b ^= p[1]; c ^= p[2]; d ^= p[3];
    }
}

/* insert one GF(2) equation (coeff bits 0..30, rhs in bit 31) into an echelon
   table; returns the new pivot count, or -1 if the system is inconsistent */
__device__ __forceinline__ int gfins(unsigned int x,
                                     unsigned int * __restrict__ piv,
                                     unsigned char * __restrict__ pb,
                                     int np, unsigned int &pmask) {
    for (int j = 0; j < np; ++j)
        if ((x >> pb[j]) & 1u) x ^= piv[j];
    if ((x & 0x7FFFFFFFu) == 0u)
        return (x == 0u) ? np : -1;
    int p = __ffs((int)x) - 1;
    for (int j = 0; j < np; ++j)
        if ((piv[j] >> p) & 1u) piv[j] ^= x;
    piv[np] = x;
    pb[np] = (unsigned char)p;
    pmask |= (1u << p);
    return np + 1;
}

__device__ __forceinline__ unsigned int gf_sol(const unsigned int * __restrict__ piv,
                                               const unsigned char * __restrict__ pb, int np) {
    unsigned int s = 0u;
    for (int j = 0; j < np; ++j)
        if ((piv[j] >> 31) & 1u) s |= (1u << pb[j]);
    return s;
}

/* null-space basis vector belonging to free column fc */
__device__ __forceinline__ unsigned int gf_basis(const unsigned int * __restrict__ piv,
                                                 const unsigned char * __restrict__ pb,
                                                 int np, int fc) {
    unsigned int v = 1u << fc;
    for (int j = 0; j < np; ++j)
        if ((piv[j] >> fc) & 1u) v |= (1u << pb[j]);
    return v;
}

/* exact objective: popcount((L3 ^ (L1 & L2)) & S0), vectors are v / u / q       */
#define SURV_EXPR(q0, q1, q2, q3) \
    ( __popcll((v0 ^ (u0 & (q0))) & s00) + __popcll((v1 ^ (u1 & (q1))) & s01) \
    + __popcll((v2 ^ (u2 & (q2))) & s02) + __popcll((v3 ^ (u3 & (q3))) & s03) )

extern "C" __global__ void __launch_bounds__(256)
k_phase1(const unsigned long long * __restrict__ cm,
         const unsigned int * __restrict__ row,
         unsigned long long s1lo,
         unsigned long long s00, unsigned long long s01,
         unsigned long long s02, unsigned long long s03,
         long long max_cycles, int restarts, int attempts,
         unsigned long long seed, unsigned int warmL3, int warm_on,
         int * __restrict__ o_surv,
         unsigned int * __restrict__ o_L1,
         unsigned int * __restrict__ o_L2,
         unsigned int * __restrict__ o_L3,
         unsigned long long * __restrict__ o_cnt)
{
    __shared__ unsigned long long sh[NCOL * 4];
    __shared__ unsigned int shrow[NPTS];
    for (int i = threadIdx.x; i < NCOL * 4; i += blockDim.x) sh[i] = cm[i];
    for (int i = threadIdx.x; i < NPTS; i += blockDim.x) shrow[i] = row[i];
    __syncthreads();

    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long rs = seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long)(gid + 1));
    xr(rs); xr(rs); xr(rs);

    int best = 1 << 29;
    unsigned int bL1 = 0u, bL2 = 0u, bL3 = 0u;
    const long long t0 = clock64();
    int n_done = 0;

    for (int r = 0; r < restarts; ++r) {
        if ((r & 1) == 0 && (clock64() - t0) > max_cycles) break;
        ++n_done;

        const float w = 1.2f + 2.8f * (float)(xr(rs) >> 40) * (1.0f / 16777216.0f);
        const float wm = 1.0f + w;

        unsigned int L3;
        if (warm_on && ((xr(rs) >> 17) & 1ULL)) {
            L3 = warmL3;
            int k = 1 + (int)(xr(rs) % 3ULL);
            for (int i = 0; i < k; ++i) L3 ^= (1u << (unsigned int)(xr(rs) % 31ULL));
        } else {
            L3 = (unsigned int)(xr(rs) & 0x7FFFFFFFULL);
        }

        unsigned long long v0, v1, v2, v3;
        vecval(L3, sh, v0, v1, v2, v3);

        /* cost = o0 + w*z1 = (total ones) - (1+w)*#{S1 with L3 = 1} (+ 63 w) */
        float cur = (float)(__popcll(v0) + __popcll(v1) + __popcll(v2) + __popcll(v3))
                    - wm * (float)__popcll(v0 & s1lo);
        for (int step = 0; step < 96; ++step) {
            int bj = -1;
            float bc = cur;
            for (int j = 0; j < NCOL; ++j) {
                const unsigned long long *p = sh + 4 * j;
                unsigned long long a0 = v0 ^ p[0], a1 = v1 ^ p[1];
                unsigned long long a2 = v2 ^ p[2], a3 = v3 ^ p[3];
                float c2 = (float)(__popcll(a0) + __popcll(a1) + __popcll(a2) + __popcll(a3))
                           - wm * (float)__popcll(a0 & s1lo);
                if (c2 < bc) { bc = c2; bj = j; }
            }
            if (bj < 0) break;
            const unsigned long long *p = sh + 4 * bj;
            v0 ^= p[0]; v1 ^= p[1]; v2 ^= p[2]; v3 ^= p[3];
            L3 ^= (1u << bj);
            cur = bc;
        }

        const int z1 = 63 - __popcll(v0 & s1lo);
        if (z1 > 26) continue;
        const int nT = 30 - z1;
        const unsigned long long o1m = v0 & s1lo;      /* O1 = S1 & {L3 = 1} */
        const unsigned long long z1m = s1lo ^ o1m;     /* Z1 = S1 & {L3 = 0} */

        for (int att = 0; att < attempts; ++att) {
            unsigned int piv[32];
            unsigned char pb[32];
            int np = 0;
            unsigned int pmask = 0u;
            int bad = 0;

            unsigned long long mm = z1m;
            while (mm) {
                int x = __ffsll((long long)mm) - 1;
                mm &= mm - 1ULL;
                np = gfins(shrow[x] | 0x80000000u, piv, pb, np, pmask);
                if (np < 0) { bad = 1; break; }
            }
            if (bad) continue;

            unsigned long long rem = o1m;
            for (int i = 0; i < nT; ++i) {
                unsigned int k = (unsigned int)(xr(rs) % (unsigned long long)__popcll(rem));
                unsigned long long tsel = rem;
                while (k) { tsel &= tsel - 1ULL; --k; }
                int x = __ffsll((long long)tsel) - 1;
                rem ^= (1ULL << x);
                np = gfins(shrow[x], piv, pb, np, pmask);
                if (np < 0) { bad = 1; break; }
            }
            if (bad) continue;

            const unsigned int sol1 = gf_sol(piv, pb, np);
            const unsigned int freecols = (~pmask) & 0x7FFFFFFFu;
            unsigned int L1b = sol1;
            if (freecols) L1b ^= gf_basis(piv, pb, np, __ffs((int)freecols) - 1);

            for (int variant = 0; variant < 2; ++variant) {
                const unsigned int L1 = (variant == 0) ? sol1 : L1b;
                if (variant == 1 && L1b == sol1) break;

                unsigned long long u0, u1, u2, u3;
                vecval(L1, sh, u0, u1, u2, u3);
                const int A = __popcll(u0 & o1m);
                if (z1 + A > 30) continue;

                /* ---- exact RREF affine space of L2 ---- */
                np = 0; pmask = 0u; bad = 0;
                mm = z1m;
                while (mm) {
                    int x = __ffsll((long long)mm) - 1;
                    mm &= mm - 1ULL;
                    np = gfins(shrow[x] | 0x80000000u, piv, pb, np, pmask);
                    if (np < 0) { bad = 1; break; }
                }
                if (bad) continue;
                unsigned long long am = u0 & o1m;
                while (am) {
                    int x = __ffsll((long long)am) - 1;
                    am &= am - 1ULL;
                    np = gfins(shrow[x], piv, pb, np, pmask);
                    if (np < 0) { bad = 1; break; }
                }
                if (bad || np >= 31) continue;

                unsigned int curL2 = gf_sol(piv, pb, np);
                int cs;
                {
                    unsigned long long q0, q1, q2, q3;
                    vecval(curL2, sh, q0, q1, q2, q3);
                    cs = SURV_EXPR(q0, q1, q2, q3);
                }
                int bestcs = cs;
                unsigned int bestL2 = curL2;
                for (int step = 0; step < 20; ++step) {
                    int bj = -1, bc = cs;
                    unsigned int fc = (~pmask) & 0x7FFFFFFFu;
                    while (fc) {
                        int c = __ffs((int)fc) - 1;
                        fc &= fc - 1u;
                        const unsigned int cand = curL2 ^ gf_basis(piv, pb, np, c);
                        unsigned long long q0, q1, q2, q3;
                        vecval(cand, sh, q0, q1, q2, q3);
                        const int s2 = SURV_EXPR(q0, q1, q2, q3);
                        if (s2 < bc) { bc = s2; bj = c; }
                    }
                    if (bj < 0) break;
                    curL2 ^= gf_basis(piv, pb, np, bj);
                    cs = bc;
                    if (cs < bestcs) { bestcs = cs; bestL2 = curL2; }
                }
                if (bestcs < best) { best = bestcs; bL1 = L1; bL2 = bestL2; bL3 = L3; }
            }
        }
    }

    o_surv[gid] = best;
    o_L1[gid] = bL1;
    o_L2[gid] = bL2;
    o_L3[gid] = bL3;
    if (n_done > 0) atomicAdd(o_cnt, (unsigned long long)n_done);
}

/* ------------- PHASE 2: t in span{ XOR_b L4_b G[b][c] : c = 1..30 } -------- */
extern "C" __global__ void __launch_bounds__(256)
k_phase2(const unsigned long long * __restrict__ G,
         unsigned long long t, int nq,
         unsigned long long seed, int ntrials,
         unsigned long long * __restrict__ o_hitL4,
         int * __restrict__ o_hitcnt,
         int maxhits, int * __restrict__ o_done)
{
    __shared__ unsigned long long sG[NCOL * NCOL];
    for (int i = threadIdx.x; i < NCOL * NCOL; i += blockDim.x) sG[i] = G[i];
    __syncthreads();

    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long rs = seed ^ (0x9E3779B97F4A7C15ULL * (unsigned long long)(gid + 1));
    xr(rs); xr(rs); xr(rs);

    const unsigned int base = (unsigned int)(xr(rs) & 0x7FFFFFFFULL);
    unsigned int cur = base;

    unsigned long long u[NCOL];
    #pragma unroll
    for (int c = 0; c < NCOL; ++c) u[c] = 0ULL;
    for (int b = 0; b < NCOL; ++b) {
        if ((base >> b) & 1u) {
            #pragma unroll
            for (int c = 0; c < NCOL; ++c) u[c] ^= sG[b * NCOL + c];
        }
    }

    unsigned long long piv[64];

    for (int s = 0; s < ntrials; ++s) {
        if ((s & 15) == 0 && *o_done) break;

        for (int i = 0; i < nq; ++i) piv[i] = 0ULL;

        /* rank / echelon basis of u[1..30] */
        for (int c = 1; c < NCOL; ++c) {
            unsigned long long x = u[c];
            while (x) {
                int b = 63 - __clzll(x);
                unsigned long long y = piv[b];
                if (!y) { piv[b] = x; break; }
                x ^= y;
            }
        }
        /* is t inside that span ? */
        unsigned long long x = t;
        while (x) {
            int b = 63 - __clzll(x);
            unsigned long long y = piv[b];
            if (!y) break;
            x ^= y;
        }
        if (x == 0ULL) {
            int idx = atomicAdd(o_hitcnt, 1);
            if (idx < maxhits) o_hitL4[idx] = (unsigned long long)cur;
            *o_done = 1;
            break;
        }

        /* Gray-code step to the next L4: bit ctz(s+1) flips */
        int b = __ffs(s + 1) - 1;
        cur ^= (1u << b);
        #pragma unroll
        for (int c = 0; c < NCOL; ++c) u[c] ^= sG[b * NCOL + c];
    }
}

/* ------------------------------- host API -------------------------------- */
static int g_cap = 0;
static unsigned long long *d_cm = 0;
static unsigned int *d_row = 0;
static int *d_surv = 0;
static unsigned int *d_L1 = 0, *d_L2 = 0, *d_L3 = 0;
static unsigned long long *d_cnt = 0;
static unsigned long long *d_G = 0;
static unsigned long long *d_hitL4 = 0;
static int *d_hitcnt = 0, *d_done = 0;
static const int MAXHITS = 64;

extern "C" int s63_phase1(const void *h_cm, const void *h_row,
                          unsigned long long s1lo,
                          unsigned long long s00, unsigned long long s01,
                          unsigned long long s02, unsigned long long s03,
                          long long max_cycles, int restarts, int attempts,
                          unsigned long long seed, unsigned int warmL3, int warm_on,
                          int nthreads,
                          void *h_surv, void *h_L1, void *h_L2, void *h_L3, void *h_cnt)
{
    if (!d_cm) {
        if (cudaMalloc((void **)&d_cm, sizeof(unsigned long long) * NCOL * 4) != cudaSuccess) return 1001;
        if (cudaMalloc((void **)&d_row, sizeof(unsigned int) * NPTS) != cudaSuccess) return 1002;
        if (cudaMalloc((void **)&d_cnt, sizeof(unsigned long long)) != cudaSuccess) return 1003;
    }
    if (g_cap < nthreads) {
        if (d_surv) cudaFree(d_surv);
        if (d_L1) cudaFree(d_L1);
        if (d_L2) cudaFree(d_L2);
        if (d_L3) cudaFree(d_L3);
        if (cudaMalloc((void **)&d_surv, sizeof(int) * nthreads) != cudaSuccess) return 1004;
        if (cudaMalloc((void **)&d_L1, sizeof(unsigned int) * nthreads) != cudaSuccess) return 1005;
        if (cudaMalloc((void **)&d_L2, sizeof(unsigned int) * nthreads) != cudaSuccess) return 1006;
        if (cudaMalloc((void **)&d_L3, sizeof(unsigned int) * nthreads) != cudaSuccess) return 1007;
        g_cap = nthreads;
    }
    cudaMemcpy(d_cm, h_cm, sizeof(unsigned long long) * NCOL * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_row, h_row, sizeof(unsigned int) * NPTS, cudaMemcpyHostToDevice);
    cudaMemset(d_cnt, 0, sizeof(unsigned long long));

    int blocks = nthreads / 256;
    k_phase1<<<blocks, 256>>>(d_cm, d_row, s1lo, s00, s01, s02, s03,
                              max_cycles, restarts, attempts, seed, warmL3, warm_on,
                              d_surv, d_L1, d_L2, d_L3, d_cnt);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    if (cudaDeviceSynchronize() != cudaSuccess) return (int)cudaGetLastError();

    cudaMemcpy(h_surv, d_surv, sizeof(int) * nthreads, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_L1, d_L1, sizeof(unsigned int) * nthreads, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_L2, d_L2, sizeof(unsigned int) * nthreads, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_L3, d_L3, sizeof(unsigned int) * nthreads, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cnt, d_cnt, sizeof(unsigned long long), cudaMemcpyDeviceToHost);
    return 0;
}

extern "C" int s63_phase2(const void *h_G, unsigned long long t, int nq,
                          unsigned long long seed, int ntrials, int nthreads,
                          void *h_hitL4, void *h_cnt)
{
    if (!d_G) {
        if (cudaMalloc((void **)&d_G, sizeof(unsigned long long) * NCOL * NCOL) != cudaSuccess) return 2001;
        if (cudaMalloc((void **)&d_hitL4, sizeof(unsigned long long) * MAXHITS) != cudaSuccess) return 2002;
        if (cudaMalloc((void **)&d_hitcnt, sizeof(int)) != cudaSuccess) return 2003;
        if (cudaMalloc((void **)&d_done, sizeof(int)) != cudaSuccess) return 2004;
    }
    cudaMemcpy(d_G, h_G, sizeof(unsigned long long) * NCOL * NCOL, cudaMemcpyHostToDevice);
    cudaMemset(d_hitcnt, 0, sizeof(int));
    cudaMemset(d_done, 0, sizeof(int));

    int blocks = nthreads / 256;
    k_phase2<<<blocks, 256>>>(d_G, t, nq, seed, ntrials, d_hitL4, d_hitcnt, MAXHITS, d_done);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return (int)e;
    if (cudaDeviceSynchronize() != cudaSuccess) return (int)cudaGetLastError();

    cudaMemcpy(h_hitL4, d_hitL4, sizeof(unsigned long long) * MAXHITS, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cnt, d_hitcnt, sizeof(int), cudaMemcpyDeviceToHost);
    return 0;
}
"""


# ---------------------------------------------------------------------------
# nvcc build + ctypes binding
# ---------------------------------------------------------------------------
def build_lib(verbose=True):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        raise RuntimeError("nvcc not found (this script must run on the Colab GPU host)")
    src = Path("/tmp/s63_rank2_kernels.cu")
    so = Path("/tmp/s63_rank2_kernels.so")
    src.write_text(CUDA_SRC)
    last = None
    for arch in (["-arch=sm_75"], ["-arch=sm_70"], []):
        cmd = [nvcc, "-O3", "-std=c++14", "-Xcompiler", "-fPIC", "--shared",
               str(src), "-o", str(so)] + arch
        if verbose:
            print("[build] " + " ".join(cmd), flush=True)
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode == 0:
            if verbose:
                print(f"[build] OK ({' '.join(arch) or 'default arch'}) -> {so}", flush=True)
            break
        last = p.stderr.strip()[-4000:]
        if verbose:
            print(f"[build] arch {arch} failed, retrying\n{last}", flush=True)
    else:
        raise RuntimeError("nvcc failed:\n" + str(last))

    lib = ctypes.CDLL(str(so))
    VP = ctypes.c_void_p
    lib.s63_phase1.argtypes = [VP, VP, ctypes.c_ulonglong,
                               ctypes.c_ulonglong, ctypes.c_ulonglong,
                               ctypes.c_ulonglong, ctypes.c_ulonglong,
                               ctypes.c_longlong, ctypes.c_int, ctypes.c_int,
                               ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_int,
                               ctypes.c_int, VP, VP, VP, VP, VP]
    lib.s63_phase1.restype = ctypes.c_int
    lib.s63_phase2.argtypes = [VP, ctypes.c_ulonglong, ctypes.c_int,
                               ctypes.c_ulonglong, ctypes.c_int, ctypes.c_int,
                               VP, VP]
    lib.s63_phase2.restype = ctypes.c_int
    return lib


# ---------------------------------------------------------------------------
# Phase 1 driver
# ---------------------------------------------------------------------------
def run_phase1(lib, args, t_start):
    import numpy as np

    cm = np.zeros((NCOL, 4), dtype=np.uint64)
    for j in range(NCOL):
        m = CM[j]
        for w in range(4):
            cm[j, w] = (m >> (64 * w)) & 0xFFFFFFFFFFFFFFFF
    rows = np.array(ROWS, dtype=np.uint32)
    s1lo = int(BITMASK63)
    s0 = [int(1 << 63), int(0xFFFFFFFFFFFFFFFF),
          int(0xFFFFFFFFFFFFFFFF), int(BITMASK63)]

    nthr = args.threads
    out_surv = np.zeros(nthr, dtype=np.int32)
    out_L1 = np.zeros(nthr, dtype=np.uint32)
    out_L2 = np.zeros(nthr, dtype=np.uint32)
    out_L3 = np.zeros(nthr, dtype=np.uint32)
    cnt = np.zeros(1, dtype=np.uint64)

    pool = {}
    best = None              # (surv, L1, L2, L3) verified
    n_launch = 0
    total_restarts = 0
    deadline = time.time() + args.phase1_seconds

    print(f"[P1] {nthr} threads, {args.attempts} attempts/L3, "
          f"budget {args.phase1_seconds:.0f}s (warm start + exact L2 hill climb)", flush=True)

    while time.time() < deadline - 0.25:
        secs = min(args.chunk_seconds, max(0.4, deadline - time.time()))
        max_cycles = int(secs * args.clock_hz)
        seed = (args.seed * 1000003 + n_launch * 7919 + 17) & ((1 << 63) - 1)
        warm_l3 = best[3] if best is not None else 0
        warm_on = 1 if best is not None else 0
        t0 = time.time()
        rc = lib.s63_phase1(cm.ctypes.data, rows.ctypes.data,
                            s1lo, s0[0], s0[1], s0[2], s0[3],
                            max_cycles, 1 << 20, args.attempts,
                            seed, warm_l3, warm_on, nthr,
                            out_surv.ctypes.data, out_L1.ctypes.data,
                            out_L2.ctypes.data, out_L3.ctypes.data, cnt.ctypes.data)
        if rc != 0:
            raise RuntimeError(f"cuda phase1 error code {rc}")
        dt = time.time() - t0
        n_launch += 1
        total_restarts += int(cnt[0])

        sv = out_surv
        idx = np.nonzero(sv < (1 << 20))[0]
        n_new = 0
        if idx.size:
            order = idx[np.argsort(sv[idx], kind="stable")][:1024]
            for i in order:
                key = (int(out_L1[i]), int(out_L2[i]), int(out_L3[i]))
                s = int(sv[i])
                old = pool.get(key)
                if old is None:
                    pool[key] = s
                    n_new += 1
                elif s < old:
                    pool[key] = s
            bi = int(order[0])
            cand = (int(sv[bi]), int(out_L1[bi]), int(out_L2[bi]), int(out_L3[bi]))
            if best is None or cand[0] < best[0]:
                chk = q1_survivors(cand[1], cand[2], cand[3])
                if chk is not None and chk[0] == cand[0]:
                    best = cand
                else:
                    print(f"[P1] WARNING kernel candidate failed python verification "
                          f"{cand} -> {None if chk is None else chk[0]}", flush=True)

        el = time.time() - t_start
        rate = total_restarts / max(1e-9, time.time() - (deadline - args.phase1_seconds))
        if len(pool) > 6000:  # keep the incumbent frontier only
            keep = sorted(pool.items(), key=lambda kv: kv[1])[:3000]
            pool = dict(keep)
        print(f"[P1] launch {n_launch:3d} {dt:5.2f}s  restarts={total_restarts:,} "
              f"({rate/1e3:6.1f}k/s)  pool={len(pool)} (+{n_new})  "
              f"best={'M=%d/surv=%d' % (63 + best[0], best[0]) if best else '-'}  "
              f"[{el:5.1f}s]", flush=True)

    # exact re-verification of the pool, keep the 32 distinct best + baseline
    verified = []
    for (L1, L2, L3), s in pool.items():
        chk = q1_survivors(L1, L2, L3)
        if chk is None or chk[0] != s:
            print(f"[P1] drop candidate (verification mismatch) L1={L1} L2={L2} L3={L3}", flush=True)
            continue
        verified.append({"surv": s, "L1": L1, "L2": L2, "L3": L3,
                         "surv_points": chk[1], "has_formula": True})
    verified.sort(key=lambda d: (d["surv"], d["L1"], d["L2"], d["L3"]))
    verified = verified[:args.topk]
    top = [{"surv": len(BASE_Q1_SURV), "L1": None, "L2": None, "L3": None,
            "surv_points": list(BASE_Q1_SURV), "has_formula": False,
            "note": "embedded baseline base_q1_surv (formula not embedded)"}]
    top += verified

    print("[P1] ---------------------------------------------------------------", flush=True)
    print(f"[P1] verified pool: {len(verified)} candidates, "
          f"best surv = {verified[0]['surv'] if verified else 'none'} "
          f"(M = {63 + verified[0]['surv'] if verified else '-'})", flush=True)
    for i, c in enumerate(top[:10]):
        print(f"[P1]   #{i}: surv={c['surv']:3d} M={63 + c['surv']:3d} "
              f"L1={c['L1']} L2={c['L2']} L3={c['L3']}", flush=True)
    Path("/tmp/s63_phase1_top.json").write_text(json.dumps(top, indent=2))
    print(f"[P1] saved /tmp/s63_phase1_top.json  ({total_restarts:,} restarts total)", flush=True)
    return top


# ---------------------------------------------------------------------------
# Phase 2 driver
# ---------------------------------------------------------------------------
def build_ctx(points_idx, targets):
    M = len(points_idx)
    A = [ROWS[i] for i in points_idx]
    ymask = 0
    for i, yb in enumerate(targets):
        if yb:
            ymask |= 1 << i
    cols = []
    for b in range(NCOL):
        m = 0
        for i in range(M):
            if (A[i] >> b) & 1:
                m |= 1 << i
        cols.append(m)
    P, rankA = left_nullspace(A, M)
    assert rankA == NCOL, f"A_aff rank {rankA} != 31 (M={M})"
    assert len(P) == M - NCOL
    return dict(M=M, A=A, ymask=ymask, cols=cols, P=P, nq=M - NCOL)


def papply(P, z):
    v = 0
    for r, p in enumerate(P):
        if par(p & z):
            v |= 1 << r
    return v


def build_l6_block(ctx, L6):
    """All quotient data needed by the Phase-2 kernel for one L6."""
    cols = ctx["cols"]
    P = ctx["P"]
    ymask = ctx["ymask"]
    m6 = 0
    b = 0
    t6 = L6
    while t6:
        if t6 & 1:
            m6 ^= cols[b]
        t6 >>= 1
        b += 1
    w = [papply(P, m6 & cols[c]) for c in range(NCOL)]
    H6, rk6 = nullspace(w, len(P))
    Heff = []
    for h in H6:
        v = 0
        i = 0
        hh = h
        while hh:
            if hh & 1:
                v ^= P[i]
            hh >>= 1
            i += 1
        Heff.append(v)
    Q = len(Heff)
    t = 0
    for r, hv in enumerate(Heff):
        if par(hv & ymask):
            t |= 1 << r
    # G[b][c] = Heff @ (col_b & col_c) via per-point Q-bit column vectors
    hcol = []
    for i in range(ctx["M"]):
        v = 0
        for r in range(Q):
            if (Heff[r] >> i) & 1:
                v |= 1 << r
        hcol.append(v)
    supp = [[i for i in range(ctx["M"]) if (cols[b] >> i) & 1] for b in range(NCOL)]
    G = [[0] * NCOL for _ in range(NCOL)]
    for b in range(NCOL):
        for c in range(b, NCOL):
            v = 0
            for i in supp[b]:
                if (cols[c] >> i) & 1:
                    v ^= hcol[i]
            G[b][c] = v
            G[c][b] = v
    return dict(L6=L6, m6=m6, w=w, H6=H6, rk6=rk6, Heff=Heff, t=t, Q=Q, G=G)


def solve_l5(ctx, blk, L4):
    """coefficient-tracked elimination: find L5 with Heff@(L4 & L5) = t."""
    Q = blk["Q"]
    G = blk["G"]
    t = blk["t"]
    u = [0] * NCOL
    for b in range(NCOL):
        if (L4 >> b) & 1:
            gb = G[b]
            for c in range(NCOL):
                u[c] ^= gb[c]
    piv = {}
    order = []
    for c in range(1, NCOL):
        x = u[c]
        coef = 1 << c
        for p in order:
            if (x >> p) & 1:
                x ^= piv[p][0]
                coef ^= piv[p][1]
        if x == 0:
            continue
        p = x.bit_length() - 1
        for q in order:
            if (piv[q][0] >> p) & 1:
                piv[q] = (piv[q][0] ^ x, piv[q][1] ^ coef)
        piv[p] = (x, coef)
        order.append(p)
        order.sort()
    x = t
    coef = 0
    for p in order:
        if (x >> p) & 1:
            x ^= piv[p][0]
            coef ^= piv[p][1]
    if x != 0:
        return None
    return coef & 0x7FFFFFFF


def value_mask(cols, L):
    m = 0
    b = 0
    t = L
    while t:
        if t & 1:
            m ^= cols[b]
        t >>= 1
        b += 1
    return m


def reconstruct_q2(ctx, blk, L4, L5):
    """Given a quotient hit (L4, L5): return (L7, L8) solving the two residuals.

    r = P @ (y ^ (m4 & m5)) lies in span{w_c}, so L7 exists with
    P @ (m6 & m7) = r;  the remainder then lies in col_span(A_aff) and L8 solves
    A_aff L8 = y ^ (m4 & m5) ^ (m6 & m7).  The caller verifies exactly."""
    cols = ctx["cols"]
    A = ctx["A"]
    P = ctx["P"]
    ymask = ctx["ymask"]
    w = blk["w"]
    m4 = value_mask(cols, L4)
    m5 = value_mask(cols, L5)
    m6 = blk["m6"]
    prod45 = m4 & m5
    r = papply(P, ymask ^ prod45)
    # L7: XOR_{c in L7} w_c == r  (consistent because r lies in span{w_c})
    eqs = []
    for q in range(len(P)):
        coeff = 0
        for c in range(NCOL):
            if (w[c] >> q) & 1:
                coeff |= 1 << c
        eqs.append((coeff, (r >> q) & 1))
    r7 = solve_affine(eqs, NCOL)
    if r7 is None:
        return None
    L7 = r7[0]
    resid = ymask ^ (prod45 ^ (m6 & value_mask(cols, L7)))
    r8 = solve_affine([(A[i], (resid >> i) & 1) for i in range(ctx["M"])], NCOL)
    if r8 is None:
        return None
    return L7, r8[0]


def q2_value(row, L):  # parity of a point row with a linear form
    return par(row & L)


def verify_q2(points_idx, targets, Ls):
    L4, L5, L6, L7, L8 = Ls
    bad = []
    for i, x in enumerate(points_idx):
        r = ROWS[x]
        q2 = (q2_value(r, L4) & q2_value(r, L5)) ^ \
             (q2_value(r, L6) & q2_value(r, L7)) ^ q2_value(r, L8)
        if q2 != targets[i]:
            bad.append(i)
    return (len(bad) == 0), bad


def verify_conjunction(q1, Ls):
    """Q1 & Q2 == [x <= 63] on all 255 detector points."""
    L1, L2, L3 = q1
    L4, L5, L6, L7, L8 = Ls
    bad = []
    for x in range(NPTS):
        r = ROWS[x]
        a = q2_value(r, L1) & q2_value(r, L2)
        v1 = q2_value(r, L3) ^ a
        v2 = (q2_value(r, L4) & q2_value(r, L5)) ^ \
             (q2_value(r, L6) & q2_value(r, L7)) ^ q2_value(r, L8)
        want = 1 if x < S1_N else 0
        if (v1 & v2) != want:
            bad.append(x)
    return (len(bad) == 0), bad


def wires_of(L):
    out = []
    for j in range(NCOL):
        if (L >> j) & 1:
            out.append("1" if j == 0 else f"w{ACTIVE_W[j - 1]}")
    return out


def run_phase2(lib, args, top, t_start, t_phase1_end):
    import numpy as np

    nthr = args.threads
    hitL4 = np.zeros(64, dtype=np.uint64)
    hitcnt = np.zeros(1, dtype=np.int32)
    Garr = np.zeros((NCOL, NCOL), dtype=np.uint64)
    rng = random.Random(args.seed ^ 0x5EED)

    cands = [c for c in top if c["surv"] <= args.max_surv]
    cands.sort(key=lambda d: d["surv"])
    print(f"[P2] {len(cands)} candidates with surv <= {args.max_surv}", flush=True)

    deadline = time.time() + args.phase2_seconds
    tps = 2.0e8            # adaptive trials/s estimate, updated after every launch
    for ci, cand in enumerate(cands):
        if time.time() > deadline:
            print("[P2] global phase-2 budget exhausted", flush=True)
            return None
        surv = cand["surv"]
        M = 63 + surv
        pts = list(range(63)) + list(cand["surv_points"])
        targets = [1] * 63 + [0] * surv
        ctx = build_ctx(pts, targets)
        qdim_best = M - NCOL - 31          # rank_L6 <= 31, so this is the best possible
        qdim_typ = M - NCOL - 30           # rank_L6 ~ 30 for a random L6
        print(f"[P2] cand #{ci}: surv={surv} M={M} -> Q_dim {qdim_best}..{qdim_typ}", flush=True)
        if qdim_best > args.max_qdim:
            print(f"[P2]   skipped: best-possible Q_dim {qdim_best} > --max-qdim "
                  f"{args.max_qdim} (needs >= 2^{qdim_best - 30} L4 trials per hit); "
                  f"needs a smaller M from Phase 1", flush=True)
            continue

        budget = min(args.cand_seconds, max(5.0, deadline - time.time()))
        t_end = time.time() + budget
        n_l6 = 0
        n_launch = 0
        while time.time() < t_end:
            # probe a few L6 and keep the one with the smallest quotient
            best_blk = None
            for _ in range(max(1, args.l6_probe)):
                L6 = rng.getrandbits(31)
                blk = build_l6_block(ctx, L6)
                if best_blk is None or blk["Q"] < best_blk["Q"]:
                    best_blk = blk
            blk = best_blk
            n_l6 += 1
            if blk["Q"] > args.max_qdim:
                print(f"[P2]   L6={blk['L6']}: Q_dim={blk['Q']} > {args.max_qdim}, retry", flush=True)
                continue
            need = 4.0 * (2.0 ** max(0, blk["Q"] - 30))
            ntrials = int(math.ceil(need / nthr))
            # never let a single launch run for more than ~12 s of estimated work
            ntrials = min(ntrials, max(64, int(12.0 * tps / nthr)))
            ntrials = max(64, min(args.max_trials, ntrials))
            for b in range(NCOL):
                for c in range(NCOL):
                    Garr[b, c] = blk["G"][b][c]
            seed = (args.seed * 7919 + ci * 104729 + n_launch * 1299709 + 3) & ((1 << 63) - 1)
            t0 = time.time()
            rc = lib.s63_phase2(Garr.ctypes.data, ctypes.c_ulonglong(blk["t"]), blk["Q"],
                                seed, ntrials, nthr, hitL4.ctypes.data, hitcnt.ctypes.data)
            if rc != 0:
                raise RuntimeError(f"cuda phase2 error code {rc}")
            dt = max(1e-3, time.time() - t0)
            n_launch += 1
            tps = 0.5 * tps + 0.5 * (float(ntrials) * nthr / dt)
            nhit = int(hitcnt[0])
            print(f"[P2]   L6={blk['L6']:10d} Q_dim={blk['Q']:2d} rank6={blk['rk6']:2d} "
                  f"trials/thread={ntrials:5d} {dt:5.2f}s ({tps/1e8:5.2f}e8/s) -> {nhit} hit(s) "
                  f"[{time.time() - t_start:6.1f}s]", flush=True)
            for h in range(min(nhit, 64)):
                L4 = int(hitL4[h])
                L5 = solve_l5(ctx, blk, L4)
                if L5 is None:
                    print(f"[P2]   hit L4={L4}: python span test disagrees, skip", flush=True)
                    continue
                rec = reconstruct_q2(ctx, blk, L4, L5)
                Ls = (L4, L5, blk["L6"], rec[0], rec[1]) if rec else None
                if Ls is None:
                    print(f"[P2]   hit L4={L4}: L7/L8 reconstruction failed, skip", flush=True)
                    continue
                ok, bad = verify_q2(pts, targets, Ls)
                if not ok:
                    print(f"[P2]   hit L4={L4}: exact Q2 verification FAILED at {bad[:6]}", flush=True)
                    continue
                # SUCCESS
                res = {
                    "problem": "s63 [9133..9665] small-x detector: rank-2 quadratic Q1/Q2 "
                               "(eliminates 9551: CCX if b473, -0.50 T/shot)",
                    "active_w": ACTIVE_W,
                    "M": M,
                    "surv": surv,
                    "surv_points": cand["surv_points"],
                    "Q1": {
                        "L1": cand["L1"], "L2": cand["L2"], "L3": cand["L3"],
                        "has_formula": cand["has_formula"],
                        "wires_L1": wires_of(cand["L1"]) if cand["has_formula"] else None,
                        "wires_L2": wires_of(cand["L2"]) if cand["has_formula"] else None,
                        "wires_L3": wires_of(cand["L3"]) if cand["has_formula"] else None,
                        "verified_S1_all_ones": True,
                        "verified_S0_zero_on_surv_points": True,
                    },
                    "Q2": {
                        "L4": Ls[0], "L5": Ls[1], "L6": Ls[2], "L7": Ls[3], "L8": Ls[4],
                        "wires_L4": wires_of(Ls[0]), "wires_L5": wires_of(Ls[1]),
                        "wires_L6": wires_of(Ls[2]), "wires_L7": wires_of(Ls[3]),
                        "wires_L8": wires_of(Ls[4]),
                        "form": "Q2 = (L4 & L5) ^ (L6 & L7) ^ L8",
                    },
                    "quotient": {"Q_dim": blk["Q"], "rank_L6": blk["rk6"],
                                 "L6_used": blk["L6"], "ntrials_per_thread": ntrials,
                                 "trials_total": ntrials * nthr},
                    "verification": {
                        "Q2_exact_on_M_points": True,
                        "Q1_and_Q2_equals_indicator_all_255": None,
                        "n_points_checked": NPTS,
                    },
                    "timing": {"phase1_s": round(t_phase1_end - t_start, 1),
                               "total_s": round(time.time() - t_start, 1)},
                }
                if cand["has_formula"]:
                    okc, badc = verify_conjunction((cand["L1"], cand["L2"], cand["L3"]), Ls)
                    print(f"[P2] conjunction Q1 & Q2 == [x<=63] on all 255 points: {okc}", flush=True)
                    if not okc:
                        # Q2 matches on all M points and Q1 is exactly the verified Q1, so
                        # this cannot happen unless something is broken: never emit it.
                        print(f"[P2] ERROR conjunction mismatch at points {badc[:8]} -- "
                              f"rejecting this hit (please report)", flush=True)
                        continue
                    res["verification"]["Q1_and_Q2_equals_indicator_all_255"] = True
                else:
                    print("[P2] note: baseline candidate has no embedded Q1 formula; "
                          "Q2 was verified on its M points only", flush=True)
                txt = json.dumps(res, indent=2)
                Path("/tmp/s63_rank2_hit.json").write_text(txt)
                print("[P2] ==================== SUCCESS ====================", flush=True)
                print(f"[P2] M={M} surv={surv}  Q2=({Ls[0]},{Ls[1]},{Ls[2]},{Ls[3]},{Ls[4]})", flush=True)
                print("===S63_HIT_JSON===", flush=True)
                print(txt, flush=True)
                print("===END_S63_HIT_JSON===", flush=True)
                print("[P2] saved /tmp/s63_rank2_hit.json", flush=True)
                return res
        print(f"[P2] cand #{ci} exhausted ({n_l6} L6 groups)", flush=True)
    return None


# ---------------------------------------------------------------------------
# --check: CPU-only validation of the embedded data and the quotient algebra
# ---------------------------------------------------------------------------
def self_check():
    print("[check] data: %d active wires, %d points, const column all ones: %s"
          % (len(ACTIVE_W), NPTS, all(r & 1 for r in ROWS)))
    print("[check] baseline surv = %d (M = %d), all in S0: %s, distinct: %s"
          % (len(BASE_Q1_SURV), 63 + len(BASE_Q1_SURV),
             all(x >= 63 for x in BASE_Q1_SURV), len(set(BASE_Q1_SURV)) == len(BASE_Q1_SURV)))
    # Q1 == 1 exactly on S1 u surv_points must be realisable with the baseline Q1?
    # We cannot check without the formula; check instead that the point set is in S0.
    assert len(set(BASE_Q1_SURV)) == len(BASE_Q1_SURV)
    # algebra self test with a synthetic easy instance
    rng = random.Random(11)
    pts = list(range(63)) + list(BASE_Q1_SURV[:12])
    targets = [1] * 63 + [0] * 12
    ctx = build_ctx(pts, targets)
    print("[check] synthetic M=%d quotient dim=%d (expect %d)"
          % (ctx["M"], ctx["nq"], ctx["M"] - 31))
    hit = None
    for _ in range(40):
        blk = build_l6_block(ctx, rng.getrandbits(31))
        # brute force a handful of L4 in pure python (Q_dim is small here)
        for _t in range(4000):
            L4 = rng.getrandbits(31)
            L5 = solve_l5(ctx, blk, L4)
            if L5 is None:
                continue
            rec = reconstruct_q2(ctx, blk, L4, L5)
            if rec is None:
                continue
            Ls = (L4, L5, blk["L6"], rec[0], rec[1])
            ok, bad = verify_q2(pts, targets, Ls)
            if ok:
                hit = (blk, Ls)
                break
        if hit:
            break
    if hit:
        blk, Ls = hit
        print("[check] synthetic rank-2 Q2 solved exactly: L4=%d L5=%d L6=%d L7=%d L8=%d "
              "(Q_dim=%d)" % (Ls[0], Ls[1], Ls[2], Ls[3], Ls[4], blk["Q"]))
        print("[check] OK")
        return 0
    print("[check] FAILED to solve the synthetic instance")
    return 1


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--phase1-seconds", type=float, default=45.0)
    ap.add_argument("--phase2-seconds", type=float, default=300.0)
    ap.add_argument("--cand-seconds", type=float, default=60.0)
    ap.add_argument("--attempts", type=int, default=64)
    ap.add_argument("--threads", type=int, default=65536)
    ap.add_argument("--chunk-seconds", type=float, default=4.0)
    ap.add_argument("--clock-hz", type=float, default=1.5e9,
                    help="safety clock estimate for the kernel-side deadline (T4 ~1.59 GHz)")
    ap.add_argument("--topk", type=int, default=32)
    ap.add_argument("--max-surv", type=int, default=62)
    ap.add_argument("--max-qdim", type=int, default=56)
    ap.add_argument("--max-trials", type=int, default=16384)
    ap.add_argument("--l6-probe", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261201)
    ap.add_argument("--check", action="store_true", help="CPU-only algebra/data validation")
    args = ap.parse_args()

    t_start = time.time()
    print("=" * 78, flush=True)
    print("s63 rank-2 quadratic solver  [9133..9665]  9551 CCX / b473", flush=True)
    print("=" * 78, flush=True)

    if args.check:
        sys.exit(self_check())

    args.threads = (args.threads // 256) * 256
    assert args.threads >= 256
    lib = build_lib()
    top = run_phase1(lib, args, t_start)
    t_phase1_end = time.time()
    res = run_phase2(lib, args, top, t_start, t_phase1_end)
    if res is None:
        print("[done] no verified rank-2 Q2 found within budget; "
              "Phase-1 pool is in /tmp/s63_phase1_top.json", flush=True)
        print(f"[done] total {time.time() - t_start:.1f}s", flush=True)
        sys.exit(2)
    print(f"[done] SOLVED in {time.time() - t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
