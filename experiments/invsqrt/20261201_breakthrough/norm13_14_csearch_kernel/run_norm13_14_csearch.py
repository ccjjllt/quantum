#!/usr/bin/env python3
"""4-core C search for the 55-column restricted normalizer lanes.

(A) 13-gate restricted InvNorm, 10 in / 10 out  -> -2.00 uncond CCX = -72.0 cost
(B) 14-gate FwdNorm even,       10 in / 11 out  -> -1.00 uncond CCX = -36.0 cost

The C kernel (/tmp/search.c, gcc -O3 -march=native -pthread) packs every
signal as a 55-bit uint64_t column truth vector (e=1..10, b=0..min(9,10-e))
and runs 4 threads x 8 replicas of parallel tempering + multi-start annealing
with an exact last-gate completion solver.  Any E==0 hit is re-verified here
in pure Python on all 3,070 class-tagged payloads (e=0..10, all y).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("/tmp/norm13_14_out")
WORK.mkdir(parents=True, exist_ok=True)
RUN_SECONDS = int(os.environ.get("NORM13_RUN_SECONDS", "900"))

PARTIAL13 = [
    (292, 731), (1462, 1901), (1170, 2779), (682, 819), (682, 204),
    (1228, 24917), (1638, 25258), (924, 594), (346, 396), (198, 262441),
    (726, 655459), (396, 1835173), (330, 918296),
]
EVEN14 = [156, 236, 426, 430, 886, 970, 1030, 1030, 1206, 1372, 1554, 1580, 1658, 1754]

C_SRC = r'''
/* =====================================================================
 * norm13_14_csearch.c  --  55-bit packed search kernel
 *
 * Column basis: e = 1..10, b = 0..min(9,10-e)   -> 55 columns, ci = 0..54
 *   kind 0 (InvNorm) : y = 1<<b,  x = (y<<e) mod poly      (10 out)
 *   kind 1 (FwdEven) : x = 1<<b,  y = 1<<(b+e)             (11 out)
 * Every signal is a uint64_t truth vector over those 55 columns.
 * Gate j:  v_j = expand(mask_j) & XOR_{k in op_j} row[k]
 * Energy:  E = 1000*err_rank + 50*bad_cols + bit_errs       (E==0 is exact)
 * Build:   gcc -O3 -march=native -pthread search.c -o search -lm
 * ===================================================================== */
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <stdarg.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>
#include <unistd.h>

#define MAXG   14
#define NIN    10
#define MAXOUT 11
#define MAXROW 26
#define NREP   8
#define MAXD   8192

/* ------------------------------------------------------------------ */
static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
}

/* ---------------- xoshiro256** ---------------- */
typedef struct { uint64_t s[4]; } Rng;

static inline uint64_t rotl64(uint64_t x, int k) { return (x << k) | (x >> (64 - k)); }

static inline uint64_t rng_u64(Rng *r)
{
    uint64_t *s = r->s;
    uint64_t res = rotl64(s[1] * 5, 7) * 9;
    uint64_t t = s[1] << 17;
    s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3]; s[2] ^= t;
    s[3] = rotl64(s[3], 45);
    return res;
}
static inline uint32_t rng_below(Rng *r, uint32_t n)
{
    return (uint32_t)(((rng_u64(r) >> 32) * (uint64_t)n) >> 32);
}
static inline double rng_d(Rng *r)
{
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}
static void rng_seed(Rng *r, uint64_t seed)
{
    for (int i = 0; i < 4; i++) {
        seed += 0x9E3779B97F4A7C15ULL;
        uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        r->s[i] = z ^ (z >> 31);
    }
}

/* ---------------- problem ---------------- */
typedef struct {
    int kind;          /* 0 = InvNorm, 1 = FwdNorm even */
    int G, nout, ncols;
    uint32_t poly;
    uint64_t X[NIN];
    uint64_t T[MAXOUT];
    uint64_t cmask[11];
    uint64_t cmtab[1024];   /* indexed by (mask >> 1) */
} Prob;

static uint32_t prem(uint32_t v, uint32_t p)
{
    int pb = 31 - __builtin_clz(p);
    while (v) {
        int vb = 31 - __builtin_clz(v);
        if (vb < pb) break;
        v ^= p << (vb - pb);
    }
    return v;
}

static void build_prob(Prob *P, int kind, uint32_t poly, int G)
{
    memset(P, 0, sizeof *P);
    P->kind = kind; P->poly = poly; P->G = G;
    P->nout = (kind == 0) ? 10 : 11;
    int ci = 0;
    for (int e = 1; e <= 10; e++) {
        int nb = 10 - e; if (nb > 9) nb = 9;
        for (int b = 0; b <= nb; b++) {
            uint32_t x, y;
            if (kind == 0) { y = 1u << b; x = prem(y << e, poly); }
            else           { x = 1u << b; y = 1u << (b + e); }
            for (int i = 0; i < NIN; i++) if ((x >> i) & 1) P->X[i] |= 1ull << ci;
            for (int i = 0; i < P->nout; i++) if (((y ^ x) >> i) & 1) P->T[i] |= 1ull << ci;
            P->cmask[e] |= 1ull << ci;
            ci++;
        }
    }
    P->ncols = ci;
    for (int m = 0; m < 1024; m++) {
        int mm = m << 1;
        uint64_t r = 0;
        for (int e = 1; e <= 10; e++) if ((mm >> e) & 1) r |= P->cmask[e];
        P->cmtab[m] = r;
    }
}

/* ---------------- scratch + evaluator ---------------- */
typedef struct {
    uint64_t row[MAXROW];
    uint64_t piv[64];
    uint64_t piv2[64];
} Scratch;

static void scratch_init(Scratch *S, const Prob *P)
{
    memset(S, 0, sizeof *S);
    for (int i = 0; i < NIN; i++) S->row[i] = P->X[i];
}

typedef struct { int E, vrank, erank, badc, bite; } Met;

static inline Met eval_m(const Prob *P, const uint32_t *op, const uint16_t *mask, Scratch *S)
{
    const int G = P->G, nout = P->nout;
    uint64_t *row = S->row, *piv = S->piv, *piv2 = S->piv2;
    Met M;

    for (int j = 0; j < G; j++) {
        uint32_t o = op[j];
        uint64_t a = 0;
        while (o) { int k = __builtin_ctz(o); o &= o - 1; a ^= row[k]; }
        row[NIN + j] = a & P->cmtab[mask[j] >> 1];
    }
    int np = 0, pidx[16];
    for (int j = 0; j < G; j++) {
        uint64_t u = row[NIN + j];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            uint64_t p = piv[h];
            if (p) u ^= p;
            else { piv[h] = u; pidx[np++] = h; break; }
        }
    }
    uint64_t bad = 0, res[MAXOUT];
    int be = 0;
    for (int i = 0; i < nout; i++) {
        uint64_t u = P->T[i];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            uint64_t p = piv[h];
            if (!p) break;
            u ^= p;
        }
        res[i] = u; bad |= u; be += __builtin_popcountll(u);
    }
    int er = 0, qidx[16];
    for (int i = 0; i < nout; i++) {
        uint64_t u = res[i];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            uint64_t p = piv2[h];
            if (p) u ^= p;
            else { piv2[h] = u; qidx[er++] = h; break; }
        }
    }
    for (int i = 0; i < np; i++) piv[pidx[i]] = 0;
    for (int i = 0; i < er; i++) piv2[qidx[i]] = 0;

    M.vrank = np; M.erank = er; M.badc = __builtin_popcountll(bad); M.bite = be;
    M.E = 1000 * er + 50 * M.badc + be;
    return M;
}

/* Solve one gate against a prefix.
 * Prefix rows row[0..L-1] and the echelon pivots piv[] (np of them) are given.
 * Finds (cm, op) with  (expand(cm) & z) + w == u   for some z in span(rows),
 * w in span(pivots).  Returns 1 on success. */
static int solve_gate(const Prob *P, const uint64_t *row, const uint64_t *piv, int L,
                      uint64_t u, int *ocm, uint32_t *oop)
{
    int cm = 0;
    for (int e = 1; e <= 10; e++) if (u & P->cmask[e]) cm |= 1 << e;
    if (!cm) return 0;
    uint64_t Msel = P->cmtab[cm >> 1];
    uint64_t ipiv[64];
    uint32_t icomb[64];
    int iidx[16], nins = 0;
    memset(ipiv, 0, sizeof ipiv);
    for (int k = 0; k < L; k++) {
        uint64_t v = Msel & row[k];
        while (v) {
            int h = 63 - __builtin_clzll(v);
            uint64_t p = piv[h];
            if (!p) break;
            v ^= p;
        }
        uint32_t comb = 1u << k;
        while (v) {
            int h = 63 - __builtin_clzll(v);
            if (!ipiv[h]) { ipiv[h] = v; icomb[h] = comb; iidx[nins++] = h; break; }
            v ^= ipiv[h]; comb ^= icomb[h];
        }
    }
    uint64_t v = u;
    uint32_t comb = 0;
    while (v) {
        int h = 63 - __builtin_clzll(v);
        if (!ipiv[h]) break;
        v ^= ipiv[h]; comb ^= icomb[h];
    }
    (void)iidx;
    if (v || !comb) return 0;
    *ocm = cm; *oop = comb;
    return 1;
}

/* Exact last-gate completion.
 * Requires err_rank(prefix) == 1 with a single shared residual r, then solves
 *   op[G-1]  with  mask[G-1] = classes(r)
 * so that (r + v_{G-1}) lies in span(v_0..v_{G-2}).  Returns 1 when the full
 * G-gate state has E == 0; outE always receives the resulting energy. */
static int try_complete(const Prob *P, uint32_t *op, uint16_t *mask, Scratch *S, int *outE)
{
    const int G = P->G, nout = P->nout;
    uint64_t *row = S->row, *piv = S->piv;

    for (int j = 0; j < G - 1; j++) {
        uint32_t o = op[j];
        uint64_t a = 0;
        while (o) { int k = __builtin_ctz(o); o &= o - 1; a ^= row[k]; }
        row[NIN + j] = a & P->cmtab[mask[j] >> 1];
    }
    int np = 0, pidx[16];
    for (int j = 0; j < G - 1; j++) {
        uint64_t u = row[NIN + j];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            uint64_t p = piv[h];
            if (p) u ^= p;
            else { piv[h] = u; pidx[np++] = h; break; }
        }
    }
    uint64_t r = 0;
    int ok = 1;
    for (int i = 0; i < nout; i++) {
        uint64_t u = P->T[i];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            uint64_t p = piv[h];
            if (!p) break;
            u ^= p;
        }
        if (u) {
            if (!r) r = u;
            else if (u != r) { ok = 0; break; }
        }
    }
    if (!ok) { for (int i = 0; i < np; i++) piv[pidx[i]] = 0; *outE = -1; return 0; }

    if (!r) {
        int found = 0;
        int NZ = NIN + G - 1;
        for (int a = 0; a < NZ && !found; a++)
            for (int b = a + 1; b < NZ; b++)
                if (row[a] == row[b]) { op[G - 1] = (1u << a) | (1u << b); found = 1; break; }
        for (int i = 0; i < np; i++) piv[pidx[i]] = 0;
        if (!found) { *outE = -2; return 0; }
        int cm = 0;
        for (int e = 1; e <= 10; e++) cm |= 1 << e;
        mask[G - 1] = (uint16_t)cm;
        Met M = eval_m(P, op, mask, S);
        *outE = M.E;
        return M.E == 0;
    }

    int cm = 0;
    uint32_t comb = 0;
    int good = solve_gate(P, row, piv, NIN + G - 1, r, &cm, &comb);
    for (int i = 0; i < np; i++) piv[pidx[i]] = 0;
    if (!good) { *outE = -3; return 0; }

    op[G - 1] = comb;
    mask[G - 1] = (uint16_t)cm;
    Met M = eval_m(P, op, mask, S);
    *outE = M.E;
    return M.E == 0;
}

/* Two-gate completion: prefix of G-2 gates, residual space of dimension <= 2,
 * each residual direction solved as an exact class-masked product.  Then the
 * ordinary last-gate completion closes the remaining rank-one residual. */
static int try_complete2(const Prob *P, uint32_t *op, uint16_t *mask, Scratch *S, int *outE)
{
    const int G = P->G, nout = P->nout;
    uint64_t *row = S->row, *piv = S->piv;
    *outE = -4;
    if (G < 3) return 0;

    for (int j = 0; j < G - 2; j++) {
        uint32_t o = op[j];
        uint64_t a = 0;
        while (o) { int k = __builtin_ctz(o); o &= o - 1; a ^= row[k]; }
        row[NIN + j] = a & P->cmtab[mask[j] >> 1];
    }
    int np = 0, pidx[16];
    for (int j = 0; j < G - 2; j++) {
        uint64_t u = row[NIN + j];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            uint64_t p = piv[h];
            if (p) u ^= p;
            else { piv[h] = u; pidx[np++] = h; break; }
        }
    }
    uint64_t rp[64];
    uint64_t bb[3];
    int nb = 0;
    memset(rp, 0, sizeof rp);
    for (int i = 0; i < nout; i++) {
        uint64_t u = P->T[i];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            uint64_t p = piv[h];
            if (!p) break;
            u ^= p;
        }
        while (u) {
            int h = 63 - __builtin_clzll(u);
            if (!rp[h]) { rp[h] = u; if (nb < 3) bb[nb] = u; nb++; break; }
            u ^= rp[h];
        }
    }
    int nsol = 0, cms[8];
    uint32_t ops[8];
    if (nb >= 1 && nb <= 2) {
        for (int sel = 1; sel < (1 << nb); sel++) {
            uint64_t u = 0;
            for (int t = 0; t < nb; t++) if ((sel >> t) & 1) u ^= bb[t];
            if (!u) continue;
            int cm1;
            uint32_t op1;
            if (solve_gate(P, row, piv, NIN + G - 2, u, &cm1, &op1) && nsol < 8) {
                cms[nsol] = cm1;
                ops[nsol] = op1;
                nsol++;
            }
        }
    }
    for (int i = 0; i < np; i++) piv[pidx[i]] = 0;
    for (int s = 0; s < nsol; s++) {
        uint32_t so = op[G - 2];
        uint16_t sm = mask[G - 2];
        op[G - 2] = ops[s];
        mask[G - 2] = (uint16_t)cms[s];
        int e2 = -1;
        if (try_complete(P, op, mask, S, &e2)) { *outE = 0; return 1; }
        op[G - 2] = so;
        mask[G - 2] = sm;
    }
    return 0;
}

/* weak (physical) certificate: y_i itself inside span(X, v_0..v_{G-1}) */
static int weak_metrics(const Prob *P, const uint32_t *op, const uint16_t *mask, Scratch *S)
{
    const int G = P->G, nout = P->nout;
    uint64_t *row = S->row, *piv = S->piv2;
    for (int j = 0; j < G; j++) {
        uint32_t o = op[j];
        uint64_t a = 0;
        while (o) { int k = __builtin_ctz(o); o &= o - 1; a ^= row[k]; }
        row[NIN + j] = a & P->cmtab[mask[j] >> 1];
    }
    int np = 0, pidx[48];
    for (int k = 0; k < NIN + G; k++) {
        uint64_t u = row[k];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            uint64_t p = piv[h];
            if (p) u ^= p;
            else { piv[h] = u; pidx[np++] = h; break; }
        }
    }
    uint64_t res[MAXOUT];
    for (int i = 0; i < nout; i++) {
        uint64_t u = P->T[i];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            uint64_t p = piv[h];
            if (!p) break;
            u ^= p;
        }
        res[i] = u;
    }
    int nb = 0;
    for (int i = 0; i < nout; i++) {
        uint64_t u = res[i];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            if (!piv[h]) { piv[h] = u; pidx[np++] = h; nb++; break; }
            u ^= piv[h];
        }
    }
    for (int i = 0; i < np; i++) piv[pidx[i]] = 0;
    return nb;
}

/* ---------------- global bookkeeping ---------------- */
static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static volatile int g_stop = 0;
static int g_found[2] = {0, 0};
static volatile int g_bestE[2] = {1000000000, 1000000000};
static uint16_t g_bmask[2][MAXG];
static uint32_t g_bop[2][MAXG];
static int g_bG[2] = {13, 14};
static uint32_t g_bpoly[2] = {0x58d, 0};

static volatile long g_evals[4] = {0, 0, 0, 0};
static volatile int g_kind_now[4] = {0, 0, 1, 1};
static volatile int g_best_now[4] = {1000000000, 1000000000, 1000000000, 1000000000};
static volatile int g_restarts[4] = {0, 0, 0, 0};
static volatile int g_sols[4] = {0, 0, 0, 0};
static volatile int g_poly_now[4] = {0x58d, 0, 0, 0};
static double g_t0 = 0.0, g_limit = 900.0;

static const char *kind_name(int k) { return k == 0 ? "invnorm" : "fwdeven"; }

static int buf_add(char *b, int off, int cap, const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    int w = vsnprintf(b + off, (size_t)(cap - off), fmt, ap);
    va_end(ap);
    if (w < 0) return off;
    if (off + w >= cap) return cap - 1;
    return off + w;
}

static void emit_solution_tag(const char *tag, const Prob *P, const uint16_t *mask,
                              const uint32_t *op, int E, int tid)
{
    static char buf[8192];
    int n = 0, cap = (int)sizeof buf;
    n = buf_add(buf, n, cap, "%s {\"kind\":\"%s\",\"G\":%d,\"poly\":",
                tag, kind_name(P->kind), P->G);
    if (P->kind == 0) n = buf_add(buf, n, cap, "\"0x%x\"", P->poly);
    else              n = buf_add(buf, n, cap, "null");
    n = buf_add(buf, n, cap, ",\"masks\":[");
    for (int j = 0; j < P->G; j++) n = buf_add(buf, n, cap, "%s%d", j ? "," : "", (int)mask[j]);
    n = buf_add(buf, n, cap, "],\"ops\":[");
    for (int j = 0; j < P->G; j++) n = buf_add(buf, n, cap, "%s%u", j ? "," : "", op[j]);
    n = buf_add(buf, n, cap,
                "],\"energy\":%d,\"thread\":%d,\"t\":%.3f}\n",
                E, tid, now_s() - g_t0);
    fputs(buf, stdout);
    fflush(stdout);
}

static void record_if_best(const Prob *P, const uint16_t *mask, const uint32_t *op,
                           Met M, int tid, Scratch *S)
{
    int k = P->kind;
    if (M.E >= g_bestE[k]) { if (M.E < g_best_now[tid]) g_best_now[tid] = M.E; return; }
    int w = weak_metrics(P, op, mask, S);
    pthread_mutex_lock(&g_mtx);
    if (M.E < g_bestE[k]) {
        g_bestE[k] = M.E;
        g_bG[k] = P->G;
        g_bpoly[k] = P->poly;
        memcpy(g_bmask[k], mask, (size_t)P->G * sizeof(uint16_t));
        memcpy(g_bop[k], op, (size_t)P->G * sizeof(uint32_t));
        g_best_now[tid] = M.E;
        printf("[%8.2fs] new best %-7s E=%d (erank=%d badc=%d bite=%d weak_rank=%d) G=%d poly=0x%x tid=%d\n",
               now_s() - g_t0, kind_name(k), M.E, M.erank, M.badc, M.bite, w, P->G, P->poly, tid);
        fflush(stdout);
        if (w == 0) {
            printf("[%8.2fs] *** WEAK-EXACT (physical payload certificate) %s G=%d poly=0x%x ***\n",
                   now_s() - g_t0, kind_name(k), P->G, P->poly);
            fflush(stdout);
            emit_solution_tag("WEAK_SOLUTION", P, mask, op, M.E, tid);
        }
    }
    pthread_mutex_unlock(&g_mtx);
}

static void record_solution(const Prob *P, const uint16_t *mask, const uint32_t *op, int tid)
{
    pthread_mutex_lock(&g_mtx);
    int k = P->kind;
    int first = !g_found[k];
    g_found[k] = 1;
    g_sols[tid]++;
    if (first) {
        printf("[%8.2fs] *** EXACT SOLUTION kind=%s G=%d poly=0x%x tid=%d ***\n",
               now_s() - g_t0, kind_name(k), P->G, P->poly, tid);
        fflush(stdout);
    }
    emit_solution_tag("SOLUTION", P, mask, op, 0, tid);
    pthread_mutex_unlock(&g_mtx);
}

/* ---------------- gates / moves ---------------- */
static const uint16_t PART_M[13] = {292, 1462, 1170, 682, 682, 1228, 1638,
                                    924, 346, 198, 726, 396, 330};
static const uint32_t PART_O[13] = {731, 1901, 2779, 819, 204, 24917, 25258,
                                    594, 396, 262441, 655459, 1835173, 918296};
static const uint16_t EVEN_M[14] = {156, 236, 426, 430, 886, 970, 1030, 1030,
                                    1206, 1372, 1554, 1580, 1658, 1754};

static void rand_gate(const Prob *P, int j, uint16_t *mask, uint32_t *op, Rng *rng, int wide)
{
    (void)P;
    int nb = NIN + j;
    int bits = wide ? (2 + (int)rng_below(rng, 9)) : (1 + (int)rng_below(rng, 6));
    int mm = 0;
    for (int t = 0; t < bits; t++) mm |= 1 << (1 + (int)rng_below(rng, 10));
    mask[j] = (uint16_t)mm;
    uint32_t o = 0;
    int k = 1 + (int)rng_below(rng, 3);
    for (int t = 0; t < k; t++) o |= 1u << rng_below(rng, (uint32_t)nb);
    if (!o) o = 1u << rng_below(rng, (uint32_t)nb);
    op[j] = o;
}

static void apply_swap(uint32_t *op, uint16_t *mask, int G, int j)
{
    int b0 = NIN + j, b1 = b0 + 1;
    for (int p = j + 2; p < G; p++) {
        uint32_t x = op[p];
        uint32_t x0 = (x >> b0) & 1u, x1 = (x >> b1) & 1u;
        if (x0 != x1) op[p] = x ^ (1u << b0) ^ (1u << b1);
    }
    uint32_t nop0 = op[j + 1] & ((1u << b0) - 1u);
    uint16_t nm0 = mask[j + 1];
    uint32_t nop1 = op[j];
    uint16_t nm1 = mask[j];
    if (!nop0) nop0 = 1u;
    op[j] = nop0; mask[j] = nm0;
    op[j + 1] = nop1; mask[j + 1] = nm1;
}

static void do_move(const Prob *P, uint32_t *op, uint16_t *mask, Rng *rng, int allow_mask)
{
    int G = P->G;
    int j = (int)rng_below(rng, (uint32_t)G);
    int nb = NIN + j;
    uint32_t r = rng_below(rng, 100);
    if (r < 30) {
        int b = (int)rng_below(rng, (uint32_t)nb);
        op[j] ^= 1u << b;
        if (!op[j]) op[j] ^= 1u << ((b + 1) % nb);
    } else if (r < 48) {
        int b1 = (int)rng_below(rng, (uint32_t)nb);
        int b2 = (int)rng_below(rng, (uint32_t)nb);
        op[j] ^= (1u << b1) | (1u << b2);
        if (!op[j]) op[j] = 1u << b1;
    } else if (r < 64) {
        uint32_t o = 0;
        int k = 1 + (int)rng_below(rng, 3);
        for (int t = 0; t < k; t++) o |= 1u << rng_below(rng, (uint32_t)nb);
        if (!o) o = 1u << rng_below(rng, (uint32_t)nb);
        op[j] = o;
    } else if (r < 86 && allow_mask) {
        int e = 1 + (int)rng_below(rng, 10);
        mask[j] ^= (uint16_t)(1 << e);
        if (!mask[j]) mask[j] ^= (uint16_t)(1 << (1 + (int)rng_below(rng, 10)));
    } else if (r < 95) {
        apply_swap(op, mask, G, j < G - 1 ? j : j - 1);
    } else {
        for (int p = j; p < G - 1; p++) apply_swap(op, mask, G, p);
    }
}

static void do_kick(const Prob *P, uint32_t *op, uint16_t *mask, Rng *rng)
{
    int G = P->G;
    int k = 1 + (int)rng_below(rng, 3);
    for (int t = 0; t < k; t++) {
        int j = (int)rng_below(rng, (uint32_t)G);
        rand_gate(P, j, mask, op, rng, 1);
    }
}

/* ---------------- wraps divisible by (t+1)^2 = 5 ---------------- */
static int vrank64(const uint64_t *v, int n)
{
    uint64_t piv[64];
    int np = 0;
    memset(piv, 0, sizeof piv);
    for (int i = 0; i < n; i++) {
        uint64_t u = v[i];
        while (u) {
            int h = 63 - __builtin_clzll(u);
            if (!piv[h]) { piv[h] = u; np++; break; }
            u ^= piv[h];
        }
    }
    return np;
}

static int g_wraps[128];
static int g_nwraps = 0;

static void build_wraps(void)
{
    int n = 0;
    for (int p8 = 0; p8 < 128; p8++) {
        uint32_t p = (1u << 8) | ((uint32_t)p8 << 1) | 1u;
        uint32_t w = p ^ (p << 2);
        g_wraps[n++] = (int)w;
    }
    g_nwraps = n;
    int score[128];
    for (int i = 0; i < n; i++) {
        Prob P;
        build_prob(&P, 0, (uint32_t)g_wraps[i], 13);
        uint64_t all[MAXOUT + NIN];
        for (int t = 0; t < NIN; t++) all[t] = P.X[t];
        for (int t = 0; t < P.nout; t++) all[NIN + t] = P.T[t];
        score[i] = 4 * vrank64(P.X, NIN) + 2 * vrank64(P.T, P.nout)
                 + vrank64(all, NIN + P.nout);
    }
    for (int i = 0; i < n; i++) {
        int bi = i;
        for (int k = i + 1; k < n; k++) if (score[k] > score[bi]) bi = k;
        if (bi != i) {
            int tmp = score[i]; score[i] = score[bi]; score[bi] = tmp;
            tmp = g_wraps[i]; g_wraps[i] = g_wraps[bi]; g_wraps[bi] = tmp;
        }
    }
    /* keep the two published wraps at the front of the rotation */
    for (int k = 0; k < n; k++) {
        if (g_wraps[k] == 0x58d || g_wraps[k] == 0x401) {
            int v = g_wraps[k];
            for (int q = k; q > 0; q--) g_wraps[q] = g_wraps[q - 1];
            g_wraps[0] = v;
        }
    }
}

/* ---------------- worker ---------------- */
typedef struct {
    int tid;
    int kind;
    int fixmask;
    uint64_t seed;
} Task;

typedef struct {
    int tid, kind, fixmask;
    Rng rng;
    Prob P;
    Scratch S;
    uint32_t op[NREP][MAXG];
    uint16_t mask[NREP][MAXG];
    int E[NREP];
    float tab[NREP][MAXD];
    int wi;
} Ctx;

static const double g_temps[NREP] = {0.05, 0.6, 1.5, 4.0, 10.0, 25.0, 60.0, 150.0};

static void build_tab(Ctx *c)
{
    for (int r = 0; r < NREP; r++) {
        double t = g_temps[r];
        for (int d = 0; d < MAXD; d++)
            c->tab[r][d] = (float)exp(-(double)d / t);
    }
}

static void init_rep(Ctx *c, int r, int mode, int strength)
{
    Prob *P = &c->P;
    int G = P->G;
    for (int j = 0; j < G; j++) {
        if (P->kind == 0) { c->mask[r][j] = PART_M[j]; c->op[r][j] = PART_O[j]; }
        else {
            c->mask[r][j] = EVEN_M[j];
            int nb = NIN + j;
            uint32_t o = 0;
            int k = 1 + (int)rng_below(&c->rng, 2);
            for (int t = 0; t < k; t++) o |= 1u << rng_below(&c->rng, (uint32_t)nb);
            c->op[r][j] = o ? o : 1u;
        }
    }
    if (mode == 2) {
        for (int j = 0; j < G; j++) rand_gate(P, j, &c->mask[r][j], &c->op[r][j], &c->rng, 1);
    } else if (mode == 1) {
        for (int t = 0; t < strength; t++)
            do_move(P, c->op[r], c->mask[r], &c->rng, !c->fixmask);
    }
    if (c->fixmask) {
        for (int j = 0; j < G; j++) c->mask[r][j] = EVEN_M[j];
        if (P->kind == 0)
            for (int j = 0; j < G; j++) c->mask[r][j] = PART_M[j];
    }
    Met M = eval_m(P, c->op[r], c->mask[r], &c->S);
    c->E[r] = M.E;
}

/* coordinate-descent warm start: for every gate try every small class mask
 * against every single-bit operand and keep the best (energy never rises). */
static void greedy_refine(Ctx *c, int r, int passes, int levels)
{
    Prob *P = &c->P;
    int G = P->G;
    for (int pass = 0; pass < passes; pass++) {
        for (int j = 0; j < G; j++) {
            int nb = NIN + j;
            int bestE = c->E[r];
            uint16_t bm = c->mask[r][j];
            uint32_t bo = c->op[r][j];
            uint16_t ms[176];
            int nm = 0;
            if (c->fixmask) {
                ms[nm++] = EVEN_M[j];
            } else {
                for (int a = 1; a <= 10; a++) ms[nm++] = (uint16_t)(1 << a);
                if (levels >= 2)
                    for (int a = 1; a <= 10; a++)
                        for (int b = a + 1; b <= 10; b++)
                            ms[nm++] = (uint16_t)((1 << a) | (1 << b));
                if (levels >= 3)
                    for (int a = 1; a <= 10; a++)
                        for (int b = a + 1; b <= 10; b++)
                            for (int d = b + 1; d <= 10; d++)
                                ms[nm++] = (uint16_t)((1 << a) | (1 << b) | (1 << d));
            }
            for (int k = 0; k < nm; k++) {
                c->mask[r][j] = ms[k];
                for (int bit = 0; bit < nb; bit++) {
                    uint32_t o = 1u << bit;
                    c->op[r][j] = o;
                    Met M = eval_m(P, c->op[r], c->mask[r], &c->S);
                    if (M.E < bestE) { bestE = M.E; bm = ms[k]; bo = o; }
                }
            }
            c->mask[r][j] = bm;
            c->op[r][j] = bo;
            c->E[r] = bestE;
        }
    }
}

static void init_all(Ctx *c, int hard)
{
    for (int r = 0; r < NREP; r++) {
        int mode, strength = 0;
        if (hard == 0) {
            if (c->P.kind == 1) mode = 1;         /* EVEN_14 masks, random ops */
            else if (r == 0) mode = 0;
            else mode = 1, strength = 1 + r;
        } else {
            if (r == 0 && g_bestE[c->P.kind] < 1000000) {
                /* restart from the incumbent best with a strong kick */
                pthread_mutex_lock(&g_mtx);
                int G = g_bG[c->P.kind];
                for (int j = 0; j < G && j < c->P.G; j++) {
                    c->mask[r][j] = g_bmask[c->P.kind][j];
                    c->op[r][j] = g_bop[c->P.kind][j];
                }
                pthread_mutex_unlock(&g_mtx);
                Met M = eval_m(&c->P, c->op[r], c->mask[r], &c->S);
                c->E[r] = M.E;
                do_kick(&c->P, c->op[r], c->mask[r], &c->rng);
                M = eval_m(&c->P, c->op[r], c->mask[r], &c->S);
                c->E[r] = M.E;
                continue;
            }
            mode = (rng_below(&c->rng, 2) == 0) ? 1 : 2;
            strength = 2 + (int)rng_below(&c->rng, 8);
        }
        init_rep(c, r, mode, strength);
    }
    if (hard == 0) {
        for (int r = 0; r < NREP; r++) greedy_refine(c, r, 1, 2);
    } else {
        for (int r = 1; r < NREP; r++) greedy_refine(c, r, 1, 1);
    }
}

static void hard_switch(Ctx *c, int kind)
{
    c->kind = kind;
    uint32_t poly = 0;
    if (kind == 0) poly = (c->tid == 1) ? (uint32_t)g_wraps[c->wi % g_nwraps] : 0x58d;
    build_prob(&c->P, kind, poly, kind == 0 ? 13 : 14);
    scratch_init(&c->S, &c->P);
    g_kind_now[c->tid] = kind;
    g_poly_now[c->tid] = (int)poly;
}

static void *worker(void *arg)
{
    Task *T = (Task *)arg;
    Ctx *c = (Ctx *)calloc(1, sizeof(Ctx));
    if (!c) return NULL;
    c->tid = T->tid; c->kind = T->kind; c->fixmask = T->fixmask;
    rng_seed(&c->rng, T->seed);

    hard_switch(c, T->kind);
    build_tab(c);
    init_all(c, 0);

    int round = 0, last_imp_round = 0;
    int rep_best[NREP], rep_imp[NREP], thread_best = 1000000000;
    for (int r = 0; r < NREP; r++) { rep_best[r] = c->E[r]; rep_imp[r] = 0; }
    for (int r = 0; r < NREP; r++) if (c->E[r] < thread_best) thread_best = c->E[r];

    double last_poly_switch = now_s();
    const int STEPS = 3500;

    while (!g_stop) {
        double now = now_s();
        if (now - g_t0 >= g_limit) break;

        /* thread 1: rotate the wrap polynomial every 60 s */
        if (c->tid == 1 && c->kind == 0 && now - last_poly_switch > 60.0) {
            last_poly_switch = now;
            c->wi++;
            uint32_t poly = (uint32_t)g_wraps[c->wi % g_nwraps];
            build_prob(&c->P, 0, poly, 13);
            scratch_init(&c->S, &c->P);
            g_poly_now[c->tid] = (int)poly;
            init_all(c, 0);
            for (int r = 0; r < NREP; r++) { rep_best[r] = c->E[r]; rep_imp[r] = round; }
            continue;
        }

        /* kind re-assignment: if my lane is solved, help the other one */
        int want = c->kind;
        if (g_found[c->kind] && !g_found[1 - c->kind]) want = 1 - c->kind;
        if (want != c->kind) {
            hard_switch(c, want);
            init_all(c, 1);
            for (int r = 0; r < NREP; r++) { rep_best[r] = c->E[r]; rep_imp[r] = round; }
            g_restarts[c->tid]++;
            last_poly_switch = now_s();
            continue;
        }

        for (int r = 0; r < NREP; r++) {
            uint32_t to[MAXG];
            uint16_t tm[MAXG];
            int cur = c->E[r];
            for (int st = 0; st < STEPS; st++) {
                memcpy(to, c->op[r], sizeof to);
                memcpy(tm, c->mask[r], sizeof tm);
                do_move(&c->P, to, tm, &c->rng, !c->fixmask);
                Met M = eval_m(&c->P, to, tm, &c->S);
                int dE = M.E - cur;
                int acc = (dE <= 0);
                if (!acc && dE < MAXD) acc = (rng_d(&c->rng) < (double)c->tab[r][dE]);
                if (acc) {
                    memcpy(c->op[r], to, sizeof to);
                    memcpy(c->mask[r], tm, sizeof tm);
                    cur = M.E;
                    c->E[r] = M.E;
                }
                if (M.E < g_bestE[c->P.kind]) record_if_best(&c->P, tm, to, M, c->tid, &c->S);
                if (M.erank <= 1 && M.badc <= 12 && ((st & 63) == 0)) {
                    uint32_t co[MAXG];
                    uint16_t cma[MAXG];
                    memcpy(co, to, sizeof co);
                    memcpy(cma, tm, sizeof cma);
                    int e2 = -1;
                    if (try_complete(&c->P, co, cma, &c->S, &e2) && e2 == 0)
                        record_solution(&c->P, cma, co, c->tid);
                }
                if (M.erank <= 2 && M.badc <= 14 && ((st & 255) == 0)) {
                    uint32_t co[MAXG];
                    uint16_t cma[MAXG];
                    memcpy(co, to, sizeof co);
                    memcpy(cma, tm, sizeof cma);
                    int e2 = -1;
                    if (try_complete2(&c->P, co, cma, &c->S, &e2) && e2 == 0)
                        record_solution(&c->P, cma, co, c->tid);
                }
            }
            g_evals[c->tid] += STEPS;
        }

        /* parallel tempering replica exchange */
        for (int r = 0; r < NREP - 1; r++) {
            int doit = ((r % 2) == 0) || (rng_d(&c->rng) < 0.5);
            if (!doit) continue;
            int a = r, b = r + 1;
            double d = (1.0 / g_temps[a] - 1.0 / g_temps[b]) * (double)(c->E[a] - c->E[b]);
            if (d > 0.0 || rng_d(&c->rng) < exp(d)) {
                uint32_t to[MAXG];
                uint16_t tm[MAXG];
                int te = c->E[a];
                memcpy(to, c->op[a], sizeof to); memcpy(tm, c->mask[a], sizeof tm);
                memcpy(c->op[a], c->op[b], sizeof to); memcpy(c->mask[a], c->mask[b], sizeof tm);
                c->E[a] = c->E[b];
                memcpy(c->op[b], to, sizeof to); memcpy(c->mask[b], tm, sizeof tm);
                c->E[b] = te;
            }
        }

        round++;
        for (int r = 0; r < NREP; r++) {
            if (c->E[r] < rep_best[r]) { rep_best[r] = c->E[r]; rep_imp[r] = round; }
        }
        int tbest = c->E[0];
        for (int r = 1; r < NREP; r++) if (c->E[r] < tbest) tbest = c->E[r];
        if (tbest < thread_best) { thread_best = tbest; last_imp_round = round; }

        if (round - last_imp_round > 220) {
            init_all(c, 1);
            for (int r = 0; r < NREP; r++) { rep_best[r] = c->E[r]; rep_imp[r] = round; }
            last_imp_round = round;
            g_restarts[c->tid]++;
            continue;
        }
        for (int r = 0; r < NREP; r++) {
            if (round - rep_imp[r] > 30) {
                do_kick(&c->P, c->op[r], c->mask[r], &c->rng);
                Met M = eval_m(&c->P, c->op[r], c->mask[r], &c->S);
                c->E[r] = M.E;
                rep_best[r] = M.E; rep_imp[r] = round;
            }
        }
    }
    free(c);
    return NULL;
}

/* ---------------- progress / final ---------------- */
static void print_progress(void)
{
    double el = now_s() - g_t0;
    long ev = 0;
    for (int i = 0; i < 4; i++) ev += g_evals[i];
    printf("[%7.1fs] evals=%ld (%.2fM/s) bestA=%d bestB=%d | "
           "t0 %s E=%d | t1 %s w=0x%x E=%d | t2 %s E=%d | t3 %s E=%d | found=%d%d\n",
           el, ev, ev / (el > 1e-9 ? el : 1.0) / 1e6,
           g_bestE[0], g_bestE[1],
           kind_name(g_kind_now[0]), g_best_now[0],
           kind_name(g_kind_now[1]), g_poly_now[1], g_best_now[1],
           kind_name(g_kind_now[2]), g_best_now[2],
           kind_name(g_kind_now[3]), g_best_now[3],
           g_found[0], g_found[1]);
    fflush(stdout);
}

static void print_final(void)
{
    long ev = 0;
    for (int i = 0; i < 4; i++) ev += g_evals[i];
    printf("FINAL {");
    /* poly is 0 for lane b, so the shared prefix above is handled here */
    printf("\"a\":{\"E\":%d,\"G\":%d,\"poly\":\"0x%x\",\"kind\":\"invnorm\",\"masks\":[",
           g_bestE[0], g_bG[0], g_bpoly[0]);
    for (int j = 0; j < g_bG[0]; j++) printf("%s%d", j ? "," : "", (int)g_bmask[0][j]);
    printf("],\"ops\":[");
    for (int j = 0; j < g_bG[0]; j++) printf("%s%u", j ? "," : "", g_bop[0][j]);
    printf("]},\"b\":{\"E\":%d,\"G\":%d,\"poly\":null,\"kind\":\"fwdeven\",\"masks\":[",
           g_bestE[1], g_bG[1]);
    for (int j = 0; j < g_bG[1]; j++) printf("%s%d", j ? "," : "", (int)g_bmask[1][j]);
    printf("],\"ops\":[");
    for (int j = 0; j < g_bG[1]; j++) printf("%s%u", j ? "," : "", g_bop[1][j]);
    printf("]},\"evals\":%ld,\"elapsed\":%.1f,\"found_a\":%d,\"found_b\":%d,"
           "\"restarts\":[%d,%d,%d,%d],\"sol_events\":[%d,%d,%d,%d]}\n",
           ev, now_s() - g_t0, g_found[0], g_found[1],
           g_restarts[0], g_restarts[1], g_restarts[2], g_restarts[3],
           g_sols[0], g_sols[1], g_sols[2], g_sols[3]);
    fflush(stdout);
}

/* ---------------- selftest ---------------- */
static int selftest(void)
{
    Prob P;
    build_prob(&P, 0, 0x58d, 13);
    Scratch S;
    scratch_init(&S, &P);
    uint16_t mask[13];
    uint32_t op[13];
    for (int j = 0; j < 13; j++) { mask[j] = PART_M[j]; op[j] = PART_O[j]; }
    Met M = eval_m(&P, op, mask, &S);
    printf("PARTIAL 0x58d: v_rank=%d err_rank=%d bad_cols=%d bit_errs=%d E=%d\n",
           M.vrank, M.erank, M.badc, M.bite, M.E);
    if (!(M.vrank == 13 && M.erank == 1 && M.badc == 2 && M.bite == 12)) {
        printf("SANITY FAIL\n");
        return 1;
    }
    printf("SANITY OK\n");

    int wm = weak_metrics(&P, op, mask, &S);
    printf("PARTIAL 0x58d physical (weak) residual rank = %d\n", wm);

    uint32_t o4[13];
    uint16_t m4[13];
    int e4 = -1;
    memcpy(o4, op, sizeof o4); memcpy(m4, mask, sizeof m4);
    int h4 = try_complete(&P, o4, m4, &S, &e4);
    printf("one-gate completion probe on PARTIAL: hit=%d E=%d\n", h4, e4);
    memcpy(o4, op, sizeof o4); memcpy(m4, mask, sizeof m4);
    e4 = -1;
    h4 = try_complete2(&P, o4, m4, &S, &e4);
    printf("two-gate completion probe on PARTIAL: hit=%d E=%d\n", h4, e4);

    Rng rng;
    rng_seed(&rng, 12345);
    double t0 = now_s();
    long acc = 0;
    for (int it = 0; it < 1000; it++) {
        uint32_t o2[13];
        uint16_t m2[13];
        memcpy(o2, op, sizeof o2);
        memcpy(m2, mask, sizeof m2);
        int j = (int)rng_below(&rng, 13);
        o2[j] ^= 1u << rng_below(&rng, (uint32_t)(NIN + j));
        if (!o2[j]) o2[j] = 1u;
        Met M2 = eval_m(&P, o2, m2, &S);
        acc += M2.E;
    }
    double dt = now_s() - t0;
    printf("1000 evals in %.4f s (%.2f M/s single thread) checksum=%ld\n",
           dt, 1000.0 / (dt > 1e-9 ? dt : 1e-9) / 1e6, acc);

    Prob Q;
    build_prob(&Q, 1, 0, 14);
    Scratch S2;
    scratch_init(&S2, &Q);
    uint16_t m3[14];
    uint32_t o3[14];
    for (int j = 0; j < 14; j++) { m3[j] = EVEN_M[j]; o3[j] = 1u << (j % 10); }
    Met M3 = eval_m(&Q, o3, m3, &S2);
    printf("B EVEN14 seed: v_rank=%d err_rank=%d bad_cols=%d bit_errs=%d E=%d\n",
           M3.vrank, M3.erank, M3.badc, M3.bite, M3.E);

    build_wraps();
    printf("wraps divisible by 5: %d (first 0x%x second 0x%x)\n",
           g_nwraps, g_wraps[0], g_wraps[1]);
    printf("SELFTEST DONE\n");
    return 0;
}

/* ---------------- main ---------------- */
int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "selftest") == 0) return selftest();

    g_t0 = now_s();
    g_limit = (argc > 1) ? atof(argv[1]) : 900.0;
    printf("=== norm13/14 C search kernel : limit %.0fs, 4 threads x %d replicas ===\n",
           g_limit, NREP);
    build_wraps();
    printf("wraps divisible by (t+1)^2: %d\n", g_nwraps);
    fflush(stdout);

    pthread_t th[4];
    Task tk[4];
    for (int i = 0; i < 4; i++) {
        tk[i].tid = i;
        tk[i].kind = (i < 2) ? 0 : 1;
        tk[i].fixmask = (i == 2);
        tk[i].seed = 0x1234567890ABCDEFULL
                   ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL)
                   ^ (uint64_t)(now_s() * 1e6);
        tk[i].seed ^= (uint64_t)getpid() << 32;
        pthread_create(&th[i], NULL, worker, &tk[i]);
    }

    double next_prog = 15.0;
    while (1) {
        if (now_s() - g_t0 >= g_limit) break;
        if (g_found[0] && g_found[1]) break;
        usleep(200000);
        double el = now_s() - g_t0;
        if (el >= next_prog) { next_prog += 30.0; print_progress(); }
    }
    g_stop = 1;
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    print_final();
    return 0;
}
'''


# --------------------------------------------------------------------------
# pure-python independent verification
# --------------------------------------------------------------------------
def poly_rem(v, p):
    while v and v.bit_length() >= p.bit_length():
        v ^= p << (v.bit_length() - p.bit_length())
    return v


def build_cols(kind, poly):
    cols, cm = [], [0] * 11
    for e in range(1, 11):
        for b in range(min(9, 10 - e) + 1):
            ci = len(cols)
            if kind == "invnorm":
                x = poly_rem((1 << b) << e, poly)
                y = 1 << b
                nout = 10
            else:
                x = 1 << b
                y = 1 << (b + e)
                nout = 11
            cols.append((e, x, y))
            cm[e] |= 1 << ci
    assert len(cols) == 55, len(cols)
    return cols, cm, nout


def emask_of(mask, cm):
    r = 0
    for e in range(11):
        if (mask >> e) & 1:
            r |= cm[e]
    return r


def verify_solution(sol):
    """Recompute the 55-column rank certificate and run all 3,070 payloads."""
    kind = sol["kind"]
    G = int(sol["G"])
    masks = [int(x) for x in sol["masks"]]
    ops = [int(x) for x in sol["ops"]]
    poly = int(sol["poly"], 16) if sol.get("poly") else None
    if len(masks) != G or len(ops) != G:
        return {"ok": False, "reason": "length mismatch"}
    if any(m <= 0 or (m & 1) for m in masks):
        return {"ok": False, "reason": "mask has e=0 bit or is zero"}
    if any((o <= 0) or (o >= (1 << (10 + j))) for j, o in enumerate(ops)):
        return {"ok": False, "reason": "op out of range"}
    if kind == "invnorm" and not poly:
        return {"ok": False, "reason": "missing poly"}

    cols, cm, nout = build_cols(kind, poly)
    X = [0] * 10
    T = [0] * nout
    for ci, (e, x, y) in enumerate(cols):
        for i in range(10):
            if (x >> i) & 1:
                X[i] |= 1 << ci
        for i in range(nout):
            if ((y ^ x) >> i) & 1:
                T[i] |= 1 << ci

    rows = X[:]
    V = []
    for j in range(G):
        a = 0
        for k in range(10 + j):
            if (ops[j] >> k) & 1:
                a ^= rows[k]
        v = a & emask_of(masks[j], cm)
        V.append(v)
        rows.append(v)

    # strong certificate: reduce T only against span(V)
    pivv = {}
    for j, v in enumerate(V):
        u, c = v, 1 << j
        while u:
            h = u.bit_length() - 1
            if h in pivv:
                u ^= pivv[h][0]
                c ^= pivv[h][1]
            else:
                pivv[h] = (u, c)
                break
    strong = True
    for i in range(nout):
        u = T[i]
        while u:
            h = u.bit_length() - 1
            if h not in pivv:
                strong = False
                break
            u ^= pivv[h][0]
        if not strong:
            break

    # physical certificate: y_i inside span(X, V); output mask over all rows
    piv = {}
    for k, v in enumerate(rows):
        u, c = v, 1 << k
        while u:
            h = u.bit_length() - 1
            if h in piv:
                u ^= piv[h][0]
                c ^= piv[h][1]
            else:
                piv[h] = (u, c)
                break

    out_masks = []
    for i in range(nout):
        u, c = T[i], 0
        while u:
            h = u.bit_length() - 1
            if h not in piv:
                return {"ok": False, "reason": "T[%d] outside span (bit %d)" % (i, h)}
            u ^= piv[h][0]
            c ^= piv[h][1]
        out_masks.append(c ^ (1 << i))   # y_i = T_i + x_i

    npay = 0
    for e in range(11):
        for y in range(1 << min(10, 11 - e)):
            if kind == "invnorm":
                x, tgt = poly_rem(y << e, poly), y
            else:
                x, tgt = y, y << e
            data = x
            for j in range(G):
                v = ((masks[j] >> e) & 1) & ((data & ops[j]).bit_count() & 1)
                data |= v << (10 + j)
            got = 0
            for r, m in enumerate(out_masks):
                got |= ((data & m).bit_count() & 1) << r
            if got != tgt:
                return {"ok": False, "reason": "payload e=%d y=%d got=%d want=%d" % (e, y, got, tgt)}
            npay += 1

    return {
        "ok": True,
        "payloads": npay,
        "G": G,
        "kind": kind,
        "poly": ("0x%x" % poly) if poly else None,
        "masks": masks,
        "ops": ops,
        "out_masks": out_masks,
        "certificate": "strong" if strong else "weak",
        "energy": 0 if strong else None,
        "erank": 0 if strong else None,
        "bad_cols": 0 if strong else None,
        "bit_errs": 0 if strong else None,
    }


# --------------------------------------------------------------------------
def compile_kernel():
    src = Path("/tmp/search.c")
    src.write_text(C_SRC)
    print("wrote %s (%d bytes)" % (src, len(C_SRC)), flush=True)
    builds = []
    for cc in ("gcc", "cc", "clang"):
        builds.append([cc, "-O3", "-march=native", "-pthread", "/tmp/search.c",
                       "-o", "/tmp/search", "-lm"])
        builds.append([cc, "-O3", "-pthread", "/tmp/search.c",
                       "-o", "/tmp/search", "-lm"])
    last = ""
    for cmd in builds:
        try:
            r = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            continue
        print("build %s -> rc=%d" % (" ".join(cmd[:4]), r.returncode), flush=True)
        if r.returncode == 0:
            if r.stderr.strip():
                print(r.stderr[-2000:], flush=True)
            return cmd
        last = r.stderr
        print(r.stderr[-2000:], flush=True)
    raise RuntimeError("no working C compiler; last error: " + last)


def main():
    try:
        cmd = compile_kernel()
    except Exception as exc:  # noqa: BLE001
        print("BUILD FAILED: %s" % exc, flush=True)
        out = WORK / "norm13_14_results.json"
        out.write_text(json.dumps({
            "kernel": "ccjjllt/qcc-inv-norm13-14-csearch-20261202",
            "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "error": "C build failed: %s" % exc,
            "solutions": [],
        }, indent=2))
        print("wrote %s" % out, flush=True)
        return 1
    print("running /tmp/search %d ..." % RUN_SECONDS, flush=True)

    proc = subprocess.Popen(
        ["/tmp/search", str(RUN_SECONDS)],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    lines, sols = [], []
    weak_sols = []
    hard_deadline = time.time() + RUN_SECONDS + 240
    try:
        for raw in proc.stdout:
            line = raw.rstrip("\n")
            if line:
                print(line, flush=True)
                lines.append(line)
                if line.startswith("SOLUTION "):
                    try:
                        sols.append(json.loads(line[9:]))
                    except Exception as exc:  # noqa: BLE001
                        print("bad SOLUTION json: %s" % exc, flush=True)
                elif line.startswith("WEAK_SOLUTION "):
                    try:
                        weak_sols.append(json.loads(line[14:]))
                    except Exception as exc:  # noqa: BLE001
                        print("bad WEAK_SOLUTION json: %s" % exc, flush=True)
            if time.time() > hard_deadline:
                print("hard deadline reached, killing search", flush=True)
                proc.kill()
                break
    finally:
        try:
            proc.wait(timeout=60)
        except Exception:  # noqa: BLE001
            proc.kill()

    final = None
    for line in reversed(lines):
        if line.startswith("FINAL "):
            try:
                final = json.loads(line[6:])
            except Exception as exc:  # noqa: BLE001
                print("bad FINAL json: %s" % exc, flush=True)
            break

    verified = [verify_solution(s) for s in sols]
    verified_weak = [verify_solution(s) for s in weak_sols]
    for v in verified + verified_weak:
        print("VERIFY %s" % json.dumps({k: v[k] for k in ("ok", "kind", "G", "poly")} |
                                       ({"payloads": v.get("payloads"),
                                         "certificate": v.get("certificate")} if v.get("ok") else
                                        {"reason": v.get("reason")})), flush=True)

    reported = {"a": None, "b": None}
    if final:
        for key, lane in (("a", "invnorm"), ("b", "fwdeven")):
            e = final.get(key)
            if not e:
                continue
            item = {
                "best_energy": e.get("E"),
                "G": e.get("G"),
                "kind": lane,
                "poly": e.get("poly"),
                "masks": e.get("masks"),
                "ops": e.get("ops"),
            }
            if e.get("E") is not None and e.get("E") < 1000000:
                item["best_certificate"] = verify_solution(
                    {"kind": lane, "G": e["G"], "poly": e.get("poly"),
                     "masks": e["masks"], "ops": e["ops"]})
            reported[key] = item

    results = {
        "kernel": "ccjjllt/qcc-inv-norm13-14-csearch-20261202",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_seconds": RUN_SECONDS,
        "build": cmd,
        "threads": 4,
        "replicas_per_thread": 8,
        "basis_columns": 55,
        "payloads": 3070,
        "energy_model": "E = 1000*err_rank + 50*bad_cols + bit_errs, E==0 exact",
        "invnorm_gates": 13,
        "fwdeven_gates": 14,
        "sanity": "PARTIAL/0x58d -> v_rank=13 err_rank=1 bad_cols=2 bit_errs=12",
        "solution_events": sols,
        "weak_solution_events": weak_sols,
        "verified_solutions": verified,
        "verified_weak_solutions": verified_weak,
        "best": reported,
        "final": final,
        "stdout_tail": lines[-200:],
    }
    out = WORK / "norm13_14_results.json"
    out.write_text(json.dumps(results, indent=2))
    print("wrote %s (%d bytes)" % (out, out.stat().st_size), flush=True)

    ok_count = sum(1 for v in verified if v.get("ok"))
    print("done: %d verified E==0 solution(s); bestA=%s bestB=%s; elapsed %.1fs"
          % (ok_count,
             (final or {}).get("a", {}).get("E"),
             (final or {}).get("b", {}).get("E"),
             time.time() - T0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
