#!/usr/bin/env python3
"""
Packer for Full-Circuit C99 Reverse-Time GF(2) Deferred Clifford Repayment Scanner
on invsqrt_joint_m8015625.kmx (39,473 lines, 36Q, 2,191 HMRs).

Produces a standalone Python script (with embedded zlib+b64 KMX + C99 source)
for Colab CPU execution (zero local heavy compute!).

Stages inside the generated script:
  Stage 0  : 64-input x 24-random-HMR exact safety map safe[cut][q] + end-state self-test.
  Stage 1  : Z-only reverse-time GF(2) scan (M=8,192, NW=128) on ALL costly HMRs + CCZs + calib.
  Stage 2A : Global Z+CZ reverse-time GF(2) scan (M=24,576, NW=384, MAX_RANK=20,000).
  Stage 2B : Exact sparse combination reconstruction for all Stage 2A hits (with comb[]).
  Stage 2L : Local-window Z+CZ scan (window +6,000 ops, M=8,192) for any unsolved target
             if global basis ever approached MAX_RANK.
  Stage 2.5: 1-CCZ + deferred Z+CZ (0.25 TE) check on unsolved high-TE targets (>= 1 CCX).
  Stage 3  : Exhaustive ALL-3,133,452-input C99 exact replay verification of EVERY hit!
"""
import base64
import json
import os
import sys
import zlib
from pathlib import Path

WORKTREE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = WORKTREE / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_SCRIPT = WORKTREE / "artifacts/20261203_deferred_scan/run_deferred_scan.py"

C_SOURCE = r'''
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define NQ 36
#define MAX_BITS 4096
#define MAX_COND 12

enum {
    OP_X = 0, OP_CX, OP_CCX, OP_SWAP, OP_CSWAP,
    OP_HMR, OP_Z, OP_CZ, OP_CCZ, OP_NEG, OP_ZPOW,
    OP_BINV, OP_BSTR0
};

typedef struct {
    int line_no;
    uint8_t kind;
    uint8_t q0, q1, q2;
    uint16_t b_out;
    uint8_t ncond;
    uint16_t cond[MAX_COND];
} Op;

typedef struct {
    int id;
    int t_op;        /* op index in [0..N-1] */
    int line_no;
    int kind;        /* 0 = HMR, 1 = CCZ */
    int q0, q1, q2;
    int bit_id;      /* HMR bit_id or -1 for CCZ */
    int n_ccx;
    int n_ccz;
    int is_calib;
    char label[64];
} Target;

typedef struct {
    int cut;         /* 0..N */
    int8_t qa, qb;   /* (-1,-1)=NEG, (a,-1)=Z qa, (a,b)=CZ qa qb */
} Source;

typedef struct {
    int cut;
    int8_t q;
    uint64_t *old_vec; /* points into undo_pool */
} UndoEntry;

static Op *OPS = NULL;
static int N_OPS = 0;
static Target *TARGETS = NULL;
static int N_TARGETS = 0;

static void load_binary(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror("fopen binary"); exit(1); }
    if (fread(&N_OPS, sizeof(int), 1, f) != 1) exit(2);
    OPS = (Op*)malloc((size_t)N_OPS * sizeof(Op));
    if (fread(OPS, sizeof(Op), (size_t)N_OPS, f) != (size_t)N_OPS) exit(3);
    if (fread(&N_TARGETS, sizeof(int), 1, f) != 1) exit(4);
    TARGETS = (Target*)malloc((size_t)N_TARGETS * sizeof(Target));
    if (fread(TARGETS, sizeof(Target), (size_t)N_TARGETS, f) != (size_t)N_TARGETS) exit(5);
    fclose(f);
}

static inline uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/* Generate M distinct STRATIFIED inputs across ALL 22 binary exponents!
   Includes x=1..min(511, M/2), then stratified quota per exponent band e=9..21! */
static void gen_inputs(int M, uint32_t *xs) {
    const uint32_t MAX_X = 3133452;
    uint8_t *used = (uint8_t*)calloc(MAX_X + 1, 1);
    int idx = 0;
    uint32_t small_lim = (M >= 1024) ? 511 : (uint32_t)(M / 4);
    for (uint32_t x = 1; x <= small_lim && idx < M; x++) {
        xs[idx++] = x;
        used[x] = 1;
    }
    uint64_t rng = 0x20261203cafebabeULL;
    /* Stratified sampling across every exponent band e=9..21 */
    int rem = M - idx;
    int per_band = rem / 14; /* 13 bands (e=9..21), leaving ~1/14 for uniform fill */
    for (int e = 9; e <= 21 && idx < M; e++) {
        uint32_t lo = 1U << e;
        uint32_t hi = (1U << (e + 1)) - 1U;
        if (hi > MAX_X) hi = MAX_X;
        uint32_t span = hi - lo + 1U;
        int want = per_band;
        if ((uint32_t)want >= span) {
            for (uint32_t x = lo; x <= hi && idx < M; x++) {
                if (!used[x]) { used[x] = 1; xs[idx++] = x; }
            }
        } else {
            int got = 0;
            while (got < want && idx < M) {
                uint32_t x = lo + (uint32_t)(splitmix64(&rng) % span);
                if (!used[x]) { used[x] = 1; xs[idx++] = x; got++; }
            }
        }
    }
    while (idx < M) {
        uint32_t x = 1 + (uint32_t)(splitmix64(&rng) % MAX_X);
        if (!used[x]) { used[x] = 1; xs[idx++] = x; }
    }
    free(used);
}

static inline int cond_active(const Op *op, const uint8_t *bits) {
    for (int c = 0; c < op->ncond; c++) {
        if (!bits[op->cond[c]]) return 0;
    }
    return 1;
}

/* ---------------- STAGE 0: Safety Map & Self-Test ---------------- */
static uint8_t *compute_safety_map(int n_rand) {
    uint32_t xs[64];
    gen_inputs(64, xs);
    uint64_t ref_init[NQ];
    memset(ref_init, 0, sizeof(ref_init));
    for (int i = 0; i < 64; i++) {
        uint32_t x = xs[i];
        for (int q = 0; q < 22; q++) {
            if ((x >> q) & 1U) ref_init[q] |= (1ULL << i);
        }
    }
    uint64_t (*ref_state)[NQ] = (uint64_t (*)[NQ])malloc((size_t)(N_OPS + 1) * sizeof(uint64_t[NQ]));
    uint8_t *safe = (uint8_t*)malloc((size_t)(N_OPS + 1) * NQ);
    memset(safe, 1, (size_t)(N_OPS + 1) * NQ);

    uint64_t Q[NQ];
    uint8_t bits[MAX_BITS];

    /* r = 0 canonical (all HMR outcomes = 0) */
    memcpy(Q, ref_init, sizeof(Q));
    memset(bits, 0, sizeof(bits));
    memcpy(ref_state[0], Q, sizeof(Q));
    for (int t = 0; t < N_OPS; t++) {
        const Op *op = &OPS[t];
        if (cond_active(op, bits)) {
            switch (op->kind) {
                case OP_X: Q[op->q0] ^= ~0ULL; break;
                case OP_CX: Q[op->q1] ^= Q[op->q0]; break;
                case OP_CCX: Q[op->q2] ^= (Q[op->q0] & Q[op->q1]); break;
                case OP_SWAP: { uint64_t tmp = Q[op->q0]; Q[op->q0] = Q[op->q1]; Q[op->q1] = tmp; break; }
                case OP_CSWAP: {
                    uint64_t m = Q[op->q0] & (Q[op->q1] ^ Q[op->q2]);
                    Q[op->q1] ^= m; Q[op->q2] ^= m; break;
                }
                case OP_HMR: Q[op->q0] = 0ULL; bits[op->b_out] = 0; break;
                case OP_BINV: bits[op->b_out] ^= 1; break;
                case OP_BSTR0: bits[op->b_out] = 0; break;
                default: break;
            }
        }
        memcpy(ref_state[t + 1], Q, sizeof(Q));
    }
    int end_err = 0;
    for (int q = 0; q < NQ; q++) if (Q[q] != ref_init[q]) end_err++;
    printf("[STAGE0] r=0 end-state qubit mismatches: %d / 36\n", end_err);
    if (end_err != 0) { fprintf(stderr, "FATAL: r=0 self-test failed!\n"); exit(10); }

    /* r = 1..n_rand random HMR outcomes */
    int rand_end_err = 0;
    for (int r = 1; r <= n_rand; r++) {
        uint64_t rng = 0xabcdef1234567890ULL ^ ((uint64_t)r * 0x9e3779b97f4a7c15ULL);
        memcpy(Q, ref_init, sizeof(Q));
        memset(bits, 0, sizeof(bits));
        for (int t = 0; t < N_OPS; t++) {
            const Op *op = &OPS[t];
            if (cond_active(op, bits)) {
                switch (op->kind) {
                    case OP_X: Q[op->q0] ^= ~0ULL; break;
                    case OP_CX: Q[op->q1] ^= Q[op->q0]; break;
                    case OP_CCX: Q[op->q2] ^= (Q[op->q0] & Q[op->q1]); break;
                    case OP_SWAP: { uint64_t tmp = Q[op->q0]; Q[op->q0] = Q[op->q1]; Q[op->q1] = tmp; break; }
                    case OP_CSWAP: {
                        uint64_t m = Q[op->q0] & (Q[op->q1] ^ Q[op->q2]);
                        Q[op->q1] ^= m; Q[op->q2] ^= m; break;
                    }
                    case OP_HMR: Q[op->q0] = 0ULL; bits[op->b_out] = (uint8_t)(splitmix64(&rng) & 1ULL); break;
                    case OP_BINV: bits[op->b_out] ^= 1; break;
                    case OP_BSTR0: bits[op->b_out] = 0; break;
                    default: break;
                }
            }
            uint8_t *srow = &safe[(size_t)(t + 1) * NQ];
            for (int q = 0; q < NQ; q++) {
                if (Q[q] != ref_state[t + 1][q]) srow[q] = 0;
            }
        }
        for (int q = 0; q < NQ; q++) if (Q[q] != ref_init[q]) rand_end_err++;
    }
    long safe_cnt = 0, total_cnt = (long)(N_OPS + 1) * NQ;
    for (long i = 0; i < total_cnt; i++) safe_cnt += safe[i];
    printf("[STAGE0] %d random HMR trials: end mismatches=%d, safe (cut,q)=%ld/%ld (%.2f%%)\n",
           n_rand, rand_end_err, safe_cnt, total_cnt, 100.0 * safe_cnt / total_cnt);
    fflush(stdout);
    free(ref_state);
    return safe;
}

/* ---------------- GF(2) Incremental Basis Engine ---------------- */
typedef struct {
    int nw;          /* number of uint64_t words = M/64 */
    int max_rank;
    int track_comb;
    int comb_words;  /* (max_rank + 63) / 64 */
    int rank;
    int capped;
    int *piv_row;    /* [nw*64], -1 if no pivot at bit p */
    uint64_t *basis; /* [max_rank * nw] */
    uint64_t *comb;  /* [max_rank * comb_words] if track_comb */
    Source *srcs;    /* [max_rank] */
} GF2Basis;

static GF2Basis *gf2_create(int nw, int max_rank, int track_comb) {
    GF2Basis *B = (GF2Basis*)calloc(1, sizeof(GF2Basis));
    B->nw = nw;
    B->max_rank = max_rank;
    B->track_comb = track_comb;
    B->comb_words = (max_rank + 63) / 64;
    B->rank = 0;
    B->capped = 0;
    B->piv_row = (int*)malloc((size_t)(nw * 64) * sizeof(int));
    for (int i = 0; i < nw * 64; i++) B->piv_row[i] = -1;
    B->basis = (uint64_t*)malloc((size_t)max_rank * nw * sizeof(uint64_t));
    if (track_comb) {
        B->comb = (uint64_t*)calloc((size_t)max_rank * B->comb_words, sizeof(uint64_t));
    }
    B->srcs = (Source*)malloc((size_t)max_rank * sizeof(Source));
    return B;
}

static void gf2_free(GF2Basis *B) {
    free(B->piv_row);
    free(B->basis);
    if (B->comb) free(B->comb);
    free(B->srcs);
    free(B);
}

/* Reduce v in-place; if track_comb & out_comb != NULL, accumulate combination mask.
   Returns first unreduced bit position, or -1 if v reduced completely to 0! */
static int gf2_reduce(const GF2Basis *B, uint64_t *v, uint64_t *out_comb) {
    const int nw = B->nw;
    const int cw = B->track_comb ? ((B->rank + 63) / 64) : 0;
    if (out_comb && B->track_comb) memset(out_comb, 0, (size_t)B->comb_words * sizeof(uint64_t));
    for (int w = 0; w < nw; w++) {
        uint64_t x = v[w];
        while (x) {
            int bit = (w << 6) + __builtin_ctzll(x);
            int r = B->piv_row[bit];
            if (r < 0) return bit;
            const uint64_t *brow = &B->basis[(size_t)r * nw];
            for (int k = w; k < nw; k++) v[k] ^= brow[k];
            if (out_comb && B->track_comb) {
                const uint64_t *crow = &B->comb[(size_t)r * B->comb_words];
                for (int k = 0; k < cw; k++) out_comb[k] ^= crow[k];
            }
            x = v[w];
        }
    }
    return -1;
}

/* Insert candidate v with source src. Returns 1 if inserted (rank++), 0 if dependent or capped. */
static int gf2_insert(GF2Basis *B, const uint64_t *v_in, Source src, uint64_t *tmp_v, uint64_t *tmp_c) {
    if (B->rank >= B->max_rank) { B->capped = 1; return 0; }
    memcpy(tmp_v, v_in, (size_t)B->nw * sizeof(uint64_t));
    int piv = gf2_reduce(B, tmp_v, B->track_comb ? tmp_c : NULL);
    if (piv < 0) return 0;
    int r = B->rank++;
    B->piv_row[piv] = r;
    B->srcs[r] = src;
    memcpy(&B->basis[(size_t)r * B->nw], tmp_v, (size_t)B->nw * sizeof(uint64_t));
    if (B->track_comb) {
        uint64_t *crow = &B->comb[(size_t)r * B->comb_words];
        memcpy(crow, tmp_c, (size_t)B->comb_words * sizeof(uint64_t));
        crow[r >> 6] |= (1ULL << (r & 63));
    }
    return 1;
}

/* ---------------- Forward Pass with Undo Log ---------------- */
typedef struct {
    int nw;
    uint64_t Q_end[NQ * 512]; /* sized up to NW <= 512 */
    uint64_t *target_vecs;    /* [N_TARGETS * nw] */
    uint8_t *target_valid;    /* [N_TARGETS] */
    UndoEntry *undos;
    int n_undos;
    int *op_undo_start;       /* [N_OPS + 1] */
    uint64_t *undo_pool;
} ForwardTrace;

static ForwardTrace *run_forward_trace(int nw, const uint32_t *xs, const uint8_t *safe) {
    ForwardTrace *tr = (ForwardTrace*)calloc(1, sizeof(ForwardTrace));
    tr->nw = nw;
    int M = nw * 64;
    uint64_t *Q = (uint64_t*)calloc((size_t)NQ * nw, sizeof(uint64_t));
    for (int i = 0; i < M; i++) {
        uint32_t x = xs[i];
        int w = i >> 6, b = i & 63;
        uint64_t m = 1ULL << b;
        for (int q = 0; q < 22; q++) {
            if ((x >> q) & 1U) Q[(size_t)q * nw + w] |= m;
        }
    }

    /* Map op_idx -> targets at that op_idx */
    int *t_head = (int*)malloc((size_t)N_OPS * sizeof(int));
    int *t_next = (int*)malloc((size_t)N_TARGETS * sizeof(int));
    for (int i = 0; i < N_OPS; i++) t_head[i] = -1;
    for (int k = 0; k < N_TARGETS; k++) {
        int t = TARGETS[k].t_op;
        t_next[k] = t_head[t];
        t_head[t] = k;
    }

    tr->target_vecs = (uint64_t*)calloc((size_t)N_TARGETS * nw, sizeof(uint64_t));
    tr->target_valid = (uint8_t*)calloc((size_t)N_TARGETS, 1);

    /* Count max possible undo entries (<= 2 per op) */
    int cap_undos = N_OPS + 10000;
    tr->undos = (UndoEntry*)malloc((size_t)cap_undos * sizeof(UndoEntry));
    tr->undo_pool = (uint64_t*)malloc((size_t)cap_undos * nw * sizeof(uint64_t));
    tr->op_undo_start = (int*)malloc((size_t)(N_OPS + 1) * sizeof(int));

    uint8_t bits[MAX_BITS];
    memset(bits, 0, sizeof(bits));

    int nu = 0;
    for (int t = 0; t < N_OPS; t++) {
        tr->op_undo_start[t] = nu;
        const Op *op = &OPS[t];
        int act = cond_active(op, bits);

        /* Capture any target located at op t BEFORE op t executes */
        for (int k = t_head[t]; k >= 0; k = t_next[k]) {
            const Target *tg = &TARGETS[k];
            uint64_t *dst = &tr->target_vecs[(size_t)k * nw];
            if (tg->kind == 0) { /* HMR */
                if (act) {
                    memcpy(dst, &Q[(size_t)tg->q0 * nw], (size_t)nw * sizeof(uint64_t));
                    tr->target_valid[k] = 1;
                }
            } else { /* CCZ: capture unconditionally if all 3 wires are SAFE at cut t */
                if (safe[(size_t)t * NQ + tg->q0] &&
                    safe[(size_t)t * NQ + tg->q1] &&
                    safe[(size_t)t * NQ + tg->q2]) {
                    const uint64_t *a = &Q[(size_t)tg->q0 * nw];
                    const uint64_t *b = &Q[(size_t)tg->q1 * nw];
                    const uint64_t *c = &Q[(size_t)tg->q2 * nw];
                    for (int w = 0; w < nw; w++) dst[w] = a[w] & b[w] & c[w];
                    tr->target_valid[k] = 1;
                }
            }
        }

        if (!act) continue;

        /* Record undo + execute */
        #define PUSH_UNDO(qidx) do { \
            if (nu >= cap_undos) { fprintf(stderr, "undo overflow\n"); exit(20); } \
            uint64_t *slot = &tr->undo_pool[(size_t)nu * nw]; \
            memcpy(slot, &Q[(size_t)(qidx) * nw], (size_t)nw * sizeof(uint64_t)); \
            tr->undos[nu].cut = t; \
            tr->undos[nu].q = (int8_t)(qidx); \
            tr->undos[nu].old_vec = slot; \
            nu++; \
        } while (0)

        switch (op->kind) {
            case OP_X: {
                PUSH_UNDO(op->q0);
                uint64_t *a = &Q[(size_t)op->q0 * nw];
                for (int w = 0; w < nw; w++) a[w] ^= ~0ULL;
                break;
            }
            case OP_CX: {
                PUSH_UNDO(op->q1);
                const uint64_t *a = &Q[(size_t)op->q0 * nw];
                uint64_t *b = &Q[(size_t)op->q1 * nw];
                for (int w = 0; w < nw; w++) b[w] ^= a[w];
                break;
            }
            case OP_CCX: {
                PUSH_UNDO(op->q2);
                const uint64_t *a = &Q[(size_t)op->q0 * nw];
                const uint64_t *b = &Q[(size_t)op->q1 * nw];
                uint64_t *c = &Q[(size_t)op->q2 * nw];
                for (int w = 0; w < nw; w++) c[w] ^= (a[w] & b[w]);
                break;
            }
            case OP_SWAP: {
                PUSH_UNDO(op->q0);
                PUSH_UNDO(op->q1);
                uint64_t *a = &Q[(size_t)op->q0 * nw];
                uint64_t *b = &Q[(size_t)op->q1 * nw];
                for (int w = 0; w < nw; w++) { uint64_t tmp = a[w]; a[w] = b[w]; b[w] = tmp; }
                break;
            }
            case OP_CSWAP: {
                PUSH_UNDO(op->q1);
                PUSH_UNDO(op->q2);
                const uint64_t *a = &Q[(size_t)op->q0 * nw];
                uint64_t *b = &Q[(size_t)op->q1 * nw];
                uint64_t *c = &Q[(size_t)op->q2 * nw];
                for (int w = 0; w < nw; w++) {
                    uint64_t m = a[w] & (b[w] ^ c[w]);
                    b[w] ^= m; c[w] ^= m;
                }
                break;
            }
            case OP_HMR: {
                PUSH_UNDO(op->q0);
                memset(&Q[(size_t)op->q0 * nw], 0, (size_t)nw * sizeof(uint64_t));
                bits[op->b_out] = 0;
                break;
            }
            case OP_BINV: bits[op->b_out] ^= 1; break;
            case OP_BSTR0: bits[op->b_out] = 0; break;
            default: break;
        }
        #undef PUSH_UNDO
    }
    tr->op_undo_start[N_OPS] = nu;
    tr->n_undos = nu;
    memcpy(tr->Q_end, Q, (size_t)NQ * nw * sizeof(uint64_t));
    free(Q);
    free(t_head);
    free(t_next);
    return tr;
}

static void free_trace(ForwardTrace *tr) {
    free(tr->target_vecs);
    free(tr->target_valid);
    free(tr->undos);
    free(tr->undo_pool);
    free(tr->op_undo_start);
    free(tr);
}

/* ---------------- Reverse-Time Scan (Z-only or Z+CZ) ---------------- */
typedef struct {
    int target_idx;
    int stage;       /* 1=Z, 2=Z+CZ, 3=LocalZ+CZ, 4=1CCZ+Z+CZ */
    int n_edits;
    Source *edits;
    int ccz_cut;     /* >=0 only for stage 4 */
    int8_t ccz_q[3];
    int rank_at_hit;
} HitRec;

static HitRec *HITS = NULL;
static int N_HITS = 0;
static int CAP_HITS = 0;

static void record_hit(int tidx, int stage, const GF2Basis *B, const uint64_t *comb,
                       int ccz_cut, int qa, int qb, int qc) {
    if (N_HITS >= CAP_HITS) {
        CAP_HITS = CAP_HITS ? CAP_HITS * 2 : 64;
        HITS = (HitRec*)realloc(HITS, (size_t)CAP_HITS * sizeof(HitRec));
    }
    HitRec *h = &HITS[N_HITS++];
    h->target_idx = tidx;
    h->stage = stage;
    h->ccz_cut = ccz_cut;
    h->ccz_q[0] = (int8_t)qa; h->ccz_q[1] = (int8_t)qb; h->ccz_q[2] = (int8_t)qc;
    h->rank_at_hit = B->rank;
    h->n_edits = 0;
    h->edits = NULL;
    if (B->track_comb && comb) {
        int cnt = 0;
        for (int r = 0; r < B->rank; r++) {
            if ((comb[r >> 6] >> (r & 63)) & 1ULL) cnt++;
        }
        h->n_edits = cnt;
        h->edits = (Source*)malloc((size_t)(cnt + 1) * sizeof(Source));
        int j = 0;
        for (int r = 0; r < B->rank; r++) {
            if ((comb[r >> 6] >> (r & 63)) & 1ULL) h->edits[j++] = B->srcs[r];
        }
    }
}

static void insert_wire(GF2Basis *B, int cut, int a, int use_cz,
                        const uint64_t *Q, const uint8_t *safe_cut,
                        uint64_t *prod_buf, uint64_t *tmp_v, uint64_t *tmp_c) {
    if (!safe_cut[a]) return;
    const int nw = B->nw;
    Source s = {cut, (int8_t)a, -1};
    gf2_insert(B, &Q[(size_t)a * nw], s, tmp_v, tmp_c);
    if (use_cz && !B->capped) {
        const uint64_t *va = &Q[(size_t)a * nw];
        for (int b = 0; b < NQ; b++) {
            if (b == a || !safe_cut[b]) continue;
            const uint64_t *vb = &Q[(size_t)b * nw];
            for (int w = 0; w < nw; w++) prod_buf[w] = va[w] & vb[w];
            int lo = a < b ? a : b, hi = a < b ? b : a;
            Source sc = {cut, (int8_t)lo, (int8_t)hi};
            gf2_insert(B, prod_buf, sc, tmp_v, tmp_c);
            if (B->capped) break;
        }
    }
}

static void run_reverse_scan(const ForwardTrace *tr, const uint8_t *safe,
                             int use_cz, int max_rank, int track_comb,
                             int stage_id, int *already_solved,
                             int check_1ccz, int stop_at_t, int start_at_t) {
    clock_t t0 = clock();
    const int nw = tr->nw;
    GF2Basis *B = gf2_create(nw, max_rank, track_comb);
    uint64_t *Q = (uint64_t*)malloc((size_t)NQ * nw * sizeof(uint64_t));
    uint64_t *ones = (uint64_t*)malloc((size_t)nw * sizeof(uint64_t));
    uint64_t *prod_buf = (uint64_t*)malloc((size_t)nw * sizeof(uint64_t));
    uint64_t *tmp_v = (uint64_t*)malloc((size_t)nw * sizeof(uint64_t));
    uint64_t *tmp_c = (uint64_t*)calloc((size_t)B->comb_words, sizeof(uint64_t));
    memset(ones, 0xFF, (size_t)nw * sizeof(uint64_t));

    /* Map op -> target list */
    int *t_head = (int*)malloc((size_t)N_OPS * sizeof(int));
    int *t_next = (int*)malloc((size_t)N_TARGETS * sizeof(int));
    for (int i = 0; i < N_OPS; i++) t_head[i] = -1;
    for (int k = 0; k < N_TARGETS; k++) {
        int t = TARGETS[k].t_op;
        t_next[k] = t_head[t];
        t_head[t] = k;
    }

    /* Start from cut = N_OPS, rewind fast to start_at_t if needed */
    memcpy(Q, tr->Q_end, (size_t)NQ * nw * sizeof(uint64_t));
    for (int t = N_OPS - 1; t >= start_at_t; t--) {
        for (int u = tr->op_undo_start[t + 1] - 1; u >= tr->op_undo_start[t]; u--) {
            memcpy(&Q[(size_t)tr->undos[u].q * nw], tr->undos[u].old_vec, (size_t)nw * sizeof(uint64_t));
        }
    }

    /* Seed basis at cut = start_at_t */
    Source s_one = {start_at_t, -1, -1};
    gf2_insert(B, ones, s_one, tmp_v, tmp_c);
    const uint8_t *sc0 = &safe[(size_t)start_at_t * NQ];
    for (int a = 0; a < NQ; a++) {
        if (!sc0[a]) continue;
        Source s = {start_at_t, (int8_t)a, -1};
        gf2_insert(B, &Q[(size_t)a * nw], s, tmp_v, tmp_c);
    }
    if (use_cz) {
        for (int a = 0; a < NQ && !B->capped; a++) {
            if (!sc0[a]) continue;
            for (int b = a + 1; b < NQ && !B->capped; b++) {
                if (!sc0[b]) continue;
                for (int w = 0; w < nw; w++)
                    prod_buf[w] = Q[(size_t)a * nw + w] & Q[(size_t)b * nw + w];
                Source sc = {start_at_t, (int8_t)a, (int8_t)b};
                gf2_insert(B, prod_buf, sc, tmp_v, tmp_c);
            }
        }
    }

    int hits_this_run = 0;
    for (int t = start_at_t - 1; t >= stop_at_t; t--) {
        /* 1. Check HMR targets located at t (uses cuts >= t + 1) */
        for (int k = t_head[t]; k >= 0; k = t_next[k]) {
            const Target *tg = &TARGETS[k];
            if (tg->kind != 0 || !tr->target_valid[k]) continue;
            if (already_solved[k]) continue;
            memcpy(tmp_v, &tr->target_vecs[(size_t)k * nw], (size_t)nw * sizeof(uint64_t));
            int piv = gf2_reduce(B, tmp_v, track_comb ? tmp_c : NULL);
            if (piv < 0) {
                already_solved[k] = stage_id;
                hits_this_run++;
                record_hit(k, stage_id, B, track_comb ? tmp_c : NULL, -1, -1, -1, -1);
                printf("  [HIT stage=%d] %s (L%d, ccx=%d, ccz=%d, calib=%d) rank=%d edits=%d\n",
                       stage_id, tg->label, tg->line_no, tg->n_ccx, tg->n_ccz, tg->is_calib,
                       B->rank, HITS[N_HITS - 1].n_edits);
                fflush(stdout);
            }
        }

        /* 2. Undo op t -> Q now at cut = t */
        int u0 = tr->op_undo_start[t], u1 = tr->op_undo_start[t + 1];
        for (int u = u1 - 1; u >= u0; u--) {
            memcpy(&Q[(size_t)tr->undos[u].q * nw], tr->undos[u].old_vec, (size_t)nw * sizeof(uint64_t));
        }

        /* 3. Insert newly exposed SAFE vectors at cut = t */
        const Op *op = &OPS[t];
        const uint8_t *sc_cur = &safe[(size_t)t * NQ];
        const uint8_t *sc_nxt = &safe[(size_t)(t + 1) * NQ];
        int is_nonlin = (op->kind == OP_CCX || op->kind == OP_CSWAP || op->kind == OP_HMR);
        if (!B->capped) {
            uint8_t touched[NQ];
            memset(touched, 0, sizeof(touched));
            if (is_nonlin) {
                for (int u = u0; u < u1; u++) touched[tr->undos[u].q] = 1;
            }
            /* Also catch any qubit transitioning UNSAFE -> SAFE (in reverse time) */
            for (int q = 0; q < NQ; q++) {
                if (sc_cur[q] && !sc_nxt[q]) touched[q] = 1;
            }
            /* Also catch X/CX/SWAP if any operand was unsafe */
            if (!is_nonlin && u1 > u0) {
                int any_uns = 0;
                if (op->kind == OP_CX && (!sc_cur[op->q0] || !sc_nxt[op->q0])) any_uns = 1;
                if (op->kind == OP_SWAP && (!sc_cur[op->q0] || !sc_cur[op->q1])) any_uns = 1;
                if (any_uns) {
                    for (int u = u0; u < u1; u++) touched[tr->undos[u].q] = 1;
                }
            }
            for (int q = 0; q < NQ; q++) {
                if (touched[q] && sc_cur[q]) {
                    insert_wire(B, t, q, use_cz, Q, sc_cur, prod_buf, tmp_v, tmp_c);
                    if (B->capped) {
                        printf("  [STAGE %d] Basis hit MAX_RANK=%d at op t=%d (L%d)\n",
                               stage_id, max_rank, t, OPS[t].line_no);
                        fflush(stdout);
                        break;
                    }
                }
            }
        }

        /* 4. Check CCZ targets at t (uses cuts >= t) AND optional 1-CCZ check for high-TE HMRs */
        for (int k = t_head[t]; k >= 0; k = t_next[k]) {
            const Target *tg = &TARGETS[k];
            if (!tr->target_valid[k] || already_solved[k]) continue;
            if (tg->kind == 1) {
                memcpy(tmp_v, &tr->target_vecs[(size_t)k * nw], (size_t)nw * sizeof(uint64_t));
                int piv = gf2_reduce(B, tmp_v, track_comb ? tmp_c : NULL);
                if (piv < 0) {
                    already_solved[k] = stage_id;
                    hits_this_run++;
                    record_hit(k, stage_id, B, track_comb ? tmp_c : NULL, -1, -1, -1, -1);
                    printf("  [HIT stage=%d CCZ] %s (L%d) rank=%d edits=%d\n",
                           stage_id, tg->label, tg->line_no, B->rank, HITS[N_HITS - 1].n_edits);
                    fflush(stdout);
                }
            } else if (check_1ccz && tg->n_ccx >= 1 && !tg->is_calib) {
                /* Check if target_vec ^ (Q[a]&Q[b]&Q[c]) reduces to 0 at cut = t!
                   Note: for HMR at t, cut = t is BEFORE HMR, so a,b,c must be SAFE at cut=t and != q_hmr
                   (or even == q_hmr is fine BEFORE HMR? No, b_k is measured AT t, so CCZ if b_k must be at t+1!).
                   Actually at cut = t+1, Q[q_hmr] == 0, and every other wire Q[q] (q != q_hmr) equals Q_at_t[q]!
                   So any SAFE triple (a,b,c) with a,b,c != tg->q0 is IDENTICAL at cut = t+1! */
                int act_qs[NQ], na = 0;
                for (int q = 0; q < NQ; q++) {
                    if (q == tg->q0 || !sc_nxt[q]) continue;
                    /* Skip identically zero wires */
                    int nz = 0;
                    for (int w = 0; w < nw; w++) if (Q[(size_t)q * nw + w]) { nz = 1; break; }
                    if (nz) act_qs[na++] = q;
                }
                /* Compute target residual once */
                uint64_t *res = (uint64_t*)malloc((size_t)nw * sizeof(uint64_t));
                memcpy(res, &tr->target_vecs[(size_t)k * nw], (size_t)nw * sizeof(uint64_t));
                int rpiv = gf2_reduce(B, res, NULL);
                int found = 0;
                for (int ia = 0; ia < na && !found; ia++) {
                    int a = act_qs[ia];
                    const uint64_t *va = &Q[(size_t)a * nw];
                    for (int ib = ia + 1; ib < na && !found; ib++) {
                        int b = act_qs[ib];
                        const uint64_t *vb = &Q[(size_t)b * nw];
                        for (int w = 0; w < nw; w++) prod_buf[w] = va[w] & vb[w];
                        for (int ic = ib + 1; ic < na && !found; ic++) {
                            int c = act_qs[ic];
                            const uint64_t *vc = &Q[(size_t)c * nw];
                            for (int w = 0; w < nw; w++) tmp_v[w] = (prod_buf[w] & vc[w]) ^ res[w];
                            /* Quick check: must zero out rpiv if we start from full vector,
                               actually tmp_v already XORed with res (reduced), so reduce tmp_v! */
                            if (gf2_reduce(B, tmp_v, NULL) < 0) {
                                /* Found 1-CCZ + deferred Z+CZ! Recompute full comb if track_comb */
                                for (int w = 0; w < nw; w++)
                                    tmp_v[w] = tr->target_vecs[(size_t)k * nw + w] ^ (prod_buf[w] & vc[w]);
                                gf2_reduce(B, tmp_v, track_comb ? tmp_c : NULL);
                                already_solved[k] = 4;
                                hits_this_run++;
                                record_hit(k, 4, B, track_comb ? tmp_c : NULL, t + 1, a, b, c);
                                printf("  [HIT 1-CCZ! stage=4] %s (L%d, ccx=%d) -> CCZ q%d q%d q%d @cut=%d + %d Cliffords!\n",
                                       tg->label, tg->line_no, tg->n_ccx, a, b, c, t + 1, HITS[N_HITS - 1].n_edits);
                                fflush(stdout);
                                found = 1;
                            }
                        }
                    }
                }
                free(res);
                (void)rpiv;
            }
        }

        if (start_at_t == N_OPS && stop_at_t == 0 && (t % 5000 == 0)) {
            printf("  [stage=%d] t=%5d (L%5d) rank=%5d/%d elapsed=%.1fs\n",
                   stage_id, t, OPS[t].line_no, B->rank, max_rank,
                   (double)(clock() - t0) / CLOCKS_PER_SEC);
            fflush(stdout);
        }
    }

    printf("[STAGE %d DONE] rank=%d/%d capped=%d hits=%d elapsed=%.2fs\n",
           stage_id, B->rank, max_rank, B->capped, hits_this_run,
           (double)(clock() - t0) / CLOCKS_PER_SEC);
    fflush(stdout);

    free(Q); free(ones); free(prod_buf); free(tmp_v); free(tmp_c);
    free(t_head); free(t_next);
    gf2_free(B);
}

/* ---------------- STAGE 3: Exhaustive All-3,133,452-Input Exact Verification ---------------- */
static void verify_all_hits_exhaustive(uint32_t max_x, const char *out_json_path) {
    clock_t t0 = clock();
    printf("[STAGE3] Exhaustively verifying %d hits across ALL x=1..%u ...\n", N_HITS, max_x);
    fflush(stdout);

    /* Index all cuts needed by hits */
    int *edit_head = (int*)malloc((size_t)(N_OPS + 1) * sizeof(int));
    for (int i = 0; i <= N_OPS; i++) edit_head[i] = -1;

    typedef struct { int hit_idx; int8_t qa, qb, qc; int next; } VerifyEv;
    int cap_ev = 1024;
    for (int h = 0; h < N_HITS; h++) cap_ev += HITS[h].n_edits + 4;
    VerifyEv *evs = (VerifyEv*)malloc((size_t)cap_ev * sizeof(VerifyEv));
    int nev = 0;

    int *tcap_head = (int*)malloc((size_t)N_OPS * sizeof(int));
    for (int i = 0; i < N_OPS; i++) tcap_head[i] = -1;
    typedef struct { int hit_idx; int next; } CapEv;
    CapEv *caps = (CapEv*)malloc((size_t)(N_HITS + 1) * sizeof(CapEv));

    for (int h = 0; h < N_HITS; h++) {
        int top = TARGETS[HITS[h].target_idx].t_op;
        caps[h].hit_idx = h;
        caps[h].next = tcap_head[top];
        tcap_head[top] = h;
        for (int e = 0; e < HITS[h].n_edits; e++) {
            int c = HITS[h].edits[e].cut;
            evs[nev].hit_idx = h;
            evs[nev].qa = HITS[h].edits[e].qa;
            evs[nev].qb = HITS[h].edits[e].qb;
            evs[nev].qc = -1;
            evs[nev].next = edit_head[c];
            edit_head[c] = nev++;
        }
        if (HITS[h].ccz_cut >= 0) {
            int c = HITS[h].ccz_cut;
            evs[nev].hit_idx = h;
            evs[nev].qa = HITS[h].ccz_q[0];
            evs[nev].qb = HITS[h].ccz_q[1];
            evs[nev].qc = HITS[h].ccz_q[2];
            evs[nev].next = edit_head[c];
            edit_head[c] = nev++;
        }
    }

    uint64_t *mismatches = (uint64_t*)calloc((size_t)(N_HITS + 1), sizeof(uint64_t));
    uint64_t *hit_acc = (uint64_t*)malloc((size_t)(N_HITS + 1) * sizeof(uint64_t));

    /* Precompute canonical active flag for every op on r=0 (purely classical!) */
    uint8_t *op_act = (uint8_t*)malloc((size_t)N_OPS);
    {
        uint8_t bits[MAX_BITS];
        memset(bits, 0, sizeof(bits));
        for (int t = 0; t < N_OPS; t++) {
            const Op *op = &OPS[t];
            int act = cond_active(op, bits);
            op_act[t] = (uint8_t)act;
            if (act) {
                if (op->kind == OP_HMR) bits[op->b_out] = 0;
                else if (op->kind == OP_BINV) bits[op->b_out] ^= 1;
                else if (op->kind == OP_BSTR0) bits[op->b_out] = 0;
            }
        }
    }

    uint64_t Q[NQ];
    for (uint32_t x0 = 1; x0 <= max_x; x0 += 64) {
        uint64_t mask = 0;
        memset(Q, 0, sizeof(Q));
        for (int b = 0; b < 64 && x0 + (uint32_t)b <= max_x; b++) {
            uint32_t x = x0 + (uint32_t)b;
            mask |= (1ULL << b);
            for (int q = 0; q < 22; q++) {
                if ((x >> q) & 1U) Q[q] |= (1ULL << b);
            }
        }
        memset(hit_acc, 0, (size_t)N_HITS * sizeof(uint64_t));

        for (int t = 0; t < N_OPS; t++) {
            /* Events at cut = t */
            for (int ei = edit_head[t]; ei >= 0; ei = evs[ei].next) {
                const VerifyEv *ev = &evs[ei];
                uint64_t val;
                if (ev->qa < 0) val = ~0ULL;
                else if (ev->qb < 0) val = Q[ev->qa];
                else if (ev->qc < 0) val = Q[ev->qa] & Q[ev->qb];
                else val = Q[ev->qa] & Q[ev->qb] & Q[ev->qc];
                hit_acc[ev->hit_idx] ^= val;
            }
            for (int ci = tcap_head[t]; ci >= 0; ci = caps[ci].next) {
                int h = caps[ci].hit_idx;
                const Target *tg = &TARGETS[HITS[h].target_idx];
                uint64_t tv = (tg->kind == 0) ? Q[tg->q0] : (Q[tg->q0] & Q[tg->q1] & Q[tg->q2]);
                hit_acc[h] ^= tv;
            }
            if (!op_act[t]) continue;
            const Op *op = &OPS[t];
            switch (op->kind) {
                case OP_X: Q[op->q0] ^= ~0ULL; break;
                case OP_CX: Q[op->q1] ^= Q[op->q0]; break;
                case OP_CCX: Q[op->q2] ^= (Q[op->q0] & Q[op->q1]); break;
                case OP_SWAP: { uint64_t tmp = Q[op->q0]; Q[op->q0] = Q[op->q1]; Q[op->q1] = tmp; break; }
                case OP_CSWAP: {
                    uint64_t m = Q[op->q0] & (Q[op->q1] ^ Q[op->q2]);
                    Q[op->q1] ^= m; Q[op->q2] ^= m; break;
                }
                case OP_HMR: Q[op->q0] = 0ULL; break;
                default: break;
            }
        }
        /* Cut = N_OPS */
        for (int ei = edit_head[N_OPS]; ei >= 0; ei = evs[ei].next) {
            const VerifyEv *ev = &evs[ei];
            uint64_t val;
            if (ev->qa < 0) val = ~0ULL;
            else if (ev->qb < 0) val = Q[ev->qa];
            else if (ev->qc < 0) val = Q[ev->qa] & Q[ev->qb];
            else val = Q[ev->qa] & Q[ev->qb] & Q[ev->qc];
            hit_acc[ev->hit_idx] ^= val;
        }
        for (int h = 0; h < N_HITS; h++) {
            uint64_t diff = hit_acc[h] & mask;
            if (diff) mismatches[h] += (uint64_t)__builtin_popcountll(diff);
        }
    }

    printf("[STAGE3 DONE] Exhaustive 1..%u verification took %.2fs:\n",
           max_x, (double)(clock() - t0) / CLOCKS_PER_SEC);
    FILE *jf = fopen(out_json_path, "w");
    fprintf(jf, "[\n");
    for (int h = 0; h < N_HITS; h++) {
        const Target *tg = &TARGETS[HITS[h].target_idx];
        printf("  Hit #%02d | %-22s | L%5d | stg=%d | ccx=%2d ccz=%d calib=%d | edits=%4d | ccz=(%d,%d,%d)@%d | err=%llu/%u %s\n",
               h, tg->label, tg->line_no, HITS[h].stage, tg->n_ccx, tg->n_ccz, tg->is_calib,
               HITS[h].n_edits, HITS[h].ccz_q[0], HITS[h].ccz_q[1], HITS[h].ccz_q[2], HITS[h].ccz_cut,
               (unsigned long long)mismatches[h], max_x,
               mismatches[h] == 0 ? "EXACT_PASS!" : "FAIL");
        fprintf(jf, "  {\"label\":\"%s\",\"line\":%d,\"t_op\":%d,\"kind\":%d,\"bit_id\":%d,"
                    "\"n_ccx\":%d,\"n_ccz\":%d,\"is_calib\":%d,\"stage\":%d,"
                    "\"mismatches\":%llu,\"max_x\":%u,\"rank\":%d,\"ccz_cut\":%d,"
                    "\"ccz_q\":[%d,%d,%d],\"edits\":[",
                tg->label, tg->line_no, tg->t_op, tg->kind, tg->bit_id,
                tg->n_ccx, tg->n_ccz, tg->is_calib, HITS[h].stage,
                (unsigned long long)mismatches[h], max_x, HITS[h].rank_at_hit,
                HITS[h].ccz_cut, HITS[h].ccz_q[0], HITS[h].ccz_q[1], HITS[h].ccz_q[2]);
        for (int e = 0; e < HITS[h].n_edits; e++) {
            fprintf(jf, "%s[%d,%d,%d]", e ? "," : "",
                    HITS[h].edits[e].cut, HITS[h].edits[e].qa, HITS[h].edits[e].qb);
        }
        fprintf(jf, "]}%s\n", (h + 1 < N_HITS) ? "," : "");
    }
    fprintf(jf, "]\n");
    fclose(jf);
    fflush(stdout);
    free(edit_head); free(evs); free(tcap_head); free(caps);
    free(mismatches); free(hit_acc); free(op_act);
}

int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <ops.bin> <out.json> <mode: smoke|full>\n", argv[0]);
        return 1;
    }
    const char *bin_path = argv[1];
    const char *out_json = argv[2];
    int smoke = (strcmp(argv[3], "smoke") == 0);

    load_binary(bin_path);
    printf("Loaded N_OPS=%d, N_TARGETS=%d (mode=%s)\n", N_OPS, N_TARGETS, argv[3]);
    fflush(stdout);

    uint8_t *safe = compute_safety_map(smoke ? 8 : 24);
    int *already_solved = (int*)calloc((size_t)N_TARGETS, sizeof(int));

    /* -------- STAGE 1: Z-only -------- */
    {
        int nw1 = smoke ? 2 : 128; /* 128 -> M=8192 */
        uint32_t *xs1 = (uint32_t*)malloc((size_t)(nw1 * 64) * sizeof(uint32_t));
        gen_inputs(nw1 * 64, xs1);
        ForwardTrace *tr1 = run_forward_trace(nw1, xs1, safe);
        int nval = 0;
        for (int k = 0; k < N_TARGETS; k++) nval += tr1->target_valid[k];
        printf("[STAGE1] Forward trace done: n_undos=%d, valid_targets=%d/%d\n",
               tr1->n_undos, nval, N_TARGETS);
        fflush(stdout);
        run_reverse_scan(tr1, safe, 0, smoke ? 100 : 4000, 1, 1, already_solved, 0, 0, N_OPS);
        free_trace(tr1);
        free(xs1);
    }

    /* -------- STAGE 2: Global Z+CZ (with exact comb tracking!) -------- */
    {
        int nw2 = smoke ? 4 : 384;         /* 384 -> M=24,576 */
        int mr2 = smoke ? 180 : 20000;     /* leaves >= 4,576 check bits! */
        uint32_t *xs2 = (uint32_t*)malloc((size_t)(nw2 * 64) * sizeof(uint32_t));
        gen_inputs(nw2 * 64, xs2);
        ForwardTrace *tr2 = run_forward_trace(nw2, xs2, safe);
        printf("[STAGE2] Launching Global Z+CZ (M=%d, max_rank=%d, track_comb=1)...\n",
               nw2 * 64, mr2);
        fflush(stdout);
        run_reverse_scan(tr2, safe, 1, mr2, 1, 2, already_solved, smoke ? 0 : 0, 0, N_OPS);
        free_trace(tr2);
        free(xs2);
    }

    /* -------- STAGE 2L + 2.5: Local-window Z+CZ & 1-CCZ check for unsolved costly targets -------- */
    if (!smoke) {
        int nwL = 128;   /* M=8,192 */
        int mrL = 6500;  /* leaves >= 1,692 check bits */
        uint32_t *xsL = (uint32_t*)malloc((size_t)(nwL * 64) * sizeof(uint32_t));
        gen_inputs(nwL * 64, xsL);
        ForwardTrace *trL = run_forward_trace(nwL, xsL, safe);

        /* Cluster unsolved targets into windows spaced by ~4000 ops so each local basis is tiny & fast,
           AND run 1-CCZ check on every unsolved target with n_ccx >= 1! */
        printf("[STAGE2L+2.5] Running overlapping local Z+CZ + 1-CCZ windows (M=8192, max_rank=6500)...\n");
        fflush(stdout);
        int win_starts[] = {N_OPS, 34596, 30500, 26000, 22000, 17000, 13000, 10000};
        int win_stops[]  = {29000, 29000, 23500, 21000, 16000, 12000,  9000,  6400};
        int nwins = (int)(sizeof(win_starts) / sizeof(win_starts[0]));
        for (int wi = 0; wi < nwins; wi++) {
            int st = win_starts[wi], sp = win_stops[wi];
            if (st > N_OPS) st = N_OPS;
            printf("  [Window %d/%d] ops %d -> %d\n", wi + 1, nwins, st, sp);
            fflush(stdout);
            run_reverse_scan(trL, safe, 1, mrL, 1, 3, already_solved, 1, sp, st);
        }
        free_trace(trL);
        free(xsL);
    }

    /* -------- STAGE 3: Exhaustive Verification -------- */
    verify_all_hits_exhaustive(smoke ? 512U : 3133452U, out_json);

    free(already_solved);
    free(safe);
    return 0;
}
'''

RUNNER_TEMPLATE = r'''#!/usr/bin/env python3
"""
Standalone Colab/Local runner for Full-Circuit C99 Reverse-Time GF(2)
Deferred Clifford Repayment Scanner on invsqrt_joint_m8015625.kmx.
"""
import base64
import json
import os
import struct
import subprocess
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

KMX_ZLIB_B64 = "__KMX_ZLIB_B64__"
C_SRC = __C_SRC_REPR__

OP_MAP = {
    "X": 0, "CX": 1, "CCX": 2, "SWAP": 3, "CSWAP": 4,
    "HMR": 5, "Z": 6, "CZ": 7, "CCZ": 8, "NEG": 9, "Z_POW": 10,
    "BIT_INVERT": 11, "BIT_STORE0": 12,
}

def parse_kmx_to_bin(kmx_text: str, bin_path: Path):
    lines = kmx_text.splitlines()
    stack = []
    ops = []
    hmr_info = {}       # bit_id -> (op_idx, line_no, q, cond_tuple)
    bit_parents = defaultdict(set)
    ccx_by_cond = []    # (op_idx, line_no, op, cond_tuple)
    ccz_targets = []    # (op_idx, line_no, q0, q1, q2, cond_tuple)

    for line_no, raw in enumerate(lines, 1):
        s = raw.strip()
        if not s or s.startswith(("REGISTER", "APPEND_TO_REGISTER")):
            continue
        toks = s.split()
        op = toks[0]
        if op == "PUSH_CONDITION":
            stack.append(int(toks[-1][1:]))
            continue
        if op == "POP_CONDITION":
            stack.pop()
            continue

        cond = list(stack)
        if "if" in toks:
            idx = toks.index("if")
            cond.append(int(toks[idx + 1][1:]))
            core = toks[:idx]
        else:
            core = toks

        kind = OP_MAP[op]
        q0 = q1 = q2 = 0
        b_out = 0
        op_idx = len(ops)

        if op in ("X", "Z", "Z_POW"):
            q0 = int(core[1][1:])
        elif op in ("CX", "SWAP", "CZ"):
            q0 = int(core[1][1:]); q1 = int(core[2][1:])
        elif op in ("CCX", "CSWAP", "CCZ"):
            q0 = int(core[1][1:]); q1 = int(core[2][1:]); q2 = int(core[3][1:])
        elif op == "HMR":
            q0 = int(core[1][1:]); b_out = int(core[2][1:])
            if line_no < 34596:
                hmr_info[b_out] = (op_idx, line_no, q0, tuple(cond))
            for c in cond:
                bit_parents[b_out].add(c)
        elif op in ("BIT_INVERT", "BIT_STORE0"):
            b_out = int(core[1][1:])
            for c in cond:
                bit_parents[b_out].add(c)
        elif op == "NEG":
            pass

        assert len(cond) <= 12, f"Too many conds at L{line_no}: {cond}"
        ops.append((line_no, kind, q0, q1, q2, b_out, len(cond), cond))

        if cond and op in ("CCX", "CCZ") and line_no < 34596:
            ccx_by_cond.append((op_idx, line_no, op, tuple(cond)))
        if cond and op == "CCZ" and line_no < 34596:
            ccz_targets.append((op_idx, line_no, q0, q1, q2, tuple(cond)))

    # Transitive HMR ancestors guarding CCX/CCZ
    def get_anc(b, seen=None):
        if seen is None: seen = set()
        if b in seen: return set()
        seen.add(b)
        res = set()
        if b in hmr_info: res.add(b)
        for p in bit_parents[b]:
            res |= get_anc(p, seen)
        return res

    hmr_guards = defaultdict(lambda: [0, 0])
    for op_idx, line_no, op, cond in ccx_by_cond:
        ancs = set()
        for c in cond: ancs |= get_anc(c)
        for h in ancs:
            if op == "CCX": hmr_guards[h][0] += 1
            else: hmr_guards[h][1] += 1

    targets = []
    seen_hmr = set()
    # Add calibration probes first (b291 Z-only, b1179 Z+CZ)
    for b_cal, tag in [(291, "CALIB_b291"), (1179, "CALIB_b1179")]:
        if b_cal in hmr_info:
            op_idx, line_no, q0, _ = hmr_info[b_cal]
            targets.append((len(targets), op_idx, line_no, 0, q0, 0, 0, b_cal, 0, 0, 1, tag))
            seen_hmr.add(b_cal)

    # Add all pre-L34596 HMRs guarding >= 1 CCX or CCZ
    for b_h in sorted(hmr_guards.keys(), key=lambda b: hmr_info[b][1]):
        if b_h in seen_hmr: continue
        op_idx, line_no, q0, _ = hmr_info[b_h]
        nccx, nccz = hmr_guards[b_h]
        targets.append((len(targets), op_idx, line_no, 0, q0, 0, 0, b_h, nccx, nccz, 0, f"HMR_b{b_h}_q{q0}"))
        seen_hmr.add(b_h)

    # Add all individual pre-L34596 conditional CCZs
    for op_idx, line_no, q0, q1, q2, cond in ccz_targets:
        cstr = "_".join(f"b{c}" for c in cond[:2])
        targets.append((len(targets), op_idx, line_no, 1, q0, q1, q2, cond[0], 0, 1, 0, f"CCZ_L{line_no}_{cstr}"))

    # Write binary matching C structs:
    # Op: int line_no; uint8_t kind, q0, q1, q2; uint16_t b_out; uint8_t ncond; [pad1] uint16_t cond[12];
    # Let's check exact C alignment: int(4) + 4*u8(4) + u16(2) + u8(1) + pad(1) + 12*u16(24) = 36 bytes!
    # Target: 10*int(40) + char[64](64) = 104 bytes!
    with open(bin_path, "wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for line_no, kind, q0, q1, q2, b_out, ncond, cond in ops:
            cpad = list(cond) + [0] * (12 - len(cond))
            f.write(struct.pack("<iBBBBHBx12H", line_no, kind, q0, q1, q2, b_out, ncond, *cpad))
        f.write(struct.pack("<i", len(targets)))
        for tg in targets:
            tid, op_idx, line_no, kind, q0, q1, q2, bit_id, nccx, nccz, is_cal, lbl = tg
            lb = lbl.encode("ascii")[:63]
            lb = lb + b"\x00" * (64 - len(lb))
            f.write(struct.pack("<11i64s", tid, op_idx, line_no, kind, q0, q1, q2, bit_id, nccx, nccz, is_cal, lb))

    print(f"[PACK] Wrote {len(ops)} ops and {len(targets)} targets to {bin_path}")

def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("smoke", "full"):
        mode = sys.argv[1]
        out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/content/deferred_scan_out")
    else:
        mode = "full"
        out_dir = Path("/content/deferred_scan_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    kmx_text = zlib.decompress(base64.b64decode(KMX_ZLIB_B64)).decode("utf-8")
    bin_path = out_dir / "ops.bin"
    parse_kmx_to_bin(kmx_text, bin_path)

    c_path = out_dir / "deferred_scan.c"
    exe_path = out_dir / "deferred_scan"
    json_path = out_dir / "verified_hits.json"
    c_path.write_text(C_SRC)

    cc = "gcc" if subprocess.run(["which", "gcc"], capture_output=True).returncode == 0 else "clang"
    cmd = [cc, "-O3", "-march=native", str(c_path), "-o", str(exe_path)]
    print("[BUILD]", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("STDERR:", r.stderr)
        sys.exit(r.returncode)

    t0 = time.time()
    print(f"[RUN] {exe_path} {bin_path} {json_path} {mode}", flush=True)
    proc = subprocess.run([str(exe_path), str(bin_path), str(json_path), mode])
    print(f"[DONE] rc={proc.returncode} wall={time.time()-t0:.2f}s", flush=True)
    if proc.returncode != 0:
        sys.exit(proc.returncode)

if __name__ == "__main__":
    main()
'''

def main():
    kmx_bytes = KMX_PATH.read_bytes()
    b64 = base64.b64encode(zlib.compress(kmx_bytes, level=9)).decode("ascii")
    script = RUNNER_TEMPLATE.replace("__KMX_ZLIB_B64__", b64).replace("__C_SRC_REPR__", repr(C_SOURCE))
    OUT_SCRIPT.parent.mkdir(parents=True, exist_ok=True)
    OUT_SCRIPT.write_text(script)
    print(f"Packed {OUT_SCRIPT} ({len(script):,} bytes, embedded KMX {len(kmx_bytes):,} -> {len(b64):,} b64)")

if __name__ == "__main__":
    main()
