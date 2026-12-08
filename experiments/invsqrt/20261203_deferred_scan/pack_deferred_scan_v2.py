#!/usr/bin/env python3
"""
Packer V2 for Full-Circuit C99 Reverse-Time GF(2) Deferred Clifford Repayment Scanner
on invsqrt_joint_m8015625.kmx.

Key V2 upgrades over V1:
  1. STRICT CAUSALITY FIX: 1-CCZ (Stage 2.5) runs strictly in STEP 1 BEFORE undoing ops[t],
     so B ONLY contains cuts >= t+1 and Q[a]&Q[b]&Q[c] is evaluated strictly at cut = t+1!
     Stage 3 explicitly asserts causality (cut >= t_op + 1 for HMR, >= t_op for CCZ) for every hit!
  2. CEGAR (Counter-Example Guided Abstraction Refinement):
     Runs exact 3,133,452-input verification after EACH stage (Stage 1, Stage 2, Stage 2L+2.5).
     Only locks already_solved[k] when err == 0/3,133,452!
     Any near-miss (like b3409's 12/3.13M or b3408's 8346/3.13M) injects its exact counterexample
     inputs into the next stage's sample set so Z+CZ / 1-CCZ is forced to cancel them!
  3. Includes Z_POW-guarding HMRs (captures b1408 at L24564: 7 conditional T gates = 0.875 TE!).
  4. Streams C stdout live line-by-line through Python for real-time Colab visibility.
"""
import base64
import zlib
from pathlib import Path

WORKTREE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = WORKTREE / "artifacts/20261202_breakthrough/verify_joint_m8015625/invsqrt_joint_m8015625.kmx"
OUT_SCRIPT = WORKTREE / "artifacts/20261203_deferred_scan/run_deferred_scan_v2.py"

C_SOURCE = r'''
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define NQ 36
#define MAX_BITS 4096
#define MAX_COND 12
#define MAX_CEGAR 4096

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
    int t_op;
    int line_no;
    int kind;        /* 0 = HMR, 1 = CCZ */
    int q0, q1, q2;
    int bit_id;
    int n_ccx;
    int n_ccz;
    int n_zpow;
    int is_calib;
    char label[64];
} Target;

typedef struct {
    int cut;
    int8_t qa, qb;   /* (-1,-1)=NEG, (a,-1)=Z qa, (a,b)=CZ qa qb */
} Source;

typedef struct {
    int cut;
    int8_t q;
    uint64_t *old_vec;
} UndoEntry;

typedef struct {
    int target_idx;
    int stage;       /* 1=Z, 2=GlobalZ+CZ, 3=LocalZ+CZ, 4=1CCZ+Z+CZ */
    int n_edits;
    Source *edits;
    int ccz_cut;     /* >=0 only for stage 4 */
    int8_t ccz_q[3];
    int rank_at_hit;
    uint64_t mismatches;
    int causal_ok;
} HitRec;

static Op *OPS = NULL;
static int N_OPS = 0;
static Target *TARGETS = NULL;
static int N_TARGETS = 0;

static uint32_t CEGAR_XS[MAX_CEGAR];
static int N_CEGAR = 0;

static void add_cegar_x(uint32_t x) {
    if (N_CEGAR >= MAX_CEGAR) return;
    for (int i = 0; i < N_CEGAR; i++) if (CEGAR_XS[i] == x) return;
    CEGAR_XS[N_CEGAR++] = x;
}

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

static void gen_inputs(int M, uint32_t *xs, uint64_t seed) {
    const uint32_t MAX_X = 3133452;
    uint8_t *used = (uint8_t*)calloc(MAX_X + 1, 1);
    int idx = 0;
    /* 1. Inject all CEGAR counterexamples first! */
    for (int i = 0; i < N_CEGAR && idx < M; i++) {
        uint32_t x = CEGAR_XS[i];
        if (x >= 1 && x <= MAX_X && !used[x]) {
            used[x] = 1;
            xs[idx++] = x;
        }
    }
    /* 2. All small x up to 1023 (or M/4 in smoke) */
    uint32_t small_lim = (M >= 4096) ? 1023 : (uint32_t)(M / 4);
    for (uint32_t x = 1; x <= small_lim && idx < M; x++) {
        if (!used[x]) { used[x] = 1; xs[idx++] = x; }
    }
    /* 3. Stratified across every exponent band e=10..21 */
    uint64_t rng = seed;
    int rem = M - idx;
    int per_band = rem / 13;
    for (int e = 10; e <= 21 && idx < M; e++) {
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

static uint8_t *compute_safety_map(int n_rand) {
    uint32_t xs[64];
    gen_inputs(64, xs, 0x2026120311111111ULL);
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
    printf("[STAGE0] r=0 end-state mismatches: %d / 36\n", end_err);
    if (end_err != 0) exit(10);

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
    printf("[STAGE0] %d random HMR trials: end_err=%d, safe=%ld/%ld (%.2f%%)\n",
           n_rand, rand_end_err, safe_cnt, total_cnt, 100.0 * safe_cnt / total_cnt);
    fflush(stdout);
    free(ref_state);
    return safe;
}

typedef struct {
    int nw, max_rank, track_comb, comb_words, rank, capped;
    int *piv_row;
    uint64_t *basis;
    uint64_t *comb;
    Source *srcs;
} GF2Basis;

static GF2Basis *gf2_create(int nw, int max_rank, int track_comb) {
    GF2Basis *B = (GF2Basis*)calloc(1, sizeof(GF2Basis));
    B->nw = nw; B->max_rank = max_rank; B->track_comb = track_comb;
    B->comb_words = (max_rank + 63) / 64;
    B->piv_row = (int*)malloc((size_t)(nw * 64) * sizeof(int));
    for (int i = 0; i < nw * 64; i++) B->piv_row[i] = -1;
    B->basis = (uint64_t*)malloc((size_t)max_rank * nw * sizeof(uint64_t));
    if (track_comb) B->comb = (uint64_t*)calloc((size_t)max_rank * B->comb_words, sizeof(uint64_t));
    B->srcs = (Source*)malloc((size_t)max_rank * sizeof(Source));
    return B;
}

static void gf2_free(GF2Basis *B) {
    free(B->piv_row); free(B->basis); if (B->comb) free(B->comb); free(B->srcs); free(B);
}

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

typedef struct {
    int nw;
    uint64_t *Q_end;
    uint64_t *target_vecs;
    uint8_t *target_valid;
    UndoEntry *undos;
    int n_undos;
    int *op_undo_start;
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
    int cap_undos = N_OPS + 10000;
    tr->undos = (UndoEntry*)malloc((size_t)cap_undos * sizeof(UndoEntry));
    tr->undo_pool = (uint64_t*)malloc((size_t)cap_undos * nw * sizeof(uint64_t));
    tr->op_undo_start = (int*)malloc((size_t)(N_OPS + 1) * sizeof(int));
    tr->Q_end = (uint64_t*)malloc((size_t)NQ * nw * sizeof(uint64_t));

    uint8_t bits[MAX_BITS];
    memset(bits, 0, sizeof(bits));
    int nu = 0;
    for (int t = 0; t < N_OPS; t++) {
        tr->op_undo_start[t] = nu;
        const Op *op = &OPS[t];
        int act = cond_active(op, bits);
        for (int k = t_head[t]; k >= 0; k = t_next[k]) {
            const Target *tg = &TARGETS[k];
            uint64_t *dst = &tr->target_vecs[(size_t)k * nw];
            if (tg->kind == 0) {
                if (act) {
                    memcpy(dst, &Q[(size_t)tg->q0 * nw], (size_t)nw * sizeof(uint64_t));
                    tr->target_valid[k] = 1;
                }
            } else {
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
        #define PUSH_UNDO(qidx) do { \
            uint64_t *slot = &tr->undo_pool[(size_t)nu * nw]; \
            memcpy(slot, &Q[(size_t)(qidx) * nw], (size_t)nw * sizeof(uint64_t)); \
            tr->undos[nu].cut = t; tr->undos[nu].q = (int8_t)(qidx); tr->undos[nu].old_vec = slot; \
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
                PUSH_UNDO(op->q0); PUSH_UNDO(op->q1);
                uint64_t *a = &Q[(size_t)op->q0 * nw];
                uint64_t *b = &Q[(size_t)op->q1 * nw];
                for (int w = 0; w < nw; w++) { uint64_t tmp = a[w]; a[w] = b[w]; b[w] = tmp; }
                break;
            }
            case OP_CSWAP: {
                PUSH_UNDO(op->q1); PUSH_UNDO(op->q2);
                const uint64_t *a = &Q[(size_t)op->q0 * nw];
                uint64_t *b = &Q[(size_t)op->q1 * nw];
                uint64_t *c = &Q[(size_t)op->q2 * nw];
                for (int w = 0; w < nw; w++) {
                    uint64_t m = a[w] & (b[w] ^ c[w]); b[w] ^= m; c[w] ^= m;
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
    free(Q); free(t_head); free(t_next);
    return tr;
}

static void free_trace(ForwardTrace *tr) {
    free(tr->Q_end); free(tr->target_vecs); free(tr->target_valid);
    free(tr->undos); free(tr->undo_pool); free(tr->op_undo_start); free(tr);
}

static HitRec *HITS = NULL;
static int N_HITS = 0;
static int CAP_HITS = 0;

static int record_hit(int tidx, int stage, const GF2Basis *B, const uint64_t *comb,
                      int ccz_cut, int qa, int qb, int qc) {
    if (N_HITS >= CAP_HITS) {
        CAP_HITS = CAP_HITS ? CAP_HITS * 2 : 64;
        HITS = (HitRec*)realloc(HITS, (size_t)CAP_HITS * sizeof(HitRec));
    }
    int hidx = N_HITS++;
    HitRec *h = &HITS[hidx];
    h->target_idx = tidx;
    h->stage = stage;
    h->ccz_cut = ccz_cut;
    h->ccz_q[0] = (int8_t)qa; h->ccz_q[1] = (int8_t)qb; h->ccz_q[2] = (int8_t)qc;
    h->rank_at_hit = B->rank;
    h->mismatches = ~0ULL;
    h->causal_ok = 1;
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
    return hidx;
}

/* Verify hits in [h_start .. N_HITS-1] exhaustively over x=1..max_x, lock verified_solved[],
   and inject counterexample x's into CEGAR_XS[]! */
static void verify_hits_range(int h_start, uint32_t max_x, int *verified_solved) {
    int nh = N_HITS - h_start;
    if (nh <= 0) return;
    clock_t t0 = clock();

    /* First check strict causality of every candidate hit! */
    for (int hi = h_start; hi < N_HITS; hi++) {
        HitRec *h = &HITS[hi];
        const Target *tg = &TARGETS[h->target_idx];
        int min_cut = tg->t_op + (tg->kind == 0 ? 1 : 0);
        int ok = 1;
        for (int e = 0; e < h->n_edits; e++) {
            if (h->edits[e].cut < min_cut) { ok = 0; break; }
        }
        if (h->ccz_cut >= 0 && h->ccz_cut < min_cut) ok = 0;
        h->causal_ok = ok;
    }

    int *edit_head = (int*)malloc((size_t)(N_OPS + 1) * sizeof(int));
    for (int i = 0; i <= N_OPS; i++) edit_head[i] = -1;
    typedef struct { int local_h; int8_t qa, qb, qc; int next; } VEv;
    int cap_ev = 256;
    for (int hi = h_start; hi < N_HITS; hi++) cap_ev += HITS[hi].n_edits + 4;
    VEv *evs = (VEv*)malloc((size_t)cap_ev * sizeof(VEv));
    int nev = 0;

    int *tcap_head = (int*)malloc((size_t)N_OPS * sizeof(int));
    for (int i = 0; i < N_OPS; i++) tcap_head[i] = -1;
    typedef struct { int local_h; int next; } CEv;
    CEv *caps = (CEv*)malloc((size_t)(nh + 1) * sizeof(CEv));

    for (int lh = 0; lh < nh; lh++) {
        HitRec *h = &HITS[h_start + lh];
        int top = TARGETS[h->target_idx].t_op;
        caps[lh].local_h = lh;
        caps[lh].next = tcap_head[top];
        tcap_head[top] = lh;
        for (int e = 0; e < h->n_edits; e++) {
            int c = h->edits[e].cut;
            evs[nev].local_h = lh; evs[nev].qa = h->edits[e].qa; evs[nev].qb = h->edits[e].qb; evs[nev].qc = -1;
            evs[nev].next = edit_head[c]; edit_head[c] = nev++;
        }
        if (h->ccz_cut >= 0) {
            int c = h->ccz_cut;
            evs[nev].local_h = lh; evs[nev].qa = h->ccz_q[0]; evs[nev].qb = h->ccz_q[1]; evs[nev].qc = h->ccz_q[2];
            evs[nev].next = edit_head[c]; edit_head[c] = nev++;
        }
    }

    uint64_t *mism = (uint64_t*)calloc((size_t)nh, sizeof(uint64_t));
    uint64_t *acc = (uint64_t*)malloc((size_t)nh * sizeof(uint64_t));
    int *cegar_cnt = (int*)calloc((size_t)nh, sizeof(int));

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
            for (int q = 0; q < 22; q++) if ((x >> q) & 1U) Q[q] |= (1ULL << b);
        }
        memset(acc, 0, (size_t)nh * sizeof(uint64_t));
        for (int t = 0; t < N_OPS; t++) {
            for (int ei = edit_head[t]; ei >= 0; ei = evs[ei].next) {
                const VEv *ev = &evs[ei];
                uint64_t val = (ev->qa < 0) ? ~0ULL :
                               (ev->qb < 0) ? Q[ev->qa] :
                               (ev->qc < 0) ? (Q[ev->qa] & Q[ev->qb]) :
                                              (Q[ev->qa] & Q[ev->qb] & Q[ev->qc]);
                acc[ev->local_h] ^= val;
            }
            for (int ci = tcap_head[t]; ci >= 0; ci = caps[ci].next) {
                int lh = caps[ci].local_h;
                const Target *tg = &TARGETS[HITS[h_start + lh].target_idx];
                uint64_t tv = (tg->kind == 0) ? Q[tg->q0] : (Q[tg->q0] & Q[tg->q1] & Q[tg->q2]);
                acc[lh] ^= tv;
            }
            if (!op_act[t]) continue;
            const Op *op = &OPS[t];
            switch (op->kind) {
                case OP_X: Q[op->q0] ^= ~0ULL; break;
                case OP_CX: Q[op->q1] ^= Q[op->q0]; break;
                case OP_CCX: Q[op->q2] ^= (Q[op->q0] & Q[op->q1]); break;
                case OP_SWAP: { uint64_t tmp = Q[op->q0]; Q[op->q0] = Q[op->q1]; Q[op->q1] = tmp; break; }
                case OP_CSWAP: {
                    uint64_t m = Q[op->q0] & (Q[op->q1] ^ Q[op->q2]); Q[op->q1] ^= m; Q[op->q2] ^= m; break;
                }
                case OP_HMR: Q[op->q0] = 0ULL; break;
                default: break;
            }
        }
        for (int ei = edit_head[N_OPS]; ei >= 0; ei = evs[ei].next) {
            const VEv *ev = &evs[ei];
            uint64_t val = (ev->qa < 0) ? ~0ULL :
                           (ev->qb < 0) ? Q[ev->qa] :
                           (ev->qc < 0) ? (Q[ev->qa] & Q[ev->qb]) :
                                          (Q[ev->qa] & Q[ev->qb] & Q[ev->qc]);
            acc[ev->local_h] ^= val;
        }
        for (int lh = 0; lh < nh; lh++) {
            uint64_t diff = acc[lh] & mask;
            if (diff) {
                mism[lh] += (uint64_t)__builtin_popcountll(diff);
                /* Collect up to 64 counterexample inputs per failed hit for CEGAR! */
                while (diff && cegar_cnt[lh] < 64) {
                    int bit = __builtin_ctzll(diff);
                    add_cegar_x(x0 + (uint32_t)bit);
                    cegar_cnt[lh]++;
                    diff &= (diff - 1);
                }
            }
        }
    }

    printf("[VERIFY 1..%u] checked %d candidates in %.2fs (cegar_pool=%d):\n",
           max_x, nh, (double)(clock() - t0) / CLOCKS_PER_SEC, N_CEGAR);
    for (int lh = 0; lh < nh; lh++) {
        HitRec *h = &HITS[h_start + lh];
        h->mismatches = mism[lh];
        const Target *tg = &TARGETS[h->target_idx];
        int exact_pass = (h->mismatches == 0 && h->causal_ok);
        if (exact_pass) verified_solved[h->target_idx] = h->stage;
        printf("  #%02d | %-22s | L%5d | stg=%d | ccx=%2d ccz=%d zpow=%d cal=%d | edits=%4d | ccz=(%d,%d,%d)@%d | causal=%d | err=%llu/%u %s\n",
               h_start + lh, tg->label, tg->line_no, h->stage, tg->n_ccx, tg->n_ccz, tg->n_zpow, tg->is_calib,
               h->n_edits, h->ccz_q[0], h->ccz_q[1], h->ccz_q[2], h->ccz_cut, h->causal_ok,
               (unsigned long long)h->mismatches, max_x,
               exact_pass ? "EXACT_PASS!!!" : "CEGAR_FAIL");
    }
    fflush(stdout);
    free(edit_head); free(evs); free(tcap_head); free(caps); free(mism); free(acc); free(cegar_cnt); free(op_act);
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
                             int stage_id, const int *verified_solved,
                             int check_1ccz, int stop_at_t, int start_at_t) {
    clock_t t0 = clock();
    const int nw = tr->nw;
    GF2Basis *B = gf2_create(nw, max_rank, track_comb);
    uint64_t *Q = (uint64_t*)malloc((size_t)NQ * nw * sizeof(uint64_t));
    uint64_t *ones = (uint64_t*)malloc((size_t)nw * sizeof(uint64_t));
    uint64_t *prod_buf = (uint64_t*)malloc((size_t)nw * sizeof(uint64_t));
    uint64_t *tmp_v = (uint64_t*)malloc((size_t)nw * sizeof(uint64_t));
    uint64_t *tmp_c = (uint64_t*)calloc((size_t)B->comb_words, sizeof(uint64_t));
    uint64_t *res = (uint64_t*)malloc((size_t)nw * sizeof(uint64_t));
    memset(ones, 0xFF, (size_t)nw * sizeof(uint64_t));

    int *t_head = (int*)malloc((size_t)N_OPS * sizeof(int));
    int *t_next = (int*)malloc((size_t)N_TARGETS * sizeof(int));
    for (int i = 0; i < N_OPS; i++) t_head[i] = -1;
    for (int k = 0; k < N_TARGETS; k++) {
        int t = TARGETS[k].t_op;
        t_next[k] = t_head[t];
        t_head[t] = k;
    }

    memcpy(Q, tr->Q_end, (size_t)NQ * nw * sizeof(uint64_t));
    for (int t = N_OPS - 1; t >= start_at_t; t--) {
        for (int u = tr->op_undo_start[t + 1] - 1; u >= tr->op_undo_start[t]; u--) {
            memcpy(&Q[(size_t)tr->undos[u].q * nw], tr->undos[u].old_vec, (size_t)nw * sizeof(uint64_t));
        }
    }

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

    int *seen_this_scan = (int*)calloc((size_t)N_TARGETS, sizeof(int));
    int hits_this_run = 0;

    for (int t = start_at_t - 1; t >= stop_at_t; t--) {
        const uint8_t *sc_nxt = &safe[(size_t)(t + 1) * NQ];

        /* STEP 1 (STRICTLY CAUSAL FOR HMR AT t: Q IS AT cut=t+1, B ONLY HAS cuts >= t+1!): */
        for (int k = t_head[t]; k >= 0; k = t_next[k]) {
            const Target *tg = &TARGETS[k];
            if (tg->kind != 0 || !tr->target_valid[k]) continue;
            if (verified_solved[k] || seen_this_scan[k]) continue;

            /* 1a. Check 0-TE (pure Z or Z+CZ) */
            memcpy(tmp_v, &tr->target_vecs[(size_t)k * nw], (size_t)nw * sizeof(uint64_t));
            int piv = gf2_reduce(B, tmp_v, track_comb ? tmp_c : NULL);
            if (piv < 0) {
                seen_this_scan[k] = 1;
                hits_this_run++;
                int hi = record_hit(k, stage_id, B, track_comb ? tmp_c : NULL, -1, -1, -1, -1);
                printf("  [CAND stg=%d] %s (L%d, ccx=%d, ccz=%d, zpow=%d, cal=%d) rank=%d edits=%d\n",
                       stage_id, tg->label, tg->line_no, tg->n_ccx, tg->n_ccz, tg->n_zpow, tg->is_calib,
                       B->rank, HITS[hi].n_edits);
                fflush(stdout);
                continue;
            }

            /* 1b. STRICTLY CAUSAL 1-CCZ check at cut = t+1 (using ONLY cuts >= t+1 in B!) */
            if (check_1ccz && (tg->n_ccx >= 1 || tg->n_zpow >= 4) && !tg->is_calib) {
                memcpy(res, tmp_v, (size_t)nw * sizeof(uint64_t)); /* exact reduced residual! */
                int act_qs[NQ], na = 0;
                for (int q = 0; q < NQ; q++) {
                    if (!sc_nxt[q]) continue;
                    int nz = 0;
                    for (int w = 0; w < nw; w++) if (Q[(size_t)q * nw + w]) { nz = 1; break; }
                    if (nz) act_qs[na++] = q;
                }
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
                            if (gf2_reduce(B, tmp_v, NULL) < 0) {
                                for (int w = 0; w < nw; w++)
                                    tmp_v[w] = tr->target_vecs[(size_t)k * nw + w] ^ (prod_buf[w] & vc[w]);
                                gf2_reduce(B, tmp_v, track_comb ? tmp_c : NULL);
                                seen_this_scan[k] = 1;
                                hits_this_run++;
                                int hi = record_hit(k, 4, B, track_comb ? tmp_c : NULL, t + 1, a, b, c);
                                printf("  [CAND 1-CCZ stg=4] %s (L%d, ccx=%d) -> CCZ q%d q%d q%d @cut=%d + %d Cliffords!\n",
                                       tg->label, tg->line_no, tg->n_ccx, a, b, c, t + 1, HITS[hi].n_edits);
                                fflush(stdout);
                                found = 1;
                            }
                        }
                    }
                }
            }
        }

        /* STEP 2: Undo op t -> Q is now at cut = t */
        int u0 = tr->op_undo_start[t], u1 = tr->op_undo_start[t + 1];
        for (int u = u1 - 1; u >= u0; u--) {
            memcpy(&Q[(size_t)tr->undos[u].q * nw], tr->undos[u].old_vec, (size_t)nw * sizeof(uint64_t));
        }

        /* STEP 3: Insert newly exposed SAFE vectors at cut = t */
        const Op *op = &OPS[t];
        const uint8_t *sc_cur = &safe[(size_t)t * NQ];
        int is_nonlin = (op->kind == OP_CCX || op->kind == OP_CSWAP || op->kind == OP_HMR);
        if (!B->capped) {
            uint8_t touched[NQ];
            memset(touched, 0, sizeof(touched));
            if (is_nonlin) {
                for (int u = u0; u < u1; u++) touched[tr->undos[u].q] = 1;
            }
            for (int q = 0; q < NQ; q++) {
                if (sc_cur[q] && !sc_nxt[q]) touched[q] = 1;
            }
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
                        printf("  [STAGE %d] Basis hit MAX_RANK=%d at t=%d (L%d)\n",
                               stage_id, max_rank, t, OPS[t].line_no);
                        fflush(stdout);
                        break;
                    }
                }
            }
        }

        /* STEP 4: Check CCZ targets at cut = t (uses cuts >= t, causal for CCZ!) */
        for (int k = t_head[t]; k >= 0; k = t_next[k]) {
            const Target *tg = &TARGETS[k];
            if (tg->kind != 1 || !tr->target_valid[k]) continue;
            if (verified_solved[k] || seen_this_scan[k]) continue;
            memcpy(tmp_v, &tr->target_vecs[(size_t)k * nw], (size_t)nw * sizeof(uint64_t));
            int piv = gf2_reduce(B, tmp_v, track_comb ? tmp_c : NULL);
            if (piv < 0) {
                seen_this_scan[k] = 1;
                hits_this_run++;
                int hi = record_hit(k, stage_id, B, track_comb ? tmp_c : NULL, -1, -1, -1, -1);
                printf("  [CAND CCZ stg=%d] %s (L%d) rank=%d edits=%d\n",
                       stage_id, tg->label, tg->line_no, B->rank, HITS[hi].n_edits);
                fflush(stdout);
            }
        }

        if (start_at_t == N_OPS && stop_at_t == 0 && (t % 5000 == 0)) {
            printf("  [stg=%d] t=%5d (L%5d) rank=%5d/%d elapsed=%.1fs\n",
                   stage_id, t, OPS[t].line_no, B->rank, max_rank,
                   (double)(clock() - t0) / CLOCKS_PER_SEC);
            fflush(stdout);
        }
    }

    printf("[STAGE %d DONE] rank=%d/%d capped=%d cands=%d elapsed=%.2fs\n",
           stage_id, B->rank, max_rank, B->capped, hits_this_run,
           (double)(clock() - t0) / CLOCKS_PER_SEC);
    fflush(stdout);

    free(seen_this_scan);
    free(Q); free(ones); free(prod_buf); free(tmp_v); free(tmp_c); free(res);
    free(t_head); free(t_next);
    gf2_free(B);
}

static void save_hits_json(const char *path, uint32_t max_x) {
    FILE *jf = fopen(path, "w");
    fprintf(jf, "[\n");
    for (int h = 0; h < N_HITS; h++) {
        const Target *tg = &TARGETS[HITS[h].target_idx];
        fprintf(jf, "  {\"label\":\"%s\",\"line\":%d,\"t_op\":%d,\"kind\":%d,\"bit_id\":%d,"
                    "\"n_ccx\":%d,\"n_ccz\":%d,\"n_zpow\":%d,\"is_calib\":%d,\"stage\":%d,"
                    "\"causal_ok\":%d,\"mismatches\":%llu,\"max_x\":%u,\"rank\":%d,\"ccz_cut\":%d,"
                    "\"ccz_q\":[%d,%d,%d],\"edits\":[",
                tg->label, tg->line_no, tg->t_op, tg->kind, tg->bit_id,
                tg->n_ccx, tg->n_ccz, tg->n_zpow, tg->is_calib, HITS[h].stage,
                HITS[h].causal_ok, (unsigned long long)HITS[h].mismatches, max_x, HITS[h].rank_at_hit,
                HITS[h].ccz_cut, HITS[h].ccz_q[0], HITS[h].ccz_q[1], HITS[h].ccz_q[2]);
        for (int e = 0; e < HITS[h].n_edits; e++) {
            fprintf(jf, "%s[%d,%d,%d]", e ? "," : "",
                    HITS[h].edits[e].cut, HITS[h].edits[e].qa, HITS[h].edits[e].qb);
        }
        fprintf(jf, "]}%s\n", (h + 1 < N_HITS) ? "," : "");
    }
    fprintf(jf, "]\n");
    fclose(jf);
}

int main(int argc, char **argv) {
    if (argc < 4) return 1;
    const char *bin_path = argv[1];
    const char *out_json = argv[2];
    int smoke = (strcmp(argv[3], "smoke") == 0);
    uint32_t max_x = smoke ? 512U : 3133452U;

    load_binary(bin_path);
    printf("Loaded N_OPS=%d, N_TARGETS=%d (mode=%s)\n", N_OPS, N_TARGETS, argv[3]);
    fflush(stdout);

    uint8_t *safe = compute_safety_map(smoke ? 8 : 24);
    int *verified_solved = (int*)calloc((size_t)N_TARGETS, sizeof(int));

    /* STAGE 1: Z-only + Immediate Exact Verification + CEGAR! */
    {
        int nw1 = smoke ? 4 : 256; /* 256 -> M=16,384! */
        uint32_t *xs1 = (uint32_t*)malloc((size_t)(nw1 * 64) * sizeof(uint32_t));
        gen_inputs(nw1 * 64, xs1, 0x20261203cafebabeULL);
        ForwardTrace *tr1 = run_forward_trace(nw1, xs1, safe);
        int h0 = N_HITS;
        run_reverse_scan(tr1, safe, 0, smoke ? 120 : 4000, 1, 1, verified_solved, 0, 0, N_OPS);
        free_trace(tr1); free(xs1);
        verify_hits_range(h0, max_x, verified_solved);
    }

    /* STAGE 2: Global Z+CZ (now WITH CEGAR counterexamples from Stage 1!) */
    {
        int nw2 = smoke ? 4 : 384;     /* 384 -> M=24,576! */
        int mr2 = smoke ? 180 : 20000;
        uint32_t *xs2 = (uint32_t*)malloc((size_t)(nw2 * 64) * sizeof(uint32_t));
        gen_inputs(nw2 * 64, xs2, 0x20261203deadbeefULL);
        ForwardTrace *tr2 = run_forward_trace(nw2, xs2, safe);
        printf("[STAGE2] Global Z+CZ (M=%d, max_rank=%d, cegar_xs=%d)...\n",
               nw2 * 64, mr2, N_CEGAR);
        fflush(stdout);
        int h0 = N_HITS;
        run_reverse_scan(tr2, safe, 1, mr2, 1, 2, verified_solved, 0, 0, N_OPS);
        free_trace(tr2); free(xs2);
        verify_hits_range(h0, max_x, verified_solved);
    }

    /* STAGE 2L + 2.5: Local overlapping windows Z+CZ + STRICTLY CAUSAL 1-CCZ (with CEGAR!) */
    if (!smoke) {
        int nwL = 192;   /* M=12,288! */
        int mrL = 9500;  /* leaves >= 2,788 check bits! */
        uint32_t *xsL = (uint32_t*)malloc((size_t)(nwL * 64) * sizeof(uint32_t));
        gen_inputs(nwL * 64, xsL, 0x20261203feedfaceULL);
        ForwardTrace *trL = run_forward_trace(nwL, xsL, safe);
        printf("[STAGE2L+2.5] Local Z+CZ + STRICT CAUSAL 1-CCZ (M=%d, max_rank=%d, cegar_xs=%d)...\n",
               nwL * 64, mrL, N_CEGAR);
        fflush(stdout);
        int win_starts[] = {N_OPS, 32500, 29000, 26000, 23000, 20000, 17000, 14000, 11000};
        int win_stops[]  = {28000, 26000, 22500, 20000, 17000, 14000, 11000,  8500,  6400};
        int nwins = (int)(sizeof(win_starts) / sizeof(win_starts[0]));
        int h0 = N_HITS;
        for (int wi = 0; wi < nwins; wi++) {
            int st = win_starts[wi], sp = win_stops[wi];
            if (st > N_OPS) st = N_OPS;
            printf("  [Window %d/%d] ops %d -> %d\n", wi + 1, nwins, st, sp);
            fflush(stdout);
            run_reverse_scan(trL, safe, 1, mrL, 1, 3, verified_solved, 1, sp, st);
        }
        free_trace(trL); free(xsL);
        verify_hits_range(h0, max_x, verified_solved);
    }

    save_hits_json(out_json, max_x);
    printf("[ALL DONE] Total exact-verified hits: ");
    int ok_cnt = 0;
    for (int k = 0; k < N_TARGETS; k++) if (verified_solved[k]) ok_cnt++;
    printf("%d / %d targets!\n", ok_cnt, N_TARGETS);
    fflush(stdout);

    free(verified_solved); free(safe);
    return 0;
}
'''

RUNNER_TEMPLATE = r'''#!/usr/bin/env python3
"""
Standalone runner for V2 Full-Circuit C99 Reverse-Time GF(2) Deferred Clifford
Repayment Scanner (Strict Causal 1-CCZ + CEGAR + b1408 + Live Streaming).
"""
import base64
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
    hmr_info = {}
    bit_parents = defaultdict(set)
    costly_by_cond = []
    ccz_targets = []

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

        assert len(cond) <= 12
        ops.append((line_no, kind, q0, q1, q2, b_out, len(cond), cond))

        if cond and op in ("CCX", "CCZ", "Z_POW") and line_no < 34596:
            # Skip Clifford Z_POW 0.5/1.5
            if op == "Z_POW" and core[2] in ("0.5", "1.5"):
                pass
            else:
                costly_by_cond.append((op_idx, line_no, op, tuple(cond)))
        if cond and op == "CCZ" and line_no < 34596:
            ccz_targets.append((op_idx, line_no, q0, q1, q2, tuple(cond)))

    def get_anc(b, seen=None):
        if seen is None: seen = set()
        if b in seen: return set()
        seen.add(b)
        res = set()
        if b in hmr_info: res.add(b)
        for p in bit_parents[b]:
            res |= get_anc(p, seen)
        return res

    hmr_guards = defaultdict(lambda: [0, 0, 0])
    for op_idx, line_no, op, cond in costly_by_cond:
        ancs = set()
        for c in cond: ancs |= get_anc(c)
        for h in ancs:
            if op == "CCX": hmr_guards[h][0] += 1
            elif op == "CCZ": hmr_guards[h][1] += 1
            else: hmr_guards[h][2] += 1

    targets = []
    seen_hmr = set()
    for b_cal, tag in [(291, "CALIB_b291"), (1179, "CALIB_b1179")]:
        if b_cal in hmr_info:
            op_idx, line_no, q0, _ = hmr_info[b_cal]
            targets.append((len(targets), op_idx, line_no, 0, q0, 0, 0, b_cal, 0, 0, 0, 1, tag))
            seen_hmr.add(b_cal)

    for b_h in sorted(hmr_guards.keys(), key=lambda b: hmr_info[b][1]):
        if b_h in seen_hmr: continue
        op_idx, line_no, q0, _ = hmr_info[b_h]
        nccx, nccz, nzpow = hmr_guards[b_h]
        targets.append((len(targets), op_idx, line_no, 0, q0, 0, 0, b_h, nccx, nccz, nzpow, 0, f"HMR_b{b_h}_q{q0}"))
        seen_hmr.add(b_h)

    for op_idx, line_no, q0, q1, q2, cond in ccz_targets:
        cstr = "_".join(f"b{c}" for c in cond[:2])
        targets.append((len(targets), op_idx, line_no, 1, q0, q1, q2, cond[0], 0, 1, 0, 0, f"CCZ_L{line_no}_{cstr}"))

    with open(bin_path, "wb") as f:
        f.write(struct.pack("<i", len(ops)))
        for line_no, kind, q0, q1, q2, b_out, ncond, cond in ops:
            cpad = list(cond) + [0] * (12 - len(cond))
            f.write(struct.pack("<iBBBBHBx12H", line_no, kind, q0, q1, q2, b_out, ncond, *cpad))
        f.write(struct.pack("<i", len(targets)))
        for tg in targets:
            tid, op_idx, line_no, kind, q0, q1, q2, bit_id, nccx, nccz, nzpow, is_cal, lbl = tg
            lb = lbl.encode("ascii")[:63]
            lb = lb + b"\x00" * (64 - len(lb))
            f.write(struct.pack("<12i64s", tid, op_idx, line_no, kind, q0, q1, q2, bit_id, nccx, nccz, nzpow, is_cal, lb))

    print(f"[PACK] Wrote {len(ops)} ops and {len(targets)} targets to {bin_path}", flush=True)

def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("smoke", "full"):
        mode = sys.argv[1]
        out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("/content/deferred_scan_v2_out")
    else:
        mode = "full"
        out_dir = Path("/content/deferred_scan_v2_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    kmx_text = zlib.decompress(base64.b64decode(KMX_ZLIB_B64)).decode("utf-8")
    bin_path = out_dir / "ops.bin"
    parse_kmx_to_bin(kmx_text, bin_path)

    c_path = out_dir / "deferred_scan_v2.c"
    exe_path = out_dir / "deferred_scan_v2"
    json_path = out_dir / "verified_hits_v2.json"
    c_path.write_text(C_SRC)

    cc = "gcc" if subprocess.run(["which", "gcc"], capture_output=True).returncode == 0 else "clang"
    cmd = [cc, "-O3", "-march=native", str(c_path), "-o", str(exe_path)]
    print("[BUILD]", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("STDERR:", r.stderr, flush=True)
        sys.exit(r.returncode)

    t0 = time.time()
    print(f"[RUN] {exe_path} {bin_path} {json_path} {mode}", flush=True)
    proc = subprocess.Popen(
        [str(exe_path), str(bin_path), str(json_path), mode],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    )
    for line in proc.stdout:
        print(line, end="", flush=True)
    rc = proc.wait()
    print(f"[DONE] rc={rc} wall={time.time()-t0:.2f}s", flush=True)
    if rc != 0:
        sys.exit(rc)

if __name__ == "__main__":
    main()
'''

def main():
    kmx_bytes = KMX_PATH.read_bytes()
    b64 = base64.b64encode(zlib.compress(kmx_bytes, level=9)).decode("ascii")
    script = RUNNER_TEMPLATE.replace("__KMX_ZLIB_B64__", b64).replace("__C_SRC_REPR__", repr(C_SOURCE))
    OUT_SCRIPT.parent.mkdir(parents=True, exist_ok=True)
    OUT_SCRIPT.write_text(script)
    print(f"Packed {OUT_SCRIPT} ({len(script):,} bytes)")

if __name__ == "__main__":
    main()
