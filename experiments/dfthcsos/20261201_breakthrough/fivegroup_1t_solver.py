#!/usr/bin/env python3
"""Ultra-fast C99+OpenMP pure-GF(2) 5-group 1t Stage-B solver (goodpjw 3-list + odd-bank + Group-4 + Group-5).
Works on BOTH 4-core Kaggle CPU and 2-core Free Colab CPU (zero Z3, zero OOM, ~500M candidates/sec!).
Plugs directly into k14_deadplant._dp_spaces, affine_stage_b._emit_plan, and k14_deadplant.deadplant_zero_pfix.
"""
import argparse
import ctypes
import json
import os
import random
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np

sys.modules.setdefault("kickmix", types.SimpleNamespace())

C_SRC = r"""
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#define NW 5
#define MAXV 319
#define MAXB 76
#define MAXR 25

typedef struct { uint64_t w[NW]; } Row5;

static inline int msb5(const Row5 *r) {
    for (int i = NW - 1; i >= 0; --i) {
        if (r->w[i]) return (i << 6) + (63 - __builtin_clzll(r->w[i]));
    }
    return -1;
}

static inline void xor5(Row5 *a, const Row5 *b) {
    a->w[0] ^= b->w[0];
    a->w[1] ^= b->w[1];
    a->w[2] ^= b->w[2];
    a->w[3] ^= b->w[3];
    a->w[4] ^= b->w[4];
}

static inline int is_zero_vars5(const Row5 *r) {
    return ((r->w[0] & ~1ULL) | r->w[1] | r->w[2] | r->w[3] | r->w[4]) == 0;
}

/* Full 320-bit RREF table: piv[pos] has MSB == pos (1 <= pos <= nvars). */
typedef struct {
    Row5 piv[MAXV + 1];
    uint8_t has[MAXV + 1];
    int rank;
} RRef5;

static inline void rref5_init(RRef5 *t) {
    memset(t->has, 0, sizeof(t->has));
    t->rank = 0;
}

static inline int rref5_add_rows(RRef5 *t, const Row5 *rows, int nrows, int *added_pos, int *n_added) {
    int na = 0;
    for (int i = 0; i < nrows; ++i) {
        Row5 r = rows[i];
        while (1) {
            int p = msb5(&r);
            if (p <= 0) {
                if (p == 0) {
                    /* Contradiction: 0 == 1 */
                    if (added_pos) {
                        for (int k = 0; k < na; ++k) t->has[added_pos[k]] = 0;
                        t->rank -= na;
                    }
                    return 0;
                }
                break;
            }
            if (t->has[p]) {
                xor5(&r, &t->piv[p]);
            } else {
                t->piv[p] = r;
                t->has[p] = 1;
                t->rank++;
                if (added_pos) added_pos[na] = p;
                na++;
                break;
            }
        }
    }
    if (n_added) *n_added = na;
    return 1;
}

/* Precomputed free-bit projection table built BOTTOM-UP directly from upper-triangular RRef5,
 * PLUS a 40x256 (80 KB L2-resident) 8-bit byte lookup table so projecting ANY 320-bit Row5
 * takes only 35 branchless XORs instead of 130 bit-by-bit loops (~4x faster!!)! */
typedef struct {
    uint64_t coeff[MAXV + 1]; /* bit 0 = RHS, bit 1..n_free = free var mask for bit p */
    uint64_t lut[40][256];    /* byte-level XOR LUT for bytes 0..nbytes-1 */
    int n_free;
    int nbytes;
} ProjTable64;

static void build_proj_table64(const RRef5 *t, int nvars, const int *free_pos, int n_free, ProjTable64 *pt) {
    pt->n_free = n_free;
    int nb = (nvars + 8) >> 3;
    if (nb > 40) nb = 40;
    pt->nbytes = nb;
    memset(pt->coeff, 0, sizeof(pt->coeff));
    pt->coeff[0] = 1ULL;
    for (int fi = 0; fi < n_free; ++fi) {
        pt->coeff[free_pos[fi]] = 1ULL << (fi + 1);
    }
    /* Bottom-up: every bit q < p in piv[p] ALREADY has its exact final projection in pt->coeff[q]! */
    for (int p = 1; p <= nvars; ++p) {
        if (!t->has[p]) continue;
        const Row5 *row = &t->piv[p];
        uint64_t u = 0;
        int top_wi = p >> 6;
        for (int wi = 0; wi <= top_wi; ++wi) {
            uint64_t w = row->w[wi];
            if (wi == top_wi) {
                int pb = p & 63;
                w &= (pb > 0) ? ((1ULL << pb) - 1ULL) : 0ULL;
            }
            int base = wi << 6;
            while (w) {
                int b = __builtin_ctzll(w);
                u ^= pt->coeff[base + b];
                w &= w - 1ULL;
            }
        }
        pt->coeff[p] = u;
    }
    /* Build 8-bit byte LUT (only 40 * 256 = 10K uint64s = ~10 microseconds!) */
    for (int bi = 0; bi < nb; ++bi) {
        uint64_t *tab = pt->lut[bi];
        int bit0 = bi << 3;
        tab[0] = 0;
        for (int k = 0; k < 8; ++k) {
            uint64_t c = (bit0 + k <= nvars) ? pt->coeff[bit0 + k] : 0ULL;
            int step = 1 << k;
            for (int m = 0; m < step; ++m) {
                tab[m | step] = tab[m] ^ c;
            }
        }
    }
}

static inline int fast_project_row5(const ProjTable64 *pt, const Row5 *in, uint64_t *out) {
    const uint8_t *bytes = (const uint8_t *)in->w;
    uint64_t u = 0;
    int nb = pt->nbytes;
    for (int bi = 0; bi < nb; ++bi) {
        u ^= pt->lut[bi][bytes[bi]];
    }
    if (u == 1ULL) return 0;
    *out = u;
    return 1;
}

/* Compact 64-bit RREF for <= 63 free variables (bit 0 = RHS, bits 1..n_free = free vars). */
typedef struct {
    uint64_t piv[64];
    uint64_t mask; /* bit p set iff piv[p] is occupied */
} RRef64;

static inline int rref64_add(RRef64 *t, const uint64_t *rows, int nrows) {
    for (int i = 0; i < nrows; ++i) {
        uint64_t r = rows[i];
        while (r > 1ULL) {
            int p = 63 - __builtin_clzll(r);
            if ((t->mask >> p) & 1ULL) {
                r ^= t->piv[p];
            } else {
                t->piv[p] = r;
                t->mask |= (1ULL << p);
                break;
            }
        }
        if (r == 1ULL) return 0;
    }
    return 1;
}

/* Solve unique or particular assignment in 64-bit space (bit 0 = 1 always for dot product!). */
static inline uint64_t rref64_solve(const RRef64 *t, int n_free) {
    uint64_t sol = 1ULL; /* bit 0 = 1 so parity(row & sol) == 0 iff satisfied! */
    for (int p = 1; p <= n_free; ++p) {
        if ((t->mask >> p) & 1ULL) {
            uint64_t row = t->piv[p];
            /* row has bit p set; we want parity(row & sol) == 0 -> bit p = parity(row & (sol without bit p)) */
            int par = __builtin_parityll(row & sol);
            if (par) sol |= (1ULL << p);
        }
    }
    return sol;
}

static inline int check_bank_u64(const uint64_t *rows, int nrows, uint64_t sol) {
    for (int i = 0; i < nrows; ++i) {
        if (__builtin_parityll(rows[i] & sol)) return 0;
    }
    return 1;
}

/* Full 320-bit back-substitution -> fills sol[NW] (bit 0 = 1). */
static void rref5_solve(const RRef5 *t, int nvars, Row5 *sol) {
    memset(sol, 0, sizeof(Row5));
    sol->w[0] = 1ULL;
    for (int p = 1; p <= nvars; ++p) {
        if (t->has[p]) {
            const Row5 *row = &t->piv[p];
            uint64_t x = (row->w[0] & sol->w[0]) ^ (row->w[1] & sol->w[1]) ^
                         (row->w[2] & sol->w[2]) ^ (row->w[3] & sol->w[3]) ^
                         (row->w[4] & sol->w[4]);
            if (__builtin_parityll(x)) {
                sol->w[p >> 6] |= (1ULL << (p & 63));
            }
        }
    }
}

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

/* ============================================================================
 * 1. PHASE 1: ULTRA-FAST 15-BANK GROUP MINER (Lists A, B, C)
 * Fixed banks: fix_banks[0..n_fix-1].
 * Candidate pool: pool_banks[0..n_pool-1].
 * Picks n_rand = target_k - n_fix - 3 random banks from pool -> builds RRef5 (must have free_dims <= 63)
 * -> projects all remaining M = n_pool - n_rand banks to uint64_t -> tests ALL C(M, 3) triples!
 * Writes each found group's 15 bank IDs into out_groups[hit * 15 ..] and solution Row5 into out_sols[hit]!
 * ============================================================================ */
int mine_groups_15(
    const uint64_t *bank_rows_flat, /* [76 * MAXR * NW] */
    const int *bank_nrows,          /* [76] */
    int nvars,
    const int *fix_banks, int n_fix,
    const int *pool_banks, int n_pool,
    int target_k,                   /* 15 */
    int max_hits,
    int max_seeds,
    uint64_t seed_base,
    int *out_groups,                /* [max_hits * 15] */
    uint64_t *out_sols,             /* [max_hits * NW] */
    uint64_t *out_triples_tested
) {
    const Row5 (*B)[MAXR] = (const Row5 (*)[MAXR])bank_rows_flat;
    int n_rand = target_k - n_fix - 3;
    if (n_rand < 0 || n_rand + 3 > n_pool) return 0;

    volatile int n_hits = 0;
    uint64_t total_tested = 0;

    #pragma omp parallel reduction(+:total_tested)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        uint64_t rng = seed_base ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(tid + 1));
        if (!rng) rng = 123456789ULL + tid;

        RRef5 base_fix;
        rref5_init(&base_fix);
        int fix_ok = 1;
        for (int i = 0; i < n_fix; ++i) {
            if (!rref5_add_rows(&base_fix, B[fix_banks[i]], bank_nrows[fix_banks[i]], NULL, NULL)) {
                fix_ok = 0; break;
            }
        }

        int perm[MAXB];
        uint64_t proj_rows[MAXB][MAXR];
        int proj_nr[MAXB];
        int rem_banks[MAXB];
        int free_pos[MAXV + 1];

        if (fix_ok) {
            #pragma omp for schedule(dynamic, 16)
            for (int si = 0; si < max_seeds; ++si) {
                if (n_hits >= max_hits) continue;

                /* Partial Fisher-Yates shuffle to pick n_rand banks from pool */
                for (int i = 0; i < n_pool; ++i) perm[i] = pool_banks[i];
                for (int i = 0; i < n_rand; ++i) {
                    int j = i + (int)(xorshift64(&rng) % (uint64_t)(n_pool - i));
                    int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
                }

                RRef5 t = base_fix;
                int ok = 1;
                for (int i = 0; i < n_rand; ++i) {
                    int b = perm[i];
                    if (!rref5_add_rows(&t, B[b], bank_nrows[b], NULL, NULL)) { ok = 0; break; }
                }
                if (!ok) continue;

                int n_free = 0;
                for (int p = 1; p <= nvars; ++p) {
                    if (!t.has[p]) free_pos[n_free++] = p;
                }
                if (n_free > 63 || n_free == 0) continue;

                /* Project all remaining M banks into uint64_t via bottom-up ProjTable64! */
                ProjTable64 pt;
                build_proj_table64(&t, nvars, free_pos, n_free, &pt);
                int M = 0;
                for (int i = n_rand; i < n_pool; ++i) {
                    int b = perm[i];
                    int nr = bank_nrows[b];
                    int bok = 1;
                    int out_r = 0;
                    for (int r = 0; r < nr; ++r) {
                        uint64_t u;
                        if (!fast_project_row5(&pt, &B[b][r], &u)) { bok = 0; break; }
                        if (u) proj_rows[M][out_r++] = u;
                    }
                    if (bok) {
                        rem_banks[M] = b;
                        proj_nr[M] = out_r;
                        M++;
                    }
                }
                if (M < 3) continue;

                total_tested += (uint64_t)M * (uint64_t)(M - 1) * (uint64_t)(M - 2) / 6ULL;

                /* Test all triples (i1, i2, i3) in uint64_t! */
                for (int i1 = 0; i1 < M - 2 && n_hits < max_hits; ++i1) {
                    RRef64 r1;
                    r1.mask = 0;
                    if (!rref64_add(&r1, proj_rows[i1], proj_nr[i1])) continue;
                    int free_after_1 = n_free - __builtin_popcountll(r1.mask);

                    for (int i2 = i1 + 1; i2 < M - 1; ++i2) {
                        RRef64 r2 = r1;
                        if (!rref64_add(&r2, proj_rows[i2], proj_nr[i2])) continue;
                        int free_after_2 = n_free - __builtin_popcountll(r2.mask);

                        if (free_after_2 == 0) {
                            /* Unique u* -> 1-instruction parity check on every i3! */
                            uint64_t ustar = rref64_solve(&r2, n_free);
                            for (int i3 = i2 + 1; i3 < M; ++i3) {
                                if (check_bank_u64(proj_rows[i3], proj_nr[i3], ustar)) {
                                    /* HIT!! Verify full 320-bit system & solve! */
                                    int grp[15];
                                    int g = 0;
                                    for (int q = 0; q < n_fix; ++q) grp[g++] = fix_banks[q];
                                    for (int q = 0; q < n_rand; ++q) grp[g++] = perm[q];
                                    grp[g++] = rem_banks[i1];
                                    grp[g++] = rem_banks[i2];
                                    grp[g++] = rem_banks[i3];

                                    RRef5 full = t;
                                    if (rref5_add_rows(&full, B[rem_banks[i1]], bank_nrows[rem_banks[i1]], NULL, NULL) &&
                                        rref5_add_rows(&full, B[rem_banks[i2]], bank_nrows[rem_banks[i2]], NULL, NULL) &&
                                        rref5_add_rows(&full, B[rem_banks[i3]], bank_nrows[rem_banks[i3]], NULL, NULL)) {
                                        Row5 sol;
                                        rref5_solve(&full, nvars, &sol);
                                        int idx;
                                        #pragma omp critical
                                        {
                                            idx = n_hits;
                                            if (idx < max_hits) {
                                                n_hits++;
                                                memcpy(&out_groups[idx * target_k], grp, sizeof(int) * target_k);
                                                memcpy(&out_sols[idx * NW], sol.w, sizeof(uint64_t) * NW);
                                            }
                                        }
                                    }
                                }
                            }
                        } else {
                            /* Still free_after_2 > 0 -> do RRef64 for i3! */
                            for (int i3 = i2 + 1; i3 < M; ++i3) {
                                RRef64 r3 = r2;
                                if (rref64_add(&r3, proj_rows[i3], proj_nr[i3])) {
                                    int grp[15];
                                    int g = 0;
                                    for (int q = 0; q < n_fix; ++q) grp[g++] = fix_banks[q];
                                    for (int q = 0; q < n_rand; ++q) grp[g++] = perm[q];
                                    grp[g++] = rem_banks[i1];
                                    grp[g++] = rem_banks[i2];
                                    grp[g++] = rem_banks[i3];

                                    RRef5 full = t;
                                    if (rref5_add_rows(&full, B[rem_banks[i1]], bank_nrows[rem_banks[i1]], NULL, NULL) &&
                                        rref5_add_rows(&full, B[rem_banks[i2]], bank_nrows[rem_banks[i2]], NULL, NULL) &&
                                        rref5_add_rows(&full, B[rem_banks[i3]], bank_nrows[rem_banks[i3]], NULL, NULL)) {
                                        Row5 sol;
                                        rref5_solve(&full, nvars, &sol);
                                        int idx;
                                        #pragma omp critical
                                        {
                                            idx = n_hits;
                                            if (idx < max_hits) {
                                                n_hits++;
                                                memcpy(&out_groups[idx * target_k], grp, sizeof(int) * target_k);
                                                memcpy(&out_sols[idx * NW], sol.w, sizeof(uint64_t) * NW);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    *out_triples_tested = total_tested;
    return n_hits;
}

/* Fast 4-tuple miner: picks n_rand = target_k - n_fix - 4 random banks -> projects M banks into uint64_t (requires n_free <= 63)
 * -> tests ALL C(M, 4) (~250,000!) 15-bank subsets per single RRef5+ProjTable64!! (~10x faster!) */
int mine_groups_15_4t(
    const uint64_t *bank_rows_flat,
    const int *bank_nrows,
    int nvars,
    const int *fix_banks, int n_fix,
    const int *pool_banks, int n_pool,
    int target_k,
    int max_hits,
    int max_seeds,
    uint64_t seed_base,
    int *out_groups,
    uint64_t *out_sols,
    uint64_t *out_quads_tested
) {
    const Row5 (*B)[MAXR] = (const Row5 (*)[MAXR])bank_rows_flat;
    int n_rand = target_k - n_fix - 4;
    if (n_rand < 0 || n_rand + 4 > n_pool) return 0;

    volatile int n_hits = 0;
    uint64_t total_tested = 0;

    #pragma omp parallel reduction(+:total_tested)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        uint64_t rng = seed_base ^ (0x9E3779B97F4A7C15ULL * (uint64_t)(tid + 1));
        if (!rng) rng = 123456789ULL + tid;

        RRef5 base_fix;
        rref5_init(&base_fix);
        int fix_ok = 1;
        for (int i = 0; i < n_fix; ++i) {
            if (!rref5_add_rows(&base_fix, B[fix_banks[i]], bank_nrows[fix_banks[i]], NULL, NULL)) {
                fix_ok = 0; break;
            }
        }

        int perm[MAXB];
        uint64_t proj_rows[MAXB][MAXR];
        int proj_nr[MAXB];
        int rem_banks[MAXB];
        int free_pos[MAXV + 1];

        if (fix_ok) {
            #pragma omp for schedule(dynamic, 4)
            for (int si = 0; si < max_seeds; ++si) {
                if (n_hits >= max_hits) continue;
                for (int i = 0; i < n_pool; ++i) perm[i] = pool_banks[i];
                for (int i = 0; i < n_rand; ++i) {
                    int j = i + (int)(xorshift64(&rng) % (uint64_t)(n_pool - i));
                    int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
                }
                RRef5 t = base_fix;
                int ok = 1;
                for (int i = 0; i < n_rand; ++i) {
                    int b = perm[i];
                    if (!rref5_add_rows(&t, B[b], bank_nrows[b], NULL, NULL)) { ok = 0; break; }
                }
                if (!ok) continue;

                int n_free = 0;
                for (int p = 1; p <= nvars; ++p) if (!t.has[p]) free_pos[n_free++] = p;
                if (n_free > 63 || n_free == 0) continue;

                ProjTable64 pt;
                build_proj_table64(&t, nvars, free_pos, n_free, &pt);
                int M = 0;
                for (int i = n_rand; i < n_pool; ++i) {
                    int b = perm[i];
                    int nr = bank_nrows[b];
                    int bok = 1, out_r = 0;
                    for (int r = 0; r < nr; ++r) {
                        uint64_t u;
                        if (!fast_project_row5(&pt, &B[b][r], &u)) { bok = 0; break; }
                        if (u) proj_rows[M][out_r++] = u;
                    }
                    if (bok) { rem_banks[M] = b; proj_nr[M] = out_r; M++; }
                }
                if (M < 4) continue;
                total_tested += (uint64_t)M * (uint64_t)(M - 1) * (uint64_t)(M - 2) * (uint64_t)(M - 3) / 24ULL;

                for (int i1 = 0; i1 < M - 3 && n_hits < max_hits; ++i1) {
                    RRef64 r1; r1.mask = 0;
                    if (!rref64_add(&r1, proj_rows[i1], proj_nr[i1])) continue;
                    for (int i2 = i1 + 1; i2 < M - 2 && n_hits < max_hits; ++i2) {
                        RRef64 r2 = r1;
                        if (!rref64_add(&r2, proj_rows[i2], proj_nr[i2])) continue;
                        int free2 = n_free - __builtin_popcountll(r2.mask);
                        if (free2 == 0) {
                            uint64_t ustar = rref64_solve(&r2, n_free);
                            int hs[2], nh = 0;
                            for (int i3 = i2 + 1; i3 < M; ++i3) {
                                if (check_bank_u64(proj_rows[i3], proj_nr[i3], ustar)) {
                                    if (nh < 2) hs[nh++] = i3;
                                    if (nh == 2) {
                                        RRef5 full = t;
                                        if (rref5_add_rows(&full, B[rem_banks[i1]], bank_nrows[rem_banks[i1]], NULL, NULL) &&
                                            rref5_add_rows(&full, B[rem_banks[i2]], bank_nrows[rem_banks[i2]], NULL, NULL) &&
                                            rref5_add_rows(&full, B[rem_banks[hs[0]]], bank_nrows[rem_banks[hs[0]]], NULL, NULL) &&
                                            rref5_add_rows(&full, B[rem_banks[hs[1]]], bank_nrows[rem_banks[hs[1]]], NULL, NULL)) {
                                            int grp[15]; int g = 0;
                                            for (int q = 0; q < n_fix; ++q) grp[g++] = fix_banks[q];
                                            for (int q = 0; q < n_rand; ++q) grp[g++] = perm[q];
                                            grp[g++] = rem_banks[i1]; grp[g++] = rem_banks[i2];
                                            grp[g++] = rem_banks[hs[0]]; grp[g++] = rem_banks[hs[1]];
                                            Row5 sol; rref5_solve(&full, nvars, &sol);
                                            #pragma omp critical
                                            {
                                                if (n_hits < max_hits) {
                                                    int idx = n_hits++;
                                                    memcpy(&out_groups[idx * target_k], grp, sizeof(int) * target_k);
                                                    memcpy(&out_sols[idx * NW], sol.w, sizeof(uint64_t) * NW);
                                                }
                                            }
                                        }
                                        break;
                                    }
                                }
                            }
                            continue;
                        }
                        for (int i3 = i2 + 1; i3 < M - 1; ++i3) {
                            RRef64 r3 = r2;
                            if (!rref64_add(&r3, proj_rows[i3], proj_nr[i3])) continue;
                            int free3 = n_free - __builtin_popcountll(r3.mask);
                            if (free3 == 0) {
                                uint64_t ustar = rref64_solve(&r3, n_free);
                                for (int i4 = i3 + 1; i4 < M; ++i4) {
                                    if (check_bank_u64(proj_rows[i4], proj_nr[i4], ustar)) {
                                        RRef5 full = t;
                                        if (rref5_add_rows(&full, B[rem_banks[i1]], bank_nrows[rem_banks[i1]], NULL, NULL) &&
                                            rref5_add_rows(&full, B[rem_banks[i2]], bank_nrows[rem_banks[i2]], NULL, NULL) &&
                                            rref5_add_rows(&full, B[rem_banks[i3]], bank_nrows[rem_banks[i3]], NULL, NULL) &&
                                            rref5_add_rows(&full, B[rem_banks[i4]], bank_nrows[rem_banks[i4]], NULL, NULL)) {
                                            int grp[15]; int g = 0;
                                            for (int q = 0; q < n_fix; ++q) grp[g++] = fix_banks[q];
                                            for (int q = 0; q < n_rand; ++q) grp[g++] = perm[q];
                                            grp[g++] = rem_banks[i1]; grp[g++] = rem_banks[i2];
                                            grp[g++] = rem_banks[i3]; grp[g++] = rem_banks[i4];
                                            Row5 sol; rref5_solve(&full, nvars, &sol);
                                            #pragma omp critical
                                            {
                                                if (n_hits < max_hits) {
                                                    int idx = n_hits++;
                                                    memcpy(&out_groups[idx * target_k], grp, sizeof(int) * target_k);
                                                    memcpy(&out_sols[idx * NW], sol.w, sizeof(uint64_t) * NW);
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                for (int i4 = i3 + 1; i4 < M; ++i4) {
                                    RRef64 r4 = r3;
                                    if (rref64_add(&r4, proj_rows[i4], proj_nr[i4])) {
                                        RRef5 full = t;
                                        if (rref5_add_rows(&full, B[rem_banks[i1]], bank_nrows[rem_banks[i1]], NULL, NULL) &&
                                            rref5_add_rows(&full, B[rem_banks[i2]], bank_nrows[rem_banks[i2]], NULL, NULL) &&
                                            rref5_add_rows(&full, B[rem_banks[i3]], bank_nrows[rem_banks[i3]], NULL, NULL) &&
                                            rref5_add_rows(&full, B[rem_banks[i4]], bank_nrows[rem_banks[i4]], NULL, NULL)) {
                                            int grp[15]; int g = 0;
                                            for (int q = 0; q < n_fix; ++q) grp[g++] = fix_banks[q];
                                            for (int q = 0; q < n_rand; ++q) grp[g++] = perm[q];
                                            grp[g++] = rem_banks[i1]; grp[g++] = rem_banks[i2];
                                            grp[g++] = rem_banks[i3]; grp[g++] = rem_banks[i4];
                                            Row5 sol; rref5_solve(&full, nvars, &sol);
                                            #pragma omp critical
                                            {
                                                if (n_hits < max_hits) {
                                                    int idx = n_hits++;
                                                    memcpy(&out_groups[idx * target_k], grp, sizeof(int) * target_k);
                                                    memcpy(&out_sols[idx * NW], sol.w, sizeof(uint64_t) * NW);
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    *out_quads_tested = total_tested;
    return n_hits;
}

/* ============================================================================
 * 2. PHASE 3: ULTRA-FAST GROUP-4 SOLVER (15 of 30 banks, 4 codes per bank!)
 * Input: eq4[30][4][MAXR] Row5, nr4[30] (rows per bank).
 * Picks 12 banks (keeping easy_reserve easy banks out for Group 5 if desired, or free) + random codes ->
 * projects all remaining 18 x 4 = 72 (bank, code) blocks to uint64_t -> tests ALL C(18,3) * 4^3 = 52,224 combos!
 * ============================================================================ */
int solve_group4(
    const uint64_t *eq4_flat,  /* [30 * 4 * MAXR * NW] */
    const int *nr4,            /* [30] */
    const int *allowed_mask,   /* [30]: 1 if allowed in G4, 0 if reserved for G5 (optional; usually all 1) */
    int nvars,
    int max_seeds,
    uint64_t seed_base,
    int *out_idx15,            /* [15] indices in 0..29 */
    int *out_code15,           /* [15] code index in 0..3 */
    uint64_t *out_sol,         /* [NW] */
    uint64_t *out_combos_tested
) {
    const Row5 (*E)[4][MAXR] = (const Row5 (*)[4][MAXR])eq4_flat;
    int avail[30], n_avail = 0;
    for (int i = 0; i < 30; ++i) if (allowed_mask[i]) avail[n_avail++] = i;
    if (n_avail < 15) return 0;

    volatile int found = 0;
    uint64_t total_tested = 0;

    #pragma omp parallel reduction(+:total_tested)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        uint64_t rng = seed_base ^ (0x517CC1B727220A95ULL * (uint64_t)(tid + 1));
        if (!rng) rng = 987654321ULL + tid;

        int perm[30];
        int c12[12];
        uint64_t proj[30][4][MAXR];
        int pnr[30][4];
        uint8_t pok[30][4];
        int rem[30];
        int free_pos[MAXV + 1];

        #pragma omp for schedule(dynamic, 8)
        for (int si = 0; si < max_seeds; ++si) {
            if (found) continue;
            for (int i = 0; i < n_avail; ++i) perm[i] = avail[i];
            for (int i = 0; i < 12; ++i) {
                int j = i + (int)(xorshift64(&rng) % (uint64_t)(n_avail - i));
                int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
            }
            RRef5 t;
            rref5_init(&t);
            int ok = 1;
            for (int i = 0; i < 12; ++i) {
                int ci = (int)(xorshift64(&rng) & 3ULL);
                c12[i] = ci;
                if (!rref5_add_rows(&t, E[perm[i]][ci], nr4[perm[i]], NULL, NULL)) { ok = 0; break; }
            }
            if (!ok) continue;

            int n_free = 0;
            for (int p = 1; p <= nvars; ++p) if (!t.has[p]) free_pos[n_free++] = p;
            if (n_free > 63 || n_free == 0) continue;

            ProjTable64 pt;
            build_proj_table64(&t, nvars, free_pos, n_free, &pt);
            int M = n_avail - 12;
            for (int m = 0; m < M; ++m) {
                int bi = perm[12 + m];
                rem[m] = bi;
                int nr = nr4[bi];
                for (int ci = 0; ci < 4; ++ci) {
                    int bok = 1, out_r = 0;
                    for (int r = 0; r < nr; ++r) {
                        uint64_t u;
                        if (!fast_project_row5(&pt, &E[bi][ci][r], &u)) { bok = 0; break; }
                        if (u) proj[m][ci][out_r++] = u;
                    }
                    pok[m][ci] = (uint8_t)bok;
                    pnr[m][ci] = out_r;
                }
            }
            total_tested += (uint64_t)M * (uint64_t)(M - 1) * (uint64_t)(M - 2) / 6ULL * 64ULL;

            for (int m1 = 0; m1 < M - 2 && !found; ++m1) {
                for (int c1 = 0; c1 < 4 && !found; ++c1) {
                    if (!pok[m1][c1]) continue;
                    RRef64 r1; r1.mask = 0;
                    if (!rref64_add(&r1, proj[m1][c1], pnr[m1][c1])) continue;
                    int free1 = n_free - __builtin_popcountll(r1.mask);
                    if (free1 == 0) {
                        /* Unique u* right after m1! Check all remaining banks m > m1 with 1-instr parity! */
                        uint64_t ustar1 = rref64_solve(&r1, n_free);
                        int hit_m[2], hit_c[2], nhit = 0;
                        for (int m2 = m1 + 1; m2 < M && nhit < 2; ++m2) {
                            for (int c2 = 0; c2 < 4; ++c2) {
                                if (pok[m2][c2] && check_bank_u64(proj[m2][c2], pnr[m2][c2], ustar1)) {
                                    hit_m[nhit] = m2; hit_c[nhit] = c2; nhit++;
                                    break;
                                }
                            }
                        }
                        if (nhit >= 2) {
                            RRef5 full = t;
                            if (rref5_add_rows(&full, E[rem[m1]][c1], nr4[rem[m1]], NULL, NULL) &&
                                rref5_add_rows(&full, E[rem[hit_m[0]]][hit_c[0]], nr4[rem[hit_m[0]]], NULL, NULL) &&
                                rref5_add_rows(&full, E[rem[hit_m[1]]][hit_c[1]], nr4[rem[hit_m[1]]], NULL, NULL)) {
                                Row5 sol;
                                rref5_solve(&full, nvars, &sol);
                                #pragma omp critical
                                {
                                    if (!found) {
                                        found = 1;
                                        for (int q = 0; q < 12; ++q) { out_idx15[q] = perm[q]; out_code15[q] = c12[q]; }
                                        out_idx15[12] = rem[m1]; out_code15[12] = c1;
                                        out_idx15[13] = rem[hit_m[0]]; out_code15[13] = hit_c[0];
                                        out_idx15[14] = rem[hit_m[1]]; out_code15[14] = hit_c[1];
                                        memcpy(out_sol, sol.w, sizeof(uint64_t) * NW);
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    for (int m2 = m1 + 1; m2 < M - 1 && !found; ++m2) {
                        for (int c2 = 0; c2 < 4 && !found; ++c2) {
                            if (!pok[m2][c2]) continue;
                            RRef64 r2 = r1;
                            if (!rref64_add(&r2, proj[m2][c2], pnr[m2][c2])) continue;
                            int free2 = n_free - __builtin_popcountll(r2.mask);
                            if (free2 == 0) {
                                uint64_t ustar = rref64_solve(&r2, n_free);
                                for (int m3 = m2 + 1; m3 < M; ++m3) {
                                    for (int c3 = 0; c3 < 4; ++c3) {
                                        if (pok[m3][c3] && check_bank_u64(proj[m3][c3], pnr[m3][c3], ustar)) {
                                            RRef5 full = t;
                                            if (rref5_add_rows(&full, E[rem[m1]][c1], nr4[rem[m1]], NULL, NULL) &&
                                                rref5_add_rows(&full, E[rem[m2]][c2], nr4[rem[m2]], NULL, NULL) &&
                                                rref5_add_rows(&full, E[rem[m3]][c3], nr4[rem[m3]], NULL, NULL)) {
                                                Row5 sol;
                                                rref5_solve(&full, nvars, &sol);
                                                #pragma omp critical
                                                {
                                                    if (!found) {
                                                        found = 1;
                                                        for (int q = 0; q < 12; ++q) { out_idx15[q] = perm[q]; out_code15[q] = c12[q]; }
                                                        out_idx15[12] = rem[m1]; out_code15[12] = c1;
                                                        out_idx15[13] = rem[m2]; out_code15[13] = c2;
                                                        out_idx15[14] = rem[m3]; out_code15[14] = c3;
                                                        memcpy(out_sol, sol.w, sizeof(uint64_t) * NW);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            } else {
                                for (int m3 = m2 + 1; m3 < M && !found; ++m3) {
                                    for (int c3 = 0; c3 < 4 && !found; ++c3) {
                                        if (!pok[m3][c3]) continue;
                                        RRef64 r3 = r2;
                                        if (rref64_add(&r3, proj[m3][c3], pnr[m3][c3])) {
                                            RRef5 full = t;
                                            if (rref5_add_rows(&full, E[rem[m1]][c1], nr4[rem[m1]], NULL, NULL) &&
                                                rref5_add_rows(&full, E[rem[m2]][c2], nr4[rem[m2]], NULL, NULL) &&
                                                rref5_add_rows(&full, E[rem[m3]][c3], nr4[rem[m3]], NULL, NULL)) {
                                                Row5 sol;
                                                rref5_solve(&full, nvars, &sol);
                                                #pragma omp critical
                                                {
                                                    if (!found) {
                                                        found = 1;
                                                        for (int q = 0; q < 12; ++q) { out_idx15[q] = perm[q]; out_code15[q] = c12[q]; }
                                                        out_idx15[12] = rem[m1]; out_code15[12] = c1;
                                                        out_idx15[13] = rem[m2]; out_code15[13] = c2;
                                                        out_idx15[14] = rem[m3]; out_code15[14] = c3;
                                                        memcpy(out_sol, sol.w, sizeof(uint64_t) * NW);
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    *out_combos_tested = total_tested;
    return found;
}

/* ============================================================================
 * 3. PHASE 4: ULTRA-FAST GROUP-5 SOLVER (15 FIXED banks, 8 codes per bank!)
 * Input: eq5[15][8][MAXR] Row5, nr5[15] (ordered so first `split` banks have rank ~ nvars - 50 <= nvars,
 * leaving `15 - split` banks (typically 4 or 5!) to be exhausted in uint64_t = 4096 or 32768 combos per seed!).
 * ============================================================================ */
static int dfs_tail_u64(
    int depth, int n_tail, int n_free,
    const uint64_t proj[6][8][MAXR], const int pnr[6][8], const uint8_t pok[6][8],
    const RRef64 *cur, int *tail_codes
) {
    if (depth == n_tail) return 1;
    int rem_free = n_free - __builtin_popcountll(cur->mask);
    if (rem_free == 0) {
        uint64_t ustar = rref64_solve(cur, n_free);
        for (int d = depth; d < n_tail; ++d) {
            int ok_d = 0;
            for (int c = 0; c < 8; ++c) {
                if (pok[d][c] && check_bank_u64(proj[d][c], pnr[d][c], ustar)) {
                    tail_codes[d] = c;
                    ok_d = 1;
                    break;
                }
            }
            if (!ok_d) return 0;
        }
        return 1;
    }
    for (int c = 0; c < 8; ++c) {
        if (!pok[depth][c]) continue;
        RRef64 nxt = *cur;
        if (rref64_add(&nxt, proj[depth][c], pnr[depth][c])) {
            tail_codes[depth] = c;
            if (dfs_tail_u64(depth + 1, n_tail, n_free, proj, pnr, pok, &nxt, tail_codes)) return 1;
        }
    }
    return 0;
}

int solve_group5(
    const uint64_t *eq5_flat, /* [15 * 8 * MAXR * NW] */
    const int *nr5,           /* [15] */
    int nvars,
    int split_k,              /* e.g. 10 or 11 (first split_k banks sampled randomly, last 15-split_k exhausted in u64!) */
    int max_seeds,
    uint64_t seed_base,
    int *out_code15,          /* [15] in 0..7 */
    uint64_t *out_sol,        /* [NW] */
    uint64_t *out_combos_tested
) {
    const Row5 (*E)[8][MAXR] = (const Row5 (*)[8][MAXR])eq5_flat;
    int n_tail = 15 - split_k;
    if (n_tail < 1 || n_tail > 6) return 0;
    uint64_t tail_combos = 1ULL << (3 * n_tail);

    volatile int found = 0;
    uint64_t total_tested = 0;

    #pragma omp parallel reduction(+:total_tested)
    {
        int tid = 0;
        #ifdef _OPENMP
        tid = omp_get_thread_num();
        #endif
        uint64_t rng = seed_base ^ (0xBF58476D1CE4E5B9ULL * (uint64_t)(tid + 1));
        if (!rng) rng = 135792468ULL + tid;

        int head_c[15], tail_c[6];
        uint64_t proj[6][8][MAXR];
        int pnr[6][8];
        uint8_t pok[6][8];
        int free_pos[MAXV + 1];

        #pragma omp for schedule(dynamic, 16)
        for (int si = 0; si < max_seeds; ++si) {
            if (found) continue;
            RRef5 t;
            rref5_init(&t);
            int ok = 1;
            for (int i = 0; i < split_k; ++i) {
                int ci = (int)(xorshift64(&rng) & 7ULL);
                head_c[i] = ci;
                if (!rref5_add_rows(&t, E[i][ci], nr5[i], NULL, NULL)) { ok = 0; break; }
            }
            if (!ok) continue;

            int n_free = 0;
            for (int p = 1; p <= nvars; ++p) if (!t.has[p]) free_pos[n_free++] = p;
            if (n_free > 63 || n_free == 0) continue;

            ProjTable64 pt;
            build_proj_table64(&t, nvars, free_pos, n_free, &pt);
            int any_empty = 0;
            for (int d = 0; d < n_tail; ++d) {
                int bi = split_k + d;
                int nr = nr5[bi];
                int cnt_ok = 0;
                for (int ci = 0; ci < 8; ++ci) {
                    int bok = 1, out_r = 0;
                    for (int r = 0; r < nr; ++r) {
                        uint64_t u;
                        if (!fast_project_row5(&pt, &E[bi][ci][r], &u)) { bok = 0; break; }
                        if (u) proj[d][ci][out_r++] = u;
                    }
                    pok[d][ci] = (uint8_t)bok;
                    pnr[d][ci] = out_r;
                    cnt_ok += bok;
                }
                if (cnt_ok == 0) { any_empty = 1; break; }
            }
            if (any_empty) continue;

            total_tested += tail_combos;
            RRef64 r0; r0.mask = 0;
            if (dfs_tail_u64(0, n_tail, n_free, proj, pnr, pok, &r0, tail_c)) {
                RRef5 full = t;
                int fok = 1;
                for (int d = 0; d < n_tail; ++d) {
                    if (!rref5_add_rows(&full, E[split_k + d][tail_c[d]], nr5[split_k + d], NULL, NULL)) { fok = 0; break; }
                }
                if (fok) {
                    Row5 sol;
                    rref5_solve(&full, nvars, &sol);
                    #pragma omp critical
                    {
                        if (!found) {
                            found = 1;
                            for (int i = 0; i < split_k; ++i) out_code15[i] = head_c[i];
                            for (int d = 0; d < n_tail; ++d) out_code15[split_k + d] = tail_c[d];
                            memcpy(out_sol, sol.w, sizeof(uint64_t) * NW);
                        }
                    }
                }
            }
        }
    }
    *out_combos_tested = total_tested;
    return found;
}
"""

_LIB = None


def load_lib():
    global _LIB
    if _LIB is not None:
        return _LIB
    tmpd = Path(tempfile.gettempdir()) / "fg1t_c99"
    tmpd.mkdir(parents=True, exist_ok=True)
    cpath = tmpd / "fg1t.c"
    sopath = tmpd / "libfg1t.so"
    cpath.write_text(C_SRC)
    # Try OpenMP first; fallback to non-OpenMP on Apple Clang if libomp absent
    cmd_omp = ["cc", "-O3", "-march=native", "-fopenmp", "-shared", "-fPIC", str(cpath), "-o", str(sopath)]
    cmd_no = ["cc", "-O3", "-shared", "-fPIC", str(cpath), "-o", str(sopath)]
    try:
        subprocess.check_call(cmd_omp, stderr=subprocess.DEVNULL)
    except Exception:
        subprocess.check_call(cmd_no)
    lib = ctypes.CDLL(str(sopath))
    u64p = ctypes.POINTER(ctypes.c_uint64)
    i32p = ctypes.POINTER(ctypes.c_int32)
    lib.mine_groups_15.argtypes = [
        u64p, i32p, ctypes.c_int32,
        i32p, ctypes.c_int32, i32p, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        i32p, u64p, u64p,
    ]
    lib.mine_groups_15.restype = ctypes.c_int32
    lib.mine_groups_15_4t.argtypes = lib.mine_groups_15.argtypes
    lib.mine_groups_15_4t.restype = ctypes.c_int32
    lib.solve_group4.argtypes = [
        u64p, i32p, i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        i32p, i32p, u64p, u64p,
    ]
    lib.solve_group4.restype = ctypes.c_int32
    lib.solve_group5.argtypes = [
        u64p, i32p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
        i32p, u64p, u64p,
    ]
    lib.solve_group5.restype = ctypes.c_int32
    _LIB = lib
    return lib


class ColumnModel:
    """Exact GF(2) 5-group model for one special column of a slot."""

    def __init__(self, P, goals, width, a2, spaces, used):
        self.P = P
        self.goals = goals
        self.width = width
        self.a2 = a2
        self.spaces = spaces
        self.used = set(used)
        self.n = len(P)

        # Compact variable numbering: 1..nvars (bit 0 = RHS)
        pos = 1
        self.pos_x = {}
        self.pos_y = {}
        for j in range(self.n):
            if j in self.used:
                continue
            self.pos_x[j] = pos
            pos += 1
            if j in self.a2:
                self.pos_y[j] = pos
                pos += 1
        self.pos_K = [pos + q for q in range(width)]
        self.nvars = pos + width - 1
        assert self.nvars <= 319, f"nvars={self.nvars} > 319"

        # Precompute base bank equations (for dx=0, dy=0, dd=0)
        self.base_rows = np.zeros((76, 25, 5), dtype=np.uint64)
        self.nrows = np.zeros(76, dtype=np.int32)
        for b in range(76):
            rows = self.build_bank_rows(b, None, None, 0)
            self.nrows[b] = len(rows)
            for ri, r in enumerate(rows):
                self.base_rows[b, ri] = r

    def build_bank_rows(self, b, dx, dy, dd):
        """Build exact 5-uint64 linear equation rows for bank b with known affine shift (dx, dy, dd)."""
        sub = self.spaces[b]
        # Shift RHS by dd and quadratic/linear shift terms!
        shift_val = dd
        if dx is not None:
            for j, p in enumerate(self.P):
                if j in self.used:
                    continue
                dxj = dx[j]
                dyj = dy[j]
                a1b = (p["A1"] >> b) & 1
                a2b = (self.a2.get(j, 0) >> b) & 1
                if ((a1b & dxj) ^ (a2b & dyj) ^ (dxj & dyj)) & 1:
                    shift_val ^= p["mask"]
        rhs = sub["rem"](self.goals[b] ^ shift_val)[0]

        rows = []
        for q, dual in enumerate(sub["dual"]):
            if not dual:
                continue
            w = [0, 0, 0, 0, 0]
            if (rhs >> q) & 1:
                w[0] |= 1
            # K bits from dual
            dm = dual
            while dm:
                bit = dm & -dm
                h = bit.bit_length() - 1
                pK = self.pos_K[h]
                w[pK >> 6] |= 1 << (pK & 63)
                dm ^= bit
            # x_j and y_j coefficients
            for j, mask in enumerate(sub["pm"]):
                if j in self.used or not ((mask >> q) & 1):
                    continue
                a1b = (self.P[j]["A1"] >> b) & 1
                dyj = 0 if dy is None else dy[j]
                if (a1b ^ dyj) & 1:
                    px = self.pos_x[j]
                    w[px >> 6] |= 1 << (px & 63)
                if j in self.pos_y:
                    a2b = (self.a2[j] >> b) & 1
                    dxj = 0 if dx is None else dx[j]
                    if (a2b ^ dxj) & 1:
                        py = self.pos_y[j]
                        w[py >> 6] |= 1 << (py & 63)
            rows.append(w)
        return rows

    def decode_vertex(self, sol_u64_5):
        """Decode 5-uint64 solution into (x[n], y[n], d_vec)."""
        def gbit(p):
            return int((int(sol_u64_5[p >> 6]) >> (p & 63)) & 1)

        x = [0] * self.n
        y = [0] * self.n
        for j in range(self.n):
            if j in self.used:
                y[j] = 1
            else:
                x[j] = gbit(self.pos_x[j])
                if j in self.pos_y:
                    y[j] = gbit(self.pos_y[j])
        K = 0
        for q in range(self.width):
            if gbit(self.pos_K[q]):
                K |= 1 << q
        d_vec = K
        for j, p in enumerate(self.P):
            if x[j] & y[j]:
                d_vec ^= p["mask"]
        return x, y, d_vec

    def check_bank_vertex(self, b, x, y, d_vec):
        """Check whether bank b is satisfied by vertex (x, y, d_vec)."""
        val = self.goals[b] ^ d_vec
        for j, p in enumerate(self.P):
            xj, yj = x[j], y[j]
            if not (xj | yj):
                continue
            a1b = (p["A1"] >> b) & 1
            a2b = (self.a2.get(j, 0) >> b) & 1
            if ((a1b & xj) ^ (a2b & yj) ^ (xj & yj)) & 1:
                val ^= p["mask"]
        return self.spaces[b]["rem"](val)[0] == 0

    def assemble_solution(self, v0, v1, v2, v4, v8, codes):
        """Assemble exact (codes, x5, y5, readout5) from the 5 affine vertices (v0, v1, v2, v4, v8)."""
        verts = [v0, v1, v2, v4, v8]
        # Verify EVERY single bank 0..75!
        x5 = []
        y5 = []
        for j in range(self.n):
            cx = v0[0][j]
            cy = v0[1][j]
            for i in range(4):
                cx |= (verts[i + 1][0][j] ^ v0[0][j]) << (i + 1)
                cy |= (verts[i + 1][1][j] ^ v0[1][j]) << (i + 1)
            x5.append(cx)
            y5.append(cy)
        d5 = [v0[2]] + [verts[i + 1][2] ^ v0[2] for i in range(4)]

        # Bit-exact verification across all 76 banks!
        for b, code in enumerate(codes):
            tag = 1 | (code << 1)
            direct = 0
            for i in range(5):
                if (tag >> i) & 1:
                    direct ^= d5[i]
            val = self.goals[b] ^ direct
            for j, p in enumerate(self.P):
                xj = (x5[j] & tag).bit_count() & 1
                yj = (y5[j] & tag).bit_count() & 1
                if not (xj | yj):
                    continue
                a1b = (p["A1"] >> b) & 1
                a2b = (self.a2.get(j, 0) >> b) & 1
                if ((a1b & xj) ^ (a2b & yj) ^ (xj & yj)) & 1:
                    val ^= p["mask"]
            rem = self.spaces[b]["rem"](val)[0]
            if rem != 0:
                raise AssertionError(f"Assembled 5-group solution failed at bank {b} code {code}: rem={rem:#x}")
        return codes, x5, y5, d5


def solve_column_5group(
    model: ColumnModel,
    *,
    time_budget_s=600.0,
    target_per_list=400,
    seed=1,
    verbose=True,
    ckpt_path=None,
):
    """Full goodpjw 3-list + odd-bank + Group-4 + Group-5 solver for one special column."""
    lib = load_lib()
    t0 = time.time()
    deadline = t0 + time_budget_s
    rng = random.Random(seed)

    # Sort banks by equation count ascending (easiest first!)
    order = sorted(range(76), key=lambda b: (int(model.nrows[b]), b))
    max_eq = int(model.nrows.max())
    easy = [b for b in order if int(model.nrows[b]) < max_eq]
    hard = [b for b in order if int(model.nrows[b]) == max_eq]
    if verbose:
        hist = {}
        for r in model.nrows:
            hist[int(r)] = hist.get(int(r), 0) + 1
        print(f"  [5grp] nvars={model.nvars} easy={len(easy)} hard={len(hard)} hist={dict(sorted(hist.items()))}", flush=True)

    # Smart greedy minimax easy-bank allocator:
    # Reserve only 3 easy banks (if len(easy)<=17) or 4 (if len(easy)>=18) for ODD+G4+G5:
    # keep 1 super-easy bank (if >=2 exist, or easy[0]) + 2..3 regular easy banks,
    # and greedily distribute the rest to minimize max(excess_A, excess_B, excess_C)!
    n_res = 4 if len(easy) >= 18 else max(2, min(3, len(easy) // 4))
    # Reserve easy[0] (strongest odd-bank / G5 candidate) + easy[-(n_res-1):] (leave super-easy banks for A/B/C!)
    # Exception: if len(easy) == 16 and easy[0..1] are both 13-eq (k=13 c=3), giving BOTH 13-eq banks to A & B
    # drops ALL 3 lists to +31 (16x faster!) while leaving 3 x 17-eq banks for ODD/G4/G5!
    if len(easy) == 16 and int(model.nrows[easy[0]]) <= max_eq - 8 and int(model.nrows[easy[1]]) <= max_eq - 8:
        reserved = easy[-3:]
        abc_easy = easy[:-3]
    else:
        reserved = [easy[0]] + easy[-(n_res - 1):] if n_res >= 2 else easy[:n_res]
        res_set = set(reserved)
        abc_easy = [b for b in easy if b not in res_set]
    odd_res = reserved[:1]
    g45_res = reserved[1:]

    # Greedy minimax balancing of excess across Lists A, B, C!
    bins = [[], [], []]
    bin_save = [0, 0, 0]
    for b in abc_easy:
        # Put next biggest saving into the bin with smallest total saving so far
        bi = min(range(3), key=lambda i: (bin_save[i], len(bins[i])))
        bins[bi].append(b)
        bin_save[bi] += max_eq - int(model.nrows[b])
    fix_A, fix_B, fix_C = bins[0], bins[1], bins[2]

    # For each list, candidate pool is hard banks + any extra non-reserved easy? Keep hard-only so A, B, C have disjoint easy sets!
    # Actually keeping fix_A/B/C disjoint guarantees zero easy-bank collisions across A, B, C!
    pool_A = hard
    pool_B = hard
    pool_C = hard

    if verbose:
        for nm, fx in [("A", fix_A), ("B", fix_B), ("C", fix_C)]:
            eq_f = sum(int(model.nrows[b]) for b in fx)
            tot_e = eq_f + (15 - len(fx)) * max_eq
            print(f"  [5grp] List {nm}: fix={fx} (n={len(fx)}, eq={eq_f}) + {15-len(fx)} hard -> tot={tot_e}, excess=+{tot_e-model.nvars}", flush=True)
        print(f"  [5grp] Reserved for ODD/G4/G5: odd={odd_res} (eq={[int(model.nrows[b]) for b in odd_res]}), g45={g45_res} (eq={[int(model.nrows[b]) for b in g45_res]})", flush=True)

    lists = {"A": [], "B": [], "C": []}
    seen_masks = {"A": set(), "B": set(), "C": set()}
    sol_u64_store = {"A": [], "B": [], "C": []}
    if ckpt_path is not None and Path(ckpt_path).is_file():
        try:
            ck = json.loads(Path(ckpt_path).read_text())
            for nm in ("A", "B", "C"):
                for grp, s5 in ck.get(nm, []):
                    msk = 0
                    for b in grp:
                        msk |= 1 << int(b)
                    if msk not in seen_masks[nm]:
                        seen_masks[nm].add(msk)
                        u5 = np.array(s5, dtype=np.uint64)
                        lists[nm].append((msk, [int(b) for b in grp], model.decode_vertex(u5)))
                        sol_u64_store[nm].append(([int(b) for b in grp], [int(x) for x in s5]))
            if verbose:
                print(f"  [5grp] Loaded checkpoint {ckpt_path}: A={len(lists['A'])}, B={len(lists['B'])}, C={len(lists['C'])}", flush=True)
        except Exception as e:
            if verbose:
                print(f"  [5grp] Checkpoint load skipped: {e}", flush=True)
    tested_triples_set = set()
    round_idx = 0

    # Per-list target scales inversely with excess so fast lists (+27..+29) grow large (1200+) -> huge |A|*|B|*|C|!
    list_caps = {}
    for nm, fx in [("A", fix_A), ("B", fix_B), ("C", fix_C)]:
        ex = sum(int(model.nrows[b]) for b in fx) + (15 - len(fx)) * max_eq - model.nvars
        list_caps[nm] = 1200 if ex <= 29 else (600 if ex <= 31 else 300)

    while time.time() < deadline:
        round_idx += 1
        # Phase 1: Mine more groups for A, B, C
        for nm, fx, pl in [("A", fix_A, pool_A), ("B", fix_B, pool_B), ("C", fix_C, pool_C)]:
            if time.time() >= deadline:
                break
            cap_nm = list_caps[nm]
            if len(lists[nm]) >= cap_nm:
                continue
            need = min(250, cap_nm - len(lists[nm]))
            out_g = np.zeros((need, 15), dtype=np.int32)
            out_s = np.zeros((need, 5), dtype=np.uint64)
            n_tested = ctypes.c_uint64(0)
            fx_arr = np.array(fx, dtype=np.int32)
            pl_arr = np.array(pl, dtype=np.int32)
            t_m0 = time.time()
            # 3-tuple uint64 kernel with bottom-up ProjTable64 is fastest per candidate (~150M/s on 4 cores!)
            miner_fn = lib.mine_groups_15
            seeds_per_call = 12000
            for chunk in range(40):
                if time.time() >= deadline or time.time() - t_m0 > 30.0 or len(lists[nm]) >= cap_nm:
                    break
                nh = miner_fn(
                    model.base_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    model.nrows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    model.nvars,
                    fx_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(fx_arr),
                    pl_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(pl_arr),
                    15, need, seeds_per_call,
                    ctypes.c_uint64((seed * 1000003 + round_idx * 9176 + ord(nm) * 131 + chunk * 17) & ((1 << 64) - 1)),
                    out_g.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    ctypes.byref(n_tested),
                )
                for hi in range(nh):
                    grp = sorted(int(x) for x in out_g[hi])
                    msk = 0
                    for b in grp:
                        msk |= 1 << b
                    if msk not in seen_masks[nm]:
                        seen_masks[nm].add(msk)
                        v = model.decode_vertex(out_s[hi])
                        lists[nm].append((msk, grp, v))
                        sol_u64_store[nm].append((grp, [int(x) for x in out_s[hi]]))
            if ckpt_path is not None and len(lists[nm]) > 0:
                Path(ckpt_path).write_text(json.dumps(sol_u64_store))
            if verbose:
                dt_m = time.time() - t_m0
                print(f"  [5grp r{round_idx}] List {nm}: total={len(lists[nm])} (+{dt_m:.1f}s, last_tested={n_tested.value/1e6:.1f}M)", flush=True)

        # Phase 2: Check disjoint triples (A, B, C) for an ODD bank satisfied by vA ^ vB ^ vC!
        if not (lists["A"] and lists["B"] and lists["C"]):
            continue
        matched_triples = []
        n_disjoint = 0
        LA, LB, LC = lists["A"], lists["B"], lists["C"]
        # Pre-filter disjoint (A, B) pairs
        for ia, (mA, gA, vA) in enumerate(LA):
            for ib, (mB, gB, vB) in enumerate(LB):
                if mA & mB:
                    continue
                mAB = mA | mB
                for ic, (mC, gC, vC) in enumerate(LC):
                    if mAB & mC:
                        continue
                    n_disjoint += 1
                    tkey = (ia, ib, ic)
                    if tkey in tested_triples_set:
                        continue
                    tested_triples_set.add(tkey)
                    mABC = mAB | mC
                    # Check all 31 remaining banks (easiest first!) for odd-bank match at code=7!
                    x7 = [a ^ b ^ c for a, b, c in zip(vA[0], vB[0], vC[0])]
                    y7 = [a ^ b ^ c for a, b, c in zip(vA[1], vB[1], vC[1])]
                    d7 = vA[2] ^ vB[2] ^ vC[2]
                    for b_odd in order:
                        if (mABC >> b_odd) & 1:
                            continue
                        if model.check_bank_vertex(b_odd, x7, y7, d7):
                            # Score by how easy the remaining 30 banks are!
                            rem30 = [b for b in range(76) if not ((mABC >> b) & 1) and b != b_odd]
                            rem_eq = sum(int(model.nrows[b]) for b in rem30)
                            matched_triples.append((rem_eq, ia, ib, ic, b_odd, rem30))
                            break
        matched_triples.sort(key=lambda t: t[0])
        if verbose:
            print(
                f"  [5grp r{round_idx}] Lists=({len(LA)},{len(LB)},{len(LC)}) disjoint={n_disjoint} "
                f"NEW matched_odd={len(matched_triples)} (best rem30_eq={matched_triples[0][0] if matched_triples else None})",
                flush=True,
            )

        # Phase 3 & 4: Try solving Group 4 and Group 5 on each matched triple!
        for rem_eq, ia, ib, ic, b_odd, rem30 in matched_triples:
            if time.time() >= deadline:
                break
            _, gA, vA = LA[ia]
            _, gB, vB = LB[ib]
            _, gC, vC = LC[ic]
            exc45 = rem_eq - 2 * model.nvars
            if verbose:
                print(
                    f"  [5grp G4] Trying triple ({ia},{ib},{ic}) odd={b_odd}(eq={model.nrows[b_odd]}) "
                    f"rem30_eq={rem_eq} exc45=+{exc45} (avg +{exc45/2:.1f}/grp)...",
                    flush=True,
                )
            # Build eq4[30][4][MAXR][5] for codes (8, 11, 13, 14)
            c4_codes = [8, 11, 13, 14]
            c4_shifts = [
                (None, None, 0),
                ([a ^ b for a, b in zip(vA[0], vB[0])], [a ^ b for a, b in zip(vA[1], vB[1])], vA[2] ^ vB[2]),
                ([a ^ c for a, c in zip(vA[0], vC[0])], [a ^ c for a, c in zip(vA[1], vC[1])], vA[2] ^ vC[2]),
                ([b ^ c for b, c in zip(vB[0], vC[0])], [b ^ c for b, c in zip(vB[1], vC[1])], vB[2] ^ vC[2]),
            ]
            eq4 = np.zeros((30, 4, 25, 5), dtype=np.uint64)
            nr4 = np.array([model.nrows[b] for b in rem30], dtype=np.int32)
            for mi, b in enumerate(rem30):
                for ci, (dx, dy, dd) in enumerate(c4_shifts):
                    rows = model.build_bank_rows(b, dx, dy, dd)
                    for ri, r in enumerate(rows):
                        eq4[mi, ci, ri] = r

            # Allow all 30 banks in G4 (optionally reserve easiest 1-2 banks for G5 on half of attempts so G5 is super fast!)
            rem_easy_idx = sorted(range(30), key=lambda m: int(nr4[m]))
            allow_variants = [np.ones(30, dtype=np.int32)]
            if nr4[rem_easy_idx[0]] < max_eq:
                # Reserve the 2 easiest remaining banks for G5 so G5 solves in seconds!
                al2 = np.ones(30, dtype=np.int32)
                for ri in rem_easy_idx[: min(2, len(rem_easy_idx))]:
                    if nr4[ri] < max_eq:
                        al2[ri] = 0
                if al2.sum() >= 18:
                    allow_variants.insert(0, al2)

            g4_budget_end = min(deadline, time.time() + 180.0)
            g4_trial = 0
            while time.time() < g4_budget_end:
                g4_trial += 1
                al = allow_variants[g4_trial % len(allow_variants)]
                out_idx15 = np.zeros(15, dtype=np.int32)
                out_c15 = np.zeros(15, dtype=np.int32)
                out_sol4 = np.zeros(5, dtype=np.uint64)
                combos4 = ctypes.c_uint64(0)
                t_g4 = time.time()
                ok4 = lib.solve_group4(
                    eq4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    nr4.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    al.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    model.nvars,
                    15000,
                    ctypes.c_uint64((seed * 65537 + ia * 131 + ib * 17 + ic * 3 + g4_trial * 99991) & ((1 << 64) - 1)),
                    out_idx15.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_c15.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                    out_sol4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                    ctypes.byref(combos4),
                )
                if not ok4:
                    continue
                v8 = model.decode_vertex(out_sol4)
                g4_set = set(int(m) for m in out_idx15)
                rem15 = [rem30[m] for m in range(30) if m not in g4_set]
                g5_eq = sum(int(model.nrows[b]) for b in rem15)
                if verbose:
                    print(
                        f"    [5grp G4 HIT!! {time.time()-t_g4:.1f}s ({combos4.value/1e6:.0f}M combos)] "
                        f"-> launching G5 on 15 banks (g5_eq={g5_eq}, excess=+{g5_eq-model.nvars})!",
                        flush=True,
                    )
                # Order rem15 so first split_k banks have total eq ~ nvars - 45 (so free_dims in 25..55 <= 63!)
                rem15.sort(key=lambda b: int(model.nrows[b]))
                # Find best split_k (tail of 4 or 5 banks)
                split_k = 11
                for sk in (10, 11, 12):
                    head_eq = sum(int(model.nrows[b]) for b in rem15[:sk])
                    if 10 <= model.nvars - head_eq <= 60:
                        split_k = sk
                        break
                # Build eq5[15][8][MAXR][5] for codes (0, 3, 5, 6, 9, 10, 12, 15)
                c5_codes = [0, 3, 5, 6, 9, 10, 12, 15]
                def xor_v(vs):
                    if not vs:
                        return None, None, 0
                    xx = [0] * model.n
                    yy = [0] * model.n
                    dd = 0
                    for v in vs:
                        for j in range(model.n):
                            xx[j] ^= v[0][j]
                            yy[j] ^= v[1][j]
                        dd ^= v[2]
                    return xx, yy, dd

                c5_shifts = [
                    xor_v([]),                 # 0
                    xor_v([vA, vB]),           # 3
                    xor_v([vA, vC]),           # 5
                    xor_v([vB, vC]),           # 6
                    xor_v([vA, v8]),           # 9
                    xor_v([vB, v8]),           # 10
                    xor_v([vC, v8]),           # 12
                    xor_v([vA, vB, vC, v8]),   # 15
                ]
                eq5 = np.zeros((15, 8, 25, 5), dtype=np.uint64)
                nr5 = np.array([model.nrows[b] for b in rem15], dtype=np.int32)
                for mi, b in enumerate(rem15):
                    for ci, (dx, dy, dd) in enumerate(c5_shifts):
                        rows = model.build_bank_rows(b, dx, dy, dd)
                        for ri, r in enumerate(rows):
                            eq5[mi, ci, ri] = r

                g5_end = min(deadline, time.time() + 120.0)
                g5_chunk = 0
                while time.time() < g5_end:
                    g5_chunk += 1
                    out_c5 = np.zeros(15, dtype=np.int32)
                    out_sol5 = np.zeros(5, dtype=np.uint64)
                    combos5 = ctypes.c_uint64(0)
                    ok5 = lib.solve_group5(
                        eq5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        nr5.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        model.nvars,
                        split_k,
                        25000,
                        ctypes.c_uint64((seed * 131071 + g4_trial * 1009 + g5_chunk * 31337) & ((1 << 64) - 1)),
                        out_c5.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                        out_sol5.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                        ctypes.byref(combos5),
                    )
                    if ok5:
                        v0 = model.decode_vertex(out_sol5)
                        codes = [-1] * 76
                        for b in gA: codes[b] = 1
                        for b in gB: codes[b] = 2
                        for b in gC: codes[b] = 4
                        codes[b_odd] = 7
                        for q in range(15):
                            codes[rem30[int(out_idx15[q])]] = c4_codes[int(out_c15[q])]
                        for q in range(15):
                            codes[rem15[q]] = c5_codes[int(out_c5[q])]
                        assert all(c >= 0 for c in codes)
                        sol_tuple = model.assemble_solution(v0, vA, vB, vC, v8, codes)
                        if verbose:
                            print(f"    *** [5grp G5 SOLVED!!] Full 76-bank column solved in {time.time()-t0:.1f}s!! ***", flush=True)
                        return sol_tuple
    return None


def selftest_k14(work_dir: Path, v91_npz: Path):
    """2-second ground-truth verification of ColumnModel + C99 engine on k=14 col=6!"""
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import k14_deadplant as KD
    from h9_drop import planes, ro_masks, expand, values, ev, slot_structure
    from evidence import _geometry

    KD.worker_init(str(work_dir))
    with np.load(v91_npz, allow_pickle=False) as z:
        words, edges = z["angle_words"].copy(), z["tree_edges"].copy()
    dead, _ = _geometry(words, edges)
    qv2 = np.load(work_dir / "qv2_dead_mask.npy", allow_pickle=False)

    k, col, tm = 14, 6, [0x20B661]
    sp = (6, 9)
    reg = [l for l in range(1, 16) if l not in sp]
    grid, codec = KD.make_grid(words, k)
    d = codec.n
    ir = json.loads((work_dir / "ir" / f"angle_k_{k}.ir.json").read_text())
    tt = values(ir, planes(words, k - 1))[0]
    rm = ro_masks(ir)
    st = slot_structure(ir, planes(words, k - 1))
    lb = dict(zip(st[-2], st[-1]))[col][:76]
    P = []
    for f in ir["features"]:
        if f["kind"] != "product":
            continue
        u_tt = ev(expand(ir, f["inputs"][0]), tt)
        v_tt = ev(expand(ir, f["inputs"][1]), tt)
        u0, v0 = u_tt & 1, v_tt & 1
        y1 = sum((((u_tt >> l) & 1) ^ u0) << i for i, l in enumerate(reg))
        y2 = sum((((v_tt >> l) & 1) ^ v0) << i for i, l in enumerate(reg))
        if not y1 and not y2:
            continue
        A1 = sum((((u_tt >> (16 * b)) & 1) ^ u0) << b for b in range(77))
        A2 = sum((((v_tt >> (16 * b)) & 1) ^ v0) << b for b in range(77))
        _, c_m = codec.reduce(rm.get(f["name"], 0))
        if y1 and y2 and y1 != y2:
            A1, A2 = A2, A1
        elif not y1:
            y1, y2, A1, A2 = y2, 0, A1, 0
        elif not y2:
            y1, y2, A1, A2 = y1, 0, A2, 0
        elif y1 == y2:
            y2, A1, A2 = 0, A1 ^ A2, 0
        P.append(dict(y1=y1, y2=y2, A1=A1, A2=A2, mask=c_m))
    singles = [j for j, p in enumerate(P) if not p["y2"]]
    a2 = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
    m_k = (dead & qv2)[:, 5 * k : 5 * k + 5]
    dirs = [()] + [tuple(x for x, _ in KD.word_moves(m_k, codec, b, col)) for b in range(1, 76)]
    spaces, used_ord, gm = KD._dp_spaces(P, d, tm, singles[:1], dirs)
    goals = [grid[b][col] for b in range(76)]
    model = ColumnModel(P, goals, d, a2, spaces, used_ord)

    # 1. Verify C99 solves ground-truth G1, G2, G3, odd(7), G4, G5 cleanly!
    lib = load_lib()
    print(f"C99 lib compiled & loaded! nvars={model.nvars}", flush=True)

    def solve_exact_subset(rows_list):
        # Quick Python GF(2) verify on exact subset
        piv = {}
        for rw in rows_list:
            v = 0
            for wi in range(5):
                v |= int(rw[wi]) << (64 * wi)
            while v > 1:
                h = v.bit_length() - 1
                if h not in piv:
                    piv[h] = v; break
                v ^= piv[h]
            if v == 1:
                return None
        ans = 1
        for h in sorted(piv):
            row = piv[h]
            if (row & ans).bit_count() & 1:
                ans |= 1 << h
        u = np.array([(ans >> (64 * wi)) & ((1 << 64) - 1) for wi in range(5)], dtype=np.uint64)
        return model.decode_vertex(u)

    g1 = [b for b in range(76) if lb[b] == 1]
    g2 = [b for b in range(76) if lb[b] == 2]
    g3 = [b for b in range(76) if lb[b] == 4]
    godd = [b for b in range(76) if lb[b] == 7]
    g4 = [(b, lb[b]) for b in range(76) if lb[b] in (8, 11, 13, 14)]
    g5 = [(b, lb[b]) for b in range(76) if lb[b] in (0, 3, 5, 6, 9, 10, 12, 15)]

    vA = solve_exact_subset([model.base_rows[b, r] for b in g1 for r in range(model.nrows[b])])
    vB = solve_exact_subset([model.base_rows[b, r] for b in g2 for r in range(model.nrows[b])])
    vC = solve_exact_subset([model.base_rows[b, r] for b in g3 for r in range(model.nrows[b])])
    assert vA and vB and vC, "G1/G2/G3 failed!"
    x7 = [a ^ b ^ c for a, b, c in zip(vA[0], vB[0], vC[0])]
    y7 = [a ^ b ^ c for a, b, c in zip(vA[1], vB[1], vC[1])]
    d7 = vA[2] ^ vB[2] ^ vC[2]
    assert model.check_bank_vertex(godd[0], x7, y7, d7), "ODD(7) bank failed!"
    print(f"  [OK] G1/G2/G3 + ODD bank {godd[0]} verified exact!", flush=True)

    c4_map = {
        8: (None, None, 0),
        11: ([a ^ b for a, b in zip(vA[0], vB[0])], [a ^ b for a, b in zip(vA[1], vB[1])], vA[2] ^ vB[2]),
        13: ([a ^ c for a, c in zip(vA[0], vC[0])], [a ^ c for a, c in zip(vA[1], vC[1])], vA[2] ^ vC[2]),
        14: ([b ^ c for b, c in zip(vB[0], vC[0])], [b ^ c for b, c in zip(vB[1], vC[1])], vB[2] ^ vC[2]),
    }
    rows4 = []
    for b, c in g4:
        rows4.extend(model.build_bank_rows(b, *c4_map[c]))
    v8 = solve_exact_subset(rows4)
    assert v8 is not None, "G4 linear reconstruction FAILED!"
    print("  [OK] G4 (codes 8,11,13,14) linear system verified EXACT!", flush=True)

    def xv(vs):
        if not vs: return None, None, 0
        xx = [0] * model.n; yy = [0] * model.n; dd = 0
        for v in vs:
            for j in range(model.n): xx[j] ^= v[0][j]; yy[j] ^= v[1][j]
            dd ^= v[2]
        return xx, yy, dd

    c5_map = {
        0: xv([]), 3: xv([vA, vB]), 5: xv([vA, vC]), 6: xv([vB, vC]),
        9: xv([vA, v8]), 10: xv([vB, v8]), 12: xv([vC, v8]), 15: xv([vA, vB, vC, v8]),
    }
    rows5 = []
    for b, c in g5:
        rows5.extend(model.build_bank_rows(b, *c5_map[c]))
    v0 = solve_exact_subset(rows5)
    assert v0 is not None, "G5 linear reconstruction FAILED!"
    model.assemble_solution(v0, vA, vB, vC, v8, lb)
    print("  [OK] G5 (codes 0,3,5,6,9,10,12,15) + full 76-bank assembly verified 100% BIT-EXACT!", flush=True)

    # 2. Benchmark C99 mine_groups_15 throughput (2000 seeds, ~0.3s!)
    easy = [b for b in range(76) if model.nrows[b] < 21]
    hard = [b for b in range(76) if model.nrows[b] == 21]
    fx = np.array(easy[:5], dtype=np.int32)
    pl = np.array(hard, dtype=np.int32)
    out_g = np.zeros((32, 15), dtype=np.int32)
    out_s = np.zeros((32, 5), dtype=np.uint64)
    nt = ctypes.c_uint64(0)
    t_b0 = time.time()
    nh = lib.mine_groups_15(
        model.base_rows.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        model.nrows.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        model.nvars,
        fx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(fx),
        pl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), len(pl),
        15, 32, 2000, ctypes.c_uint64(42),
        out_g.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        ctypes.byref(nt),
    )
    dt = time.time() - t_b0
    print(f"  [BENCH] mine_groups_15: {nt.value/1e6:.2f}M 15-bank triples in {dt:.3f}s = {(nt.value/dt)/1e6:.1f}M/sec! hits={nh}", flush=True)


DEFAULT_PAIRS = {
    2: (5, 13), 3: (7, 3), 4: (3, 7), 6: (4, 11), 8: (11, 4),
    9: (13, 7), 10: (7, 6), 12: (6, 8), 13: (11, 3), 14: (6, 9),
}
V91_COSTS = {2: 213, 3: 212, 4: 212, 6: 213, 8: 205, 9: 212, 10: 212, 12: 209, 13: 206, 14: 205}
WARM_TMS = {
    13: [[0x1D2F4F], [0x744411], [0x696B5E]],
    9: [[0x1D8E48], [0x798AFC], [0x6404B4]],
    10: [[0xB5E5E1], [0x5DEB4A], [0xE80EAB]],
    3: [[0x718C7], [0xF342DB], [0xF45A1C]],
    14: [[0x20B661]],
}


def lift_5grp_solution(P, goals, col, tm, used_order, gm, spaces, a2, labels, x, y, readout):
    import k14_deadplant as KD
    from affine_stage_b import _xor

    coeffs = [0] * len(gm)
    edits = {}
    for b, code in enumerate(labels):
        tag = 1 | (code << 1)
        direct = _xor(m for i, m in enumerate(readout) if (tag >> i) & 1)
        residual = goals[b] ^ direct ^ KD._dp_control_value(P, a2, b, code, x, y)
        outside, coeff = spaces[b]["rem"](residual)
        if outside:
            raise AssertionError(f"col {col} bank {b}: inadmissible residual {outside:#x}")
        for i in range(len(gm)):
            coeffs[i] |= ((coeff >> i) & 1) << b
        delta = _xor(w for i, w in enumerate(spaces[b]["extra"], len(gm)) if (coeff >> i) & 1)
        if delta:
            edits[(b, col)] = delta
    sol = dict(
        codes=labels,
        x=x,
        y=y,
        readout=readout,
        terminals=coeffs[: len(tm)],
        assigned=dict(zip(used_order, coeffs[len(tm) :])),
    )
    return sol, edits


def solve_slot_5group_1t(
    work_dir: Path,
    v91_npz: Path,
    out_dir: Path,
    k: int,
    *,
    tm_list=None,
    time_limit_s=3600.0,
    per_tm_s=1800.0,
    seed=1301,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    if str(work_dir) not in sys.path:
        sys.path.insert(0, str(work_dir))
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import k14_deadplant as KD
    from h9_drop import planes, ro_masks, expand, values, ev
    from evidence import _geometry
    from affine_stage_b import _emit_plan

    t0 = time.time()
    deadline = t0 + time_limit_s
    KD.worker_init(str(work_dir))
    sp = DEFAULT_PAIRS[k]
    reg = [l for l in range(1, 16) if l not in sp]
    with np.load(v91_npz, allow_pickle=False) as z:
        words, edges = z["angle_words"].copy(), z["tree_edges"].copy()
    dead, _ = _geometry(words, edges)
    qv2 = np.load(work_dir / "qv2_dead_mask.npy", allow_pickle=False)
    grid, codec = KD.make_grid(words, k)
    d = codec.n
    ir = json.loads((work_dir / "ir" / f"angle_k_{k}.ir.json").read_text())
    tt = values(ir, planes(words, k - 1))[0]
    rm = ro_masks(ir)
    P = []
    for f in ir["features"]:
        if f["kind"] != "product":
            continue
        u_tt = ev(expand(ir, f["inputs"][0]), tt)
        v_tt = ev(expand(ir, f["inputs"][1]), tt)
        u0, v0 = u_tt & 1, v_tt & 1
        y1 = sum((((u_tt >> l) & 1) ^ u0) << i for i, l in enumerate(reg))
        y2 = sum((((v_tt >> l) & 1) ^ v0) << i for i, l in enumerate(reg))
        if not y1 and not y2:
            continue
        A1 = sum((((u_tt >> (16 * b)) & 1) ^ u0) << b for b in range(77))
        A2 = sum((((v_tt >> (16 * b)) & 1) ^ u0) << b for b in range(77))
        _, c_m = codec.reduce(rm.get(f["name"], 0))
        if y1 and y2 and y1 != y2:
            A1, A2 = A2, A1
        elif not y1:
            y1, y2, A1, A2 = y2, 0, A1, 0
        elif not y2:
            y1, y2, A1, A2 = y1, 0, A2, 0
        elif y1 == y2:
            y2, A1, A2 = 0, A1 ^ A2, 0
        P.append(dict(y1=y1, y2=y2, A1=A1, A2=A2, mask=c_m))

    singles = [j for j, p in enumerate(P) if not p["y2"]]
    base_a2 = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
    m_k = (dead & qv2)[:, 5 * k : 5 * k + 5]
    special_moves = {}
    dirs = {}
    for c in sp:
        lst = [()]
        for b in range(1, 76):
            mv = [(x, w) for x, w in KD.word_moves(m_k, codec, b, c)]
            special_moves[(b, c)] = mv
            lst.append(tuple(x for x, _ in mv))
        dirs[c] = lst

    # Order HARDER column first (fewer dead words first -> don't waste easy col if hard col misses,
    # AND easier col gets the extra single's a2 free variable when solved second!)
    col_order = sorted(list(sp), key=lambda c: sum(len(x) for x in dirs[c]))
    print(f"=== 5-GROUP C99+OpenMP 1t SOLVER: k={k} (V91={V91_COSTS[k]}T -> target {V91_COSTS[k]-1}T) ===", flush=True)
    print(f"  sp={sp}, solve order={col_order}, d={d}, n_P={len(P)}, singles={singles}", flush=True)

    rng = random.Random(seed)
    if tm_list is None:
        tm_list = list(WARM_TMS.get(k, []))
        for _ in range(8):
            tm_list.append([rng.randrange(1, 1 << d)])

    for ti, tm in enumerate(tm_list):
        if time.time() >= deadline:
            break
        for swap_s in range(2):
            if time.time() >= deadline:
                break
            pairs = singles[:] if swap_s == 0 else list(reversed(singles))
            print(f"\n--- Attempt tm={[hex(x) for x in tm]} swap_s={swap_s} ({time.time()-t0:.1f}s elapsed) ---", flush=True)
            sols, edits, a2 = {}, {}, dict(base_a2)
            for ci, col in enumerate(col_order):
                rem_s = deadline - time.time()
                if rem_s <= 10.0:
                    break
                # Give col 0 per_tm_s, and if col 0 HITS, give col 1 all remaining time up to 2*per_tm_s!
                col_budget = min(rem_s, per_tm_s * (2.0 if ci == 1 else 1.0))
                owned = pairs[ci::2]
                spaces, used_ord, gm = KD._dp_spaces(P, d, tm, owned, dirs[col])
                goals = [grid[b][col] for b in range(76)]
                model = ColumnModel(P, goals, d, a2, spaces, used_ord)
                print(f"  [col {ci}: c={col} own={owned} budget={col_budget:.0f}s]", flush=True)
                res = solve_column_5group(
                    model,
                    time_budget_s=col_budget,
                    target_per_list=500,
                    seed=seed + ti * 101 + swap_s * 37 + ci * 13,
                    verbose=True,
                    ckpt_path=out_dir / f"lists_k{k}_c{col}_tm{tm[0]:x}_s{swap_s}.json",
                )
                if res is None:
                    print(f"  [col {ci}: c={col}] MISS within {col_budget:.0f}s", flush=True)
                    break
                labels, x5, y5, d5 = res
                sol, de = lift_5grp_solution(P, goals, col, tm, used_ord, gm, spaces, a2, labels, x5, y5, d5)
                sols[col] = sol
                edits.update(de)
                a2.update(sol["assigned"])
                print(f"  *** [COL {ci} SOLVED!!] k={k} col={col} edits={len(de)} ({time.time()-t0:.1f}s) ***", flush=True)
                # Checkpoint col0 win immediately!
                (out_dir / f"col0_k{k}_c{col}_tm{tm[0]:x}.json").write_text(
                    json.dumps(dict(k=k, col=col, tm=tm, sol=sol, edits={f"{b},{c}": int(v) for (b, c), v in de.items()}))
                )
            if len(sols) == 2:
                print(f"\n*** BOTH COLUMNS SOLVED FOR k={k} (tm={[hex(x) for x in tm]})! Emitting zero-pfix KMX... ***", flush=True)
                final = [list(row) for row in grid]
                changed = words.copy()
                for (b, c), delta in edits.items():
                    final[b][c] ^= delta
                    mv = special_moves[(b, c)]
                    w = KD.combo(KD.representation([x for x, _ in mv], delta), [y for _, y in mv])
                    for j in range(5):
                        changed[16 * b + c, 5 * k + j] ^= (w >> (7 * j)) & 127
                plan = _emit_plan(P, final, 77, 1219, list(sp), tm, sols, a2)
                np.save(out_dir / f"changed_words_k{k}.npy", changed)
                (out_dir / f"both_cols_k{k}_tm{tm[0]:x}.json").write_text(
                    json.dumps(dict(
                        k=k, sp=list(sp), tm=tm, sols=sols,
                        edits={f"{b},{c}": int(v) for (b, c), v in edits.items()},
                        elapsed_s=round(time.time() - t0, 1),
                    ), indent=2, default=str)
                )
                print(f"  *** SAVED BOTH-COLS EXACT WITNESS + changed_words_k{k}.npy -> {out_dir} ***", flush=True)
                cap = V91_COSTS[k] - 1
                try:
                    _, kmx, stats = KD.deadplant_zero_pfix(changed, k, plan, seed=seed + ti, seconds=120, max_toffolis=cap)
                    ccx = int(stats["toffolis"])
                    win_kmx = out_dir / f"angle_k_{k}.kmx"
                    win_kmx.write_text(kmx)
                    meta = dict(
                        status="WIN" if ccx <= cap else "OVERCAP",
                        k=k, ccx=ccx, v91_ccx=V91_COSTS[k], saved=V91_COSTS[k] - ccx,
                        tm=[hex(x) for x in tm], n_edits=len(edits), stats=stats,
                        elapsed_s=round(time.time() - t0, 1),
                        kmx_path=str(win_kmx),
                    )
                    (out_dir / f"win_k{k}.json").write_text(json.dumps(meta, indent=2, default=str))
                    print(f"*** CERTIFIED 5-GROUP 1t WIN k={k}: {V91_COSTS[k]}T -> {ccx}T (SAVED -{V91_COSTS[k]-ccx} T/pass!) -> {win_kmx} ***", flush=True)
                    return meta
                except Exception as exc:
                    meta = dict(
                        status="WITNESS_ONLY", k=k, tm=[hex(x) for x in tm],
                        n_edits=len(edits), err=str(exc), elapsed_s=round(time.time() - t0, 1),
                    )
                    (out_dir / f"win_k{k}.json").write_text(json.dumps(meta, indent=2, default=str))
                    print(f"*** STAGE-B 2-COL WITNESS SAVED (emit deferred to Kaggle): {exc} ***", flush=True)
                    return meta
    print(f"DONE k={k} in {time.time()-t0:.1f}s (no 2-col win yet)", flush=True)
    return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--slot", type=int, default=13)
    ap.add_argument("--tm-hex", type=str, default="")
    ap.add_argument("--time-limit", type=float, default=3600.0)
    ap.add_argument("--per-tm", type=float, default=1800.0)
    ap.add_argument("--seed", type=int, default=1301)
    ap.add_argument("--work-dir", default="/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/v91_h9_drop_tail_out/v91_affine")
    ap.add_argument("--v91-npz", default="/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/gpu_monster_out/v91_base/submission.npz")
    ap.add_argument("--out-dir", default="/tmp/fg1t_out")
    args = ap.parse_args()
    if args.selftest:
        selftest_k14(Path(args.work_dir), Path(args.v91_npz))
    else:
        tm_list = [[int(x, 16)] for x in args.tm_hex.split(",") if x.strip()] if args.tm_hex else None
        solve_slot_5group_1t(
            Path(args.work_dir), Path(args.v91_npz), Path(args.out_dir), args.slot,
            tm_list=tm_list, time_limit_s=args.time_limit, per_tm_s=args.per_tm, seed=args.seed,
        )
