#!/usr/bin/env python3
"""
Blazing-fast C99 Exact Bellman DP for Rank-7 (2-CCX decoder, -4.0 CCX!) & Rank-8 (-3.0 CCX!).

Solves in < 5 seconds on Colab CPU:
  - Rank-7 named wires rec=3, 4 (d=2, 3)
  - Rank-7 FULL CX-rotated cuts (all codim-1 hyperplanes!) rec=2, 3, 4 (d=2, 3)
  - Rank-7 FULL CX-rotated cuts + GENERAL 1-CCX rebuilds (any x&y in S!) rec=1, 2
  - Rank-8 calibration + FULL CX-rotated cuts rec=1, 2, 3!

Compiles C99 with gcc -O3 -march=native.
"""
import subprocess, time
from pathlib import Path

C_CODE = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define N 11
#define FULL ((1 << N) - 1)
#define MAX_STATES 262144
#define HASH_SIZE (1 << 19)
#define HASH_MASK (HASH_SIZE - 1)

static uint16_t F[N];
static uint16_t FIXED_BASE[2];

typedef struct {
    uint8_t k;
    uint16_t v[9];
} Basis;

static inline uint16_t red_vec(uint16_t x, const uint16_t *b, int k) {
    for (int i = 0; i < k; i++) {
        uint16_t y = x ^ b[i];
        if (y < x) x = y;
    }
    return x;
}

static void rref_make(const uint16_t *in, int nin, uint16_t *out, int *nout) {
    uint16_t v[16];
    int k = 0;
    for (int i = 0; i < nin; i++) {
        uint16_t r = red_vec(in[i], v, k);
        if (r) {
            for (int j = 0; j < k; j++) {
                if ((v[j] ^ r) < v[j]) v[j] ^= r;
            }
            v[k++] = r;
            /* sort descending */
            for (int a = k - 1; a > 0 && v[a] > v[a - 1]; a--) {
                uint16_t t = v[a]; v[a] = v[a - 1]; v[a - 1] = t;
            }
        }
    }
    memcpy(out, v, (size_t)k * sizeof(uint16_t));
    *nout = k;
}

static Basis canon_state(const uint16_t *in, int nin) {
    uint16_t tmp[16];
    int cnt = 0;
    for (int i = 0; i < nin; i++) {
        uint16_t r = red_vec(in[i], FIXED_BASE, 2);
        if (r) tmp[cnt++] = r;
    }
    Basis res;
    memset(&res, 0, sizeof(res));
    int k = 0;
    rref_make(tmp, cnt, res.v, &k);
    res.k = (uint8_t)k;
    return res;
}

static uint64_t hash_key(const Basis *b, int rem) {
    uint64_t h = (uint64_t)rem * 0x9e3779b97f4a7c15ULL ^ ((uint64_t)b->k << 48);
    for (int i = 0; i < b->k; i++) {
        h ^= (uint64_t)b->v[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

typedef struct {
    Basis b;
    int8_t rem;
    uint8_t used;
    double *val; /* array of size 2048 */
} Entry;

static Entry table[HASH_SIZE];
static int n_cached = 0;

static void clear_cache(void) {
    for (int i = 0; i < HASH_SIZE; i++) {
        if (table[i].used && table[i].val) {
            free(table[i].val);
        }
    }
    memset(table, 0, sizeof(table));
    n_cached = 0;
}

static Entry *lookup_or_alloc(const Basis *b, int rem, int *found) {
    uint64_t idx = hash_key(b, rem) & HASH_MASK;
    while (table[idx].used) {
        if (table[idx].rem == rem && table[idx].b.k == b->k &&
            memcmp(table[idx].b.v, b->v, (size_t)b->k * sizeof(uint16_t)) == 0) {
            *found = 1;
            return &table[idx];
        }
        idx = (idx + 1) & HASH_MASK;
    }
    *found = 0;
    table[idx].used = 1;
    table[idx].b = *b;
    table[idx].rem = (int8_t)rem;
    table[idx].val = NULL;
    n_cached++;
    return &table[idx];
}

static int g_cx_max_dim = 5;
static int g_max_d = 2;
static int g_gen_rec = 0;
static int g_pair_rec = 0;

static double *solve(const Basis *st, int rem) {
    int found = 0;
    Entry *ent = lookup_or_alloc(st, rem, &found);
    if (found) return ent->val;

    /* Build base = [FULL, F[1], st->v...] */
    uint16_t base[12];
    int nb = 2 + st->k;
    base[0] = FULL;
    base[1] = F[1];
    for (int i = 0; i < st->k; i++) base[2 + i] = st->v[i];

    /* Build span S (size 1 << nb) */
    int nS = 1 << nb;
    uint16_t S[2048];
    uint8_t inS[2048];
    memset(inS, 0, sizeof(inS));
    S[0] = 0; inS[0] = 1;
    int cur = 1;
    for (int i = 0; i < nb; i++) {
        uint16_t bi = base[i];
        for (int j = 0; j < cur; j++) {
            uint16_t x = S[j] ^ bi;
            S[cur + j] = x;
            inS[x] = 1;
        }
        cur <<= 1;
    }

    /* Build free = rref({a & b : a, b in base}) */
    uint16_t prods_b[128];
    int npb = 0;
    for (int i = 0; i < nb; i++) {
        for (int j = i; j < nb; j++) {
            prods_b[npb++] = base[i] & base[j];
        }
    }
    uint16_t free_b[16];
    int nfree = 0;
    rref_make(prods_b, npb, free_b, &nfree);

    /* Representatives */
    uint16_t rep_of[2048];
    uint16_t reps[2048];
    int rep_id[2048];
    int nreps = 0;
    memset(rep_id, -1, sizeof(rep_id));
    for (int x = 0; x <= FULL; x++) {
        uint16_t r = red_vec((uint16_t)x, free_b, nfree);
        rep_of[x] = r;
        if (rep_id[r] < 0) {
            rep_id[r] = nreps;
            reps[nreps++] = r;
        }
    }

    double val_r[2048];
    for (int i = 0; i < nreps; i++) {
        val_r[i] = (st->k == 0 && reps[i] == 0) ? 0.0 : 1e6;
    }

    /* 1. CUT actions */
    if (st->k > 0) {
        int k = st->k;
        if (k <= g_cx_max_dim) {
            int max_dual = 1 << k;
            for (int dual = 1; dual < max_dual; dual++) {
                int p = __builtin_ctz(dual);
                uint16_t v = st->v[p];
                uint16_t sub_in[9];
                int ns = 0;
                for (int i = 0; i < k; i++) {
                    if (i == p) continue;
                    sub_in[ns++] = st->v[i] ^ (((dual >> i) & 1) ? v : 0);
                }
                Basis sub = canon_state(sub_in, ns);
                double *cost = solve(&sub, rem);
                for (int ri = 0; ri < nreps; ri++) {
                    uint16_t a = reps[ri];
                    double n = 0.5 * (cost[a] + cost[a ^ v]);
                    if (n < val_r[ri]) val_r[ri] = n;
                }
            }
        } else {
            for (int p = 0; p < k; p++) {
                uint16_t v = st->v[p];
                uint16_t sub_in[9];
                int ns = 0;
                for (int i = 0; i < k; i++) if (i != p) sub_in[ns++] = st->v[i];
                Basis sub = canon_state(sub_in, ns);
                double *cost = solve(&sub, rem);
                for (int ri = 0; ri < nreps; ri++) {
                    uint16_t a = reps[ri];
                    double n = 0.5 * (cost[a] + cost[a ^ v]);
                    if (n < val_r[ri]) val_r[ri] = n;
                }
            }
        }
    }

    /* 2. REBUILD actions (+1.0 CCX) */
    if (rem > 0 && st->k < 9) {
        /* Compute all quadratic products x & y for x, y in S (Wait: x & y only depends on cosets?
           For nb <= 9, nS <= 512, nS*(nS-1)/2 <= 130,000 -> fast in C, OR even better:
           a product (a1^a2)&b = (a1&b)^(a2&b), so the set of quadratic products modulo S is
           simply {x & y : x, y in S}! Even faster: just iterate over pairs in S when nS <= 256,
           or over F[2..10]!) */
        uint8_t is_prod[2048];
        memset(is_prod, 0, sizeof(is_prod));
        for (int i = 1; i < nS; i++) {
            uint16_t xi = S[i];
            for (int j = i + 1; j < nS; j++) {
                is_prod[xi & S[j]] = 1;
            }
        }
        uint8_t tried_w[2048];
        memset(tried_w, 0, sizeof(tried_w));
        uint16_t cands[2048];
        int nc = 0;
        if (g_gen_rec) {
            for (int p = 1; p <= FULL; p++) {
                if (is_prod[p] && !inS[p]) cands[nc++] = (uint16_t)p;
            }
        } else {
            /* Standard: any F[j] (j=2..10) such that exists p with is_prod[p] and (p ^ F[j]) in S! */
            for (int j = 2; j < N; j++) {
                uint16_t fj = F[j];
                if (inS[fj]) continue;
                int ok = 0;
                for (int p = 0; p <= FULL; p++) {
                    if (is_prod[p] && inS[p ^ fj]) { ok = 1; break; }
                }
                if (ok) cands[nc++] = fj;
            }
        }
        for (int ci = 0; ci < nc; ci++) {
            uint16_t w = cands[ci];
            /* Avoid duplicate sup-spaces by reducing w mod S? No, canon_state handles it,
               just dedup by checking sup! */
            uint16_t sup_in[10];
            for (int i = 0; i < st->k; i++) sup_in[i] = st->v[i];
            sup_in[st->k] = w;
            Basis sup = canon_state(sup_in, st->k + 1);
            if (sup.k <= st->k) continue;
            /* Quick dedup via first new bit */
            uint16_t sig = red_vec(w, st->v, st->k);
            sig = red_vec(sig, FIXED_BASE, 2);
            if (tried_w[sig]) continue;
            tried_w[sig] = 1;

            double *cost = solve(&sup, rem - 1);
            for (int ri = 0; ri < nreps; ri++) {
                double n = cost[reps[ri]] + 1.0;
                if (n < val_r[ri]) val_r[ri] = n;
            }
        }
    }

    /* 3. Sparse-U paid sign corrections */
    int pay_cost[2048];
    for (int i = 0; i < nreps; i++) pay_cost[i] = 999;
    for (int si = 1; si < nS; si++) {
        uint16_t L = S[si];
        if (L & 1) continue; /* low bit == 0 */
        int bits[11], nb_L = 0;
        uint16_t t = L;
        while (t) { bits[nb_L++] = __builtin_ctz(t); t &= t - 1; }
        int dmax = g_max_d;
        if (dmax > nb_L - 1) dmax = nb_L - 1;
        for (int d = 1; d <= dmax; d++) {
            int cost = 2 * d - 1;
            int lim = 1 << d;
            for (int m = 1; m < lim; m++) {
                uint16_t ev = 0;
                for (int j = 0; j < d; j++) if ((m >> j) & 1) ev |= (uint16_t)(1 << bits[j]);
                uint16_t r = rep_of[ev];
                if (r) {
                    int rid = rep_id[r];
                    if (cost < pay_cost[rid]) pay_cost[rid] = cost;
                }
            }
        }
    }
    uint16_t ch_r[2048];
    int ch_w[2048];
    int nch = 0;
    for (int i = 0; i < nreps; i++) {
        if (pay_cost[i] < 999) {
            ch_r[nch] = reps[i];
            ch_w[nch] = pay_cost[i];
            nch++;
        }
    }

    /* Bellman-Ford / Dijkstra relaxation on reps (nreps <= 512, typically 16..128) */
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < nreps; i++) {
            double vi = val_r[i];
            if (vi >= 1e5) continue;
            uint16_t ri = reps[i];
            for (int c = 0; c < nch; c++) {
                int tid = rep_id[rep_of[ri ^ ch_r[c]]];
                double nv = vi + (double)ch_w[c];
                if (nv < val_r[tid] - 1e-12) {
                    val_r[tid] = nv;
                    changed = 1;
                }
            }
        }
    }

    double *out = malloc(2048 * sizeof(double));
    for (int x = 0; x <= FULL; x++) {
        out[x] = val_r[rep_id[rep_of[x]]];
    }
    ent->val = out;
    return out;
}

static void run_case(const char *name, const uint16_t *init, int ninit, double dec_save,
                     int rem, int cx_max_dim, int max_d, int gen_rec) {
    clear_cache();
    g_cx_max_dim = cx_max_dim;
    g_max_d = max_d;
    g_gen_rec = gen_rec;
    Basis st = canon_state(init, ninit);
    double *res = solve(&st, rem);
    double tail = res[0];
    double net = tail + dec_save;
    double delta = net - 4.125;
    printf("  [%-24s] tail=%9.5f | NET=%9.5f (delta=%+.5f TE = %+.2f cost)%s | states=%d\n",
           name, tail, net, delta, delta * 36.0, (delta < -1e-9 ? " <<<< WIN!!!" : ""), n_cached);
    fflush(stdout);
}

int main(void) {
    for (int i = 0; i < N; i++) F[i] = (uint16_t)(FULL ^ ((1 << i) - 1));
    uint16_t fb_in[2] = {FULL, F[1]};
    int nf = 0;
    rref_make(fb_in, 2, FIXED_BASE, &nf);

    uint16_t R8[6] = { (uint16_t)(F[2]^F[10]), (uint16_t)(F[3]^F[9]), (uint16_t)(F[5]^F[7]), F[4], F[6], F[8] };
    uint16_t R7[5] = { (uint16_t)(F[2]^F[6]^F[10]), (uint16_t)(F[3]^F[6]^F[9]), (uint16_t)(F[5]^F[6]^F[7]), F[4], F[8] };

    printf("=== RANK-7 (2-CCX decoder, -4.0 CCX) FULL CX-ROTATED CUTS + SPARSE-U ===\n");
    run_case("R7_cx5_rec2_d2", R7, 5, -4.0, 2, 5, 2, 0);
    run_case("R7_cx5_rec3_d2", R7, 5, -4.0, 3, 5, 2, 0);
    run_case("R7_cx5_rec3_d3", R7, 5, -4.0, 3, 5, 3, 0);
    run_case("R7_cx6_rec3_d2", R7, 5, -4.0, 3, 6, 2, 0);
    run_case("R7_cx5_rec4_d2", R7, 5, -4.0, 4, 5, 2, 0);
    run_case("R7_cx4_genrec1_d2", R7, 5, -4.0, 1, 4, 2, 1);
    run_case("R7_cx4_genrec2_d2", R7, 5, -4.0, 2, 4, 2, 1);
    run_case("R7_cx5_genrec2_d2", R7, 5, -4.0, 2, 5, 2, 1);

    printf("\n=== RANK-8 (3-CCX decoder, -3.0 CCX) FULL CX-ROTATED CUTS + SPARSE-U ===\n");
    run_case("R8_cx0_rec3_d2", R8, 6, -3.0, 3, 0, 2, 0);
    run_case("R8_cx5_rec2_d2", R8, 6, -3.0, 2, 5, 2, 0);
    run_case("R8_cx5_rec3_d2", R8, 6, -3.0, 3, 5, 2, 0);
    run_case("R8_cx5_rec3_d3", R8, 6, -3.0, 3, 5, 3, 0);
    run_case("R8_cx6_rec2_d2", R8, 6, -3.0, 2, 6, 2, 0);
    run_case("R8_cx4_genrec1_d2", R8, 6, -3.0, 1, 4, 2, 1);
    run_case("R8_cx4_genrec2_d2", R8, 6, -3.0, 2, 4, 2, 1);
    return 0;
}
"""

t0 = time.time()
c_file = Path("/content/rank7_dp.c") if Path("/content").exists() else Path("/tmp/rank7_dp.c")
b_file = c_file.with_suffix("")
c_file.write_text(C_CODE)
subprocess.run(["gcc", "-O3", "-march=native", str(c_file), "-o", str(b_file), "-lm"], check=True)
print(f"Compiled C99 in {time.time()-t0:.2f}s", flush=True)
p = subprocess.Popen([str(b_file)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print(f"Total wall={time.time()-t0:.2f}s", flush=True)
