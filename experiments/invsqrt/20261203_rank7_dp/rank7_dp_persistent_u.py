#!/usr/bin/env python3
"""
Blazing-fast C99 Exact Bellman DP with:
  1. Persistent raw-zero-pair ancillas U_k = (1-x_{20-2k})(1-x_{21-2k})!
     - Computing U_k into a clean ancilla costs +1.0 CCX ONCE, and erasing it at the end
       via `HMR q_u; CZ a b if b_u` costs 0.0 TE!
     - While U_k is alive (stored in bitmask `um` of active U_2..U_10), ANY L in S with
       low(L) >= k-1 gets `L & U_k` ADDED TO `free` (0.0 TE via `CZ L q_u`) for ALL
       subsequent HMR cuts!!
     - Furthermore, if TWO U_{k1}, U_{k2} are alive, `L & U_{k1} & U_{k2}` costs ONLY
       1.0 TE (`CCZ L q_u1 q_u2`) instead of 3.0 TE!!
     - Even better: we can ALSO compute `F_k = F_{k-1} & U_k` for +1.0 CCX if F_{k-1} in S
       and U_k is alive!
  2. Large hash table (1 << 22 = 4M slots) with overflow check, testing BOTH:
     - Rank-8 (`init = [X, Y, Z, F4, F6, F8]`, decoder -3.0, current champ tail=7.125 -> NET=4.125)
     - Rank-7 (`init = [A, B, C, F4, F8]`, decoder -4.0, target tail < 8.125 -> NET < 4.125)
  3. Also tests R7 named rec=3,4 and R7/R8 CX-cuts + persistent U_k!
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
#define HASH_SIZE (1 << 22)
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

static Basis named_state(const uint16_t *in, int nin) {
    Basis res;
    memset(&res, 0, sizeof(res));
    res.k = (uint8_t)nin;
    for (int i = 0; i < nin; i++) res.v[i] = in[i];
    /* sort ascending */
    for (int i = 0; i < nin; i++)
        for (int j = i + 1; j < nin; j++)
            if (res.v[j] < res.v[i]) { uint16_t t = res.v[i]; res.v[i] = res.v[j]; res.v[j] = t; }
    return res;
}

typedef struct {
    Basis b;
    uint16_t um;  /* bitmask of persistent live U_{i+1} for i=1..9 (bit i => U_{i+1} is live in a clean ancilla!) */
    int8_t rem;
    uint8_t used;
    float *val;
} Entry;

static Entry *table;
static int n_cached = 0;
static int g_overflow = 0;

static uint64_t hash_key(const Basis *b, uint16_t um, int rem) {
    uint64_t h = ((uint64_t)um << 8) ^ (uint64_t)rem ^ ((uint64_t)b->k << 32);
    h *= 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < b->k; i++) {
        h ^= (uint64_t)b->v[i] + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
    }
    return h;
}

static void clear_cache(void) {
    for (int i = 0; i < HASH_SIZE; i++) {
        if (table[i].used && table[i].val) free(table[i].val);
    }
    memset(table, 0, (size_t)HASH_SIZE * sizeof(Entry));
    n_cached = 0;
    g_overflow = 0;
}

static Entry *lookup_or_alloc(const Basis *b, uint16_t um, int rem, int *found) {
    uint64_t idx = hash_key(b, um, rem) & HASH_MASK;
    while (table[idx].used) {
        if (table[idx].rem == rem && table[idx].um == um && table[idx].b.k == b->k &&
            memcmp(table[idx].b.v, b->v, (size_t)b->k * sizeof(uint16_t)) == 0) {
            *found = 1;
            return &table[idx];
        }
        idx = (idx + 1) & HASH_MASK;
    }
    if (n_cached > 350000) { g_overflow = 1; *found = -1; return NULL; }
    *found = 0;
    table[idx].used = 1;
    table[idx].b = *b;
    table[idx].um = um;
    table[idx].rem = (int8_t)rem;
    table[idx].val = NULL;
    n_cached++;
    return &table[idx];
}

static int g_named = 1;
static int g_cx_max_dim = 0;
static int g_max_d = 2;
static int g_max_u = 0;      /* max persistent U_{i+1} ancillas simultaneously live! */
static int g_allow_u_rec = 0;/* allow computing F_{i+1} = F_i & U_{i+1} (+1 CCX) when U_{i+1} is live! */
static int g_gen_rec = 0;

/* U_{i+1} is valid (data-independent!) on classes e >= i:
   it equals 0 at e == i, and 1 at e > i.
   So on any L with low(L) >= i, `L & U_{i+1}` equals `L & F[i+1]` (i.e. clears bit i of L!).
   Notice: `L & (1 - U_{i+1})` = `L & (1 << i)`! */

static float *solve(const Basis *st, uint16_t um, int rem) {
    if (g_overflow) return NULL;
    int found = 0;
    Entry *ent = lookup_or_alloc(st, um, rem, &found);
    if (found == 1) return ent->val;
    if (found == -1) return NULL;

    uint16_t base[12];
    int nb = 2 + st->k;
    base[0] = FULL;
    base[1] = F[1];
    for (int i = 0; i < st->k; i++) base[2 + i] = st->v[i];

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

    /* Build free = rref({a & b : a, b in base} UNION {L & F[i+1] : L in S, low(L) >= i, bit i in um})! */
    uint16_t free_in[512];
    int nfi = 0;
    for (int i = 0; i < nb; i++) {
        for (int j = i; j < nb; j++) free_in[nfi++] = base[i] & base[j];
    }
    if (um) {
        for (int ui = 1; ui <= 9; ui++) {
            if (!((um >> ui) & 1)) continue;
            uint16_t low_forbidden = (uint16_t)((1 << ui) - 1);
            for (int si = 1; si < nS; si++) {
                uint16_t L = S[si];
                if (L & low_forbidden) continue; /* low(L) must be >= ui! */
                if ((L >> ui) & 1) {
                    /* L & (1 - U_{ui+1}) = (1 << ui) is FREE via Z L + CZ L q_u !! */
                    free_in[nfi++] = (uint16_t)(1 << ui);
                    break; /* all such L give the exact same vector (1 << ui)! */
                }
            }
        }
    }
    uint16_t free_b[16];
    int nfree = 0;
    rref_make(free_in, nfi, free_b, &nfree);

    uint16_t rep_of[2048], reps[2048];
    int rep_id[2048], nreps = 0;
    memset(rep_id, -1, sizeof(rep_id));
    for (int x = 0; x <= FULL; x++) {
        uint16_t r = red_vec((uint16_t)x, free_b, nfree);
        rep_of[x] = r;
        if (rep_id[r] < 0) { rep_id[r] = nreps; reps[nreps++] = r; }
    }

    double val_r[2048];
    for (int i = 0; i < nreps; i++) val_r[i] = (st->k == 0 && reps[i] == 0) ? 0.0 : 1e6;

    /* 1. CUT actions */
    if (st->k > 0) {
        int k = st->k;
        if (!g_named && k <= g_cx_max_dim) {
            int max_dual = 1 << k;
            for (int dual = 1; dual < max_dual; dual++) {
                int p = __builtin_ctz(dual);
                uint16_t v = st->v[p];
                uint16_t sub_in[9]; int ns = 0;
                for (int i = 0; i < k; i++) if (i != p) sub_in[ns++] = st->v[i] ^ (((dual >> i) & 1) ? v : 0);
                Basis sub = canon_state(sub_in, ns);
                float *cost = solve(&sub, um, rem);
                if (!cost) return NULL;
                for (int ri = 0; ri < nreps; ri++) {
                    uint16_t a = reps[ri];
                    double n = 0.5 * (cost[a] + cost[a ^ v]);
                    if (n < val_r[ri]) val_r[ri] = n;
                }
            }
        } else {
            for (int p = 0; p < k; p++) {
                uint16_t v = st->v[p];
                uint16_t sub_in[9]; int ns = 0;
                for (int i = 0; i < k; i++) if (i != p) sub_in[ns++] = st->v[i];
                Basis sub = g_named ? named_state(sub_in, ns) : canon_state(sub_in, ns);
                float *cost = solve(&sub, um, rem);
                if (!cost) return NULL;
                for (int ri = 0; ri < nreps; ri++) {
                    uint16_t a = reps[ri];
                    double n = 0.5 * (cost[a] + cost[a ^ v]);
                    if (n < val_r[ri]) val_r[ri] = n;
                }
            }
        }
    }

    /* 2. SPAWN PERSISTENT U_{i+1} ANCILLA (+1.0 CCX ONCE, erased at end for 0.0 TE!) */
    int n_live_u = __builtin_popcount(um);
    if (n_live_u < g_max_u && st->k + n_live_u < 8 && st->k > 0) {
        /* Only useful to spawn U_{ui+1} if there is some L in S with low(L) == ui or (low(L) >= ui and bit ui set),
           OR if spawning U_{ui+1} unlocks a depth-2 CCZ with another live U! */
        for (int ui = 1; ui <= 9; ui++) {
            if ((um >> ui) & 1) continue;
            /* Check if bit ui is not already in free_b (wait: even if bit ui is in free_b, U_{ui+1} could unlock bit ui+1!) */
            /* Require at least one L in S with low(L) <= ui and L & ((1<<ui)-1) == 0? Wait: low(L) >= ui! */
            int useful = 0;
            uint16_t low_forb = (uint16_t)((1 << ui) - 1);
            for (int si = 1; si < nS; si++) {
                uint16_t L = S[si];
                if (L & low_forb) continue;
                if ((L >> ui) & 1) { useful = 1; break; }
            }
            /* Also allow spawning U_{ui+1} if U_{ui} is ALREADY alive and some L has low(L)==ui-1 (for 1-CCZ depth-2!) */
            if (!useful && ui >= 2 && ((um >> (ui - 1)) & 1)) {
                uint16_t lf2 = (uint16_t)((1 << (ui - 1)) - 1);
                for (int si = 1; si < nS; si++) {
                    uint16_t L = S[si];
                    if ((L & lf2) == 0 && ((L >> (ui - 1)) & 1) && ((L >> ui) & 1)) { useful = 1; break; }
                }
            }
            if (!useful) continue;
            float *cost = solve(st, (uint16_t)(um | (1 << ui)), rem);
            if (!cost) return NULL;
            for (int ri = 0; ri < nreps; ri++) {
                double n = cost[reps[ri]] + 1.0;
                if (n < val_r[ri]) val_r[ri] = n;
            }
        }
    }

    /* 3. REBUILD actions (+1.0 CCX) */
    if (rem > 0 && st->k + n_live_u < 9) {
        uint8_t is_prod[2048];
        memset(is_prod, 0, sizeof(is_prod));
        for (int i = 1; i < nS; i++) {
            uint16_t xi = S[i];
            for (int j = i + 1; j < nS; j++) is_prod[xi & S[j]] = 1;
        }
        /* ALSO if g_allow_u_rec and U_{ui+1} is live in um, then for any L in S with low(L) >= ui,
           `L & F[ui+1]` = `L & U_{ui+1}` is ALSO reachable in 1 CCX!! */
        if (g_allow_u_rec && um) {
            for (int ui = 1; ui <= 9; ui++) {
                if (!((um >> ui) & 1)) continue;
                uint16_t low_forb = (uint16_t)((1 << ui) - 1);
                for (int si = 1; si < nS; si++) {
                    uint16_t L = S[si];
                    if ((L & low_forb) == 0) is_prod[L & F[ui + 1]] = 1;
                }
            }
        }

        uint16_t cands[2048]; int nc = 0;
        if (g_gen_rec) {
            for (int p = 1; p <= FULL; p++) if (is_prod[p] && !inS[p]) cands[nc++] = (uint16_t)p;
        } else {
            for (int j = 2; j < N; j++) {
                uint16_t fj = F[j];
                if (inS[fj]) continue;
                for (int p = 0; p <= FULL; p++) {
                    if (is_prod[p] && inS[p ^ fj]) { cands[nc++] = fj; break; }
                }
            }
        }
        uint8_t tried_sig[2048];
        memset(tried_sig, 0, sizeof(tried_sig));
        for (int ci = 0; ci < nc; ci++) {
            uint16_t w = cands[ci];
            uint16_t sup_in[10];
            for (int i = 0; i < st->k; i++) sup_in[i] = st->v[i];
            sup_in[st->k] = w;
            Basis sup = g_named ? named_state(sup_in, st->k + 1) : canon_state(sup_in, st->k + 1);
            if (!g_named) {
                if (sup.k <= st->k) continue;
                uint16_t sig = red_vec(red_vec(w, st->v, st->k), FIXED_BASE, 2);
                if (tried_sig[sig]) continue;
                tried_sig[sig] = 1;
            }
            float *cost = solve(&sup, um, rem - 1);
            if (!cost) return NULL;
            for (int ri = 0; ri < nreps; ri++) {
                double n = cost[reps[ri]] + 1.0;
                if (n < val_r[ri]) val_r[ri] = n;
            }
            /* In named mode, ALSO try replacing an interval (a^b) by (a, b) when w == a or w == b!
               (like tail_rank8_search.py line 66!) */
            if (g_named) {
                for (int i = 0; i < st->k; i++) {
                    uint16_t other = st->v[i] ^ w;
                    /* Only if other is a single F[m] (or strictly cleaner!) */
                    int is_f = 0;
                    for (int m = 2; m < N; m++) if (other == F[m]) is_f = 1;
                    if (!is_f) continue;
                    uint16_t sup2_in[10];
                    int ns2 = 0;
                    for (int j = 0; j < st->k; j++) if (j != i) sup2_in[ns2++] = st->v[j];
                    sup2_in[ns2++] = w;
                    sup2_in[ns2++] = other;
                    Basis sup2 = named_state(sup2_in, ns2);
                    float *cost2 = solve(&sup2, um, rem - 1);
                    if (!cost2) return NULL;
                    for (int ri = 0; ri < nreps; ri++) {
                        double n = cost2[reps[ri]] + 1.0;
                        if (n < val_r[ri]) val_r[ri] = n;
                    }
                }
            }
        }
    }

    /* 4. Sparse-U paid sign corrections — DISCOUNTED by already-live U_{i+1} in `um`!!
       Look: for d predicates U_{b0+1}, ..., U_{b_{d-1}+1}, each predicate ALREADY in `um`
       saves 1 CCX (cost = 2*d - 1 - count_live_in_um)!!
       Verify:
         - d=1, U_{b0+1} NOT in um: 1 CCZ -> cost 1.
         - d=1, U_{b0+1} IN um: CZ L q_u -> cost 0 (already in `free`!).
         - d=2, 0 in um: 2 CCX + 1 CCZ = cost 3.
         - d=2, 1 in um: 1 CCX (for the missing U) + 1 CCZ(L, q_u1, q_u2) = cost 2!
         - d=2, 2 in um: 1 CCZ(L, q_u1, q_u2) = cost 1!!
         - d=3, m in um: (3 - m) CCX + 1 CCX (combine) + 1 CCZ = 5 - m! (Wait: if d=3, need 1 extra CCX to AND two Us -> 5 - m!) */
    int pay_cost[2048];
    for (int i = 0; i < nreps; i++) pay_cost[i] = 999;
    for (int si = 1; si < nS; si++) {
        uint16_t L = S[si];
        if (L & 1) continue;
        int bits[11], nb_L = 0;
        uint16_t t = L;
        while (t) { bits[nb_L++] = __builtin_ctz(t); t &= t - 1; }
        int dmax = g_max_d;
        if (dmax > nb_L - 1) dmax = nb_L - 1;
        for (int d = 1; d <= dmax; d++) {
            int n_have = 0;
            for (int j = 0; j < d; j++) if ((um >> bits[j]) & 1) n_have++;
            int cost = 2 * d - 1 - n_have;
            if (cost <= 0) continue; /* already in free */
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
    uint16_t ch_r[2048]; int ch_w[2048]; int nch = 0;
    for (int i = 0; i < nreps; i++) if (pay_cost[i] < 999) { ch_r[nch] = reps[i]; ch_w[nch] = pay_cost[i]; nch++; }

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
                if (nv < val_r[tid] - 1e-12) { val_r[tid] = nv; changed = 1; }
            }
        }
    }

    float *out = malloc(2048 * sizeof(float));
    for (int x = 0; x <= FULL; x++) out[x] = (float)val_r[rep_id[rep_of[x]]];
    ent->val = out;
    return out;
}

static void run_case(const char *name, const uint16_t *init, int ninit, double dec_save,
                     int named, int rem, int cx_max_dim, int max_d, int max_u, int allow_u_rec, int gen_rec) {
    clear_cache();
    g_named = named;
    g_cx_max_dim = cx_max_dim;
    g_max_d = max_d;
    g_max_u = max_u;
    g_allow_u_rec = allow_u_rec;
    g_gen_rec = gen_rec;
    Basis st = named ? named_state(init, ninit) : canon_state(init, ninit);
    float *res = solve(&st, 0, rem);
    if (!res || g_overflow) {
        printf("  [%-28s] OVERFLOW (states=%d)\n", name, n_cached);
        fflush(stdout);
        return;
    }
    double tail = res[0];
    double net = tail + dec_save;
    double delta = net - 4.125;
    printf("  [%-28s] tail=%9.5f | NET=%9.5f (delta=%+.5f TE = %+.2f cost)%s | states=%d\n",
           name, tail, net, delta, delta * 36.0, (delta < -1e-9 ? " <<<< WIN!!!" : ""), n_cached);
    fflush(stdout);
}

int main(void) {
    table = calloc(HASH_SIZE, sizeof(Entry));
    for (int i = 0; i < N; i++) F[i] = (uint16_t)(FULL ^ ((1 << i) - 1));
    uint16_t fb_in[2] = {FULL, F[1]};
    int nf = 0;
    rref_make(fb_in, 2, FIXED_BASE, &nf);

    uint16_t R8[6] = { (uint16_t)(F[2]^F[10]), (uint16_t)(F[3]^F[9]), (uint16_t)(F[5]^F[7]), F[4], F[6], F[8] };
    uint16_t R7[5] = { (uint16_t)(F[2]^F[6]^F[10]), (uint16_t)(F[3]^F[6]^F[9]), (uint16_t)(F[5]^F[6]^F[7]), F[4], F[8] };

    printf("=== 1. CALIBRATION & PERSISTENT U_k ON RANK-8 (target tail < 7.125, NET < 4.125!) ===\n");
    run_case("R8_named_rec3_u0",        R8, 6, -3.0, 1, 3, 0, 2, 0, 0, 0);
    run_case("R8_named_rec3_u1",        R8, 6, -3.0, 1, 3, 0, 2, 1, 0, 0);
    run_case("R8_named_rec3_u2",        R8, 6, -3.0, 1, 3, 0, 2, 2, 0, 0);
    run_case("R8_named_rec3_u2_urec",   R8, 6, -3.0, 1, 3, 0, 2, 2, 1, 0);
    run_case("R8_named_rec3_u2_d3",     R8, 6, -3.0, 1, 3, 0, 3, 2, 1, 0);

    printf("\n=== 2. PERSISTENT U_k + REC3/4 ON RANK-7 (target tail < 8.125, NET < 4.125!) ===\n");
    run_case("R7_named_rec3_u0",        R7, 5, -4.0, 1, 3, 0, 2, 0, 0, 0);
    run_case("R7_named_rec4_u0",        R7, 5, -4.0, 1, 4, 0, 2, 0, 0, 0);
    run_case("R7_named_rec3_u1",        R7, 5, -4.0, 1, 3, 0, 2, 1, 0, 0);
    run_case("R7_named_rec3_u2",        R7, 5, -4.0, 1, 3, 0, 2, 2, 0, 0);
    run_case("R7_named_rec3_u2_urec",   R7, 5, -4.0, 1, 3, 0, 2, 2, 1, 0);
    run_case("R7_named_rec4_u1_urec",   R7, 5, -4.0, 1, 4, 0, 2, 1, 1, 0);
    run_case("R7_named_rec4_u2_urec",   R7, 5, -4.0, 1, 4, 0, 2, 2, 1, 0);

    printf("\n=== 3. CX-ROTATED CUTS + PERSISTENT U_k ON RANK-7 & RANK-8 ===\n");
    run_case("R7_cx4_rec3_u0",          R7, 5, -4.0, 0, 3, 4, 2, 0, 0, 0);
    run_case("R7_cx4_rec4_u0",          R7, 5, -4.0, 0, 4, 4, 2, 0, 0, 0);
    run_case("R7_cx4_rec3_u1_urec",     R7, 5, -4.0, 0, 3, 4, 2, 1, 1, 0);
    run_case("R7_cx3_rec3_u2_urec",     R7, 5, -4.0, 0, 3, 3, 2, 2, 1, 0);
    run_case("R8_cx4_rec2_u1_urec",     R8, 6, -3.0, 0, 2, 4, 2, 1, 1, 0);
    run_case("R8_cx3_rec3_u1_urec",     R8, 6, -3.0, 0, 3, 3, 2, 1, 1, 0);
    return 0;
}
"""

t0 = time.time()
c_file = Path("/content/rank7_dp_u.c") if Path("/content").exists() else Path("/tmp/rank7_dp_u.c")
b_file = c_file.with_suffix("")
c_file.write_text(C_CODE)
subprocess.run(["gcc", "-O3", "-march=native", str(c_file), "-o", str(b_file), "-lm"], check=True)
print(f"Compiled C99 in {time.time()-t0:.2f}s", flush=True)
p = subprocess.Popen([str(b_file)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print(f"Total wall={time.time()-t0:.2f}s", flush=True)
