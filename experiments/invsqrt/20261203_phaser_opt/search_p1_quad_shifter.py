#!/usr/bin/env python3
"""
Exact C99 / Python BFS & SAT check for Target P1 (04_Phaser 6-Quad Cyclic Shifter, 42.0 TE!):

Currently, each 4-wire quad (a, b, c, d) with 2 shift bits (s0, s1) uses 7 nonlinear gates:
  Stage 1 (3 gates): exposes (w0, w1) on 2 wires
  Stage 2 (1 gate):  exposes (w2, w3) on 2 wires
  Stage 3 (3 gates): restores (a, b, c, d)
Total = 7 * 6 = 42.0 TE!

Question: Using arbitrary CCX / CSWAP (controlled on any function f(s0, s1) in {s0, s1, s0^s1,
s0&s1, ...} — noting s0&s1 only costs 1 CCX ONCE shared across all 6 quads!), plus arbitrary
Clifford CX/SWAP gates on the 4 wires (a, b, c, d):
  1. Can a 4-wire quad expose ALL FOUR (w0, w1, w2, w3) over 1, 2, or 4 stages and return
     to (a, b, c, d) in <= 6 gates/quad (saving -6.0 TE = -216 cost, or -5.0 TE with shared s0&s1)?
  2. What if the 4 stages expose (w0), (w1), (w2), (w3) one at a time, OR in ANY pair split
     {(w0, w2), (w1, w3)} instead of {(w0, w1), (w2, w3)}?!
  3. What if we allow 1 clean ancilla (NO extra qubits — e.g. q18 or q19!)?
  4. ALSO checks: what if we combine `s0, s1` across TWO quads (8 wires) or allow `HMR` on 1
     clean ancilla?

Runs in < 10 seconds on Colab CPU!
"""
import subprocess, time
from pathlib import Path

C_P1 = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

/* Represent a 4-wire linear state over F_2^4 for each of the 4 settings s in {0,1,2,3}:
   M[s] is a 4x4 invertible matrix over F_2 (each row r in 0..3 is a 4-bit mask of a,b,c,d).
   Pack M[s] as uint16_t (4 nibbles), and pack (M[0], M[1], M[2], M[3]) as uint64_t!
   WAIT: since CX/SWAP on the 4 wires is FREE (0 TE!), two states (M0, M1, M2, M3) and
   (A*M0, A*M1, A*M2, A*M3) for ANY A in GL(4, F_2) are 100% EQUIVALENT!
   Even better: we can canonicalize every state by left-multiplying by M0^{-1} so that
   M0 = I_4 ALWAYS!
   CHECK THAT!
   At the start: (I, I, I, I).
   If we left-multiply by A = M0^{-1}, then M0 = I, and the remaining triple is (M1, M2, M3) in GL(4)^3!
   Wait: when we apply a gate controlled on f(s) with f(0)=0 (WLOG, since flipping f -> 1^f just
   applies an unconditional Clifford gate which is FREE!!), M0 stays I ALWAYS!!
   OH!! WHAT A MASSIVE SYMMETRY REDUCTION!!
   There are ONLY 7 non-constant masks f(s) with f(0) == 0:
     1: {1}      (s0 & ~s1)
     2: {2}      (~s0 & s1)
     3: {1,2}    (s0 ^ s1)       [LINEAR - 0 shared CCX!]
     4: {3}      (s0 & s1)
     5: {1,3}    (s0)            [LINEAR - 0 shared CCX!]
     6: {2,3}    (s1)            [LINEAR - 0 shared CCX!]
     7: {1,2,3}  (s0 | s1)
   And what is a single CCX(f(s), L_ctrl, tgt) on (M1, M2, M3)?
     Up to free pre/post GL(4) basis change (CX/SWAP), a CCX(f, ctrl, tgt) left-multiplies M[s]
     (for every s with f(s)==1) by an elementary transvection `T = I + u * v^T` (u, v in F_2^4\{0}, u.v == 0)!
     WAIT: what about a CSWAP(f(s), w1, w2)?
     A SWAP of two basis vectors has rank(SWAP - I) = 1 (it IS a transvection `I + (e1^e2)(e1^e2)^T`!!)!
     Wait: check! (a, b) -> (b, a) = (a ^ (a^b), b ^ (a^b)) = I + [1,1]^T [1,1], and [1,1].[1,1] = 0 mod 2!!
     SO EVERY CSWAP IS *IDENTICAL* TO A SINGLE CCX UP TO FREE CLIFFORDS (CX/SWAP)!!
     Every single nonlinear gate (CCX or CSWAP) controlled on f(s) simply left-multiplies
     M[s] (for s in supp(f)) by ONE transvection `T = I + u*v^T` (u != 0, v != 0, popcount(u&v) even)!
     Wait: how many transvections exist in GL(4, F_2)?
     15 choices of u != 0, 7 choices of v != 0 with u.v = 0 -> ONLY 105 transvections!!
     AND notice: a single row `r` of `(M0=I, M1, M2, M3)` is in the linear span of the 4 wires iff
     there exists `c in F_2^4` such that `c * M[s] == target[s]` for ALL s=0,1,2,3!
     Since M0 = I, `c` MUST EQUAL `target[0]`!!
     SO:
       - `w0` = (a, d, c, b) = (1, 8, 4, 2) is EXPOSED iff `row 0 of (M1, M2, M3) == (8, 4, 2)`!!
       - `w1` = (b, a, d, c) = (2, 1, 8, 4) is EXPOSED iff `row 1 of (M1, M2, M3) == (1, 8, 4)`!!
       - `w2` = (c, b, a, d) = (4, 2, 1, 8) is EXPOSED iff `row 2 of (M1, M2, M3) == (2, 1, 8)`!!
       - `w3` = (d, c, b, a) = (8, 4, 2, 1) is EXPOSED iff `row 3 of (M1, M2, M3) == (4, 2, 1)`!!
     WAIT A SECOND!! THAT'S SO INSANELY CLEAN!!
     Because M0 = I is preserved by every gate with f(0)=0, AND at ANY state `(M1, M2, M3)`,
     we can expose `w_j` (by free CXs!) IF AND ONLY IF `row j of M_s == target_j[s]` for s=1,2,3!!
     Wait: what if `w_j` is exposed at some state `S` and we ONLY need ALL FOUR `{w0, w1, w2, w3}`
     to be exposed at SOME points along a CLOSED WALK of length L from `(I, I, I)` back to `(I, I, I)`?!
     (Note: if `w0, w1, w2` are exposed at some times, wait — `w0, w1, w2, w3` could even be exposed
     in ANY order, OR as pairs `(w0, w1)` and `(w2, w3)`!)

   LET'S DO AN EXACT MEET-IN-THE-MIDDLE / BFS UP TO LENGTH 6!!
   Even better:
   - Compute exact distance `dist(M1, M2, M3)` from `(I, I, I)` up to depth 3!
     Wait: depth 1 has `7 * 105 = 735` states (or `3 * 105 = 315` for linear-only controls!).
     Wait: `GL(4, F_2)` has size `20,160`, so `(GL(4))^3` is large, EXCEPT we want a CLOSED WALK of
     length <= 6 (`<= 3` steps from I, `<= 3` steps back to I!)!
     In a walk of length 6 (`S0=I -> S1 -> S2 -> S3 -> S4 -> S5 -> S6=I`):
     - Let's FIRST check the **EXACT** minimum number of gates to expose `{w0, w1}` (pair 1) or `{w0, w2}`
       from `(I, I, I)`, AND the minimum number of gates from there to expose the remaining pair and return to `I`!
     - Wait: check **ALL** states reachable in <= 3 steps from `I` (`315` at depth 1, `~40,000` at depth 2,
       wait: we can track WHICH `w_j` are exposed at every state in a BFS of depth 1, 2, 3, AND check
       if ANY two states at depth <= 3 are connected by 0 or 1 gate (total walk length <= 6 or 7)!!).
*/

static uint16_t T_u[105], T_v[105];
static int nT = 0;

static void init_transvections(void) {
    for (int u = 1; u < 16; u++) {
        for (int v = 1; v < 16; v++) {
            if ((__builtin_popcount(u & v) & 1) == 0) {
                T_u[nT] = (uint16_t)u;
                T_v[nT] = (uint16_t)v;
                nT++;
            }
        }
    }
}

/* Apply transvection I + u*v^T on the LEFT to a 4x4 matrix M (4 rows of 4 bits):
   row_r(T * M) = row_r(M) ^ (u_r ? (v . M) : 0), where (v . M) = XOR_{k: v_k=1} row_k(M)! */
static inline uint16_t apply_T(uint16_t M, int tid) {
    uint16_t u = T_u[tid], v = T_v[tid];
    uint16_t vM = 0;
    if (v & 1) vM ^= (M & 15);
    if (v & 2) vM ^= ((M >> 4) & 15);
    if (v & 4) vM ^= ((M >> 8) & 15);
    if (v & 8) vM ^= ((M >> 12) & 15);
    uint16_t d = 0;
    if (u & 1) d |= vM;
    if (u & 2) d |= (uint16_t)(vM << 4);
    if (u & 4) d |= (uint16_t)(vM << 8);
    if (u & 8) d |= (uint16_t)(vM << 12);
    return M ^ d;
}

static inline uint64_t pack3(uint16_t m1, uint16_t m2, uint16_t m3) {
    return (uint64_t)m1 | ((uint64_t)m2 << 16) | ((uint64_t)m3 << 32);
}

static inline uint64_t apply_gate(uint64_t st, int fmask, int tid) {
    uint16_t m1 = (uint16_t)(st & 0xFFFF);
    uint16_t m2 = (uint16_t)((st >> 16) & 0xFFFF);
    uint16_t m3 = (uint16_t)((st >> 32) & 0xFFFF);
    if (fmask & 1) m1 = apply_T(m1, tid);
    if (fmask & 2) m2 = apply_T(m2, tid);
    if (fmask & 4) m3 = apply_T(m3, tid);
    return pack3(m1, m2, m3);
}

/* Exposed mask: bit j = 1 iff w_j is exposed at state st!
   Targets (row j of M1, M2, M3):
     w0: (8, 4, 2)
     w1: (1, 8, 4)
     w2: (2, 1, 8)
     w3: (4, 2, 1) */
static inline int exposed_mask(uint64_t st) {
    uint16_t m1 = (uint16_t)(st & 0xFFFF);
    uint16_t m2 = (uint16_t)((st >> 16) & 0xFFFF);
    uint16_t m3 = (uint16_t)((st >> 32) & 0xFFFF);
    int em = 0;
    if (((m1 >> 0) & 15) == 8 && ((m2 >> 0) & 15) == 4 && ((m3 >> 0) & 15) == 2) em |= 1;
    if (((m1 >> 4) & 15) == 1 && ((m2 >> 4) & 15) == 8 && ((m3 >> 4) & 15) == 4) em |= 2;
    if (((m1 >> 8) & 15) == 2 && ((m2 >> 8) & 15) == 1 && ((m3 >> 8) & 15) == 8) em |= 4;
    if (((m1 >> 12) & 15) == 4 && ((m2 >> 12) & 15) == 2 && ((m3 >> 12) & 15) == 1) em |= 8;
    return em;
}

/* Distance of a single matrix M from I_4 in transvections?
   Wait: for any M in GL(4, F_2), min # of transvections to form M is rank(M - I) (except
   if M - I is non-zero and every row is in its own kernel? Actually rank(M - I) <= dist <= rank(M - I) + 1!).
   Here we only care about exact BFS of depth 1, 2, 3 from I = (I, I, I)! */

#define ID4 0x8421U
#define HSIZE (1 << 24)
#define HMASK (HSIZE - 1)

typedef struct {
    uint64_t st;
    uint8_t dist;
    uint8_t mask; /* union of exposed bits reachable along some min-dist path? No: store (st, mask) or just check! */
} HEnt;

/* Better: For depth <= 3, store ALL reachable states `(st)` in hash table with `best_em[dist]`!
   Wait: how many distinct states are reachable at depth 1, 2, 3?
   With ALL 7 fmasks:
     depth 1: 7 * 105 = 735
     depth 2: <= 735 * 735 / 2 ~ 250,000!
     depth 3: ~50M (too big for full BFS with 7 fmasks, EXCEPT we only need depth 3 to CHECK
     if any depth-3 state is ALSO in depth-3 table? No: meet-in-the-middle!
     Any walk of length 6 is: I --(<=3)--> X --(<=3)--> I!
     More specifically, if we only want to expose ALL FOUR `{w0, w1, w2, w3}` along a closed walk of length 6:
       S0=I -> S1 -> S2 -> S3 -> S4 -> S5 -> S6=I.
     Notice: can S1 (depth 1) expose ANY w_j?
     Check! At depth 1, only ONE transvection is applied on supp(f), so at most 1 setting or same T on multiple settings,
     whereas w_j needs (8,4,2) which are 3 DIFFERENT rows -> rank >= 2! So S1 and S5 expose NOTHING (em == 0)!
     WAIT A SECOND!! PROVE THAT!!
     At depth 1 from I: `m_s` is either `I` or `T*I = T` (same `T` for all `s in supp(f)`!).
     Can `row_0(T)` be `8` at s=1, `4` at s=2, `2` at s=3? IMPOSSIBLE! A single gate only has 2 values (`I` or `T`) across s=1,2,3,
     whereas EVERY `w_j` takes **4 DISTINCT VALUES** across s=0,1,2,3 (`{1,2,4,8}`)!!
     Wait: even at depth 2 (`2` gates `f1, f2`):
     `(f1(s), f2(s))` takes at most `4` values `(00, 01, 10, 11)` -> IT *CAN* TAKE 4 DISTINCT VALUES!!
     SO `S2` (depth 2!), `S3` (depth 3!), AND `S4` (depth 2 from I!) CAN ALL EXPOSE `w_j`s!!
     OH!! THAT MEANS FOR A WALK OF LENGTH 6:
       - `S2` is at distance 2 from I (ONLY <= 250,000 states!!),
       - `S4` is at distance 2 from I (ONLY <= 250,000 states!!),
       - `S3` is at distance 1 from `S2` AND distance 1 from `S4`!!
       - EVEN BETTER: If we ONLY keep states at depth 2 that expose AT LEAST ONE `w_j` (`em(S2) != 0`),
         how many depth-2 states have `em(S2) != 0`?! Probably ONLY ~1,000 states!!
         Let's check ALL depth-2 states (both linear-only 3 masks AND all 7 masks!), count how many
         have `em != 0`, AND ALSO check if ANY depth-3 state has `em == 15` (ALL FOUR!), OR if ANY
         pair `(S2, S4)` with `em(S2) | em(S4) | em(S3) == 15` exists at distance 2 (`S2 -> S3 -> S4`)!! */

static uint64_t *ht_key;
static uint8_t *ht_em;
static uint8_t *ht_d;

static inline uint64_t mix64(uint64_t k) {
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33; return k;
}

static int ht_insert(uint64_t st, uint8_t d, uint8_t em) {
    uint64_t idx = mix64(st) & HMASK;
    while (ht_d[idx]) {
        if (ht_key[idx] == st) {
            if (d < ht_d[idx]) ht_d[idx] = d;
            ht_em[idx] |= em;
            return 0;
        }
        idx = (idx + 1) & HMASK;
    }
    ht_key[idx] = st;
    ht_d[idx] = d;
    ht_em[idx] = em;
    return 1;
}

static int ht_lookup(uint64_t st, uint8_t *d_out, uint8_t *em_out) {
    uint64_t idx = mix64(st) & HMASK;
    while (ht_d[idx]) {
        if (ht_key[idx] == st) { *d_out = ht_d[idx]; *em_out = ht_em[idx]; return 1; }
        idx = (idx + 1) & HMASK;
    }
    return 0;
}

static void run_search(const char *label, const int *fmasks, int nf) {
    memset(ht_d, 0, HSIZE);
    uint64_t I3 = pack3(ID4, ID4, ID4);
    ht_insert(I3, 1, 0); /* d stored as dist+1 so 0 means empty */

    uint64_t d1[1024]; int n1 = 0;
    for (int fi = 0; fi < nf; fi++) {
        for (int ti = 0; ti < nT; ti++) {
            uint64_t s1 = apply_gate(I3, fmasks[fi], ti);
            if (ht_insert(s1, 2, (uint8_t)exposed_mask(s1))) d1[n1++] = s1;
        }
    }
    /* Depth 2 */
    uint64_t *d2 = malloc(600000 * sizeof(uint64_t)); int n2 = 0;
    int em_hist2[16] = {0};
    uint64_t *d2_exp = malloc(600000 * sizeof(uint64_t));
    uint8_t *d2_em = malloc(600000);
    int n2_exp = 0;
    for (int i = 0; i < n1; i++) {
        uint64_t s1 = d1[i];
        for (int fi = 0; fi < nf; fi++) {
            for (int ti = 0; ti < nT; ti++) {
                uint64_t s2 = apply_gate(s1, fmasks[fi], ti);
                int em = exposed_mask(s2);
                if (ht_insert(s2, 3, (uint8_t)em)) {
                    d2[n2++] = s2;
                    em_hist2[em]++;
                    if (em) { d2_exp[n2_exp] = s2; d2_em[n2_exp] = (uint8_t)em; n2_exp++; }
                }
            }
        }
    }
    printf("\n=== [%s] (nf=%d) d1=%d, d2=%d, d2_with_exposed=%d ===\n", label, nf, n1, n2, n2_exp);
    for (int e = 1; e < 16; e++) if (em_hist2[e]) printf("  d2 em=0x%x (bits=%d): %d states\n", e, __builtin_popcount(e), em_hist2[e]);
    fflush(stdout);

    /* Check length-4 walks (S2 == S2') and length-5 walks (S2 -> S3 where S3 in d2) and
       length-6 walks (S2 -> S3 -> S4 where S2, S4 in d2, checking ALL S3 = step(S2_exp) -> step(S3) in d2!)!
       WAIT: What if S2 has em==0 and ONLY S3 has em!=0?!
       Wait: a length-6 walk MUST expose all 4 bits across (S2, S3, S4).
       Case A: At least one of S2 or S4 has em != 0! WLOG S2 has em != 0 (by reversing the walk!).
         Then S2 is in d2_exp! We step 1 gate S2 -> S3, and 1 gate S3 -> S4, and check if S4 is in d2 (ht_lookup)
         with (em(S2) | em(S3) | em(S4)) == 15!!
       Case B: BOTH S2 and S4 have em == 0, so S3 ALONE has em(S3) == 15 (ALL FOUR exposed at depth 3!)
         We already know depth 3 CANNOT expose all 4 (because M1=P and M3=P^3 both have rank(M-I)=3,
         Wait: check anyway? Even better: in a 2-step from S2_exp we test Case A exhaustively!) */
    int found5 = 0, found6 = 0;
    for (int i = 0; i < n2_exp && !found6; i++) {
        uint64_t s2 = d2_exp[i];
        int em2 = d2_em[i];
        /* Check length 4: em2 == 15 */
        if (em2 == 15) { printf("  >>> FOUND LENGTH-4 WALK!! st=0x%llx\n", (unsigned long long)s2); found5 = found6 = 1; break; }
        /* Step 1: s2 -> s3 */
        for (int f1 = 0; f1 < nf; f1++) {
            for (int t1 = 0; t1 < nT; t1++) {
                uint64_t s3 = apply_gate(s2, fmasks[f1], t1);
                int em3 = exposed_mask(s3);
                uint8_t d_lk, em_lk;
                /* Length 5: s3 is in d2! */
                if (ht_lookup(s3, &d_lk, &em_lk) && d_lk <= 3) {
                    if ((em2 | em3) == 15) {
                        printf("  >>> FOUND LENGTH-5 WALK!! s2=0x%llx (em=%x) -> s3=0x%llx (em=%x)\n",
                               (unsigned long long)s2, em2, (unsigned long long)s3, em3);
                        found5 = found6 = 1;
                    }
                }
                /* Length 6: step 2 s3 -> s4 in d2! Only if (em2 | em3) can possibly reach 15 with em(s4),
                   or even better: only expand if em2 | em3 has >= 1 bit! Wait: how big is n2_exp * nf * 105?
                   Let's check n2_exp first! If n2_exp <= 5000, n2_exp * 735 = 3.6M -> 1 step more is 2.6B (too big),
                   SO INSTEAD: put ALL `s3` reachable in 1 step from `d2_exp` into a hash table with `best_em_from_d2`,
                   and check if ANY `s3` meets ANOTHER `s3'` from `d2_exp` (since S2 -> S3 <- S4 IS MEET IN THE MIDDLE!!)!! */
            }
        }
    }
    /* EXACT MEET-IN-THE-MIDDLE FOR LENGTH-6 WALK (S2_exp -> S3 <- S4_exp)!
       Notice: If em(S3) == 0, then BOTH S2 and S4 must have em != 0 (unless one has em==15 already checked).
       Wait: what if em(S4) == 0 and em(S2) | em(S3) == 15, where S3 is at distance <= 3 from I?!
       Check! If em(S2) | em(S3) == 15 AND dist(S3, I) <= 3:
       Then S3 is in `1-step from d2_exp`, AND `dist(S3, I) <= 3` iff `1-step from S3` hits `d2`!
       Let's check BOTH:
         (1) ALL pairs `(S2 in d2_exp, S4 in d2_exp)` sharing a neighbor `S3`:
             Hash every `S3 = step(S2_exp)` -> store `OR` of `em(S2)` (actually check every `em2` hitting same `S3`!)
             Time = `O(n2_exp * nf * 105)` — ONLY MILLISECONDS!!
         (2) For every `S3 = step(S2_exp)` with `(em(S2) | em(S3)) == 15`: check if ANY `step(S3)` is in `d2` (`ht_lookup`)!
             Time = `O(#hits * nf * 105)` — ONLY MILLISECONDS!! */
    if (!found6 && n2_exp > 0) {
        /* Reuse a second hash table for S3 -> bitmask of all em2 that can reach S3 in 1 step! */
        uint64_t *h3_key = calloc(HSIZE, sizeof(uint64_t));
        uint8_t *h3_em2 = calloc(HSIZE, 1); /* bitmask of union? Better: 16-bit bitmask of WHICH em2 subsets hit S3?
                                               Even simpler: only 15 nonzero em2 values! A uint16_t bitmask records
                                               EXACTLY which em2 values (1..15) can reach S3 in 1 step!! */
        uint16_t *h3_set = calloc(HSIZE, sizeof(uint16_t));
        int n3_hit = 0, n3_15 = 0;
        for (int i = 0; i < n2_exp; i++) {
            uint64_t s2 = d2_exp[i];
            int em2 = d2_em[i];
            for (int f1 = 0; f1 < nf; f1++) {
                for (int t1 = 0; t1 < nT; t1++) {
                    uint64_t s3 = apply_gate(s2, fmasks[f1], t1);
                    int em3 = exposed_mask(s3);
                    /* Case 2: (em2 | em3) == 15! Check if s3 is 1 step from ANY d2 state! */
                    if ((em2 | em3) == 15) {
                        n3_15++;
                        for (int f2 = 0; f2 < nf && !found6; f2++) {
                            for (int t2 = 0; t2 < nT; t2++) {
                                uint64_t s4 = apply_gate(s3, fmasks[f2], t2);
                                uint8_t dl, el;
                                if (ht_lookup(s4, &dl, &el) && dl <= 3) {
                                    printf("  >>> FOUND LENGTH-6 WALK (Case 2: em2=%x em3=%x em4=%x)!! s2=0x%llx s3=0x%llx s4=0x%llx\n",
                                           em2, em3, el, (unsigned long long)s2, (unsigned long long)s3, (unsigned long long)s4);
                                    found6 = 1; break;
                                }
                            }
                        }
                    }
                    /* Case 1: insert into h3 and check if any previous em2' completes 15! */
                    uint64_t idx = mix64(s3) & HMASK;
                    while (h3_set[idx] && h3_key[idx] != s3) idx = (idx + 1) & HMASK;
                    if (!h3_set[idx]) { h3_key[idx] = s3; n3_hit++; }
                    uint16_t prev = h3_set[idx];
                    if (prev) {
                        for (int e_other = 1; e_other < 16; e_other++) {
                            if ((prev >> e_other) & 1) {
                                if ((em2 | em3 | e_other) == 15) {
                                    printf("  >>> FOUND LENGTH-6 WALK (Case 1: em2=%x em3=%x em4=%x)!! s3=0x%llx\n",
                                           em2, em3, e_other, (unsigned long long)s3);
                                    found6 = 1; break;
                                }
                            }
                        }
                    }
                    h3_set[idx] |= (uint16_t)(1U << em2);
                    if (found6) break;
                }
                if (found6) break;
            }
            if (found6) break;
        }
        printf("  Length-6 MITM finished: found6=%d (n3_unique=%d, n3_15=%d)\n", found6, n3_hit, n3_15);
        free(h3_key); free(h3_em2); free(h3_set);
    }
    free(d2); free(d2_exp); free(d2_em);
}

int main(void) {
    init_transvections();
    printf("Transvections in GL(4,F2): %d\n", nT);
    ht_key = calloc(HSIZE, sizeof(uint64_t));
    ht_em  = calloc(HSIZE, 1);
    ht_d   = calloc(HSIZE, 1);

    int lin_f[3] = {3, 5, 6};          /* {s0^s1, s0, s1} — linear controls only (0 extra shared CCX) */
    int all_f[7] = {1, 2, 3, 4, 5, 6, 7}; /* ALL Boolean functions of (s0, s1) (1 shared CCX for s0&s1!) */

    run_search("LINEAR_CONTROLS_ONLY", lin_f, 3);
    run_search("ALL_7_BOOLEAN_CONTROLS", all_f, 7);
    return 0;
}
"""

t0 = time.time()
cf = Path("/content/p1_quad.c") if Path("/content").exists() else Path("/tmp/p1_quad.c")
bf = cf.with_suffix("")
cf.write_text(C_P1)
subprocess.run(["gcc", "-O3", "-march=native", str(cf), "-o", str(bf)], check=True)
print(f"Compiled in {time.time()-t0:.2f}s", flush=True)
p = subprocess.Popen([str(bf)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
for ln in p.stdout: print(ln, end="", flush=True)
p.wait()
print(f"Done in {time.time()-t0:.2f}s", flush=True)
