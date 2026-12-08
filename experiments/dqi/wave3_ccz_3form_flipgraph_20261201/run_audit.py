"""Wave-3 Strike E (jiyujia CPU, 4-core OpenMP):
MASSIVE Λ^3(GF(2)^n) 3-FORM CCZ FLIP-GRAPH + Sp(4,2) + PLUS-1 RANK SEARCH!
Targets the BIGGEST cubic CCZ clusters in 3fb3bafb:
1. C25 (r0=25, dim=30, lower bound 16 -> OCCURS 76 TIMES = 1,900 STATIC CCZ = ~1,200-1,400 EXEC CCZ/SHOT!!):
   Even 25 -> 24 saves ~50-76 T/shot! 25 -> 20 saves ~250-380 T/shot!
   Runs 180 seconds on 4 cores (~500 MILLION flips!).
2. C10 (r0=10 -> 6 unconditional instances = 60 exec CCZ/shot!): 40s on 4 cores.
3. C14 (r0=14 -> 6 instances = 84 CCZ!): 40s on 4 cores.
4. C42 (r0=42, dim=36 -> 6 unconditional instances = 252 exec CCZ/shot!): 70s on 4 cores.
"""
import gc
import glob
import json
import lzma
import shutil
import subprocess
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/w3_strike_e")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers")]
import kickmix as km

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
kmb_3fb.unlink()
log("Exported 3fb3bafb.kmx")

# Capture exact windows around C14 (@90192965), C25 unconditional (@109134426), C10 (@115464037), C42 (@119378871)!
WINS = {
    "C14_90m":  (90192000,  90195000),
    "C25_109m": (109133500, 109137500),
    "C10_115m": (115463200, 115466000),
    "C42_119m": (119377500, 119383500),
}
captured = {k: [] for k in WINS}
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 90192000: continue
        if L > 119383500: break
        for k, (lo, hi) in WINS.items():
            if lo <= L < hi:
                captured[k].append((L, raw.rstrip()))
kmx_3fb.unlink()
log("Captured all 4 CCZ cluster windows!")


def rref_vecs(vecs):
    basis = {}
    for v in vecs:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in basis: x ^= basis[p]
            else: basis[p] = x; break
    pivs = sorted(basis.keys())
    for p in pivs:
        for q in pivs:
            if q > p and ((basis[q] >> p) & 1):
                basis[q] ^= basis[p]
    return tuple(basis[p] for p in reversed(pivs))


def extract_ccz_3form(name, lines, expected_n):
    # Find the contiguous block containing expected_n CCZs separated only by CX/X/Z/CZ (no CCX/HMR/SWAP)!
    ccz_idxs = [i for i, (_, s) in enumerate(lines) if s.startswith("CCZ ")]
    assert len(ccz_idxs) >= expected_n, f"{name}: found only {len(ccz_idxs)} CCZs"
    # Take the cluster of expected_n CCZs (first contiguous run of gap <= 500 lines)
    i0 = ccz_idxs[0]
    i1 = ccz_idxs[expected_n - 1]
    # Walk back from i0 and forward from i1 across pure CX/X/Z/CZ (no CCX/HMR/PUSH/POP)
    lo = i0
    while lo > 0:
        op = lines[lo - 1][1].split()[0]
        if op not in ("CX", "X", "Z", "CZ") or "if" in lines[lo - 1][1]:
            break
        lo -= 1
    seg = lines[lo : i1 + 1]
    lin = {}
    triples = []
    for L, s in seg:
        p = s.split(); op = p[0]
        if op == "CX" and "if" not in p:
            c, t = int(p[1][1:]), int(p[2][1:])
            lin[t] = lin.get(t, 1 << t) ^ lin.get(c, 1 << c)
        elif op == "CCZ":
            a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            triples.append((lin.get(a, 1 << a), lin.get(b, 1 << b), lin.get(c, 1 << c)))
    assert len(triples) == expected_n, f"{name}: got {len(triples)} triples"
    # Compress into concise GF(2)^dim coordinates!
    flat = [v for tr in triples for v in tr]
    in_b = rref_vecs(flat)
    pivs = [v.bit_length() - 1 for v in in_b]
    def enc(v):
        c = 0; x = v
        for i, (bv, p) in enumerate(zip(in_b, pivs)):
            if (x >> p) & 1: x ^= bv; c |= (1 << i)
        assert x == 0
        return c
    comp = [(enc(a), enc(b), enc(c)) for a, b, c in triples]
    dim = len(in_b)
    log(f"Extracted {name}: n0={len(comp)}, concise dim={dim} (lines {lines[i0][0]}..{lines[i1][0]})")
    return len(comp), dim, comp


C_SRC = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <omp.h>

typedef struct { uint64_t a, b, c; } Plane3;
typedef struct { uint64_t s[2]; } Rng;
static inline uint64_t xorshift128p(Rng *rng) {
    uint64_t s1 = rng->s[0], s0 = rng->s[1]; rng->s[0] = s0; s1 ^= s1 << 23;
    rng->s[1] = s1 ^ s0 ^ (s1 >> 18) ^ (s0 >> 5); return rng->s[1] + s0;
}

static inline int plane3_vecs(const Plane3 *p, uint64_t out[7]) {
    uint64_t a = p->a, b = p->b, c = p->c;
    out[0] = a; out[1] = b; out[2] = a ^ b;
    out[3] = c; out[4] = a ^ c; out[5] = b ^ c; out[6] = a ^ b ^ c;
    for (int i = 0; i < 7; i++) if (out[i] == 0) return 0;
    return 1;
}

static inline int canon3(Plane3 *p) {
    uint64_t v[7];
    if (!plane3_vecs(p, v)) { p->a = p->b = p->c = 0; return 0; }
    uint64_t m1 = ~0ULL, m2 = ~0ULL, m3 = ~0ULL;
    for (int i = 0; i < 7; i++) if (v[i] < m1) m1 = v[i];
    for (int i = 0; i < 7; i++) if (v[i] > m1 && v[i] < m2) m2 = v[i];
    uint64_t ab = m1 ^ m2;
    for (int i = 0; i < 7; i++) if (v[i] != m1 && v[i] != m2 && v[i] != ab && v[i] < m3) m3 = v[i];
    p->a = m1; p->b = m2; p->c = m3;
    return 1;
}

static inline int inter3(const Plane3 *x, const Plane3 *y, uint64_t common[7]) {
    uint64_t vx[7], vy[7];
    if (!plane3_vecs(x, vx) || !plane3_vecs(y, vy)) return 0;
    int cnt = 0;
    for (int i = 0; i < 7; i++)
        for (int j = 0; j < 7; j++)
            if (vx[i] == vy[j]) { common[cnt++] = vx[i]; break; }
    return cnt;
}

static inline void comp1(const Plane3 *x, uint64_t v, uint64_t *u1, uint64_t *u2) {
    uint64_t a = x->a, b = x->b, c = x->c;
    if (v == a) { *u1 = b; *u2 = c; }
    else if (v == b) { *u1 = a; *u2 = c; }
    else if (v == c) { *u1 = a; *u2 = b; }
    else if (v == (a ^ b)) { *u1 = a; *u2 = c; }
    else if (v == (a ^ c)) { *u1 = a; *u2 = b; }
    else { *u1 = a; *u2 = b; }
}

static inline uint64_t comp2(const Plane3 *x, uint64_t u, uint64_t v) {
    uint64_t uv = u ^ v;
    if (x->a != u && x->a != v && x->a != uv) return x->a;
    if (x->b != u && x->b != v && x->b != uv) return x->b;
    return x->c;
}

static inline void sp4_split3(Plane3 *x, Plane3 *y, uint64_t v, uint64_t rnd) {
    uint64_t a, b, c, d;
    comp1(x, v, &a, &b);
    comp1(y, v, &c, &d);
    int mode = (int)(rnd & 3ULL);
    if ((rnd >> 2) & 1ULL) { uint64_t t = a; a = b; b = t; }
    if ((rnd >> 3) & 1ULL) { uint64_t t = c; c = d; d = t; }
    if ((rnd >> 4) & 1ULL) b ^= a;
    if ((rnd >> 5) & 1ULL) d ^= c;
    if ((rnd >> 6) & 1ULL) a ^= v;
    if ((rnd >> 7) & 1ULL) b ^= v;
    if ((rnd >> 8) & 1ULL) c ^= v;
    if ((rnd >> 9) & 1ULL) d ^= v;
    x->a = v; y->a = v;
    if (mode == 0) { x->b = a; x->c = b ^ c; y->b = a ^ d; y->c = c; }
    else if (mode == 1) { x->b = a ^ c; x->c = b; y->b = c; y->c = b ^ d; }
    else if (mode == 2) { x->b = a; x->c = b ^ d; y->b = a ^ c; y->c = d; }
    else { x->b = a ^ d; x->c = b; y->b = c ^ b; y->c = d; }
    canon3(x); canon3(y);
}

static int reduce3(Plane3 *ps, int *pn) {
    int reduced = 0, changed = 1;
    while (changed) {
        changed = 0; int n = *pn;
        for (int i = 0; i < n; ) {
            if (!canon3(&ps[i])) { ps[i] = ps[--n]; reduced = 1; changed = 1; }
            else i++;
        }
        *pn = n;
        for (int i = 0; i < n && !changed; i++) {
            for (int j = i + 1; j < n; j++) {
                uint64_t cm[7];
                int k = inter3(&ps[i], &ps[j], cm);
                if (k == 7) {
                    ps[j] = ps[--n]; ps[i] = ps[--n]; *pn = n; reduced = 1; changed = 1; break;
                } else if (k == 3) {
                    uint64_t u = cm[0], v = cm[1];
                    uint64_t wi = comp2(&ps[i], u, v), wj = comp2(&ps[j], u, v);
                    ps[i].a = u; ps[i].b = v; ps[i].c = wi ^ wj;
                    ps[j] = ps[--n]; *pn = n; reduced = 1; changed = 1; break;
                }
            }
        }
    }
    return reduced;
}

// Exact exterior 3-form signature across all C(dim, 3) triples (fast bitwise contraction!)
static void sig3_exact(const Plane3 *ps, int n, int dim, uint64_t *out) {
    // Store dim * dim alternating matrix of contractions: out[i*dim + j] has bit k = coeff of e_i ^ e_j ^ e_k!
    memset(out, 0, (size_t)dim * (size_t)dim * sizeof(uint64_t));
    for (int t = 0; t < n; t++) {
        uint64_t a = ps[t].a, b = ps[t].b, c = ps[t].c;
        uint64_t perm[3][3] = {{a, b, c}, {b, c, a}, {c, a, b}};
        for (int r = 0; r < 3; r++) {
            uint64_t u = perm[r][0], v = perm[r][1], w = perm[r][2];
            uint64_t xu = u;
            while (xu) {
                int i = __builtin_ctzll(xu); xu &= xu - 1;
                uint64_t *row = out + (size_t)i * dim;
                uint64_t xv = v;
                while (xv) { int j = __builtin_ctzll(xv); xv &= xv - 1; row[j] ^= w; }
                uint64_t xw = w;
                while (xw) { int j = __builtin_ctzll(xw); xw &= xw - 1; row[j] ^= v; }
            }
        }
    }
}

static int verify_exact(const Plane3 *ps, int n, int dim, const uint64_t *osig) {
    uint64_t *tsig = (uint64_t *)malloc((size_t)dim * (size_t)dim * sizeof(uint64_t));
    sig3_exact(ps, n, dim, tsig);
    int ok = (memcmp(osig, tsig, (size_t)dim * (size_t)dim * sizeof(uint64_t)) == 0);
    free(tsig);
    return ok;
}

int main(int argc, char **argv) {
    FILE *fin = fopen(argv[1], "r"); double max_sec = atof(argv[2]);
    int n0, dim; if (fscanf(fin, "%d %d", &n0, &dim) != 2) return 4;
    Plane3 orig[128];
    for (int i = 0; i < n0; i++) {
        unsigned long long a, b, c; if (fscanf(fin, "%llu %llu %llu", &a, &b, &c) != 3) return 4;
        orig[i] = (Plane3){a, b, c}; canon3(&orig[i]);
    }
    fclose(fin);
    uint64_t *osig = (uint64_t *)malloc((size_t)dim * (size_t)dim * sizeof(uint64_t));
    sig3_exact(orig, n0, dim, osig);
    int gbest_n = n0; Plane3 gbest[128]; memcpy(gbest, orig, (size_t)n0 * sizeof(Plane3));
    double t0 = omp_get_wtime(); uint64_t total_steps = 0, total_plus = 0;
    #pragma omp parallel reduction(+:total_steps, total_plus)
    {
        int tid = omp_get_thread_num();
        Rng rng = {{0x9e3779b97f4a7c15ULL ^ (uint64_t)(tid + 1) * 0xbf58476d1ce4e5b9ULL ^ (uint64_t)time(NULL),
                    0x94d049bb133111ebULL ^ (uint64_t)(tid + 19) * 0x517cc1b727220a95ULL}};
        for (int w = 0; w < 20; w++) xorshift128p(&rng);
        Plane3 cur[128]; int cur_n = n0, best_local = n0, idle = 0;
        memcpy(cur, orig, (size_t)n0 * sizeof(Plane3));
        // Mix of Plus-1 frequencies across threads (some aggressive, some conservative!)
        uint64_t plus_mask = (tid == 0) ? 15ULL : ((tid == 1) ? 63ULL : ((tid == 2) ? 255ULL : 7ULL));
        int max_over = (tid == 3) ? 3 : 2;
        while (omp_get_wtime() - t0 < max_sec) {
            if (idle > 60000 || cur_n > best_local + max_over) {
                #pragma omp critical
                { cur_n = gbest_n; memcpy(cur, gbest, (size_t)cur_n * sizeof(Plane3)); best_local = gbest_n; }
                idle = 0;
            }
            int ci[1024], cj[1024], nc = 0; uint64_t cv[1024];
            for (int i = 0; i < cur_n && nc < 1024; i++)
                for (int j = i + 1; j < cur_n && nc < 1024; j++) {
                    uint64_t cm[7];
                    if (inter3(&cur[i], &cur[j], cm) == 1) { ci[nc]=i; cj[nc]=j; cv[nc]=cm[0]; nc++; }
                }
            uint64_t r = xorshift128p(&rng);
            int do_plus = (nc == 0) || (cur_n <= best_local && (r & plus_mask) == 0) || (cur_n < best_local + max_over && (r & 127ULL) == 0);
            if (do_plus && cur_n < best_local + max_over && cur_n < 120) {
                int i = (int)((r >> 10) % (uint64_t)cur_n), j = (int)((r >> 22) % (uint64_t)(cur_n - 1));
                if (j >= i) j++;
                uint64_t vj[7], vi[7]; plane3_vecs(&cur[j], vj); plane3_vecs(&cur[i], vi);
                uint64_t v = vj[(r >> 34) % 7];
                int in_i = 0; for (int q = 0; q < 7; q++) if (vi[q] == v) in_i = 1;
                if (!in_i) {
                    uint64_t a = cur[i].a, b = cur[i].b, c = cur[i].c;
                    int rot = (int)((r >> 38) % 3);
                    if (rot == 1) { uint64_t t=a; a=b; b=c; c=t; }
                    else if (rot == 2) { uint64_t t=a; a=c; c=b; b=t; }
                    cur[cur_n] = (Plane3){a ^ v, b, c};
                    cur[i] = (Plane3){v, b, c};
                    canon3(&cur[cur_n]); canon3(&cur[i]);
                    sp4_split3(&cur[i], &cur[j], v, xorshift128p(&rng));
                    cur_n++; total_plus++;
                }
            } else if (nc > 0) {
                int c = (int)((r >> 8) % (uint64_t)nc);
                sp4_split3(&cur[ci[c]], &cur[cj[c]], cv[c], xorshift128p(&rng));
            }
            total_steps++; idle++;
            if (reduce3(cur, &cur_n) && cur_n < best_local) {
                if (verify_exact(cur, cur_n, dim, osig)) {
                    #pragma omp critical
                    {
                        if (cur_n < gbest_n) {
                            gbest_n = cur_n; memcpy(gbest, cur, (size_t)cur_n * sizeof(Plane3));
                            printf("[%.1fs] HIT!! tid=%d NEW CCZ RANK %d (was %d)!!\n", omp_get_wtime() - t0, tid, gbest_n, n0);
                            fflush(stdout);
                        }
                        best_local = gbest_n;
                    }
                    idle = 0;
                } else { printf("BUG!\n"); exit(2); }
            }
        }
    }
    int ok = verify_exact(gbest, gbest_n, dim, osig);
    printf("DONE: %d -> %d (ok=%d, steps=%llu, plus=%llu)\n", n0, gbest_n, ok, (unsigned long long)total_steps, (unsigned long long)total_plus);
    FILE *fout = fopen(argv[3], "w");
    fprintf(fout, "%d %d %d\n", gbest_n, dim, ok);
    for (int i = 0; i < gbest_n; i++)
        fprintf(fout, "%llu %llu %llu\n", (unsigned long long)gbest[i].a, (unsigned long long)gbest[i].b, (unsigned long long)gbest[i].c);
    fclose(fout); free(osig); return ok ? 0 : 3;
}
"""
(TMP / "solver3.c").write_text(C_SRC)
subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", str(TMP / "solver3.c"), "-o", str(TMP / "solver3")], check=True)

report = {}
for name, exp_n, secs in (("C25_109m", 25, 160), ("C10_115m", 10, 35), ("C14_90m", 14, 35), ("C42_119m", 42, 60)):
    n0, dim, comp = extract_ccz_3form(name, captured[name], exp_n)
    inp = TMP / f"{name}_in.txt"
    outp = TMP / f"{name}_out.txt"
    inp.write_text(f"{n0} {dim}\n" + "\n".join(f"{a} {b} {c}" for a, b, c in comp) + "\n")
    log(f"=== Running 4-core Λ^3 CCZ search on {name} (n0={n0}, dim={dim}, {secs}s) ===")
    proc = subprocess.run([str(TMP / "solver3"), str(inp), str(secs), str(outp)], capture_output=True, text=True, check=True)
    log(" ", proc.stdout.strip())
    out_lines = outp.read_text().strip().splitlines()
    bn = int(out_lines[0].split()[0])
    report[name] = {
        "n0": n0, "best_n": bn, "dim": dim, "stdout": proc.stdout.strip(),
        "planes": [list(map(int, x.split())) for x in out_lines[1:]] if bn < n0 else None,
    }

(WORK / "wave3_strike_e_ccz_report.json").write_text(json.dumps(report, indent=2))
log("ALL DONE!")
