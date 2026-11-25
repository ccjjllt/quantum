"""Turn 5 track 2 — dqiscan exact-implication audit of 890Q 175a61e3.

Runs goodpjw242's bit-parallel dqiscan.c on the full 890Q tape at 16,384 official and
16,384 stress shots, saving per-CCX/CCZ implication counts.  The local analyzer matches
the unfinish/unsynthesis CCX and reports candidates with zero observed failures.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

T0 = time.time()
OUT = Path("/kaggle/working/out")
OUT.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/scan890")
TMP.mkdir(parents=True, exist_ok=True)
INPUT = Path("/kaggle/input")
NW = 256
SEED_OFF = 1
SEED_STRESS = 2


def log(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)


SCAN_C = r'''/* Scan every CCZ / CCX of a DQI kmx circuit over sampled shots (values only) for redundant controls. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#define NQ 1024
#define NB 700000
static int NW;
static uint64_t *Q, *B;
static uint64_t *stk[64]; static int sp = 0;
static uint64_t rs = 88172645463325252ULL;
static inline uint64_t xs(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
#define QP(q) (Q + (size_t)(q) * NW)
#define BP(b) (B + (size_t)(b) * NW)
#define PC(x) __builtin_popcountll(x)
int main(int argc, char **argv) {
    FILE *f = fopen(argv[1], "r"); FILE *fs = fopen(argv[2], "rb"); FILE *fo = fopen(argv[3], "w");
    if (argc > 4) rs ^= strtoull(argv[4], 0, 10) * 0x9E3779B97F4A7C15ULL;
    if (fread(&NW, 4, 1, fs) != 1) return 1;
    Q = calloc((size_t)NQ * NW, 8); B = calloc((size_t)NB * NW, 8);
    uint64_t *syn = malloc((size_t)70 * 12 * NW * 8), *mb = malloc((size_t)4095 * 12 * NW * 8);
    if (fread(syn, 8, (size_t)70 * 12 * NW, fs) != (size_t)70 * 12 * NW) return 2;
    if (fread(mb, 8, (size_t)4095 * 12 * NW, fs) != (size_t)4095 * 12 * NW) return 3;
    uint64_t *full = malloc(NW * 8); for (int w = 0; w < NW; w++) full[w] = ~0ULL;
    uint64_t *m = malloc(NW * 8);
    for (int i = 0; i < 64; i++) stk[i] = malloc(NW * 8);
    memcpy(stk[0], full, NW * 8); sp = 0;
    static int ritem_q[4200][16], ritem_isq[4200][16], rn[4200];
    static char line[512]; long n = 0;
    while (fgets(line, sizeof line, f)) {
        if (line[0] == '\n') continue;
        if (!strncmp(line, "APPEND_TO_REGISTER", 18)) {
            char it[32]; int r; sscanf(line + 19, "%31s r%d", it, &r);
            ritem_isq[r][rn[r]] = it[0] == 'q'; ritem_q[r][rn[r]] = atoi(it + 1); rn[r]++; continue;
        }
        if (!strncmp(line, "REGISTER", 8)) {
            int r; char nm[32]; sscanf(line + 9, "r%d \"%31[^\"]\"", &r, nm);
            int idx = atoi(nm + 1); uint64_t *src = nm[0] == 'S' ? syn + (size_t)idx * 12 * NW : mb + (size_t)idx * 12 * NW;
            for (int k = 0; k < rn[r]; k++) memcpy(ritem_isq[r][k] ? QP(ritem_q[r][k]) : BP(ritem_q[r][k]), src + (size_t)k * NW, NW * 8);
            continue;
        }
        char name[32]; int a[4], na = 0; int cb = -1; char *p = line; int k = 0;
        while (*p && *p != ' ' && *p != '\n' && k < 31) name[k++] = *p++;
        name[k] = 0;
        while (*p) {
            while (*p == ' ') p++;
            if (*p == 'q' || *p == 'b') { if (p[1] >= '0' && p[1] <= '9') a[na++] = atoi(p + 1); }
            else if (!strncmp(p, "if", 2)) { p += 2; while (*p == ' ') p++; cb = atoi(p + 1); }
            while (*p && *p != ' ' && *p != '\n') p++;
            if (*p == '\n') break;
        }
        memcpy(m, stk[sp], NW * 8);
        if (cb >= 0) for (int w = 0; w < NW; w++) m[w] &= BP(cb)[w];
        if (!strcmp(name, "CCZ")) {
            uint64_t *x = QP(a[0]), *y = QP(a[1]), *z = QP(a[2]); long ex = 0, c0 = 0, c1 = 0, c2 = 0, c3 = 0;
            for (int w = 0; w < NW; w++) { uint64_t mm = m[w]; ex += PC(mm);
                c0 += PC(x[w] & y[w] & z[w] & mm); c1 += PC(x[w] & y[w] & ~z[w] & mm); c2 += PC(x[w] & ~y[w] & z[w] & mm); c3 += PC(~x[w] & y[w] & z[w] & mm); }
            fprintf(fo, "%ld CCZ %d %d %d %d %ld %ld %ld %ld %ld\n", n, a[0], a[1], a[2], cb, ex, c0, c1, c2, c3);
        } else if (!strcmp(name, "CCX")) {
            uint64_t *x = QP(a[0]), *y = QP(a[1]); long ex = 0, c0 = 0, c1 = 0, c2 = 0;
            for (int w = 0; w < NW; w++) { uint64_t mm = m[w]; ex += PC(mm); c0 += PC(x[w] & y[w] & mm); c1 += PC(x[w] & ~y[w] & mm); c2 += PC(~x[w] & y[w] & mm); }
            fprintf(fo, "%ld CCX %d %d %d %d %ld %ld %ld %ld\n", n, a[0], a[1], a[2], cb, ex, c0, c1, c2);
        }
        if (!strcmp(name, "CX")) { uint64_t *s = QP(a[0]), *t = QP(a[1]); for (int w = 0; w < NW; w++) t[w] ^= s[w] & m[w]; }
        else if (!strcmp(name, "CCX")) { uint64_t *x = QP(a[0]), *y = QP(a[1]), *t = QP(a[2]); for (int w = 0; w < NW; w++) t[w] ^= x[w] & y[w] & m[w]; }
        else if (!strcmp(name, "X")) { uint64_t *t = QP(a[0]); for (int w = 0; w < NW; w++) t[w] ^= m[w]; }
        else if (!strcmp(name, "BIT_INVERT")) { uint64_t *t = BP(a[0]); for (int w = 0; w < NW; w++) t[w] ^= m[w]; }
        else if (!strcmp(name, "HMR")) { uint64_t *t = QP(a[0]), *bb = BP(a[1]); for (int w = 0; w < NW; w++) { uint64_t r = xs(); bb[w] = (bb[w] & ~m[w]) | (r & m[w]); t[w] &= ~m[w]; } }
        else if (!strcmp(name, "R")) { uint64_t *t = QP(a[0]); for (int w = 0; w < NW; w++) t[w] &= ~m[w]; }
        else if (!strcmp(name, "SWAP")) { uint64_t *x = QP(a[0]), *y = QP(a[1]); for (int w = 0; w < NW; w++) { uint64_t t = (x[w] ^ y[w]) & m[w]; x[w] ^= t; y[w] ^= t; } }
        else if (!strcmp(name, "CSWAP")) { uint64_t *c = QP(a[0]), *x = QP(a[1]), *y = QP(a[2]); for (int w = 0; w < NW; w++) { uint64_t t = (x[w] ^ y[w]) & c[w] & m[w]; x[w] ^= t; y[w] ^= t; } }
        else if (!strcmp(name, "PUSH_CONDITION")) { sp++; memcpy(stk[sp], m, NW * 8); }
        else if (!strcmp(name, "POP_CONDITION")) { sp--; }
        else if (!strcmp(name, "BIT_STORE0")) { uint64_t *t = BP(a[0]); for (int w = 0; w < NW; w++) t[w] &= ~m[w]; }
        else if (!strcmp(name, "BIT_STORE1")) { uint64_t *t = BP(a[0]); for (int w = 0; w < NW; w++) t[w] |= m[w]; }
        n++;
    }
    fprintf(stderr, "ops simulated %ld\n", n);
    fclose(fo); return 0;
}
'''


def main():
    pack = next(iter(INPUT.rglob("submission_final.pack")))
    with zipfile.ZipFile(pack) as z:
        m = next(x for x in z.namelist() if x.endswith("dqi.kmb"))
        dst = TMP / "q890.kmb"
        with z.open(m) as s, dst.open("wb") as d:
            shutil.copyfileobj(s, d, 1 << 22)
    ver = next(iter(INPUT.rglob("verify_submission_dqi.py")))
    sys.path.insert(0, str(ver.parents[2] / "kickmix"))
    sys.path.insert(1, str(ver.parents[1]))
    import kickmix as km
    from dqi import verify_submission_dqi as vdqi
    c = km.Circuit.from_file(str(dst), format="kmb")
    kmx = TMP / "q890.kmx"
    c.to_file(str(kmx), format="kmx")
    log(f"kmx {kmx.stat().st_size/1e6:.0f}MB Q={c.num_qubits} bits={c.num_bits}")
    del c

    (TMP / "dqiscan.c").write_text(SCAN_C)
    subprocess.run(["gcc", "-O3", "-o", str(TMP / "dqiscan"), str(TMP / "dqiscan.c")], check=True)
    spec = vdqi.ProblemSpecDQI.benchmark_instance()
    tables = vdqi.FieldTables(km.GF2Field(spec.degree))
    w_off = vdqi.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2

    def write_shots(path, w, seed):
        syn, mb, _ = vdqi.sample_shots(spec, tables, np.random.default_rng(seed), NW * 64, w)
        pk = lambda col: np.packbits(col.astype(np.uint8).reshape(NW, 64), axis=1, bitorder="little").view(np.uint64).ravel()
        with open(path, "wb") as f:
            np.array([NW], np.int32).tofile(f)
            for i in range(syn.shape[1]):
                for b in range(12):
                    pk((syn[:, i] >> b) & 1).tofile(f)
            for i in range(mb.shape[1]):
                for b in range(12):
                    pk((mb[:, i] >> b) & 1).tofile(f)

    for tag, w, seed in (("official", w_off, SEED_OFF),
                         ("stress", np.full(len(w_off), 1 / len(w_off)), SEED_STRESS)):
        shots = TMP / f"shots_{tag}.bin"
        write_shots(shots, w, seed)
        log(f"{tag} shots.bin {shots.stat().st_size/1e6:.0f}MB")
        subprocess.run([str(TMP / "dqiscan"), str(kmx), str(shots), str(OUT / f"scan890_{tag}.txt"), str(seed)], check=True)
        log(f"{tag} scan done")
        shots.unlink()


if __name__ == "__main__":
    main()
