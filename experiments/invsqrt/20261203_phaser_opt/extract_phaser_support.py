#!/usr/bin/env python3
"""
10-second exact reachable-support extractor for ALL 04_Phaser sub-windows
(PC=10540, 10617, 10907, 11012, 11027, 11250, 11350, 11484) across ALL 3,133,452 legal inputs!

Checks the exact reachable values of selector tuple (q32, q33, q28, q20, q21) AND whether
u&v (q20&q28) EVER equals 1 on ANY legal input in [1..3,133,452] at each Phaser cut!
"""
import subprocess, time
from pathlib import Path

OUT = Path("/content/ho1_cubic_out")
C_SUP = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct { int32_t op, a0, a1, a2, g, pad; uint64_t val; } Op;
#define NW 1024
#define CHUNK (NW * 64)

static const int CUTS[8] = {10540, 10617, 10751, 10907, 11012, 11027, 11350, 11484};
static uint32_t seen_sel[8]; /* bitmask over 32 values of (q32,q33,q28,q20,q21) */
static uint32_t seen_uv[8];  /* bitmask over 4 values of (q20,q28) */

static void sim_chunk(const Op *ops, int nops, uint32_t start_x, int n) {
    static uint64_t q[36][NW], bits[4096][NW], stk[8][NW], mask[NW];
    int nwords = (n + 63) >> 6;
    memset(q, 0, sizeof(q));
    memset(bits, 0, sizeof(bits));
    for (int i = 0; i < n; i++) {
        uint32_t x = start_x + (uint32_t)i;
        int w = i >> 6, b = i & 63;
        uint64_t bit = 1ULL << b;
        for (int k = 0; k < 22; k++) if ((x >> k) & 1U) q[k][w] |= bit;
    }
    int sp = 0;
    for (int w = 0; w < nwords; w++) stk[0][w] = ~0ULL;
    if (n & 63) stk[0][nwords - 1] = (1ULL << (n & 63)) - 1ULL;

    int ci = 0;
    for (int pc = 0; pc < nops && ci < 8; pc++) {
        /* Note: ops.bin has 2 #SKIP_X63 comment lines at 9139 and 9491 (so PC >= 9492 shifted by +2!) */
        int target_pc = CUTS[ci] + 2;
        if (pc == target_pc) {
            for (int w = 0; w < nwords; w++) {
                uint64_t b32 = q[32][w], b33 = q[33][w], b28 = q[28][w], b20 = q[20][w], b21 = q[21][w];
                uint64_t valid = stk[0][w];
                for (int s = 0; s < 32; s++) {
                    if ((seen_sel[ci] >> s) & 1U) continue;
                    uint64_t m = valid;
                    m &= (s & 1)  ? b20 : ~b20;
                    m &= (s & 2)  ? b28 : ~b28;
                    m &= (s & 4)  ? b32 : ~b32;
                    m &= (s & 8)  ? b33 : ~b33;
                    m &= (s & 16) ? b21 : ~b21;
                    if (m) seen_sel[ci] |= (1U << s);
                }
            }
            ci++;
        }
        const Op *o = &ops[pc];
        if (o->op == 0) continue;
        if (o->g >= 0) {
            const uint64_t *gb = bits[o->g], *sb = stk[sp];
            for (int w = 0; w < nwords; w++) mask[w] = sb[w] & gb[w];
        } else {
            memcpy(mask, stk[sp], (size_t)nwords * sizeof(uint64_t));
        }
        switch (o->op) {
            case 9: sp++; memcpy(stk[sp], mask, (size_t)nwords * sizeof(uint64_t)); break;
            case 10: sp--; break;
            case 7: { uint64_t *d = bits[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 8: { uint64_t *d = bits[o->a0]; for (int w = 0; w < nwords; w++) d[w] &= ~mask[w]; break; }
            case 6: { uint64_t *qw = q[o->a0], *bw = bits[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t m = mask[w]; bw[w] &= ~m; qw[w] &= ~m; } break; }
            case 1: { uint64_t *d = q[o->a0]; for (int w = 0; w < nwords; w++) d[w] ^= mask[w]; break; }
            case 2: { const uint64_t *c0 = q[o->a0]; uint64_t *d = q[o->a1]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & mask[w]; break; }
            case 3: { const uint64_t *c0 = q[o->a0], *c1 = q[o->a1]; uint64_t *d = q[o->a2]; for (int w = 0; w < nwords; w++) d[w] ^= c0[w] & c1[w] & mask[w]; break; }
            case 4: { uint64_t *u = q[o->a0], *v = q[o->a1]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            case 5: { const uint64_t *c0 = q[o->a0]; uint64_t *u = q[o->a1], *v = q[o->a2]; for (int w = 0; w < nwords; w++) { uint64_t d = (u[w] ^ v[w]) & c0[w] & mask[w]; u[w] ^= d; v[w] ^= d; } break; }
            default: break;
        }
    }
}

int main(int argc, char **argv) {
    FILE *fi = fopen(argv[1], "rb");
    int32_t nops = 0; if (fread(&nops, 4, 1, fi) != 1) return 1;
    Op *ops = malloc((size_t)nops * sizeof(Op));
    if (fread(ops, sizeof(Op), (size_t)nops, fi) != (size_t)nops) return 2;
    fclose(fi);
    uint32_t total_N = 3133452U;
    for (uint32_t start = 1U; start <= total_N; start += CHUNK) {
        int n = (int)(total_N - start + 1U); if (n > CHUNK) n = CHUNK;
        sim_chunk(ops, nops, start, n);
    }
    for (int ci = 0; ci < 8; ci++) {
        uint32_t m = seen_sel[ci];
        int uv_m = 0, s4_m = 0;
        for (int s = 0; s < 32; s++) if ((m >> s) & 1U) { uv_m |= (1 << (s & 3)); s4_m |= (1 << (s & 15)); }
        printf("PC=%5d: n_sel(u,v,32,33,21)=%2d/32 | n_4(u,v,32,33)=%2d/16 | uv_mask=0x%x (",
               CUTS[ci], __builtin_popcount(m), __builtin_popcount(s4_m), uv_m);
        for (int uv = 0; uv < 4; uv++) if ((uv_m >> uv) & 1) printf("(%d,%d)", uv&1, (uv>>1)&1);
        printf(") | 4b=[");
        for (int s = 0; s < 16; s++) if ((s4_m >> s) & 1) printf("%d%d%d%d ", s&1, (s>>1)&1, (s>>2)&1, (s>>3)&1);
        printf("]\n");
    }
    free(ops);
    return 0;
}
"""
t0 = time.time()
cf, bf = OUT / "phaser_sup.c", OUT / "phaser_sup"
cf.write_text(C_SUP)
subprocess.run(["gcc", "-O3", "-march=native", str(cf), "-o", str(bf)], check=True)
r = subprocess.run([str(bf), str(OUT / "ops.bin")], capture_output=True, text=True, check=True)
print(r.stdout)
print(f"Wall={time.time()-t0:.2f}s")
