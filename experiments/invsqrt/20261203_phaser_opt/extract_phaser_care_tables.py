#!/usr/bin/env python3
"""
1.5-second exact all-3,133,452-input care-table extractor at 4 Phaser cuts
using cached /content/ho1_cubic_out/ops.bin on Colab inv_ho1.
"""
import subprocess, time
from pathlib import Path

OUT = Path("/content/ho1_cubic_out")
C_SRC = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>

typedef struct { int32_t op, a0, a1, a2, g, pad; uint64_t val; } Op;
#define NW 1024
#define CHUNK (NW * 64)

static const int CUTS[4] = {10617, 10907, 11350, 11484};
static uint8_t seen0[128], seen1[256], seen2[128], seen3[256];
static uint32_t cnt_phc_uv11 = 0, cnt_phd_uv11 = 0;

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
    for (int pc = 0; pc < nops && ci < 4; pc++) {
        int target_pc = CUTS[ci] + 2;
        if (pc == target_pc) {
            for (int w = 0; w < nwords; w++) {
                uint64_t valid = stk[0][w];
                if (!valid) continue;
                int nb = (w == nwords - 1 && (n & 63)) ? (n & 63) : 64;
                if (ci == 0) {
                    uint64_t w0=q[20][w], w1=q[28][w], w2=q[32][w], w3=q[33][w], w4=q[21][w], w5=q[34][w], w6=q[26][w];
                    for (int b = 0; b < nb; b++) {
                        int m = ((w0>>b)&1) | (((w1>>b)&1)<<1) | (((w2>>b)&1)<<2) | (((w3>>b)&1)<<3) |
                                (((w4>>b)&1)<<4) | (((w5>>b)&1)<<5) | (((w6>>b)&1)<<6);
                        seen0[m] = 1;
                    }
                } else if (ci == 1) {
                    uint64_t w0=q[20][w], w1=q[28][w], w2=q[25][w], w3=q[2][w], w4=q[6][w], w5=q[10][w], w6=q[14][w], w7=q[35][w];
                    cnt_phc_uv11 += (uint32_t)__builtin_popcountll(w0 & w1 & valid);
                    for (int b = 0; b < nb; b++) {
                        int m = ((w0>>b)&1) | (((w1>>b)&1)<<1) | (((w2>>b)&1)<<2) | (((w3>>b)&1)<<3) |
                                (((w4>>b)&1)<<4) | (((w5>>b)&1)<<5) | (((w6>>b)&1)<<6) | (((w7>>b)&1)<<7);
                        seen1[m] = 1;
                    }
                } else if (ci == 2) {
                    uint64_t w0=q[20][w], w1=q[28][w], w2=q[32][w], w3=q[33][w], w4=q[21][w], w5=q[26][w], w6=q[34][w];
                    for (int b = 0; b < nb; b++) {
                        int m = ((w0>>b)&1) | (((w1>>b)&1)<<1) | (((w2>>b)&1)<<2) | (((w3>>b)&1)<<3) |
                                (((w4>>b)&1)<<4) | (((w5>>b)&1)<<5) | (((w6>>b)&1)<<6);
                        seen2[m] = 1;
                    }
                } else if (ci == 3) {
                    uint64_t w0=q[20][w], w1=q[28][w], w2=q[31][w], w3=q[3][w], w4=q[7][w], w5=q[11][w], w6=q[26][w], w7=q[34][w];
                    cnt_phd_uv11 += (uint32_t)__builtin_popcountll(w0 & w1 & valid);
                    for (int b = 0; b < nb; b++) {
                        int m = ((w0>>b)&1) | (((w1>>b)&1)<<1) | (((w2>>b)&1)<<2) | (((w3>>b)&1)<<3) |
                                (((w4>>b)&1)<<4) | (((w5>>b)&1)<<5) | (((w6>>b)&1)<<6) | (((w7>>b)&1)<<7);
                        seen3[m] = 1;
                    }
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
    int n0=0, n1=0, n2=0, n3=0;
    for (int i=0;i<128;i++) { n0 += seen0[i]; n2 += seen2[i]; }
    for (int i=0;i<256;i++) { n1 += seen1[i]; n3 += seen3[i]; }
    printf("c0 (P3a 10617, 7b):   %d / 128 reachable\n", n0);
    printf("c1 (PhC 10907, 8b):   %d / 256 reachable (uv==11 count=%u)\n", n1, cnt_phc_uv11);
    printf("c2 (B11351 11350,7b): %d / 128 reachable\n", n2);
    printf("c3 (PhD 11484, 8b):   %d / 256 reachable (uv==11 count=%u)\n", n3, cnt_phd_uv11);

    int s4_c2 = 0;
    for (int i=0;i<128;i++) if (seen2[i]) s4_c2 |= (1 << (i & 15));
    printf("c2 S4(u,v,q32,q33): ");
    for (int j=0;j<16;j++) if ((s4_c2>>j)&1) printf("%d%d%d%d ", j&1, (j>>1)&1, (j>>2)&1, (j>>3)&1);
    printf("\n");

    uint8_t p2m[128] = {0};
    int phc_p2 = 0, phc_uv11 = 0, phd_uv11 = 0;
    for (int i=0;i<256;i++) if (seen1[i]) {
        if ((i&3)==3) phc_uv11++;
        p2m[(i & 3) | ((i >> 3) << 2)] = 1;
    }
    for (int i=0;i<128;i++) phc_p2 += p2m[i];
    for (int i=0;i<256;i++) if (seen3[i] && (i&3)==3) phd_uv11++;
    printf("PhC uv==11 distinct 6b: %d/64 | PhC_pair2 (7b): %d/128 | PhD uv==11 distinct 6b: %d/64\n",
           phc_uv11, phc_p2, phd_uv11);

    printf("PHC_PAIR2_HEX:");
    for (int i=0;i<128;i+=8) { int b=0; for (int k=0;k<8;k++) if (p2m[i+k]) b |= (1<<k); printf("%02x", b); }
    printf("\nC2_HEX:");
    for (int i=0;i<128;i+=8) { int b=0; for (int k=0;k<8;k++) if (seen2[i+k]) b |= (1<<k); printf("%02x", b); }
    printf("\nPHD_HEX:");
    for (int i=0;i<256;i+=8) { int b=0; for (int k=0;k<8;k++) if (seen3[i+k]) b |= (1<<k); printf("%02x", b); }
    printf("\n");
    free(ops);
    return 0;
}
"""
t0 = time.time()
cf, bf = OUT / "phaser_care.c", OUT / "phaser_care"
cf.write_text(C_SRC)
subprocess.run(["gcc", "-O3", "-march=native", str(cf), "-o", str(bf)], check=True)
r = subprocess.run([str(bf), str(OUT / "ops.bin")], capture_output=True, text=True, check=True)
print(r.stdout, flush=True)
print(f"Wall={time.time()-t0:.2f}s", flush=True)
