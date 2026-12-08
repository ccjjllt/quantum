"""C/OpenMP Kauers-Moosbauer Flip-Graph + Plus-1 Rank Search on 4 Xeon Cores (Kaggle CPU).
Targets (all verified bit-for-bit against exact GF(2) tensors):
  1. gf12_k1 : GF(4096) single mult (42 -> <=41)         [-3,676 T/shot per -1!]
  2. gf4_k2  : GF(16) shared-scalar k=2 (18 -> <=17)     [R_{24}(2)=187, -11 CCX/pair; R_{12}(2)=81!]
  3. gf4_k3  : GF(16) shared-scalar k=3 (27 -> <=26)     [R_{24}(3)<=286!]
  4. gf6_k2  : GF(64) shared-scalar k=2 (30 -> <=29)
  5. gf24_k1 : GF(2^24) single mult (99 -> <=98)         [-430+ T/shot per -1!]
  6. p6_4    : (a0+a1 X)*B(X) over GF(64)[X] n=4 (75 -> <=55) [breaks 42(d+2) on 103k CCX!]
  7. c25     : Symmetric cubic CCZ rank of C25 (25 -> <=24)   [-51 T/shot per -1!]
"""
import json
import os
import subprocess
import time
from pathlib import Path

T0 = time.time()
WORK = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("/tmp/fg_work")
WORK.mkdir(parents=True, exist_ok=True)
TMP = Path("/tmp/fg_omp")
TMP.mkdir(parents=True, exist_ok=True)

INIT_TENSORS_JSON = r"""{"gf12_k1":[[321,321,2933],[272,272,1447],[2016,2016,2420],[81,81,3794],[1697,1697,3283],[1776,1776,1958],[3855,3855,1022],[592,592,3494],[608,608,2315],[3423,3423,3672],[3439,3439,1197],[48,48,1875],[2617,2617,3352],[2282,2282,301],[1636,1636,225],[723,723,3125],[3165,3165,460],[3726,3726,3284],[3879,3879,99],[2162,2162,2384],[156,156,1263],[1877,1877,2355],[4027,4027,3519],[2286,2286,3548],[393,393,1755],[820,820,439],[510,510,762],[701,701,1900],[119,119,845],[714,714,1430],[3943,3943,3],[2300,2300,1275],[3982,3982,3570],[1947,1947,1272],[233,233,2313],[1906,1906,2314],[729,729,1070],[318,318,415],[218,218,2936],[999,999,1457],[515,515,2791],[484,484,3785]],"gf24_k1":[[2592257,2592257,15349407],[7887104,7887104,13228798],[6280961,6280961,2354273],[6175424,6175424,1256693],[14117248,14117248,16251228],[8999744,8999744,14996905],[7976129,7976129,14349835],[11481216,11481216,13899069],[14058561,14058561,975670],[5056383,5056383,1477250],[7917248,7917248,13235603],[3533247,3533247,14647057],[11510400,11510400,9968086],[5306816,5306816,737828],[16735040,16735040,9657330],[14845439,14845439,5368901],[2635520,2635520,13909301],[13284095,13284095,8769904],[8764269,8764269,15458649],[13703862,13703862,13239493],[5546459,5546459,2221468],[7615168,7615168,2256221],[1377280,1377280,9484191],[6371008,6371008,11721410],[15829421,15829421,15231384],[12852918,12852918,11620867],[3512091,3512091,5847963],[15850203,15850203,15208337],[5073142,5073142,13247591],[12366381,12366381,2239478],[826432,826432,4669305],[11929600,11929600,9658149],[12227648,12227648,13918300],[16598683,16598683,9247518],[16474358,16474358,11629779],[403053,403053,3960781],[5541577,5541577,14588946],[6103676,6103676,5581154],[634037,634037,9155952],[5459482,5459482,8824761],[12649796,12649796,15748202],[9587550,9587550,7793619],[508115,508115,13864667],[10233656,10233656,8124698],[10217451,10217451,11040705],[8154295,8154295,9801478],[1066644,1066644,4340826],[7088675,7088675,14136156],[2004626,2004626,10704765],[15550348,15550348,7579875],[15978782,15978782,13696926],[6486565,6486565,14773031],[16580888,16580888,10755007],[10484541,10484541,4550808],[10474701,10474701,8753697],[5665634,5665634,7846151],[13215663,13215663,15870758],[15253530,15253530,11071611],[2471300,2471300,9366735],[13464990,13464990,2497716],[7804119,7804119,14633340],[7587558,7587558,8177641],[315953,315953,10718869],[11140731,11140731,6327080],[8909322,8909322,14119478],[3017841,3017841,12056862],[2895442,2895442,8706945],[2976524,2976524,11675675],[83294,83294,3601306],[8769577,8769577,5482935],[11180294,11180294,381189],[3098927,3098927,5666994],[13360893,13360893,4795631],[14315736,14315736,8005495],[1158693,1158693,3345304],[13754892,13754892,4214490],[14634834,14634834,8235901],[961886,961886,4056487],[1719537,1719537,3828141],[343946,343946,5152997],[2032507,2032507,7653704],[14535595,14535595,4844796],[14566584,14566584,5215217],[233235,233235,425741],[10386308,10386308,12790366],[15334490,15334490,16542958],[7833566,7833566,4146864],[4436015,4436015,9222575],[3651810,3651810,16389091],[7604429,7604429,7776844],[12640945,12640945,15079711],[8526374,8526374,7580837],[4389015,4389015,9811386],[8095300,8095300,2261203],[1645530,1645530,7747017],[6462878,6462878,5551386],[12281077,12281077,5319798],[10158588,10158588,14909555],[2123017,2123017,11709445]],"gf4_k2":[[1,1,9],[14,14,1],[15,15,14],[12,12,3],[8,8,6],[4,4,2],[13,13,10],[6,6,7],[11,11,12],[1,16,144],[14,224,16],[15,240,224],[12,192,48],[8,128,96],[4,64,32],[13,208,160],[6,96,112],[11,176,192]],"gf4_k3":[[1,1,9],[14,14,1],[15,15,14],[12,12,3],[8,8,6],[4,4,2],[13,13,10],[6,6,7],[11,11,12],[1,16,144],[14,224,16],[15,240,224],[12,192,48],[8,128,96],[4,64,32],[13,208,160],[6,96,112],[11,176,192],[1,256,2304],[14,3584,256],[15,3840,3584],[12,3072,768],[8,2048,1536],[4,1024,512],[13,3328,2560],[6,1536,1792],[11,2816,3072]],"gf6_k2":[[25,25,42],[56,56,9],[33,33,35],[23,23,13],[32,32,14],[55,55,3],[29,29,34],[30,30,16],[3,3,50],[19,19,62],[6,6,22],[21,21,40],[28,28,23],[48,48,18],[44,44,5],[25,1600,2688],[56,3584,576],[33,2112,2240],[23,1472,832],[32,2048,896],[55,3520,192],[29,1856,2176],[30,1920,1024],[3,192,3200],[19,1216,3968],[6,384,1408],[21,1344,2560],[28,1792,1472],[48,3072,1152],[44,2816,320]],"p6_4":[[25,25,13108778],[56,56,8915657],[33,33,4197603],[23,23,7603213],[32,32,15731854],[55,55,8652931],[29,29,3935074],[30,30,14944848],[3,3,14156082],[19,19,13632190],[6,6,14683030],[21,21,3148072],[28,28,10226711],[48,48,1836370],[44,44,8390981],[1625,6657625,13314688],[3640,14913080,9052736],[2145,8788065,4262080],[1495,6125015,7721792],[2080,8521760,15975296],[3575,14646775,8786112],[1885,7722845,3995776],[1950,7989150,15176704],[195,798915,14380160],[1235,5059795,13848448],[390,1597830,14910848],[1365,5592405,3197440],[1820,7456540,10384832],[3120,12782640,1864832],[2860,11717420,8520000],[2841,11365145,13268288],[1848,10282808,8943936],[3105,3247137,4328448],[727,8934103,7842240],[1056,1082400,15970752],[1783,10016503,8656896],[2973,7306141,4056128],[3038,2980830,15143424],[67,4325443,14349888],[595,4866643,13809600],[2246,10557638,14889664],[2709,15424149,3245312],[924,5141404,10279552],[1584,1623600,1892928],[1452,5682604,8403136],[3417,2162009,13195712],[2360,3631416,9064896],[1121,1545313,4392960],[1815,15542039,7765632],[3104,15895584,15761088],[2871,2075447,8781888],[3293,8301789,4003712],[3166,11836510,14978112],[131,13250691,14261184],[1683,11761299,13761216],[2374,7436614,14728384],[4053,12718037,3229184],[1180,10204316,10396480],[2608,9161264,1872768],[3756,1081004,8532160],[1600,6553600,704724544],[3584,14680064,151256448],[2112,8650752,587383744],[1472,6029312,218250112],[2048,8388608,235055360],[3520,14417920,50369152],[1856,7602176,570602048],[1920,7864320,268646592],[192,786432,838961792],[1216,4980736,1040433280],[384,1572864,369237440],[1344,5505024,671210816],[1792,7340032,386034752],[3072,12582912,302242752],[2816,11534336,83998592]],"c25":[[1,65536,262144],[3,65562,524288],[7,65556,1048576],[11,65540,3145728],[25,65538,2883584],[33,100056,5242880],[107,99354,9961472],[179,99778,20971520],[289,99840,36175872],[681,99986,60817408],[1025,164874,115343360],[3859,185674,203948032],[5123,191754,322437120],[10065,171802,803209216],[24147,167704,907018240],[1057,131794,664797184],[3963,151882,340525056],[5303,157916,1052770304],[9851,137502,275775488],[23779,133512,492568576],[32768,196706,558104576],[35200,217456,409731072],[37790,223714,770179072],[41612,203388,1067450368],[55442,199138,727711744]]}"""
INIT = json.loads(INIT_TENSORS_JSON)

C_SRC = r"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <omp.h>

#define MAXR 128

typedef struct { uint64_t u, v, w; } Row;

static inline uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    return *s = x;
}

// Reduce bilinear tensor in-place; returns new R
static int reduce_bilin(Row *a, int R) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < R; i++) {
            if (a[i].u == 0 || a[i].v == 0 || a[i].w == 0) {
                a[i] = a[--R]; i--; changed = 1;
            }
        }
        for (int i = 0; i < R && !changed; i++) {
            for (int j = i + 1; j < R; j++) {
                if (a[i].u == a[j].u && a[i].v == a[j].v) {
                    a[i].w ^= a[j].w; a[j] = a[--R]; changed = 1; break;
                }
                if (a[i].u == a[j].u && a[i].w == a[j].w) {
                    a[i].v ^= a[j].v; a[j] = a[--R]; changed = 1; break;
                }
                if (a[i].v == a[j].v && a[i].w == a[j].w) {
                    a[i].u ^= a[j].u; a[j] = a[--R]; changed = 1; break;
                }
            }
        }
    }
    return R;
}

// Perform one random Kauers-Moosbauer flip on bilinear tensor; returns 1 if flip found
static int do_flip_bilin(Row *a, int R, uint64_t *rng) {
    // Collect flip pairs (i, j, mode: 0=u, 1=v, 2=w)
    int pi[2048], pj[2048], pm[2048];
    int nf = 0;
    for (int i = 0; i < R; i++) {
        for (int j = i + 1; j < R; j++) {
            if (a[i].u == a[j].u && nf < 2048) { pi[nf] = i; pj[nf] = j; pm[nf++] = 0; }
            if (a[i].v == a[j].v && nf < 2048) { pi[nf] = i; pj[nf] = j; pm[nf++] = 1; }
            if (a[i].w == a[j].w && nf < 2048) { pi[nf] = i; pj[nf] = j; pm[nf++] = 2; }
        }
    }
    if (nf == 0) return 0;
    uint64_t r = xorshift64(rng);
    int idx = (int)(r % (uint64_t)nf);
    int i = pi[idx], j = pj[idx], m = pm[idx];
    int dir = (int)((r >> 32) & 1);
    if (dir) { int t = i; i = j; j = t; }
    if (m == 0) {
        // u_i == u_j: (v_i+v_j, w_i) + (v_j, w_i+w_j)
        a[i].v ^= a[j].v;
        a[j].w ^= a[i].w;
    } else if (m == 1) {
        a[i].u ^= a[j].u;
        a[j].w ^= a[i].w;
    } else {
        a[i].u ^= a[j].u;
        a[j].v ^= a[i].v;
    }
    return 1;
}

// Perform one Plus-1 split on random pair (i, j)
static int do_plus1_bilin(Row *a, int R, uint64_t *rng) {
    if (R < 2 || R >= MAXR - 1) return R;
    int i = (int)(xorshift64(rng) % (uint64_t)R);
    int j = (int)(xorshift64(rng) % (uint64_t)(R - 1));
    if (j >= i) j++;
    int perm = (int)(xorshift64(rng) % 6);
    Row ri = a[i], rj = a[j];
    Row r0, r1, r2;
    // Standard identity: (u_i,v_i,w_i)+(u_j,v_j,w_j) = (u_i,v_i,w_i^w_j) + (u_i^u_j,v_i,w_j) + (u_j,v_i^v_j,w_j)
    // Permute roles of (u,v,w) by perm!
    if (perm == 0) {
        r0 = (Row){ri.u, ri.v, ri.w ^ rj.w};
        r1 = (Row){ri.u ^ rj.u, ri.v, rj.w};
        r2 = (Row){rj.u, ri.v ^ rj.v, rj.w};
    } else if (perm == 1) {
        r0 = (Row){ri.u, ri.v ^ rj.v, ri.w};
        r1 = (Row){ri.u ^ rj.u, rj.v, ri.w};
        r2 = (Row){rj.u, rj.v, ri.w ^ rj.w};
    } else if (perm == 2) {
        r0 = (Row){ri.u ^ rj.u, ri.v, ri.w};
        r1 = (Row){rj.u, ri.v ^ rj.v, ri.w};
        r2 = (Row){rj.u, rj.v, ri.w ^ rj.w};
    } else if (perm == 3) {
        r0 = (Row){ri.u, ri.v, ri.w ^ rj.w};
        r1 = (Row){ri.u, ri.v ^ rj.v, rj.w};
        r2 = (Row){ri.u ^ rj.u, rj.v, rj.w};
    } else if (perm == 4) {
        r0 = (Row){ri.u ^ rj.u, ri.v, ri.w};
        r1 = (Row){rj.u, ri.v, ri.w ^ rj.w};
        r2 = (Row){rj.u, ri.v ^ rj.v, rj.w};
    } else {
        r0 = (Row){ri.u, ri.v ^ rj.v, ri.w};
        r1 = (Row){ri.u, rj.v, ri.w ^ rj.w};
        r2 = (Row){ri.u ^ rj.u, rj.v, rj.w};
    }
    a[i] = r0; a[j] = r1; a[R++] = r2;
    return R;
}

// ---------------- SYMMETRIC 3-PLANE CCZ FLIP-GRAPH (for C25!) ----------------
static inline void fill7(Row r, uint64_t out[7]) {
    out[0] = r.u; out[1] = r.v; out[2] = r.w;
    out[3] = r.u ^ r.v; out[4] = r.u ^ r.w; out[5] = r.v ^ r.w;
    out[6] = r.u ^ r.v ^ r.w;
}

static inline int is_deg_plane(Row r) {
    if (!r.u || !r.v || !r.w) return 1;
    if (r.u == r.v || r.u == r.w || r.v == r.w || (r.u ^ r.v) == r.w) return 1;
    return 0;
}

// Re-orient 3-plane r so that x (known in span(r)) is r.u; returns (x, y, z)
static Row orient1(Row r, uint64_t x) {
    uint64_t b[3] = {r.u, r.v, r.w};
    if (x == b[0]) return (Row){b[0], b[1], b[2]};
    if (x == b[1]) return (Row){b[1], b[0], b[2]};
    if (x == b[2]) return (Row){b[2], b[0], b[1]};
    if (x == (b[0] ^ b[1])) return (Row){x, b[1], b[2]};
    if (x == (b[0] ^ b[2])) return (Row){x, b[1], b[2]};
    if (x == (b[1] ^ b[2])) return (Row){x, b[0], b[2]};
    return (Row){x, b[0], b[1]};
}

// Re-orient 3-plane r so that x, y (indep in span(r)) are r.u, r.v; returns (x, y, z)
static Row orient2(Row r, uint64_t x, uint64_t y) {
    uint64_t b[3] = {r.u, r.v, r.w};
    uint64_t xy = x ^ y;
    for (int k = 0; k < 3; k++) {
        if (b[k] != x && b[k] != y && b[k] != xy) return (Row){x, y, b[k]};
    }
    return (Row){x, y, 0};
}

static int reduce_sym(Row *a, int R) {
    int changed = 1;
    while (changed) {
        changed = 0;
        for (int i = 0; i < R; i++) {
            if (is_deg_plane(a[i])) { a[i] = a[--R]; i--; changed = 1; }
        }
        uint64_t s[MAXR][7];
        for (int i = 0; i < R; i++) fill7(a[i], s[i]);
        for (int i = 0; i < R && !changed; i++) {
            for (int j = i + 1; j < R; j++) {
                uint64_t common[7]; int nc = 0;
                for (int p = 0; p < 7; p++) {
                    for (int q = 0; q < 7; q++) {
                        if (s[i][p] == s[j][q]) { common[nc++] = s[i][p]; break; }
                    }
                }
                if (nc == 7) {
                    // Identical 3-planes cancel completely!
                    a[j] = a[--R]; a[i] = a[--R]; changed = 1; break;
                } else if (nc == 3) {
                    // Shared 2-plane! Merge into 1!
                    uint64_t x = common[0], y = common[1];
                    Row oi = orient2(a[i], x, y);
                    Row oj = orient2(a[j], x, y);
                    a[i] = (Row){x, y, oi.w ^ oj.w};
                    a[j] = a[--R];
                    changed = 1; break;
                }
            }
        }
    }
    return R;
}

static int do_flip_sym(Row *a, int R, uint64_t *rng) {
    uint64_t s[MAXR][7];
    for (int i = 0; i < R; i++) fill7(a[i], s[i]);
    int pi[2048], pj[2048]; uint64_t px[2048];
    int nf = 0;
    for (int i = 0; i < R; i++) {
        for (int j = i + 1; j < R; j++) {
            for (int p = 0; p < 7; p++) {
                for (int q = 0; q < 7; q++) {
                    if (s[i][p] == s[j][q] && nf < 2048) {
                        pi[nf] = i; pj[nf] = j; px[nf++] = s[i][p];
                    }
                }
            }
        }
    }
    if (nf == 0) return 0;
    uint64_t r = xorshift64(rng);
    int idx = (int)(r % (uint64_t)nf);
    int i = pi[idx], j = pj[idx];
    uint64_t x = px[idx];
    Row oi = orient1(a[i], x);
    Row oj = orient1(a[j], x);
    // Random GL(2,2) twist on (v,w) of oi and oj before flipping!
    int t1 = (int)((r >> 16) % 6), t2 = (int)((r >> 24) % 6);
    uint64_t bi[2] = {oi.v, oi.w}, bj[2] = {oj.v, oj.w};
    if (t1 == 1) { uint64_t t = bi[0]; bi[0] = bi[1]; bi[1] = t; }
    else if (t1 == 2) bi[0] ^= bi[1];
    else if (t1 == 3) bi[1] ^= bi[0];
    else if (t1 == 4) { bi[0] ^= bi[1]; bi[1] ^= bi[0]; }
    else if (t1 == 5) { bi[1] ^= bi[0]; bi[0] ^= bi[1]; }
    if (t2 == 1) { uint64_t t = bj[0]; bj[0] = bj[1]; bj[1] = t; }
    else if (t2 == 2) bj[0] ^= bj[1];
    else if (t2 == 3) bj[1] ^= bj[0];
    else if (t2 == 4) { bj[0] ^= bj[1]; bj[1] ^= bj[0]; }
    else if (t2 == 5) { bj[1] ^= bj[0]; bj[0] ^= bj[1]; }
    // Flip: x^(bi0+bj0)^bi1 + x^bj0^(bi1+bj1)
    a[i] = (Row){x, bi[0] ^ bj[0], bi[1]};
    a[j] = (Row){x, bj[0], bi[1] ^ bj[1]};
    return 1;
}

static Row rand_basis3(Row r, uint64_t *rng) {
    uint64_t s[7]; fill7(r, s);
    uint64_t a = s[xorshift64(rng) % 7];
    uint64_t b;
    do { b = s[xorshift64(rng) % 7]; } while (b == a);
    uint64_t ab = a ^ b, c;
    do { c = s[xorshift64(rng) % 7]; } while (c == a || c == b || c == ab);
    return (Row){a, b, c};
}

static int do_plus1_sym(Row *a, int R, uint64_t *rng) {
    if (R < 2 || R >= MAXR - 1) return R;
    int i = (int)(xorshift64(rng) % (uint64_t)R);
    int j = (int)(xorshift64(rng) % (uint64_t)(R - 1));
    if (j >= i) j++;
    Row ri = rand_basis3(a[i], rng);
    Row rj = rand_basis3(a[j], rng);
    a[i] = (Row){ri.u, ri.v, ri.w ^ rj.w};
    a[j] = (Row){ri.u ^ rj.u, ri.v, rj.w};
    a[R++] = (Row){rj.u, ri.v ^ rj.v, rj.w};
    return R;
}

static void save_best(const char *path, Row *a, int R) {
    FILE *f = fopen(path, "w");
    if (!f) return;
    fprintf(f, "[");
    for (int i = 0; i < R; i++) {
        fprintf(f, "[%llu,%llu,%llu]%s", (unsigned long long)a[i].u,
                (unsigned long long)a[i].v, (unsigned long long)a[i].w,
                (i + 1 < R) ? "," : "");
    }
    fprintf(f, "]\n");
    fclose(f);
}

int main(int argc, char **argv) {
    // Args: mode (0=bilin, 1=sym) in_file out_file seconds seed max_plus
    int mode = atoi(argv[1]);
    const char *in_file = argv[2];
    const char *out_file = argv[3];
    double secs = atof(argv[4]);
    uint64_t seed = strtoull(argv[5], NULL, 10);
    int max_plus = atoi(argv[6]);

    Row init[MAXR]; int R0 = 0;
    FILE *f = fopen(in_file, "r");
    unsigned long long u, v, w;
    while (fscanf(f, "%llu %llu %llu", &u, &v, &w) == 3) {
        init[R0++] = (Row){u, v, w};
    }
    fclose(f);

    Row best[MAXR]; int bestR = R0;
    memcpy(best, init, sizeof(Row) * R0);
    bestR = mode ? reduce_sym(best, bestR) : reduce_bilin(best, bestR);
    save_best(out_file, best, bestR);

    double t_start = omp_get_wtime();
    long long total_flips = 0, total_plus = 0, total_restarts = 0;

    Row cur[MAXR]; int curR = bestR;
    memcpy(cur, best, sizeof(Row) * bestR);
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;

    int path_len = (bestR <= 30) ? 1500 : ((bestR <= 60) ? 3000 : 5000);
    int step_in_path = 0;
    int stuck_flips = 0;

    while (omp_get_wtime() - t_start < secs) {
        int ok = mode ? do_flip_sym(cur, curR, &rng) : do_flip_bilin(cur, curR, &rng);
        if (ok) {
            total_flips++;
            stuck_flips = 0;
            int nr = mode ? reduce_sym(cur, curR) : reduce_bilin(cur, curR);
            curR = nr;
            if (curR < bestR) {
                bestR = curR;
                memcpy(best, cur, sizeof(Row) * bestR);
                save_best(out_file, best, bestR);
                printf("[IMPROVED %s] R: %d -> %d at %.1fs (flips=%lld, plus=%lld)\n",
                       out_file, R0, bestR, omp_get_wtime() - t_start, total_flips, total_plus);
                fflush(stdout);
                step_in_path = 0;
            }
        } else {
            stuck_flips++;
        }
        step_in_path++;
        // Trigger plus-1 if stuck or periodically when curR <= bestR + max_plus - 1
        if (stuck_flips >= 3 || (step_in_path % 250 == 0 && curR < bestR + max_plus)) {
            curR = mode ? do_plus1_sym(cur, curR, &rng) : do_plus1_bilin(cur, curR, &rng);
            curR = mode ? reduce_sym(cur, curR) : reduce_bilin(cur, curR);
            total_plus++;
            stuck_flips = 0;
        }
        if (step_in_path >= path_len) {
            // Restart from best with 1 or 2 plus-1s!
            curR = bestR;
            memcpy(cur, best, sizeof(Row) * bestR);
            int np = 1 + (int)(xorshift64(&rng) % (uint64_t)max_plus);
            for (int p = 0; p < np; p++) {
                curR = mode ? do_plus1_sym(cur, curR, &rng) : do_plus1_bilin(cur, curR, &rng);
                total_plus++;
            }
            curR = mode ? reduce_sym(cur, curR) : reduce_bilin(cur, curR);
            step_in_path = 0;
            total_restarts++;
        }
    }
    printf("[DONE %s] R0=%d -> bestR=%d | flips=%lld plus=%lld restarts=%lld (%.1fs)\n",
           out_file, R0, bestR, total_flips, total_plus, total_restarts, omp_get_wtime() - t_start);
    return 0;
}
"""

c_path = TMP / "fg_search.c"
c_bin = TMP / "fg_search"
c_path.write_text(C_SRC)
subprocess.run(["gcc", "-O3", "-march=native", "-fopenmp", str(c_path), "-o", str(c_bin)], check=True)
print(f"[{time.time()-T0:.1f}s] Compiled fg_search", flush=True)

# Write input tensor files
for name, rows in INIT.items():
    (TMP / f"{name}.txt").write_text("\n".join(f"{u} {v} {w}" for u, v, w in rows) + "\n")

# Run TWO waves of 4 parallel processes (each 4 cores saturated!):
# Wave A (12 min = 720s):
#   core0: gf12_k1 (42->41)
#   core1: gf4_k2 (18->17)
#   core2: gf24_k1 (99->98)
#   core3: p6_4 (75->55)
# Wave B (10 min = 600s):
#   core0: gf12_k1 (seed 2, max_plus=2)
#   core1: gf4_k3 (27->26)
#   core2: gf6_k2 (30->29)
#   core3: c25 (25->24, symmetric CCZ!)
IS_SMOKE = os.environ.get("SMOKE", "0") == "1"
tA = 2 if IS_SMOKE else 720
tB = 2 if IS_SMOKE else 600

def run_wave(jobs, label):
    print(f"[{time.time()-T0:.1f}s] Starting {label}: {[j[0] for j in jobs]}", flush=True)
    procs = []
    for name, mode, secs, seed, mp, out_tag in jobs:
        out_f = TMP / f"best_{out_tag}.json"
        cmd = [str(c_bin), str(mode), str(TMP / f"{name}.txt"), str(out_f), str(secs), str(seed), str(mp)]
        procs.append((name, out_tag, out_f, subprocess.Popen(cmd)))
    for name, out_tag, out_f, p in procs:
        p.wait()
        assert p.returncode == 0, f"{out_tag} failed rc={p.returncode}"

run_wave([
    ("gf12_k1", 0, tA, 1001, 2, "gf12_k1_a"),
    ("gf4_k2",  0, tA, 2002, 2, "gf4_k2"),
    ("gf24_k1", 0, tA, 3003, 2, "gf24_k1"),
    ("p6_4",    0, tA, 4004, 2, "p6_4"),
], "Wave A")

run_wave([
    ("gf12_k1", 0, tB, 5005, 3, "gf12_k1_b"),
    ("gf4_k3",  0, tB, 6006, 2, "gf4_k3"),
    ("gf6_k2",  0, tB, 7007, 2, "gf6_k2"),
    ("c25",     1, tB, 8008, 2, "c25"),
], "Wave B")

# Exact bit-for-bit verification of EVERY output!
def verify_bilin(rows0, rows1):
    du = max(r[0].bit_length() for r in rows0)
    dv = max(r[1].bit_length() for r in rows0)
    for i in range(du):
        for j in range(dv):
            e0 = 0
            for u, v, w in rows0:
                if ((u >> i) & 1) and ((v >> j) & 1): e0 ^= w
            e1 = 0
            for u, v, w in rows1:
                if ((u >> i) & 1) and ((v >> j) & 1): e1 ^= w
            if e0 != e1:
                return False
    return True

def verify_sym3(rows0, rows1, dim=30):
    # Check all C(30, 3) = 4,060 cubic exterior coefficients!
    def cubic_vec(rows):
        out = {}
        for a, b, c in rows:
            # det of 3x3 binary submatrix on bits (i,j,k)
            for i in range(dim):
                ai, bi, ci = (a >> i) & 1, (b >> i) & 1, (c >> i) & 1
                if not (ai | bi | ci): continue
                for j in range(i + 1, dim):
                    aj, bj, cj = (a >> j) & 1, (b >> j) & 1, (c >> j) & 1
                    m0 = ai & bj ^ aj & bi
                    m1 = ai & cj ^ aj & ci
                    m2 = bi & cj ^ bj & ci
                    if not (m0 | m1 | m2): continue
                    for k in range(j + 1, dim):
                        ak, bk, ck = (a >> k) & 1, (b >> k) & 1, (c >> k) & 1
                        det = (m0 & ck) ^ (m1 & bk) ^ (m2 & ak)
                        if det:
                            key = (i, j, k)
                            out[key] = out.get(key, 0) ^ 1
        return {k for k, v in out.items() if v}
    return cubic_vec(rows0) == cubic_vec(rows1)

results = {}
for out_tag, base_name, is_sym in [
    ("gf12_k1_a", "gf12_k1", False),
    ("gf12_k1_b", "gf12_k1", False),
    ("gf4_k2",    "gf4_k2",  False),
    ("gf4_k3",    "gf4_k3",  False),
    ("gf6_k2",    "gf6_k2",  False),
    ("gf24_k1",   "gf24_k1", False),
    ("p6_4",      "p6_4",    False),
    ("c25",       "c25",     True),
]:
    rows0 = INIT[base_name]
    rows1 = json.loads((TMP / f"best_{out_tag}.json").read_text())
    ok = verify_sym3(rows0, rows1) if is_sym else verify_bilin(rows0, rows1)
    assert ok, f"VERIFICATION FAILED on {out_tag}!"
    results[out_tag] = {
        "base": base_name,
        "R0": len(rows0),
        "R_best": len(rows1),
        "improved": len(rows1) < len(rows0),
        "verified": ok,
        "rows": rows1 if len(rows1) < len(rows0) else None,
    }
    print(f"VERIFIED {out_tag:10s}: {len(rows0):3d} -> {len(rows1):3d} (improved={len(rows1)<len(rows0)})", flush=True)

(WORK / "flipgraph_results.json").write_text(json.dumps(results, indent=2))
print(f"[{time.time()-T0:.1f}s] All verified and saved!", flush=True)
