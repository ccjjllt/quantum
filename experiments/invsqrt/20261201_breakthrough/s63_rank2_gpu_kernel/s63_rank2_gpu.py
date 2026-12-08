#!/usr/bin/env python3
"""
s63_rank2_gpu.py — Blazing-fast CUDA C++ T4 GPU solver for [9133..9665]:
  Phase 1: Minimize Stage-1 Q1 = (L1 & L2) ^ L3 survivors in S0=[64..255] (Q1=1 on all S1=[1..63])
  Phase 2: Exact GF(2) uint64_t quotient search for Stage-2 rank-2 quadratic
           Q2 = (L4 & L5) ^ (L6 & L7) ^ L8 == [x <= 63] on S1 U S0_surv!
  Eliminates 9551: CCX q31 q15 q19 if b473 -> -0.50 T/shot (-18.00 cost)!
"""
import ctypes, json, subprocess, time
import numpy as np
from pathlib import Path

T0 = time.time()
def log(msg): print(f"[{time.time()-T0:6.1f}s] {msg}", flush=True)

DATA = {"active_w": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 21, 22, 23, 24, 25, 26, 27, 29, 30, 31, 34, 35], "rows": [2079916013, 1213006563, 12323791, 1811480575, 1137701469, 71044055, 86575391, 1119160807, 729830741, 61002039, 1012186979, 221616757, 2026242473, 558345455, 1418159433, 1807286271, 907785861, 377468895, 1003214825, 1133507165, 2092624133, 740205205, 1433995675, 75238359, 1636342169, 894149973, 1089348423, 90769695, 1783909847, 1071114611, 1270011111, 1182075367, 181895891, 2074229413, 1650797785, 734025045, 637710443, 1308965567, 199749957, 65196343, 2041894919, 2081882981, 1955680555, 1007992675, 899042365, 1238496781, 1081326405, 225811061, 147886665, 294822277, 2019870465, 2022048169, 1694519423, 950252175, 679814907, 898084077, 1302414245, 1543760483, 1357226107, 1422353737, 476133427, 214112421, 10814997, 2075721727, 2060979161, 1712926409, 714762227, 639350405, 1536956855, 1193119951, 452860691, 109033439, 2078828169, 1783178877, 1649080097, 793499627, 913098835, 1538115545, 1313789445, 1469051483, 191372403, 445141977, 386504747, 2084235525, 1759200777, 1906093787, 972890917, 954114707, 817769685, 1572848029, 1293443235, 1165560219, 1356512323, 150698075, 471547297, 16518103, 2100159171, 2106507819, 1638902235, 1904777625, 761827639, 701075583, 837457731, 558605655, 1298905739, 1233966773, 1429076395, 1080959815, 1414484829, 208636365, 201901679, 23660831, 294277563, 2079498275, 2140402743, 2060733909, 1656073443, 2002063679, 1006009037, 727181685, 777018647, 586208669, 588337899, 1538446567, 1257397117, 1255401107, 1135900179, 1114966503, 1175822841, 200687155, 194502275, 509051603, 53488403, 391239467, 34703119, 2141338277, 1803809253, 1791208631, 1663331087, 1717906649, 1988489735, 1063697035, 707233365, 801133909, 977282943, 581041349, 859952407, 646099051, 1327730355, 1319333855, 1594119143, 1250245311, 1193616473, 1449529513, 1120403367, 266858821, 450946425, 255974459, 235001213, 123916599, 375639901, 386125801, 373609167, 2100615175, 2088099719, 1767303497, 2081879359, 2014774117, 1903170481, 1894786587, 1695627933, 1888571691, 1035102657, 942900311, 1024696549, 676642661, 632610765, 838140439, 553002561, 831933501, 882340873, 1232575905, 1282459897, 1297217037, 1305552087, 1221743955, 1173522297, 1358150467, 1158934703, 1171531699, 1419075659, 167090805, 217503271, 150344543, 219632151, 214995529, 91280371, 99686157, 271670165, 353542533, 273869017, 13840781, 2103671707, 1826932481, 2015695801, 1774543297, 1812377875, 2089157033, 1709659013, 1684514463, 1702951667, 1635799167, 1623303999, 694353711, 757225547, 1008972431, 740494843, 1023699591, 1011140659, 746923771, 635799259, 543614929, 820398551, 621260015, 822087953, 616592957, 1306647663, 1235305381, 1558359001, 1491211533, 1292074813, 1476651619, 1480873599, 1172620175, 1101345167, 1076207741, 1155928149, 1095139607, 1078457023, 1078420811, 488691895, 228609285, 144818735, 409024563, 218279697, 495068867, 469999435, 147003557, 363107021, 94637509, 283478407, 69535253, 25592681, 21365123, 71794785], "base_q1_surv": [64, 67, 74, 77, 78, 81, 83, 88, 92, 95, 98, 101, 104, 106, 110, 112, 115, 120, 121, 122, 126, 131, 132, 133, 134, 137, 138, 140, 142, 144, 146, 148, 149, 151, 152, 156, 157, 161, 163, 164, 168, 170, 178, 180, 181, 186, 190, 197, 198, 199, 204, 205, 213, 220, 221, 226, 230, 237, 241, 249, 254]}
ACTIVE_W = DATA["active_w"]
ROWS = DATA["rows"]
BASE_SURV = DATA["base_q1_surv"]

CUDA_SRC = r"""
#include <stdint.h>
#include <stdio.h>
#include <cuda_runtime.h>

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

__device__ __forceinline__ void eval_coef_255(uint32_t coef, const uint64_t cols[31][4], uint64_t out[4]) {
    out[0] = out[1] = out[2] = out[3] = 0ULL;
    uint32_t c = coef;
    while (c) {
        int b = __ffs(c) - 1;
        out[0] ^= cols[b][0];
        out[1] ^= cols[b][1];
        out[2] ^= cols[b][2];
        out[3] ^= cols[b][3];
        c &= c - 1;
    }
}

__device__ __forceinline__ int pop_s1(const uint64_t v[4]) {
    return __popcll(v[0] & ((1ULL << 63) - 1ULL));
}
__device__ __forceinline__ int pop_s0(const uint64_t v[4]) {
    return __popcll(v[0] >> 63) + __popcll(v[1]) + __popcll(v[2]) + __popcll(v[3]);
}

__device__ int solve_rref_31(const uint32_t *eq_r, const uint8_t *eq_b, int ne, uint32_t &sol, uint32_t basis[31], int &nbasis) {
    uint32_t piv_r[31];
    uint8_t piv_b[31];
    bool has_p[31];
    for (int i = 0; i < 31; ++i) { has_p[i] = false; piv_r[i] = 0; piv_b[i] = 0; }
    for (int e = 0; e < ne; ++e) {
        uint32_t r = eq_r[e];
        uint8_t b = eq_b[e];
        while (r) {
            int k = 31 - __clz(r);
            if (has_p[k]) {
                r ^= piv_r[k];
                b ^= piv_b[k];
            } else {
                has_p[k] = true;
                piv_r[k] = r;
                piv_b[k] = b;
                break;
            }
        }
        if (r == 0 && b != 0) return -1;
    }
    for (int k = 0; k < 31; ++k) {
        if (!has_p[k]) continue;
        uint32_t r = piv_r[k];
        uint8_t b = piv_b[k];
        for (int k2 = k - 1; k2 >= 0; --k2) {
            if (has_p[k2] && ((r >> k2) & 1U)) {
                r ^= piv_r[k2];
                b ^= piv_b[k2];
            }
        }
        piv_r[k] = r;
        piv_b[k] = b;
    }
    sol = 0;
    nbasis = 0;
    int rk = 0;
    for (int k = 0; k < 31; ++k) {
        if (has_p[k]) {
            rk++;
            if (piv_b[k]) sol |= (1U << k);
        }
    }
    for (int fc = 0; fc < 31; ++fc) {
        if (has_p[fc]) continue;
        uint32_t vec = (1U << fc);
        for (int k = 0; k < 31; ++k) {
            if (has_p[k] && ((piv_r[k] >> fc) & 1U)) vec |= (1U << k);
        }
        basis[nbasis++] = vec;
    }
    return rk;
}

__constant__ uint32_t c_rows[255];
__constant__ uint64_t c_cols[31][4];

__global__ void phase1_q1_kernel(uint64_t seed, int n_inner, int *out_cnt, uint32_t *out_rec, int max_rec, int thresh) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t rng = seed ^ ((uint64_t)(tid + 1) * 0x9E3779B97F4A7C15ULL);
    xorshift64(rng); xorshift64(rng);

    uint32_t c3 = (uint32_t)(xorshift64(rng) & 0x7FFFFFFFULL);
    uint64_t v3[4];
    eval_coef_255(c3, c_cols, v3);
    int w_num = 14 + (int)(xorshift64(rng) % 25);
    int cur_cost = 10 * pop_s0(v3) + w_num * (63 - pop_s1(v3));
    for (int pass = 0; pass < 12; ++pass) {
        bool imp = false;
        for (int i = 0; i < 31; ++i) {
            uint64_t nv[4] = {v3[0]^c_cols[i][0], v3[1]^c_cols[i][1], v3[2]^c_cols[i][2], v3[3]^c_cols[i][3]};
            int nc = 10 * pop_s0(nv) + w_num * (63 - pop_s1(nv));
            if (nc < cur_cost) {
                v3[0]=nv[0]; v3[1]=nv[1]; v3[2]=nv[2]; v3[3]=nv[3];
                c3 ^= (1U << i); cur_cost = nc; imp = true;
            }
        }
        if (!imp) break;
    }
    uint64_t s1_v3 = v3[0] & ((1ULL << 63) - 1ULL);
    int z1_idx[63], o1_idx[63];
    int nz1 = 0, no1 = 0;
    for (int i = 0; i < 63; ++i) {
        if ((s1_v3 >> i) & 1ULL) o1_idx[no1++] = i;
        else z1_idx[nz1++] = i;
    }
    if (nz1 == 0 || nz1 > 25) return;

    int best_surv = 999;
    uint32_t best_c1 = 0, best_c2 = 0;

    uint32_t eq_r[31], basis[31];
    uint8_t eq_b[31];
    for (int it = 0; it < n_inner; ++it) {
        int ne1 = 0;
        for (int i = 0; i < nz1; ++i) { eq_r[ne1] = c_rows[z1_idx[i]]; eq_b[ne1++] = 1; }
        int need0 = 30 - nz1;
        if (need0 > no1) need0 = no1;
        for (int i = 0; i < need0; ++i) {
            int j = i + (int)(xorshift64(rng) % (no1 - i));
            int tmp = o1_idx[i]; o1_idx[i] = o1_idx[j]; o1_idx[j] = tmp;
            eq_r[ne1] = c_rows[o1_idx[i]]; eq_b[ne1++] = 0;
        }
        uint32_t sol1 = 0; int nb1 = 0;
        if (solve_rref_31(eq_r, eq_b, ne1, sol1, basis, nb1) < 0) continue;
        uint32_t c1 = sol1;
        uint64_t rb = xorshift64(rng);
        for (int i = 0; i < nb1; ++i) if ((rb >> i) & 1ULL) c1 ^= basis[i];
        uint64_t v1[4];
        eval_coef_255(c1, c_cols, v1);

        int ne2 = 0;
        for (int i = 0; i < nz1; ++i) { eq_r[ne2] = c_rows[z1_idx[i]]; eq_b[ne2++] = 1; }
        bool too_many = false;
        for (int i = 0; i < no1; ++i) {
            if ((v1[0] >> o1_idx[i]) & 1ULL) {
                if (ne2 >= 30) { too_many = true; break; }
                eq_r[ne2] = c_rows[o1_idx[i]]; eq_b[ne2++] = 0;
            }
        }
        if (too_many) continue;
        uint32_t sol2 = 0; int nb2 = 0;
        if (solve_rref_31(eq_r, eq_b, ne2, sol2, basis, nb2) < 0) continue;

        uint64_t bmask[20][4];
        int nb_use = nb2 > 20 ? 20 : nb2;
        for (int k = 0; k < nb_use; ++k) {
            uint64_t bv[4];
            eval_coef_255(basis[k], c_cols, bv);
            for (int w = 0; w < 4; ++w) bmask[k][w] = v1[w] & bv[w];
        }
        uint32_t c2 = sol2;
        uint64_t v2[4];
        eval_coef_255(c2, c_cols, v2);
        uint64_t q1[4];
        for (int w = 0; w < 4; ++w) q1[w] = v3[w] ^ (v1[w] & v2[w]);
        int surv = pop_s0(q1);
        for (int pass = 0; pass < 6; ++pass) {
            bool imp = false;
            for (int k = 0; k < nb_use; ++k) {
                uint64_t nq[4] = {q1[0]^bmask[k][0], q1[1]^bmask[k][1], q1[2]^bmask[k][2], q1[3]^bmask[k][3]};
                int ns = pop_s0(nq);
                if (ns < surv) {
                    q1[0]=nq[0]; q1[1]=nq[1]; q1[2]=nq[2]; q1[3]=nq[3];
                    c2 ^= basis[k]; surv = ns; imp = true;
                }
            }
            if (!imp) break;
        }
        if (surv < best_surv) {
            best_surv = surv; best_c1 = c1; best_c2 = c2;
        }
    }
    if (best_surv <= thresh) {
        int slot = atomicAdd(out_cnt, 1);
        if (slot < max_rec) {
            out_rec[4*slot + 0] = (uint32_t)best_surv;
            out_rec[4*slot + 1] = best_c1;
            out_rec[4*slot + 2] = best_c2;
            out_rec[4*slot + 3] = c3;
        }
    }
}

__global__ void phase2_rank2_kernel(
    int M, int n_l6, int n_l4_per_l6,
    const uint64_t *d_h6,
    const uint64_t *d_target,
    const uint64_t *d_col_lo,
    const uint64_t *d_col_hi,
    uint64_t seed,
    int *hit_flag,
    uint32_t *hit_info
) {
    int l6_idx = blockIdx.y;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_l4_per_l6) return;
    if (*hit_flag) return;

    __shared__ uint64_t sh_h6[128];
    __shared__ uint64_t sh_clo[31];
    __shared__ uint64_t sh_chi[31];
    if (threadIdx.x < 128) sh_h6[threadIdx.x] = d_h6[(size_t)l6_idx * 128 + threadIdx.x];
    if (threadIdx.x < 31) {
        sh_clo[threadIdx.x] = d_col_lo[threadIdx.x];
        sh_chi[threadIdx.x] = d_col_hi[threadIdx.x];
    }
    __syncthreads();

    uint64_t rng = seed ^ ((uint64_t)(l6_idx + 1) * 0xBF58476D1CE4E5B9ULL) ^ ((uint64_t)(tid + 1) * 0x94D049BB133111EBULL);
    xorshift64(rng);
    uint64_t target = d_target[l6_idx];
    for (int rep = 0; rep < 8; ++rep) {
        if (rep == 4 && *hit_flag) return;
        uint32_t L4 = (uint32_t)(xorshift64(rng) & 0x7FFFFFFEU);
        if (L4 == 0) continue;

        uint64_t m4_lo = 0ULL, m4_hi = 0ULL;
        uint32_t tmp = L4;
        while (tmp) {
            int b = __ffs(tmp) - 1;
            m4_lo ^= sh_clo[b];
            m4_hi ^= sh_chi[b];
            tmp &= tmp - 1;
        }
        uint64_t piv[30];
        uint8_t pbit[30];
        int npiv = 0;

        for (int j = 1; j <= 30; ++j) {
            uint64_t wlo = m4_lo & sh_clo[j];
            uint64_t whi = m4_hi & sh_chi[j];
            uint64_t v = 0ULL;
            while (wlo) {
                int b = __ffsll(wlo) - 1;
                v ^= sh_h6[b];
                wlo &= wlo - 1;
            }
            while (whi) {
                int b = __ffsll(whi) - 1;
                v ^= sh_h6[64 + b];
                whi &= whi - 1;
            }
            for (int p = 0; p < npiv; ++p) {
                if ((v >> pbit[p]) & 1ULL) v ^= piv[p];
            }
            if (v) {
                piv[npiv] = v;
                pbit[npiv] = (uint8_t)(__ffsll(v) - 1);
                npiv++;
            }
        }
        uint64_t tv = target;
        for (int p = 0; p < npiv; ++p) {
            if ((tv >> pbit[p]) & 1ULL) tv ^= piv[p];
        }
        if (tv == 0ULL) {
            if (atomicCAS(hit_flag, 0, 1) == 0) {
                hit_info[0] = (uint32_t)l6_idx;
                hit_info[1] = L4;
            }
            return;
        }
    }
}

extern "C" {
void run_phase1(const uint32_t *h_rows, const uint64_t *h_cols, uint64_t seed, int n_threads, int n_inner, int thresh, int max_rec, int *out_cnt, uint32_t *out_rec) {
    cudaMemcpyToSymbol(c_rows, h_rows, 255 * sizeof(uint32_t));
    cudaMemcpyToSymbol(c_cols, h_cols, 31 * 4 * sizeof(uint64_t));
    int *d_cnt; uint32_t *d_rec;
    cudaMalloc(&d_cnt, sizeof(int));
    cudaMalloc(&d_rec, (size_t)max_rec * 4 * sizeof(uint32_t));
    cudaMemset(d_cnt, 0, sizeof(int));
    int blk = 128, grd = (n_threads + blk - 1) / blk;
    phase1_q1_kernel<<<grd, blk>>>(seed, n_inner, d_cnt, d_rec, max_rec, thresh);
    cudaDeviceSynchronize();
    cudaMemcpy(out_cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
    int n_copy = *out_cnt < max_rec ? *out_cnt : max_rec;
    if (n_copy > 0) cudaMemcpy(out_rec, d_rec, (size_t)n_copy * 4 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_cnt); cudaFree(d_rec);
}

int run_phase2_batch(int M, int n_l6, int n_threads_per_l6, const uint64_t *h_h6, const uint64_t *h_target, const uint64_t *h_clo, const uint64_t *h_chi, uint64_t seed, uint32_t *out_hit) {
    uint64_t *d_h6, *d_target, *d_clo, *d_chi;
    int *d_flag; uint32_t *d_info;
    cudaMalloc(&d_h6, (size_t)n_l6 * 128 * sizeof(uint64_t));
    cudaMalloc(&d_target, (size_t)n_l6 * sizeof(uint64_t));
    cudaMalloc(&d_clo, 31 * sizeof(uint64_t));
    cudaMalloc(&d_chi, 31 * sizeof(uint64_t));
    cudaMalloc(&d_flag, sizeof(int));
    cudaMalloc(&d_info, 2 * sizeof(uint32_t));
    cudaMemcpy(d_h6, h_h6, (size_t)n_l6 * 128 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_target, h_target, (size_t)n_l6 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_clo, h_clo, 31 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_chi, h_chi, 31 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemset(d_flag, 0, sizeof(int));
    dim3 blk(128, 1);
    dim3 grd((n_threads_per_l6 + 127) / 128, n_l6);
    phase2_rank2_kernel<<<grd, blk>>>(M, n_l6, n_threads_per_l6, d_h6, d_target, d_clo, d_chi, seed, d_flag, d_info);
    cudaDeviceSynchronize();
    int flag = 0;
    cudaMemcpy(&flag, d_flag, sizeof(int), cudaMemcpyDeviceToHost);
    if (flag) cudaMemcpy(out_hit, d_info, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_h6); cudaFree(d_target); cudaFree(d_clo); cudaFree(d_chi); cudaFree(d_flag); cudaFree(d_info);
    return flag;
}
}
"""

def compile_cuda():
    Path("s63_kernels.cu").write_text(CUDA_SRC)
    cc = subprocess.check_output(["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"]).decode().strip().splitlines()[0].replace(".", "")
    log(f"Compiling CUDA kernels for sm_{cc}...")
    subprocess.check_call(["nvcc", "-O3", f"-arch=sm_{cc}", "--shared", "-Xcompiler", "-fPIC", "s63_kernels.cu", "-o", "libs63.so"])
    return ctypes.CDLL("./libs63.so")

def eval_coef_py(c, rows=ROWS):
    return [bin(c & r).count("1") & 1 for r in rows]

def left_nullspace_gf2(mat_cols, M):
    piv = {}
    for r in mat_cols:
        while r:
            k = r.bit_length() - 1
            if k in piv: r ^= piv[k]
            else: piv[k] = r; break
    rref = {}
    for k in sorted(piv.keys()):
        r = piv[k]
        for k2 in sorted(rref.keys(), reverse=True):
            if (r >> k2) & 1: r ^= rref[k2]
        rref[k] = r
    free = [j for j in range(M) if j not in rref]
    null_rows = []
    for fc in free:
        vec = 1 << fc
        for k, r in rref.items():
            if (r >> fc) & 1: vec |= 1 << k
        null_rows.append(vec)
    return null_rows

def solve_exact_q2(pts, L4, L6):
    M = len(pts)
    sub_rows = [ROWS[i] for i in pts]
    v4 = [bin(L4 & r).count("1") & 1 for r in sub_rows]
    v6 = [bin(L6 & r).count("1") & 1 for r in sub_rows]
    piv = {}
    for i in range(M):
        r = sub_rows[i]
        if v4[i]: r |= (sub_rows[i] >> 1) << 31
        if v6[i]: r |= (sub_rows[i] >> 1) << 61
        b = 1 if i < 63 else 0
        while r:
            k = r.bit_length() - 1
            if k in piv: r ^= piv[k][0]; b ^= piv[k][1]
            else: piv[k] = (r, b); break
        else:
            if b: return None
    rref = {}
    for k in sorted(piv.keys()):
        r, b = piv[k]
        for k2 in sorted(rref.keys(), reverse=True):
            if (r >> k2) & 1: r ^= rref[k2][0]; b ^= rref[k2][1]
        rref[k] = (r, b)
    sol = 0
    for k, (r, b) in rref.items():
        if b: sol |= 1 << k
    L8 = sol & ((1 << 31) - 1)
    L5 = ((sol >> 31) & ((1 << 30) - 1)) << 1
    L7 = ((sol >> 61) & ((1 << 30) - 1)) << 1
    for i in range(M):
        r = sub_rows[i]
        val = (bin(L8 & r).count("1") ^ ((bin(L4 & r).count("1") & 1) & (bin(L5 & r).count("1") & 1)) ^ ((bin(L6 & r).count("1") & 1) & (bin(L7 & r).count("1") & 1))) & 1
        want = 1 if i < 63 else 0
        assert val == want, f"Mismatch at pt {i}"
    return {"L4": int(L4), "L5": int(L5), "L6": int(L6), "L7": int(L7), "L8": int(L8)}

def main():
    lib = compile_cuda()
    h_rows = np.array(ROWS, dtype=np.uint32)
    h_cols = np.zeros((31, 4), dtype=np.uint64)
    for j in range(31):
        for i in range(255):
            if (ROWS[i] >> j) & 1:
                h_cols[j, i // 64] |= np.uint64(1 << (i % 64))

    log("=== PHASE 1: Massive CUDA Q1=(L1&L2)^L3 survivor minimization ===")
    max_rec = 4096
    out_cnt = ctypes.c_int(0)
    out_rec = np.zeros(max_rec * 4, dtype=np.uint32)
    q1_cands = []
    seen_surv_sets = set()
    seen_surv_sets.add(tuple(BASE_SURV))
    q1_cands.append((len(BASE_SURV), None, None, None, list(BASE_SURV)))

    for rnd in range(8):
        out_cnt.value = 0
        lib.run_phase1(
            h_rows.ctypes.data_as(ctypes.c_void_p),
            h_cols.ctypes.data_as(ctypes.c_void_p),
            ctypes.c_uint64(0x123456789ABCDEF0 + rnd * 999983),
            ctypes.c_int(32768),
            ctypes.c_int(32),
            ctypes.c_int(56),
            ctypes.c_int(max_rec),
            ctypes.byref(out_cnt),
            out_rec.ctypes.data_as(ctypes.c_void_p),
        )
        n_got = min(out_cnt.value, max_rec)
        for idx in range(n_got):
            surv = int(out_rec[4*idx])
            c1 = int(out_rec[4*idx+1]); c2 = int(out_rec[4*idx+2]); c3 = int(out_rec[4*idx+3])
            v1 = eval_coef_py(c1); v2 = eval_coef_py(c2); v3 = eval_coef_py(c3)
            q1 = [v3[i] ^ (v1[i] & v2[i]) for i in range(255)]
            assert all(q1[i] == 1 for i in range(63))
            slist = tuple(i for i in range(63, 255) if q1[i] == 1)
            assert len(slist) == surv
            if slist not in seen_surv_sets:
                seen_surv_sets.add(slist)
                q1_cands.append((surv, c1, c2, c3, list(slist)))
        q1_cands.sort(key=lambda x: x[0])
        log(f"  Phase 1 round {rnd+1}/8: found {out_cnt.value} <=56, best survs = {[x[0] for x in q1_cands[:10]]}")
        if q1_cands[0][0] <= 46:
            break

    q1_cands.sort(key=lambda x: x[0])
    Path("phase1_best_q1.json").write_text(json.dumps([
        {"surv": x[0], "M": 63+x[0], "c1": x[1], "c2": x[2], "c3": x[3], "surv_list": x[4]}
        for x in q1_cands[:20]
    ], indent=2))
    log(f"Phase 1 complete! Top 10 Q1 survivor counts: {[x[0] for x in q1_cands[:10]]} (M = {[63+x[0] for x in q1_cands[:10]]})")

    log("=== PHASE 2: Blazing CUDA uint64_t GF(2) search for Rank-2 Q2 = (L4&L5)^(L6&L7)^L8 ===")
    rng = np.random.default_rng(20261202)
    time_budget = 540.0
    hit_result = None
    top_cands = q1_cands[:6]
    cand_prep = []
    for surv, c1, c2, c3, slist in top_cands:
        pts = list(range(63)) + slist
        M = len(pts)
        if M > 124: continue
        clo = np.zeros(31, dtype=np.uint64)
        chi = np.zeros(31, dtype=np.uint64)
        col_ints = [0]*31
        for j in range(31):
            m_int = 0
            for idx, pt in enumerate(pts):
                if (ROWS[pt] >> j) & 1:
                    m_int |= 1 << idx
                    if idx < 64: clo[j] |= np.uint64(1 << idx)
                    else: chi[j] |= np.uint64(1 << (idx - 64))
            col_ints[j] = m_int
        y_int = (1 << 63) - 1
        cand_prep.append((surv, M, c1, c2, c3, pts, clo, chi, col_ints, y_int))

    n_l6_batch = 64
    n_thr = 32768
    total_pairs = 0
    batch_num = 0
    while time.time() - T0 < time_budget and hit_result is None:
        for ci, (surv, M, c1, c2, c3, pts, clo, chi, col_ints, y_int) in enumerate(cand_prep[:3]):
            if time.time() - T0 >= time_budget: break
            batch_num += 1
            h_h6 = np.zeros((n_l6_batch, 128), dtype=np.uint64)
            h_target = np.zeros(n_l6_batch, dtype=np.uint64)
            l6_list = []
            qdims = []
            for bi in range(n_l6_batch):
                while True:
                    L6 = int(rng.integers(1, 1 << 30)) << 1
                    m6 = 0
                    for j in range(1, 31):
                        if (L6 >> j) & 1: m6 ^= col_ints[j]
                    mat = list(col_ints) + [m6 & col_ints[j] for j in range(1, 31)]
                    null_rows = left_nullspace_gf2(mat, M)
                    if len(null_rows) <= 64:
                        break
                qdim = len(null_rows)
                qdims.append(qdim)
                l6_list.append(L6)
                tval = 0
                for r_idx, nr in enumerate(null_rows):
                    if (nr & y_int).bit_count() & 1:
                        tval |= 1 << r_idx
                    tmp = nr
                    while tmp:
                        lsb = tmp & -tmp
                        i = lsb.bit_length() - 1
                        h_h6[bi, i] |= np.uint64(1 << r_idx)
                        tmp ^= lsb
                h_target[bi] = np.uint64(tval)

            out_hit = np.zeros(2, dtype=np.uint32)
            flag = lib.run_phase2_batch(
                ctypes.c_int(M), ctypes.c_int(n_l6_batch), ctypes.c_int(n_thr),
                h_h6.ctypes.data_as(ctypes.c_void_p),
                h_target.ctypes.data_as(ctypes.c_void_p),
                clo.ctypes.data_as(ctypes.c_void_p),
                chi.ctypes.data_as(ctypes.c_void_p),
                ctypes.c_uint64(0xCAFEBABE12345678 + batch_num * 1000003),
                out_hit.ctypes.data_as(ctypes.c_void_p),
            )
            total_pairs += n_l6_batch * n_thr * 8
            if batch_num % 10 == 1 or flag:
                log(f"  Batch {batch_num} (cand#{ci} M={M} surv={surv} qdim={min(qdims)}..{max(qdims)}): total={total_pairs/1e6:.1f}M pairs, hit={flag}")
            if flag:
                l6_idx = int(out_hit[0]); L4 = int(out_hit[1]); L6 = l6_list[l6_idx]
                log(f"!!! JACKPOT HIT FOUND !!! cand#{ci} M={M} surv={surv} L4={L4} L6={L6}")
                q2_sol = solve_exact_q2(pts, L4, L6)
                assert q2_sol is not None, "Reconstruct failed!"
                hit_result = {
                    "status": "HIT",
                    "M": M, "surv": surv,
                    "active_w": ACTIVE_W,
                    "Q1": {"c1": c1, "c2": c2, "c3": c3, "surv_list": pts[63:]},
                    "Q2": q2_sol,
                    "total_pairs": total_pairs,
                    "elapsed_s": time.time() - T0,
                }
                Path("s63_rank2_hit.json").write_text(json.dumps(hit_result, indent=2))
                log("VERIFIED 100% EXACT HIT SAVED TO s63_rank2_hit.json!!")
                break

    if hit_result is None:
        summary = {"status": "NO_HIT", "best_M": cand_prep[0][1], "best_surv": cand_prep[0][0], "total_pairs": total_pairs, "elapsed_s": time.time() - T0}
        Path("s63_rank2_hit.json").write_text(json.dumps(summary, indent=2))
        log(f"Finished time budget without hit: {summary}")

if __name__ == "__main__":
    main()
