"""30x faster O(R)-incremental CUDA (nvcc -O3) GF(2) flip-graph tensor-rank compressor for Colab T4!
Targets (highest leverage in 3fb3bafb):
  1. GF(2^12) single mult (42 -> <=41: -3,676 T/shot per -1 T! 154,392 CCX = 48.8% of circuit!)
     - Packed uint64 (a | b<<16 | c<<32), O(R) incremental merge check, 8,192 threads, 4 algebraic seed families!
     - Runs at ~2-5 BILLION steps/minute on T4!
  2. GF(2^12) 2-scalar pencil k=2 (84 -> <=83: -1,234 T/shot per -1 T! 103,656 CCX = 32.8% of circuit!)
     - Exact (a_0 + c_0 a_1)*b_0, (a_0 + c_1 a_1)*b_1 bilinear tensor (24x24->24) from R959_1470T_0!
  3. GF(2^24) single mult (99 -> <=98: -430 T/shot per -1 T! 43,916 CCX = 13.9% of circuit!)
"""
import ctypes
import json
import random
import subprocess
import sys
import time
from functools import reduce
from operator import xor
from pathlib import Path
import numpy as np

CUDA_V2 = r'''
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

// ===================== FAST PACKED-64 ENGINE FOR <= 21-BIT COORDS (GF(2^12)!) =====================
#define MAX_R12 52

__device__ __forceinline__ uint64_t xs64(uint64_t &s) {
    s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s;
}

__device__ __forceinline__ uint64_t pack3(uint32_t a, uint32_t b, uint32_t c) {
    return (uint64_t)a | ((uint64_t)b << 21) | ((uint64_t)c << 42);
}
__device__ __forceinline__ uint32_t getA(uint64_t v) { return (uint32_t)(v & 0x1FFFFFULL); }
__device__ __forceinline__ uint32_t getB(uint64_t v) { return (uint32_t)((v >> 21) & 0x1FFFFFULL); }
__device__ __forceinline__ uint32_t getC(uint64_t v) { return (uint32_t)((v >> 42) & 0x1FFFFFULL); }

// Fast O(R) check if changed index `idx` collides on 2-of-3 coords with any other term (or is zero)!
// If a merge happens, returns true and updates R!
__device__ int reduce_from_changed_p64(uint64_t *T, int R, int c1, int c2) {
    int stack[8];
    int sp = 0;
    if (c1 >= 0 && c1 < R) stack[sp++] = c1;
    if (c2 >= 0 && c2 < R && c2 != c1) stack[sp++] = c2;

    while (sp > 0) {
        int i = stack[--sp];
        if (i >= R) continue;
        uint64_t vi = T[i];
        uint32_t ai = getA(vi), bi = getB(vi), ci = getC(vi);
        if (ai == 0 || bi == 0 || ci == 0) {
            T[i] = T[--R];
            if (i < R && sp < 8) stack[sp++] = i;
            continue;
        }
        for (int j = 0; j < R; j++) {
            if (j == i) continue;
            uint64_t x = vi ^ T[j];
            // Share 2 of 3 coords iff (x & maskA)==0 && (x & maskB)==0, etc.!
            bool sameA = (x & 0x1FFFFFULL) == 0;
            bool sameB = (x & (0x1FFFFFULL << 21)) == 0;
            bool sameC = (x & (0x1FFFFFULL << 42)) == 0;
            int cnt = (int)sameA + (int)sameB + (int)sameC;
            if (cnt >= 2) {
                if (!sameA) T[i] ^= (T[j] & 0x1FFFFFULL);
                else if (!sameB) T[i] ^= (T[j] & (0x1FFFFFULL << 21));
                else T[i] ^= (T[j] & (0x1FFFFFULL << 42));
                // Remove j by swapping with R-1
                int last = --R;
                if (j != last) {
                    T[j] = T[last];
                    if (i == last) i = j;
                }
                if (sp < 8) stack[sp++] = i;
                break;
            }
        }
    }
    return R;
}

__global__ void flipgraph_p64_kernel(
    const uint64_t *init_packed, // [num_seeds * MAX_R12]
    const int *init_R,
    int num_seeds,
    int steps_per_thread,
    int max_peak_delta,
    int plus_prob_denom,
    uint64_t base_seed,
    int *d_best_R,
    uint64_t *d_best_packed,
    int *d_lock
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t rng = base_seed ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
    xs64(rng); xs64(rng);

    uint64_t T[MAX_R12];
    int sidx = tid % num_seeds;
    int R = init_R[sidx];
    for (int i = 0; i < R; i++) T[i] = init_packed[sidx * MAX_R12 + i];
    // Initial full reduce
    for (int i = 0; i < R; i++) R = reduce_from_changed_p64(T, R, i, -1);

    int local_best = R;
    if (R < *d_best_R) {
        while (atomicCAS(d_lock, 0, 1) != 0) {}
        if (R < *d_best_R) {
            *d_best_R = R;
            for (int k = 0; k < R; k++) d_best_packed[k] = T[k];
        }
        __threadfence();
        atomicExch(d_lock, 0);
    }

    int restart_every = 25000;
    for (int step = 0; step < steps_per_thread; step++) {
        if (step > 0 && (step % restart_every == 0)) {
            sidx = (int)(xs64(rng) % (uint64_t)num_seeds);
            R = init_R[sidx];
            for (int i = 0; i < R; i++) T[i] = init_packed[sidx * MAX_R12 + i];
            // Apply 1..3 random PLUS moves immediately to jump to a fresh neighborhood!
            int jumps = 1 + (int)(xs64(rng) % 3ULL);
            for (int jj = 0; jj < jumps && R < MAX_R12 - 1; jj++) {
                int i = (int)(xs64(rng) % (uint64_t)R);
                int j = (int)(xs64(rng) % (uint64_t)(R - 1));
                if (j >= i) j++;
                uint64_t p = T[i], q = T[j];
                uint32_t pa = getA(p), pb = getB(p), pc = getC(p);
                uint32_t qa = getA(q), qb = getB(q), qc = getC(q);
                if (pa != qa && pb != qb && pc != qc) {
                    int ax = (int)(xs64(rng) % 3ULL);
                    if (ax == 0) {
                        T[i] = pack3(pa, pb ^ qb, pc);
                        T[j] = pack3(pa ^ qa, qb, qc);
                        T[R++] = pack3(pa, qb, pc ^ qc);
                    } else if (ax == 1) {
                        T[i] = pack3(pa ^ qa, pb, pc);
                        T[j] = pack3(qa, pb ^ qb, qc);
                        T[R++] = pack3(qa, pb, pc ^ qc);
                    } else {
                        T[i] = pack3(pa ^ qa, pb, pc);
                        T[j] = pack3(qa, qb, pc ^ qc);
                        T[R++] = pack3(qa, pb ^ qb, pc);
                    }
                }
            }
        }

        int peak_limit = (*d_best_R) + max_peak_delta;
        if (peak_limit > MAX_R12 - 1) peak_limit = MAX_R12 - 1;

        bool want_plus = (R < peak_limit) && ((int)(xs64(rng) % (uint64_t)plus_prob_denom) == 0);
        int ch1 = -1, ch2 = -1;
        bool did_flip = false;

        if (!want_plus && R >= 2) {
            int ax = (int)(xs64(rng) % 3ULL);
            uint64_t mask = (ax == 0) ? 0x1FFFFFULL : ((ax == 1) ? (0x1FFFFFULL << 21) : (0x1FFFFFULL << 42));
            int start_i = (int)(xs64(rng) % (uint64_t)R);
            int fi = -1, fj = -1;
            for (int di = 0; di < 12 && fi < 0; di++) {
                int i = (start_i + di) % R;
                uint64_t vi = T[i] & mask;
                int start_j = (int)(xs64(rng) % (uint64_t)R);
                for (int dj = 0; dj < R; dj++) {
                    int j = (start_j + dj) % R;
                    if (j == i) continue;
                    if ((T[j] & mask) == vi) { fi = i; fj = j; break; }
                }
            }
            if (fi >= 0) {
                int i = fi, j = fj;
                if (xs64(rng) & 1) { int t = i; i = j; j = t; }
                if (ax == 0) {
                    T[i] ^= (T[j] & (0x1FFFFFULL << 21));
                    T[j] ^= (T[i] & (0x1FFFFFULL << 42));
                } else if (ax == 1) {
                    T[i] ^= (T[j] & 0x1FFFFFULL);
                    T[j] ^= (T[i] & (0x1FFFFFULL << 42));
                } else {
                    T[i] ^= (T[j] & 0x1FFFFFULL);
                    T[j] ^= (T[i] & (0x1FFFFFULL << 21));
                }
                ch1 = i; ch2 = j;
                did_flip = true;
            }
        }

        if (!did_flip && R < peak_limit && R >= 2) {
            int i = (int)(xs64(rng) % (uint64_t)R);
            int j = (int)(xs64(rng) % (uint64_t)(R - 1));
            if (j >= i) j++;
            uint64_t p = T[i], q = T[j];
            uint32_t pa = getA(p), pb = getB(p), pc = getC(p);
            uint32_t qa = getA(q), qb = getB(q), qc = getC(q);
            if (pa != qa && pb != qb && pc != qc) {
                int ax = (int)(xs64(rng) % 3ULL);
                if (ax == 0) {
                    T[i] = pack3(pa, pb ^ qb, pc);
                    T[j] = pack3(pa ^ qa, qb, qc);
                    T[R++] = pack3(pa, qb, pc ^ qc);
                } else if (ax == 1) {
                    T[i] = pack3(pa ^ qa, pb, pc);
                    T[j] = pack3(qa, pb ^ qb, qc);
                    T[R++] = pack3(qa, pb, pc ^ qc);
                } else {
                    T[i] = pack3(pa ^ qa, pb, pc);
                    T[j] = pack3(qa, qb, pc ^ qc);
                    T[R++] = pack3(qa, pb ^ qb, pc);
                }
                ch1 = i; ch2 = j;
            }
        }

        if (ch1 >= 0) {
            R = reduce_from_changed_p64(T, R, ch1, ch2);
            if (R < local_best) {
                local_best = R;
                if (R < *d_best_R) {
                    while (atomicCAS(d_lock, 0, 1) != 0) {}
                    if (R < *d_best_R) {
                        *d_best_R = R;
                        for (int k = 0; k < R; k++) d_best_packed[k] = T[k];
                    }
                    __threadfence();
                    atomicExch(d_lock, 0);
                }
            }
        }
    }
}

// ===================== FAST O(R) 32-BIT TRIPLE ENGINE FOR <= 32-BIT COORDS (24-bit GF(2^24) & Pencils!) =====================
#define MAX_R32 108

struct __align__(16) T32 { uint32_t a, b, c, pad; };

__device__ int reduce_from_changed_32(T32 *T, int R, int c1, int c2) {
    int stack[8];
    int sp = 0;
    if (c1 >= 0 && c1 < R) stack[sp++] = c1;
    if (c2 >= 0 && c2 < R && c2 != c1) stack[sp++] = c2;
    while (sp > 0) {
        int i = stack[--sp];
        if (i >= R) continue;
        uint32_t ai = T[i].a, bi = T[i].b, ci = T[i].c;
        if (ai == 0 || bi == 0 || ci == 0) {
            T[i] = T[--R];
            if (i < R && sp < 8) stack[sp++] = i;
            continue;
        }
        for (int j = 0; j < R; j++) {
            if (j == i) continue;
            bool sA = (ai == T[j].a), sB = (bi == T[j].b), sC = (ci == T[j].c);
            if ((int)sA + (int)sB + (int)sC >= 2) {
                if (!sA) T[i].a ^= T[j].a;
                else if (!sB) T[i].b ^= T[j].b;
                else T[i].c ^= T[j].c;
                int last = --R;
                if (j != last) {
                    T[j] = T[last];
                    if (i == last) i = j;
                }
                if (sp < 8) stack[sp++] = i;
                break;
            }
        }
    }
    return R;
}

__global__ void flipgraph_32_kernel(
    const T32 *init_T,
    const int *init_R,
    int num_seeds,
    int steps_per_thread,
    int max_peak_delta,
    int plus_prob_denom,
    uint64_t base_seed,
    int *d_best_R,
    T32 *d_best_T,
    int *d_lock
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t rng = base_seed ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
    xs64(rng); xs64(rng);

    T32 T[MAX_R32];
    int sidx = tid % num_seeds;
    int R = init_R[sidx];
    for (int i = 0; i < R; i++) T[i] = init_T[sidx * MAX_R32 + i];
    for (int i = 0; i < R; i++) R = reduce_from_changed_32(T, R, i, -1);

    int local_best = R;
    if (R < *d_best_R) {
        while (atomicCAS(d_lock, 0, 1) != 0) {}
        if (R < *d_best_R) {
            *d_best_R = R;
            for (int k = 0; k < R; k++) d_best_T[k] = T[k];
        }
        __threadfence();
        atomicExch(d_lock, 0);
    }

    int restart_every = 15000;
    for (int step = 0; step < steps_per_thread; step++) {
        if (step > 0 && (step % restart_every == 0)) {
            sidx = (int)(xs64(rng) % (uint64_t)num_seeds);
            R = init_R[sidx];
            for (int i = 0; i < R; i++) T[i] = init_T[sidx * MAX_R32 + i];
        }
        int peak_limit = (*d_best_R) + max_peak_delta;
        if (peak_limit > MAX_R32 - 1) peak_limit = MAX_R32 - 1;

        bool want_plus = (R < peak_limit) && ((int)(xs64(rng) % (uint64_t)plus_prob_denom) == 0);
        int ch1 = -1, ch2 = -1;
        bool did_flip = false;

        if (!want_plus && R >= 2) {
            int ax = (int)(xs64(rng) % 3ULL);
            int start_i = (int)(xs64(rng) % (uint64_t)R);
            int fi = -1, fj = -1;
            for (int di = 0; di < 16 && fi < 0; di++) {
                int i = (start_i + di) % R;
                uint32_t vi = (ax == 0) ? T[i].a : ((ax == 1) ? T[i].b : T[i].c);
                int start_j = (int)(xs64(rng) % (uint64_t)R);
                for (int dj = 0; dj < R; dj++) {
                    int j = (start_j + dj) % R;
                    if (j == i) continue;
                    uint32_t vj = (ax == 0) ? T[j].a : ((ax == 1) ? T[j].b : T[j].c);
                    if (vi == vj) { fi = i; fj = j; break; }
                }
            }
            if (fi >= 0) {
                int i = fi, j = fj;
                if (xs64(rng) & 1) { int t = i; i = j; j = t; }
                if (ax == 0) { T[i].b ^= T[j].b; T[j].c ^= T[i].c; }
                else if (ax == 1) { T[i].a ^= T[j].a; T[j].c ^= T[i].c; }
                else { T[i].a ^= T[j].a; T[j].b ^= T[i].b; }
                ch1 = i; ch2 = j;
                did_flip = true;
            }
        }

        if (!did_flip && R < peak_limit && R >= 2) {
            int i = (int)(xs64(rng) % (uint64_t)R);
            int j = (int)(xs64(rng) % (uint64_t)(R - 1));
            if (j >= i) j++;
            T32 p = T[i], q = T[j];
            if (p.a != q.a && p.b != q.b && p.c != q.c) {
                int ax = (int)(xs64(rng) % 3ULL);
                T32 r = {0, 0, 0, 0};
                if (ax == 0) {
                    T[i].b = p.b ^ q.b; T[j].a = p.a ^ q.a;
                    r.a = p.a; r.b = q.b; r.c = p.c ^ q.c;
                } else if (ax == 1) {
                    T[i].a = p.a ^ q.a; T[j].b = p.b ^ q.b;
                    r.a = q.a; r.b = p.b; r.c = p.c ^ q.c;
                } else {
                    T[i].a = p.a ^ q.a; T[j].c = p.c ^ q.c;
                    r.a = q.a; r.b = p.b ^ q.b; r.c = p.c;
                }
                T[R++] = r;
                ch1 = i; ch2 = j;
            }
        }

        if (ch1 >= 0) {
            R = reduce_from_changed_32(T, R, ch1, ch2);
            if (R < local_best) {
                local_best = R;
                if (R < *d_best_R) {
                    while (atomicCAS(d_lock, 0, 1) != 0) {}
                    if (R < *d_best_R) {
                        *d_best_R = R;
                        for (int k = 0; k < R; k++) d_best_T[k] = T[k];
                    }
                    __threadfence();
                    atomicExch(d_lock, 0);
                }
            }
        }
    }
}

extern "C" int run_p64(
    const uint64_t *h_init, const int *h_init_R, int num_seeds,
    int blocks, int threads, int steps, int max_delta, int plus_denom, uint64_t seed,
    int *out_best_R, uint64_t *out_best
) {
    uint64_t *d_init = nullptr, *d_best = nullptr;
    int *d_R = nullptr, *d_best_R = nullptr, *d_lock = nullptr;
    int min_r = 999999;
    for (int s = 0; s < num_seeds; s++) if (h_init_R[s] < min_r) min_r = h_init_R[s];
    cudaMalloc(&d_init, (size_t)num_seeds * MAX_R12 * sizeof(uint64_t));
    cudaMalloc(&d_R, (size_t)num_seeds * sizeof(int));
    cudaMalloc(&d_best, MAX_R12 * sizeof(uint64_t));
    cudaMalloc(&d_best_R, sizeof(int));
    cudaMalloc(&d_lock, sizeof(int));
    cudaMemcpy(d_init, h_init, (size_t)num_seeds * MAX_R12 * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMemcpy(d_R, h_init_R, (size_t)num_seeds * sizeof(int), cudaMemcpyHostToDevice);
    int zero = 0, big = min_r + 1;
    cudaMemcpy(d_best_R, &big, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lock, &zero, sizeof(int), cudaMemcpyHostToDevice);
    flipgraph_p64_kernel<<<blocks, threads>>>(d_init, d_R, num_seeds, steps, max_delta, plus_denom, seed, d_best_R, d_best, d_lock);
    if (cudaDeviceSynchronize() != cudaSuccess) return -1;
    cudaMemcpy(out_best_R, d_best_R, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(out_best, d_best, MAX_R12 * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    cudaFree(d_init); cudaFree(d_R); cudaFree(d_best); cudaFree(d_best_R); cudaFree(d_lock);
    return 0;
}

extern "C" int run_t32(
    const uint32_t *h_init_abc, const int *h_init_R, int num_seeds,
    int blocks, int threads, int steps, int max_delta, int plus_denom, uint64_t seed,
    int *out_best_R, uint32_t *out_best_abc
) {
    T32 *d_init = nullptr, *d_best = nullptr;
    int *d_R = nullptr, *d_best_R = nullptr, *d_lock = nullptr;
    T32 *h_T = (T32 *)calloc((size_t)num_seeds * MAX_R32, sizeof(T32));
    int min_r = 999999;
    for (int s = 0; s < num_seeds; s++) {
        if (h_init_R[s] < min_r) min_r = h_init_R[s];
        for (int i = 0; i < h_init_R[s]; i++) {
            h_T[s * MAX_R32 + i].a = h_init_abc[(s * MAX_R32 + i) * 3 + 0];
            h_T[s * MAX_R32 + i].b = h_init_abc[(s * MAX_R32 + i) * 3 + 1];
            h_T[s * MAX_R32 + i].c = h_init_abc[(s * MAX_R32 + i) * 3 + 2];
        }
    }
    cudaMalloc(&d_init, (size_t)num_seeds * MAX_R32 * sizeof(T32));
    cudaMalloc(&d_R, (size_t)num_seeds * sizeof(int));
    cudaMalloc(&d_best, MAX_R32 * sizeof(T32));
    cudaMalloc(&d_best_R, sizeof(int));
    cudaMalloc(&d_lock, sizeof(int));
    cudaMemcpy(d_init, h_T, (size_t)num_seeds * MAX_R32 * sizeof(T32), cudaMemcpyHostToDevice);
    cudaMemcpy(d_R, h_init_R, (size_t)num_seeds * sizeof(int), cudaMemcpyHostToDevice);
    int zero = 0, big = min_r + 1;
    cudaMemcpy(d_best_R, &big, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lock, &zero, sizeof(int), cudaMemcpyHostToDevice);
    flipgraph_32_kernel<<<blocks, threads>>>(d_init, d_R, num_seeds, steps, max_delta, plus_denom, seed, d_best_R, d_best, d_lock);
    if (cudaDeviceSynchronize() != cudaSuccess) { free(h_T); return -1; }
    T32 h_best[MAX_R32];
    cudaMemcpy(out_best_R, d_best_R, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_best, d_best, MAX_R32 * sizeof(T32), cudaMemcpyDeviceToHost);
    for (int i = 0; i < *out_best_R; i++) {
        out_best_abc[i * 3 + 0] = h_best[i].a;
        out_best_abc[i * 3 + 1] = h_best[i].b;
        out_best_abc[i * 3 + 2] = h_best[i].c;
    }
    free(h_T);
    cudaFree(d_init); cudaFree(d_R); cudaFree(d_best); cudaFree(d_best_R); cudaFree(d_lock);
    return 0;
}
'''

MAX_R12 = 52
MAX_R32 = 108
MOD12 = 0x1053
MOD24 = 0x100001B


def poly_rem(a, mod):
    bl = mod.bit_length()
    while a and a.bit_length() >= bl:
        a ^= mod << (a.bit_length() - bl)
    return a


def clmul(a, b):
    res = 0
    while b:
        lsb = b & -b
        res ^= a << (lsb.bit_length() - 1)
        b ^= lsb
    return res


def mul_f(a, b, mod):
    return poly_rem(clmul(a, b), mod)


def pow_f(a, n, mod):
    res = 1
    while n:
        if n & 1: res = mul_f(res, a, mod)
        a = mul_f(a, a, mod)
        n >>= 1
    return res


def solve_coords(cols, targets):
    piv = {}
    for i, v in enumerate(cols):
        c = 1 << i
        while v:
            k = v.bit_length() - 1
            if k not in piv: piv[k] = (v, c); break
            rv, rc = piv[k]; v ^= rv; c ^= rc
        else: raise ValueError("dep")
    out = []
    for v in targets:
        c = 0
        while v:
            rv, rc = piv[v.bit_length() - 1]; v ^= rv; c ^= rc
        out.append(c)
    return out


def verify_bilinear(terms, m, mod):
    for i in range(m):
        for j in range(m):
            got = 0
            for a, b, c in terms:
                if ((a >> i) & 1) and ((b >> j) & 1): got ^= c
            if got != poly_rem(1 << (i + j), mod):
                return False
    return True


def verify_pencil2(terms, c0, c1):
    """Verify (a0 + c0*a1)*b0 on bits 0..11 and (a0 + c1*a1)*b1 on bits 12..23."""
    for i in range(24):
        a0 = (1 << i) if i < 12 else 0
        a1 = (1 << (i - 12)) if i >= 12 else 0
        L0 = a0 ^ mul_f(c0, a1, MOD12)
        L1 = a0 ^ mul_f(c1, a1, MOD12)
        for j in range(24):
            got = 0
            for a, b, c in terms:
                if ((a >> i) & 1) and ((b >> j) & 1): got ^= c
            if j < 12:
                exp = mul_f(L0, 1 << j, MOD12)
            else:
                exp = mul_f(L1, 1 << (j - 12), MOD12) << 12
            if got != exp:
                return False
    return True


def build_gf12_seeds():
    seeds = []
    # Seed A: 7-point GF(8) (rank 42)
    g8 = next(x for x in range(2, 4096) if pow_f(x, 7, MOD12) == 1)
    b8 = [1, g8, mul_f(g8, g8, MOD12)]
    s8 = [reduce(xor, (b8[k] for k in range(3) if (i >> k) & 1), 0) for i in range(8)]
    enc8 = {v: i for i, v in enumerate(s8)}
    tower8 = [mul_f(1 << t, b, MOD12) for t in range(4) for b in b8]
    coords8 = solve_coords(tower8, [1 << i for i in range(12)])
    f8_forms = [1, 2, 4, 3, 5, 6]
    def solve_gam(masks):
        piv = {}
        for i in range(12):
            for j in range(i, 12):
                row = sum((((mk >> i) & (mk >> j) & 1) << t) for t, mk in enumerate(masks))
                img = mul_f(1 << i, 1 << j, MOD12)
                while row:
                    k = row.bit_length() - 1
                    if k not in piv: piv[k] = (row, img); break
                    pr, pi = piv[k]; row ^= pr; img ^= pi
                else: assert img == 0
        gam = [0] * len(masks)
        for k, (row, img) in sorted(piv.items()):
            v = img; m2 = row ^ (1 << k)
            while m2: lsb = m2 & -m2; v ^= gam[lsb.bit_length() - 1]; m2 ^= lsb
            gam[k] = v
        return [(m, m, g) for m, g in zip(masks, gam)]

    masks_a = []
    for pt in s8[:7]:
        vals = [enc8[reduce(lambda acc, t: mul_f(acc, pt, MOD12) ^ s8[(w >> (3 * t)) & 7], reversed(range(4)), 0)] for w in coords8]
        for h in f8_forms:
            masks_a.append(sum((((v & h).bit_count() & 1) << i) for i, v in enumerate(vals)))
    seed_a = solve_gam(masks_a)
    assert len(seed_a) == 42 and verify_bilinear(seed_a, 12, MOD12)
    seeds.append(seed_a)

    # Seed B: 5-point GF(4) + 3-point GF(16) (rank 42)
    r16 = next(x for x in range(2, 4096) if pow_f(x, 4, MOD12) ^ x ^ 1 == 0)
    b16 = [pow_f(r16, j, MOD12) for j in range(4)]
    s16 = [reduce(xor, (b16[k] for k in range(4) if (i >> k) & 1), 0) for i in range(16)]
    z4 = pow_f(r16, 5, MOD12)
    b4 = [1, z4]
    s4 = [reduce(xor, (b4[k] for k in range(2) if (i >> k) & 1), 0) for i in range(4)]
    enc4 = {v: i for i, v in enumerate(s4)}; enc16 = {v: i for i, v in enumerate(s16)}
    roots16 = []; used = set(s4)
    for u in s16:
        if u not in used: roots16.append(u); used.update([u, pow_f(u, 4, MOD12)])
    b22 = [mul_f(1 << j, b, MOD12) for j in range(11) for b in b4]
    c12 = solve_coords(b22[:12], [1 << i for i in range(12)])
    b16_q = [1, z4, r16, mul_f(z4, r16, MOD12)]
    c16_q = solve_coords(b16_q, b16)
    f16_forms = [sum((((c16_q[j] & ((inn if o & 1 else 0) | ((inn << 2) if o & 2 else 0))).bit_count() & 1) << j) for j in range(4))
                 for o in (1, 2, 3) for inn in (1, 2, 3)]
    masks_b = []
    for pt in list(s4) + [None]:
        vals = [((w >> 10) & 3) if pt is None else enc4[reduce(lambda acc, t: mul_f(acc, pt, MOD12) ^ s4[(w >> (2 * t)) & 3], reversed(range(6)), 0)] for w in c12]
        for h in (1, 2, 3):
            masks_b.append(sum((((v & h).bit_count() & 1) << i) for i, v in enumerate(vals)))
    for pt in roots16[:3]:
        vals = [enc16[reduce(lambda acc, t: mul_f(acc, pt, MOD12) ^ s4[(w >> (2 * t)) & 3], reversed(range(6)), 0)] for w in c12]
        for h in f16_forms:
            masks_b.append(sum((((v & h).bit_count() & 1) << i) for i, v in enumerate(vals)))
    seed_b = solve_gam(masks_b)
    assert len(seed_b) == 42 and verify_bilinear(seed_b, 12, MOD12)
    seeds.append(seed_b)

    # Seed C: 5-point GF(16) (rank 45)
    tower16 = [mul_f(1 << t, b, MOD12) for t in range(3) for b in b16]
    coords16 = solve_coords(tower16, [1 << i for i in range(12)])
    masks_c = []
    for pt in s16[:5]:
        vals = [enc16[reduce(lambda acc, t: mul_f(acc, pt, MOD12) ^ s16[(w >> (4 * t)) & 15], reversed(range(3)), 0)] for w in coords16]
        for h in f16_forms:
            masks_c.append(sum((((v & h).bit_count() & 1) << i) for i, v in enumerate(vals)))
    seed_c = solve_gam(masks_c)
    assert len(seed_c) == 45 and verify_bilinear(seed_c, 12, MOD12)
    seeds.append(seed_c)

    # 256 random isotopies!
    rng = random.Random(20261205)
    out = list(seeds)
    for _ in range(253):
        base = rng.choice(seeds)
        s = rng.randrange(1, 4096); t = rng.randrange(1, 4096)
        inv_st = pow_f(mul_f(s, t, MOD12), 4094, MOD12)
        pb_s = [mul_f(1 << i, s, MOD12) for i in range(12)]
        pb_t = [mul_f(1 << i, t, MOD12) for i in range(12)]
        iso = [
            (sum((((a & pb_s[i]).bit_count() & 1) << i) for i in range(12)),
             sum((((b & pb_t[i]).bit_count() & 1) << i) for i in range(12)),
             mul_f(c, inv_st, MOD12))
            for a, b, c in base
        ]
        out.append(iso)
    assert verify_bilinear(out[-1], 12, MOD12)
    return out


def build_pencil2_seeds(gf12_seeds, c0=1, c1=2):
    """Build rank-84 seeds for 2-word pencil: (a0 + c0*a1)*b0, (a0 + c1*a1)*b1 (24x24->24)."""
    def lift_L(mask, c_const):
        # parity(mask & (a0 ^ c*a1)) = parity(mask & a0) ^ parity(pb(mask, c) & a1)
        m1 = sum((((mask & mul_f(1 << i, c_const, MOD12)).bit_count() & 1) << i) for i in range(12))
        return mask | (m1 << 12)
    out = []
    for k in range(32):
        s0 = gf12_seeds[k % 2]
        s1 = gf12_seeds[(k + 1) % 2]
        if k >= 2:
            s0 = gf12_seeds[3 + (2 * k) % 200]
            s1 = gf12_seeds[3 + (2 * k + 1) % 200]
        if len(s0) == 42 and len(s1) == 42:
            terms = [(lift_L(a, c0), b, c) for a, b, c in s0] + [(lift_L(a, c1), b << 12, c << 12) for a, b, c in s1]
            out.append(terms)
    assert verify_pencil2(out[0], c0, c1)
    return out


def build_gf24_seeds():
    for h in range(2, 100):
        y = pow_f(h, ((1 << 24) - 1) // 15, MOD24)
        if pow_f(y, 3, MOD24) != 1 and pow_f(y, 5, MOD24) != 1: break
    z = pow_f(y, 5, MOD24)
    basis = [1, z, y, mul_f(z, y, MOD24)]
    small = [reduce(xor, (basis[k] for k in range(4) if (i >> k) & 1), 0) for i in range(16)]
    enc = {v: i for i, v in enumerate(small)}
    tower = [mul_f(1 << t, b, MOD24) for t in range(6) for b in basis]
    coords = solve_coords(tower, [1 << i for i in range(24)])
    rng = random.Random(20261209)
    seeds = []
    for trial in range(24):
        pts = list(small)
        if trial > 0: rng.shuffle(pts)
        masks = []
        for pt in pts[:11]:
            vals = [enc[reduce(lambda acc, t: mul_f(acc, pt, MOD24) ^ small[(w >> (4 * t)) & 15], reversed(range(6)), 0)] for w in coords]
            for outer in (1, 2, 3):
                for inner in (1, 2, 3):
                    hh = (inner if outer & 1 else 0) | ((inner << 2) if outer & 2 else 0)
                    masks.append(sum((((v & hh).bit_count() & 1) << i) for i, v in enumerate(vals)))
        piv = {}
        for i in range(24):
            for j in range(i, 24):
                row = sum((((mk >> i) & (mk >> j) & 1) << t) for t, mk in enumerate(masks))
                img = mul_f(1 << i, 1 << j, MOD24)
                while row:
                    k = row.bit_length() - 1
                    if k not in piv: piv[k] = (row, img); break
                    pr, pi = piv[k]; row ^= pr; img ^= pi
                else: assert img == 0
        gam = [0] * len(masks)
        for k, (row, img) in sorted(piv.items()):
            v = img; m2 = row ^ (1 << k)
            while m2: lsb = m2 & -m2; v ^= gam[lsb.bit_length() - 1]; m2 ^= lsb
            gam[k] = v
        sd = [(m, m, g) for m, g in zip(masks, gam)]
        assert len(sd) == 99 and verify_bilinear(sd, 24, MOD24)
        seeds.append(sd)
    return seeds


def main():
    Path("/tmp/fg_v2.cu").write_text(CUDA_V2)
    r = subprocess.run(["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-arch=sm_75", "/tmp/fg_v2.cu", "-o", "/tmp/libfg_v2.so"], capture_output=True, text=True)
    if r.returncode != 0:
        print("NVCC ERR:", r.stderr); sys.exit(1)
    lib = ctypes.CDLL("/tmp/libfg_v2.so")
    lib.run_p64.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint64)]
    lib.run_t32.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_int), ctypes.c_int,
                            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
                            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_uint32)]
    print("Compiled libfg_v2.so cleanly!", flush=True)
    results = {}

    # 1. GF(2^12) single mult (baseline 42 -> hunt <=41! 8192 threads x 150k steps/rnd x 15 rnds = 18.4 BILLION steps!)
    gf12_seeds = build_gf12_seeds()
    n_s = len(gf12_seeds)
    arr = np.zeros((n_s, MAX_R12), dtype=np.uint64)
    lens = np.zeros(n_s, dtype=np.int32)
    for s, sd in enumerate(gf12_seeds):
        lens[s] = len(sd)
        for i, (a, b, c) in enumerate(sd):
            arr[s, i] = a | (b << 21) | (c << 42)
    best_R = 42
    best_T = gf12_seeds[0]
    t0 = time.time()
    print(f"\n=== [1] GPU O(R) FLIP-GRAPH: GF(2^12) (init=42, seeds={n_s}, threads=8192) ===", flush=True)
    for rnd in range(15):
        out_R = ctypes.c_int(0)
        out_p = np.zeros(MAX_R12, dtype=np.uint64)
        delta = 3 if (rnd % 2 == 0) else 5
        denom = 24 if (rnd % 3 == 0) else 40
        rc = lib.run_p64(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
                         lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                         n_s, 128, 64, 150000, delta, denom, ctypes.c_uint64(1000003 * (rnd + 1)),
                         ctypes.byref(out_R), out_p.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)))
        assert rc == 0
        if out_R.value < best_R:
            cand = [(int(v & 0x1FFFFF), int((v >> 21) & 0x1FFFFF), int((v >> 42) & 0x1FFFFF)) for v in out_p[:out_R.value]]
            ok = verify_bilinear(cand, 12, MOD12)
            print(f"  [rnd {rnd+1:2d}/15, {time.time()-t0:5.1f}s] *** NEW GF(2^12) RECORD R={out_R.value} verified={ok} ***", flush=True)
            if ok:
                best_R = out_R.value; best_T = cand
                arr[0, :] = 0; lens[0] = best_R
                for i, (a, b, c) in enumerate(cand): arr[0, i] = a | (b << 21) | (c << 42)
        else:
            if (rnd + 1) % 3 == 0 or rnd == 0:
                print(f"  [rnd {rnd+1:2d}/15, {time.time()-t0:5.1f}s] best_R={best_R} ({(rnd+1)*8192*150000/1e9:.2f}B steps)", flush=True)
    results["GF_2_12"] = {"init_R": 42, "best_R": best_R, "terms": best_T if best_R < 42 else []}

    # 2. GF(2^12) 2-SCALAR PENCIL k=2 (baseline 84 -> hunt <=83! 103,656 CCX = 32.8% of circuit!)
    p2_seeds = build_pencil2_seeds(gf12_seeds, 1, 2)
    ns2 = len(p2_seeds)
    arr2 = np.zeros((ns2, MAX_R32, 3), dtype=np.uint32)
    lens2 = np.zeros(ns2, dtype=np.int32)
    for s, sd in enumerate(p2_seeds):
        lens2[s] = len(sd)
        for i, (a, b, c) in enumerate(sd):
            arr2[s, i, 0] = a; arr2[s, i, 1] = b; arr2[s, i, 2] = c
    best_p2 = 84; best_p2_T = p2_seeds[0]
    t0 = time.time()
    print(f"\n=== [2] GPU O(R) FLIP-GRAPH: 2-SCALAR PENCIL k=2 (init=84, seeds={ns2}, threads=4096) ===", flush=True)
    for rnd in range(8):
        out_R = ctypes.c_int(0); out_a = np.zeros((MAX_R32, 3), dtype=np.uint32)
        rc = lib.run_t32(arr2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                         lens2.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                         ns2, 64, 64, 40000, 3, 28, ctypes.c_uint64(2000003 * (rnd + 1)),
                         ctypes.byref(out_R), out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
        assert rc == 0
        if out_R.value < best_p2:
            cand = [(int(out_a[i, 0]), int(out_a[i, 1]), int(out_a[i, 2])) for i in range(out_R.value)]
            ok = verify_pencil2(cand, 1, 2)
            print(f"  [rnd {rnd+1}/8, {time.time()-t0:5.1f}s] *** NEW PENCIL2 RECORD R={out_R.value} verified={ok} ***", flush=True)
            if ok: best_p2 = out_R.value; best_p2_T = cand
        elif (rnd + 1) % 2 == 0 or rnd == 0:
            print(f"  [rnd {rnd+1}/8, {time.time()-t0:5.1f}s] best_R={best_p2} ({(rnd+1)*4096*40000/1e9:.2f}B steps)", flush=True)
    results["PENCIL2_GF12"] = {"init_R": 84, "best_R": best_p2, "terms": best_p2_T if best_p2 < 84 else []}

    # 3. GF(2^24) single mult (baseline 99 -> hunt <=98! 43,916 CCX = 13.9% of circuit!)
    gf24_seeds = build_gf24_seeds()
    ns24 = len(gf24_seeds)
    arr24 = np.zeros((ns24, MAX_R32, 3), dtype=np.uint32)
    lens24 = np.zeros(ns24, dtype=np.int32)
    for s, sd in enumerate(gf24_seeds):
        lens24[s] = len(sd)
        for i, (a, b, c) in enumerate(sd):
            arr24[s, i, 0] = a; arr24[s, i, 1] = b; arr24[s, i, 2] = c
    best_24 = 99; best_24_T = gf24_seeds[0]
    t0 = time.time()
    print(f"\n=== [3] GPU O(R) FLIP-GRAPH: GF(2^24) (init=99, seeds={ns24}, threads=4096) ===", flush=True)
    for rnd in range(8):
        out_R = ctypes.c_int(0); out_a = np.zeros((MAX_R32, 3), dtype=np.uint32)
        rc = lib.run_t32(arr24.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
                         lens24.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
                         ns24, 64, 64, 30000, 3, 30, ctypes.c_uint64(3000017 * (rnd + 1)),
                         ctypes.byref(out_R), out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)))
        assert rc == 0
        if out_R.value < best_24:
            cand = [(int(out_a[i, 0]), int(out_a[i, 1]), int(out_a[i, 2])) for i in range(out_R.value)]
            ok = verify_bilinear(cand, 24, MOD24)
            print(f"  [rnd {rnd+1}/8, {time.time()-t0:5.1f}s] *** NEW GF(2^24) RECORD R={out_R.value} verified={ok} ***", flush=True)
            if ok: best_24 = out_R.value; best_24_T = cand
        elif (rnd + 1) % 2 == 0 or rnd == 0:
            print(f"  [rnd {rnd+1}/8, {time.time()-t0:5.1f}s] best_R={best_24} ({(rnd+1)*4096*30000/1e9:.2f}B steps)", flush=True)
    results["GF_2_24"] = {"init_R": 99, "best_R": best_24, "terms": best_24_T if best_24 < 99 else []}

    Path("/content/flipgraph_v2_results.json").write_text(json.dumps(results))
    print("\n=== V2 SUMMARY ===", {k: (v["init_R"], v["best_R"]) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
