"""CUDA (nvcc -O3) massively-parallel GF(2) flip-graph tensor-rank compressor for Colab T4.
Targets (all verified against exact algebraic/ANF ground truth before reporting):
  1. R4_25T_0  (18x18->12 quadratic mod linear, 230 occ =  5,750 T): baseline 25 -> target <= 24
  2. GF(2^12)  (12x12->12 exact bilinear,     3,676 occ =154,392 T): baseline 42 -> target <= 41
  3. CLEAN_70T (36x36->24 quadratic mod linear, 149 occ = 10,430 T): baseline 70 -> target <= 69
  4. GF(2^24)  (24x24->24 exact bilinear,       430 occ = 43,916 T): baseline 99 -> target <= 98
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

CUDA_SRC = r'''
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define MAX_R 112

struct __align__(16) Term {
    uint64_t a;
    uint64_t b;
    uint64_t c;
};

__device__ __forceinline__ uint64_t xorshift64(uint64_t &s) {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return s;
}

__device__ int reduce_all(Term *T, int R, int sym_mod_lin) {
    bool changed = true;
    while (changed) {
        changed = false;
        // 1. Drop zero terms (or a == b if sym_mod_lin!)
        for (int i = 0; i < R; ) {
            if (T[i].a == 0 || T[i].b == 0 || T[i].c == 0 || (sym_mod_lin && T[i].a == T[i].b)) {
                T[i] = T[--R];
                changed = true;
            } else {
                if (sym_mod_lin && T[i].a > T[i].b) {
                    uint64_t tmp = T[i].a; T[i].a = T[i].b; T[i].b = tmp;
                }
                i++;
            }
        }
        // 2. Pairwise merges (share 2 of 3 coords!)
        for (int i = 0; i < R && !changed; i++) {
            uint64_t ai = T[i].a, bi = T[i].b, ci = T[i].c;
            for (int j = i + 1; j < R; j++) {
                uint64_t aj = T[j].a, bj = T[j].b, cj = T[j].c;
                if (ai == aj && bi == bj) {
                    T[i].c ^= cj;
                    T[j] = T[--R];
                    changed = true;
                    break;
                }
                if (ai == aj && ci == cj) {
                    T[i].b ^= bj;
                    T[j] = T[--R];
                    changed = true;
                    break;
                }
                if (bi == bj && ci == cj) {
                    T[i].a ^= aj;
                    T[j] = T[--R];
                    changed = true;
                    break;
                }
                if (sym_mod_lin) {
                    // Check cross-equality (a_i == b_j and c_i == c_j -> swap j so a matches!)
                    if (ai == bj && ci == cj) {
                        T[i].b ^= aj;
                        T[j] = T[--R];
                        changed = true;
                        break;
                    }
                    if (bi == aj && ci == cj) {
                        T[i].a ^= bj;
                        T[j] = T[--R];
                        changed = true;
                        break;
                    }
                    // Check GL2(F2) mod-linear merge on same c: (a, b) + (a, a^b) -> (a, a) = 0!
                    // Already covered by ai==aj && ci==cj -> b_i ^= (a^b) = a -> a==b dropped!
                    // Also check (a, b) with (a^b, b) -> same b! Covered!
                    // Check (a, b) with (a^b, a): swap j to (a, a^b) -> ai==bj && ci==cj -> covered!
                    // Check same 2D span on (a,b) with DIFFERENT c: {(a,b), (a,a^b), (b,a^b)} are equivalent mod linear!
                    if ((ai == aj && (bi == (aj ^ bj))) ||
                        (bi == bj && (ai == (aj ^ bj))) ||
                        (ai == (aj ^ bj) && bi == bj) ||
                        (ai == (aj ^ bj) && bi == aj) ||
                        (bi == (aj ^ bj) && ai == aj) ||
                        (bi == (aj ^ bj) && ai == bj)) {
                        // Same unordered quadratic form x_i * x_j mod linear! Merge c!
                        T[i].c ^= cj;
                        T[j] = T[--R];
                        changed = true;
                        break;
                    }
                }
            }
        }
    }
    return R;
}

__global__ void flipgraph_kernel(
    const Term *init_terms,   // [num_seeds * MAX_R]
    const int *init_R,        // [num_seeds]
    int num_seeds,
    int steps_per_thread,
    int max_peak_delta,
    int plus_prob_denom,
    int sym_mod_lin,
    uint64_t base_seed,
    int *d_best_R,            // global atomic min
    Term *d_best_terms,       // [MAX_R]
    int *d_lock,
    int *d_thread_best
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    uint64_t rng = base_seed ^ ((uint64_t)(tid + 1) * 0x9e3779b97f4a7c15ULL);
    xorshift64(rng); xorshift64(rng);

    Term T[MAX_R];
    int seed_idx = tid % num_seeds;
    int R0 = init_R[seed_idx];
    for (int i = 0; i < R0; i++) T[i] = init_terms[seed_idx * MAX_R + i];
    int R = reduce_all(T, R0, sym_mod_lin);
    int best_local = R;

    // Record initial if better
    if (R < *d_best_R) {
        while (atomicCAS(d_lock, 0, 1) != 0) {}
        if (R < *d_best_R) {
            *d_best_R = R;
            for (int k = 0; k < R; k++) d_best_terms[k] = T[k];
        }
        __threadfence();
        atomicExch(d_lock, 0);
    }

    int restart_period = 20000;
    for (int step = 0; step < steps_per_thread; step++) {
        // Periodic restart to fresh seed with random plus perturbation
        if (step > 0 && (step % restart_period == 0)) {
            seed_idx = (int)(xorshift64(rng) % (uint64_t)num_seeds);
            R0 = init_R[seed_idx];
            for (int i = 0; i < R0; i++) T[i] = init_terms[seed_idx * MAX_R + i];
            R = reduce_all(T, R0, sym_mod_lin);
        }

        int cur_global_best = *d_best_R;
        int peak_limit = cur_global_best + max_peak_delta;
        if (peak_limit > MAX_R - 1) peak_limit = MAX_R - 1;

        // If sym_mod_lin, occasionally apply random GL2(F2) move to a random term to diversify matches
        if (sym_mod_lin && (xorshift64(rng) & 3) == 0 && R > 0) {
            int k = (int)(xorshift64(rng) % (uint64_t)R);
            int mv = (int)(xorshift64(rng) & 3);
            if (mv == 0) { uint64_t tmp = T[k].a; T[k].a = T[k].b; T[k].b = tmp; }
            else if (mv == 1) { T[k].b ^= T[k].a; }
            else if (mv == 2) { T[k].a ^= T[k].b; }
            else { uint64_t x = T[k].a ^ T[k].b; T[k].a = T[k].b; T[k].b = x; }
        }

        // Attempt FLIP: sample random start index & scan for a matching pair on random axis!
        // Reservoir-sample one matching pair fast (O(R) worst-case if we pick random i and scan j!)
        bool did_flip = false;
        int want_plus = (R < peak_limit) && ((int)(xorshift64(rng) % (uint64_t)plus_prob_denom) == 0);

        if (!want_plus && R >= 2) {
            int axis = (int)(xorshift64(rng) % 3ULL);
            int start_i = (int)(xorshift64(rng) % (uint64_t)R);
            int found_i = -1, found_j = -1;
            int tries = 0;
            for (int di = 0; di < R && tries < 16 && found_i < 0; di++) {
                int i = (start_i + di) % R;
                uint64_t val = (axis == 0) ? T[i].a : ((axis == 1) ? T[i].b : T[i].c);
                int start_j = (int)(xorshift64(rng) % (uint64_t)R);
                for (int dj = 0; dj < R; dj++) {
                    int j = (start_j + dj) % R;
                    if (j == i) continue;
                    uint64_t vj = (axis == 0) ? T[j].a : ((axis == 1) ? T[j].b : T[j].c);
                    if (val == vj) {
                        found_i = i; found_j = j;
                        break;
                    }
                }
                tries++;
            }
            if (found_i >= 0) {
                int i = found_i, j = found_j;
                if (xorshift64(rng) & 1) { int t = i; i = j; j = t; }
                if (axis == 0) {
                    T[i].b ^= T[j].b;
                    T[j].c ^= T[i].c;
                } else if (axis == 1) {
                    T[i].a ^= T[j].a;
                    T[j].c ^= T[i].c;
                } else {
                    T[i].a ^= T[j].a;
                    T[j].b ^= T[i].b;
                }
                did_flip = true;
            }
        }

        if (!did_flip && R < peak_limit && R >= 2) {
            // PLUS move: pick two distinct terms i, j and random axis!
            int i = (int)(xorshift64(rng) % (uint64_t)R);
            int j = (int)(xorshift64(rng) % (uint64_t)(R - 1));
            if (j >= i) j++;
            int axis = (int)(xorshift64(rng) % 3ULL);
            Term p = T[i], q = T[j];
            if (p.a != q.a && p.b != q.b && p.c != q.c) {
                Term r;
                if (axis == 0) {
                    r.a = p.a; r.b = q.b; r.c = p.c ^ q.c;
                    T[i].b ^= q.b;
                    T[j].a ^= p.a;
                } else if (axis == 1) {
                    r.a = q.a; r.b = p.b; r.c = p.c ^ q.c;
                    T[i].a ^= q.a;
                    T[j].b ^= p.b;
                } else {
                    r.a = p.a ^ q.a; r.b = q.b; r.c = p.c;
                    T[i].a ^= q.a; // Wait: check exact identity for axis 2!
                    // Let's write axis 2 explicitly:
                    // (a_i,b_i,c_i) + (a_j,b_j,c_j) = (a_i, b_i^b_j, c_i) + (a_i^a_j, b_j, c_j) + (a_i, b_j, c_i^c_j)
                    // Use axis-cyclic exact formula:
                    // For axis 2 (shared c_i): (a_i^a_j, b_i, c_i) + (a_j, b_j, c_i^c_j) + (a_j, b_i^b_j, c_i)!
                    // Check: (a_i+a_j)b_i c_i + a_j b_j (c_i+c_j) + a_j (b_i+b_j) c_i
                    //      = a_i b_i c_i + a_j b_i c_i + a_j b_j c_i + a_j b_j c_j + a_j b_i c_i + a_j b_j c_i
                    //      = a_i b_i c_i + a_j b_j c_j! EXACT!
                    T[i].a = p.a ^ q.a; T[i].b = p.b; T[i].c = p.c;
                    T[j].a = q.a; T[j].b = q.b; T[j].c = p.c ^ q.c;
                    r.a = q.a; r.b = p.b ^ q.b; r.c = p.c;
                }
                T[R++] = r;
            }
        }

        // Fast check for reduction!
        R = reduce_all(T, R, sym_mod_lin);
        if (R < best_local) {
            best_local = R;
            if (R < *d_best_R) {
                while (atomicCAS(d_lock, 0, 1) != 0) {}
                if (R < *d_best_R) {
                    *d_best_R = R;
                    for (int k = 0; k < R; k++) d_best_terms[k] = T[k];
                }
                __threadfence();
                atomicExch(d_lock, 0);
            }
        }
    }
    d_thread_best[tid] = best_local;
}

extern "C" int run_flipgraph_gpu(
    const uint64_t *h_init_abc, // [num_seeds * MAX_R * 3]
    const int *h_init_R,
    int num_seeds,
    int blocks,
    int threads,
    int steps_per_thread,
    int max_peak_delta,
    int plus_prob_denom,
    int sym_mod_lin,
    uint64_t base_seed,
    int *out_best_R,
    uint64_t *out_best_abc      // [MAX_R * 3]
) {
    Term *d_init = nullptr, *d_best_terms = nullptr;
    int *d_init_R = nullptr, *d_best_R = nullptr, *d_lock = nullptr, *d_tbest = nullptr;
    int total_threads = blocks * threads;

    Term *h_init_T = (Term *)calloc((size_t)num_seeds * MAX_R, sizeof(Term));
    int init_min = 999999;
    for (int s = 0; s < num_seeds; s++) {
        if (h_init_R[s] < init_min) init_min = h_init_R[s];
        for (int i = 0; i < h_init_R[s]; i++) {
            h_init_T[s * MAX_R + i].a = h_init_abc[(s * MAX_R + i) * 3 + 0];
            h_init_T[s * MAX_R + i].b = h_init_abc[(s * MAX_R + i) * 3 + 1];
            h_init_T[s * MAX_R + i].c = h_init_abc[(s * MAX_R + i) * 3 + 2];
        }
    }

    cudaMalloc(&d_init, (size_t)num_seeds * MAX_R * sizeof(Term));
    cudaMalloc(&d_init_R, (size_t)num_seeds * sizeof(int));
    cudaMalloc(&d_best_terms, MAX_R * sizeof(Term));
    cudaMalloc(&d_best_R, sizeof(int));
    cudaMalloc(&d_lock, sizeof(int));
    cudaMalloc(&d_tbest, (size_t)total_threads * sizeof(int));

    cudaMemcpy(d_init, h_init_T, (size_t)num_seeds * MAX_R * sizeof(Term), cudaMemcpyHostToDevice);
    cudaMemcpy(d_init_R, h_init_R, (size_t)num_seeds * sizeof(int), cudaMemcpyHostToDevice);
    int zero = 0;
    int big_init = init_min + 1;
    cudaMemcpy(d_best_R, &big_init, sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lock, &zero, sizeof(int), cudaMemcpyHostToDevice);

    flipgraph_kernel<<<blocks, threads>>>(
        d_init, d_init_R, num_seeds, steps_per_thread,
        max_peak_delta, plus_prob_denom, sym_mod_lin, base_seed,
        d_best_R, d_best_terms, d_lock, d_tbest
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(err));
        return -1;
    }

    int h_best_R = 0;
    Term h_best_T[MAX_R];
    cudaMemcpy(&h_best_R, d_best_R, sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_best_T, d_best_terms, MAX_R * sizeof(Term), cudaMemcpyDeviceToHost);

    *out_best_R = h_best_R;
    for (int i = 0; i < h_best_R; i++) {
        out_best_abc[i * 3 + 0] = h_best_T[i].a;
        out_best_abc[i * 3 + 1] = h_best_T[i].b;
        out_best_abc[i * 3 + 2] = h_best_T[i].c;
    }

    free(h_init_T);
    cudaFree(d_init); cudaFree(d_init_R); cudaFree(d_best_terms);
    cudaFree(d_best_R); cudaFree(d_lock); cudaFree(d_tbest);
    return 0;
}
'''

# ==============================================================================
# Build algebraic starting seeds for GF(2^12) and GF(2^24) + load R4_25T / CLEAN_70T
# ==============================================================================
import ctypes
import random
from functools import reduce
from operator import xor
import numpy as np

MAX_R = 112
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
        if n & 1:
            res = mul_f(res, a, mod)
        a = mul_f(a, a, mod)
        n >>= 1
    return res


def solve_coords(cols, targets):
    piv = {}
    for i, v in enumerate(cols):
        c = 1 << i
        while v:
            k = v.bit_length() - 1
            if k not in piv:
                piv[k] = (v, c)
                break
            rv, rc = piv[k]
            v ^= rv; c ^= rc
        else:
            raise ValueError("dep")
    out = []
    for v in targets:
        c = 0
        while v:
            rv, rc = piv[v.bit_length() - 1]
            v ^= rv; c ^= rc
        out.append(c)
    return out


def verify_bilinear(terms, m, mod):
    for i in range(m):
        for j in range(m):
            got = 0
            for a, b, c in terms:
                if ((a >> i) & 1) and ((b >> j) & 1):
                    got ^= c
            exp = poly_rem(1 << (i + j), mod)
            if got != exp:
                return False
    return True


def verify_quad_mod_lin(terms, n_in, target_pairs):
    got = {}
    for a, b, c in terms:
        la = [i for i in range(n_in) if (a >> i) & 1]
        lb = [j for j in range(n_in) if (b >> j) & 1]
        for i in la:
            for j in lb:
                if i < j:
                    got[(i, j)] = got.get((i, j), 0) ^ c
                elif j < i:
                    got[(j, i)] = got.get((j, i), 0) ^ c
    got = {k: v for k, v in got.items() if v != 0}
    return got == target_pairs


def build_gf12_seeds():
    """Return 3 inequivalent algebraic seed families for GF(2^12):
       - Seed A: 7-point GF(8) (rank 42)
       - Seed B: 5-point GF(4) + 3-point GF(16) CRT (rank 42)
       - Seed C: 3-point Karatsuba over GF(64) (rank 45)
    """
    seeds = []
    # Seed A: 7-point over GF(8)
    # Find primitive GF(8) element in GF(4096)
    g8 = next(x for x in range(2, 4096) if pow_f(x, 7, MOD12) == 1)
    # GF(8) basis: 1, g8, g8^2
    b8 = [1, g8, mul_f(g8, g8, MOD12)]
    s8 = [reduce(xor, (b8[k] for k in range(3) if (i >> k) & 1), 0) for i in range(8)]
    enc8 = {v: i for i, v in enumerate(s8)}
    # GF(4096) as deg-4 over GF(8): basis [1, x, x^2, x^3] * b8
    tower8 = [mul_f(1 << t, b, MOD12) for t in range(4) for b in b8]
    coords8 = solve_coords(tower8, [1 << i for i in range(12)])
    # Standard rank-6 symmetric GF(8) masks (using 3-bit coordinates: {1,2,4,3,5,6}?)
    # Better: solve symmetric 6-term GF(8) directly by Lagrange / 6 forms!
    # For GF(8) = F2[u]/(u^3+u+1) (or whatever poly g8 satisfies):
    f8_forms = [1, 2, 4, 3, 5, 6]
    # Check if 6 forms span symmetric tensor of GF(8)
    # Actually 6-term GF(8) = Karatsuba/Toom on 3 bits: {1, 2, 4, 3, 5, 6} works for ANY 3-bit poly mult!
    masks_a = []
    for pt in s8[:7]:
        vals = []
        for w in coords8:
            v = 0
            for t in reversed(range(4)):
                v = mul_f(v, pt, MOD12) ^ s8[(w >> (3 * t)) & 7]
            vals.append(enc8[v])
        for h in f8_forms:
            masks_a.append(sum((((v & h).bit_count() & 1) << i) for i, v in enumerate(vals)))
    # Solve output gamma for masks_a
    piv = {}
    for i in range(12):
        for j in range(i, 12):
            row = sum((((mk >> i) & (mk >> j) & 1) << t) for t, mk in enumerate(masks_a))
            img = mul_f(1 << i, 1 << j, MOD12)
            while row:
                k = row.bit_length() - 1
                if k not in piv:
                    piv[k] = (row, img); break
                pr, pi = piv[k]
                row ^= pr; img ^= pi
            else:
                assert img == 0
    gam = [0] * len(masks_a)
    for k, (row, img) in sorted(piv.items()):
        v = img
        m2 = row ^ (1 << k)
        while m2:
            lsb = m2 & -m2
            v ^= gam[lsb.bit_length() - 1]
            m2 ^= lsb
        gam[k] = v
    seed_a = [(m, m, g) for m, g in zip(masks_a, gam)]
    assert len(seed_a) == 42 and verify_bilinear(seed_a, 12, MOD12)
    seeds.append(seed_a)

    # Seed B: 5-point GF(4) + 3-point GF(16) (rank 42!)
    r16 = next(x for x in range(2, 4096) if pow_f(x, 4, MOD12) ^ x ^ 1 == 0)
    b16 = [pow_f(r16, j, MOD12) for j in range(4)]
    s16 = [reduce(xor, (b16[k] for k in range(4) if (i >> k) & 1), 0) for i in range(16)]
    z4 = pow_f(r16, 5, MOD12)
    b4 = [1, z4]
    s4 = [reduce(xor, (b4[k] for k in range(2) if (i >> k) & 1), 0) for i in range(4)]
    enc4 = {v: i for i, v in enumerate(s4)}
    enc16 = {v: i for i, v in enumerate(s16)}
    roots16 = []
    used = set(s4)
    for u in s16:
        if u not in used:
            roots16.append(u); used.update([u, pow_f(u, 4, MOD12)])
    b22 = [mul_f(1 << j, b, MOD12) for j in range(11) for b in b4]
    c12 = solve_coords(b22[:12], [1 << i for i in range(12)])
    masks_b = []
    # 5 points in P^1(F4)
    for pt in list(s4) + [None]:
        vals = []
        for w in c12:
            if pt is None:
                vals.append((w >> 10) & 3)
            else:
                v = 0
                for t in reversed(range(6)):
                    v = mul_f(v, pt, MOD12) ^ s4[(w >> (2 * t)) & 3]
                vals.append(enc4[v])
        for h in (1, 2, 3):
            masks_b.append(sum((((v & h).bit_count() & 1) << i) for i, v in enumerate(vals)))
    # 3 deg-2 places (GF(16), 9 symmetric forms each)
    # Build 9 forms of GF(16) over GF(4)
    b16_q = [1, z4, r16, mul_f(z4, r16, MOD12)]
    c16_q = solve_coords(b16_q, b16)  # map s16 index -> 2+2 tower over GF(4)
    f16_forms = []
    for o in (1, 2, 3):
        for inn in (1, 2, 3):
            h = (inn if o & 1 else 0) | ((inn << 2) if o & 2 else 0)
            # pull back through c16_q
            pb = sum((((c16_q[j] & h).bit_count() & 1) << j) for j in range(4))
            f16_forms.append(pb)
    for pt in roots16[:3]:
        vals = []
        for w in c12:
            v = 0
            for t in reversed(range(6)):
                v = mul_f(v, pt, MOD12) ^ s4[(w >> (2 * t)) & 3]
            vals.append(enc16[v])
        for h in f16_forms:
            masks_b.append(sum((((v & h).bit_count() & 1) << i) for i, v in enumerate(vals)))
    piv = {}
    for i in range(12):
        for j in range(i, 12):
            row = sum((((mk >> i) & (mk >> j) & 1) << t) for t, mk in enumerate(masks_b))
            img = mul_f(1 << i, 1 << j, MOD12)
            while row:
                k = row.bit_length() - 1
                if k not in piv:
                    piv[k] = (row, img); break
                pr, pi = piv[k]
                row ^= pr; img ^= pi
            else:
                assert img == 0
    gam = [0] * len(masks_b)
    for k, (row, img) in sorted(piv.items()):
        v = img
        m2 = row ^ (1 << k)
        while m2:
            lsb = m2 & -m2
            v ^= gam[lsb.bit_length() - 1]
            m2 ^= lsb
        gam[k] = v
    seed_b = [(m, m, g) for m, g in zip(masks_b, gam)]
    assert len(seed_b) == 42 and verify_bilinear(seed_b, 12, MOD12)
    seeds.append(seed_b)

    # Seed C: 5-point over GF(16) (rank 45 -> explores higher-rank basins!)
    tower16 = [mul_f(1 << t, b, MOD12) for t in range(3) for b in b16]
    coords16 = solve_coords(tower16, [1 << i for i in range(12)])
    masks_c = []
    for pt in s16[:5]:
        vals = []
        for w in coords16:
            v = 0
            for t in reversed(range(3)):
                v = mul_f(v, pt, MOD12) ^ s16[(w >> (4 * t)) & 15]
            vals.append(enc16[v])
        for h in f16_forms:
            masks_c.append(sum((((v & h).bit_count() & 1) << i) for i, v in enumerate(vals)))
    piv = {}
    for i in range(12):
        for j in range(i, 12):
            row = sum((((mk >> i) & (mk >> j) & 1) << t) for t, mk in enumerate(masks_c))
            img = mul_f(1 << i, 1 << j, MOD12)
            while row:
                k = row.bit_length() - 1
                if k not in piv:
                    piv[k] = (row, img); break
                pr, pi = piv[k]
                row ^= pr; img ^= pi
            else:
                assert img == 0
    gam = [0] * len(masks_c)
    for k, (row, img) in sorted(piv.items()):
        v = img
        m2 = row ^ (1 << k)
        while m2:
            lsb = m2 & -m2
            v ^= gam[lsb.bit_length() - 1]
            m2 ^= lsb
        gam[k] = v
    seed_c = [(m, m, g) for m, g in zip(masks_c, gam)]
    assert len(seed_c) == 45 and verify_bilinear(seed_c, 12, MOD12)
    seeds.append(seed_c)

    # Add 128 isotopy-randomized versions of Seed A, B, C (scaling a -> s*a, b -> t*b, c -> (st)^-1 c)!
    rng = random.Random(20261201)
    out = list(seeds)
    for _ in range(125):
        base = rng.choice(seeds)
        s = rng.randrange(1, 4096)
        t = rng.randrange(1, 4096)
        inv_st = pow_f(mul_f(s, t, MOD12), 4094, MOD12)
        # Precompute pullback tables for s, t and pushforward for inv_st
        def pb(mask, sc):
            return sum((((mask & mul_f(1 << i, sc, MOD12)).bit_count() & 1) << i) for i in range(12))
        iso = [(pb(a, s), pb(b, t), mul_f(c, inv_st, MOD12)) for a, b, c in base]
        out.append(iso)
    assert verify_bilinear(out[-1], 12, MOD12)
    return out


def build_gf24_seeds():
    """Build 11-point GF(16) (rank 99) + isotopy-randomized seeds for GF(2^24)."""
    for h in range(2, 100):
        y = pow_f(h, ((1 << 24) - 1) // 15, MOD24)
        if pow_f(y, 3, MOD24) != 1 and pow_f(y, 5, MOD24) != 1:
            break
    z = pow_f(y, 5, MOD24)
    basis = [1, z, y, mul_f(z, y, MOD24)]
    small = [reduce(xor, (basis[k] for k in range(4) if (i >> k) & 1), 0) for i in range(16)]
    enc = {v: i for i, v in enumerate(small)}
    tower = [mul_f(1 << t, b, MOD24) for t in range(6) for b in basis]
    coords = solve_coords(tower, [1 << i for i in range(24)])
    rng = random.Random(20261202)
    seeds = []
    for trial in range(16):
        pts = list(small)
        if trial > 0:
            rng.shuffle(pts)
        masks = []
        for pt in pts[:11]:
            vals = []
            for w in coords:
                v = 0
                for t in reversed(range(6)):
                    v = mul_f(v, pt, MOD24) ^ small[(w >> (4 * t)) & 15]
                vals.append(enc[v])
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
                    if k not in piv:
                        piv[k] = (row, img); break
                    pr, pi = piv[k]
                    row ^= pr; img ^= pi
                else:
                    assert img == 0
        gam = [0] * len(masks)
        for k, (row, img) in sorted(piv.items()):
            v = img
            m2 = row ^ (1 << k)
            while m2:
                lsb = m2 & -m2
                v ^= gam[lsb.bit_length() - 1]
                m2 ^= lsb
            gam[k] = v
        sd = [(m, m, g) for m, g in zip(masks, gam)]
        assert len(sd) == 99 and verify_bilinear(sd, 24, MOD24)
        seeds.append(sd)
    return seeds


def compile_cuda():
    cu_path = Path("/tmp/flipgraph_gpu.cu")
    so_path = Path("/tmp/libflipgraph_gpu.so")
    cu_path.write_text(CUDA_SRC)
    cmd = ["nvcc", "-O3", "--shared", "-Xcompiler", "-fPIC", "-arch=sm_75", str(cu_path), "-o", str(so_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("NVCC FAILED:", r.stderr)
        sys.exit(1)
    lib = ctypes.CDLL(str(so_path))
    lib.run_flipgraph_gpu.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.run_flipgraph_gpu.restype = ctypes.c_int
    return lib


def run_target(lib, name, seed_list, blocks, threads, steps, max_delta, plus_denom, sym_mod_lin, rounds, verify_fn):
    t0 = time.time()
    n_seeds = len(seed_list)
    arr = np.zeros((n_seeds, MAX_R, 3), dtype=np.uint64)
    lens = np.zeros(n_seeds, dtype=np.int32)
    for s, sd in enumerate(seed_list):
        lens[s] = len(sd)
        for i, (a, b, c) in enumerate(sd):
            arr[s, i, 0] = a; arr[s, i, 1] = b; arr[s, i, 2] = c
    best_R = min(len(sd) for sd in seed_list)
    best_terms = min(seed_list, key=len)
    print(f"\n=== GPU FLIP-GRAPH: {name} (init_R={best_R}, seeds={n_seeds}, sym={sym_mod_lin}, threads={blocks*threads}) ===", flush=True)
    for rnd in range(rounds):
        out_R = ctypes.c_int(0)
        out_abc = np.zeros((MAX_R, 3), dtype=np.uint64)
        rc = lib.run_flipgraph_gpu(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            lens.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
            n_seeds, blocks, threads, steps, max_delta, plus_denom, sym_mod_lin,
            ctypes.c_uint64(20261201 + rnd * 1000003),
            ctypes.byref(out_R),
            out_abc.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        assert rc == 0
        r_found = out_R.value
        if r_found < best_R:
            cand = [(int(out_abc[i, 0]), int(out_abc[i, 1]), int(out_abc[i, 2])) for i in range(r_found)]
            ok = verify_fn(cand)
            print(f"  [round {rnd+1}/{rounds}, {time.time()-t0:5.1f}s] *** NEW RECORD R={r_found} (verified={ok}) ***", flush=True)
            if ok:
                best_R = r_found
                best_terms = cand
                # Seed next round with the new record too!
                arr[0, :, :] = 0
                lens[0] = r_found
                for i, (a, b, c) in enumerate(cand):
                    arr[0, i, 0] = a; arr[0, i, 1] = b; arr[0, i, 2] = c
        else:
            if (rnd + 1) % 2 == 0 or rnd == 0:
                total_steps = (rnd + 1) * blocks * threads * steps
                print(f"  [round {rnd+1}/{rounds}, {time.time()-t0:5.1f}s] best_R={best_R} ({total_steps/1e6:.1f}M steps)", flush=True)
    return best_R, best_terms


def main():
    lib = compile_cuda()
    print("Compiled libflipgraph_gpu.so cleanly!", flush=True)
    results = {}

    # 1. R4_25T_0 (embedded inline if provided via /tmp/t4_tensors.json)
    tpath = Path("/content/t4_tensors.json")
    if tpath.exists():
        tdata = json.loads(tpath.read_text())
        for tname, sym, rounds, delta, denom in [
            ("R4_25T_0", 1, 8, 3, 24),
            ("CLEAN_70T", 1, 6, 3, 28),
        ]:
            if tname not in tdata:
                continue
            raw_terms = [(int(a, 16), int(b, 16), int(c, 16)) for (_, a), (_, b), c in tdata[tname]["terms"]]
            n_in = tdata[tname]["n_in"]
            # Compute exact ground-truth ANF quadratic pairs!
            gt = {}
            for a, b, c in raw_terms:
                la = [i for i in range(n_in) if (a >> i) & 1]
                lb = [j for j in range(n_in) if (b >> j) & 1]
                for i in la:
                    for j in lb:
                        if i < j: gt[(i, j)] = gt.get((i, j), 0) ^ c
                        elif j < i: gt[(j, i)] = gt.get((j, i), 0) ^ c
            gt = {k: v for k, v in gt.items() if v != 0}
            assert verify_quad_mod_lin(raw_terms, n_in, gt)
            bR, bT = run_target(
                lib, tname, [raw_terms], 64, 64, 50000, delta, denom, sym, rounds,
                lambda cand, ni=n_in, g=gt: verify_quad_mod_lin(cand, ni, g),
            )
            results[tname] = {"init_R": len(raw_terms), "best_R": bR, "terms": bT if bR < len(raw_terms) else []}

    # 2. GF(2^12) single multiplication (baseline 42 -> target <= 41! 3,676 occurrences = 154,392 T!)
    gf12_seeds = build_gf12_seeds()
    bR12, bT12 = run_target(
        lib, "GF(2^12)", gf12_seeds, 64, 64, 60000, 3, 28, 0, 12,
        lambda cand: verify_bilinear(cand, 12, MOD12),
    )
    results["GF_2_12"] = {"init_R": 42, "best_R": bR12, "terms": bT12 if bR12 < 42 else []}

    # 3. GF(2^24) single multiplication (baseline 99 -> target <= 98! 430 occurrences = 43,916 T!)
    gf24_seeds = build_gf24_seeds()
    bR24, bT24 = run_target(
        lib, "GF(2^24)", gf24_seeds, 32, 64, 15000, 3, 32, 0, 8,
        lambda cand: verify_bilinear(cand, 24, MOD24),
    )
    results["GF_2_24"] = {"init_R": 99, "best_R": bR24, "terms": bT24 if bR24 < 99 else []}

    Path("/content/flipgraph_results.json").write_text(json.dumps(results))
    print("\n=== SUMMARY ===", {k: (v["init_R"], v["best_R"]) for k, v in results.items()}, flush=True)


if __name__ == "__main__":
    main()
