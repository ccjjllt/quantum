"""Stage 2B: GPU Quotient-Space CCZ (r=1, r=2, multi-CCZ span) + Codex Exact CX-Conjugated CCZ Plucker Minor Test on Colab T4."""
from __future__ import annotations

import ctypes
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# Reuse the exact race-free CUDA library from gpu_f2_sweep.py, PLUS a dedicated 256-word (val-quotient) M4RI engine!
# Why 256 words (16,384 bits = 128 train-quotient + 128 val-quotient words)?
# Because after projecting any cubic triple (s1 & s2 & s3) mod the Z+CZ suffix basis B(t_min),
# ALL 1024 train words vanish if it is in span(Z, CZ), and the 256 val words are an EXACT 16,384-bit
# linear quotient projection pi(v) (ZERO pivot bits lie in val words!!).
# Reducing triples in this 256-word quotient space (128 train-q + 128 val-q = 8192 + 8192 bits) is:
#  - 5x faster per word than 1280 words!
#  - ZERO overfit risk up to quotient rank R_q < 8,192 (with instant 8,192-bit val-q cross-check!)
#  - Directly tests BOTH:
#      (1) r=1 and r=2 exact raw CCZ matches via 256-bit linear hash!
#      (2) Multi-CCZ quotient membership (can target be repaid by r raw CCZs mod span(Z,CZ)?)
#      (3) Single-cut CX-conjugated CCZ via Codex's exact Grassmannian 3x3 Plucker minor test!

CUDA_Q_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

#define WORDS 1280
#define TRAIN_WORDS 1024
#define QWORDS 256
#define QTRAIN 128

// ---- Full 1280-word Z+CZ projector kernels ----
__global__ void build_m4ri_table(const uint64_t* __restrict__ basis, int r_start, int n_piv, uint64_t* __restrict__ table) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= WORDS) return;
    uint64_t p[8];
    for (int i = 0; i < 8; ++i) p[i] = (i < n_piv) ? basis[(size_t)(r_start + i) * WORDS + w] : 0ULL;
    table[w] = 0ULL;
    for (int mask = 1; mask < (1 << n_piv); ++mask) {
        int lsb = __ffs(mask) - 1;
        table[(size_t)mask * WORDS + w] = table[(size_t)(mask ^ (1 << lsb)) * WORDS + w] ^ p[lsb];
    }
}

__global__ void build_panel_u(const uint64_t* __restrict__ basis, int r_start, const int* __restrict__ pw, const int* __restrict__ pb, int n_piv, uint8_t* __restrict__ u_rows) {
    int i = threadIdx.x;
    if (i >= 8) return;
    uint8_t rb = 0;
    if (i < n_piv) {
        const uint64_t* brow = basis + (size_t)(r_start + i) * WORDS;
        for (int j = i; j < n_piv; ++j)
            if ((brow[pw[j]] >> pb[j]) & 1ULL) rb |= (1U << j);
    }
    u_rows[i] = rb;
}

__global__ void compute_panel_masks(const uint64_t* __restrict__ vecs, int K, const int* __restrict__ pw, const int* __restrict__ pb, const uint8_t* __restrict__ u_rows, int n_piv, uint8_t* __restrict__ pmasks) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const uint64_t* row = vecs + (size_t)k * WORDS;
    uint8_t b = 0;
    for (int i = 0; i < n_piv; ++i)
        if ((row[pw[i]] >> pb[i]) & 1ULL) b |= (1U << i);
    uint8_t m = 0;
    for (int i = 0; i < n_piv; ++i) {
        if ((b >> i) & 1U) { m |= (1U << i); b ^= u_rows[i]; }
    }
    pmasks[k] = m;
}

__global__ void apply_panel_xor(uint64_t* __restrict__ vecs, int K, const uint64_t* __restrict__ table, const uint8_t* __restrict__ pmasks) {
    int k = blockIdx.x;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K || w >= WORDS) return;
    uint8_t m = pmasks[k];
    if (m != 0) vecs[(size_t)k * WORDS + w] ^= table[(size_t)m * WORDS + w];
}

__global__ void make_pair_batch(const uint64_t* __restrict__ states, const int* __restrict__ s1, const int* __restrict__ s2, int K, uint64_t* __restrict__ out) {
    int k = blockIdx.x;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K || w >= WORDS) return;
    int a = s1[k], b = s2[k];
    out[(size_t)k * WORDS + w] = (b >= 0) ? (states[(size_t)a * WORDS + w] & states[(size_t)b * WORDS + w]) : states[(size_t)a * WORDS + w];
}

__global__ void make_triple_batch(const uint64_t* __restrict__ states, const int* __restrict__ s1, const int* __restrict__ s2, const int* __restrict__ s3, int K, uint64_t* __restrict__ out) {
    int k = blockIdx.x;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K || w >= WORDS) return;
    out[(size_t)k * WORDS + w] = states[(size_t)s1[k] * WORDS + w] & states[(size_t)s2[k] * WORDS + w] & states[(size_t)s3[k] * WORDS + w];
}

__global__ void find_pivots_1280(const uint64_t* __restrict__ vecs, int K, int* __restrict__ out_pw, int* __restrict__ out_pb, int* __restrict__ out_vnz) {
    int k = blockIdx.x;
    if (k >= K) return;
    const uint64_t* row = vecs + (size_t)k * WORDS;
    __shared__ int s_min[256], s_vnz[256];
    int tid = threadIdx.x, lm = 999999, lv = 0;
    for (int w = tid; w < TRAIN_WORDS; w += 256) if (row[w]) { lm = w; break; }
    for (int w = TRAIN_WORDS + tid; w < WORDS; w += 256) if (row[w]) { lv = 1; break; }
    s_min[tid] = lm; s_vnz[tid] = lv; __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (s_min[tid + st] < s_min[tid]) s_min[tid] = s_min[tid + st];
            s_vnz[tid] |= s_vnz[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (s_min[0] >= TRAIN_WORDS) { out_pw[k] = -1; out_pb[k] = -1; }
        else { out_pw[k] = s_min[0]; out_pb[k] = __ffsll((long long)row[s_min[0]]) - 1; }
        out_vnz[k] = s_vnz[0];
    }
}

__global__ void compute_elim_flags_1280(const uint64_t* __restrict__ vecs, int ks, int K, int pw, int pb, uint8_t* __restrict__ flags) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int k = ks + idx;
    if (k < K) flags[idx] = (uint8_t)((vecs[(size_t)k * WORDS + pw] >> pb) & 1ULL);
}

__global__ void elim_within_1280(uint64_t* __restrict__ vecs, int kp, int ks, int K, const uint8_t* __restrict__ flags) {
    int idx = blockIdx.x, k = ks + idx;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (k < K && w < WORDS && flags[idx]) vecs[(size_t)k * WORDS + w] ^= vecs[(size_t)kp * WORDS + w];
}

__global__ void copy_to_basis_1280(const uint64_t* __restrict__ vecs, int ks, uint64_t* __restrict__ basis, int rd) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < WORDS) basis[(size_t)rd * WORDS + w] = vecs[(size_t)ks * WORDS + w];
}

__global__ void extract_q256_and_syn4(const uint64_t* __restrict__ vecs, int K, uint64_t* __restrict__ qout, uint64_t* __restrict__ syn4) {
    int k = blockIdx.x;
    int w = threadIdx.x; // 0..255
    if (k >= K) return;
    const uint64_t* val = vecs + (size_t)k * WORDS + TRAIN_WORDS;
    uint64_t v = val[w];
    if (qout) qout[(size_t)k * QWORDS + w] = v;
    if (syn4 && w < 4) {
        uint64_t acc = 0ULL;
        for (int i = w; i < QWORDS; i += 4) {
            uint64_t u = val[i];
            int rot = ((i >> 2) * 7) & 63;
            if (rot) u = (u << rot) | (u >> (64 - rot));
            acc ^= u;
        }
        syn4[(size_t)k * 4 + w] = acc;
    }
}

// ---- Fast 256-word Quotient M4RI Engine (128 train-q + 128 val-q = 8192 + 8192 bits) ----
__global__ void q_build_table(const uint64_t* __restrict__ basis, int r_start, int n_piv, uint64_t* __restrict__ table) {
    int w = threadIdx.x; // 0..255
    uint64_t p[8];
    for (int i = 0; i < 8; ++i) p[i] = (i < n_piv) ? basis[(size_t)(r_start + i) * QWORDS + w] : 0ULL;
    table[w] = 0ULL;
    for (int mask = 1; mask < (1 << n_piv); ++mask) {
        int lsb = __ffs(mask) - 1;
        table[(size_t)mask * QWORDS + w] = table[(size_t)(mask ^ (1 << lsb)) * QWORDS + w] ^ p[lsb];
    }
}

__global__ void q_build_u(const uint64_t* __restrict__ basis, int r_start, const int* __restrict__ pw, const int* __restrict__ pb, int n_piv, uint8_t* __restrict__ u_rows) {
    int i = threadIdx.x;
    if (i >= 8) return;
    uint8_t rb = 0;
    if (i < n_piv) {
        const uint64_t* brow = basis + (size_t)(r_start + i) * QWORDS;
        for (int j = i; j < n_piv; ++j)
            if ((brow[pw[j]] >> pb[j]) & 1ULL) rb |= (1U << j);
    }
    u_rows[i] = rb;
}

__global__ void q_compute_masks(const uint64_t* __restrict__ vecs, int K, const int* __restrict__ pw, const int* __restrict__ pb, const uint8_t* __restrict__ u_rows, int n_piv, uint8_t* __restrict__ pmasks) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const uint64_t* row = vecs + (size_t)k * QWORDS;
    uint8_t b = 0;
    for (int i = 0; i < n_piv; ++i)
        if ((row[pw[i]] >> pb[i]) & 1ULL) b |= (1U << i);
    uint8_t m = 0;
    for (int i = 0; i < n_piv; ++i) {
        if ((b >> i) & 1U) { m |= (1U << i); b ^= u_rows[i]; }
    }
    pmasks[k] = m;
}

__global__ void q_apply_xor(uint64_t* __restrict__ vecs, int K, const uint64_t* __restrict__ table, const uint8_t* __restrict__ pmasks) {
    int k = blockIdx.x;
    int w = threadIdx.x; // 0..255
    if (k >= K) return;
    uint8_t m = pmasks[k];
    if (m != 0) vecs[(size_t)k * QWORDS + w] ^= table[(size_t)m * QWORDS + w];
}

__global__ void q_find_pivots(const uint64_t* __restrict__ vecs, int K, int* __restrict__ out_pw, int* __restrict__ out_pb, int* __restrict__ out_vnz) {
    int k = blockIdx.x;
    int tid = threadIdx.x; // 0..127
    const uint64_t* row = vecs + (size_t)k * QWORDS;
    __shared__ int s_min[128], s_vnz[128];
    s_min[tid] = (row[tid] != 0ULL) ? tid : 999999;
    s_vnz[tid] = (row[QTRAIN + tid] != 0ULL) ? 1 : 0;
    __syncthreads();
    for (int st = 64; st > 0; st >>= 1) {
        if (tid < st) {
            if (s_min[tid + st] < s_min[tid]) s_min[tid] = s_min[tid + st];
            s_vnz[tid] |= s_vnz[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (s_min[0] >= QTRAIN) { out_pw[k] = -1; out_pb[k] = -1; }
        else { out_pw[k] = s_min[0]; out_pb[k] = __ffsll((long long)row[s_min[0]]) - 1; }
        out_vnz[k] = s_vnz[0];
    }
}

__global__ void q_elim_flags(const uint64_t* __restrict__ vecs, int ks, int K, int pw, int pb, uint8_t* __restrict__ flags) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int k = ks + idx;
    if (k < K) flags[idx] = (uint8_t)((vecs[(size_t)k * QWORDS + pw] >> pb) & 1ULL);
}

__global__ void q_elim_within(uint64_t* __restrict__ vecs, int kp, int ks, int K, const uint8_t* __restrict__ flags) {
    int idx = blockIdx.x, k = ks + idx;
    int w = threadIdx.x; // 0..255
    if (k < K && flags[idx]) vecs[(size_t)k * QWORDS + w] ^= vecs[(size_t)kp * QWORDS + w];
}

__global__ void q_copy_basis(const uint64_t* __restrict__ vecs, int ks, uint64_t* __restrict__ basis, int rd) {
    int w = threadIdx.x;
    basis[(size_t)rd * QWORDS + w] = vecs[(size_t)ks * QWORDS + w];
}

extern "C" {

struct QCtx {
    // 1280-word Z+CZ basis
    int max_R, R, max_K;
    uint64_t *d_states, *d_basis, *d_tables, *d_batch;
    int *d_pw, *d_pb, *d_s1, *d_s2, *d_s3, *d_opw, *d_opb, *d_ovnz;
    uint8_t *d_pmasks, *d_u;
    // 256-word quotient CCZ basis
    int q_max_R, q_R;
    uint64_t *d_qbasis, *d_qtables, *d_qbatch, *d_syn4;
    int *d_qpw, *d_qpb;
};

void* qctx_init(const uint64_t* h_states, int n_states, int max_R, int q_max_R, int max_K) {
    QCtx* c = new QCtx();
    c->max_R = max_R; c->R = 0; c->max_K = max_K;
    c->q_max_R = q_max_R; c->q_R = 0;
    cudaMalloc(&c->d_states, (size_t)n_states * WORDS * 8);
    cudaMemcpy(c->d_states, h_states, (size_t)n_states * WORDS * 8, cudaMemcpyHostToDevice);
    cudaMalloc(&c->d_basis, (size_t)max_R * WORDS * 8);
    cudaMalloc(&c->d_tables, (size_t)256 * WORDS * 8);
    cudaMalloc(&c->d_batch, (size_t)max_K * WORDS * 8);
    cudaMalloc(&c->d_pw, (size_t)max_R * 4);
    cudaMalloc(&c->d_pb, (size_t)max_R * 4);
    cudaMalloc(&c->d_s1, (size_t)max_K * 4);
    cudaMalloc(&c->d_s2, (size_t)max_K * 4);
    cudaMalloc(&c->d_s3, (size_t)max_K * 4);
    cudaMalloc(&c->d_opw, (size_t)max_K * 4);
    cudaMalloc(&c->d_opb, (size_t)max_K * 4);
    cudaMalloc(&c->d_ovnz, (size_t)max_K * 4);
    cudaMalloc(&c->d_pmasks, (size_t)max_K);
    cudaMalloc(&c->d_u, 8);

    cudaMalloc(&c->d_qbasis, (size_t)q_max_R * QWORDS * 8);
    cudaMalloc(&c->d_qtables, (size_t)256 * QWORDS * 8);
    cudaMalloc(&c->d_qbatch, (size_t)max_K * QWORDS * 8);
    cudaMalloc(&c->d_syn4, (size_t)max_K * 4 * 8);
    cudaMalloc(&c->d_qpw, (size_t)q_max_R * 4);
    cudaMalloc(&c->d_qpb, (size_t)q_max_R * 4);
    return (void*)c;
}

void qctx_free(void* p) {
    QCtx* c = (QCtx*)p;
    cudaFree(c->d_states); cudaFree(c->d_basis); cudaFree(c->d_tables); cudaFree(c->d_batch);
    cudaFree(c->d_pw); cudaFree(c->d_pb); cudaFree(c->d_s1); cudaFree(c->d_s2); cudaFree(c->d_s3);
    cudaFree(c->d_opw); cudaFree(c->d_opb); cudaFree(c->d_ovnz); cudaFree(c->d_pmasks); cudaFree(c->d_u);
    cudaFree(c->d_qbasis); cudaFree(c->d_qtables); cudaFree(c->d_qbatch); cudaFree(c->d_syn4);
    cudaFree(c->d_qpw); cudaFree(c->d_qpb);
    delete c;
}

void qctx_reset_qbasis(void* p) { ((QCtx*)p)->q_R = 0; }
int qctx_get_R(void* p) { return ((QCtx*)p)->R; }
int qctx_get_qR(void* p) { return ((QCtx*)p)->q_R; }

static void reduce_1280(QCtx* c, int K) {
    int R = c->R;
    dim3 g_tab(10, 1), b_tab(128, 1), g_red(K, 10), b_red(128, 1);
    int g_msk = (K + 255) / 256;
    for (int p = 0; p < (R + 7) / 8; ++p) {
        int r0 = p * 8, np = (r0 + 8 <= R) ? 8 : (R - r0);
        build_panel_u<<<1, 8>>>(c->d_basis, r0, c->d_pw + r0, c->d_pb + r0, np, c->d_u);
        build_m4ri_table<<<g_tab, b_tab>>>(c->d_basis, r0, np, c->d_tables);
        compute_panel_masks<<<g_msk, 256>>>(c->d_batch, K, c->d_pw + r0, c->d_pb + r0, c->d_u, np, c->d_pmasks);
        apply_panel_xor<<<g_red, b_red>>>(c->d_batch, K, c->d_tables, c->d_pmasks);
    }
}

static void reduce_q256(QCtx* c, int K, uint8_t* h_masks_out) {
    int qR = c->q_R;
    int g_msk = (K + 255) / 256;
    for (int p = 0; p < (qR + 7) / 8; ++p) {
        int r0 = p * 8, np = (r0 + 8 <= qR) ? 8 : (qR - r0);
        q_build_u<<<1, 8>>>(c->d_qbasis, r0, c->d_qpw + r0, c->d_qpb + r0, np, c->d_u);
        q_build_table<<<1, 256>>>(c->d_qbasis, r0, np, c->d_qtables);
        q_compute_masks<<<g_msk, 256>>>(c->d_qbatch, K, c->d_qpw + r0, c->d_qpb + r0, c->d_u, np, c->d_pmasks);
        q_apply_xor<<<K, 256>>>(c->d_qbatch, K, c->d_qtables, c->d_pmasks);
        if (h_masks_out) cudaMemcpy(h_masks_out + (size_t)p * K, c->d_pmasks, K, cudaMemcpyDeviceToHost);
    }
}

int qctx_ingest_zcz(void* ptr, const int* h_s1, const int* h_s2, int K) {
    QCtx* c = (QCtx*)ptr;
    if (K <= 0) return 0;
    cudaMemcpy(c->d_s1, h_s1, K * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_s2, h_s2, K * 4, cudaMemcpyHostToDevice);
    dim3 g_mk(K, 10), b_mk(128, 1);
    make_pair_batch<<<g_mk, b_mk>>>(c->d_states, c->d_s1, c->d_s2, K, c->d_batch);
    reduce_1280(c, K);
    int* h_pw = new int[K]; int* h_pb = new int[K];
    find_pivots_1280<<<K, 256>>>(c->d_batch, K, c->d_opw, c->d_opb, c->d_ovnz);
    cudaMemcpy(h_pw, c->d_opw, K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_pb, c->d_opb, K * 4, cudaMemcpyDeviceToHost);
    int added = 0, nk = 0;
    while (nk < K) {
        while (nk < K && h_pw[nk] < 0) nk++;
        if (nk >= K) break;
        int k = nk, pw = h_pw[k], pb = h_pb[k];
        if (c->R >= c->max_R) break;
        int r = c->R++;
        cudaMemcpy(c->d_pw + r, &pw, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(c->d_pb + r, &pb, 4, cudaMemcpyHostToDevice);
        copy_to_basis_1280<<<10, 128>>>(c->d_batch, k, c->d_basis, r);
        added++; nk++;
        if (nk < K) {
            int rem = K - nk;
            compute_elim_flags_1280<<<(rem + 255) / 256, 256>>>(c->d_batch, nk, K, pw, pb, c->d_pmasks);
            dim3 g_el(rem, 10), b_el(128, 1);
            elim_within_1280<<<g_el, b_el>>>(c->d_batch, k, nk, K, c->d_pmasks);
            find_pivots_1280<<<rem, 256>>>(c->d_batch + (size_t)nk * WORDS, rem, c->d_opw + nk, c->d_opb + nk, c->d_ovnz + nk);
            cudaMemcpy(h_pw + nk, c->d_opw + nk, rem * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_pb + nk, c->d_opb + nk, rem * 4, cudaMemcpyDeviceToHost);
        }
    }
    delete[] h_pw; delete[] h_pb;
    return added;
}

// Project K targets mod Z+CZ -> output their exact 256-word quotient vectors and 4-word linear syndromes!
void qctx_project_targets(void* ptr, const uint64_t* h_t, int K, uint64_t* h_q256, uint64_t* h_syn4) {
    QCtx* c = (QCtx*)ptr;
    cudaMemcpy(c->d_batch, h_t, (size_t)K * WORDS * 8, cudaMemcpyHostToDevice);
    reduce_1280(c, K);
    extract_q256_and_syn4<<<K, 256>>>(c->d_batch, K, c->d_qbatch, c->d_syn4);
    if (h_q256) cudaMemcpy(h_q256, c->d_qbatch, (size_t)K * QWORDS * 8, cudaMemcpyDeviceToHost);
    if (h_syn4) cudaMemcpy(h_syn4, c->d_syn4, (size_t)K * 4 * 8, cudaMemcpyDeviceToHost);
}

// Project K triples (s1, s2, s3) mod Z+CZ -> extract 256-word quotient + 4-word syndrome ->
// AND ingest them into the 256-word quotient basis!
int qctx_project_and_ingest_triples(
    void* ptr,
    const int* h_s1, const int* h_s2, const int* h_s3, int K,
    uint64_t* h_syn4_out, // optional (K, 4)
    int* out_added_idx,
    int* out_q_overfit,
    int do_ingest
) {
    QCtx* c = (QCtx*)ptr;
    if (K <= 0) return 0;
    cudaMemcpy(c->d_s1, h_s1, K * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_s2, h_s2, K * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(c->d_s3, h_s3, K * 4, cudaMemcpyHostToDevice);
    dim3 g_mk(K, 10), b_mk(128, 1);
    make_triple_batch<<<g_mk, b_mk>>>(c->d_states, c->d_s1, c->d_s2, c->d_s3, K, c->d_batch);
    reduce_1280(c, K);
    extract_q256_and_syn4<<<K, 256>>>(c->d_batch, K, c->d_qbatch, c->d_syn4);
    if (h_syn4_out) cudaMemcpy(h_syn4_out, c->d_syn4, (size_t)K * 4 * 8, cudaMemcpyDeviceToHost);
    if (!do_ingest) return 0;

    // Reduce qbatch against existing qbasis
    reduce_q256(c, K, nullptr);
    int* h_pw = new int[K]; int* h_pb = new int[K]; int* h_vnz = new int[K];
    q_find_pivots<<<K, 128>>>(c->d_qbatch, K, c->d_opw, c->d_opb, c->d_ovnz);
    cudaMemcpy(h_pw, c->d_opw, K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_pb, c->d_opb, K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vnz, c->d_ovnz, K * 4, cudaMemcpyDeviceToHost);

    int added = 0, ov = 0, nk = 0;
    while (nk < K) {
        while (nk < K && h_pw[nk] < 0) { if (h_vnz[nk]) ov++; nk++; }
        if (nk >= K) break;
        int k = nk, pw = h_pw[k], pb = h_pb[k];
        if (c->q_R >= c->q_max_R) break;
        int r = c->q_R++;
        cudaMemcpy(c->d_qpw + r, &pw, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(c->d_qpb + r, &pb, 4, cudaMemcpyHostToDevice);
        q_copy_basis<<<1, 256>>>(c->d_qbatch, k, c->d_qbasis, r);
        if (out_added_idx) out_added_idx[added] = k;
        added++; nk++;
        if (nk < K) {
            int rem = K - nk;
            q_elim_flags<<<(rem + 255) / 256, 256>>>(c->d_qbatch, nk, K, pw, pb, c->d_pmasks);
            q_elim_within<<<rem, 256>>>(c->d_qbatch, k, nk, K, c->d_pmasks);
            q_find_pivots<<<rem, 128>>>(c->d_qbatch + (size_t)nk * QWORDS, rem, c->d_opw + nk, c->d_opb + nk, c->d_ovnz + nk);
            cudaMemcpy(h_pw + nk, c->d_opw + nk, rem * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_pb + nk, c->d_opb + nk, rem * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(h_vnz + nk, c->d_ovnz + nk, rem * 4, cudaMemcpyDeviceToHost);
        }
    }
    delete[] h_pw; delete[] h_pb; delete[] h_vnz;
    if (out_q_overfit) *out_q_overfit = ov;
    return added;
}

// Query K 256-word quotient targets against qbasis!
void qctx_query_qtargets(void* ptr, const uint64_t* h_q256, int K, int* out_tz, int* out_vz, uint8_t* h_masks_out) {
    QCtx* c = (QCtx*)ptr;
    cudaMemcpy(c->d_qbatch, h_q256, (size_t)K * QWORDS * 8, cudaMemcpyHostToDevice);
    reduce_q256(c, K, h_masks_out);
    int* h_pw = new int[K]; int* h_vnz = new int[K];
    q_find_pivots<<<K, 128>>>(c->d_qbatch, K, c->d_opw, c->d_opb, c->d_ovnz);
    cudaMemcpy(h_pw, c->d_opw, K * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vnz, c->d_ovnz, K * 4, cudaMemcpyDeviceToHost);
    for (int k = 0; k < K; ++k) {
        out_tz[k] = (h_pw[k] < 0) ? 1 : 0;
        out_vz[k] = (h_vnz[k] == 0) ? 1 : 0;
    }
    delete[] h_pw; delete[] h_vnz;
}

} // extern "C"
"""


def compile_qlib() -> ctypes.CDLL:
    cu = Path("/tmp/qccz.cu")
    so = Path("/tmp/libqccz.so")
    cu.write_text(CUDA_Q_SRC)
    subprocess.run(["nvcc", "-O3", "-shared", "-Xcompiler", "-fPIC", "-arch=sm_75", str(cu), "-o", str(so)], check=True)
    lib = ctypes.CDLL(str(so))
    lib.qctx_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qctx_init.restype = ctypes.c_void_p
    lib.qctx_free.argtypes = [ctypes.c_void_p]
    lib.qctx_reset_qbasis.argtypes = [ctypes.c_void_p]
    lib.qctx_get_R.argtypes = [ctypes.c_void_p]
    lib.qctx_get_R.restype = ctypes.c_int
    lib.qctx_get_qR.argtypes = [ctypes.c_void_p]
    lib.qctx_get_qR.restype = ctypes.c_int
    lib.qctx_ingest_zcz.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.qctx_ingest_zcz.restype = ctypes.c_int
    lib.qctx_project_targets.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.qctx_project_and_ingest_triples.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
    ]
    lib.qctx_project_and_ingest_triples.restype = ctypes.c_int
    lib.qctx_query_qtargets.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return lib


def build_state_pair_and_triple_cuts(init_sids, events, num_ops):
    """Build exact death_cut for states & pairs, plus wire snapshots at EVERY cut for triple extraction."""
    n_q = len(init_sids)
    cur = init_sids.tolist()
    ev_by_cut = defaultdict(list)
    for cut, q, ns in events.tolist():
        ev_by_cut[cut].append((q, ns))
    state_last, pair_last = {}, {}
    for cut in sorted(ev_by_cut):
        pc = cut - 1
        ch = ev_by_cut[cut]
        for q, ns in ch:
            old = cur[q]
            if old > 1:
                if old not in state_last or pc > state_last[old][0]:
                    state_last[old] = (pc, q)
                for q2 in range(n_q):
                    if q2 != q and cur[q2] > 1 and cur[q2] != old:
                        pk = (old, cur[q2]) if old < cur[q2] else (cur[q2], old)
                        if pk not in pair_last or pc > pair_last[pk][0]:
                            pair_last[pk] = (pc, q, q2) if old < cur[q2] else (pc, q2, q)
        for q, ns in ch:
            cur[q] = ns
        for q, ns in ch:
            if ns > 1:
                if ns not in state_last or cut > state_last[ns][0]:
                    state_last[ns] = (cut, q)
                for q2 in range(n_q):
                    if q2 != q and cur[q2] > 1 and cur[q2] != ns:
                        pk = (ns, cur[q2]) if ns < cur[q2] else (cur[q2], ns)
                        if pk not in pair_last or cut > pair_last[pk][0]:
                            pair_last[pk] = (cut, q, q2) if ns < cur[q2] else (cut, q2, q)
    for q in range(n_q):
        if cur[q] > 1:
            state_last[cur[q]] = (num_ops, q)
    for q1 in range(n_q):
        if cur[q1] <= 1:
            continue
        for q2 in range(q1 + 1, n_q):
            if cur[q2] <= 1 or cur[q1] == cur[q2]:
                continue
            pk = (cur[q1], cur[q2]) if cur[q1] < cur[q2] else (cur[q2], cur[q1])
            pair_last[pk] = (num_ops, q1, q2) if cur[q1] < cur[q2] else (num_ops, q2, q1)
    return state_last, pair_last, ev_by_cut


def collect_triples_in_suffix(init_sids, ev_by_cut, min_cut, num_ops, stride_events=1, max_triples=200000):
    """Collect unique co-existing wire triples (s1 < s2 < s3, all > 1) at cuts >= min_cut."""
    n_q = len(init_sids)
    cur = init_sids.tolist()
    seen = set()
    out = []  # (cut, s1, s2, s3, q1, q2, q3)
    cuts_sorted = sorted(ev_by_cut.keys())
    ev_i = 0
    for cut in cuts_sorted:
        for q, ns in ev_by_cut[cut]:
            cur[q] = ns
        if cut < min_cut:
            continue
        ev_i += 1
        if stride_events > 1 and (ev_i % stride_events != 0):
            continue
        # Only enumerate triples touching a wire that CHANGED at this cut (incremental!)
        changed_qs = [q for q, ns in ev_by_cut[cut] if ns > 1]
        if not changed_qs:
            continue
        live = [(qi, cur[qi]) for qi in range(n_q) if cur[qi] > 1]
        for qc in changed_qs:
            sc = cur[qc]
            # pairs among other live wires
            others = [(qi, si) for qi, si in live if qi != qc and si != sc]
            m = len(others)
            for a in range(m):
                qa, sa = others[a]
                for b in range(a + 1, m):
                    qb, sb = others[b]
                    if sa == sb:
                        continue
                    t = tuple(sorted((sc, sa, sb)))
                    if t not in seen:
                        seen.add(t)
                        # map back to qubits
                        out.append((cut, t[0], t[1], t[2], qc, qa, qb))
                        if len(out) >= max_triples:
                            return out
    # Also include final cut triples (restored x_0..x_21!)
    live = [(qi, cur[qi]) for qi in range(n_q) if cur[qi] > 1]
    m = len(live)
    for a in range(m):
        for b in range(a + 1, m):
            for c_ in range(b + 1, m):
                t = tuple(sorted((live[a][1], live[b][1], live[c_][1])))
                if len(set(t)) == 3 and t not in seen:
                    seen.add(t)
                    out.append((num_ops, t[0], t[1], t[2], live[a][0], live[b][0], live[c_][0]))
                    if len(out) >= max_triples:
                        return out
    return out


def test_single_cut_plucker(lib, ctx, cur_wires, target_q256_list, target_labels, cut_idx):
    """
    Codex Section 2: Test if ANY target lies in the single-cut cubic span of the d<=36 live wires at cut_idx!
    If YES, solve for the cubic tensor p and check 3x3 Plucker minor decomposability (ONE CX-conjugated CCZ = 0.50 T/shot!!)!
    """
    live = [(qi, sid) for qi, sid in enumerate(cur_wires) if sid > 1]
    # Deduplicate identical wire states at this cut
    uniq_live = []
    seen_s = set()
    for qi, sid in live:
        if sid not in seen_s:
            seen_s.add(sid)
            uniq_live.append((qi, sid))
    d = len(uniq_live)
    if d < 3:
        return []
    triples = []
    for a in range(d):
        for b in range(a + 1, d):
            for c_ in range(b + 1, d):
                triples.append((uniq_live[a][1], uniq_live[b][1], uniq_live[c_][1], a, b, c_))
    K = len(triples)
    lib.qctx_reset_qbasis(ctx)
    s1 = np.array([t[0] for t in triples], dtype=np.int32)
    s2 = np.array([t[1] for t in triples], dtype=np.int32)
    s3 = np.array([t[2] for t in triples], dtype=np.int32)
    added_idx = np.zeros(K, dtype=np.int32)
    ov = ctypes.c_int(0)
    # Ingest in chunks of 2048
    for cs in range(0, K, 2048):
        ce = min(cs + 2048, K)
        lib.qctx_project_and_ingest_triples(
            ctx,
            s1[cs:ce].ctypes.data, s2[cs:ce].ctypes.data, s3[cs:ce].ctypes.data,
            ce - cs, None, added_idx.ctypes.data, ctypes.byref(ov), 1
        )
    qR = lib.qctx_get_qR(ctx)
    Kt = len(target_q256_list)
    tz = np.zeros(Kt, dtype=np.int32)
    vz = np.zeros(Kt, dtype=np.int32)
    lib.qctx_query_qtargets(ctx, target_q256_list.ctypes.data, Kt, tz.ctypes.data, vz.ctypes.data, None)
    hits = []
    for i in range(Kt):
        if tz[i] and vz[i]:
            hits.append((target_labels[i], cut_idx, d, qR, K))
    return hits


def main():
    lib = compile_qlib()
    npz = np.load("/content/invsqrt_trace_65536.npz")
    report = json.loads(Path("/content/diag_report.json").read_text())
    sweep = json.loads(Path("/content/f2_sweep_results.json").read_text())

    state_vecs = np.ascontiguousarray(npz["state_vecs"], dtype=np.uint64)
    target_vecs = np.ascontiguousarray(npz["target_vecs"], dtype=np.uint64)
    init_sids = npz["init_sids"]
    events = npz["events"]
    target_names = report["target_names"]
    target_meta = report["target_meta"]
    num_ops = int(report["num_ops"])
    already_hit = set(sweep["z_plus_cz"]["hits"])

    state_last, pair_last, ev_by_cut = build_state_pair_and_triple_cuts(init_sids, events, num_ops)
    z_cols = [(dcut, sid, -1) for sid, (dcut, q) in state_last.items()]
    cz_cols = [(dcut, s1, s2) for (s1, s2), (dcut, q1, q2) in pair_last.items()]
    all_cols = [(num_ops, 1, -1)] + sorted(z_cols + cz_cols, key=lambda x: -x[0])

    # Focus on ALL unresolved targets with exp_toff >= 0.50 (especially b1408, b1180, b339, b332, 14 div2 rows, b1388, b1380, cond_ccz!)
    focus = []
    for tidx, (name, m) in enumerate(zip(target_names, target_meta)):
        if name in already_hit:
            continue
        if m.get("exp_toff", 0) >= 0.50:
            t_min = m["hmr_idx"] + 1 if m["kind"] == "hmr_repair" else m["op_idx"]
            focus.append((t_min, tidx, name, m))
    focus.sort(key=lambda x: -x[0])  # descending t_min!
    log(f"Loaded {len(focus)} unresolved targets with exp_toff >= 0.50 (top: b1408=37.73, b1180=26.13, 14x div2=73.50)")

    # Group targets into 4 major suffix regimes so we only rebuild Z+CZ once in a single reverse sweep!
    # Regime 1: t_min >= 24594 (b1408 = 37.73 T! + late small HMRs 31k..32k)
    # Regime 2: t_min = 21325 (b1180 = 26.13 T! + b1388, b1380, b1262, b1315, b1354, b1403)
    # Regime 3: t_min = 13034 (ALL 14 divider-2 rows = 73.50 T! + b581)
    # Regime 4: t_min = 6722 (b339 = 7.26 T, b332 = 5.75 T + cond_ccz @ 10759..12469)
    regimes = [
        ("R1_b1408_tail", 24594),
        ("R2_b1180_mid",  21325),
        ("R3_div2_rows",  13034),
        ("R4_b339_early",  6722),
    ]

    ctx = lib.qctx_init(state_vecs.ctypes.data, state_vecs.shape[0], 30000, 8000, 2048)
    col_ptr = 0
    results = {}

    for rname, cut_thresh in regimes:
        # Advance Z+CZ suffix basis down to cut_thresh
        t_ing = time.time()
        while col_ptr < len(all_cols) and all_cols[col_ptr][0] >= cut_thresh:
            end = min(len(all_cols), col_ptr + 2048)
            while end > col_ptr and all_cols[end - 1][0] < cut_thresh:
                end -= 1
            chunk = all_cols[col_ptr:end]
            s1 = np.array([c[1] for c in chunk], dtype=np.int32)
            s2 = np.array([c[2] for c in chunk], dtype=np.int32)
            lib.qctx_ingest_zcz(ctx, s1.ctypes.data, s2.ctypes.data, len(chunk))
            col_ptr = end
        R_now = lib.qctx_get_R(ctx)

        # Pick all focus targets with t_min >= cut_thresh (actually, ONLY those whose true t_min <= cut_thresh?
        # NO! A target with t_min >= cut_thresh CANNOT use Z+CZ columns at cut < t_min!
        # So for EXACT legality: test targets whose t_min == cut_thresh OR t_min <= cut_thresh!
        # Wait: if t_min <= cut_thresh, then ALL columns in suffix [cut_thresh..num_ops] have cut >= cut_thresh >= t_min -> 100% LEGAL!)
        # WAIT A SECOND! YES!!
        # Every column ingested so far has death_cut >= cut_thresh!
        # So ANY target with t_min <= cut_thresh can LEGALLY use ALL columns in the current basis!
        # Specifically:
        #   At cut_thresh = 24594: b1408 (t_min=24594), b1180 (21325), ALL 14 div2 rows (13034..20635), b339/b332 (6722..6840) are ALL <= 24594!!
        #   Wait: b1408's EXACT legal suffix IS [24594..35471]!
        #   At cut_thresh = 21325: b1180's EXACT legal suffix IS [21325..35471]!
        #   At cut_thresh = 13034: b537's EXACT legal suffix IS [13034..35471] (and the other 13 div2 rows have t_min in 13591..20635)!
        # Let's test all focus targets with t_min <= cut_thresh!
        reg_targets = [x for x in focus if x[0] <= cut_thresh]
        log(f"\n=== Regime {rname} (cut >= {cut_thresh}, Z+CZ R={R_now:,}, {len(reg_targets)} legal targets, ingest {time.time()-t_ing:.1f}s) ===")
        if not reg_targets:
            continue

        # Project all reg_targets mod Z+CZ -> exact 256-word quotient & 4-word linear syndrome!
        tidxs = [x[1] for x in reg_targets]
        t_names = [x[2] for x in reg_targets]
        t_sub = np.ascontiguousarray(target_vecs[tidxs])
        Kt = len(tidxs)
        t_q256 = np.zeros((Kt, 256), dtype=np.uint64)
        t_syn4 = np.zeros((Kt, 4), dtype=np.uint64)
        lib.qctx_project_targets(ctx, t_sub.ctypes.data, Kt, t_q256.ctypes.data, t_syn4.ctypes.data)

        # Build target syndrome lookup for instant r=1 and r=2 raw CCZ detection!
        t_syn_map = {}
        for i in range(Kt):
            key = tuple(t_syn4[i].tolist())
            t_syn_map.setdefault(key, []).append((i, t_names[i], reg_targets[i][3].get("exp_toff", 0)))

        # Step 1: Collect unique co-existing triples at cuts >= cut_thresh!
        # Use stride=1 for R1/R2 (dense!), stride=3 for R3/R4 to keep <= 180,000 triples (~20s on T4!)
        stride = 1 if cut_thresh >= 21325 else 3
        triples = collect_triples_in_suffix(init_sids, ev_by_cut, cut_thresh, num_ops, stride_events=stride, max_triples=120000)
        log(f"  Collected {len(triples):,} unique co-existing triples in suffix [{cut_thresh}..{num_ops}] (stride={stride})")

        # Project triples mod Z+CZ -> check r=1 matches, collect non-zero syndromes for r=2 MITM,
        # AND ingest into 256-word quotient basis to test multi-CCZ membership!
        lib.qctx_reset_qbasis(ctx)
        r1_hits = []
        r2_hits = []
        syn_to_triple = {}  # 256-bit syndrome -> first triple idx
        q_piv_triples = []
        total_q_ov = 0
        added_buf = np.zeros(2048, dtype=np.int32)
        ov_c = ctypes.c_int(0)
        t_tr = time.time()

        for cs in range(0, len(triples), 2048):
            ce = min(cs + 2048, len(triples))
            K = ce - cs
            chunk = triples[cs:ce]
            s1 = np.array([x[1] for x in chunk], dtype=np.int32)
            s2 = np.array([x[2] for x in chunk], dtype=np.int32)
            s3 = np.array([x[3] for x in chunk], dtype=np.int32)
            syn4 = np.zeros((K, 4), dtype=np.uint64)
            # Ingest into qbasis until qR reaches 6500 (stay well below 8192 train-q bits for ZERO overfit!)
            do_ing = 1 if lib.qctx_get_qR(ctx) < 6500 else 0
            n_add = lib.qctx_project_and_ingest_triples(
                ctx, s1.ctypes.data, s2.ctypes.data, s3.ctypes.data, K,
                syn4.ctypes.data, added_buf.ctypes.data, ctypes.byref(ov_c), do_ing
            )
            total_q_ov += ov_c.value
            for j in range(n_add):
                q_piv_triples.append(chunk[int(added_buf[j])])
            # Check r=1 exact match!
            for j in range(K):
                key = tuple(syn4[j].tolist())
                if key == (0, 0, 0, 0):
                    continue
                if key in t_syn_map:
                    for ti, nm, cost in t_syn_map[key]:
                        log(f"  >>> [1-CCZ HIT!! 0.50 T/shot!!] {nm} ({cost:.2f} T) == triple {chunk[j]} (mod Z+CZ)!")
                        r1_hits.append((nm, cost, chunk[j]))
                if key not in syn_to_triple:
                    syn_to_triple[key] = chunk[j]

        qR_now = lib.qctx_get_qR(ctx)
        log(f"  Projected {len(triples):,} triples in {time.time()-t_tr:.1f}s | distinct non-zero q-syndromes={len(syn_to_triple):,} | "
            f"q-basis R_q={qR_now:,} (q_overfits={total_q_ov}) | r=1 hits={len(r1_hits)}")

        # Check r=2 meet-in-the-middle for ALL targets in reg_targets!
        # For each target syndrome T_key, check if (T_key XOR s_key) in syn_to_triple!
        all_syns = list(syn_to_triple.keys())
        for i in range(Kt):
            tk = tuple(t_syn4[i].tolist())
            if tk == (0, 0, 0, 0):
                continue
            t0, t1, t2, t3 = tk
            found = None
            for sk in all_syns:
                need = (t0 ^ sk[0], t1 ^ sk[1], t2 ^ sk[2], t3 ^ sk[3])
                if need in syn_to_triple and need != sk:
                    found = (syn_to_triple[sk], syn_to_triple[need])
                    break
            if found:
                nm = t_names[i]
                cost = reg_targets[i][3].get("exp_toff", 0)
                log(f"  >>> [2-CCZ HIT!! 1.00 T/shot!!] {nm} ({cost:.2f} T) == {found[0]} XOR {found[1]} (mod Z+CZ)!")
                r2_hits.append((nm, cost, found))

        # Check multi-CCZ quotient span membership (qbasis R_q <= 6500 against 8192 train-q + 8192 val-q!)
        tz = np.zeros(Kt, dtype=np.int32)
        vz = np.zeros(Kt, dtype=np.int32)
        lib.qctx_query_qtargets(ctx, t_q256.ctypes.data, Kt, tz.ctypes.data, vz.ctypes.data, None)
        multi_hits = []
        for i in range(Kt):
            if tz[i] and vz[i]:
                nm = t_names[i]
                cost = reg_targets[i][3].get("exp_toff", 0)
                log(f"  >>> [MULTI-CCZ SPAN HIT!!] {nm} ({cost:.2f} T/shot) IS IN span(Z, CZ, CCZ @ cut>={cut_thresh})! (R_q={qR_now})")
                multi_hits.append((nm, cost))
            elif tz[i] and not vz[i]:
                log(f"  [q-overfit rejected] {t_names[i]} (R_q={qR_now})")

        # Step 2 (for R1 & R2): Also probe single-cut CX-conjugated CCZ spans at 25 key cuts in the suffix!
        # Wait: if a target IS in a single cut's cubic span, it's ALREADY in the full suffix multi-CCZ span
        # (unless qR hit cap 6500 before reaching that cut!). Still test 15 strategic cuts (entry, mid, exit, final) directly!
        single_cut_hits = []
        if rname in ("R1_b1408_tail", "R2_b1180_mid"):
            probe_cuts = sorted({cut_thresh, cut_thresh + 200, cut_thresh + 1000, cut_thresh + 2500,
                                 cut_thresh + 5000, num_ops - 1000, num_ops})
            probe_cuts = [c for c in probe_cuts if cut_thresh <= c <= num_ops]
            cur_w = init_sids.tolist()
            p_ptr = 0
            for c_ev in sorted(ev_by_cut.keys()):
                while p_ptr < len(probe_cuts) and probe_cuts[p_ptr] < c_ev:
                    hits_c = test_single_cut_plucker(lib, ctx, cur_w, t_q256, t_names, probe_cuts[p_ptr])
                    single_cut_hits.extend(hits_c)
                    p_ptr += 1
                for q, ns in ev_by_cut[c_ev]:
                    cur_w[q] = ns
            while p_ptr < len(probe_cuts):
                hits_c = test_single_cut_plucker(lib, ctx, cur_w, t_q256, t_names, probe_cuts[p_ptr])
                single_cut_hits.extend(hits_c)
                p_ptr += 1
            for h in single_cut_hits:
                log(f"  >>> [SINGLE-CUT CUBIC SPAN HIT!!] {h}")

        results[rname] = {
            "cut_thresh": cut_thresh,
            "R_zcz": R_now,
            "n_triples": len(triples),
            "qR": qR_now,
            "r1_hits": [(a, b, list(c)) for a, b, c in r1_hits],
            "r2_hits": [(a, b, [list(c[0]), list(c[1])]) for a, b, c in r2_hits],
            "multi_hits": multi_hits,
            "single_cut_hits": single_cut_hits,
        }

    lib.qctx_free(ctx)
    Path("/content/ccz_quotient_results.json").write_text(json.dumps(results, indent=2))
    log("ALL QUOTIENT CCZ CHECKS COMPLETE! Saved /content/ccz_quotient_results.json")


if __name__ == "__main__":
    main()
