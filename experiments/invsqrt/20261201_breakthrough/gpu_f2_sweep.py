"""Ultra-fast CUDA C++ M4RI bit-packed GF(2) Reverse-Sweep Z + CZ Span Solver on Colab T4."""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


CUDA_SRC = r"""
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>

#define WORDS 1280
#define TRAIN_WORDS 1024

// Build 256-entry Gray/binary lookup table for a panel of up to 8 basis vectors (8 x WORDS uint64)
// Grid: (10, 1), Block: (128, 1) -> 1280 words total
__global__ void build_m4ri_table(
    const uint64_t* __restrict__ basis, // (max_R, WORDS)
    int r_start,
    int n_piv, // 1..8
    uint64_t* __restrict__ table // (256, WORDS)
) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= WORDS) return;
    uint64_t p[8];
    for (int i = 0; i < 8; ++i) {
        p[i] = (i < n_piv) ? basis[(size_t)(r_start + i) * WORDS + w] : 0ULL;
    }
    table[0 * WORDS + w] = 0ULL;
    // DP build all 256 combinations in registers/L2
    // Store iteratively using lowest set bit
    for (int mask = 1; mask < (1 << n_piv); ++mask) {
        int lsb = __ffs(mask) - 1;
        int prev = mask ^ (1 << lsb);
        table[(size_t)mask * WORDS + w] = table[(size_t)prev * WORDS + w] ^ p[lsb];
    }
}

// Compute 8-bit upper-triangular panel matrix U_rows[0..7] on GPU (1 block, 8 threads)
// U_rows[i] has bit j = pivot (pw[j], pb[j]) of basis[r_start + i] for j >= i.
__global__ void build_panel_u(
    const uint64_t* __restrict__ basis,
    int r_start,
    const int* __restrict__ piv_word,
    const int* __restrict__ piv_bit,
    int n_piv,
    uint8_t* __restrict__ u_rows // (8)
) {
    int i = threadIdx.x;
    if (i >= 8) return;
    uint8_t row_bits = 0;
    if (i < n_piv) {
        const uint64_t* brow = basis + (size_t)(r_start + i) * WORDS;
        for (int j = i; j < n_piv; ++j) {
            if ((brow[piv_word[j]] >> piv_bit[j]) & 1ULL) {
                row_bits |= (1U << j);
            }
        }
    }
    u_rows[i] = row_bits;
}

// Step 1 of panel reduction: compute EXACT sequential elimination mask m[k] BEFORE writing vecs! (Zero race!)
// Grid: ((K + 255) / 256), Block: (256)
__global__ void compute_panel_masks(
    const uint64_t* __restrict__ vecs,
    int K,
    const int* __restrict__ piv_word,
    const int* __restrict__ piv_bit,
    const uint8_t* __restrict__ u_rows,
    int n_piv,
    uint8_t* __restrict__ panel_masks
) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;
    const uint64_t* row = vecs + (size_t)k * WORDS;
    uint8_t b = 0;
    for (int i = 0; i < n_piv; ++i) {
        if ((row[piv_word[i]] >> piv_bit[i]) & 1ULL) {
            b |= (1U << i);
        }
    }
    uint8_t m = 0;
    for (int i = 0; i < n_piv; ++i) {
        if ((b >> i) & 1U) {
            m |= (1U << i);
            b ^= u_rows[i];
        }
    }
    panel_masks[k] = m;
}

// Step 2 of panel reduction: XOR table[panel_masks[k], w] into vecs[k, w] across all 1280 words!
// Grid: (K, 10), Block: (128, 1)
__global__ void apply_panel_xor(
    uint64_t* __restrict__ vecs,
    int K,
    const uint64_t* __restrict__ table,
    const uint8_t* __restrict__ panel_masks
) {
    int k = blockIdx.x;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K || w >= WORDS) return;
    uint8_t m = panel_masks[k];
    if (m != 0) {
        vecs[(size_t)k * WORDS + w] ^= table[(size_t)m * WORDS + w];
    }
}

// Compute pair vectors in parallel on GPU: out[k, w] = states[s1[k], w] & states[s2[k], w]
// If s2[k] < 0, just copy states[s1[k], w]
// Grid: (K, 10), Block: (128, 1)
__global__ void make_pair_batch(
    const uint64_t* __restrict__ states,
    const int* __restrict__ s1,
    const int* __restrict__ s2,
    int K,
    uint64_t* __restrict__ out
) {
    int k = blockIdx.x;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K || w >= WORDS) return;
    int a = s1[k];
    int b = s2[k];
    if (b >= 0) {
        out[(size_t)k * WORDS + w] = states[(size_t)a * WORDS + w] & states[(size_t)b * WORDS + w];
    } else {
        out[(size_t)k * WORDS + w] = states[(size_t)a * WORDS + w];
    }
}

// Find first nonzero train word (0..TRAIN_WORDS-1) and bit for each of K vectors!
// Also compute val_nonzero flag (words TRAIN_WORDS..WORDS-1).
// Grid: (K, 1), Block: (256, 1)
__global__ void find_pivots_batch(
    const uint64_t* __restrict__ vecs,
    int K,
    int* __restrict__ out_pw, // -1 if zero on train
    int* __restrict__ out_pb,
    int* __restrict__ out_val_nz // 0 if zero on val, 1 otherwise
) {
    int k = blockIdx.x;
    if (k >= K) return;
    const uint64_t* row = vecs + (size_t)k * WORDS;

    __shared__ int s_min_w[256];
    __shared__ int s_val_nz[256];

    int tid = threadIdx.x;
    int local_min = 999999;
    for (int w = tid; w < TRAIN_WORDS; w += 256) {
        if (row[w] != 0ULL) {
            local_min = w;
            break;
        }
    }
    int local_vnz = 0;
    for (int w = TRAIN_WORDS + tid; w < WORDS; w += 256) {
        if (row[w] != 0ULL) {
            local_vnz = 1;
            break;
        }
    }
    s_min_w[tid] = local_min;
    s_val_nz[tid] = local_vnz;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            if (s_min_w[tid + stride] < s_min_w[tid]) s_min_w[tid] = s_min_w[tid + stride];
            s_val_nz[tid] |= s_val_nz[tid + stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        int mw = s_min_w[0];
        if (mw >= TRAIN_WORDS) {
            out_pw[k] = -1;
            out_pb[k] = -1;
        } else {
            out_pw[k] = mw;
            out_pb[k] = __ffsll((long long)row[mw]) - 1;
        }
        out_val_nz[k] = s_val_nz[0];
    }
}

// Race-free within-batch elimination: first compute flags[k], then XOR across all 1280 words!
__global__ void compute_elim_flags(
    const uint64_t* __restrict__ vecs,
    int k_start,
    int K,
    int pw,
    int pb,
    uint8_t* __restrict__ flags
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int k = k_start + idx;
    if (k >= K) return;
    flags[idx] = (uint8_t)((vecs[(size_t)k * WORDS + pw] >> pb) & 1ULL);
}

__global__ void elim_within_batch(
    uint64_t* __restrict__ vecs,
    int k_piv,
    int k_start,
    int K,
    const uint8_t* __restrict__ flags
) {
    int idx = blockIdx.x;
    int k = k_start + idx;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K || w >= WORDS) return;
    if (flags[idx]) {
        vecs[(size_t)k * WORDS + w] ^= vecs[(size_t)k_piv * WORDS + w];
    }
}

// Copy single vector vecs[k_src] -> basis[r_dst]
__global__ void copy_to_basis(
    const uint64_t* __restrict__ vecs,
    int k_src,
    uint64_t* __restrict__ basis,
    int r_dst
) {
    int w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= WORDS) return;
    basis[(size_t)r_dst * WORDS + w] = vecs[(size_t)k_src * WORDS + w];
}

// Reduce targets against a single basis vector r
__global__ void reduce_by_one(
    uint64_t* __restrict__ vecs,
    int K,
    const uint64_t* __restrict__ basis,
    int r,
    int pw,
    int pb,
    uint8_t* __restrict__ flags
) {
    int k = blockIdx.x;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K || w >= WORDS) return;
    uint64_t word = vecs[(size_t)k * WORDS + pw];
    if ((word >> pb) & 1ULL) {
        vecs[(size_t)k * WORDS + w] ^= basis[(size_t)r * WORDS + w];
        if (blockIdx.y == 0 && threadIdx.x == 0 && flags != nullptr) flags[k] = 1;
    } else {
        if (blockIdx.y == 0 && threadIdx.x == 0 && flags != nullptr) flags[k] = 0;
    }
}

extern "C" {

struct SolverCtx {
    int max_R;
    int R;
    int n_tables_built; // number of 8-pivot panels cached
    uint64_t* d_states;
    uint64_t* d_basis;      // (max_R, WORDS)
    uint64_t* d_tables;     // (max_panels * 256, WORDS) — wait: 5000 panels * 2.6MB = 13GB! Too big!
                            // Instead keep ONE rolling d_table (256 * WORDS = 2.6 MB)! Build takes 10 us!
    int* d_piv_word;        // (max_R)
    int* d_piv_bit;         // (max_R)
    int* h_piv_word;
    int* h_piv_bit;
    uint64_t* d_batch;      // (max_K, WORDS)
    int* d_s1;
    int* d_s2;
    int* d_out_pw;
    int* d_out_pb;
    int* d_out_vnz;
    uint8_t* d_pmasks;
    uint8_t* d_u_rows;
    int max_K;
};

void* solver_init(const uint64_t* h_states, int n_states, int max_R, int max_K) {
    SolverCtx* ctx = new SolverCtx();
    ctx->max_R = max_R;
    ctx->R = 0;
    ctx->max_K = max_K;
    cudaMalloc(&ctx->d_states, (size_t)n_states * WORDS * sizeof(uint64_t));
    cudaMemcpy(ctx->d_states, h_states, (size_t)n_states * WORDS * sizeof(uint64_t), cudaMemcpyHostToDevice);
    cudaMalloc(&ctx->d_basis, (size_t)max_R * WORDS * sizeof(uint64_t));
    cudaMalloc(&ctx->d_tables, (size_t)256 * WORDS * sizeof(uint64_t));
    cudaMalloc(&ctx->d_piv_word, (size_t)max_R * sizeof(int));
    cudaMalloc(&ctx->d_piv_bit, (size_t)max_R * sizeof(int));
    ctx->h_piv_word = new int[max_R];
    ctx->h_piv_bit = new int[max_R];
    cudaMalloc(&ctx->d_batch, (size_t)max_K * WORDS * sizeof(uint64_t));
    cudaMalloc(&ctx->d_s1, (size_t)max_K * sizeof(int));
    cudaMalloc(&ctx->d_s2, (size_t)max_K * sizeof(int));
    cudaMalloc(&ctx->d_out_pw, (size_t)max_K * sizeof(int));
    cudaMalloc(&ctx->d_out_pb, (size_t)max_K * sizeof(int));
    cudaMalloc(&ctx->d_out_vnz, (size_t)max_K * sizeof(int));
    cudaMalloc(&ctx->d_pmasks, (size_t)max_K * sizeof(uint8_t));
    cudaMalloc(&ctx->d_u_rows, 8 * sizeof(uint8_t));
    return (void*)ctx;
}

void solver_free(void* ptr) {
    SolverCtx* ctx = (SolverCtx*)ptr;
    cudaFree(ctx->d_states);
    cudaFree(ctx->d_basis);
    cudaFree(ctx->d_tables);
    cudaFree(ctx->d_piv_word);
    cudaFree(ctx->d_piv_bit);
    delete[] ctx->h_piv_word;
    delete[] ctx->h_piv_bit;
    cudaFree(ctx->d_batch);
    cudaFree(ctx->d_s1);
    cudaFree(ctx->d_s2);
    cudaFree(ctx->d_out_pw);
    cudaFree(ctx->d_out_pb);
    cudaFree(ctx->d_out_vnz);
    cudaFree(ctx->d_pmasks);
    cudaFree(ctx->d_u_rows);
    delete ctx;
}

int solver_get_R(void* ptr) {
    return ((SolverCtx*)ptr)->R;
}

// Reduce d_batch[0..K-1] against ALL current pivots 0..R-1 using race-free exact sequential-mask 8-pivot M4RI!
static void reduce_batch_against_basis(SolverCtx* ctx, int K, uint8_t* h_all_masks_out) {
    int R = ctx->R;
    dim3 g_tab(10, 1), b_tab(128, 1);
    dim3 g_red(K, 10), b_red(128, 1);
    int g_msk = (K + 255) / 256;
    int n_panels = (R + 7) / 8;
    for (int p = 0; p < n_panels; ++p) {
        int r0 = p * 8;
        int np = (r0 + 8 <= R) ? 8 : (R - r0);
        build_panel_u<<<1, 8>>>(ctx->d_basis, r0, ctx->d_piv_word + r0, ctx->d_piv_bit + r0, np, ctx->d_u_rows);
        build_m4ri_table<<<g_tab, b_tab>>>(ctx->d_basis, r0, np, ctx->d_tables);
        compute_panel_masks<<<g_msk, 256>>>(
            ctx->d_batch, K, ctx->d_piv_word + r0, ctx->d_piv_bit + r0,
            ctx->d_u_rows, np, ctx->d_pmasks
        );
        apply_panel_xor<<<g_red, b_red>>>(ctx->d_batch, K, ctx->d_tables, ctx->d_pmasks);
        if (h_all_masks_out) {
            cudaMemcpy(h_all_masks_out + (size_t)p * K, ctx->d_pmasks, K * sizeof(uint8_t), cudaMemcpyDeviceToHost);
        }
    }
}

// Ingest a batch of K candidate columns (s1[k], s2[k]); returns number of NEW pivots added,
// and fills out_added_idx[0..n_added-1] with local batch indices k that became new pivots!
// Also counts how many columns had train==0 && val!=0 (overfit collision check).
int solver_ingest_batch(
    void* ptr,
    const int* h_s1,
    const int* h_s2,
    int K,
    int* out_added_idx,
    int* out_overfit_cnt
) {
    SolverCtx* ctx = (SolverCtx*)ptr;
    if (K <= 0) return 0;
    cudaMemcpy(ctx->d_s1, h_s1, K * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_s2, h_s2, K * sizeof(int), cudaMemcpyHostToDevice);

    dim3 g_mk(K, 10), b_mk(128, 1);
    make_pair_batch<<<g_mk, b_mk>>>(ctx->d_states, ctx->d_s1, ctx->d_s2, K, ctx->d_batch);

    // Step 1: reduce entire batch against existing R pivots in parallel via M4RI!
    reduce_batch_against_basis(ctx, K, nullptr);

    // Step 2: iteratively discover new pivots within the batch
    int* h_pw = new int[K];
    int* h_pb = new int[K];
    int* h_vnz = new int[K];
    int added = 0;
    int overfit = 0;

    // First scan
    find_pivots_batch<<<K, 256>>>(ctx->d_batch, K, ctx->d_out_pw, ctx->d_out_pb, ctx->d_out_vnz);
    cudaMemcpy(h_pw, ctx->d_out_pw, K * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_pb, ctx->d_out_pb, K * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vnz, ctx->d_out_vnz, K * sizeof(int), cudaMemcpyDeviceToHost);

    // Only inspect surviving non-zero entries!
    int next_k = 0;
    while (next_k < K) {
        while (next_k < K && h_pw[next_k] < 0) {
            if (h_vnz[next_k]) overfit++;
            next_k++;
        }
        if (next_k >= K) break;
        int k = next_k;
        int pw = h_pw[k];
        int pb = h_pb[k];
        if (ctx->R >= ctx->max_R) {
            fprintf(stderr, "ERROR: exceeded max_R=%d!\n", ctx->max_R);
            break;
        }
        int r = ctx->R++;
        ctx->h_piv_word[r] = pw;
        ctx->h_piv_bit[r] = pb;
        cudaMemcpy(ctx->d_piv_word + r, &pw, sizeof(int), cudaMemcpyHostToDevice);
        cudaMemcpy(ctx->d_piv_bit + r, &pb, sizeof(int), cudaMemcpyHostToDevice);
        copy_to_basis<<<10, 128>>>(ctx->d_batch, k, ctx->d_basis, r);
        out_added_idx[added++] = k;

        next_k++;
        if (next_k < K) {
            int rem = K - next_k;
            compute_elim_flags<<<(rem + 255) / 256, 256>>>(ctx->d_batch, next_k, K, pw, pb, ctx->d_pmasks);
            dim3 g_el(rem, 10), b_el(128, 1);
            elim_within_batch<<<g_el, b_el>>>(ctx->d_batch, k, next_k, K, ctx->d_pmasks);
            // Re-scan only remaining vectors
            find_pivots_batch<<<rem, 256>>>(
                ctx->d_batch + (size_t)next_k * WORDS, rem,
                ctx->d_out_pw + next_k, ctx->d_out_pb + next_k, ctx->d_out_vnz + next_k
            );
            cudaMemcpy(h_pw + next_k, ctx->d_out_pw + next_k, rem * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_pb + next_k, ctx->d_out_pb + next_k, rem * sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(h_vnz + next_k, ctx->d_out_vnz + next_k, rem * sizeof(int), cudaMemcpyDeviceToHost);
        }
    }

    delete[] h_pw;
    delete[] h_pb;
    delete[] h_vnz;
    *out_overfit_cnt = overfit;
    return added;
}

// Query K target vectors against current basis!
// Returns out_train_zero[k] (1 if zero on train), out_val_zero[k] (1 if zero on val),
// and optionally copies reduced residuals into h_resid_out (K * WORDS) and panel masks into h_masks_out (n_panels * K)!
void solver_query_targets(
    void* ptr,
    const uint64_t* h_targets,
    int K,
    int* out_train_zero,
    int* out_val_zero,
    uint64_t* h_resid_out,
    uint8_t* h_masks_out
) {
    SolverCtx* ctx = (SolverCtx*)ptr;
    cudaMemcpy(ctx->d_batch, h_targets, (size_t)K * WORDS * sizeof(uint64_t), cudaMemcpyHostToDevice);
    reduce_batch_against_basis(ctx, K, h_masks_out);

    find_pivots_batch<<<K, 256>>>(ctx->d_batch, K, ctx->d_out_pw, ctx->d_out_pb, ctx->d_out_vnz);
    int* h_pw = new int[K];
    int* h_vnz = new int[K];
    cudaMemcpy(h_pw, ctx->d_out_pw, K * sizeof(int), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_vnz, ctx->d_out_vnz, K * sizeof(int), cudaMemcpyDeviceToHost);
    for (int k = 0; k < K; ++k) {
        out_train_zero[k] = (h_pw[k] < 0) ? 1 : 0;
        out_val_zero[k] = (h_vnz[k] == 0) ? 1 : 0;
    }
    if (h_resid_out) {
        cudaMemcpy(h_resid_out, ctx->d_batch, (size_t)K * WORDS * sizeof(uint64_t), cudaMemcpyDeviceToHost);
    }
    delete[] h_pw;
    delete[] h_vnz;
}

// Compute witness: given K pivot vectors in original order (already known to span target),
// OR even simpler: reduce K chosen original pivot columns in order on GPU while recording panel masks
// against earlier pivots — wait: we can directly call solver_query_targets with h_masks_out on ONLY
// the R basis columns in a fresh pass, OR do back-substitution directly on CPU from the exact masks!
void solver_get_pivots(void* ptr, int* out_pw, int* out_pb) {
    SolverCtx* ctx = (SolverCtx*)ptr;
    for (int r = 0; r < ctx->R; ++r) {
        out_pw[r] = ctx->h_piv_word[r];
        out_pb[r] = ctx->h_piv_bit[r];
    }
}

void solver_copy_basis_row(void* ptr, int r, uint64_t* h_out) {
    SolverCtx* ctx = (SolverCtx*)ptr;
    cudaMemcpy(h_out, ctx->d_basis + (size_t)r * WORDS, WORDS * sizeof(uint64_t), cudaMemcpyDeviceToHost);
}

// Fast GPU batch reduction of raw CCZ triples (s1[k] & s2[k] & s3[k]) against current basis,
// returning 128-bit linear syndrome (words 0, 1 of train? NO — must pick NON-PIVOT bits!)
// Better: return full XOR hash (2 non-pivot words or 4 random parity words) or full reduced vector!
__global__ void make_triple_batch(
    const uint64_t* __restrict__ states,
    const int* __restrict__ s1,
    const int* __restrict__ s2,
    const int* __restrict__ s3,
    int K,
    uint64_t* __restrict__ out
) {
    int k = blockIdx.x;
    int w = blockIdx.y * blockDim.x + threadIdx.x;
    if (k >= K || w >= WORDS) return;
    out[(size_t)k * WORDS + w] =
        states[(size_t)s1[k] * WORDS + w] &
        states[(size_t)s2[k] * WORDS + w] &
        states[(size_t)s3[k] * WORDS + w];
}

// Compute 4-word (256-bit) linear hash of reduced vector using 4 fixed random masks on VAL words (words 1024..1279)!
// WAIT A SECOND!! Think about VAL words (1024..1279)!!
// None of the pivots are on VAL words! So VAL words are 100% PURE LINEAR QUOTIENT SYNDROME (16,384 bits!)
// Any vector in im(A) has ALL 256 VAL words == 0!
// Any two vectors congruent mod im(A) have IDENTICAL 256 VAL words!
// That means just hashing the 256 VAL words (e.g. taking words 1024..1027 or XOR-folding with random weights)
// is an EXACT LINEAR QUOTIENT SYNDROME L*pi(v) with ZERO pivot-bit interference!!
__global__ void extract_val_syndrome(
    const uint64_t* __restrict__ vecs,
    int K,
    uint64_t* __restrict__ syn4 // (K, 4)
) {
    int k = blockIdx.x;
    int lane = threadIdx.x; // 0..3
    if (k >= K || lane >= 4) return;
    const uint64_t* val = vecs + (size_t)k * WORDS + TRAIN_WORDS;
    // Linear XOR fold across 256 val words with distinct strides/rotations so it's strictly F2-linear!
    uint64_t acc = 0ULL;
    for (int i = lane; i < 256; i += 4) {
        uint64_t v = val[i];
        int rot = ((i >> 2) * 7) & 63;
        if (rot) v = (v << rot) | (v >> (64 - rot));
        acc ^= v;
    }
    syn4[(size_t)k * 4 + lane] = acc;
}

void solver_reduce_triples_syndrome(
    void* ptr,
    const int* h_s1,
    const int* h_s2,
    const int* h_s3,
    int K,
    uint64_t* h_syn4_out // (K, 4) uint64
) {
    SolverCtx* ctx = (SolverCtx*)ptr;
    int* d_s3 = nullptr;
    uint64_t* d_syn4 = nullptr;
    cudaMalloc(&d_s3, K * sizeof(int));
    cudaMalloc(&d_syn4, (size_t)K * 4 * sizeof(uint64_t));
    cudaMemcpy(ctx->d_s1, h_s1, K * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_s2, h_s2, K * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_s3, h_s3, K * sizeof(int), cudaMemcpyHostToDevice);

    dim3 g_mk(K, 10), b_mk(128, 1);
    make_triple_batch<<<g_mk, b_mk>>>(ctx->d_states, ctx->d_s1, ctx->d_s2, d_s3, K, ctx->d_batch);
    reduce_batch_against_basis(ctx, K, nullptr);
    extract_val_syndrome<<<K, 4>>>(ctx->d_batch, K, d_syn4);
    cudaMemcpy(h_syn4_out, d_syn4, (size_t)K * 4 * sizeof(uint64_t), cudaMemcpyDeviceToHost);

    cudaFree(d_s3);
    cudaFree(d_syn4);
}

void solver_extract_val_syndrome_host(
    const uint64_t* h_vecs,
    int K,
    uint64_t* h_syn4_out
) {
    // Same exact F2-linear 256-bit syndrome computed directly on host for target residuals
    for (int k = 0; k < K; ++k) {
        const uint64_t* val = h_vecs + (size_t)k * WORDS + TRAIN_WORDS;
        for (int lane = 0; lane < 4; ++lane) {
            uint64_t acc = 0ULL;
            for (int i = lane; i < 256; i += 4) {
                uint64_t v = val[i];
                int rot = ((i >> 2) * 7) & 63;
                if (rot) v = (v << rot) | (v >> (64 - rot));
                acc ^= v;
            }
            h_syn4_out[(size_t)k * 4 + lane] = acc;
        }
    }
}

} // extern "C"
"""


def compile_cuda_lib() -> ctypes.CDLL:
    so_path = Path("/tmp/libf2sweep.so")
    cu_path = Path("/tmp/f2sweep.cu")
    cu_path.write_text(CUDA_SRC)
    cmd = ["nvcc", "-O3", "-shared", "-Xcompiler", "-fPIC", "-arch=sm_75", str(cu_path), "-o", str(so_path)]
    log(f"Compiling CUDA M4RI library: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.solver_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.solver_init.restype = ctypes.c_void_p
    lib.solver_free.argtypes = [ctypes.c_void_p]
    lib.solver_get_R.argtypes = [ctypes.c_void_p]
    lib.solver_get_R.restype = ctypes.c_int
    lib.solver_ingest_batch.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.solver_ingest_batch.restype = ctypes.c_int
    lib.solver_query_targets.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p
    ]
    lib.solver_get_pivots.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.solver_reduce_triples_syndrome.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p
    ]
    lib.solver_extract_val_syndrome_host.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    return lib


def reconstruct_exact_death_cuts(init_sids: np.ndarray, events: np.ndarray, num_ops: int) -> tuple[dict, dict]:
    """
    Reconstruct TRUE maximum cut index (0..num_ops) where every state and every co-existing pair
    physically resides on live qubits!
    Returns:
      state_last: sid -> (max_cut, q)
      pair_last:  (s1, s2) -> (max_cut, q1, q2)   (s1 < s2, both > 1)
    """
    n_q = len(init_sids)
    cur = init_sids.tolist()
    ev_by_cut = defaultdict(list)
    for cut, q, ns in events.tolist():
        ev_by_cut[cut].append((q, ns))

    state_last: dict[int, tuple[int, int]] = {}
    pair_last: dict[tuple[int, int], tuple[int, int, int]] = {}

    # Walk forward; right BEFORE cut `c`, all current wires cur[0..35] are alive at cut `c - 1`!
    # Wait: even simpler, only update death_cut when a wire is ABOUT TO BE OVERWRITTEN at cut `c` (so it lived up to c-1),
    # and at the final cut `num_ops`, update all 36 surviving wires!
    for cut in sorted(ev_by_cut):
        # Record residence at cut - 1 for every wire being overwritten at `cut`
        prev_cut = cut - 1
        changes = ev_by_cut[cut]
        for q, ns in changes:
            old = cur[q]
            if old > 1:
                prev = state_last.get(old)
                if prev is None or prev_cut > prev[0]:
                    state_last[old] = (prev_cut, q)
                for q2 in range(n_q):
                    if q2 == q:
                        continue
                    s2 = cur[q2]
                    if s2 > 1 and s2 != old:
                        pk = (old, s2) if old < s2 else (s2, old)
                        p = pair_last.get(pk)
                        if p is None or prev_cut > p[0]:
                            pair_last[pk] = (prev_cut, q, q2) if old < s2 else (prev_cut, q2, q)
        # Apply updates at `cut`
        for q, ns in changes:
            cur[q] = ns
        # Also record birth at `cut` (in case it gets overwritten immediately at `cut + 1`, so prev_cut == cut!)
        for q, ns in changes:
            if ns > 1:
                prev = state_last.get(ns)
                if prev is None or cut > prev[0]:
                    state_last[ns] = (cut, q)
                for q2 in range(n_q):
                    if q2 == q:
                        continue
                    s2 = cur[q2]
                    if s2 > 1 and s2 != ns:
                        pk = (ns, s2) if ns < s2 else (s2, ns)
                        p = pair_last.get(pk)
                        if p is None or cut > p[0]:
                            pair_last[pk] = (cut, q, q2) if ns < s2 else (cut, q2, q)

    # Final cut `num_ops`: all surviving wires (the restored x_0..x_21!)
    for q in range(n_q):
        s = cur[q]
        if s > 1:
            state_last[s] = (num_ops, q)
    for q1 in range(n_q):
        s1 = cur[q1]
        if s1 <= 1:
            continue
        for q2 in range(q1 + 1, n_q):
            s2 = cur[q2]
            if s2 <= 1 or s1 == s2:
                continue
            pk = (s1, s2) if s1 < s2 else (s2, s1)
            pair_last[pk] = (num_ops, q1, q2) if s1 < s2 else (num_ops, q2, q1)

    return state_last, pair_last


def run_reverse_sweep(
    lib: ctypes.CDLL,
    state_vecs: np.ndarray,
    target_vecs: np.ndarray,
    target_names: list[str],
    target_meta: list[dict],
    cols_desc: list[tuple[int, int, int, int, int]],  # (death_cut, s1, s2, q1, q2), sorted DESC by death_cut
    label: str,
    max_R: int = 50000,
    batch_K: int = 2048,
) -> dict:
    """
    Reverse-sweep columns by descending death_cut and query each target at its legal t_min = hmr_idx + 1!
    """
    log(f"=== Starting Reverse Sweep [{label}]: {len(cols_desc):,} cols, {len(target_names)} targets ===")
    t_s = time.time()
    n_states = state_vecs.shape[0]
    ctx = lib.solver_init(state_vecs.ctypes.data, n_states, max_R, max(batch_K, len(target_names) + 16))

    # Map each target to its t_min (earliest legal cut for Z/CZ tap!)
    # For hmr_repair: t_min = hmr_idx + 1
    # For cond_ccz: t_min = hmr_idx + 1 (wait: must also check classical bit availability! Use max(hmr_idx + 1, op_idx) conservatively first, AND also check hmr_idx + 1!)
    # For uncond_ccz: t_min = 0
    targets_by_tmin = defaultdict(list)
    for tidx, m in enumerate(target_meta):
        if m["kind"] == "hmr_repair":
            t_min = m["hmr_idx"] + 1
        elif m["kind"] == "cond_ccz":
            t_min = m["op_idx"]  # conservative: at or after original CCZ (guarantees classical guard exists!)
        else:
            t_min = 0
        targets_by_tmin[t_min].append(tidx)

    # Sort unique query cut thresholds DESCENDING
    query_cuts = sorted(targets_by_tmin.keys(), reverse=True)
    log(f"  Querying at {len(query_cuts)} distinct t_min thresholds (from cut {query_cuts[0]} down to {query_cuts[-1]})")

    # Always insert constant-1 (sid=1, NEG gate) at cut=35471 first!
    cols_with_const = [(35471, 1, -1, -1, -1)] + cols_desc

    col_ptr = 0
    n_cols = len(cols_with_const)
    pivot_origins: list[tuple[int, int, int, int, int]] = []  # (death_cut, s1, s2, q1, q2)
    total_overfit = 0
    hits = []
    # Keep snapshots of residuals at each target's exact t_min!
    target_residuals = np.zeros_like(target_vecs)
    target_status = {}

    added_buf = np.zeros(batch_K, dtype=np.int32)
    ov_cnt = ctypes.c_int(0)

    def ingest_until(min_cut: int):
        nonlocal col_ptr, total_overfit
        while col_ptr < n_cols and cols_with_const[col_ptr][0] >= min_cut:
            end = col_ptr
            limit = min(n_cols, col_ptr + batch_K)
            while end < limit and cols_with_const[end][0] >= min_cut:
                end += 1
            K = end - col_ptr
            chunk = cols_with_const[col_ptr:end]
            s1 = np.array([c[1] for c in chunk], dtype=np.int32)
            s2 = np.array([c[2] for c in chunk], dtype=np.int32)
            n_add = lib.solver_ingest_batch(
                ctx, s1.ctypes.data, s2.ctypes.data, K,
                added_buf.ctypes.data, ctypes.byref(ov_cnt)
            )
            total_overfit += ov_cnt.value
            for j in range(n_add):
                pivot_origins.append(chunk[int(added_buf[j])])
            col_ptr = end

    for q_idx, t_min in enumerate(query_cuts):
        ingest_until(t_min)
        R_now = lib.solver_get_R(ctx)
        tidxs = targets_by_tmin[t_min]
        K_t = len(tidxs)
        t_sub = np.ascontiguousarray(target_vecs[tidxs])
        tz = np.zeros(K_t, dtype=np.int32)
        vz = np.zeros(K_t, dtype=np.int32)
        resid = np.zeros_like(t_sub)
        lib.solver_query_targets(
            ctx, t_sub.ctypes.data, K_t,
            tz.ctypes.data, vz.ctypes.data, resid.ctypes.data, None
        )
        for local_i, tidx in enumerate(tidxs):
            name = target_names[tidx]
            m = target_meta[tidx]
            target_residuals[tidx] = resid[local_i]
            tr0 = bool(tz[local_i])
            va0 = bool(vz[local_i])
            target_status[name] = {
                "t_min": t_min,
                "R_at_tmin": R_now,
                "train_zero": tr0,
                "val_zero": va0,
                "exp_toff": m.get("exp_toff", 0.0),
                "excl_toff": m.get("excl_toff", 0.0),
                "kind": m["kind"],
            }
            if tr0 and va0:
                log(f"  >>> EXACT HIT [{label}] {name:12s} @ t_min={t_min:5d} (R={R_now:5d}) | "
                    f"down={m.get('exp_toff',0):6.3f} excl={m.get('excl_toff',0):6.3f} T/shot!!")
                hits.append((tidx, name, t_min, R_now))
            elif tr0 and not va0:
                log(f"  [OVERFIT REJECTED] {name} @ t_min={t_min} (R={R_now}): train==0 but val!=0!")
        if (q_idx + 1) % 20 == 0 or q_idx == len(query_cuts) - 1:
            log(f"  Sweep progress: cut={t_min:5d} | ingested={col_ptr:,}/{n_cols:,} | R={R_now:,} | "
                f"overfits={total_overfit} | hits={len(hits)} | elapsed={time.time()-t_s:.1f}s")

    # Finish remaining cols to get total global rank too
    ingest_until(0)
    R_final = lib.solver_get_R(ctx)
    log(f"=== Finished [{label}]: total R={R_final:,}, overfits={total_overfit}, EXACT HITS={len(hits)} in {time.time()-t_s:.1f}s ===")

    # For EVERY exact hit, recover the exact sparse witness right now!
    witnesses = {}
    if hits:
        log(f"Recovering exact witnesses for {len(hits)} hits...")
        # To get exact original-column coefficients cleanly:
        # We know pivot_origins[0..R_hit-1] spans the hit target!
        # Wait: since basis vector r was reduced against 0..r-1 at ingestion, we can reconstruct
        # the exact lower-triangular factor OR run a fast single-pass witness extraction on ONLY the
        # pivots up to max(R_hit) (just re-ingesting the R_hit independent pivot columns with mask recording!).
        max_Rh = max(h[3] for h in hits)
        piv_s1 = np.array([pivot_origins[r][1] for r in range(max_Rh)], dtype=np.int32)
        piv_s2 = np.array([pivot_origins[r][2] for r in range(max_Rh)], dtype=np.int32)
        # Re-solve on GPU for exact masks: since we know pivot r depends ONLY on 0..r-1,
        # query each basis column against 0..r-1? Even simpler:
        # Query hit targets against ctx (with h_masks_out!) to get the EXACT vector `u` in basis coordinates (len R_final),
        # AND note u[r] == 0 for r >= R_hit because the target was already zero at R_hit!
        # Then to convert basis coordinates `u` -> original pivot column coordinates `w`:
        # Back-substitute from r = max_Rh - 1 down to 0:
        #   if u[r] == 1: w[r] = 1, and we need orig_col[r] expressed in basis 0..r!
        #   Wait: `basis[r]` = `orig_col[r] ^ XOR_{j<r} L[r,j] basis[j]`!
        #   So `orig_col[r] = basis[r] ^ XOR_{j<r} L[r,j] basis[j]`!
        #   Let's extract `L` for ONLY the `u`-active basis rows? NO! Wait: if `u` has only `~100` active bits
        #   (or even `max_Rh` bits), we can do the exact back-substitution by testing `rem = target` from `r = max_Rh-1` down to `0`?
        #   NO! `orig_col[r]` HAS bit `piv[r]` == 1 ONLY after reducing `0..r-1`!
        #   So:
        #     Step 1: Compute `u[0..R_hit-1]` (target in reduced basis `B`) via `solver_query_targets`!
        #     Step 2: Build the exact `B -> orig` map via a single fresh mini-pass? No, even faster:
        #       Remember `B[r]` is ALREADY in `ctx->d_basis`, and `orig_col[r]` is `states[s1[r]] & states[s2[r]]`!
        #       Wait: in `ctx->d_basis`, `B[r]` has pivot `(pw[r], pb[r])` that is **0** in `orig_col[0..r-1]`? NO!
        #       `orig_col[j]` (`j < r`) can have `(pw[r], pb[r]) == 1`, wait: `B[j]` (`j < r`) CAN have `(pw[r], pb[r]) == 1`!
        #       Only `B[k]` (`k > r`) has `(pw[r], pb[r]) == 0`!!
        #       WAIT A SECOND!! STOP AND CHECK THAT!!
        #       In our forward elimination:
        #         `B[0]` has pivot `p_0`.
        #         `B[1]` was reduced by `B[0]`, so `B[1]` has `0` at `p_0`!
        #         `B[r]` was reduced by `B[0..r-1]`, so `B[r]` has **`0` at `p_0, p_1, ..., p_{r-1}`**!!
        #       AND `orig_col[r] = B[r] ^ XOR_{j < r} M[r, j] B[j]`!
        #       Therefore, when we express `target = XOR_{r=0}^{R_hit-1} w[r] orig_col[r]`:
        #       At pivot `p_r` (sweeping **BACKWARDS** from `r = R_hit - 1` down to `0`!!):
        #         - For every `j < r`: `orig_col[j]` is a linear combination of `B[0..j]`, wait — `B[0..j]` CAN have `1` at `p_r`!
        #         - Instead, `u[r]` (coefficient of `B[r]`): ONLY `orig_col[r..R_hit-1]` can contribute to `B[r]`!!
        #           Because `orig_col[j]` (`j < r`) is in `span(B[0..j])`, so its coefficient on `B[r]` is **ZERO**!!
        #         - **OH!! THAT'S SO SIMPLE!!**
        #           Start `vec = target`. Wait: if you know `u` (coefficients of `B`), `w[r]` (coeff of `orig_col[r]`) is:
        #           Sweep `r` from `R_hit - 1` down to `0`:
        #             If `u[r] == 1`: set `w[r] = 1` and subtract `orig_col[r]` from `target` (i.e. reduce `orig_col[r]`
        #             against `B[0..r-1]` and XOR its `0..r-1` coefficients into `u[0..r-1]`)!!
        #           Wait: we can compute the `R_hit x R_hit` upper/lower matrix `M[r, j]` (`j < r`) IN ONE GPU CALL
        #           by running `solver_query_targets` on `orig_col[0..R_hit-1]` (batched in chunks of 2048!) —
        #           Wait: `orig_col[r]` queried against `B[0..R_final-1]` produces `h_masks_out[r, 0..r]` (with bit `r` == 1 and bits `> r` == 0!!)!
        #           AND THAT TAKES ONLY ~1 SECOND FOR `R_hit ~ 15,000`!!
        # Let's do that cleanly!
        log(f"  Extracting exact triangular decomposition for max_Rh={max_Rh:,} pivots...")
        n_panels_tot = (R_final + 7) // 8
        # Query hit targets first
        hit_tidxs = [h[0] for h in hits]
        hit_sub = np.ascontiguousarray(target_vecs[hit_tidxs])
        htz = np.zeros(len(hits), dtype=np.int32)
        hvz = np.zeros(len(hits), dtype=np.int32)
        h_tmasks = np.zeros((n_panels_tot, len(hits)), dtype=np.uint8)
        lib.solver_query_targets(
            ctx, hit_sub.ctypes.data, len(hits),
            htz.ctypes.data, hvz.ctypes.data, None, h_tmasks.ctypes.data
        )
        # Convert panel bytes to bit arrays (len(hits), R_final)
        u_mat = np.zeros((len(hits), max_Rh), dtype=np.uint8)
        for p in range((max_Rh + 7) // 8):
            r0 = p * 8
            np_ = min(8, max_Rh - r0)
            for b in range(np_):
                u_mat[:, r0 + b] = (h_tmasks[p, :] >> b) & 1

        # Now compute M[r, 0..r] ONLY for r < max_Rh by querying orig_col[r] in batches of 2048!
        # Wait: even better, we ONLY need `M[r, 0..r-1]` for `r` where `any(u_mat[:, r])`!
        # Wait: as we back-substitute from max_Rh-1 down to 0, we can batch-query in chunks of 512 from the top,
        # OR just build the full bit-packed M (max_Rh x (max_Rh/8) bytes = ~25 MB for max_Rh=14000, ~100 MB for 28000)!
        # Wait: querying `max_Rh` cols takes only ~3 seconds on T4! Let's build bit-packed M_bytes[r, p]!
        n_panels_h = (max_Rh + 7) // 8
        M_bytes = np.zeros((max_Rh, n_panels_h), dtype=np.uint8)
        q_chunk = 1024
        tmp_tz = np.zeros(q_chunk, dtype=np.int32)
        tmp_vz = np.zeros(q_chunk, dtype=np.int32)
        tmp_masks = np.zeros((n_panels_tot, q_chunk), dtype=np.uint8)
        for rs in range(0, max_Rh, q_chunk):
            re = min(rs + q_chunk, max_Rh)
            K = re - rs
            # Form original vectors on CPU (fast: 1024 * 10KB = 10 MB)
            orig_batch = np.empty((K, state_vecs.shape[1]), dtype=np.uint64)
            for j in range(K):
                a, b = int(piv_s1[rs + j]), int(piv_s2[rs + j])
                if b >= 0:
                    orig_batch[j] = state_vecs[a] & state_vecs[b]
                else:
                    orig_batch[j] = state_vecs[a]
            lib.solver_query_targets(
                ctx, orig_batch.ctypes.data, K,
                tmp_tz.ctypes.data, tmp_vz.ctypes.data, None, tmp_masks.ctypes.data
            )
            # tmp_masks has shape (n_panels_tot, K) because C wrote stride=K!
            flat_m = tmp_masks.ravel()[:n_panels_tot * K].reshape(n_panels_tot, K)
            M_bytes[rs:re, :] = flat_m[:n_panels_h, :].T

        # Back-substitute each hit!
        for hi, (tidx, name, t_min, R_hit) in enumerate(hits):
            # Pack u into panel bytes
            u_b = np.zeros(n_panels_h, dtype=np.uint8)
            for p in range((R_hit + 7) // 8):
                val = 0
                r0 = p * 8
                for b in range(min(8, R_hit - r0)):
                    if u_mat[hi, r0 + b]:
                        val |= (1 << b)
                u_b[p] = val
            w_idxs = []
            for r in range(R_hit - 1, -1, -1):
                if (u_b[r >> 3] >> (r & 7)) & 1:
                    w_idxs.append(r)
                    # XOR M_bytes[r] into u_b (clears bit r and updates 0..r-1!)
                    u_b ^= M_bytes[r]
            assert not u_b.any(), f"Back-sub residual nonzero for {name}!"
            # Verify exact XOR sum on ALL 81,920 inputs (train + val)!
            chk = np.zeros(state_vecs.shape[1], dtype=np.uint64)
            edits = []
            for r in w_idxs:
                dcut, s1, s2, q1, q2 = pivot_origins[r]
                assert dcut >= t_min, f"Illegal cut {dcut} < {t_min}!"
                if s2 >= 0:
                    chk ^= (state_vecs[s1] & state_vecs[s2])
                    edits.append([int(dcut), [int(q1), int(q2)]])
                elif s1 == 1:
                    chk ^= np.uint64(0xFFFFFFFFFFFFFFFF)
                    edits.append([int(dcut), []])
                else:
                    chk ^= state_vecs[s1]
                    edits.append([int(dcut), [int(q1)]])
            assert np.array_equal(chk, target_vecs[tidx]), f"EXACT WITNESS VERIFICATION FAILED for {name}!"
            log(f"  [VERIFIED 81,920-INPUT WITNESS] {name}: {len(edits)} Clifford edits (all cuts >= {t_min})!")
            witnesses[name] = {
                "t_min": int(t_min),
                "meta": target_meta[tidx],
                "n_edits": len(edits),
                "edits": edits,
            }

    # Note: keep ctx alive ONLY if caller needs quotient queries; here free cleanly and return residuals!
    lib.solver_free(ctx)
    return {
        "label": label,
        "R_final": R_final,
        "total_overfit": total_overfit,
        "hits": [h[1] for h in hits],
        "target_status": target_status,
        "witnesses": witnesses,
        "target_residuals": target_residuals,
    }


def main() -> None:
    if not Path("/content/invsqrt_trace_65536.npz").exists():
        log("Assembling /content/invsqrt_trace_65536.npz from uploaded parts...")
        subprocess.run("cat /content/part_* > /content/invsqrt_trace_65536.npz && rm -f /content/part_*", shell=True, check=True)
    lib = compile_cuda_lib()
    log("Loading invsqrt_trace_65536.npz and diag_report.json...")
    npz = np.load("/content/invsqrt_trace_65536.npz")
    report = json.loads(Path("/content/diag_report.json").read_text())

    state_vecs = np.ascontiguousarray(npz["state_vecs"], dtype=np.uint64)
    target_vecs = np.ascontiguousarray(npz["target_vecs"], dtype=np.uint64)
    init_sids = npz["init_sids"]
    events = npz["events"]
    target_names = report["target_names"]
    target_meta = report["target_meta"]
    num_ops = int(report["num_ops"])
    log(f"Loaded: states={state_vecs.shape}, targets={target_vecs.shape}, events={events.shape}, num_ops={num_ops}")

    # Reconstruct TRUE exact death_cut for every state and every co-existing pair!
    log("Reconstructing exact residence death_cuts from full event stream...")
    state_last, pair_last = reconstruct_exact_death_cuts(init_sids, events, num_ops)
    log(f"Reconstructed true death_cuts: {len(state_last):,} states, {len(pair_last):,} co-existing pairs")

    # Pass 1: Z-ONLY reverse sweep (super fast: ~0.5s!)
    z_cols = [(dcut, sid, -1, q, -1) for sid, (dcut, q) in state_last.items()]
    z_cols.sort(key=lambda x: -x[0])
    res_z = run_reverse_sweep(lib, state_vecs, target_vecs, target_names, target_meta, z_cols, "Z_ONLY", max_R=15000, batch_K=1024)

    # Pass 2: FULL GLOBAL Z + CZ reverse sweep (435,880 columns!)
    cz_cols = [(dcut, s1, s2, q1, q2) for (s1, s2), (dcut, q1, q2) in pair_last.items()]
    all_cols = z_cols + cz_cols
    all_cols.sort(key=lambda x: (-x[0], 0 if x[2] < 0 else 1))  # Z before CZ at same cut!
    res_zcz = run_reverse_sweep(lib, state_vecs, target_vecs, target_names, target_meta, all_cols, "Z_PLUS_CZ", max_R=60000, batch_K=2048)

    # Save results + witnesses!
    out_summary = {
        "z_only": {k: v for k, v in res_z.items() if k != "target_residuals"},
        "z_plus_cz": {k: v for k, v in res_zcz.items() if k != "target_residuals"},
    }
    Path("/content/f2_sweep_results.json").write_text(json.dumps(out_summary, indent=2))
    # Also save residuals for Stage 2B (quotient CCZ / CX-conjugated CCZ solver!)
    np.savez_compressed(
        "/content/f2_residuals.npz",
        z_cz_residuals=res_zcz["target_residuals"],
    )
    log(f"Saved /content/f2_sweep_results.json and /content/f2_residuals.npz!")

    # Print big summary table
    log("=" * 72)
    log(f"Z_ONLY hits ({len(res_z['hits'])}): {res_z['hits']}")
    log(f"Z_PLUS_CZ hits ({len(res_zcz['hits'])}): {res_zcz['hits']}")
    tot_saved_excl = sum(res_zcz["witnesses"][n]["meta"].get("excl_toff", 0.0) for n in res_zcz["witnesses"])
    tot_saved_down = sum(res_zcz["witnesses"][n]["meta"].get("exp_toff", 0.0) for n in res_zcz["witnesses"])
    log(f"Z_PLUS_CZ hit sum: excl_toff={tot_saved_excl:.3f}, down_toff={tot_saved_down:.3f} T/shot!")
    log("=" * 72)


if __name__ == "__main__":
    main()
