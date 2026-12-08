#!/usr/bin/env python3
"""Phase 2 Diag Kernel 3 (qingyu1232): 7-bit Quantization Cliff Lab.
Tests 3 discrete methods on (9, 111, 48) and (9, 127, 45):
  (a) Adaptive Energy/Huffman tree_edges vs Balanced Binary Tree
  (b) Alternating Exact Block-VarPro (Q_r^T D_r Q_r) + Exact Rank-2 +-1,+-2 Discrete Sweeps
  (c) Temperature-annealed 4-grid-point categorical relaxation + VarPro + Rank-2 polish.
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import glob
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)

COMP_CANDS = glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True)
assert COMP_CANDS, "Cannot find dfthcsos verifier in /kaggle/input"
VER_ROOT = str(Path(COMP_CANDS[0]).resolve().parents[1])
if VER_ROOT not in sys.path:
    sys.path.insert(0, VER_ROOT)

from dfthcsos.scoreinfra import dfthc_math, reference

OUT = Path("/kaggle/working")


def build_problem():
    t0 = time.time()
    ref = reference.load_reference(reference.check_fcidump())
    shifts = reference.load_fixed_shifts()
    N = int(ref["orbitals"])
    S = np.asarray(dfthc_math.symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    oei = np.asarray(ref["oei"], dtype=np.float64)
    tei = np.asarray(ref["tei"], dtype=np.float64)
    h1_thc = oei - 0.5 * np.einsum("prrq->pq", tei)
    tril_r, tril_c = np.tril_indices(N)
    mult = np.where(tril_r == tril_c, 1.0, math.sqrt(2.0))
    diag = np.arange(N)
    T_eff = tei.copy()
    T_eff[:, :, diag, diag] += 0.5 * S[:, :, None]
    T_eff[diag, diag, :, :] += 0.5 * S[None, :, :]
    T_mat = T_eff[tril_r[:, None], tril_c[:, None], tril_r[None, :], tril_c[None, :]]
    T_mat = T_mat * (mult[:, None] * mult[None, :])
    T_mat = 0.5 * (T_mat + T_mat.T)
    del T_eff
    evals, evecs = np.linalg.eigh(T_mat)
    print(f"Built T_mat in {time.time() - t0:.2f}s", flush=True)
    return dict(
        N=N, ref=ref, S=S, beta_1=beta_1, h1_thc=h1_thc,
        tril_r=tril_r, tril_c=tril_c, mult=mult,
        T_mat=T_mat, evals=evals, evecs=evecs,
        T_norm_sq=float(np.sum(T_mat * T_mat)),
    )


def svec_atoms(u, tril_r, tril_c, mult):
    return (u[..., tril_r] * u[..., tril_c]) * mult


def px_fit_group(P_r, D_r, C, ridge=1e-6):
    U_p, s_p, Vt_p = np.linalg.svd(P_r.T, full_matrices=False)
    tol = max(1e-10, 1e-8 * float(s_p[0]))
    rk = int(np.sum(s_p > tol))
    Q_r = U_p[:, :rk]
    G_r = 0.5 * ((Q_r.T @ D_r @ Q_r) + (Q_r.T @ D_r @ Q_r).T)
    ev, ec = np.linalg.eigh(G_r)
    top_idx = np.argsort(ev)[::-1][:C]
    ev_top = np.maximum(ev[top_idx], 0.0)
    M_tgt = ec[:, top_idx] * np.sqrt(ev_top)[None, :]
    if rk < C:
        M_tgt = np.pad(M_tgt, ((0, 0), (0, C - rk)))
    s_sub = s_p[:rk]
    scale = s_sub / (s_sub * s_sub + (ridge * float(s_p[0])) ** 2)
    w_r = (Vt_p[:rk, :].T * scale[None, :]) @ M_tgt
    return w_r, w_r.T @ P_r


def varpro_sweeps(u, w, prob, C, n_sweeps=8):
    R = u.shape[0]
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    X_list = [w[r].T @ P[r] for r in range(R)]
    for _ in range(n_sweeps):
        for r in range(R):
            other = np.concatenate([X_list[s] for s in range(R) if s != r], axis=0)
            D_r = prob["T_mat"] - other.T @ other
            w[r], X_list[r] = px_fit_group(P[r], D_r, C)
    return w


def jacobi_oc_crush(w, W_nat, n_sweeps=6):
    w, W_nat = w.copy(), W_nat.copy()
    R, B, C = w.shape
    thetas = np.linspace(-0.25 * np.pi, 0.25 * np.pi, 65)
    cs, sn = np.cos(thetas)[None, :], np.sin(thetas)[None, :]
    pairs = list(combinations(range(C), 2))
    for r in range(R):
        wr = w[r]
        wBr = W_nat[r] + wr.sum(axis=0)
        for _ in range(n_sweeps):
            imp = False
            for i, j in pairs:
                wi, wj = wr[:, i:i+1], wr[:, j:j+1]
                Bi, Bj = wBr[i], wBr[j]
                sc = (np.sum(np.abs(wi * cs + wj * sn), axis=0) + np.abs(Bi * cs[0] + Bj * sn[0])) ** 2 + (
                    np.sum(np.abs(-wi * sn + wj * cs), axis=0) + np.abs(-Bi * sn[0] + Bj * cs[0])
                ) ** 2
                k = int(np.argmin(sc))
                old = (np.sum(np.abs(wr[:, i])) + abs(Bi)) ** 2 + (np.sum(np.abs(wr[:, j])) + abs(Bj)) ** 2
                if float(sc[k]) < old - 1e-12:
                    c0, s0 = float(cs[0, k]), float(sn[0, k])
                    wi0, wj0 = wr[:, i].copy(), wr[:, j].copy()
                    wr[:, i], wr[:, j] = wi0 * c0 + wj0 * s0, -wi0 * s0 + wj0 * c0
                    W_nat[r, i], W_nat[r, j] = W_nat[r, i] * c0 + W_nat[r, j] * s0, -W_nat[r, i] * s0 + W_nat[r, j] * c0
                    wBr = W_nat[r] + wr.sum(axis=0)
                    imp = True
            if not imp:
                break
        w[r] = wr
    return w, W_nat


def eval_2b(prob, u, w, W_nat):
    R = u.shape[0]
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    Xf = np.concatenate([w[r].T @ P[r] for r in range(R)], axis=0)
    G = Xf @ Xf.T
    TY = Xf @ prob["T_mat"]
    e2_sq = float(np.sum(G * G) - 2.0 * np.sum(Xf * TY) + prob["T_norm_sq"])
    return math.sqrt(max(0.0, e2_sq)) * 1000.0, dfthc_math.lambda_h2(w, W_nat)


def spectral_cluster_init(prob, R, B, C, seed=2026):
    rng = np.random.default_rng(seed)
    N = prob["N"]
    pos_idx = np.flatnonzero(prob["evals"] > 1e-8)[::-1]
    orb_list, wt_list = [], []
    for m_idx in pos_idx[:min(len(pos_idx), max(R * C, 405))]:
        lam = float(prob["evals"][m_idx])
        v = prob["evecs"][:, m_idx]
        L = np.zeros((N, N), dtype=np.float64)
        vals = v / prob["mult"]
        L[prob["tril_r"], prob["tril_c"]] = vals
        L[prob["tril_c"], prob["tril_r"]] = vals
        lv, le = np.linalg.eigh(L)
        for j in np.argsort(np.abs(lv))[::-1][:8]:
            wt = math.sqrt(lam) * abs(float(lv[j]))
            if wt > 1e-4:
                orb_list.append(le[:, j].copy())
                wt_list.append(wt)
    orbs, wts = np.asarray(orb_list), np.asarray(wt_list)
    feats = svec_atoms(orbs, prob["tril_r"], prob["tril_c"], prob["mult"])
    feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    cents = [feats[0].copy()]
    min_d = np.sum((feats - cents[0]) ** 2, axis=1)
    for _ in range(1, R):
        nxt = int(np.argmax(min_d * wts))
        cents.append(feats[nxt].copy())
        min_d = np.minimum(min_d, np.sum((feats - cents[-1]) ** 2, axis=1))
    C_mat = np.stack(cents, axis=0)
    for _ in range(25):
        labels = np.argmax(feats @ C_mat.T, axis=1)
        for r in range(R):
            mask = labels == r
            if np.any(mask):
                c_new = (wts[mask, None] * feats[mask]).sum(axis=0)
                C_mat[r] = c_new / max(np.linalg.norm(c_new), 1e-12)
    u = np.zeros((R, B, N), dtype=np.float64)
    for r in range(R):
        idx = np.flatnonzero(labels == r)
        chosen = []
        if len(idx):
            for i in idx[np.argsort(-wts[idx])]:
                v = orbs[i]
                if not chosen or np.max(np.abs(np.asarray(chosen) @ v)) < 0.992:
                    chosen.append(v.copy())
                if len(chosen) >= B:
                    break
        while len(chosen) < B:
            v = orbs[rng.integers(0, min(len(orbs), 150))] + 0.35 * rng.normal(size=N)
            chosen.append(v / np.linalg.norm(v))
        u[r] = np.stack(chosen[:B], axis=0)
    w = np.zeros((R, B, C), dtype=np.float64)
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    D_rem = prob["T_mat"].copy()
    for r in range(R):
        w[r], X_r = px_fit_group(P[r], D_rem, C)
        D_rem = D_rem - X_r.T @ X_r
    w = varpro_sweeps(u, w, prob, C, n_sweeps=8)
    W_nat = -0.5 * w.sum(axis=1)
    w, W_nat = jacobi_oc_crush(w, W_nat, n_sweeps=6)
    return u, w, W_nat


def train_cont(prob, R, B, C, budget_min=5.5, lam_cap=262.0):
    t0 = time.time()
    u, w, W_nat = spectral_cluster_init(prob, R, B, C)
    T_t = torch.from_numpy(prob["T_mat"])
    tr_t = torch.from_numpy(prob["tril_r"].astype(np.int64))
    tc_t = torch.from_numpy(prob["tril_c"].astype(np.int64))
    m_t = torch.from_numpy(prob["mult"])
    T_norm_sq = prob["T_norm_sq"]

    u_p = torch.nn.Parameter(torch.from_numpy(u.copy()))
    w_p = torch.nn.Parameter(torch.from_numpy(w.copy()))
    W_p = torch.nn.Parameter(torch.from_numpy(W_nat.copy()))
    opt_a = torch.optim.Adam([u_p, w_p, W_p], lr=0.015)
    for step in range(900):
        if time.time() - t0 > 90.0:
            break
        opt_a.zero_grad()
        un = u_p / torch.clamp(torch.linalg.norm(u_p, dim=-1, keepdim=True), min=1e-12)
        P = (un[:, :, tr_t] * un[:, :, tc_t]) * m_t[None, None, :]
        Xf = torch.bmm(w_p.transpose(1, 2), P).reshape(R * C, len(tr_t))
        G = Xf @ Xf.T
        TY = Xf @ T_t
        e2_sq = torch.sum(G * G) - 2.0 * torch.sum(Xf * TY) + T_norm_sq
        wB = W_p + w_p.sum(dim=1)
        lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
        (e2_sq + 1e-6 * torch.relu(lh2 - lam_cap) ** 2).backward()
        opt_a.step()
    u = u_p.detach().numpy()
    u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
    w = varpro_sweeps(u, w_p.detach().numpy(), prob, C, n_sweeps=5)
    W_nat = W_p.detach().numpy()
    del opt_a, u_p, w_p, W_p

    deadline = t0 + budget_min * 60.0
    while time.time() < deadline - 15.0:
        u_p = torch.nn.Parameter(torch.from_numpy(u.copy()))
        w_p = torch.nn.Parameter(torch.from_numpy(w.copy()))
        W_p = torch.nn.Parameter(torch.from_numpy(W_nat.copy()))
        opt = torch.optim.LBFGS([u_p, w_p, W_p], lr=1.0, max_iter=600, history_size=80, line_search_fn="strong_wolfe")
        def clos():
            opt.zero_grad()
            un = u_p / torch.clamp(torch.linalg.norm(u_p, dim=-1, keepdim=True), min=1e-12)
            P = (un[:, :, tr_t] * un[:, :, tc_t]) * m_t[None, None, :]
            Xf = torch.bmm(w_p.transpose(1, 2), P).reshape(R * C, len(tr_t))
            G = Xf @ Xf.T
            TY = Xf @ T_t
            e2_sq = torch.sum(G * G) - 2.0 * torch.sum(Xf * TY) + T_norm_sq
            wB = W_p + w_p.sum(dim=1)
            lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
            loss = e2_sq + 1e-6 * torch.relu(lh2 - lam_cap) ** 2
            loss.backward()
            return loss
        opt.step(clos)
        u = u_p.detach().numpy()
        u /= np.maximum(np.linalg.norm(u, axis=-1, keepdims=True), 1e-12)
        w, W_nat = w_p.detach().numpy(), W_p.detach().numpy()
        del opt, u_p, w_p, W_p
        w = varpro_sweeps(u, w, prob, C, n_sweeps=4)
        w, W_nat = jacobi_oc_crush(w, W_nat, n_sweeps=6)
        e2m, lh2 = eval_2b(prob, u, w, W_nat)
        print(f"  [CONT ({R},{B},{C})] ({time.time()-t0:5.1f}s) e2={e2m:.4f} mHa, lh2={lh2:.2f}", flush=True)
        if e2m < 14.5:
            break
    return u, w, W_nat


def balanced_binary_tree(N):
    return np.array([((c - 1) // 2, c) for c in range(1, N)], dtype=np.int64)


def energy_huffman_tree(u, w):
    """Build rooted binary tree on 0..75 placing highest-energy orbitals closest to root 0."""
    N = u.shape[-1]
    e_orb = np.sum((np.sum(w * w, axis=-1)[:, :, None]) * (u * u), axis=(0, 1))  # (N,)
    others = [int(i) for i in np.argsort(-e_orb) if i != 0]
    order = [0] + others
    # Assign tree edges in BFS order over `order`: child node index j receives parent order[(j-1)//2]!
    edges = [(order[(idx - 1) // 2], order[idx]) for idx in range(1, N)]
    return np.array(edges, dtype=np.int64)


def encode_givens(u_mat, edges):
    A, N = u_mat.shape
    v = np.array(u_mat, dtype=np.float64, copy=True)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)
    th = np.zeros((A, N - 1), dtype=np.float64)
    for idx in range(len(edges) - 1, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        xp, xc = v[:, p].copy(), v[:, c].copy()
        th[:, idx] = np.mod(np.arctan2(xc, xp), 2.0 * np.pi) / np.pi
        v[:, p] = np.hypot(xp, xc)
        v[:, c] = 0.0
    return th


def rank2_discrete_sweeps(prob, words_2b, edges, w, C, R, B, max_sweeps=3, top_cols=30):
    """Exact Rank-2 discrete coordinate descent on angle_words (R*B, 75) interleaved with VarPro."""
    words = words_2b.copy()  # (R*B, 75)
    tr, tc, mult = prob["tril_r"], prob["tril_c"], prob["mult"]
    T_mat = prob["T_mat"]
    u_cur = dfthc_math.reconstruct_u_vectors(words / 64.0, edges).reshape(R, B, prob["N"])
    P_all = svec_atoms(u_cur, tr, tc, mult)  # (R, B, M)
    X_all = np.concatenate([w[r].T @ P_all[r] for r in range(R)], axis=0)  # (R*C, M)
    E = X_all.T @ X_all - T_mat
    cur_e2_sq = float(np.sum(E * E))

    # Verify Rank-2 identity once on first atom move
    u_test = u_cur.reshape(-1, prob["N"])
    for sweep in range(max_sweeps):
        # Order atoms descending by ||w[r, b]||^2
        w_norms = np.sum(w * w, axis=-1).reshape(-1)
        atom_order = np.argsort(-w_norms)
        accepted = 0
        for ab in atom_order:
            r, b = divmod(int(ab), B)
            v = w[r, b, :]  # (C,)
            vv = float(np.dot(v, v))
            if vv < 1e-14:
                continue
            X_r = X_all[r * C : (r + 1) * C, :]
            z_b = v @ X_r
            Ez = E @ z_b
            z2 = float(np.dot(z_b, z_b))
            p_old = P_all[r, b]

            # Build candidate words on the most impactful columns (or all 75 on sweep 0)
            w_row = words[ab]
            # Test offsets {-2, -1, 1, 2} on sampled columns: all 75 edges for heavy atoms, top_cols for light
            cols = np.arange(prob["N"] - 1) if sweep == 0 or w_norms[ab] > np.median(w_norms) else np.arange(min(top_cols, prob["N"] - 1))
            cands = np.repeat(w_row[None, :], len(cols) * 2, axis=0)  # try {-1, +1} first (150 cands batched!)
            ci = 0
            for j in cols:
                cands[ci, j] = (int(w_row[j]) - 1) & 127
                cands[ci + 1, j] = (int(w_row[j]) + 1) & 127
                ci += 2
            u_c = dfthc_math.reconstruct_u_vectors(cands / 64.0, edges)
            P_c = svec_atoms(u_c, tr, tc, mult)
            D_c = P_c - p_old[None, :]  # (K, M)
            ED_c = D_c @ E  # (K, M) vectorized BLAS!
            d2 = np.sum(D_c * D_c, axis=1)
            a = D_c @ z_b
            dEd = np.sum(D_c * ED_c, axis=1)
            Ez_d = D_c @ Ez
            diffs = 4.0 * Ez_d + 2.0 * vv * dEd + 2.0 * z2 * d2 + 2.0 * (a * a) + 4.0 * vv * a * d2 + (vv * vv) * (d2 * d2)
            best_i = int(np.argmin(diffs))
            if float(diffs[best_i]) < -1e-12:
                d_win = D_c[best_i]
                words[ab] = cands[best_i]
                P_all[r, b] = P_c[best_i]
                u_cur[r, b] = u_c[best_i]
                X_all[r * C : (r + 1) * C, :] += np.outer(v, d_win)
                # Update E = X_all.T @ X_all - T_mat cleanly via rank-2
                E += np.outer(z_b, d_win) + np.outer(d_win, z_b) + vv * np.outer(d_win, d_win)
                cur_e2_sq += float(diffs[best_i])
                accepted += 1
        # Exact VarPro refit of w after sweep!
        w = varpro_sweeps(u_cur, w, prob, C, n_sweeps=5)
        P_all = svec_atoms(u_cur, tr, tc, mult)
        X_all = np.concatenate([w[r].T @ P_all[r] for r in range(R)], axis=0)
        E = X_all.T @ X_all - T_mat
        e2_exact = math.sqrt(max(0.0, float(np.sum(E * E)))) * 1000.0
        print(f"    [Rank2 sweep {sweep}] moves={accepted}, post-VarPro e2={e2_exact:.4f} mHa", flush=True)
    return words, u_cur, w


def softmax_categorical_relax(prob, words_init, edges, w_init, W_init, C, R, B, time_limit_s=150.0):
    """4-grid-point categorical relaxation around nearest k0: {k0-1, k0, k0+1, k0+2} mod 128."""
    t0 = time.time()
    N = prob["N"]
    delta = 2.0 * np.pi / 128.0
    k_base = words_init.copy()  # (R*B, 75)
    # Four neighbor values: offsets -1, 0, +1, +2
    offsets = np.array([-1, 0, 1, 2], dtype=np.int64)
    cand_k = np.mod(k_base[:, :, None] + offsets[None, None, :], 128)  # (RB, 75, 4)
    cand_cs = torch.from_numpy(np.cos(cand_k * delta))
    cand_sn = torch.from_numpy(np.sin(cand_k * delta))

    # Initialize logits peaking at offset=0 (index 1)
    logits = torch.zeros((R * B, N - 1, 4), dtype=torch.float64)
    logits[:, :, 1] = 2.5
    logits_p = torch.nn.Parameter(logits)
    w_p = torch.nn.Parameter(torch.from_numpy(w_init.copy()))
    W_p = torch.nn.Parameter(torch.from_numpy(W_init.copy()))

    T_t = torch.from_numpy(prob["T_mat"])
    tr_t = torch.from_numpy(prob["tril_r"].astype(np.int64))
    tc_t = torch.from_numpy(prob["tril_c"].astype(np.int64))
    m_t = torch.from_numpy(prob["mult"])
    T_norm_sq = prob["T_norm_sq"]
    edge_p = edges[:, 0].tolist()
    edge_c = edges[:, 1].tolist()

    def decode_soft(tau):
        probs = torch.softmax(logits_p / tau, dim=-1)  # (RB, 75, 4)
        cs = torch.sum(probs * cand_cs, dim=-1)  # (RB, 75)
        sn = torch.sum(probs * cand_sn, dim=-1)
        # Differentiable Givens decoding! Note cannot inplace-modify, maintain list of columns:
        cols = [torch.zeros((R * B,), dtype=torch.float64) for _ in range(N)]
        cols[0] = torch.ones((R * B,), dtype=torch.float64)
        for j in range(N - 1):
            p, c = edge_p[j], edge_c[j]
            vp = cols[p]
            cols[p] = cs[:, j] * vp
            cols[c] = sn[:, j] * vp
        u_flat = torch.stack(cols, dim=1)
        u_flat = u_flat / torch.clamp(torch.linalg.norm(u_flat, dim=-1, keepdim=True), min=1e-12)
        return u_flat.reshape(R, B, N)

    opt = torch.optim.Adam([logits_p, w_p, W_p], lr=0.04)
    taus = [1.0, 0.4, 0.15, 0.05]
    per_stage = max(20, int(60))
    for tau in taus:
        for _ in range(per_stage):
            if time.time() - t0 > time_limit_s:
                break
            opt.zero_grad()
            u_soft = decode_soft(tau)
            P = (u_soft[:, :, tr_t] * u_soft[:, :, tc_t]) * m_t[None, None, :]
            Xf = torch.bmm(w_p.transpose(1, 2), P).reshape(R * C, len(tr_t))
            G = Xf @ Xf.T
            TY = Xf @ T_t
            e2_sq = torch.sum(G * G) - 2.0 * torch.sum(Xf * TY) + T_norm_sq
            wB = W_p + w_p.sum(dim=1)
            lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
            (e2_sq + 1e-6 * torch.relu(lh2 - 262.0) ** 2).backward()
            opt.step()
    best_idx = torch.argmax(logits_p.detach(), dim=-1).numpy()
    words_hard = np.take_along_axis(cand_k, best_idx[:, :, None], axis=-1)[:, :, 0]
    u_hard = dfthc_math.reconstruct_u_vectors(words_hard / 64.0, edges).reshape(R, B, N)
    w_hard = varpro_sweeps(u_hard, w_p.detach().numpy(), prob, C, n_sweeps=8)
    w_hard, W_hard = jacobi_oc_crush(w_hard, W_p.detach().numpy(), n_sweeps=6)
    e2_cat, lh2_cat = eval_2b(prob, u_hard, w_hard, W_hard)
    print(f"  [Softmax-Cat] ({time.time()-t0:.1f}s) post-snap+VarPro e2={e2_cat:.4f} mHa, lh2={lh2_cat:.2f}", flush=True)
    return words_hard, u_hard, w_hard, W_hard, e2_cat, lh2_cat


def run_shape_lab(prob, tag, R, B, C, cont_min):
    print(f"\n==================== QUANT7 LAB: {tag} ({R},{B},{C}) ====================", flush=True)
    u_c, w_c, W_c = train_cont(prob, R, B, C, budget_min=cont_min)
    e2_cont, lh2_cont = eval_2b(prob, u_c, w_c, W_c)
    print(f"[{tag} CONT BASE] e2={e2_cont:.4f} mHa, lh2={lh2_cont:.2f}", flush=True)

    # Method (a): Compare Balanced Binary Tree vs Energy-Weighted Huffman Tree
    trees = {
        "balanced_bin": balanced_binary_tree(prob["N"]),
        "energy_huff": energy_huffman_tree(u_c, w_c),
    }
    tree_res = {}
    best_words, best_tree_name, best_e2 = None, None, 1e9
    best_w, best_W = w_c.copy(), W_c.copy()
    for tname, edges in trees.items():
        th = encode_givens(u_c.reshape(-1, prob["N"]), edges)
        words = np.mod(np.round(th * 64.0).astype(np.int64), 128)
        u_q = dfthc_math.reconstruct_u_vectors(words / 64.0, edges).reshape(R, B, prob["N"])
        ov = np.abs(np.sum(u_q * u_c, axis=-1))
        orb_err = float(np.mean(np.sqrt(np.maximum(0.0, 2.0 - 2.0 * ov * ov))))
        e2_raw, _ = eval_2b(prob, u_q, w_c, W_c)
        w_vp = varpro_sweeps(u_q, w_c.copy(), prob, C, n_sweeps=8)
        w_vp, W_vp = jacobi_oc_crush(w_vp, W_c.copy(), n_sweeps=6)
        e2_vp, lh2_vp = eval_2b(prob, u_q, w_vp, W_vp)
        tree_res[tname] = dict(orb_err=orb_err, e2_raw=e2_raw, e2_vp=e2_vp, lh2_vp=lh2_vp)
        print(f"  [Tree {tname:12s}] orb_err={orb_err:.5f}, e2_raw={e2_raw:.4f}, e2_vp={e2_vp:.4f} mHa, lh2={lh2_vp:.2f}", flush=True)
        if e2_vp < best_e2:
            best_e2, best_words, best_tree_name, best_w, best_W = e2_vp, words.copy(), tname, w_vp.copy(), W_vp.copy()

    edges_best = trees[best_tree_name]
    # Method (b): Alternating Exact Rank-2 discrete sweeps + VarPro!
    words_r2, u_r2, w_r2 = rank2_discrete_sweeps(prob, best_words, edges_best, best_w, C, R, B, max_sweeps=3)
    w_r2, W_r2 = jacobi_oc_crush(w_r2, best_W.copy(), n_sweeps=6)
    e2_r2, lh2_r2 = eval_2b(prob, u_r2, w_r2, W_r2)
    print(f"  [Method B Rank2+VarPro] e2={e2_r2:.4f} mHa, lh2={lh2_r2:.2f}", flush=True)

    # Method (c): Temperature-annealed 4-grid-point categorical relaxation + Rank-2 polish!
    words_cat, u_cat, w_cat, W_cat, e2_cat0, lh2_cat0 = softmax_categorical_relax(
        prob, best_words, edges_best, best_w, best_W, C, R, B, time_limit_s=150.0
    )
    words_cat2, u_cat2, w_cat2 = rank2_discrete_sweeps(prob, words_cat, edges_best, w_cat, C, R, B, max_sweeps=2)
    w_cat2, W_cat2 = jacobi_oc_crush(w_cat2, W_cat.copy(), n_sweeps=6)
    e2_cat2, lh2_cat2 = eval_2b(prob, u_cat2, w_cat2, W_cat2)
    print(f"  [Method C SoftmaxCat+Rank2] e2={e2_cat2:.4f} mHa, lh2={lh2_cat2:.2f}", flush=True)

    np.savez_compressed(
        OUT / f"{tag}_lab.npz",
        u_cont=u_c, w_cont=w_c, W_cont=W_c,
        tree_edges=edges_best, words_r2=words_r2, w_r2=w_r2, W_r2=W_r2,
        words_cat=words_cat2, w_cat=w_cat2, W_cat=W_cat2,
    )
    return dict(
        tag=tag, R=R, B=B, C=C,
        cont=dict(e2_mha=e2_cont, lh2=lh2_cont),
        trees=tree_res,
        best_tree=best_tree_name,
        rank2_varpro=dict(e2_mha=e2_r2, lh2=lh2_r2),
        softmax_cat=dict(e2_pre_r2=e2_cat0, e2_mha=e2_cat2, lh2=lh2_cat2),
    )


def main():
    prob = build_problem()
    res = []
    res.append(run_shape_lab(prob, "R9_B111_C48", 9, 111, 48, cont_min=6.5))
    (OUT / "summary.json").write_text(json.dumps({"results": res}, indent=2), encoding="utf-8")
    res.append(run_shape_lab(prob, "R9_B127_C45", 9, 127, 45, cont_min=5.5))
    (OUT / "summary.json").write_text(json.dumps({"results": res}, indent=2), encoding="utf-8")
    print("DONE P2_QUANT7_LAB!", flush=True)


if __name__ == "__main__":
    main()
