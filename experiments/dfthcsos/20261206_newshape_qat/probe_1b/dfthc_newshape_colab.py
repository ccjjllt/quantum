#!/usr/bin/env python3
"""Colab T4 Float64 Clean-Sheet DF-THC + QAT + Exact Rank-2 Discrete Polish for New (R, B, C, brot) Shapes."""
from __future__ import annotations

import argparse
import heapq
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def balanced_binary_tree(N: int) -> np.ndarray:
    return np.array([((c - 1) // 2, c) for c in range(1, N)], dtype=np.int64)


def weighted_split_tree(weights: np.ndarray) -> np.ndarray:
    """Build a rooted depth-balanced binary tree weighted by orbital energy ||(H1')_p||^2."""
    N = len(weights)
    # Build Huffman tree over leaves 0..N-1; each merge merges node b into node a (choosing smaller total weight or lower index rep)
    heap = [(float(max(weights[i], 1e-18)), i, [i]) for i in range(N)]
    heapq.heapify(heap)
    merges = []  # (rep_keep, rep_absorb)
    while len(heap) > 1:
        w1, i1, s1 = heapq.heappop(heap)
        w2, i2, s2 = heapq.heappop(heap)
        # Keep lower root rep (must keep 0 as ultimate root!)
        if i1 < i2:
            keep, absorb = i1, i2
        else:
            keep, absorb = i2, i1
        merges.append((keep, absorb))
        heapq.heappush(heap, (w1 + w2, keep, s1 + s2))
    # Reverse merge order is parent-before-child edge order starting from root 0!
    edges = merges[::-1]
    edges_arr = np.array(edges, dtype=np.int64)
    visited = {0}
    for p, c in edges_arr:
        assert p in visited and c not in visited
        visited.add(c)
    assert len(visited) == N
    return edges_arr


def reconstruct_u_torch(theta_over_pi: torch.Tensor, edges: np.ndarray) -> torch.Tensor:
    N = edges.shape[0] + 1
    ang = math.pi * theta_over_pi
    ca = torch.cos(ang)
    sa = torch.sin(ang)
    vec = torch.zeros((theta_over_pi.shape[0], N), dtype=torch.float64, device=theta_over_pi.device)
    vec[:, 0] = 1.0
    for idx, (p, c) in enumerate(edges):
        pv = vec[:, int(p)].clone()
        cv = vec[:, int(c)].clone()
        co = ca[:, idx]
        si = sa[:, idx]
        vec[:, int(p)] = co * pv - si * cv
        vec[:, int(c)] = si * pv + co * cv
    return vec


def encode_givens_angles_np(u_mat: np.ndarray, edges: np.ndarray) -> np.ndarray:
    A, N = u_mat.shape
    v = np.array(u_mat, dtype=np.float64, copy=True)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    t_pi = np.zeros((A, N - 1), dtype=np.float64)
    for idx in range(len(edges) - 1, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        xp, xc = v[:, p], v[:, c]
        t = np.mod(np.arctan2(xc, xp), 2.0 * np.pi)
        t_pi[:, idx] = t / np.pi
        v[:, p] = np.hypot(xp, xc)
        v[:, c] = 0.0
    return t_pi


def dp_quantize_tree(u_mat: np.ndarray, edges: np.ndarray, brot: int) -> np.ndarray:
    """Exact grid-overlap DP on any rooted Givens tree: maximizes |u(words)^T target| over (2^brot)^(N-1)."""
    A, N = u_mat.shape
    scale = 1 << (brot - 1)
    G = 1 << brot
    angs = math.pi * (np.arange(G, dtype=np.float64) / scale)
    ca = np.cos(angs)  # (G,)
    sa = np.sin(angs)  # (G,)
    target = u_mat / np.linalg.norm(u_mat, axis=1, keepdims=True)
    min_v = target.copy()  # (A, N)
    max_v = target.copy()
    # Record optimal (w_min, w_max) and which child extreme each used at each edge
    arg_min = np.zeros((A, N - 1), dtype=np.int64)
    arg_max = np.zeros((A, N - 1), dtype=np.int64)
    # Also store child sign picks (False -> min, True -> max) for p and c at both extrema
    c_p_min = np.zeros((A, N - 1), dtype=bool)
    c_c_min = np.zeros((A, N - 1), dtype=bool)
    c_p_max = np.zeros((A, N - 1), dtype=bool)
    c_c_max = np.zeros((A, N - 1), dtype=bool)

    for idx in range(N - 2, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        lp_min, lp_max = min_v[:, p : p + 1], max_v[:, p : p + 1]  # (A, 1)
        rc_min, rc_max = min_v[:, c : c + 1], max_v[:, c : c + 1]
        # Build for all G angles: (A, G)
        # If ca[g] >= 0: min contribution uses lp_min, max uses lp_max; else swapped!
        p_for_min = np.where(ca[None, :] >= 0, lp_min, lp_max)
        p_for_max = np.where(ca[None, :] >= 0, lp_max, lp_min)
        c_for_min = np.where(sa[None, :] >= 0, rc_min, rc_max)
        c_for_max = np.where(sa[None, :] >= 0, rc_max, rc_min)

        cand_min = ca[None, :] * p_for_min + sa[None, :] * c_for_min  # (A, G)
        cand_max = ca[None, :] * p_for_max + sa[None, :] * c_for_max  # (A, G)

        g_min = np.argmin(cand_min, axis=1)
        g_max = np.argmax(cand_max, axis=1)
        arg_min[:, idx] = g_min
        arg_max[:, idx] = g_max
        c_p_min[:, idx] = ca[g_min] < 0
        c_c_min[:, idx] = sa[g_min] < 0
        c_p_max[:, idx] = ca[g_max] >= 0
        c_c_max[:, idx] = sa[g_max] >= 0

        rows_i = np.arange(A)
        min_v[:, p] = cand_min[rows_i, g_min]
        max_v[:, p] = cand_max[rows_i, g_max]

    # Forward backtrack from root 0: pick extreme with larger |v[0]| (always positive if max_v >= -min_v)
    want_max = np.abs(max_v[:, 0]) >= np.abs(min_v[:, 0])
    node_want_max = np.zeros((A, N), dtype=bool)
    node_want_max[:, 0] = want_max
    words = np.zeros((A, N - 1), dtype=np.int64)
    for idx in range(N - 1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        wm = node_want_max[:, p]
        words[:, idx] = np.where(wm, arg_max[:, idx], arg_min[:, idx])
        next_p = np.where(wm, c_p_max[:, idx], c_p_min[:, idx])
        next_c = np.where(wm, c_c_max[:, idx], c_c_min[:, idx])
        node_want_max[:, p] = next_p
        node_want_max[:, c] = next_c
    return words


def unpack_svec(v_pack: np.ndarray, tril_r: np.ndarray, tril_c: np.ndarray, mult: np.ndarray, N: int) -> np.ndarray:
    mat = np.zeros((N, N), dtype=np.float64)
    vals = v_pack / mult
    mat[tril_r, tril_c] = vals
    mat[tril_c, tril_r] = vals
    return mat


def exact_init_from_spectrum(
    T_mat: np.ndarray,
    tril_r: np.ndarray,
    tril_c: np.ndarray,
    mult: np.ndarray,
    N: int,
    R: int,
    B: int,
    C: int,
    device: torch.device,
    seed: int = 42,
):
    """Balanced clustering of top RC positive eigenmodes of T_mat + subspace-shared rank-1 dictionary init."""
    rng = np.random.default_rng(seed)
    evals, evecs = np.linalg.eigh(T_mat)
    # Positive eigenmodes in descending order
    pos_idx = np.where(evals > 0)[0][::-1]
    P = R * C
    use_idx = pos_idx[:P]
    F_rc = evecs[:, use_idx] * np.sqrt(evals[use_idx])[None, :]  # (M, P)
    e_rank = math.sqrt(float(np.sum(evals[evals <= 0] ** 2)) + float(np.sum(evals[pos_idx[P:]] ** 2)))
    print(f"[INIT] R={R}, B={B}, C={C} (RC={P}), e_rank_floor={e_rank*1000:.4f} mHa", flush=True)

    # Compute N x N orbital support signature for each column j of F_rc: norm squared per orbital row of M_j
    M_mats = np.zeros((P, N, N), dtype=np.float64)
    vals = F_rc.T / mult[None, :]  # (P, M)
    M_mats[:, tril_r, tril_c] = vals
    M_mats[:, tril_c, tril_r] = vals
    # Normalize each M_j for clustering by subspace similarity, keep weights for weighted k-means
    M_norms = np.linalg.norm(M_mats.reshape(P, -1), axis=1) + 1e-12
    # Feature vector: column norms + top singular subspace projection (using M_j^2 flat -> (P, N^2) or diag(M_j^2))
    orb_energy = np.sum(M_mats ** 2, axis=2)  # (P, N)
    feat = orb_energy / (np.linalg.norm(orb_energy, axis=1, keepdims=True) + 1e-12)

    # Balanced greedy swap clustering into R groups of exact size C!
    # Start by farthest-point seeding R centroids
    chosen = [0]
    for _ in range(1, R):
        sims = feat @ feat[chosen].T
        max_sim = sims.max(axis=1)
        next_i = int(np.argmin(max_sim))
        chosen.append(next_i)
    centroids = feat[chosen].copy()
    groups = [[] for _ in range(R)]
    order = np.argsort(-M_norms)  # Assign highest-energy modes greedily to closest non-full cluster
    for j in order:
        scores = feat[j] @ centroids.T
        best_r = max((r for r in range(R) if len(groups[r]) < C), key=lambda r: float(scores[r]))
        groups[best_r].append(int(j))
        # Update centroid online
        centroids[best_r] = np.mean(feat[groups[best_r]], axis=0)
        centroids[best_r] /= np.linalg.norm(centroids[best_r]) + 1e-12

    # Refine balanced assignment with 300 pairwise swap sweeps maximizing sum of cluster cosine similarity
    groups_arr = np.array(groups, dtype=np.int64)  # (R, C)
    cluster_sums = np.array([feat[groups_arr[r]].sum(axis=0) for r in range(R)])
    for _ in range(400):
        swaps = 0
        for r1 in range(R):
            for r2 in range(r1 + 1, R):
                # Check best pair swap between r1 and r2
                f1 = feat[groups_arr[r1]]  # (C, N)
                f2 = feat[groups_arr[r2]]
                s1 = cluster_sums[r1]
                s2 = cluster_sums[r2]
                # Delta in sum ||s_r||^2 if swapping a in r1 with b in r2
                # new ||s1 - f1[a] + f2[b]||^2 + ||s2 - f2[b] + f1[a]||^2 - ||s1||^2 - ||s2||^2
                # = 2*(s2 - s1) . (f1[a] - f2[b]) + 2*||f1[a] - f2[b]||^2
                diff_s = s2 - s1
                dot1 = f1 @ diff_s  # (C,)
                dot2 = f2 @ diff_s  # (C,)
                g12 = f1 @ f2.T
                delta = 2.0 * (dot1[:, None] - dot2[None, :]) + 2.0 * (2.0 - 2.0 * g12)
                idx = int(np.argmax(delta))
                a, b = divmod(idx, C)
                if delta[a, b] > 1e-10:
                    ia, ib = groups_arr[r1, a], groups_arr[r2, b]
                    groups_arr[r1, a], groups_arr[r2, b] = ib, ia
                    cluster_sums[r1] = cluster_sums[r1] - feat[ia] + feat[ib]
                    cluster_sums[r2] = cluster_sums[r2] - feat[ib] + feat[ia]
                    swaps += 1
        if swaps == 0:
            break

    # Now inside each group r, fit U_r (B x N) and w_r (B x C) via Orthogonal Matching Pursuit + rank-1 atom fitting!
    U_init = np.zeros((R, B, N), dtype=np.float64)
    w_init = np.zeros((R, B, C), dtype=np.float64)
    F_grouped = np.zeros((R, T_mat.shape[0], C), dtype=np.float64)
    for r in range(R):
        F_r = F_rc[:, groups_arr[r]]  # (M, C)
        F_grouped[r] = F_r
        # Pick top eigenmodes of the C matrices M_{r,c} as initial rank-1 candidates
        res = F_r.copy()
        V_list = []
        for b in range(B):
            # Best rank-1 matrix maximizing ||res^T svec(u u^T)||^2
            # Proxy: top eigenvector of sum_c c_c M_c where c comes from top singular vector of res!
            if res.shape[1] >= 1:
                u_s, s_s, _ = np.linalg.svd(res, full_matrices=False)
                # Try top-2 singular modes and pick higher capture!
                best_u = None
                best_gain = -1.0
                for k_try in range(min(3, len(s_s))):
                    M_dom = unpack_svec(u_s[:, k_try], tril_r, tril_c, mult, N)
                    ev_m, evec_m = np.linalg.eigh(M_dom)
                    for sign_end in (-1, 0):
                        u_cand = evec_m[:, sign_end].copy()
                        # Refine u_cand by 8 power iterations on unpacked weighted sum!
                        for _ in range(6):
                            v_c = (u_cand[tril_r] * u_cand[tril_c]) * mult
                            proj_c = res.T @ v_c  # (C,)
                            M_comb = unpack_svec(res @ proj_c, tril_r, tril_c, mult, N)
                            ev2, evec2 = np.linalg.eigh(M_comb)
                            # pick extreme aligned with u_cand
                            u_cand = evec2[:, -1] if abs(ev2[-1]) >= abs(ev2[0]) else evec2[:, 0]
                        v_c = (u_cand[tril_r] * u_cand[tril_c]) * mult
                        v_c_perp = v_c
                        if V_list:
                            Q_cur = np.column_stack(V_list)
                            # simple Gram-Schmidt projection
                            # actually use Q_orth maintained below
                            v_c_perp = v_c - Q_orth @ (Q_orth.T @ v_c)
                        nv = float(np.linalg.norm(v_c_perp))
                        if nv > 1e-10:
                            gain = float(np.sum((res.T @ (v_c_perp / nv)) ** 2))
                            if gain > best_gain:
                                best_gain = gain
                                best_u = u_cand
                if best_u is None:
                    best_u = rng.normal(size=N)
                    best_u /= np.linalg.norm(best_u)
                U_init[r, b] = best_u
                v_new = (best_u[tril_r] * best_u[tril_c]) * mult
                if b == 0:
                    Q_orth = (v_new / np.linalg.norm(v_new))[:, None]
                else:
                    vp = v_new - Q_orth @ (Q_orth.T @ v_new)
                    nv = float(np.linalg.norm(vp))
                    if nv > 1e-12:
                        Q_orth = np.column_stack([Q_orth, vp / nv])
                res = F_r - Q_orth @ (Q_orth.T @ F_r)
        # Solve V_r @ w_r ~= F_r by ridge least squares
        V_r = (U_init[r][:, tril_r] * U_init[r][:, tril_c]) * mult[None, :]  # (B, M)
        V_r = V_r.T  # (M, B)
        G_r = V_r.T @ V_r + 1e-10 * np.eye(B)
        w_init[r] = np.linalg.solve(G_r, V_r.T @ F_r)

    # Check initial error_2!
    U_t = torch.tensor(U_init, dtype=torch.float64, device=device)
    w_t = torch.tensor(w_init, dtype=torch.float64, device=device)
    tr_t = torch.tensor(tril_r, dtype=torch.long, device=device)
    tc_t = torch.tensor(tril_c, dtype=torch.long, device=device)
    mu_t = torch.tensor(mult, dtype=torch.float64, device=device)
    T_t = torch.tensor(T_mat, dtype=torch.float64, device=device)
    V_all = (U_t[:, :, tr_t] * U_t[:, :, tc_t]) * mu_t[None, None, :]  # (R, B, M)
    Y_all = torch.einsum("rbc,rbm->rcm", w_t, V_all).reshape(P, -1).T  # (M, RC)
    D_init = Y_all @ Y_all.T - T_t
    e2_init = float(torch.linalg.norm(D_init).item())
    print(f"[INIT] Initial error_2 = {e2_init:.6f} Ha ({e2_init*1000:.3f} mHa)", flush=True)
    return U_init, w_init


def compute_metrics_torch(
    U_t: torch.Tensor,     # (R, B, N), unit norm rows (reconstructed or normalized)
    u_1b: torch.Tensor,    # (N, N), unit norm rows
    w_t: torch.Tensor,     # (R, B, C)
    a_t: torch.Tensor,     # (R, C) native offset! H2_I = a_t + sum_b w_t
    T_t: torch.Tensor,     # (M, M) packed isometric T_eff
    h1_thc_t: torch.Tensor,
    S_t: torch.Tensor,
    tr_t: torch.Tensor,
    tc_t: torch.Tensor,
    mu_t: torch.Tensor,
    beta_1: float,
    ecore: float,
    electrons: int,
    energy_upper: float,
    tau: float = 1e-5,
    cached_assign: tuple[np.ndarray, np.ndarray] | None = None,
):
    R, B, C = w_t.shape
    N = U_t.shape[2]
    P = R * C

    # Packed V_all: (R, B, M)
    V_all = (U_t[:, :, tr_t] * U_t[:, :, tc_t]) * mu_t[None, None, :]
    Y = torch.einsum("rbc,rbm->rcm", w_t, V_all).reshape(P, -1).T  # (M, P)
    # Use trace identity or direct D: direct D is exact float64 and only (2926,2926)
    H2 = Y @ Y.T
    D = H2 - T_t
    e2_sq = torch.sum(D * D)

    # Compute X_sum = sum_{r,c} a_{r,c} X_{r,c} in packed svec form first -> only O(P*M) then unpack once!
    # Wait: packed svec of sum_{rc} a_rc X_rc is Y @ a_flat !
    a_flat = a_t.reshape(P)
    # Carefully replicate exact dfthc_math symmetrization: X_rc = sum_b w u u^T -> h1_prime = h1_thc - 0.5*eta*S + beta_1*I - sum a_rc X_rc
    x_sum_pack = Y @ a_flat  # (M,)
    X_sum = torch.zeros((N, N), dtype=torch.float64, device=U_t.device)
    vals = x_sum_pack / mu_t
    X_sum[tr_t, tc_t] = vals
    X_sum[tc_t, tr_t] = vals

    h1_prime = h1_thc_t - 0.5 * electrons * S_t + beta_1 * torch.eye(N, dtype=torch.float64, device=U_t.device) - X_sum
    evals, evecs = torch.linalg.eigh(h1_prime)  # ascending

    # Error 1 using Hungarian assignment
    if cached_assign is None:
        with torch.no_grad():
            overlaps = torch.abs(u_1b @ evecs).detach().cpu().numpy()
            ri, ci = linear_sum_assignment(-overlaps)
    else:
        ri, ci = cached_assign
    matched_evals = torch.empty_like(evals)
    matched_evals[torch.as_tensor(ri, device=U_t.device)] = evals[torch.as_tensor(ci, device=U_t.device)]
    h1_rec = torch.einsum("j,jp,jq->pq", matched_evals, u_1b, u_1b)
    F1 = h1_rec - h1_prime
    e1_sq = torch.sum(F1 * F1)

    # Smoothed Lambda and E_gap and lambda_eff^2
    def sabs(x):
        return torch.sqrt(x * x + tau * tau)

    t_rc = a_t + torch.sum(w_t, dim=1)
    lam_h1 = torch.sum(sabs(evals))
    lam_h2 = 0.25 * torch.sum((torch.sum(sabs(w_t), dim=1) + sabs(t_rc)) ** 2)
    Lam = lam_h1 + lam_h2
    E_SOS = ecore - electrons * beta_1 - (lam_h1 - torch.sum(evals)) - 0.5 * torch.sum(a_t * a_t)
    E_gap = energy_upper - E_SOS
    lam_eff_sq = E_gap * (2.0 * Lam - E_gap)

    return e2_sq, e1_sq, lam_eff_sq, torch.sqrt(torch.clamp(lam_eff_sq, min=1e-12)), Lam, E_gap, h1_prime, (ri, ci)


def exact_verify_numpy(
    angle_words: np.ndarray | None,
    u_all_cont: np.ndarray | None,
    edges: np.ndarray,
    brot: int,
    w_np: np.ndarray,
    a_np: np.ndarray,
    data: dict,
):
    N = int(data["oei"].shape[0])
    h1_thc = data["h1_thc"]
    S = data["S"]
    beta_1 = float(data["beta_1"])
    electrons = int(data["electrons"])
    ecore = float(data["ecore"])
    energy_upper = float(data["energy_upper"])
    T_mat = data["T_mat"]
    tr, tc, mu = data["tril_r"], data["tril_c"], data["mult"]
    R, B, C = w_np.shape

    if angle_words is not None:
        scale = 1 << (brot - 1)
        ang = math.pi * (angle_words / scale)
        ca, sa = np.cos(ang), np.sin(ang)
        u_all = np.zeros((N + R * B, N), dtype=np.float64)
        u_all[:, 0] = 1.0
        for idx, (p, c) in enumerate(edges):
            pv = u_all[:, int(p)].copy()
            cv = u_all[:, int(c)].copy()
            u_all[:, int(p)] = ca[:, idx] * pv - sa[:, idx] * cv
            u_all[:, int(c)] = sa[:, idx] * pv + ca[:, idx] * cv
    else:
        u_all = u_all_cont / np.linalg.norm(u_all_cont, axis=1, keepdims=True)

    u_1b = u_all[:N]
    u_2b = u_all[N:].reshape(R, B, N)
    # Match exact tril symmetrization in dfthc_math
    X_rc = np.einsum("tjp,tjq,tjl->tlpq", u_2b, u_2b, w_np, optimize=True)
    X_rc = np.tril(X_rc) + np.swapaxes(np.tril(X_rc, k=-1), -1, -2)
    # Compute e2 via packed isometric Y
    V_r = (u_2b[:, :, tr] * u_2b[:, :, tc]) * mu[None, None, :]
    Y = np.einsum("rbc,rbm->rcm", w_np, V_r).reshape(R * C, -1).T
    e2 = float(np.linalg.norm(Y @ Y.T - T_mat))

    h1_prime = h1_thc - 0.5 * electrons * S + beta_1 * np.eye(N) - np.einsum("rc,rcpq->pq", a_np, X_rc, optimize=True)
    evals, evecs = np.linalg.eigh(h1_prime)
    ri, ci = linear_sum_assignment(-np.abs(u_1b @ evecs))
    me = np.empty_like(evals)
    me[ri] = evals[ci]
    h1_rec = np.einsum("j,jp,jq->pq", me, u_1b, u_1b)
    e1 = float(np.linalg.norm(h1_rec - h1_prime))

    t_rc = a_np + np.sum(w_np, axis=1)
    lam_h1 = float(np.sum(np.abs(evals)))
    lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w_np), axis=1) + np.abs(t_rc)) ** 2))
    Lam = lam_h1 + lam_h2
    e_sos = float(ecore - electrons * beta_1 - (lam_h1 - np.sum(evals)) - 0.5 * np.sum(a_np ** 2))
    e_gap = float(energy_upper - e_sos)
    lam_eff = math.sqrt(e_gap * (2.0 * Lam - e_gap)) if 0 < e_gap <= 2.0 * Lam else float("nan")
    return {"e1": e1, "e2": e2, "Lambda": Lam, "E_gap": e_gap, "lambda_eff": lam_eff}


def greedy_discrete_polish(
    words: np.ndarray,
    edges: np.ndarray,
    brot: int,
    w_np: np.ndarray,
    a_np: np.ndarray,
    data: dict,
    device: torch.device,
    outer_rounds: int = 8,
):
    """Exact Rank-2 discrete ±1/±2 coordinate descent on 2-body + 1-body words + scipy L-BFGS weight polish."""
    from scipy.optimize import minimize
    N = int(data["oei"].shape[0])
    R, B, C = w_np.shape
    scale = 1 << (brot - 1)
    mask = (1 << brot) - 1
    tr_np, tc_np, mu_np = data["tril_r"], data["tril_c"], data["mult"]
    T_t = torch.tensor(data["T_mat"], dtype=torch.float64, device=device)
    tr_t = torch.tensor(tr_np, dtype=torch.long, device=device)
    tc_t = torch.tensor(tc_np, dtype=torch.long, device=device)
    mu_t = torch.tensor(mu_np, dtype=torch.float64, device=device)
    w_t = torch.tensor(w_np, dtype=torch.float64, device=device)
    edges_np = edges

    # Precompute neighbor decoding helper for all (N-1) columns for batch of rows
    def decode_batch(w_rows: np.ndarray) -> torch.Tensor:
        w_ten = torch.tensor(w_rows, dtype=torch.float64, device=device)
        return reconstruct_u_torch(w_ten / scale, edges_np)

    for rnd in range(outer_rounds):
        # Step A: Optimize w (B, C) per group r + global polish via GPU PyTorch L-BFGS or Adam keeping e2 <= 0.0193 and reducing Lambda
        # Let's run quick 2-body exact Rank-2 sweep on words[N:]
        u_2b_t = decode_batch(words[N:]).reshape(R, B, N)
        V_all = (u_2b_t[:, :, tr_t] * u_2b_t[:, :, tc_t]) * mu_t[None, None, :]  # (R, B, M)
        Y_r = torch.einsum("rbc,rbm->rcm", w_t, V_all)  # (R, C, M)
        Y = Y_r.reshape(R * C, -1).T  # (M, RC)
        D = Y @ Y.T - T_t
        e2_sq = float(torch.sum(D * D).item())
        print(f"[DISCRETE R{rnd}] start e2={math.sqrt(e2_sq):.6f}", flush=True)

        # Evaluate candidate moves across columns col=0..N-2 for all R*B rows at once in batches!
        edits_this_round = 0
        for col in range(N - 1):
            base_rows = words[N:].copy()
            cand_deltas = []
            cand_u = []
            for d_step in (-1, 1):
                mod_rows = base_rows.copy()
                mod_rows[:, col] = (mod_rows[:, col] + d_step) & mask
                u_mod = decode_batch(mod_rows)  # (RB, N)
                cand_u.append((d_step, u_mod))
            # Stack (2, R, B, M)
            best_gain = 0.0
            best_info = None
            for d_step, u_mod in cand_u:
                u_mod_rb = u_mod.reshape(R, B, N)
                V_mod = (u_mod_rb[:, :, tr_t] * u_mod_rb[:, :, tc_t]) * mu_t[None, None, :]
                dV = V_mod - V_all  # (R, B, M)
                # Compute exact Rank-2 Delta(e2^2):
                # z = sum_c w_{r,b,c} * Y_{r,c} = w @ Y_r  -> shape (R, B, M)
                z = torch.einsum("rbc,rcm->rbm", w_t, Y_r)  # (R, B, M)
                a2 = torch.sum(w_t * w_t, dim=2)  # (R, B)
                Dz = z @ D  # (R, B, M) (D symmetric)
                Dd = torch.einsum("rbm,mn->rbn", dV, D)
                gd = torch.sum(Dz * dV, dim=2)
                qd = torch.sum(Dd * dV, dim=2)
                z2 = torch.sum(z * z, dim=2)
                d2 = torch.sum(dV * dV, dim=2)
                zd = torch.sum(z * dV, dim=2)
                delta_e2sq = 4.0 * gd + 2.0 * a2 * qd + 2.0 * z2 * d2 + 2.0 * zd * zd + 4.0 * a2 * zd * d2 + (a2 * a2) * (d2 * d2)
                min_val, flat_idx = torch.min(delta_e2sq.reshape(-1), dim=0)
                mv = float(min_val.item())
                if mv < best_gain - 1e-12:
                    best_gain = mv
                    rb_i = int(flat_idx.item())
                    r_i, b_i = divmod(rb_i, B)
                    best_info = (r_i, b_i, d_step, u_mod_rb[r_i, b_i].clone(), V_mod[r_i, b_i].clone())
            if best_info is not None:
                r_i, b_i, d_step, new_u, new_V = best_info
                row_idx = N + r_i * B + b_i
                words[row_idx, col] = (int(words[row_idx, col]) + d_step) & mask
                dV_one = new_V - V_all[r_i, b_i]
                V_all[r_i, b_i] = new_V
                # Incremental Y_r and D update
                Y_r[r_i] += w_t[r_i, b_i, :, None] * dV_one[None, :]
                Y = Y_r.reshape(R * C, -1).T
                D = Y @ Y.T - T_t
                edits_this_round += 1

        # Step B: L-BFGS polish of (w, a) at fixed decoded V_all (no graph rebuild through trig)
        w_opt = w_t.clone().detach().requires_grad_(True)
        a_opt = torch.tensor(a_np, dtype=torch.float64, device=device, requires_grad=True)
        h1_thc_t = torch.tensor(data["h1_thc"], dtype=torch.float64, device=device)
        S_t = torch.tensor(data["S"], dtype=torch.float64, device=device)
        V_fixed = V_all.detach()
        u_1b_fixed = decode_batch(words[:N]).detach()
        opt = torch.optim.LBFGS([w_opt, a_opt], lr=1.0, max_iter=20, history_size=10, line_search_fn="strong_wolfe")
        for _ in range(8):
            def closure():
                opt.zero_grad()
                Y_loc = torch.einsum("rbc,rbm->rcm", w_opt, V_fixed).reshape(R * C, -1).T
                D_loc = Y_loc @ Y_loc.T - T_t
                e2_sq_v = torch.sum(D_loc * D_loc)
                x_pack = Y_loc @ a_opt.reshape(R * C)
                X_s = torch.zeros((N, N), dtype=torch.float64, device=device)
                v_s = x_pack / mu_t
                X_s[tr_t, tc_t] = v_s
                X_s[tc_t, tr_t] = v_s
                hp = h1_thc_t - 0.5 * int(data["electrons"]) * S_t + float(data["beta_1"]) * torch.eye(N, dtype=torch.float64, device=device) - X_s
                evals_l, evecs_l = torch.linalg.eigh(hp)
                with torch.no_grad():
                    ri, ci = linear_sum_assignment(-torch.abs(u_1b_fixed @ evecs_l).cpu().numpy())
                me_l = torch.empty_like(evals_l)
                me_l[torch.as_tensor(ri, device=device)] = evals_l[torch.as_tensor(ci, device=device)]
                F1_l = torch.einsum("j,jp,jq->pq", me_l, u_1b_fixed, u_1b_fixed) - hp
                e1_sq_v = torch.sum(F1_l * F1_l)
                tau_l = 1e-5
                sabs_l = lambda x: torch.sqrt(x * x + tau_l * tau_l)
                t_l = a_opt + torch.sum(w_opt, dim=1)
                lh1 = torch.sum(sabs_l(evals_l))
                Lam_l = lh1 + 0.25 * torch.sum((torch.sum(sabs_l(w_opt), dim=1) + sabs_l(t_l)) ** 2)
                eg = float(data["energy_upper"]) - (float(data["ecore"]) - int(data["electrons"]) * float(data["beta_1"]) - (lh1 - torch.sum(evals_l)) - 0.5 * torch.sum(a_opt * a_opt))
                lam_eff = torch.sqrt(torch.clamp(eg * (2.0 * Lam_l - eg), min=1e-12))
                e2_v = torch.sqrt(e2_sq_v + 1e-18)
                e1_v = torch.sqrt(e1_sq_v + 1e-18)
                pen2 = torch.relu(e2_v - 0.0194) ** 2 * 5e6 + e2_sq_v * 50.0
                pen1 = torch.relu(e1_v - 0.0190) ** 2 * 1e6
                pen_g = torch.relu(3.91495 - eg) ** 2 * 1e6
                loss = lam_eff + pen2 + pen1 + pen_g
                loss.backward()
                return loss
            opt.step(closure)
        w_t = w_opt.detach()
        w_np = w_t.cpu().numpy()
        a_np = a_opt.detach().cpu().numpy()

        # Step C: Greedy 1-body discrete refinement on words[:N]
        m_cur = exact_verify_numpy(words, None, edges_np, brot, w_np, a_np, data)
        if m_cur["e1"] > 0.0185:
            # 2-sweep 1-body polish
            u_1b_cur = decode_batch(words[:N]).detach().cpu().numpy()
            h1_prime = data["h1_thc"] - 0.5 * int(data["electrons"]) * data["S"] + float(data["beta_1"]) * np.eye(N) - np.einsum(
                "rc,rcpq->pq", a_np, np.einsum("tjp,tjq,tjl->tlpq", decode_batch(words[N:]).detach().cpu().numpy().reshape(R, B, N), decode_batch(words[N:]).detach().cpu().numpy().reshape(R, B, N), w_np)
            )
            ev, evec = np.linalg.eigh(h1_prime)
            ri, ci = linear_sum_assignment(-np.abs(u_1b_cur @ evec))
            me = np.empty_like(ev)
            me[ri] = ev[ci]
            H_rec = np.einsum("j,jp,jq->pq", me, u_1b_cur, u_1b_cur)
            diff = H_rec - h1_prime
            cur_f2 = float(np.sum(diff * diff))
            for _sw in range(2):
                for row in range(N):
                    lr = me[row]
                    ur = u_1b_cur[row].copy()
                    dnr = diff - lr * np.outer(ur, ur)
                    dnr_norm = float(np.sum(dnr * dnr))
                    for col in range(N - 1):
                        w0 = int(words[row, col])
                        bw, bf, bur = w0, cur_f2, ur
                        for d in (-1, 1):
                            wt = words[row].copy()
                            wt[col] = (w0 + d) & mask
                            ang = math.pi * (wt / scale)
                            v = np.zeros(N, dtype=np.float64)
                            v[0] = 1.0
                            for idx, (p, c) in enumerate(edges_np):
                                pv, cv = v[int(p)], v[int(c)]
                                co, si = math.cos(ang[idx]), math.sin(ang[idx])
                                v[int(p)], v[int(c)] = co * pv - si * cv, si * pv + co * cv
                            val = dnr_norm + lr * lr + 2.0 * lr * float(v @ dnr @ v)
                            if val < bf - 1e-13:
                                bf, bw, bur = val, int(wt[col]), v
                        if bw != w0:
                            words[row, col] = bw
                            ur = bur
                            cur_f2 = bf
                            diff = dnr + lr * np.outer(ur, ur)
                    u_1b_cur[row] = ur
            m_cur = exact_verify_numpy(words, None, edges_np, brot, w_np, a_np, data)

        print(
            f"[DISCRETE R{rnd}] edits={edits_this_round} e1={m_cur['e1']:.6f} e2={m_cur['e2']:.6f} "
            f"Lam={m_cur['Lambda']:.4f} Egap={m_cur['E_gap']:.6f} lam_eff={m_cur['lambda_eff']:.6f}",
            flush=True,
        )
        if edits_this_round == 0 and m_cur["e2"] <= 0.01995 and m_cur["e1"] <= 0.01995:
            break
    return words, w_np, a_np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, default="/content/femoco_compact.npz")
    ap.add_argument("--out", type=str, default="/content/dfthc_out")
    ap.add_argument("--R", type=int, default=16)
    ap.add_argument("--B", type=int, default=47)
    ap.add_argument("--C", type=int, default=28)
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--tree-mode", choices=["balanced", "weighted"], default="weighted")
    ap.add_argument("--cont-steps", type=int, default=1400)
    ap.add_argument("--qat-steps", type=int, default=1400)
    ap.add_argument("--discrete-rounds", type=int, default=10)
    ap.add_argument("--num-seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, CUDA={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'}", flush=True)

    raw = np.load(args.data, allow_pickle=False)
    data = {k: np.array(raw[k]) for k in raw.files}
    N = int(data["oei"].shape[0])
    R, B, C, brot = args.R, args.B, args.C, args.brot
    scale = 1 << (brot - 1)
    mask = (1 << brot) - 1

    t0 = time.time()
    T_t = torch.tensor(data["T_mat"], dtype=torch.float64, device=device)
    h1_thc_t = torch.tensor(data["h1_thc"], dtype=torch.float64, device=device)
    S_t = torch.tensor(data["S"], dtype=torch.float64, device=device)
    tr_t = torch.tensor(data["tril_r"], dtype=torch.long, device=device)
    tc_t = torch.tensor(data["tril_c"], dtype=torch.long, device=device)
    mu_t = torch.tensor(data["mult"], dtype=torch.float64, device=device)
    beta_1 = float(data["beta_1"])
    ecore = float(data["ecore"])
    electrons = int(data["electrons"])
    energy_upper = float(data["energy_upper"])

    # Quick multi-seed screen on continuous init
    best_seed_e2 = 1e9
    U_init, w_init = None, None
    for s_off in range(args.num_seeds):
        Uc, wc = exact_init_from_spectrum(
            data["T_mat"], data["tril_r"], data["tril_c"], data["mult"], N, R, B, C, device, seed=args.seed + 17 * s_off
        )
        Ut = torch.tensor(Uc, dtype=torch.float64, device=device)
        wt = torch.tensor(wc, dtype=torch.float64, device=device)
        Vt = (Ut[:, :, tr_t] * Ut[:, :, tc_t]) * mu_t[None, None, :]
        Yt = torch.einsum("rbc,rbm->rcm", wt, Vt).reshape(R * C, -1).T
        e2s = float(torch.linalg.norm(Yt @ Yt.T - T_t).item())
        if e2s < best_seed_e2:
            best_seed_e2 = e2s
            U_init, w_init = Uc, wc
    print(f"[SCREEN] Selected best seed e2={best_seed_e2:.6f}", flush=True)

    # Compute initial a_rc = 0
    U_param = torch.tensor(U_init, dtype=torch.float64, device=device, requires_grad=True)
    w_param = torch.tensor(w_init, dtype=torch.float64, device=device, requires_grad=True)
    a_param = torch.zeros((R, C), dtype=torch.float64, device=device, requires_grad=True)

    # Stage 1: Continuous DF-THC Optimization (Adam + cosine LR, optimizing e2, Lambda, E_gap)
    opt = torch.optim.Adam([
        {"params": [U_param], "lr": 1.5e-2},
        {"params": [w_param], "lr": 1.5e-2},
        {"params": [a_param], "lr": 2.0e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.cont_steps, eta_min=1e-4)

    best_cont = {"lambda_eff": 1e9, "e2": 1e9}
    best_cont_state = None
    for step in range(args.cont_steps):
        opt.zero_grad()
        U_norm = U_param / torch.linalg.norm(U_param, dim=2, keepdim=True)
        V_all = (U_norm[:, :, tr_t] * U_norm[:, :, tc_t]) * mu_t[None, None, :]
        Y = torch.einsum("rbc,rbm->rcm", w_param, V_all).reshape(R * C, -1).T
        D = Y @ Y.T - T_t
        e2_sq = torch.sum(D * D)
        e2 = torch.sqrt(e2_sq + 1e-18)

        x_sum_pack = Y @ a_param.reshape(R * C)
        X_sum = torch.zeros((N, N), dtype=torch.float64, device=device)
        vals = x_sum_pack / mu_t
        X_sum[tr_t, tc_t] = vals
        X_sum[tc_t, tr_t] = vals
        h1_prime = h1_thc_t - 0.5 * electrons * S_t + beta_1 * torch.eye(N, dtype=torch.float64, device=device) - X_sum
        evals = torch.linalg.eigvalsh(h1_prime)

        tau = 1e-4
        sabs = lambda x: torch.sqrt(x * x + tau * tau)
        t_rc = a_param + torch.sum(w_param, dim=1)
        lam_h1 = torch.sum(sabs(evals))
        lam_h2 = 0.25 * torch.sum((torch.sum(sabs(w_param), dim=1) + sabs(t_rc)) ** 2)
        Lam = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - torch.sum(evals)) - 0.5 * torch.sum(a_param * a_param)
        e_gap = energy_upper - e_sos
        lam_eff = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam - e_gap), min=1e-12))

        e2_target = 0.0175
        w_pen = 4e5 if step > 100 else 1e5
        loss = lam_eff + w_pen * torch.relu(e2 - e2_target) ** 2 + 2000.0 * e2_sq + 5e5 * torch.relu(3.91495 - e_gap) ** 2
        loss.backward()
        opt.step()
        sched.step()

        if step % 100 == 0 or step == args.cont_steps - 1:
            e2_v = float(e2.item())
            le_v = float(lam_eff.item())
            eg_v = float(e_gap.item())
            L_v = float(Lam.item())
            print(f"[CONT {step:4d}] e2={e2_v:.6f} lam_eff={le_v:.5f} Lam={L_v:.4f} Egap={eg_v:.6f} t={time.time()-t0:.1f}s", flush=True)
            if (e2_v <= 0.0190 and eg_v > 3.91490 and le_v < best_cont["lambda_eff"]) or (best_cont_state is None and e2_v < best_cont["e2"]):
                best_cont = {"step": step, "e2": e2_v, "lambda_eff": le_v, "Lambda": L_v, "E_gap": eg_v}
                best_cont_state = (U_norm.detach().cpu().numpy(), w_param.detach().cpu().numpy(), a_param.detach().cpu().numpy())
            if step % 200 == 0 and best_cont_state is not None:
                Uc_, wc_, ac_ = best_cont_state
                np.savez(out_dir / "ckpt_cont_latest.npz", U=Uc_, W=wc_, H2_I=ac_ + np.sum(wc_, axis=1), metrics=json.dumps(best_cont))

    U_c, w_c, a_c = best_cont_state
    X_c = np.einsum("tjp,tjq,tjl->tlpq", U_c, U_c, w_c, optimize=True)
    X_c = np.tril(X_c) + np.swapaxes(np.tril(X_c, k=-1), -1, -2)
    h1_p = data["h1_thc"] - 0.5 * electrons * data["S"] + beta_1 * np.eye(N) - np.einsum("rc,rcpq->pq", a_c, X_c)
    _, evec_p = np.linalg.eigh(h1_p)
    u_1b_np = evec_p.T.copy()
    edges = weighted_split_tree(np.sum((h1_p @ h1_p), axis=1)) if args.tree_mode == "weighted" else balanced_binary_tree(N)
    print(f"[TREE] Built {args.tree_mode} split tree on h1_prime", flush=True)

    # Exact Grid-Overlap DP initialization across ALL rows!
    u_all_cont = np.vstack([u_1b_np, U_c.reshape(R * B, N)])
    words_dp = dp_quantize_tree(u_all_cont, edges, brot)
    m_dp = exact_verify_numpy(words_dp, None, edges, brot, w_c, a_c, data)
    print(f"[PRE-QAT DP brot={brot}] e1={m_dp['e1']:.6f} e2={m_dp['e2']:.6f} lam_eff={m_dp['lambda_eff']:.5f}", flush=True)
    words_round = np.rint(encode_givens_angles_np(u_all_cont, edges) * scale).astype(np.int64) & mask
    m_r = exact_verify_numpy(words_round, None, edges, brot, w_c, a_c, data)
    print(f"[PRE-QAT RINT brot={brot}] e1={m_r['e1']:.6f} e2={m_r['e2']:.6f} lam_eff={m_r['lambda_eff']:.5f}", flush=True)
    theta_pi_init = (words_dp if max(m_dp["e1"], m_dp["e2"]) <= max(m_r["e1"], m_r["e2"]) else words_round) / scale

    # Stage 2: Angle-Space Hard-Forward QAT
    theta_param = torch.tensor(theta_pi_init, dtype=torch.float64, device=device, requires_grad=True)
    w_param = torch.tensor(w_c, dtype=torch.float64, device=device, requires_grad=True)
    a_param = torch.tensor(a_c, dtype=torch.float64, device=device, requires_grad=True)
    opt_qat = torch.optim.Adam([
        {"params": [theta_param], "lr": 6e-3},
        {"params": [w_param], "lr": 6e-3},
        {"params": [a_param], "lr": 8e-3},
    ])
    sched_qat = torch.optim.lr_scheduler.CosineAnnealingLR(opt_qat, T_max=args.qat_steps, eta_min=1e-4)

    step_grid = 1.0 / scale
    best_hard = {"score_ok": False, "lambda_eff": 1e9, "e12_max": 1e9}
    best_hard_pack = (words_dp.copy(), w_c.copy(), a_c.copy())

    for step in range(args.qat_steps):
        opt_qat.zero_grad()
        alpha = 0.5 * (1.0 - math.cos(math.pi * min(1.0, (step + 1) / max(1, int(0.85 * args.qat_steps)))))
        with torch.no_grad():
            t_quant = torch.round(theta_param / step_grid) * step_grid
        t_ste = theta_param + alpha * (t_quant - theta_param).detach()
        u_all_ste = reconstruct_u_torch(t_ste, edges)
        e2_sq, e1_sq, _, lam_eff, Lam, e_gap, _, _ = compute_metrics_torch(
            u_all_ste[N:].reshape(R, B, N),
            u_all_ste[:N],
            w_param, a_param, T_t, h1_thc_t, S_t, tr_t, tc_t, mu_t,
            beta_1, ecore, electrons, energy_upper, tau=1e-5,
        )
        e2_v = torch.sqrt(e2_sq + 1e-18)
        e1_v = torch.sqrt(e1_sq + 1e-18)
        loss = (
            lam_eff
            + 5e5 * torch.relu(e2_v - 0.0190) ** 2
            + 5e5 * torch.relu(e1_v - 0.0185) ** 2
            + 3000.0 * (e2_sq + e1_sq)
            + 5e5 * torch.relu(3.91495 - e_gap) ** 2
        )
        loss.backward()
        opt_qat.step()
        sched_qat.step()

        if step % 150 == 0 or step == args.qat_steps - 1:
            words_now = np.rint(theta_param.detach().cpu().numpy() * scale).astype(np.int64) & mask
            w_now = w_param.detach().cpu().numpy().copy()
            a_now = a_param.detach().cpu().numpy().copy()
            mh = exact_verify_numpy(words_now, None, edges, brot, w_now, a_now, data)
            print(
                f"[QAT {step:4d} a={alpha:.2f}] hard e1={mh['e1']:.6f} e2={mh['e2']:.6f} "
                f"lam_eff={mh['lambda_eff']:.5f} Lam={mh['Lambda']:.4f} Eg={mh['E_gap']:.6f}",
                flush=True,
            )
            ok = mh["e1"] <= 0.01999 and mh["e2"] <= 0.01999 and mh["Lambda"] > 49.0 and mh["E_gap"] > 3.914898
            e12_max = max(mh["e1"], mh["e2"])
            if (ok and (not best_hard["score_ok"] or mh["lambda_eff"] < best_hard["lambda_eff"])) or (
                not best_hard["score_ok"] and e12_max < best_hard["e12_max"]
            ):
                best_hard = dict(mh, score_ok=ok, e12_max=e12_max)
                best_hard_pack = (words_now.copy(), w_now, a_now)
                u_tmp = reconstruct_u_torch(torch.tensor(words_now / scale, dtype=torch.float64, device=device), edges).cpu().numpy()
                np.savez(
                    out_dir / "ckpt_latest.npz",
                    U=u_tmp[N:].reshape(R, B, N),
                    W=w_now,
                    H2_I=a_now + np.sum(w_now, axis=1),
                    tree_edges=edges,
                    angle_words=words_now,
                )

    words_fin, w_fin, a_fin = best_hard_pack
    words_fin, w_fin, a_fin = greedy_discrete_polish(
        words_fin, edges, brot, w_fin, a_fin, data, device, outer_rounds=args.discrete_rounds
    )
    m_fin = exact_verify_numpy(words_fin, None, edges, brot, w_fin, a_fin, data)
    print(f"\n[FINAL] R={R} B={B} C={C} brot={brot} -> {m_fin}", flush=True)

    u_fin = reconstruct_u_torch(torch.tensor(words_fin / scale, dtype=torch.float64, device=device), edges).cpu().numpy()
    np.savez(
        out_dir / f"cand_R{R}_B{B}_C{C}_b{brot}.npz",
        U=u_fin[N:].reshape(R, B, N),
        W=w_fin,
        H2_I=a_fin + np.sum(w_fin, axis=1),
        tree_edges=edges,
        angle_words=words_fin,
    )
    (out_dir / f"summary_R{R}_B{B}_C{C}_b{brot}.json").write_text(
        json.dumps({"R": R, "B": B, "C": C, "brot": brot, "tree_mode": args.tree_mode, "metrics": m_fin, "elapsed_s": time.time() - t0}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
