#!/usr/bin/env python3
"""Phase 2 Diag Kernel 1 (zhuating): Spectral-Cluster + Unbroken FP64 L-BFGS + Block-VarPro
for (R=9, B=95, C=48) and (R=10, B=79, C=46) at n_sel=10."""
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

torch.set_num_threads(4)
torch.set_default_dtype(torch.float64)

COMP_CANDS = glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True)
assert COMP_CANDS, f"Cannot find dfthcsos verifier in /kaggle/input"
VER_ROOT = str(Path(COMP_CANDS[0]).resolve().parents[1])
if VER_ROOT not in sys.path:
    sys.path.insert(0, VER_ROOT)

from dfthcsos.scoreinfra import dfthc_math, reference

OUT = Path("/kaggle/working")
SHAPES = [
    ("R12_B63_C44", 12, 63, 44, 260.0, 11.5),
    ("R16_B47_C28", 16, 47, 28, 260.0, 11.5),
]


def balanced_binary_tree(N: int) -> np.ndarray:
    return np.array([((c - 1) // 2, c) for c in range(1, N)], dtype=np.int64)


def encode_givens(u_mat: np.ndarray, edges: np.ndarray) -> np.ndarray:
    A, N = u_mat.shape
    v = np.array(u_mat, dtype=np.float64, copy=True)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)
    th = np.zeros((A, N - 1), dtype=np.float64)
    for idx in range(len(edges) - 1, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        xp, xc = v[:, p].copy(), v[:, c].copy()
        t = np.mod(np.arctan2(xc, xp), 2.0 * np.pi)
        th[:, idx] = t / np.pi
        v[:, p] = np.hypot(xp, xc)
        v[:, c] = 0.0
    return th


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
    print(f"Built T_mat ({T_mat.shape}) + eigh in {time.time() - t0:.2f}s", flush=True)
    return dict(
        N=N, ref=ref, S=S, beta_1=beta_1, h1_thc=h1_thc,
        tril_r=tril_r, tril_c=tril_c, mult=mult,
        T_mat=T_mat, evals=evals, evecs=evecs,
        T_norm_sq=float(np.sum(T_mat * T_mat)),
    )


def svec_atoms(u: np.ndarray, tril_r: np.ndarray, tril_c: np.ndarray, mult: np.ndarray) -> np.ndarray:
    """u: (..., N) -> (..., M_pair) matching T_mat metric."""
    return (u[..., tril_r] * u[..., tril_c]) * mult


def px_fit_group(P_r: np.ndarray, D_r: np.ndarray, C: int, ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """P_r: (B, M_pair), D_r: (M_pair, M_pair) -> w_r (B, C), X_r (C, M_pair)."""
    U_p, s_p, Vt_p = np.linalg.svd(P_r.T, full_matrices=False)  # (M_pair, B)
    tol = max(1e-10, 1e-8 * float(s_p[0]))
    rk = int(np.sum(s_p > tol))
    Q_r = U_p[:, :rk]
    G_r = Q_r.T @ D_r @ Q_r
    G_r = 0.5 * (G_r + G_r.T)
    ev, ec = np.linalg.eigh(G_r)
    top_idx = np.argsort(ev)[::-1][:C]
    ev_top = np.maximum(ev[top_idx], 0.0)
    M_tgt = ec[:, top_idx] * np.sqrt(ev_top)[None, :]  # (rk, C)
    if rk < C:
        M_tgt = np.pad(M_tgt, ((0, 0), (0, C - rk)))
        ev_top = np.pad(ev_top, (0, C - rk))
    s_sub = s_p[:rk]
    scale = s_sub / (s_sub * s_sub + (ridge * float(s_p[0])) ** 2)
    w_r = (Vt_p[:rk, :].T * scale[None, :]) @ M_tgt  # (B, C)
    X_r = w_r.T @ P_r  # (C, M_pair)
    return w_r, X_r


def varpro_sweeps(u: np.ndarray, w: np.ndarray, T_mat: np.ndarray, tril_r, tril_c, mult, C: int, n_sweeps: int = 8) -> np.ndarray:
    R, B, _ = u.shape
    P = svec_atoms(u, tril_r, tril_c, mult)  # (R, B, M)
    X_list = [w[r].T @ P[r] for r in range(R)]
    for _ in range(n_sweeps):
        for r in range(R):
            other = np.concatenate([X_list[s] for s in range(R) if s != r], axis=0)
            D_r = T_mat - other.T @ other
            w[r], X_list[r] = px_fit_group(P[r], D_r, C)
    return w


def jacobi_oc_crush(w: np.ndarray, W_nat: np.ndarray, n_sweeps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(C) pair rotation minimizing 0.25 * sum_c (sum_b |w_bc| + |W_nat_c + sum_b w_bc|)^2."""
    w = w.copy()
    W_nat = W_nat.copy()
    R, B, C = w.shape
    thetas = np.linspace(-0.25 * np.pi, 0.25 * np.pi, 65)
    cs = np.cos(thetas)[None, :]
    sn = np.sin(thetas)[None, :]
    pairs = list(combinations(range(C), 2))
    for r in range(R):
        wr = w[r]
        wBr = W_nat[r] + wr.sum(axis=0)
        cur_val = float(np.sum((np.sum(np.abs(wr), axis=0) + np.abs(wBr)) ** 2))
        for _ in range(n_sweeps):
            improved = False
            for i, j in pairs:
                wi, wj = wr[:, i:i+1], wr[:, j:j+1]
                Bi, Bj = wBr[i], wBr[j]
                wi_new = wi * cs + wj * sn
                wj_new = -wi * sn + wj * cs
                Bi_new = Bi * cs[0] + Bj * sn[0]
                Bj_new = -Bi * sn[0] + Bj * cs[0]
                score_ij = (np.sum(np.abs(wi_new), axis=0) + np.abs(Bi_new)) ** 2 + (
                    np.sum(np.abs(wj_new), axis=0) + np.abs(Bj_new)
                ) ** 2
                best_k = int(np.argmin(score_ij))
                old_ij = (np.sum(np.abs(wr[:, i])) + abs(Bi)) ** 2 + (np.sum(np.abs(wr[:, j])) + abs(Bj)) ** 2
                if float(score_ij[best_k]) < old_ij - 1e-12:
                    c0, s0 = float(cs[0, best_k]), float(sn[0, best_k])
                    wi0, wj0 = wr[:, i].copy(), wr[:, j].copy()
                    wr[:, i] = wi0 * c0 + wj0 * s0
                    wr[:, j] = -wi0 * s0 + wj0 * c0
                    W_nat[r, i], W_nat[r, j] = W_nat[r, i] * c0 + W_nat[r, j] * s0, -W_nat[r, i] * s0 + W_nat[r, j] * c0
                    wBr = W_nat[r] + wr.sum(axis=0)
                    improved = True
            if not improved:
                break
        w[r] = wr
    return w, W_nat


def spectral_cluster_init(prob: dict, R: int, B: int, C: int, seed: int = 42):
    rng = np.random.default_rng(seed)
    N = prob["N"]
    tril_r, tril_c, mult = prob["tril_r"], prob["tril_c"], prob["mult"]
    T_mat, evals, evecs = prob["T_mat"], prob["evals"], prob["evecs"]
    pos_idx = np.flatnonzero(evals > 1e-8)[::-1]
    n_modes = min(len(pos_idx), max(R * C, 380))
    orb_list, wt_list = [], []
    for m_idx in pos_idx[:n_modes]:
        lam = float(evals[m_idx])
        v = evecs[:, m_idx]
        L = np.zeros((N, N), dtype=np.float64)
        vals = v / mult
        L[tril_r, tril_c] = vals
        L[tril_c, tril_r] = vals
        lv, le = np.linalg.eigh(L)
        order = np.argsort(np.abs(lv))[::-1][:8]
        for j in order:
            w_val = math.sqrt(lam) * abs(float(lv[j]))
            if w_val > 1e-4:
                orb_list.append(le[:, j].copy())
                wt_list.append(w_val)
    orbs = np.asarray(orb_list, dtype=np.float64)
    wts = np.asarray(wt_list, dtype=np.float64)
    # Sign-aligned spherical k-means into R clusters using svec features!
    feats = svec_atoms(orbs, tril_r, tril_c, mult)  # unit-norm symmetric tensors (up to sqrt)
    feats /= np.maximum(np.linalg.norm(feats, axis=1, keepdims=True), 1e-12)
    # Greedy farthest-first weighted centroid init
    cents = [feats[0].copy()]
    min_d = np.sum((feats - cents[0]) ** 2, axis=1)
    for _ in range(1, R):
        nxt = int(np.argmax(min_d * wts))
        cents.append(feats[nxt].copy())
        d = np.sum((feats - cents[-1]) ** 2, axis=1)
        min_d = np.minimum(min_d, d)
    C_mat = np.stack(cents, axis=0)
    for _ in range(25):
        sim = feats @ C_mat.T
        labels = np.argmax(sim, axis=1)
        for r in range(R):
            mask = labels == r
            if np.any(mask):
                c_new = (wts[mask, None] * feats[mask]).sum(axis=0)
                C_mat[r] = c_new / max(np.linalg.norm(c_new), 1e-12)

    u = np.zeros((R, B, N), dtype=np.float64)
    for r in range(R):
        idx = np.flatnonzero(labels == r)
        # Rank candidate orbitals in cluster r by cluster weight, build diverse non-colinear set of B atoms
        chosen = []
        if len(idx) > 0:
            sub_ord = idx[np.argsort(-wts[idx])]
            # Add weighted SVD directions of orbitals first, plus diverse top representatives
            for i in sub_ord:
                v = orbs[i]
                if not chosen:
                    chosen.append(v.copy())
                else:
                    # Keep if not almost identical to existing
                    dots = np.max(np.abs(np.asarray(chosen) @ v))
                    if dots < 0.992:
                        chosen.append(v.copy())
                if len(chosen) >= B:
                    break
        while len(chosen) < B:
            # Fill with distinct top-weighted directions + mild perturbation
            base_v = orbs[rng.integers(0, min(len(orbs), 150))]
            v = base_v + 0.35 * rng.normal(size=N)
            v /= np.linalg.norm(v)
            chosen.append(v)
        u[r] = np.stack(chosen[:B], axis=0)

    w = np.zeros((R, B, C), dtype=np.float64)
    P = svec_atoms(u, tril_r, tril_c, mult)
    D_rem = T_mat.copy()
    for r in range(R):
        w[r], X_r = px_fit_group(P[r], D_rem, C)
        D_rem = D_rem - X_r.T @ X_r
    w = varpro_sweeps(u, w, T_mat, tril_r, tril_c, mult, C, n_sweeps=10)
    W_nat = -0.5 * w.sum(axis=1)
    w, W_nat = jacobi_oc_crush(w, W_nat, n_sweeps=8)
    return u, w, W_nat


def eval_cont_full(prob: dict, u: np.ndarray, w: np.ndarray, W_nat: np.ndarray) -> dict:
    R, B, C = w.shape
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    Xf = np.concatenate([w[r].T @ P[r] for r in range(R)], axis=0)
    G = Xf @ Xf.T
    TY = Xf @ prob["T_mat"]
    e2_sq = float(np.sum(G * G) - 2.0 * np.sum(Xf * TY) + prob["T_norm_sq"])
    e2_mha = math.sqrt(max(0.0, e2_sq)) * 1000.0
    lh2 = dfthc_math.lambda_h2(w, W_nat)

    X_rc = dfthc_math.reconstruct_x(u, w)
    X_rc = np.tril(X_rc) + np.swapaxes(np.tril(X_rc, k=-1), -1, -2)
    h1_prime = dfthc_math.build_h1_prime(prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_nat, X_rc)
    _, evecs_h1 = np.linalg.eigh(h1_prime)
    u_all = np.vstack([evecs_h1.T, u.reshape(-1, prob["N"])])
    res_vec = dfthc_math.evaluate_dfthc_vectors(
        u_all, w, W_nat, prob["S"], prob["beta_1"], prob["ref"], energy_upper=float(reference.UPPER_ENERGY)
    )
    conds = []
    for r in range(R):
        sv = np.linalg.svd(P[r], compute_uv=False)
        conds.append(float(sv[0] / max(sv[-1], 1e-12)))
    return dict(
        e2_fast_mha=e2_mha,
        e1_mha=float(res_vec["error_1"]) * 1000.0,
        e2_mha=float(res_vec["error_2"]) * 1000.0,
        lam_h2=lh2,
        Lambda=float(res_vec["Lambda"]),
        E_gap=float(res_vec["E_gap"]),
        lam_eff=float(res_vec["lambda_eff"]),
        gap_in_domain=bool(res_vec["gap_in_domain"]),
        max_cond_P=max(conds),
        med_cond_P=float(np.median(conds)),
        max_w_norm=float(max(np.linalg.norm(w[r]) for r in range(R))),
    )


def optimize_shape(prob: dict, name: str, R: int, B: int, C: int, lam_cap: float, budget_min: float):
    t_start = time.time()
    print(f"\n==================== {name} ({R},{B},{C}) A={76+R*B} RC={R*C} ====================", flush=True)
    u_cur, w_cur, W_cur = spectral_cluster_init(prob, R, B, C, seed=20261206)
    st0 = eval_cont_full(prob, u_cur, w_cur, W_cur)
    print(f"[INIT {name}] e2={st0['e2_mha']:.4f} mHa, lam_h2={st0['lam_h2']:.2f}, lam_eff={st0['lam_eff']:.3f}, gap={st0['E_gap']:.3f}, med_condP={st0['med_cond_P']:.1f}", flush=True)

    T_t = torch.from_numpy(prob["T_mat"])
    tr_t = torch.from_numpy(prob["tril_r"].astype(np.int64))
    tc_t = torch.from_numpy(prob["tril_c"].astype(np.int64))
    m_t = torch.from_numpy(prob["mult"])
    T_norm_sq = prob["T_norm_sq"]

    def make_params(u_np, w_np, W_np):
        return (
            torch.nn.Parameter(torch.from_numpy(u_np.copy())),
            torch.nn.Parameter(torch.from_numpy(w_np.copy())),
            torch.nn.Parameter(torch.from_numpy(W_np.copy())),
        )

    def forward_loss(u_p, w_p, W_p, lcap):
        un = u_p / torch.clamp(torch.linalg.norm(u_p, dim=-1, keepdim=True), min=1e-12)
        P = (un[:, :, tr_t] * un[:, :, tc_t]) * m_t[None, None, :]
        Xf = torch.bmm(w_p.transpose(1, 2), P).reshape(R * C, len(tr_t))
        G = Xf @ Xf.T
        TY = Xf @ T_t
        e2_sq = torch.sum(G * G) - 2.0 * torch.sum(Xf * TY) + T_norm_sq
        wB = W_p + w_p.sum(dim=1)
        lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
        loss = e2_sq + 1e-6 * torch.relu(lh2 - lcap) ** 2
        return loss, e2_sq, lh2

    # Stage 1: Adam warmup (~2.2 min or 1200 steps)
    u_p, w_p, W_p = make_params(u_cur, w_cur, W_cur)
    opt_a = torch.optim.Adam([u_p, w_p, W_p], lr=0.015)
    sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=1200, eta_min=0.002)
    t_adam = time.time()
    for step in range(1200):
        if time.time() - t_adam > 135.0:
            break
        opt_a.zero_grad()
        loss, e2_sq, lh2 = forward_loss(u_p, w_p, W_p, lam_cap)
        loss.backward()
        opt_a.step()
        sch_a.step()
        if step % 300 == 299 or step == 0:
            print(f"  [Adam {step+1:4d}] ({time.time()-t_start:5.1f}s) e2={math.sqrt(max(0.0, float(e2_sq)))*1000:.4f} mHa, lh2={float(lh2):.2f}", flush=True)
    u_cur = u_p.detach().numpy()
    u_cur /= np.maximum(np.linalg.norm(u_cur, axis=-1, keepdims=True), 1e-12)
    w_cur = w_p.detach().numpy()
    W_cur = W_p.detach().numpy()
    del opt_a, u_p, w_p, W_p

    w_cur = varpro_sweeps(u_cur, w_cur, prob["T_mat"], prob["tril_r"], prob["tril_c"], prob["mult"], C, n_sweeps=6)
    w_cur, W_cur = jacobi_oc_crush(w_cur, W_cur, n_sweeps=8)
    best_st = eval_cont_full(prob, u_cur, w_cur, W_cur)
    best_u, best_w, best_W = u_cur.copy(), w_cur.copy(), W_cur.copy()
    print(f"[POST-ADAM {name}] e2={best_st['e2_mha']:.4f} mHa, lh2={best_st['lam_h2']:.2f}, lam_eff={best_st['lam_eff']:.3f}, gap={best_st['E_gap']:.3f}", flush=True)

    # Stage 2: Unbroken long L-BFGS rounds (history_size=80, max_iter=1500 per block)
    deadline = t_start + budget_min * 60.0
    blk = 0
    while time.time() < deadline - 25.0 and blk < 12:
        u_p, w_p, W_p = make_params(u_cur, w_cur, W_cur)
        opt_l = torch.optim.LBFGS([u_p, w_p, W_p], lr=1.0, max_iter=800, history_size=80, line_search_fn="strong_wolfe")
        it_cnt = [0]
        def clos():
            opt_l.zero_grad()
            loss, _, _ = forward_loss(u_p, w_p, W_p, lam_cap)
            loss.backward()
            it_cnt[0] += 1
            return loss
        opt_l.step(clos)
        u_cur = u_p.detach().numpy()
        u_cur /= np.maximum(np.linalg.norm(u_cur, axis=-1, keepdims=True), 1e-12)
        w_cur = w_p.detach().numpy()
        W_cur = W_p.detach().numpy()
        del opt_l, u_p, w_p, W_p

        w_vp = varpro_sweeps(u_cur, w_cur.copy(), prob["T_mat"], prob["tril_r"], prob["tril_c"], prob["mult"], C, n_sweeps=4)
        w_vp, W_vp = jacobi_oc_crush(w_vp, W_cur.copy(), n_sweeps=8)
        st_l = eval_cont_full(prob, u_cur, w_cur, W_cur)
        st_vp = eval_cont_full(prob, u_cur, w_vp, W_vp)
        if st_vp["e2_mha"] < st_l["e2_mha"] + 0.1 and st_vp["lam_h2"] <= st_l["lam_h2"] + 5.0:
            w_cur, W_cur, st_now = w_vp, W_vp, st_vp
        else:
            st_now = st_l
        if st_now["e2_mha"] < best_st["e2_mha"]:
            best_st, best_u, best_w, best_W = st_now, u_cur.copy(), w_cur.copy(), W_cur.copy()
        print(f"  [LBFGS blk={blk:2d}] evals={it_cnt[0]:4d} ({time.time()-t_start:5.1f}s) | e2={st_now['e2_mha']:.4f} mHa | lh2={st_now['lam_h2']:.2f} | lam_eff={st_now['lam_eff']:.3f} | gap={st_now['E_gap']:.3f} | cond={st_now['med_cond_P']:.1f}/{st_now['max_cond_P']:.1f}", flush=True)
        np.savez_compressed(OUT / f"{name}_cont.npz", u_2b=best_u, w=best_w, W_nat=best_W, R=R, B=B, C=C)
        blk += 1
        if st_now["e2_mha"] < 14.0 and blk >= 3:
            break

    # Quick 7-bit balanced-tree snap + VarPro check to measure discrete cliff on this basin!
    edges = balanced_binary_tree(prob["N"])
    th = encode_givens(best_u.reshape(-1, prob["N"]), edges)
    words = np.mod(np.round(th * 64.0).astype(np.int64), 128)
    u_q = dfthc_math.reconstruct_u_vectors(words / 64.0, edges).reshape(R, B, prob["N"])
    w_q = varpro_sweeps(u_q, best_w.copy(), prob["T_mat"], prob["tril_r"], prob["tril_c"], prob["mult"], C, n_sweeps=8)
    w_q, W_q = jacobi_oc_crush(w_q, best_W.copy(), n_sweeps=8)
    st_q = eval_cont_full(prob, u_q, w_q, W_q)
    print(f"[7-BIT SNAP {name}] e2_hard_vp={st_q['e2_mha']:.4f} mHa (cliff={st_q['e2_mha']-best_st['e2_mha']:+.4f}), lh2={st_q['lam_h2']:.2f}, lam_eff={st_q['lam_eff']:.3f}", flush=True)
    return dict(name=name, R=R, B=B, C=C, cont=best_st, snap_7bit=st_q, elapsed_s=round(time.time() - t_start, 1))


def main():
    prob = build_problem()
    results = []
    for name, R, B, C, lcap, bmin in SHAPES:
        results.append(optimize_shape(prob, name, R, B, C, lcap, bmin))
        (OUT / "summary.json").write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    print("DONE P2_CONT B63_B47!", flush=True)


if __name__ == "__main__":
    main()
