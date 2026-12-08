#!/usr/bin/env python3
"""Generate 3 self-contained Kaggle Phase 3 Fast-Engine DF-THC kernels."""
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
H8_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/h8_standalone_brot.py")
B64_H8 = base64.b64encode(gzip.compress(H8_PATH.read_bytes())).decode("ascii")

KERNELS = [
    ("p3_r12_b63_c44", "jiyujia/qcc-chem-p3-r12-b63-c44-20261206", 12, 63, 44),
    ("p3_r16_b47_c28", "zhuating/qcc-chem-p3-r16-b47-c28-20261206", 16, 47, 28),
    ("p3_r15_b63_c32", "ccjjllt/qcc-chem-p3-r15-b63-c32-20261206", 15, 63, 32),
]

TEMPLATE = r'''#!/usr/bin/env python3
"""Phase 3 Fast-Engine DF-THC: Matrix-Support Cluster Init + FP32 V_K L-BFGS + W_nat Solver + Group-Span Leakage QAT."""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import base64
import glob
import gzip
import json
import math
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_num_threads(4)

R_VAL = __R_VAL__
B_VAL = __B_VAL__
C_VAL = __C_VAL__
KERNEL_TAG = "__TAG__"
B64_H8 = "__B64_H8__"

OUT = Path("/kaggle/working")


def _find_comp() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation"),
    ):
        if (p / "verifiers" / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    assert hits, "Cannot find competition files in /kaggle/input"
    return Path(hits[0]).parent.parent.parent


COMP = _find_comp()
sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers"), str(OUT)]
import kickmix as km
assert hasattr(km, "Circuit"), f"Wrong kickmix: {km.__file__}"

from dfthcsos.scoreinfra import dfthc_math, reference
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1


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
        th[:, idx] = np.mod(np.arctan2(xc, xp), 2.0 * np.pi) / np.pi
        v[:, p] = np.hypot(xp, xc)
        v[:, c] = 0.0
    return th


def svec_atoms(u: np.ndarray, tril_r: np.ndarray, tril_c: np.ndarray, mult: np.ndarray) -> np.ndarray:
    return (u[..., tril_r] * u[..., tril_c]) * mult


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
    H1_base = h1_thc - 0.5 * int(ref["electrons"]) * S + beta_1 * np.eye(N)

    tril_r, tril_c = np.tril_indices(N)
    mult = np.where(tril_r == tril_c, 1.0, math.sqrt(2.0))
    diag = np.arange(N)
    T_eff = tei.copy()
    T_eff[:, :, diag, diag] += 0.5 * S[:, :, None]
    T_eff[diag, diag, :, :] += 0.5 * S[None, :, :]
    T_mat = T_eff[tril_r[:, None], tril_c[:, None], tril_r[None, :], tril_c[None, :]] * (mult[:, None] * mult[None, :])
    T_mat = 0.5 * (T_mat + T_mat.T)
    del T_eff

    evals, evecs = np.linalg.eigh(T_mat)
    # Sort descending positive modes for V_K!
    pos_idx = np.flatnonzero(evals > 0.0)[::-1]
    V_full = evecs[:, pos_idx] * np.sqrt(evals[pos_idx])[None, :]
    V550 = V_full[:, :550].astype(np.float32)
    V950 = V_full[:, :950].astype(np.float64)
    T550_sq = float(np.sum(evals[pos_idx[:550]] ** 2))
    T950_sq = float(np.sum(evals[pos_idx[:950]] ** 2))
    print(f"Loaded FeMoCo & eigh(T_mat) in {time.time()-t0:.2f}s | T550_psd={math.sqrt(max(0, np.sum(evals**2)-T550_sq))*1000:.3f} mHa | T950_psd={math.sqrt(max(0, np.sum(evals**2)-T950_sq))*1000:.3f} mHa", flush=True)
    return dict(
        N=N, ref=ref, shifts=shifts, S=S, beta_1=beta_1, h1_thc=h1_thc, H1_base=H1_base,
        tril_r=tril_r, tril_c=tril_c, mult=mult, T_mat=T_mat,
        evals=evals, evecs=evecs, pos_idx=pos_idx,
        V550=V550, V950=V950, T550_sq=T550_sq, T950_sq=T950_sq,
        T_norm_sq=float(np.sum(T_mat * T_mat)),
    )


def px_fit_group(P_r: np.ndarray, D_r: np.ndarray, C: int, ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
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


def varpro_sweeps(u: np.ndarray, w: np.ndarray, prob: dict, C: int, n_sweeps: int = 8) -> np.ndarray:
    R = u.shape[0]
    w = w.copy()
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    X_list = [w[r].T @ P[r] for r in range(R)]
    for _ in range(n_sweeps):
        for r in range(R):
            other = np.concatenate([X_list[s] for s in range(R) if s != r], axis=0)
            D_r = prob["T_mat"] - other.T @ other
            w[r], X_list[r] = px_fit_group(P[r], D_r, C)
    return w


def jacobi_oc_crush(w: np.ndarray, W_nat: np.ndarray, n_sweeps: int = 8) -> tuple[np.ndarray, np.ndarray]:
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


def solve_W_nat(u: np.ndarray, w: np.ndarray, prob: dict, W_init: np.ndarray | None = None) -> np.ndarray:
    """Solve W_nat (R, C) at fixed (u, w) minimizing exact lambda_eff subject to E_gap >= 3.91495."""
    R, _, C = w.shape
    X_rc = dfthc_math.reconstruct_x(u, w)
    X_rc = np.tril(X_rc) + np.swapaxes(np.tril(X_rc, k=-1), -1, -2)
    X_flat = X_rc.reshape(-1, prob["N"] * prob["N"])
    if W_init is None:
        W_ls, *_ = np.linalg.lstsq(X_flat.T, prob["H1_base"].ravel(), rcond=1e-4)
        W0 = W_ls.reshape(R, C)
    else:
        W0 = W_init.copy()

    H1_b_t = torch.from_numpy(prob["H1_base"]).to(torch.float64)
    X_t = torch.from_numpy(X_rc).to(torch.float64)
    w_sum_t = torch.from_numpy(w.sum(axis=1)).to(torch.float64)
    w_l1_t = torch.from_numpy(np.linalg.norm(w, ord=1, axis=1)).to(torch.float64)
    ecore = float(prob["ref"]["ecore"])
    nelec = int(prob["ref"]["electrons"])
    beta_1 = float(prob["beta_1"])
    eup = float(reference.UPPER_ENERGY)

    W_p = torch.nn.Parameter(torch.from_numpy(W0.copy()).to(torch.float64))
    opt = torch.optim.LBFGS([W_p], lr=1.0, max_iter=200, history_size=40, line_search_fn="strong_wolfe")
    def clos():
        opt.zero_grad()
        h1p = H1_b_t - torch.einsum("rc,rcpq->pq", W_p, X_t)
        ev = torch.linalg.eigvalsh(h1p)
        lam1 = torch.sum(torch.sqrt(ev * ev + 1e-12))
        wB = W_p + w_sum_t
        lam2 = 0.25 * torch.sum((w_l1_t + torch.sqrt(wB * wB + 1e-12)) ** 2)
        Lam = lam1 + lam2
        e_sos = ecore - nelec * beta_1 - (lam1 - torch.sum(ev)) - 0.5 * torch.sum(W_p * W_p)
        e_gap = eup - e_sos
        rad = torch.clamp(e_gap * (2.0 * Lam - e_gap), min=1e-6)
        lam_eff = torch.sqrt(rad)
        pen = 5000.0 * torch.relu(3.91495 - e_gap) ** 2 + 100.0 * torch.relu(e_gap - 5.0) ** 2
        loss = lam_eff + pen
        loss.backward()
        return loss
    opt.step(clos)
    return W_p.detach().numpy().astype(np.float64)


def matrix_support_cluster_init(prob: dict, R: int, B: int, C: int, seed: int = 42):
    """Cluster top R*C eigenmatrices L_k by orbital density S_k = L_k @ L_k into R groups of C."""
    rng = np.random.default_rng(seed)
    N = prob["N"]
    K_tot = min(len(prob["pos_idx"]), R * C)
    pos_idx = prob["pos_idx"][:K_tot]
    L_mats = np.zeros((K_tot, N, N), dtype=np.float64)
    S_feats = np.zeros((K_tot, N * N), dtype=np.float64)
    lams = np.zeros(K_tot, dtype=np.float64)
    for k, m_idx in enumerate(pos_idx):
        lams[k] = float(prob["evals"][m_idx])
        vals = prob["evecs"][:, m_idx] / prob["mult"]
        L = np.zeros((N, N), dtype=np.float64)
        L[prob["tril_r"], prob["tril_c"]] = vals
        L[prob["tril_c"], prob["tril_r"]] = vals
        L_mats[k] = L
        Sk = (L @ L).ravel()
        S_feats[k] = Sk / max(np.linalg.norm(Sk), 1e-12)

    # Balanced k-means into R clusters with capacity C
    cents = [S_feats[0].copy()]
    min_d = np.sum((S_feats - cents[0]) ** 2, axis=1)
    for _ in range(1, R):
        nxt = int(np.argmax(min_d * lams))
        cents.append(S_feats[nxt].copy())
        min_d = np.minimum(min_d, np.sum((S_feats - cents[-1]) ** 2, axis=1))
    C_mat = np.stack(cents, axis=0)
    labels = np.zeros(K_tot, dtype=np.int64)
    for _ in range(25):
        sim = S_feats @ C_mat.T
        order = np.argsort(-np.max(sim, axis=1))
        counts = np.zeros(R, dtype=np.int64)
        cap = (K_tot + R - 1) // R
        for k in order:
            r_ord = np.argsort(-sim[k])
            for rr in r_ord:
                if counts[rr] < cap:
                    labels[k] = rr
                    counts[rr] += 1
                    break
        for r in range(R):
            mask = labels == r
            if np.any(mask):
                c_new = (lams[mask, None] * S_feats[mask]).sum(axis=0)
                C_mat[r] = c_new / max(np.linalg.norm(c_new), 1e-12)

    u = np.zeros((R, B, N), dtype=np.float64)
    for r in range(R):
        idx = np.flatnonzero(labels == r)
        chosen = []
        if len(idx):
            # 1) Dominant eigenbasis of pooled cluster energy matrix M_r
            M_r = np.sum(lams[idx, None, None] * (L_mats[idx] @ L_mats[idx]), axis=0)
            _, ev_m = np.linalg.eigh(M_r)
            n_main = min(B // 2 + 10, N, B)
            for j in range(N - 1, N - 1 - n_main, -1):
                chosen.append(ev_m[:, j].copy())
            # 2) Individual dominant eigenvectors from largest modes in cluster (for non-commuting richness!)
            sub_ord = idx[np.argsort(-lams[idx])]
            for k in sub_ord:
                lv, le = np.linalg.eigh(L_mats[k])
                for j in np.argsort(-np.abs(lv))[:4]:
                    v = le[:, j]
                    if np.max(np.abs(np.asarray(chosen) @ v)) < 0.985:
                        chosen.append(v.copy())
                    if len(chosen) >= B:
                        break
                if len(chosen) >= B:
                    break
        while len(chosen) < B:
            v = rng.normal(size=N)
            chosen.append(v / np.linalg.norm(v))
        u[r] = np.stack(chosen[:B], axis=0)

    w = np.zeros((R, B, C), dtype=np.float64)
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    D_rem = prob["T_mat"].copy()
    for r in range(R):
        w[r], X_r = px_fit_group(P[r], D_rem, C)
        D_rem = D_rem - X_r.T @ X_r
    w = varpro_sweeps(u, w, prob, C, n_sweeps=8)
    W_nat = solve_W_nat(u, w, prob)
    w, W_nat = jacobi_oc_crush(w, W_nat, n_sweeps=6)
    W_nat = solve_W_nat(u, w, prob, W_init=W_nat)
    return u, w, W_nat


def eval_exact(prob: dict, u: np.ndarray, w: np.ndarray, W_nat: np.ndarray, u1b: np.ndarray | None = None) -> dict:
    R = u.shape[0]
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    Xf = np.concatenate([w[r].T @ P[r] for r in range(R)], axis=0)
    G = Xf @ Xf.T
    TY = Xf @ prob["T_mat"]
    e2_sq = float(np.sum(G * G) - 2.0 * np.sum(Xf * TY) + prob["T_norm_sq"])
    e2_mha = math.sqrt(max(0.0, e2_sq)) * 1000.0
    lh2 = dfthc_math.lambda_h2(w, W_nat)

    X_rc = dfthc_math.reconstruct_x(u, w)
    X_rc = np.tril(X_rc) + np.swapaxes(np.tril(X_rc, k=-1), -1, -2)
    h1p = dfthc_math.build_h1_prime(prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_nat, X_rc)
    _, evecs_h1 = np.linalg.eigh(h1p)
    u1b_use = evecs_h1.T if u1b is None else u1b
    u_all = np.vstack([u1b_use, u.reshape(-1, prob["N"])])
    res_vec = dfthc_math.evaluate_dfthc_vectors(
        u_all, w, W_nat, prob["S"], prob["beta_1"], prob["ref"], energy_upper=float(reference.UPPER_ENERGY)
    )
    return dict(
        e2_fast_mha=e2_mha,
        e1_mha=float(res_vec["error_1"]) * 1000.0,
        e2_mha=float(res_vec["error_2"]) * 1000.0,
        lam_h2=lh2,
        Lambda=float(res_vec["Lambda"]),
        E_gap=float(res_vec["E_gap"]),
        lam_eff=float(res_vec["lambda_eff"]),
        gap_in_domain=bool(res_vec["gap_in_domain"]),
    )


def rank2_discrete_sweeps(prob: dict, words_2b: np.ndarray, edges: np.ndarray, w: np.ndarray, C: int, R: int, B: int, max_sweeps: int = 4):
    words = words_2b.copy()
    tr, tc, mult = prob["tril_r"], prob["tril_c"], prob["mult"]
    T_mat = prob["T_mat"]
    u_cur = dfthc_math.reconstruct_u_vectors(words / 64.0, edges).reshape(R, B, prob["N"])
    P_all = svec_atoms(u_cur, tr, tc, mult)
    X_all = np.concatenate([w[r].T @ P_all[r] for r in range(R)], axis=0)
    E = X_all.T @ X_all - T_mat

    for sweep in range(max_sweeps):
        w_norms = np.sum(w * w, axis=-1).reshape(-1)
        atom_order = np.argsort(-w_norms)
        accepted = 0
        for ab in atom_order:
            r, b = divmod(int(ab), B)
            v = w[r, b, :]
            vv = float(np.dot(v, v))
            if vv < 1e-14:
                continue
            X_r = X_all[r * C : (r + 1) * C, :]
            z_b = v @ X_r
            Ez = E @ z_b
            z2 = float(np.dot(z_b, z_b))
            p_old = P_all[r, b]
            w_row = words[ab]
            cands = np.repeat(w_row[None, :], (prob["N"] - 1) * 2, axis=0)
            for j in range(prob["N"] - 1):
                cands[2 * j, j] = (int(w_row[j]) - 1) & 127
                cands[2 * j + 1, j] = (int(w_row[j]) + 1) & 127
            u_c = dfthc_math.reconstruct_u_vectors(cands / 64.0, edges)
            P_c = svec_atoms(u_c, tr, tc, mult)
            D_c = P_c - p_old[None, :]
            ED_c = D_c @ E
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
                E += np.outer(z_b, d_win) + np.outer(d_win, z_b) + vv * np.outer(d_win, d_win)
                accepted += 1
        w = varpro_sweeps(u_cur, w, prob, C, n_sweeps=5)
        P_all = svec_atoms(u_cur, tr, tc, mult)
        X_all = np.concatenate([w[r].T @ P_all[r] for r in range(R)], axis=0)
        E = X_all.T @ X_all - T_mat
        e2_now = math.sqrt(max(0.0, float(np.sum(E * E)))) * 1000.0
        print(f"    [Rank2 sweep {sweep}] moves={accepted}, post-VarPro e2={e2_now:.4f} mHa", flush=True)
        if accepted == 0:
            break
    return words, u_cur, w


def greedy_coord_refine_onebody(words_init, edges, prob, W_nat, X_rc, max_sweeps=4):
    N = prob["N"]
    h1_prime = dfthc_math.build_h1_prime(prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_nat, X_rc)
    evals, evecs = np.linalg.eigh(h1_prime)
    words = words_init.copy()
    u_cur = dfthc_math.reconstruct_u_vectors(words / 64.0, edges)
    ri, ci = linear_sum_assignment(-np.abs(u_cur @ evecs))
    matched_evals = np.empty(N, dtype=np.float64)
    matched_evals[ri] = evals[ci]
    H_rec = np.einsum("j,jp,jq->pq", matched_evals, u_cur, u_cur)
    diff = H_rec - h1_prime
    cur_f2 = float(np.sum(diff * diff))
    for _ in range(max_sweeps):
        imp = 0
        for row in range(N):
            lam_r = matched_evals[row]
            u_r = u_cur[row].copy()
            diff_no_r = diff - lam_r * np.outer(u_r, u_r)
            for col in range(N - 1):
                w0 = int(words[row, col])
                best_w, best_f2, best_ur = w0, cur_f2, u_r
                for d in (-2, -1, 1, 2):
                    wc = (w0 + d) & 127
                    w_tmp = words[row].copy()
                    w_tmp[col] = wc
                    uc = dfthc_math.reconstruct_u_vectors((w_tmp / 64.0)[None, :], edges)[0]
                    val = float(np.sum(diff_no_r * diff_no_r) + lam_r * lam_r + 2.0 * lam_r * (uc @ diff_no_r @ uc))
                    if val < best_f2 - 1e-14:
                        best_f2, best_w, best_ur = val, wc, uc
                if best_w != w0:
                    words[row, col] = best_w
                    u_r, cur_f2 = best_ur, best_f2
                    diff = diff_no_r + lam_r * np.outer(u_r, u_r)
                    imp += 1
            u_cur[row] = u_r
        if imp == 0:
            break
    err1 = dfthc_math.h1_thc_reconstruction_error(u_cur, prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_nat, X_rc)
    return float(err1), words


def make_g_bhi(J: int) -> np.ndarray:
    lows16 = np.arange(16, dtype=np.int64)
    monos = {5: [3, 5, 6, 9, 10], 6: [3, 5, 6, 9, 10, 12], 7: [3, 5, 6, 9, 10, 12, 7]}[J]
    return np.stack([((lows16 & m) == m).astype(np.int64) for m in monos], axis=1)


def gauge_transform_words(W_rows: np.ndarray, edges: np.ndarray, J: int = 5, brot: int = 7) -> np.ndarray:
    mod = 1 << brot
    delta = 2.0 * np.pi / mod
    int_th = np.arange(mod, dtype=np.float64) * delta
    int_bhi = ((np.arange(mod) >> (brot - 2)) ^ (np.arange(mod) >> (brot - 1))) & 1
    valid_bhi = {b: np.where(int_bhi == b)[0] for b in (0, 1)}
    g_bhi = make_g_bhi(J)
    u_rows = dfthc_math.reconstruct_u_vectors(W_rows / (1 << (brot - 1)), edges)
    n, N = u_rows.shape
    v = u_rows.copy()
    lows = np.arange(n, dtype=np.int64) & 15
    th = np.zeros((n, N - 1), dtype=np.float64)
    for j in range(N - 2, -1, -1):
        p, c = int(edges[j, 0]), int(edges[j, 1])
        vp, vc = v[:, p].copy(), v[:, c].copy()
        small = np.abs(vp) <= 1e-12
        ang = np.where(small, np.pi / 2.0, np.arctan(vc / np.where(small, 1.0, vp)))
        want = g_bhi[lows, j % J]
        ang = np.where(small, np.where(want == 1, np.pi / 2.0, 1.5 * np.pi), np.where(want == 1, ang + np.pi, ang)) % (2.0 * np.pi)
        th[:, j] = ang
        cs, sn = np.cos(ang), np.sin(ang)
        v[:, p] = cs * vp + sn * vc
        v[:, c] = -sn * vp + cs * vc
    W_out = np.empty_like(W_rows, dtype=np.int64)
    for j in range(N - 1):
        want = g_bhi[lows, j % J]
        for bh in (0, 1):
            idx = np.flatnonzero(want == bh)
            if idx.size:
                ci = valid_bhi[bh]
                W_out[idx, j] = ci[np.argmin(1.0 - np.cos(th[idx, j:j + 1] - int_th[ci][None, :]), axis=1)]
    return W_out


def main():
    t0 = time.time()
    prob = build_problem()
    R, B, C = R_VAL, B_VAL, C_VAL
    A = prob["N"] + R * B
    print(f"\n=== PHASE 3 START {KERNEL_TAG} ({R},{B},{C}) A={A} RC={R*C} ===", flush=True)

    # Step 0: Matrix-Support Cluster Init
    u_cur, w_cur, W_cur = matrix_support_cluster_init(prob, R, B, C, seed=20261206)
    st0 = eval_exact(prob, u_cur, w_cur, W_cur)
    print(f"[INIT] ({time.time()-t0:5.1f}s) e2={st0['e2_mha']:.4f} mHa | lam_h2={st0['lam_h2']:.2f} | E_gap={st0['E_gap']:.4f} | lam_eff={st0['lam_eff']:.3f}", flush=True)

    # Step 1: Fast FP32 V550 Adam + Unbroken L-BFGS (~17 min total)
    tr32 = torch.from_numpy(prob["tril_r"].astype(np.int64))
    tc32 = torch.from_numpy(prob["tril_c"].astype(np.int64))
    m32 = torch.from_numpy(prob["mult"].astype(np.float32))
    V550_t = torch.from_numpy(prob["V550"])
    T550_sq = prob["T550_sq"]
    lam_cap = 265.0

    H1_b_32 = torch.from_numpy(prob["H1_base"].astype(np.float32))
    tril_r_t = torch.from_numpy(prob["tril_r"].astype(np.int64))
    tril_c_t = torch.from_numpy(prob["tril_c"].astype(np.int64))
    inv_mult_32 = torch.from_numpy((1.0 / prob["mult"]).astype(np.float32))
    ecore_f = float(prob["ref"]["ecore"])
    nelec_i = int(prob["ref"]["electrons"])
    beta_1_f = float(prob["beta_1"])
    eup_f = float(reference.UPPER_ENERGY)
    lam_eff_cap = 47.8

    def fp32_params(u_np, w_np, W_np):
        return (
            torch.nn.Parameter(torch.from_numpy(u_np.astype(np.float32))),
            torch.nn.Parameter(torch.from_numpy(w_np.astype(np.float32))),
            torch.nn.Parameter(torch.from_numpy(W_np.astype(np.float32))),
        )

    def loss_fp32(u_p, w_p, W_p, Q_list=None, beta_leak=0.0):
        un = u_p / torch.clamp(torch.linalg.norm(u_p, dim=-1, keepdim=True), min=1e-7)
        P = (un[:, :, tr32] * un[:, :, tc32]) * m32[None, None, :]  # (R, B, M)
        Xr = torch.bmm(w_p.transpose(1, 2), P)  # (R, C, M)
        Xf = Xr.reshape(R * C, len(tr32))
        G = Xf @ Xf.T
        XV = Xf @ V550_t
        e2_sq = torch.sum(G * G) - 2.0 * torch.sum(XV * XV) + T550_sq
        wB = W_p + w_p.sum(dim=1)
        lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-8), dim=1) + torch.sqrt(wB * wB + 1e-8)) ** 2)
        # Jointly optimize true Lambda_1, E_gap, and lambda_eff via W_p!
        wx_vec = torch.einsum("rc,rcm->m", W_p, Xr) * inv_mult_32
        wx_mat = torch.zeros((prob["N"], prob["N"]), dtype=torch.float32).index_put((tril_r_t, tril_c_t), wx_vec)
        wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
        h1p = H1_b_32 - wx_mat
        ev = torch.linalg.eigvalsh(h1p)
        lam1 = torch.sum(torch.sqrt(ev * ev + 1e-8))
        Lam = lam1 + lh2
        e_sos = ecore_f - nelec_i * beta_1_f - (lam1 - torch.sum(ev)) - 0.5 * torch.sum(W_p * W_p)
        e_gap = eup_f - e_sos
        lam_eff = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam - e_gap), min=1e-5))
        gap_pen = 5.0 * torch.relu(3.9152 - e_gap) ** 2 + 2e-5 * torch.relu(e_gap - 5.0) ** 2
        lam_pen = 3e-5 * torch.relu(lam_eff - lam_eff_cap) ** 2
        loss = e2_sq + lam_pen + gap_pen
        if beta_leak > 0.0 and Q_list is not None:
            leak = 0.0
            for r in range(R):
                Xr_mc = Xr[r].T  # (M, C)
                Gr = Xr_mc.T @ Xr_mc
                Ar = Q_list[r].T @ Xr_mc
                Br = Ar.T @ Ar
                Cm = Gr - Br
                leak = leak + 2.0 * torch.sum(Br * Cm) + torch.sum(Cm * Cm)
            loss = loss + beta_leak * leak
        return loss, e2_sq, lam_eff

    u_p, w_p, W_p = fp32_params(u_cur, w_cur, W_cur)
    opt_a = torch.optim.Adam([u_p, w_p, W_p], lr=0.02)
    sch_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=1200, eta_min=0.002)
    t_adam = time.time()
    for step in range(1200):
        if time.time() - t_adam > 180.0:
            break
        opt_a.zero_grad()
        loss, e2_sq, lh2 = loss_fp32(u_p, w_p, W_p)
        loss.backward()
        opt_a.step()
        sch_a.step()
        if step % 300 == 299 or step == 0:
            print(f"  [FP32 Adam {step+1:4d}] ({time.time()-t0:5.1f}s) e2_approx={math.sqrt(max(0, float(e2_sq)))*1000:.4f} mHa, lh2={float(lh2):.2f}", flush=True)
    u_cur = u_p.detach().numpy().astype(np.float64)
    u_cur /= np.maximum(np.linalg.norm(u_cur, axis=-1, keepdims=True), 1e-12)
    w_cur = varpro_sweeps(u_cur, w_p.detach().numpy().astype(np.float64), prob, C, n_sweeps=6)
    W_cur = solve_W_nat(u_cur, w_cur, prob, W_init=W_p.detach().numpy().astype(np.float64))
    w_cur, W_cur = jacobi_oc_crush(w_cur, W_cur, n_sweeps=6)
    best_st = eval_exact(prob, u_cur, w_cur, W_cur)
    best_u, best_w, best_W = u_cur.copy(), w_cur.copy(), W_cur.copy()
    print(f"[POST-ADAM] ({time.time()-t0:5.1f}s) e2={best_st['e2_mha']:.4f} mHa | lh2={best_st['lam_h2']:.2f} | E_gap={best_st['E_gap']:.4f} | lam_eff={best_st['lam_eff']:.3f}", flush=True)
    del opt_a, u_p, w_p, W_p

    # Unbroken FP32 LBFGS blocks up to t0 + 18 min
    step1_end = t0 + 18.0 * 60.0
    blk = 0
    while time.time() < step1_end and blk < 16:
        u_p, w_p, W_p = fp32_params(u_cur, w_cur, W_cur)
        opt_l = torch.optim.LBFGS([u_p, w_p, W_p], lr=1.0, max_iter=1000, history_size=60, line_search_fn="strong_wolfe")
        itc = [0]
        def clos32():
            opt_l.zero_grad()
            loss, _, _ = loss_fp32(u_p, w_p, W_p)
            loss.backward()
            itc[0] += 1
            return loss
        opt_l.step(clos32)
        u_cur = u_p.detach().numpy().astype(np.float64)
        u_cur /= np.maximum(np.linalg.norm(u_cur, axis=-1, keepdims=True), 1e-12)
        w_cur = w_p.detach().numpy().astype(np.float64)
        W_cur = W_p.detach().numpy().astype(np.float64)
        del opt_l, u_p, w_p, W_p

        w_vp = varpro_sweeps(u_cur, w_cur.copy(), prob, C, n_sweeps=4)
        W_vp = solve_W_nat(u_cur, w_vp, prob, W_init=W_cur)
        w_vp, W_vp = jacobi_oc_crush(w_vp, W_vp, n_sweeps=6)
        st_vp = eval_exact(prob, u_cur, w_vp, W_vp)
        w_cur, W_cur = w_vp, W_vp
        if st_vp["e2_mha"] < best_st["e2_mha"]:
            best_st, best_u, best_w, best_W = st_vp, u_cur.copy(), w_cur.copy(), W_cur.copy()
            np.savez_compressed(OUT / "best_cont.npz", u_2b=best_u, w=best_w, W_nat=best_W, R=R, B=B, C=C)
        print(f"  [FP32 LBFGS blk={blk:2d}] evals={itc[0]:4d} ({time.time()-t0:6.1f}s) | e2={st_vp['e2_mha']:.4f} mHa | lh2={st_vp['lam_h2']:.2f} | E_gap={st_vp['E_gap']:.4f} | lam_eff={st_vp['lam_eff']:.3f}", flush=True)
        blk += 1
        if st_vp["e2_mha"] < 14.5 and blk >= 2:
            break

    # Step 2: FP64 V950 exact polish (~6 min)
    tr64 = tr32
    tc64 = tc32
    m64 = torch.from_numpy(prob["mult"])
    H1_b_64 = torch.from_numpy(prob["H1_base"].astype(np.float64))
    inv_mult_64 = torch.from_numpy((1.0 / prob["mult"]).astype(np.float64))
    V950_t = torch.from_numpy(prob["V950"])
    T950_sq = prob["T950_sq"]
    step2_end = t0 + 25.0 * 60.0
    u_cur, w_cur, W_cur = best_u.copy(), best_w.copy(), best_W.copy()
    blk64 = 0
    while time.time() < step2_end and blk64 < 4:
        u_p = torch.nn.Parameter(torch.from_numpy(u_cur.copy()).to(torch.float64))
        w_p = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(torch.float64))
        W_p = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(torch.float64))
        opt64 = torch.optim.LBFGS([u_p, w_p, W_p], lr=1.0, max_iter=500, history_size=60, line_search_fn="strong_wolfe")
        itc = [0]
        def clos64():
            opt64.zero_grad()
            un = u_p / torch.clamp(torch.linalg.norm(u_p, dim=-1, keepdim=True), min=1e-12)
            P = (un[:, :, tr64] * un[:, :, tc64]) * m64[None, None, :]
            Xr = torch.bmm(w_p.transpose(1, 2), P)
            Xf = Xr.reshape(R * C, len(tr64))
            G = Xf @ Xf.T
            XV = Xf @ V950_t
            e2_sq = torch.sum(G * G) - 2.0 * torch.sum(XV * XV) + T950_sq
            wB = W_p + w_p.sum(dim=1)
            lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
            wx_vec = torch.einsum("rc,rcm->m", W_p, Xr) * inv_mult_64
            wx_mat = torch.zeros((prob["N"], prob["N"]), dtype=torch.float64).index_put((tril_r_t, tril_c_t), wx_vec)
            wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
            h1p = H1_b_64 - wx_mat
            ev = torch.linalg.eigvalsh(h1p)
            lam1 = torch.sum(torch.sqrt(ev * ev + 1e-12))
            Lam = lam1 + lh2
            e_sos = ecore_f - nelec_i * beta_1_f - (lam1 - torch.sum(ev)) - 0.5 * torch.sum(W_p * W_p)
            e_gap = eup_f - e_sos
            lam_eff = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam - e_gap), min=1e-6))
            loss = e2_sq + 3e-5 * torch.relu(lam_eff - lam_eff_cap) ** 2 + 5.0 * torch.relu(3.9152 - e_gap) ** 2 + 2e-5 * torch.relu(e_gap - 5.0) ** 2
            loss.backward()
            itc[0] += 1
            return loss
        opt64.step(clos64)
        u_cur = u_p.detach().numpy()
        u_cur /= np.maximum(np.linalg.norm(u_cur, axis=-1, keepdims=True), 1e-12)
        w_cur = varpro_sweeps(u_cur, w_p.detach().numpy(), prob, C, n_sweeps=4)
        W_cur = solve_W_nat(u_cur, w_cur, prob, W_init=W_p.detach().numpy())
        w_cur, W_cur = jacobi_oc_crush(w_cur, W_cur, n_sweeps=6)
        del opt64, u_p, w_p, W_p
        st64 = eval_exact(prob, u_cur, w_cur, W_cur)
        if st64["e2_mha"] < best_st["e2_mha"]:
            best_st, best_u, best_w, best_W = st64, u_cur.copy(), w_cur.copy(), W_cur.copy()
            np.savez_compressed(OUT / "best_cont.npz", u_2b=best_u, w=best_w, W_nat=best_W, R=R, B=B, C=C)
        print(f"  [FP64 polish {blk64}] evals={itc[0]:4d} ({time.time()-t0:6.1f}s) | e2={st64['e2_mha']:.4f} mHa | E_gap={st64['E_gap']:.4f} | lam_eff={st64['lam_eff']:.3f}", flush=True)
        blk64 += 1

    # Step 3: Group-Span Leakage QAT + Rank-2 Discrete Polish
    edges = balanced_binary_tree(prob["N"])
    betas = [0.25, 0.75, 2.0, 5.0, 12.0] if best_st["e2_mha"] <= 35.0 else [0.5, 2.0]
    best_hard = None
    best_hard_st = {"e2_mha": 1e9}

    def eval_hard_from_u(u_src, w_src, W_src, label):
        th = encode_givens(u_src.reshape(-1, prob["N"]), edges)
        w2b = np.mod(np.round(th * 64.0).astype(np.int64), 128)
        u_q = dfthc_math.reconstruct_u_vectors(w2b / 64.0, edges).reshape(R, B, prob["N"])
        w_vp = varpro_sweeps(u_q, w_src.copy(), prob, C, n_sweeps=6)
        W_vp = solve_W_nat(u_q, w_vp, prob, W_init=W_src)
        w_vp, W_vp = jacobi_oc_crush(w_vp, W_vp, n_sweeps=6)
        st = eval_exact(prob, u_q, w_vp, W_vp)
        print(f"  [{label}] ({time.time()-t0:6.1f}s) hard_e2={st['e2_mha']:.4f} mHa | lh2={st['lam_h2']:.2f} | E_gap={st['E_gap']:.4f} | lam_eff={st['lam_eff']:.3f}", flush=True)
        return w2b, u_q, w_vp, W_vp, st

    w2b0, u_q0, w_q0, W_q0, st_q0 = eval_hard_from_u(best_u, best_w, best_W, "PRE-QAT SNAP")
    best_hard, best_hard_st = (w2b0, u_q0, w_q0, W_q0), st_q0

    u_cur, w_cur, W_cur = best_u.copy(), best_w.copy(), best_W.copy()
    step3_end = t0 + 36.0 * 60.0
    for q_idx, beta_leak in enumerate(betas):
        if time.time() > step3_end:
            break
        # Build current snapped orthonormal bases Q'_r for group-span leakage penalty!
        th = encode_givens(u_cur.reshape(-1, prob["N"]), edges)
        w_tmp = np.mod(np.round(th * 64.0).astype(np.int64), 128)
        u_snap = dfthc_math.reconstruct_u_vectors(w_tmp / 64.0, edges).reshape(R, B, prob["N"])
        P_snap = svec_atoms(u_snap, prob["tril_r"], prob["tril_c"], prob["mult"])
        Q_list = []
        for r in range(R):
            U_p, s_p, _ = np.linalg.svd(P_snap[r].T, full_matrices=False)
            rk = int(np.sum(s_p > max(1e-8, 1e-6 * float(s_p[0]))))
            Q_list.append(torch.from_numpy(U_p[:, :rk].astype(np.float32)))

        u_p, w_p, W_p = fp32_params(u_cur, w_cur, W_cur)
        opt_q = torch.optim.LBFGS([u_p, w_p, W_p], lr=1.0, max_iter=350, history_size=40, line_search_fn="strong_wolfe")
        def clos_qat():
            opt_q.zero_grad()
            loss, _, _ = loss_fp32(u_p, w_p, W_p, Q_list=Q_list, beta_leak=beta_leak)
            loss.backward()
            return loss
        opt_q.step(clos_qat)
        u_cur = u_p.detach().numpy().astype(np.float64)
        u_cur /= np.maximum(np.linalg.norm(u_cur, axis=-1, keepdims=True), 1e-12)
        w_cur = varpro_sweeps(u_cur, w_p.detach().numpy().astype(np.float64), prob, C, n_sweeps=4)
        W_cur = solve_W_nat(u_cur, w_cur, prob, W_init=W_p.detach().numpy().astype(np.float64))
        del opt_q, u_p, w_p, W_p

        w2b_q, u_qq, w_qq, W_qq, st_qq = eval_hard_from_u(u_cur, w_cur, W_cur, f"QAT b={beta_leak}")
        if st_qq["e2_mha"] < best_hard_st["e2_mha"]:
            best_hard, best_hard_st = (w2b_q, u_qq, w_qq, W_qq), st_qq

    # Rank-2 Discrete Coordinate Sweeps + 1-body greedy refine!
    w2b_f, u_qf, w_f, W_f = best_hard
    if time.time() < t0 + 42.0 * 60.0:
        w2b_f, u_qf, w_f = rank2_discrete_sweeps(prob, w2b_f, edges, w_f, C, R, B, max_sweeps=4)
        W_f = solve_W_nat(u_qf, w_f, prob, W_init=W_f)
        w_f, W_f = jacobi_oc_crush(w_f, W_f, n_sweeps=8)
        W_f = solve_W_nat(u_qf, w_f, prob, W_init=W_f)

    X_rc_f = dfthc_math.reconstruct_x(u_qf, w_f)
    X_rc_f = np.tril(X_rc_f) + np.swapaxes(np.tril(X_rc_f, k=-1), -1, -2)
    h1p_f = dfthc_math.build_h1_prime(prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_f, X_rc_f)
    _, evecs_1b = np.linalg.eigh(h1p_f)
    w1b_init = np.mod(np.round(encode_givens(evecs_1b.T, edges) * 64.0).astype(np.int64), 128)
    e1_ref, w1b_f = greedy_coord_refine_onebody(w1b_init, edges, prob, W_f, X_rc_f, max_sweeps=4)
    aw_full = np.vstack([w1b_f, w2b_f]).astype(np.uint8)
    final_res = dfthc_math.evaluate_dfthc_angle_words(
        aw_full, w_f, W_f, prob["S"], prob["beta_1"], prob["ref"], brot=7, tree_edges=edges, energy_upper=float(reference.UPPER_ENERGY)
    )
    print(f"\n[FINAL HARD {KERNEL_TAG}] ({time.time()-t0:.1f}s): e1={final_res['error_1']*1000:.4f} mHa | e2={final_res['error_2']*1000:.4f} mHa | Lam={final_res['Lambda']:.3f} | E_gap={final_res['E_gap']:.4f} | lam_eff={final_res['lambda_eff']:.4f}", flush=True)

    H2_I_f = W_f + np.sum(w_f, axis=1)
    np.savez_compressed(
        OUT / "best_hard.npz",
        U=u_qf, W=w_f, H2_I=H2_I_f, W_nat=W_f,
        H1_I=np.array(prob["shifts"]["H1_I"], dtype=np.float64),
        Hsym_lower=np.asarray(prob["shifts"]["Hsym_lower"], dtype=np.float64),
        tree_edges=edges, angle_words=aw_full,
    )

    verified_score = None
    gates_pass = (
        final_res["error_1"] <= 0.020 and final_res["error_2"] <= 0.020
        and final_res["Lambda"] > 49.0 and final_res["E_gap"] > 3.914898 and bool(final_res["gap_in_domain"])
    )
    if gates_pass:
        print("GATES PASSED! Applying bit5^bit6 gauge + h8_standalone_brot + official dfthcsos/verify.py...", flush=True)
        (OUT / "h8_standalone_brot.py").write_bytes(gzip.decompress(base64.b64decode(B64_H8)))
        import h8_standalone_brot as h8
        aw_g = gauge_transform_words(aw_full.astype(np.int64), edges, J=5, brot=7).astype(np.uint8)
        sub_dir = OUT / "dfthcsos"
        sub_dir.mkdir(parents=True, exist_ok=True)
        for k in range(15):
            _, kmx_txt, _ = h8.compile_slot(aw_g.astype(np.int64), k, time_limit=18.0, seed=100 + k, batch_size=5, brot=7, verbose=False)
            c = km.Circuit.from_string(kmx_txt) if hasattr(km, "Circuit") and hasattr(km.Circuit, "from_string") else None
            p_kmx = sub_dir / f"angle_k_{k}.kmx"
            p_kmx.write_text(kmx_txt, encoding="utf-8")
            c = km.Circuit.from_file(p_kmx, format="kmx")
            c.to_file(sub_dir / f"angle_k_{k}.kmb", format="kmb")
            p_kmx.unlink()
        u_g = dfthc_math.reconstruct_u_vectors(aw_g[76:] / 64.0, edges).reshape(R, B, prob["N"])
        np.savez_compressed(
            sub_dir / "submission.npz",
            U=u_g, W=w_f, H2_I=H2_I_f,
            H1_I=np.array(prob["shifts"]["H1_I"], dtype=np.float64),
            Hsym_lower=np.asarray(prob["shifts"]["Hsym_lower"], dtype=np.float64),
            tree_edges=edges, angle_words=aw_g,
        )
        ver_proc = subprocess.run(
            [sys.executable, str(COMP / "verifiers" / "dfthcsos" / "verify.py"), str(sub_dir)],
            capture_output=True, text=True,
        )
        print("verify.py rc=", ver_proc.returncode, "\n", ver_proc.stdout[-2500:], ver_proc.stderr[-1000:], flush=True)
        verified_score = {"rc": ver_proc.returncode, "stdout_tail": ver_proc.stdout[-1500:]}

    summary = {
        "tag": KERNEL_TAG, "R": R, "B": B, "C": C, "A": A,
        "init": st0, "cont_best": best_st, "pre_qat_snap": st_q0,
        "final_hard": {k: float(v) if isinstance(v, (int, float, np.floating)) else bool(v) for k, v in final_res.items()},
        "gates_pass": gates_pass, "verified_score": verified_score,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE {KERNEL_TAG} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
'''

for kdir, slug, r, b, c in KERNELS:
    d = HERE / kdir
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": slug,
        "title": slug.split("/", 1)[1],
        "code_file": "run_p3.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "dataset_sources": [],
        "kernel_sources": [],
    }
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    src = (
        TEMPLATE.replace("__R_VAL__", str(r))
        .replace("__B_VAL__", str(b))
        .replace("__C_VAL__", str(c))
        .replace("__TAG__", kdir)
        .replace("__B64_H8__", B64_H8)
    )
    (d / "run_p3.py").write_text(src, encoding="utf-8")
    print("Generated", d / "run_p3.py", "bytes=", (d / "run_p3.py").stat().st_size)
