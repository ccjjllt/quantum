#!/usr/bin/env python3
"""Colab Free T4 GPU FP64 Trainer for 10-bit sel=10 #1-Capable DF-THC Shapes:
  1. (9, 95, 48)  [A=931, H=59, T_h=5730, Q=405 -> <205M with ~2,500 CCX/pass!]
  2. (10, 79, 46) [A=866, H=55, T_h=5441, Q=407 -> <204M with ~2,650 CCX/pass!]

Warm-starts from V91_cont / R10_B79_C46_cont.npz, optimizes continuous FP64 (U, W) via CUDA L-BFGS + VarPro
with tiny lambda regularization, checkpoints every 3 blocks to Google Drive, and tests 7-bit gauge-fixed L2R snapping.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

DATA_DIR = Path("/content/drive/MyDrive/qcc_data")
OUT_DIR = Path("/content/drive/MyDrive/qcc_p8_sel10")
OUT_DIR.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(DATA_DIR)]

from scoreinfra import dfthc_math, reference

assert torch.cuda.is_available(), "CUDA GPU required!"
DEV = torch.device("cuda")
print(f"[COLAB GPU] {torch.cuda.get_device_name(0)} | PyTorch {torch.__version__}", flush=True)


def svec_atoms_np(u: np.ndarray, tril_r: np.ndarray, tril_c: np.ndarray, mult: np.ndarray) -> np.ndarray:
    return (u[..., tril_r] * u[..., tril_c]) * mult


def build_problem() -> dict:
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
    pos_idx = np.flatnonzero(evals > 0.0)[::-1]
    V_full = evecs[:, pos_idx] * np.sqrt(evals[pos_idx])[None, :]
    print(f"Loaded FeMoCo on {DEV} in {time.time()-t0:.2f}s", flush=True)
    return dict(
        N=N, ref=ref, shifts=shifts, S=S, beta_1=beta_1, h1_thc=h1_thc, H1_base=H1_base,
        tril_r=tril_r, tril_c=tril_c, mult=mult, T_mat=T_mat,
        T_norm_sq=float(np.sum(T_mat * T_mat)),
        V_gpu=torch.from_numpy(V_full.astype(np.float64)).to(DEV),
        T_gpu=torch.from_numpy(T_mat.astype(np.float64)).to(DEV),
        tr_gpu=torch.from_numpy(tril_r.astype(np.int64)).to(DEV),
        tc_gpu=torch.from_numpy(tril_c.astype(np.int64)).to(DEV),
        m_gpu=torch.from_numpy(mult.astype(np.float64)).to(DEV),
    )


def varpro_sweeps_gpu(u_np: np.ndarray, w_np: np.ndarray, prob: dict, C: int, n_sweeps: int = 8) -> np.ndarray:
    R = u_np.shape[0]
    w = w_np.copy()
    P = svec_atoms_np(u_np, prob["tril_r"], prob["tril_c"], prob["mult"])
    X_list = [w[r].T @ P[r] for r in range(R)]
    for _ in range(n_sweeps):
        for r in range(R):
            other = np.concatenate([X_list[s] for s in range(R) if s != r], axis=0)
            D_r = prob["T_mat"] - other.T @ other
            U_p, s_p, Vt_p = np.linalg.svd(P[r].T, full_matrices=False)
            tol = max(1e-10, 1e-8 * float(s_p[0]))
            rk = int(np.sum(s_p > tol))
            Q_r = U_p[:, :rk]
            G_r = 0.5 * ((Q_r.T @ D_r @ Q_r) + (Q_r.T @ D_r @ Q_r).T)
            ev, ec = np.linalg.eigh(G_r)
            top = np.argsort(ev)[::-1][:C]
            M_tgt = ec[:, top] * np.sqrt(np.maximum(ev[top], 0.0))[None, :]
            if rk < C:
                M_tgt = np.pad(M_tgt, ((0, 0), (0, C - rk)))
            s_sub = s_p[:rk]
            scale = s_sub / (s_sub * s_sub + (1e-6 * float(s_p[0])) ** 2)
            w_r = (Vt_p[:rk, :].T * scale[None, :]) @ M_tgt
            X_old = X_list[r]
            Uo, _, Vto = np.linalg.svd((w_r.T @ P[r]) @ X_old.T, full_matrices=False)
            w[r] = w_r @ (Uo @ Vto)
            X_list[r] = w[r].T @ P[r]
    return w


def eval_u_w_gpu(prob: dict, u_np: np.ndarray, w_np: np.ndarray) -> tuple[float, float]:
    R, _, C = w_np.shape
    u_t = torch.from_numpy(u_np).to(DEV, dtype=torch.float64)
    w_t = torch.from_numpy(w_np).to(DEV, dtype=torch.float64)
    P = (u_t[:, :, prob["tr_gpu"]] * u_t[:, :, prob["tc_gpu"]]) * prob["m_gpu"][None, None, :]
    Xf = torch.bmm(w_t.transpose(1, 2), P).reshape(R * C, -1)
    G = Xf @ Xf.T
    TY = Xf @ prob["T_gpu"]
    e2_sq = float((torch.sum(G * G) - 2.0 * torch.sum(Xf * TY) + prob["T_norm_sq"]).item())
    lh2 = 0.25 * float(np.sum(np.sum(np.abs(w_np), axis=1) ** 2))
    return math.sqrt(max(0.0, e2_sq)) * 1000.0, lh2


def train_shape_t4(name: str, u_init: np.ndarray, w_init: np.ndarray, prob: dict, edges_np: np.ndarray, n_blocks: int = 30) -> dict:
    t_s = time.time()
    R, B, N = u_init.shape
    C = w_init.shape[2]
    edges_tup = [(int(p), int(c)) for p, c in edges_np]

    def encode_givens_with_gauge(u_mat, edges, L_rows):
        v = np.array(u_mat, dtype=np.float64, copy=True)
        v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)
        th = np.zeros((u_mat.shape[0], N - 1), dtype=np.float64)
        for idx in range(len(edges) - 1, -1, -1):
            p, c = int(edges[idx, 0]), int(edges[idx, 1])
            xp, xc = v[:, p].copy(), v[:, c].copy()
            t0 = np.mod(np.arctan2(xc, xp), 2.0 * np.pi) / np.pi
            b56 = ((t0 >= 0.5) & (t0 < 1.5)).astype(np.int64)
            flip = (b56 != L_rows[:, idx])
            th[:, idx] = np.where(flip, np.mod(t0 + 1.0, 2.0), t0)
            r = np.hypot(xp, xc)
            v[:, p] = np.where(flip, -r, r)
            v[:, c] = 0.0
        return th

    def rec_u_gpu(th_t):
        th = th_t.reshape(R * B, N - 1) * math.pi
        cols = [None] * N
        cols[0] = torch.ones((R * B,), dtype=torch.float64, device=DEV)
        for j, (p, c) in enumerate(edges_tup):
            vp = cols[p]
            ang = th[:, j]
            cols[p] = vp * torch.cos(ang)
            cols[c] = vp * torch.sin(ang)
        return torch.stack(cols, dim=-1).reshape(R, B, N)

    w_cur = varpro_sweeps_gpu(u_init, w_init, prob, C, n_sweeps=8)
    e2_0, lh0 = eval_u_w_gpu(prob, u_init, w_cur)
    print(f"\n=== [{name}] ({R},{B},{C}) A={N+R*B} INIT e2={e2_0:.4f} mHa | lh2={lh0:.2f} ===", flush=True)

    # Parameterize directly in unit vectors U (normalized smoothly) for unconstrained geometry + soft lh2 reg!
    u_p = torch.nn.Parameter(torch.from_numpy(u_init.copy()).to(DEV, dtype=torch.float64))
    w_p = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(DEV, dtype=torch.float64))
    best_e2, best_lh2 = e2_0, lh0
    best_u, best_w = u_init.copy(), w_cur.copy()

    # Warm Adam 400 steps then FP64 L-BFGS blocks + periodic VarPro
    opt_a = torch.optim.Adam([u_p, w_p], lr=4e-3)
    for st in range(400):
        opt_a.zero_grad()
        u_n = u_p / torch.clamp(torch.linalg.norm(u_p, dim=-1, keepdim=True), min=1e-12)
        P = (u_n[:, :, prob["tr_gpu"]] * u_n[:, :, prob["tc_gpu"]]) * prob["m_gpu"][None, None, :]
        Xf = torch.bmm(w_p.transpose(1, 2), P).reshape(R * C, -1)
        G = Xf @ Xf.T
        TY = Xf @ prob["T_gpu"]
        e2_sq = torch.sum(G * G) - 2.0 * torch.sum(Xf * TY) + prob["T_norm_sq"]
        lh2_t = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1)) ** 2)
        loss = e2_sq + 1e-8 * lh2_t
        loss.backward()
        opt_a.step()

    for blk in range(n_blocks):
        opt_l = torch.optim.LBFGS([u_p, w_p], lr=1.0, max_iter=250, history_size=60, line_search_fn="strong_wolfe")
        lam_reg = 2e-8 if blk < n_blocks // 2 else 5e-9
        def clos():
            opt_l.zero_grad()
            u_n = u_p / torch.clamp(torch.linalg.norm(u_p, dim=-1, keepdim=True), min=1e-12)
            P = (u_n[:, :, prob["tr_gpu"]] * u_n[:, :, prob["tc_gpu"]]) * prob["m_gpu"][None, None, :]
            Xf = torch.bmm(w_p.transpose(1, 2), P).reshape(R * C, -1)
            G = Xf @ Xf.T
            TY = Xf @ prob["T_gpu"]
            e2_sq = torch.sum(G * G) - 2.0 * torch.sum(Xf * TY) + prob["T_norm_sq"]
            lh2_t = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1)) ** 2)
            loss = e2_sq + lam_reg * lh2_t
            loss.backward()
            return loss
        opt_l.step(clos)
        with torch.no_grad():
            u_p.copy_(u_p / torch.clamp(torch.linalg.norm(u_p, dim=-1, keepdim=True), min=1e-12))
        u_np = u_p.detach().cpu().numpy()
        w_np = w_p.detach().cpu().numpy()
        e2_now, lh_now = eval_u_w_gpu(prob, u_np, w_np)
        if blk % 5 == 4:
            w_vp = varpro_sweeps_gpu(u_np, w_np, prob, C, n_sweeps=4)
            e2_vp, lh_vp = eval_u_w_gpu(prob, u_np, w_vp)
            if e2_vp < e2_now + 0.05:
                w_np, e2_now, lh_now = w_vp, e2_vp, lh_vp
                with torch.no_grad():
                    w_p.copy_(torch.from_numpy(w_np).to(DEV))
        improved = e2_now < best_e2
        if improved:
            best_e2, best_lh2 = e2_now, lh_now
            best_u, best_w = u_np.copy(), w_np.copy()
        print(f"  [{name} blk={blk:2d}] ({time.time()-t_s:6.1f}s) e2={e2_now:.4f} (best={best_e2:.4f}) mHa | lh2={lh_now:.2f}", flush=True)
        if blk % 3 == 0 or blk == n_blocks - 1 or best_e2 < 14.0:
            np.savez_compressed(OUT_DIR / f"{name}_best.npz", U=best_u, W=best_w, e2_mha=best_e2, lh2=best_lh2)
        if best_e2 < 14.0 and blk >= 8:
            print(f"  [{name}] EARLY TARGET REACHED e2={best_e2:.4f} < 14.0 mHa!", flush=True)
            break

    # 7-bit gauge-fixed snap diagnostic
    L_g = np.stack([((np.arange(16, dtype=np.int64) & m) == m).astype(np.int64) for m in (3, 5, 6, 9, 10)], axis=0)
    L_rows_2b = L_g[(np.arange(N - 1) % 5)[None, :], (np.arange(76, 76 + R * B) & 15)[:, None]]
    th_2b = encode_givens_with_gauge(best_u.reshape(-1, N), edges_np, L_rows_2b)
    w_q = np.zeros_like(th_2b, dtype=np.int64)
    grid_th = np.arange(128, dtype=np.float64) * (np.pi / 64.0)
    grid_b56 = (((np.arange(128) >> 5) ^ (np.arange(128) >> 6)) & 1).astype(np.int64)
    for col in range(N - 1):
        for bh in (0, 1):
            idx = np.flatnonzero(L_rows_2b[:, col] == bh)
            pool = np.flatnonzero(grid_b56 == bh)
            d = 2.0 * (1.0 - np.cos(th_2b[idx, col:col+1] * math.pi - grid_th[pool][None, :]))
            w_q[idx, col] = pool[np.argmin(d, axis=1)]
    u_q = np.zeros((R * B, N), dtype=np.float64)
    u_q[:, 0] = 1.0
    for idx, (p, c) in enumerate(edges_tup):
        vp = u_q[:, p].copy()
        ang = w_q[:, idx] * (math.pi / 64.0)
        u_q[:, p] = vp * np.cos(ang)
        u_q[:, c] = vp * np.sin(ang)
    u_q = u_q.reshape(R, B, N)
    w_q_vp = varpro_sweeps_gpu(u_q, best_w, prob, C, n_sweeps=6)
    e2_q_vp, lh_q_vp = eval_u_w_gpu(prob, u_q, w_q_vp)
    print(f"  [{name} 7-BIT HARD SNAP] cont={best_e2:.4f} -> hard+VarPro={e2_q_vp:.4f} mHa (lh2={lh_q_vp:.2f})", flush=True)
    return {"name": name, "shape": [R, B, C], "init_e2": e2_0, "best_cont_e2": best_e2, "best_cont_lh2": best_lh2, "hard_snap_vp_e2": e2_q_vp, "elapsed_s": round(time.time() - t_s, 1)}


def main():
    prob = build_problem()
    import zipfile, io
    with zipfile.ZipFile(DATA_DIR / "submission.zip") as zf:
        with zf.open("dfthcsos/submission.npz") as f:
            z = np.load(io.BytesIO(f.read()), allow_pickle=False)
            edges_np = np.asarray(z["tree_edges"], dtype=np.int64)

    v91_c = np.load(DATA_DIR / "V91_cont.npz", allow_pickle=False)
    U9, W9 = np.asarray(v91_c["U"], dtype=np.float64), np.asarray(v91_c["W"], dtype=np.float64)
    U9 /= np.maximum(np.linalg.norm(U9, axis=-1, keepdims=True), 1e-15)

    # 1. Warm-init (9, 95, 48): keep top-95 highest ||w_{r,b,:}||_2 atoms per group, expand C=45->48
    U95 = np.empty((9, 95, 76), dtype=np.float64)
    W95 = np.zeros((9, 95, 48), dtype=np.float64)
    for r in range(9):
        top = np.argsort(-np.linalg.norm(W9[r], axis=1))[:95]
        U95[r] = U9[r, top]
        W95[r, :, :45] = W9[r, top]
    r1 = train_shape_t4("R9_B95_C48_warm", U95, W95, prob, edges_np, n_blocks=30)

    # 2. Warm-init (10, 79, 46) from saved checkpoint
    r10_c = np.load(DATA_DIR / "R10_B79_C46_cont.npz", allow_pickle=False)
    U10 = np.asarray(r10_c["U"], dtype=np.float64)
    U10 /= np.maximum(np.linalg.norm(U10, axis=-1, keepdims=True), 1e-15)
    W10 = np.asarray(r10_c["W"], dtype=np.float64)
    r2 = train_shape_t4("R10_B79_C46_warm", U10, W10, prob, edges_np, n_blocks=30)

    (OUT_DIR / "summary.json").write_text(json.dumps({"results": [r1, r2]}, indent=2))
    print("DONE COLAB T4 PHASE 8!", flush=True)


if __name__ == "__main__":
    main()
