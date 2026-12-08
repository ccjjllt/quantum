#!/usr/bin/env python3
"""Generate 4 self-contained Kaggle Phase 5 kernels:
- p5_s1_entrywise (jiyujia): S1 (9,111,48) matched control, theta-space unbroken FP64 + 33-stage entrywise freezing + joint pair polish
- p5_s2_entrywise (qingyu1232): S2 (9,105,48) primary n_sel=10 target, theta-space unbroken FP64 + 33-stage entrywise freezing + joint pair polish
- p5_v91_donor_b105 (zhuating): V91 (9,127,45) -> exact refit-pruned (9,105,48) + 33-stage entrywise freezing + joint pair polish
- p5_v91_loader_search (ccjjllt): Fixed-V91 multi-frame SharedPlanner L32d exchange compression search
"""
from __future__ import annotations

import base64
import gzip
import io
import json
import py_compile
import zipfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
H8_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough/h8_standalone_brot.py")
V91_SUB = Path("/Users/zhaohuaxiang/ccjjllt/quantum/submissions/20261206_final_k8_33675/notebook_output/submission.zip")
S1_NPZ = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/cc_s1_hinge_leaf_out/S1_R9_B111_C48_hinge_cont.npz")
S2_NPZ = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/cc_s2_hinge_b105_out/S2_R9_B105_C48_hinge_cont.npz")
PLANNER_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit/planner_shared.py")
RECOVER_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit/recover.py")


def b64_gz_file(p: Path) -> str:
    return base64.b64encode(gzip.compress(p.read_bytes(), compresslevel=9)).decode("ascii")


def b64_f32_npz_from_path(p: Path) -> str:
    z = np.load(p, allow_pickle=False)
    buf = io.BytesIO()
    np.savez_compressed(buf, u_2b=z["u_2b"].astype(np.float32), w=z["w"].astype(np.float32), e2_mha=z["e2_mha"])
    return base64.b64encode(buf.getvalue()).decode("ascii")


with zipfile.ZipFile(V91_SUB) as zf:
    with zf.open("dfthcsos/submission.npz") as f:
        v91_z = np.load(io.BytesIO(f.read()), allow_pickle=False)
        V91_EDGES = np.asarray(v91_z["tree_edges"], dtype=np.int64).tolist()
        buf_aw = io.BytesIO()
        np.savez_compressed(buf_aw, angle_words=np.asarray(v91_z["angle_words"], dtype=np.uint8))
        B64_V91_AW = base64.b64encode(buf_aw.getvalue()).decode("ascii")
        buf_v91_cont = io.BytesIO()
        np.savez_compressed(
            buf_v91_cont,
            U=np.asarray(v91_z["U"], dtype=np.float32),
            W=np.asarray(v91_z["W"], dtype=np.float32),
            H2_I=np.asarray(v91_z["H2_I"], dtype=np.float32),
        )
        B64_V91_CONT = base64.b64encode(buf_v91_cont.getvalue()).decode("ascii")

B64_H8 = b64_gz_file(H8_PATH)
B64_S1 = b64_f32_npz_from_path(S1_NPZ)
B64_S2 = b64_f32_npz_from_path(S2_NPZ)
B64_PLANNER = b64_gz_file(PLANNER_PATH)
B64_RECOVER = b64_gz_file(RECOVER_PATH)


ENTRYWISE_CORE = r'''#!/usr/bin/env python3
"""Phase 5: Pure-FP64 Givens Angle-Space Entrywise 33-Stage Freezing + Joint Pair Polish."""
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
torch.set_default_dtype(torch.float64)

KERNEL_TAG = "__TAG__"
V91_EDGES_LIST = __V91_EDGES__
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

GRID_TH = np.arange(128, dtype=np.float64) * (np.pi / 64.0)
GRID_CS = np.cos(GRID_TH)
GRID_SN = np.sin(GRID_TH)
EDGES_NP = np.asarray(V91_EDGES_LIST, dtype=np.int64)
EDGES_TUP = [(int(p), int(c)) for p, c in EDGES_NP]


def reconstruct_u_torch(theta_over_pi: torch.Tensor, edges_list: list[tuple[int, int]], N: int) -> torch.Tensor:
    R, B, _ = theta_over_pi.shape
    th = theta_over_pi.reshape(R * B, N - 1) * math.pi
    cols: list[torch.Tensor | None] = [None] * N
    cols[0] = torch.ones((R * B,), dtype=torch.float64)
    for j, (p, c) in enumerate(edges_list):
        vp = cols[p]
        assert vp is not None and cols[c] is None
        ang = th[:, j]
        cols[p] = vp * torch.cos(ang)
        cols[c] = vp * torch.sin(ang)
    return torch.stack([t for t in cols], dim=-1).reshape(R, B, N)


def branch_mass_np(theta_over_pi: np.ndarray, edges_list: list[tuple[int, int]], N: int) -> np.ndarray:
    orig_shape = theta_over_pi.shape[:-1]
    th = theta_over_pi.reshape(-1, N - 1) * np.pi
    K = th.shape[0]
    v = np.zeros((K, N), dtype=np.float64)
    v[:, 0] = 1.0
    mass = np.zeros((K, N - 1), dtype=np.float64)
    for j, (p, c) in enumerate(edges_list):
        vp = v[:, p].copy()
        mass[:, j] = vp * vp
        ang = th[:, j]
        v[:, p] = vp * np.cos(ang)
        v[:, c] = vp * np.sin(ang)
    return mass.reshape(*orig_shape, N - 1)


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


def overlap_dp_snap(u_mat: np.ndarray, edges: np.ndarray) -> np.ndarray:
    A, N = u_mat.shape
    v = np.array(u_mat, dtype=np.float64, copy=True)
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-15)
    words = np.zeros((A, N - 1), dtype=np.int64)
    for idx in range(len(edges) - 1, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        ap, ac = v[:, p : p + 1], v[:, c : c + 1]
        dots = ap * GRID_CS[None, :] + ac * GRID_SN[None, :]
        best_k = np.argmax(dots, axis=1)
        words[:, idx] = best_k
        v[:, p] = dots[np.arange(A), best_k]
        v[:, c] = 0.0
    return words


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
    pos_idx = np.flatnonzero(evals > 0.0)[::-1]
    V_full = evecs[:, pos_idx] * np.sqrt(evals[pos_idx])[None, :]
    V950_64 = V_full[:, :950].astype(np.float64)
    T950_sq = float(np.sum(evals[pos_idx[:950]] ** 2))
    print(f"Loaded FeMoCo & eigh(T_mat) in {time.time()-t0:.2f}s | T950_psd={math.sqrt(max(0, np.sum(evals**2)-T950_sq))*1000:.3f} mHa", flush=True)
    return dict(
        N=N, ref=ref, shifts=shifts, S=S, beta_1=beta_1, h1_thc=h1_thc, H1_base=H1_base,
        tril_r=tril_r, tril_c=tril_c, mult=mult, T_mat=T_mat,
        V950_64=V950_64, T950_sq=T950_sq,
        T_norm_sq=float(np.sum(T_mat * T_mat)),
    )


def procrustes_align_w(P_r: np.ndarray, w_new: np.ndarray, X_old: np.ndarray) -> np.ndarray:
    X_new = w_new.T @ P_r
    U_o, _, Vt_o = np.linalg.svd(X_new @ X_old.T, full_matrices=False)
    R_orth = U_o @ Vt_o
    return w_new @ R_orth


def px_fit_group(P_r: np.ndarray, D_r: np.ndarray, C: int, ridge: float = 1e-6, X_old: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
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
    if X_old is not None:
        w_r = procrustes_align_w(P_r, w_r, X_old)
    return w_r, w_r.T @ P_r


def block_min_err_sq(P_r: np.ndarray, D_r: np.ndarray, C: int) -> float:
    U_p, s_p, _ = np.linalg.svd(P_r.T, full_matrices=False)
    rk = int(np.sum(s_p > max(1e-10, 1e-8 * float(s_p[0]))))
    Q_r = U_p[:, :rk]
    G_r = 0.5 * ((Q_r.T @ D_r @ Q_r) + (Q_r.T @ D_r @ Q_r).T)
    ev = np.linalg.eigvalsh(G_r)[::-1][:C]
    ev_pos = np.maximum(ev, 0.0)
    return float(np.sum(D_r * D_r) - np.sum(ev_pos * ev_pos))


def grouped_linear_floor(u_q: np.ndarray, prob: dict, n_sweeps: int = 12) -> float:
    R = u_q.shape[0]
    P = svec_atoms(u_q, prob["tril_r"], prob["tril_c"], prob["mult"])
    Qs = []
    Xs = []
    for r in range(R):
        U_p, s_p, _ = np.linalg.svd(P[r].T, full_matrices=False)
        rk = int(np.sum(s_p > max(1e-10, 1e-8 * float(s_p[0]))))
        Q_r = U_p[:, :rk]
        Qs.append(Q_r)
        Xs.append(np.zeros((prob["T_mat"].shape[0], prob["T_mat"].shape[0]), dtype=np.float64))
    T = prob["T_mat"]
    sum_X = np.zeros_like(T)
    for _ in range(n_sweeps):
        for r in range(R):
            sum_X -= Xs[r]
            D_r = T - sum_X
            Q_r = Qs[r]
            M_r = Q_r.T @ D_r @ Q_r
            M_r = 0.5 * (M_r + M_r.T)
            Xs[r] = Q_r @ M_r @ Q_r.T
            sum_X += Xs[r]
    diff = T - sum_X
    return math.sqrt(max(0.0, float(np.sum(diff * diff)))) * 1000.0


def varpro_sweeps(u: np.ndarray, w: np.ndarray, prob: dict, C: int, n_sweeps: int = 6) -> np.ndarray:
    R = u.shape[0]
    w = w.copy()
    P = svec_atoms(u, prob["tril_r"], prob["tril_c"], prob["mult"])
    X_list = [w[r].T @ P[r] for r in range(R)]
    for _ in range(n_sweeps):
        for r in range(R):
            other = np.concatenate([X_list[s] for s in range(R) if s != r], axis=0)
            D_r = prob["T_mat"] - other.T @ other
            w[r], X_list[r] = px_fit_group(P[r], D_r, C, X_old=X_list[r])
    return w


def jacobi_oc_crush(w: np.ndarray, W_nat: np.ndarray, n_sweeps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    w, W_nat = w.copy(), W_nat.copy()
    R, _, C = w.shape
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
        pen = 5000.0 * torch.relu(3.91495 - e_gap) ** 2 + 100.0 * torch.relu(e_gap - 4.15) ** 2
        loss = lam_eff + pen
        loss.backward()
        return loss

    opt.step(clos)
    return W_p.detach().numpy().astype(np.float64)


def compute_sigma(h1p: np.ndarray, w: np.ndarray, W_nat: np.ndarray) -> float:
    ev = np.linalg.eigvalsh(h1p)
    w_l1 = np.sum(np.abs(w), axis=1)
    wB = W_nat + np.sum(w, axis=1)
    L_rc = w_l1 + np.abs(wB)
    return float(np.sum(np.abs(ev)) + np.sum(ev) + 0.5 * np.sum(L_rc * L_rc - W_nat * W_nat))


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
    sigma = compute_sigma(h1p, w, W_nat)
    return dict(
        e2_fast_mha=e2_mha,
        e1_mha=float(res_vec["error_1"]) * 1000.0,
        e2_mha=float(res_vec["error_2"]) * 1000.0,
        lam_h2=lh2,
        Lambda=float(res_vec["Lambda"]),
        E_gap=float(res_vec["E_gap"]),
        lam_eff=float(res_vec["lambda_eff"]),
        sigma=sigma,
        gap_in_domain=bool(res_vec["gap_in_domain"]),
    )


def theta_lbfgs_step(
    prob: dict, theta_base: np.ndarray, frozen_mask: np.ndarray, w_cur: np.ndarray, W_cur: np.ndarray,
    max_iter: int = 200, history_size: int = 60,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    R, B, Nm1 = theta_base.shape
    N = prob["N"]
    C = w_cur.shape[2]
    tr64 = torch.from_numpy(prob["tril_r"].astype(np.int64))
    tc64 = torch.from_numpy(prob["tril_c"].astype(np.int64))
    m64 = torch.from_numpy(prob["mult"].astype(np.float64))
    V950_t = torch.from_numpy(prob["V950_64"])
    T950_sq = float(prob["T950_sq"])
    H1_b_64 = torch.from_numpy(prob["H1_base"].astype(np.float64))
    inv_mult_64 = torch.from_numpy((1.0 / prob["mult"]).astype(np.float64))
    ecore_f = float(prob["ref"]["ecore"])
    nelec_i = int(prob["ref"]["electrons"])
    beta_1_f = float(prob["beta_1"])
    eup_f = float(reference.UPPER_ENERGY)

    free_mask_np = ~frozen_mask
    has_free = bool(np.any(free_mask_np))
    th_base_t = torch.from_numpy(theta_base.copy()).to(torch.float64)
    free_t = torch.from_numpy(free_mask_np)
    w_p = torch.nn.Parameter(torch.from_numpy(w_cur.copy()).to(torch.float64))
    W_p = torch.nn.Parameter(torch.from_numpy(W_cur.copy()).to(torch.float64))
    if has_free:
        th_free_p = torch.nn.Parameter(torch.from_numpy(theta_base[free_mask_np].copy()).to(torch.float64))
        params = [th_free_p, w_p, W_p]
    else:
        th_free_p = None
        params = [w_p, W_p]

    opt = torch.optim.LBFGS(params, lr=1.0, max_iter=max_iter, history_size=history_size, line_search_fn="strong_wolfe")
    itc = [0]

    def clos():
        opt.zero_grad()
        if th_free_p is not None:
            th_full = th_base_t.clone()
            th_full[free_t] = th_free_p
        else:
            th_full = th_base_t
        u = reconstruct_u_torch(th_full, EDGES_TUP, N)
        P = (u[:, :, tr64] * u[:, :, tc64]) * m64[None, None, :]
        Xr = torch.bmm(w_p.transpose(1, 2), P)
        Xf = Xr.reshape(R * C, len(tr64))
        G = Xf @ Xf.T
        XV = Xf @ V950_t
        e2_sq = torch.sum(G * G) - 2.0 * torch.sum(XV * XV) + T950_sq

        wB = W_p + w_p.sum(dim=1)
        lh2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
        wx_vec = torch.einsum("rc,rcm->m", W_p, Xr) * inv_mult_64
        wx_mat = torch.zeros((N, N), dtype=torch.float64).index_put((tr64, tc64), wx_vec)
        wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
        h1p = H1_b_64 - wx_mat
        ev = torch.linalg.eigvalsh(h1p)
        lam1 = torch.sum(torch.sqrt(ev * ev + 1e-12))
        Lam = lam1 + lh2
        e_sos = ecore_f - nelec_i * beta_1_f - (lam1 - torch.sum(ev)) - 0.5 * torch.sum(W_p * W_p)
        e_gap = eup_f - e_sos
        lam_eff = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam - e_gap), min=1e-6))

        loss = (
            e2_sq
            + 1.5e-4 * torch.relu(lam_eff - 47.4) ** 2
            + 5.0 * torch.relu(3.9152 - e_gap) ** 2
            + 2e-5 * torch.relu(e_gap - 4.15) ** 2
            + 1e-7 * torch.sum(w_p * w_p)
        )
        loss.backward()
        itc[0] += 1
        return loss

    opt.step(clos)
    th_out = theta_base.copy()
    if th_free_p is not None:
        th_out[free_mask_np] = th_free_p.detach().numpy()
    return th_out, w_p.detach().numpy(), W_p.detach().numpy(), itc[0]


def rank2_discrete_sweeps(
    prob: dict, words_2b: np.ndarray, edges: np.ndarray, w: np.ndarray, C: int, R: int, B: int,
    max_sweeps: int = 8, deadline: float | None = None, on_improve=None,
):
    words = words_2b.copy()
    tr, tc, mult = prob["tril_r"], prob["tril_c"], prob["mult"]
    T_mat = prob["T_mat"]
    u_cur = dfthc_math.reconstruct_u_vectors(words / 64.0, edges).reshape(R, B, prob["N"])
    P_all = svec_atoms(u_cur, tr, tc, mult)
    X_all = np.concatenate([w[r].T @ P_all[r] for r in range(R)], axis=0)
    E = X_all.T @ X_all - T_mat

    for sweep in range(max_sweeps):
        if deadline is not None and time.time() > deadline:
            break
        deltas = (-2, -1, 1, 2) if sweep in (0, 3) else (-1, 1)
        n_cand = (prob["N"] - 1) * len(deltas)
        w_norms = np.sum(w * w, axis=-1).reshape(-1)
        atom_order = np.argsort(-w_norms)
        accepted = 0
        for ab in atom_order:
            if deadline is not None and time.time() > deadline:
                break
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
            cands = np.repeat(w_row[None, :], n_cand, axis=0)
            ci = 0
            for j in range(prob["N"] - 1):
                w0 = int(w_row[j])
                for dv in deltas:
                    cands[ci, j] = (w0 + dv) & 127
                    ci += 1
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
        print(f"    [Rank2 sweep {sweep:2d}] moves={accepted}, post-VarPro e2={e2_now:.4f} mHa", flush=True)
        if on_improve is not None:
            on_improve(words, u_cur, w, e2_now)
        if accepted == 0:
            break
    return words, u_cur, w


def joint_two_row_pair_polish(
    prob: dict, words_2b: np.ndarray, edges: np.ndarray, w: np.ndarray, C: int, R: int, B: int,
    n_rounds: int = 2, deadline: float | None = None,
):
    words = words_2b.copy()
    w = w.copy()
    tr, tc, mult = prob["tril_r"], prob["tril_c"], prob["mult"]
    T_mat = prob["T_mat"]
    u_cur = dfthc_math.reconstruct_u_vectors(words / 64.0, edges).reshape(R, B, prob["N"])
    P_all = svec_atoms(u_cur, tr, tc, mult)
    X_all = np.concatenate([w[r].T @ P_all[r] for r in range(R)], axis=0)
    E = X_all.T @ X_all - T_mat
    base_e2_sq = float(np.sum(E * E))

    for rnd in range(n_rounds):
        rnd_moves = 0
        for r in range(R):
            if deadline is not None and time.time() > deadline:
                break
            X_r = X_all[r * C : (r + 1) * C, :]
            # Find best single-row candidate per row b in group r
            row_best = []
            for b in range(B):
                v = w[r, b, :]
                vv = float(np.dot(v, v))
                if vv < 1e-14:
                    continue
                ab = r * B + b
                z_b = v @ X_r
                Ez = E @ z_b
                z2 = float(np.dot(z_b, z_b))
                p_old = P_all[r, b]
                w_row = words[ab]
                cands = np.repeat(w_row[None, :], (prob["N"] - 1) * 4, axis=0)
                ci = 0
                for j in range(prob["N"] - 1):
                    w0 = int(w_row[j])
                    for dv in (-2, -1, 1, 2):
                        cands[ci, j] = (w0 + dv) & 127
                        ci += 1
                u_c = dfthc_math.reconstruct_u_vectors(cands / 64.0, edges)
                P_c = svec_atoms(u_c, tr, tc, mult)
                D_c = P_c - p_old[None, :]
                ED_c = D_c @ E
                d2 = np.sum(D_c * D_c, axis=1)
                a = D_c @ z_b
                dEd = np.sum(D_c * ED_c, axis=1)
                Ez_d = D_c @ Ez
                diffs = 4.0 * Ez_d + 2.0 * vv * dEd + 2.0 * z2 * d2 + 2.0 * (a * a) + 4.0 * vv * a * d2 + (vv * vv) * (d2 * d2)
                bi = int(np.argmin(diffs))
                row_best.append((float(diffs[bi]), b, cands[bi], u_c[bi], P_c[bi], D_c[bi], v, z_b, vv))
            row_best.sort(key=lambda x: x[0])
            top16 = row_best[:16]
            if len(top16) < 2:
                continue
            # Evaluate all 120 pairs using exact outer-product change dE12 and pick top-8 for block fit
            pair_scores = []
            for i in range(len(top16)):
                for j in range(i + 1, len(top16)):
                    d1, b1, w1, u1, P1, D1, v1, z1, vv1 = top16[i]
                    d2, b2, w2, u2, P2, D2, v2, z2, vv2 = top16[j]
                    v12 = float(np.dot(v1, v2))
                    # X_new[r] = X_r + v1 D1^T + v2 D2^T -> dE12 = E1 + E2 + v12 (D1 D2^T + D2 D1^T)
                    dE1 = np.outer(z1, D1) + np.outer(D1, z1) + vv1 * np.outer(D1, D1)
                    dE2 = np.outer(z2, D2) + np.outer(D2, z2) + vv2 * np.outer(D2, D2)
                    dE12 = dE1 + dE2 + v12 * (np.outer(D1, D2) + np.outer(D2, D1))
                    delta_sq = float(2.0 * np.sum(E * dE12) + np.sum(dE12 * dE12))
                    pair_scores.append((delta_sq, i, j))
            pair_scores.sort(key=lambda x: x[0])
            other = np.concatenate([X_all[s * C : (s + 1) * C, :] for s in range(R) if s != r], axis=0)
            D_r = T_mat - other.T @ other
            D_r_sq = float(np.sum(D_r * D_r))
            cur_r_err = block_min_err_sq(P_all[r], D_r, C)
            best_pair = None
            best_new_err = cur_r_err
            for _, i, j in pair_scores[:8]:
                _, b1, w1, u1, P1, _, _, _, _ = top16[i]
                _, b2, w2, u2, P2, _, _, _, _ = top16[j]
                P_trial = P_all[r].copy()
                P_trial[b1] = P1
                P_trial[b2] = P2
                trial_err = block_min_err_sq(P_trial, D_r, C)
                if trial_err < best_new_err - 1e-12:
                    best_new_err = trial_err
                    best_pair = (top16[i], top16[j])
            if best_pair is not None:
                (_, b1, w1, u1, P1, _, _, _, _), (_, b2, w2, u2, P2, _, _, _, _) = best_pair
                words[r * B + b1] = w1
                words[r * B + b2] = w2
                u_cur[r, b1] = u1
                u_cur[r, b2] = u2
                P_all[r, b1] = P1
                P_all[r, b2] = P2
                w[r], X_r_new = px_fit_group(P_all[r], D_r, C, X_old=X_r)
                X_all[r * C : (r + 1) * C, :] = X_r_new
                E = X_all.T @ X_all - T_mat
                rnd_moves += 1
        e2_now = math.sqrt(max(0.0, float(np.sum(E * E)))) * 1000.0
        print(f"    [Joint 2-row round {rnd}] group_pairs={rnd_moves}, e2={e2_now:.4f} mHa", flush=True)
        if rnd_moves == 0:
            break
    return words, u_cur, w


def greedy_coord_refine_onebody(words_init, edges, prob, W_nat, X_rc, max_sweeps=8):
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


def verify_reconstruct_torch(u_sample: np.ndarray):
    N = u_sample.shape[-1]
    u_n = u_sample / np.maximum(np.linalg.norm(u_sample, axis=-1, keepdims=True), 1e-15)
    th = encode_givens(u_n.reshape(-1, N), EDGES_NP).reshape(u_sample.shape[0], u_sample.shape[1], N - 1)
    u_t = reconstruct_u_torch(torch.from_numpy(th), EDGES_TUP, N).numpy()
    u_np = dfthc_math.reconstruct_u_vectors(th.reshape(-1, N - 1), EDGES_NP).reshape(u_n.shape)
    err_u = float(np.max(np.abs(u_t - u_n)))
    err_df = float(np.max(np.abs(u_t - u_np)))
    print(f"  [Startup Assert reconstruct_u_torch] max|u_t - u0|={err_u:.2e}, max|u_t - dfthc|={err_df:.2e}", flush=True)
    assert err_u < 1e-12 and err_df < 1e-13
    return th


def run_entrywise_pipeline(
    prob: dict, theta_cur: np.ndarray, w_cur: np.ndarray, W_cur: np.ndarray,
    R: int, B: int, C: int, t0: float, stage0_end_min: float, stage1_end_min: float, total_end_min: float,
):
    N = prob["N"]
    A = N + R * B
    edges = EDGES_NP
    u_cur = dfthc_math.reconstruct_u_vectors(theta_cur.reshape(-1, N - 1), edges).reshape(R, B, N)
    st_init = eval_exact(prob, u_cur, w_cur, W_cur)
    print(f"[STAGE0 INIT] ({time.time()-t0:6.1f}s) e2={st_init['e2_mha']:.4f} mHa | lam_eff={st_init['lam_eff']:.3f} | E_gap={st_init['E_gap']:.4f} | sigma={st_init['sigma']:.3f}", flush=True)

    # Stage 0: Deep UNBROKEN FP64 theta-space L-BFGS
    s0_deadline = t0 + stage0_end_min * 60.0
    free_all = np.zeros_like(theta_cur, dtype=bool)
    blk = 0
    best_cont_st = st_init
    best_cont_state = (theta_cur.copy(), w_cur.copy(), W_cur.copy())
    while time.time() < s0_deadline and blk < 8:
        theta_cur, w_cur, W_cur, evs = theta_lbfgs_step(prob, theta_cur, free_all, w_cur, W_cur, max_iter=500, history_size=80)
        u_cur = dfthc_math.reconstruct_u_vectors(theta_cur.reshape(-1, N - 1), edges).reshape(R, B, N)
        st_c = eval_exact(prob, u_cur, w_cur, W_cur)
        print(f"  [Stage0 FP64 theta-LBFGS blk={blk}] evs={evs} ({time.time()-t0:6.1f}s) | e2={st_c['e2_mha']:.4f} mHa | lam_eff={st_c['lam_eff']:.3f} | E_gap={st_c['E_gap']:.4f} | sigma={st_c['sigma']:.3f}", flush=True)
        if st_c["e2_mha"] < best_cont_st["e2_mha"]:
            best_cont_st = st_c
            best_cont_state = (theta_cur.copy(), w_cur.copy(), W_cur.copy())
            np.savez_compressed(OUT / "best_cont.npz", U=u_cur, w=w_cur, W_nat=W_cur, theta=theta_cur, tree_edges=edges)
        blk += 1
        if evs < 30 or (st_c["e2_mha"] <= 11.5 and st_c["lam_eff"] <= 47.6):
            break

    theta_cur, w_cur, W_cur = [x.copy() for x in best_cont_state]
    u_cur = dfthc_math.reconstruct_u_vectors(theta_cur.reshape(-1, N - 1), edges).reshape(R, B, N)

    def eval_hard_snap(th_src, w_src, W_src, label, do_floor=False):
        u_s = dfthc_math.reconstruct_u_vectors(th_src.reshape(-1, N - 1), edges).reshape(R, B, N)
        w2b = overlap_dp_snap(u_s.reshape(-1, N), edges)
        u_q = dfthc_math.reconstruct_u_vectors(w2b / 64.0, edges).reshape(R, B, N)
        w_vp = varpro_sweeps(u_q, w_src.copy(), prob, C, n_sweeps=5)
        W_vp = solve_W_nat(u_q, w_vp, prob, W_init=W_src)
        w_vp, W_vp = jacobi_oc_crush(w_vp, W_vp, n_sweeps=6)
        W_vp = solve_W_nat(u_q, w_vp, prob, W_init=W_vp)
        st = eval_exact(prob, u_q, w_vp, W_vp)
        fl = grouped_linear_floor(u_q, prob, n_sweeps=10) if do_floor else None
        fl_str = f" | floor={fl:.4f}" if fl is not None else ""
        print(f"  [{label}] ({time.time()-t0:6.1f}s) hard_e2={st['e2_mha']:.4f} mHa | lam_eff={st['lam_eff']:.3f} | E_gap={st['E_gap']:.4f}{fl_str}", flush=True)
        return w2b, u_q, w_vp, W_vp, st, fl

    def hard_merit(st: dict) -> float:
        return st["e2_mha"] + 4.0 * max(0.0, st["lam_eff"] - 48.0)

    w2b0, u_q0, w_q0, W_q0, st_q0, fl0 = eval_hard_snap(theta_cur, w_cur, W_cur, "PRE-FREEZE SNAP", do_floor=True)
    best_hard = (w2b0, u_q0, w_q0, W_q0)
    best_hard_st = st_q0

    def save_hard_ckpt(w2b_s, u_s, w_s, W_s):
        np.savez_compressed(
            OUT / "best_hard.npz",
            U=u_s, W=w_s, H2_I=W_s + np.sum(w_s, axis=1), W_nat=W_s,
            tree_edges=edges, angle_words_2b=w2b_s,
        )

    save_hard_ckpt(*best_hard)

    # Stage 1: ThemBones 33-Stage Entrywise Freezing
    total_ang = theta_cur.size
    frozen = np.zeros_like(theta_cur, dtype=bool)
    s1_deadline = t0 + stage1_end_min * 60.0
    freeze_trace = []
    for j_st in range(33):
        if time.time() > s1_deadline:
            break
        f_j = min(1.0, 0.0005 * (2000.0 ** (j_st / 32.0)))
        tgt_frozen = total_ang if j_st == 32 else min(total_ang, int(round(f_j * total_ang)))
        n_cur = int(frozen.sum())
        n_new = max(0, tgt_frozen - n_cur)
        k_near = np.mod(np.round(theta_cur * 64.0).astype(np.int64), 128)
        if n_new > 0:
            m_br = branch_mass_np(theta_cur, EDGES_TUP, N)
            w_sq = np.sum(w_cur * w_cur, axis=-1, keepdims=True)
            d_ang = np.abs(np.mod(theta_cur - (k_near / 64.0) + 1.0, 2.0) - 1.0)
            score = w_sq * m_br * (d_ang * d_ang)
            score[frozen] = -1.0
            flat_ord = np.argsort(-score.ravel())[:n_new]
            new_mask = np.zeros(total_ang, dtype=bool)
            new_mask[flat_ord] = True
            new_mask = new_mask.reshape(theta_cur.shape)
            theta_cur[new_mask] = k_near[new_mask] / 64.0
            frozen[new_mask] = True
            del new_mask

        m_it = 300 if j_st == 32 else (240 if j_st >= 24 else 120)
        theta_cur, w_cur, W_cur, evs = theta_lbfgs_step(prob, theta_cur, frozen, w_cur, W_cur, max_iter=m_it, history_size=60)
        u_cur = dfthc_math.reconstruct_u_vectors(theta_cur.reshape(-1, N - 1), edges).reshape(R, B, N)
        st_f = eval_exact(prob, u_cur, w_cur, W_cur)
        print(f"  [Freeze {j_st:2d}/32] frac={frozen.mean()*100:6.2f}% evs={evs:3d} ({time.time()-t0:6.1f}s) | cont_e2={st_f['e2_mha']:.4f} mHa | lam_eff={st_f['lam_eff']:.3f} | E_gap={st_f['E_gap']:.4f}", flush=True)

        rec = {"stage": j_st, "frac_frozen": float(frozen.mean()), "evals": evs, **st_f}
        if j_st in (4, 8, 12, 16, 20, 24, 28, 29, 30, 31, 32):
            do_fl = j_st in (16, 24, 28, 32)
            w2b_s, u_qs, w_qs, W_qs, st_qs, fl = eval_hard_snap(theta_cur, w_cur, W_cur, f"SNAP @ st={j_st}", do_floor=do_fl)
            rec["hard_e2"] = st_qs["e2_mha"]
            rec["hard_lam_eff"] = st_qs["lam_eff"]
            rec["floor"] = fl
            if hard_merit(st_qs) < hard_merit(best_hard_st):
                best_hard, best_hard_st = (w2b_s, u_qs, w_qs, W_qs), st_qs
                save_hard_ckpt(*best_hard)
        freeze_trace.append(rec)

    # Ensure final 100%-frozen hard words from last stage also evaluated if loop stopped at deadline
    w2b_f, u_qf, w_f, W_f = best_hard
    if int(frozen.sum()) == total_ang:
        w2b_exact = np.mod(np.round(theta_cur.reshape(-1, N - 1) * 64.0).astype(np.int64), 128)
        u_exact = dfthc_math.reconstruct_u_vectors(w2b_exact / 64.0, edges).reshape(R, B, N)
        st_ex = eval_exact(prob, u_exact, w_cur, W_cur)
        if hard_merit(st_ex) <= hard_merit(best_hard_st) + 0.2:
            w2b_f, u_qf, w_f, W_f = w2b_exact, u_exact, w_cur.copy(), W_cur.copy()
            best_hard_st = st_ex
            save_hard_ckpt(w2b_f, u_qf, w_f, W_f)

    # Stage 2: Rank-2 Single-Row + Joint Two-Row Pair Polish
    s2_deadline = t0 + (total_end_min - 8.0) * 60.0
    if time.time() < s2_deadline:
        def _imp_cb(ww, uu, w_now, e2_val):
            nonlocal W_f
            W_f = solve_W_nat(uu, w_now, prob, W_init=W_f)
            save_hard_ckpt(ww, uu, w_now, W_f)

        w2b_f, u_qf, w_f = rank2_discrete_sweeps(prob, w2b_f, edges, w_f, C, R, B, max_sweeps=8, deadline=s2_deadline, on_improve=_imp_cb)
        if time.time() < s2_deadline:
            w2b_f, u_qf, w_f = joint_two_row_pair_polish(prob, w2b_f, edges, w_f, C, R, B, n_rounds=2, deadline=s2_deadline)
        W_f = solve_W_nat(u_qf, w_f, prob, W_init=W_f)
        w_f, W_f = jacobi_oc_crush(w_f, W_f, n_sweeps=10)
        W_f = solve_W_nat(u_qf, w_f, prob, W_init=W_f)

    # 1-body greedy refine + Final fixed-words joint (w, W_nat) FP64 L-BFGS pull!
    X_rc_f = dfthc_math.reconstruct_x(u_qf, w_f)
    X_rc_f = np.tril(X_rc_f) + np.swapaxes(np.tril(X_rc_f, k=-1), -1, -2)
    h1p_f = dfthc_math.build_h1_prime(prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_f, X_rc_f)
    _, evecs_1b = np.linalg.eigh(h1p_f)
    w1b_init = overlap_dp_snap(evecs_1b.T, edges)
    e1_ref, w1b_f = greedy_coord_refine_onebody(w1b_init, edges, prob, W_f, X_rc_f, max_sweeps=8)
    # Fixed-word (w, W_nat) FP64 pull matching actual 1-body basis
    th_2b_fixed = (w2b_f.reshape(R, B, N - 1) / 64.0).astype(np.float64)
    _, w_f, W_f, _ = theta_lbfgs_step(prob, th_2b_fixed, np.ones_like(th_2b_fixed, dtype=bool), w_f, W_f, max_iter=250, history_size=60)
    w_f, W_f = jacobi_oc_crush(w_f, W_f, n_sweeps=8)
    W_f = solve_W_nat(u_qf, w_f, prob, W_init=W_f)
    X_rc_f = dfthc_math.reconstruct_x(u_qf, w_f)
    X_rc_f = np.tril(X_rc_f) + np.swapaxes(np.tril(X_rc_f, k=-1), -1, -2)
    h1p_f = dfthc_math.build_h1_prime(prob["h1_thc"], prob["S"], prob["beta_1"], int(prob["ref"]["electrons"]), W_f, X_rc_f)
    _, evecs_1b = np.linalg.eigh(h1p_f)
    w1b_init = overlap_dp_snap(evecs_1b.T, edges)
    e1_ref, w1b_f = greedy_coord_refine_onebody(w1b_init, edges, prob, W_f, X_rc_f, max_sweeps=8)

    aw_full = np.vstack([w1b_f, w2b_f]).astype(np.uint8)
    final_res = dfthc_math.evaluate_dfthc_angle_words(
        aw_full, w_f, W_f, prob["S"], prob["beta_1"], prob["ref"], brot=7, tree_edges=edges, energy_upper=float(reference.UPPER_ENERGY)
    )
    print(
        f"\n[FINAL HARD {KERNEL_TAG}] ({time.time()-t0:.1f}s): e1={final_res['error_1']*1000:.4f} mHa | "
        f"e2={final_res['error_2']*1000:.4f} mHa | Lam={final_res['Lambda']:.3f} | "
        f"E_gap={final_res['E_gap']:.4f} | lam_eff={final_res['lambda_eff']:.4f} | e1_ref={e1_ref*1000:.4f}",
        flush=True,
    )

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
            _, kmx_txt, _ = h8.compile_slot(aw_g.astype(np.int64), k, time_limit=20.0, seed=100 + k, batch_size=5, brot=7, verbose=False)
            p_kmx = sub_dir / f"angle_k_{k}.kmx"
            p_kmx.write_text(kmx_txt, encoding="utf-8")
            c = km.Circuit.from_file(p_kmx, format="kmx")
            c.to_file(sub_dir / f"angle_k_{k}.kmb", format="kmb")
            p_kmx.unlink()
        u_g = dfthc_math.reconstruct_u_vectors(aw_g[76:] / 64.0, edges).reshape(R, B, N)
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
        verified_score = {"rc": ver_proc.returncode, "stdout": ver_proc.stdout[-2000:], "stderr": ver_proc.stderr[-800:]}

    summary = {
        "tag": KERNEL_TAG, "R": R, "B": B, "C": C, "A": A,
        "cont_best": best_cont_st,
        "pre_freeze_snap": st_q0, "pre_freeze_floor": fl0,
        "freeze_trace": freeze_trace,
        "final_hard": {k: float(v) if isinstance(v, (int, float, np.floating)) else bool(v) for k, v in final_res.items()},
        "gates_pass": gates_pass, "verified_score": verified_score,
        "elapsed_s": round(time.time() - t0, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"DONE {KERNEL_TAG} in {time.time()-t0:.1f}s", flush=True)
    return summary
'''

MAIN_S1_S2 = r'''
B64_SEED = "__B64_SEED__"


def main():
    t0 = time.time()
    prob = build_problem()
    R, B, C = __R_VAL__, __B_VAL__, __C_VAL__
    print(f"\n=== PHASE 5 {KERNEL_TAG} ({R},{B},{C}) A={prob['N']+R*B} ===", flush=True)
    seed_p = OUT / "seed.npz"
    seed_p.write_bytes(base64.b64decode(B64_SEED))
    z = np.load(seed_p, allow_pickle=False)
    u_cur = np.asarray(z["u_2b"], dtype=np.float64)
    w_cur = np.asarray(z["w"], dtype=np.float64)
    u_cur /= np.maximum(np.linalg.norm(u_cur, axis=-1, keepdims=True), 1e-12)
    theta_cur = verify_reconstruct_torch(u_cur)
    w_cur = varpro_sweeps(u_cur, w_cur, prob, C, n_sweeps=4)
    W_cur = solve_W_nat(u_cur, w_cur, prob)
    w_cur, W_cur = jacobi_oc_crush(w_cur, W_cur, n_sweeps=6)
    W_cur = solve_W_nat(u_cur, w_cur, prob, W_init=W_cur)

    run_entrywise_pipeline(
        prob, theta_cur, w_cur, W_cur, R, B, C, t0,
        stage0_end_min=__S0_MIN__, stage1_end_min=__S1_MIN__, total_end_min=__TOT_MIN__,
    )


if __name__ == "__main__":
    main()
'''

MAIN_V91_DONOR = r'''
B64_V91_CONT = "__B64_V91_CONT__"


def main():
    t0 = time.time()
    prob = build_problem()
    R, B_tgt, C_tgt = 9, 105, 48
    print(f"\n=== PHASE 5 {KERNEL_TAG} V91 -> (9,105,48) A=1021 ===", flush=True)
    seed_p = OUT / "v91_seed.npz"
    seed_p.write_bytes(base64.b64decode(B64_V91_CONT))
    z = np.load(seed_p, allow_pickle=False)
    u_cur = np.asarray(z["U"], dtype=np.float64)  # (9, 127, 76)
    w_45 = np.asarray(z["W"], dtype=np.float64)   # (9, 127, 45)
    H2_45 = np.asarray(z["H2_I"], dtype=np.float64)
    W_45 = H2_45 - np.sum(w_45, axis=1)
    u_cur /= np.maximum(np.linalg.norm(u_cur, axis=-1, keepdims=True), 1e-12)

    rng = np.random.default_rng(20261206)
    w_cur = np.concatenate([w_45, rng.normal(0.0, 1e-4, size=(R, 127, C_tgt - 45))], axis=2)
    W_cur = np.concatenate([W_45, np.zeros((R, C_tgt - 45), dtype=np.float64)], axis=1)
    w_cur = varpro_sweeps(u_cur, w_cur, prob, C_tgt, n_sweeps=4)
    W_cur = solve_W_nat(u_cur, w_cur, prob, W_init=W_cur)
    theta_cur = verify_reconstruct_torch(u_cur)

    # Stage 0A: Exact Refit-Ranked 1-Atom/Group Pruning 127 -> 105 with theta-LBFGS escape every 4 drops
    tr, tc, mult = prob["tril_r"], prob["tril_c"], prob["mult"]
    B_cur = 127
    while B_cur > B_tgt:
        P_all = svec_atoms(u_cur, tr, tc, mult)
        X_list = [w_cur[r].T @ P_all[r] for r in range(R)]
        new_u = np.zeros((R, B_cur - 1, prob["N"]), dtype=np.float64)
        new_w = np.zeros((R, B_cur - 1, C_tgt), dtype=np.float64)
        new_th = np.zeros((R, B_cur - 1, prob["N"] - 1), dtype=np.float64)
        for r in range(R):
            other = np.concatenate([X_list[s] for s in range(R) if s != r], axis=0)
            D_r = prob["T_mat"] - other.T @ other
            norms = np.linalg.norm(w_cur[r], axis=1)
            cands8 = np.argsort(norms)[:8]
            best_b = int(cands8[0])
            best_err = 1e18
            for b_cand in cands8:
                keep_m = np.ones(B_cur, dtype=bool)
                keep_m[int(b_cand)] = False
                err_b = block_min_err_sq(P_all[r, keep_m], D_r, C_tgt)
                if err_b < best_err:
                    best_err = err_b
                    best_b = int(b_cand)
            keep = np.ones(B_cur, dtype=bool)
            keep[best_b] = False
            new_u[r] = u_cur[r, keep]
            new_th[r] = theta_cur[r, keep]
            new_w[r], X_list[r] = px_fit_group(P_all[r, keep], D_r, C_tgt, X_old=X_list[r])
        u_cur, theta_cur, w_cur = new_u, new_th, new_w
        B_cur -= 1
        W_cur = solve_W_nat(u_cur, w_cur, prob, W_init=W_cur)
        st_d = eval_exact(prob, u_cur, w_cur, W_cur)
        print(f"  [Prune -> B={B_cur}] ({time.time()-t0:5.1f}s) e2={st_d['e2_mha']:.4f} mHa | lam_eff={st_d['lam_eff']:.3f}", flush=True)
        if B_cur in (123, 119, 115, 111, 107, 105):
            theta_cur, w_cur, W_cur, evs = theta_lbfgs_step(prob, theta_cur, np.zeros_like(theta_cur, dtype=bool), w_cur, W_cur, max_iter=200, history_size=60)
            u_cur = dfthc_math.reconstruct_u_vectors(theta_cur.reshape(-1, prob["N"] - 1), EDGES_NP).reshape(R, B_cur, prob["N"])
            st_e = eval_exact(prob, u_cur, w_cur, W_cur)
            print(f"    [Escape theta-LBFGS @ B={B_cur}] evs={evs} ({time.time()-t0:5.1f}s) e2={st_e['e2_mha']:.4f} mHa | lam_eff={st_e['lam_eff']:.3f}", flush=True)

    run_entrywise_pipeline(
        prob, theta_cur, w_cur, W_cur, R, B_tgt, C_tgt, t0,
        stage0_end_min=45.0, stage1_end_min=140.0, total_end_min=175.0,
    )


if __name__ == "__main__":
    main()
'''

LOADER_SEARCH_MAIN = r'''#!/usr/bin/env python3
"""Phase 5 Lane 4: Fixed-V91 (9,127,45) Multi-Frame SharedPlanner L32d Exchange Compression Search."""
from __future__ import annotations

import base64
import gzip
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

OUT = Path("/kaggle/working")
sys.path[:0] = [str(OUT)]

B64_V91_AW = "__B64_V91_AW__"
B64_PLANNER = "__B64_PLANNER__"
B64_RECOVER = "__B64_RECOVER__"

BANKED_CCX = {
    0: 245, 1: 240, 2: 205, 3: 200, 4: 205,
    5: 240, 6: 205, 7: 240, 8: 205, 9: 199,
    10: 199, 11: 238, 12: 205, 13: 199, 14: 199,
}


def patch_and_import_planner():
    (OUT / "recover.py").write_bytes(gzip.decompress(base64.b64decode(B64_RECOVER)))
    txt = gzip.decompress(base64.b64decode(B64_PLANNER)).decode("utf-8")
    old_sig = (
        "def plan(delta, real_rows, coded_words=(), *, seed=0, blocks=None, partitions=0, keep=1, pad_free=True,\n"
        "         coded_block=True, singles_forms=\"any\", struct_drop=0, admit_kw=None, exchange_kw=None, log=None,\n"
        "         backend=None):"
    )
    new_sig = (
        "def plan(delta, real_rows, coded_words=(), *, seed=0, blocks=None, partitions=0, keep=1, pad_free=True,\n"
        "         coded_block=True, singles_forms=\"any\", struct_drop=0, admit_kw=None, exchange_kw=None, log=None,\n"
        "         backend=None, brot=8, lowbits=4):"
    )
    assert old_sig in txt
    txt = txt.replace(old_sig, new_sig, 1)
    old_call = (
        "    P = SharedPlanner(delta, real_rows, coded_words, pad_free=pad_free, coded_block=coded_block,\n"
        "                      singles_forms=singles_forms, backend=backend)"
    )
    new_call = (
        "    P = SharedPlanner(delta, real_rows, coded_words, brot=brot, lowbits=lowbits, pad_free=pad_free,\n"
        "                      coded_block=coded_block, singles_forms=singles_forms, backend=backend)"
    )
    assert old_call in txt
    txt = txt.replace(old_call, new_call, 1)
    (OUT / "planner_shared.py").write_text(txt, encoding="utf-8")
    import recover
    import planner_shared
    return recover, planner_shared


def gf2_rank_4(rows):
    piv = {}
    for v in rows:
        while v and v.bit_length() in piv:
            v ^= piv[v.bit_length()]
        if v:
            piv[v.bit_length()] = v
    return len(piv)


def valid_padfree_gl4_frames() -> list[np.ndarray]:
    # 4 distinct invertible GL(4,2) linear maps on low 4 address bits that map {0,1,2} inside {0,1,2}
    # Identity, bit0<->bit1 swap, plus two upper-bit-shear maps (bit2->bit0, bit3->bit1, etc.)
    perms = [
        np.arange(16, dtype=np.int64),
    ]
    mats = [
        [0b0010, 0b0001, 0b0100, 0b1000],  # swap b0 <-> b1
        [0b0001, 0b0010, 0b0101, 0b1010],  # shear b2->b0, b3->b1
        [0b0010, 0b0001, 0b0111, 0b1011],  # swap + shear
    ]
    for cols in mats:
        assert gf2_rank_4(cols) == 4
        perm = np.zeros(16, dtype=np.int64)
        for l in range(16):
            y = 0
            for b in range(4):
                if (l >> b) & 1:
                    y ^= cols[b]
            perm[l] = y
        assert set(perm[:3].tolist()) == {0, 1, 2}
        perms.append(perm)
    return perms


def apply_low_frame(dk: np.ndarray, perm: np.ndarray, A: int) -> np.ndarray:
    H_pad = 16 * ((A + 15) // 16)
    padded = np.vstack([dk[:A], np.zeros((H_pad - A, dk.shape[1]), dtype=np.int64)])
    out = np.zeros_like(padded)
    H = H_pad // 16
    for h in range(H):
        base = 16 * h
        for l in range(16):
            out[base + int(perm[l])] = padded[base + l]
    return out


def detect_coded_words(dk: np.ndarray, A: int) -> tuple[int, ...]:
    H_pad = 16 * ((A + 15) // 16)
    padded = np.vstack([dk[:A], np.zeros((H_pad - A, 5), dtype=np.int64)])
    # bit0 per word: check if mixed ANF of bit0 on real banks 0..H-2 is zero on non-single-bit low monomials
    cw = []
    for j in range(5):
        b0 = (padded[:, j] & 1).reshape(H_pad // 16, 16)
        t = b0.copy()
        for bit in range(4):
            ids = np.arange(16)
            hi = ids[(ids & (1 << bit)) != 0]
            t[:, hi] ^= t[:, hi ^ (1 << bit)]
        non_single = [m for m in range(1, 16) if (m & (m - 1)) != 0]
        if not np.any(t[1:, non_single]):
            cw.append(j)
    return tuple(cw)


def main():
    t0 = time.time()
    recover, ps = patch_and_import_planner()
    aw_p = OUT / "v91_aw.npz"
    aw_p.write_bytes(base64.b64decode(B64_V91_AW))
    aw = np.load(aw_p, allow_pickle=False)["angle_words"].astype(np.int64)
    A = len(aw)
    H = (A + 15) // 16
    nsel = (A - 1).bit_length()
    nhi = nsel - 4
    hi_cache = H - 1 - nhi
    frames = valid_padfree_gl4_frames()

    target_slots = [0, 1, 5, 7, 11, 2, 4, 6, 8, 12]
    summary_slots = {}
    t_deadline = t0 + 115.0 * 60.0

    for k in target_slots:
        if time.time() > t_deadline:
            break
        prev = np.zeros((A, 5), dtype=np.int64) if k == 0 else aw[:, 5 * (k - 1) : 5 * k]
        cur = aw[:, 5 * k : 5 * (k + 1)]
        dk = cur ^ prev
        lo_cache = 11 if k == 0 else 6
        best_res = None
        best_meta = None

        for f_idx, perm in enumerate(frames):
            dk_f = apply_low_frame(dk, perm, A)
            cw = detect_coded_words(dk_f, A)
            for sd in (0, 1):
                if time.time() > t_deadline:
                    break
                res = ps.plan(
                    dk_f, real_rows=A, coded_words=cw, seed=100 * k + 10 * f_idx + sd,
                    partitions=60, keep=3, pad_free=True, struct_drop=sd,
                    admit_kw=dict(cpu_cap=45.0, prefer_more=True, protect=15),
                    exchange_kw=dict(cpu_cap=120.0, pool=40, protect=20, patience=8),
                    brot=7, lowbits=4, backend="python",
                )
                if res["products"] is None:
                    continue
                ok_ex = ps.exact_rows(res["delta"], res["terms"], brot=7, lowbits=4)
                ok_real = bool(np.array_equal(res["delta"][:A] & 63, dk_f[:A] & 63))
                assert ok_ex and ok_real
                prods = int(res["products"])
                est_ccx = hi_cache + lo_cache + prods
                if best_res is None or est_ccx < best_meta["est_ccx"]:
                    best_res = res
                    best_meta = {
                        "k": k, "frame_idx": f_idx, "struct_drop": sd, "coded_words": list(cw),
                        "products": prods, "pairs": int(res["pairs"]), "singles": int(res["singles"]),
                        "relations": int(res["relations"]), "est_ccx": est_ccx,
                        "banked_ccx": BANKED_CCX[k], "delta_vs_banked": est_ccx - BANKED_CCX[k],
                    }
                print(
                    f"  [slot {k:2d} f={f_idx} sd={sd} cw={cw}] ({time.time()-t0:6.1f}s) "
                    f"prods={prods:3d} -> est_ccx={est_ccx:3d} (banked={BANKED_CCX[k]}, diff={est_ccx-BANKED_CCX[k]:+d})",
                    flush=True,
                )

        if best_res is not None:
            summary_slots[str(k)] = best_meta
            (OUT / f"slot_k_{k}_best.json").write_text(
                json.dumps({**best_meta, "terms": best_res["terms"], "blocks": best_res["blocks"]}, indent=2),
                encoding="utf-8",
            )

    out_summary = {
        "tag": "p5_v91_loader_search",
        "elapsed_s": round(time.time() - t0, 1),
        "total_delta_vs_banked": sum(v["delta_vs_banked"] for v in summary_slots.values()),
        "slots": summary_slots,
    }
    (OUT / "v91_loader_search_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print("DONE p5_v91_loader_search | net delta vs banked =", out_summary["total_delta_vs_banked"], flush=True)


if __name__ == "__main__":
    main()
'''


SPECS = [
    ("p5_s1_entrywise", "jiyujia/qcc-chem-p5-s1-entrywise-20261206", "s1", 9, 111, 48, 25.0, 130.0, 160.0),
    ("p5_s2_entrywise", "qingyu1232/qcc-chem-p5-s2-b105-entrywise-20261206", "s2", 9, 105, 48, 35.0, 140.0, 170.0),
    ("p5_v91_donor_b105", "zhuating/qcc-chem-p5-v91-donor-b105-20261206", "v91", 9, 105, 48, 45.0, 140.0, 175.0),
    ("p5_v91_loader_search", "ccjjllt/qcc-chem-p5-v91-loader-search-20261206", "loader", 9, 127, 45, 0.0, 0.0, 115.0),
]

for kdir, slug, mode, r, b, c, s0m, s1m, totm in SPECS:
    d = HERE / kdir
    d.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": slug,
        "title": slug.split("/", 1)[1],
        "code_file": "run_p5.py",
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

    if mode == "s1":
        raw = (ENTRYWISE_CORE + MAIN_S1_S2).replace("__B64_SEED__", B64_S1)
    elif mode == "s2":
        raw = (ENTRYWISE_CORE + MAIN_S1_S2).replace("__B64_SEED__", B64_S2)
    elif mode == "v91":
        raw = (ENTRYWISE_CORE + MAIN_V91_DONOR).replace("__B64_V91_CONT__", B64_V91_CONT)
    else:
        raw = (
            LOADER_SEARCH_MAIN
            .replace("__B64_V91_AW__", B64_V91_AW)
            .replace("__B64_PLANNER__", B64_PLANNER)
            .replace("__B64_RECOVER__", B64_RECOVER)
        )

    src = (
        raw.replace("__TAG__", kdir)
        .replace("__V91_EDGES__", json.dumps(V91_EDGES))
        .replace("__B64_H8__", B64_H8)
        .replace("__R_VAL__", str(r))
        .replace("__B_VAL__", str(b))
        .replace("__C_VAL__", str(c))
        .replace("__S0_MIN__", str(s0m))
        .replace("__S1_MIN__", str(s1m))
        .replace("__TOT_MIN__", str(totm))
    )
    out_py = d / "run_p5.py"
    out_py.write_text(src, encoding="utf-8")
    py_compile.compile(str(out_py), doraise=True)
    sz = out_py.stat().st_size
    assert sz < 900_000, f"Script too large: {sz}"
    print(f"Generated {out_py}: {sz:,} bytes ({sz/1024:.1f} KB) [py_compile OK]")
