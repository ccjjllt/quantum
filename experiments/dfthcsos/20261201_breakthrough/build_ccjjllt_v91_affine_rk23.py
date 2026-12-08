#!/usr/bin/env python3
"""Build ccjjllt/qcc-chem-v91-affine-rk23-k9k3k12-20261203 (PRIVATE CPU).

ULTRA-TINY-PERTURBATION (rms(du)=0.0021..0.0035!) V91 b1-PARITY RANK-DROP + 16-CLASS AFFINE STAGE-B COMPILER!
Combines TWO breakthroughs together:
  1) Amplitude-weighted h(bank)^l(low) + 6-choice weight-2 legal-kernel repair (zero weight on dead cells!):
     - M1: k=9  NOUT 24->23 (next k=10 stays 24), rms(du)=0.00210!! 13/15 V91 loaders verbatim!
     - M2: k=3  NOUT 24->23 (next k=4  stays 24), rms(du)=0.00266!! 13/15 V91 loaders verbatim!
     - M3: k=12 NOUT 24->23 (next k=13 stays 23), rms(du)=0.00315!! 13/15 V91 loaders verbatim!
     - M4: k=14 NOUT 23->22 (final slot!),        rms(du)=0.00346!! 14/15 V91 loaders verbatim!
     - M5: STACKED k=9 + k=3 + k=12 + k=14,       rms(du)=0.00577!!
  2) Upgraded 16-class Affine-Code Stage-B + Zero-pfix compiler (affine_stage_b.compile_affine_slot
     from v91_affine_cpu.zip!) so NOUT=23 compiles to ~205 T (vs V91's 212 T on k=9,3!) and NOUT=22
     compiles to ~198-201 T (vs V91's 205 T on k=14!), with automatic fallback to h8_standalone_brot!
  3) Direct FastE2Sq crush_lam_wW + dfthc_refit (arm=B + A) + UNMODIFIED official dfthcsos/verify.py!
"""
import base64
import gzip
import io
import json
import lzma
import py_compile
import tarfile
import zipfile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
REFIT_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit/dfthc_refit.py")
GAUGE_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit/gauge.py")
ZIP_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261203_v91_affine_stage_b/v91_affine_cpu.zip")


def build_code_lzma_b64() -> str:
    """Pack ONLY the Python compiler modules + dead mask (no ir/ or family/ -> tiny ~65 KB!)."""
    buf = io.BytesIO()
    with zipfile.ZipFile(ZIP_PATH, "r") as zf, tarfile.open(fileobj=buf, mode="w") as tf:
        for info in zf.infolist():
            if info.is_dir() or info.filename.startswith("family/") or info.filename.startswith("ir/"):
                continue
            data = zf.read(info.filename)
            ti = tarfile.TarInfo(name=info.filename)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
        for p in (REFIT_PATH, GAUGE_PATH):
            data = p.read_bytes()
            ti = tarfile.TarInfo(name=p.name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    comp = lzma.compress(buf.getvalue(), preset=9)
    b64 = base64.b64encode(comp).decode("ascii")
    print(f"Code bundle: tar={len(buf.getvalue()):,} bytes -> lzma={len(comp):,} bytes -> b64={len(b64):,} chars")
    return b64


SCRIPT = r'''#!/usr/bin/env python3
"""ccjjllt/qcc-chem-v91-affine-rk23-k9k3k12-20261203: Amp-Weighted h^l rk23/22 + 16-Class Affine Stage B."""
import base64
import glob
import io
import json
import lzma
import os
import shutil
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

B64_TOOLS = "__B64_TOOLS__"
SUMMARY_NAME = "v91_affine_rk23_summary.json"
V91_SCORE = 249036178.11
E_GAP_MIN = 3.914898
N = 76
BROT = 7
MOD = 128
DELTA_ANG = np.pi / 64.0

OUT = Path("/kaggle/working")
TOOLS = OUT / "tools"


def extract_tools():
    TOOLS.mkdir(parents=True, exist_ok=True)
    raw = lzma.decompress(base64.b64decode(B64_TOOLS))
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r") as tf:
        tf.extractall(TOOLS)
    if str(TOOLS) not in sys.path:
        sys.path.insert(0, str(TOOLS))


def find_verif_dir() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/verifiers"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers"),
    ):
        if (p / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found")


def find_v91_dir() -> Path:
    for pat in (
        "/kaggle/input/notebooks/ccjjllt/qcc-chem-gpu-turbo-v2-20261201/v91_base",
        "/kaggle/input/**/v91_base",
    ):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file() and (hp / "angle_k_0.kmb").is_file():
                return hp
    raise FileNotFoundError("v91_base not found")


class SpectralE2Sq(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, V_pos, V_neg, norm_T_sq):
        G = X @ X.T
        Zp = X @ V_pos
        Zn = X @ V_neg if V_neg.shape[1] > 0 else None
        ctx.save_for_backward(X, G, Zp, V_pos, V_neg, Zn if Zn is not None else X.new_empty((0, 0)))
        val = torch.sum(G * G) - 2.0 * torch.sum(Zp * Zp) + norm_T_sq
        if Zn is not None:
            val = val + 2.0 * torch.sum(Zn * Zn)
        return torch.clamp(val, min=0.0)

    @staticmethod
    def backward(ctx, grad_out):
        X, G, Zp, V_pos, V_neg, Zn = ctx.saved_tensors
        grad_X = G @ X - Zp @ V_pos.T
        if V_neg.shape[1] > 0:
            grad_X = grad_X + Zn @ V_neg.T
        return (4.0 * grad_out) * grad_X, None, None, None


class ExactFullE2Sq(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, T_mat, norm_T_sq):
        G = X @ X.T
        XT = X @ T_mat
        ctx.save_for_backward(X, G, XT)
        val = torch.sum(G * G) - 2.0 * torch.sum(XT * X) + norm_T_sq
        return torch.clamp(val, min=0.0)

    @staticmethod
    def backward(ctx, grad_out):
        X, G, XT = ctx.saved_tensors
        return (4.0 * grad_out) * (G @ X - XT), None, None


def main():
    t0 = time.time()
    torch.set_num_threads(4)
    extract_tools()

    for km_dir in ("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/kickmix",
                   "/kaggle/input/google-verifiable-quantum-circuit-compilation/kickmix"):
        if os.path.isdir(km_dir) and km_dir not in sys.path:
            sys.path.insert(0, km_dir)
    import kickmix
    print(f"kickmix loaded from: {kickmix.__file__}", flush=True)

    VERIF_DIR = find_verif_dir()
    V91_DIR = find_v91_dir()
    if str(VERIF_DIR) not in sys.path:
        sys.path.insert(0, str(VERIF_DIR))
    print(f"VERIF_DIR={VERIF_DIR}\nV91_DIR={V91_DIR}", flush=True)

    import dfthcsos.verify as V
    import dfthc_refit as dr
    import h8_standalone_brot as H8
    import affine_stage_b as ASB

    DEV = torch.device("cpu")
    z_v91 = dict(np.load(V91_DIR / "submission.npz", allow_pickle=False))
    inp = V.load_inputs(V91_DIR / "submission.npz")
    S_mat = np.asarray(inp.S, dtype=np.float64)
    beta1 = float(inp.beta_1)
    energy_upper = float(inp.energy_upper)
    ecore_minus_eta_b1 = float(inp.ref["ecore"] - inp.ref["electrons"] * inp.beta_1)
    h1_base_64 = np.asarray(inp.ref["h1_thc"], dtype=np.float64) - 0.5 * float(inp.ref["electrons"]) * S_mat + beta1 * np.eye(N)
    h1_base_64 = 0.5 * (h1_base_64 + h1_base_64.T)

    pair_rows, pair_cols = np.triu_indices(N)
    M_pair = len(pair_rows)
    pair_scale_64 = np.where(pair_rows == pair_cols, 1.0, np.sqrt(2.0)).astype(np.float64)
    inv_pair_scale_64 = 1.0 / pair_scale_64
    tei_s = np.asarray(inp.ref["tei"], dtype=np.float64) + 0.5 * (
        np.einsum("pq,rs->pqrs", S_mat, np.eye(N)) + np.einsum("pq,rs->pqrs", np.eye(N), S_mat)
    )
    T_64 = np.ascontiguousarray(
        tei_s[pair_rows[:, None], pair_cols[:, None], pair_rows[None, :], pair_cols[None, :]]
        * (pair_scale_64[:, None] * pair_scale_64[None, :]),
        dtype=np.float64,
    )
    T_64 = 0.5 * (T_64 + T_64.T)
    del tei_s
    norm_T_sq_64 = float(np.sum(T_64 * T_64))
    T_t64 = torch.from_numpy(T_64).to(DEV)
    h1_base_t64 = torch.from_numpy(h1_base_64).to(DEV)
    inv_ps_t64 = torch.from_numpy(inv_pair_scale_64).to(DEV)
    pr_t = torch.from_numpy(pair_rows.astype(np.int64)).to(DEV)
    pc_t = torch.from_numpy(pair_cols.astype(np.int64)).to(DEV)

    evals_T, evecs_T = np.linalg.eigh(T_64)
    e_pos_m = evals_T > 1e-11
    e_neg_m = evals_T < -1e-11
    tail_sq = float(np.sum(evals_T[~(e_pos_m | e_neg_m)] ** 2))
    use_spectral = (int(e_pos_m.sum()) + int(e_neg_m.sum())) <= int(0.45 * M_pair) and tail_sq < 1e-9
    if use_spectral:
        V_pos_t = torch.from_numpy(np.ascontiguousarray(evecs_T[:, e_pos_m] * np.sqrt(evals_T[e_pos_m])[None, :])).to(DEV)
        V_neg_t = torch.from_numpy(np.ascontiguousarray(evecs_T[:, e_neg_m] * np.sqrt(-evals_T[e_neg_m])[None, :])).to(DEV)
    else:
        V_pos_t = V_neg_t = None
    del evals_T, evecs_T
    print(f"[FastE2Sq] spectral={use_spectral}", flush=True)

    def fast_e2_sq(Xf):
        if use_spectral:
            return SpectralE2Sq.apply(Xf, V_pos_t, V_neg_t, norm_T_sq_64)
        return ExactFullE2Sq.apply(Xf, T_t64, norm_T_sq_64)

    W_v91 = np.asarray(z_v91["angle_words"], dtype=np.int64) % MOD
    w64_v91 = np.asarray(inp.w, dtype=np.float64)
    W64_v91 = np.asarray(inp.W, dtype=np.float64)
    tree_edges = np.asarray(z_v91["tree_edges"], dtype=np.int64)
    p_edges = tree_edges[:, 0].astype(np.int64)
    c_edges = tree_edges[:, 1].astype(np.int64)
    dm_dead = np.load(TOOLS / "qv2_dead_mask.npy", allow_pickle=False)
    A = len(W_v91)
    low_addr = np.arange(A) & 15
    banks_arr = np.arange(A) >> 4
    v91_gauge = ((W_v91 >> 6) ^ (W_v91 >> 5)) & 1
    gauge_pat = np.zeros((16, 75), dtype=np.int64)
    for l in range(16):
        gauge_pat[l] = v91_gauge[low_addr == l][0]

    def px_decode_and_amp(W_arr):
        ang = W_arr * DELTA_ANG
        cs, sn = np.cos(ang), np.sin(ang)
        u = np.zeros((len(W_arr), N), dtype=np.float64)
        u[:, 0] = 1.0
        amp = np.zeros((len(W_arr), 75), dtype=np.float64)
        for e in range(75):
            pe, ce = int(p_edges[e]), int(c_edges[e])
            up, uc = u[:, pe].copy(), u[:, ce].copy()
            amp[:, e] = np.abs(up)
            u[:, pe] = cs[:, e] * up - sn[:, e] * uc
            u[:, ce] = sn[:, e] * up + cs[:, e] * uc
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-15)
        return u, amp

    def px_decode(W_arr):
        W_arr = np.asarray(W_arr, dtype=np.int64)
        single = W_arr.ndim == 1
        if single:
            W_arr = W_arr[None, :]
        u, _ = px_decode_and_amp(W_arr)
        return u[0] if single else u

    u_v91, amp_v91 = px_decode_and_amp(W_v91)

    def eval_full(W_all, w_in, W_in):
        Rt_, Bt_, Ct_ = w_in.shape
        u_all = px_decode(W_all)
        u_1b, u_2b = u_all[:N], u_all[N:].reshape(Rt_, Bt_, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w_in)
        Xf = X_rc.reshape(Rt_ * Ct_, M_pair)
        e2 = float(np.linalg.norm(Xf.T @ Xf - T_64))
        wx_pair = np.einsum("rc,rcm->m", W_in, X_rc) * inv_pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64)
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base_64 - wx_mat) + (h1_base_64 - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)
        ri, ci = linear_sum_assignment(-np.abs(u_1b @ evecs))
        matched = np.empty(N, dtype=np.float64)
        matched[ri] = evals[ci]
        e1 = float(np.linalg.norm((u_1b.T * matched[None, :]) @ u_1b - h1_p))
        wB = W_in + w_in.sum(axis=1)
        lam_h1 = float(np.sum(np.abs(evals)))
        lam_h2 = float(0.25 * np.sum((np.sum(np.abs(w_in), axis=1) + np.abs(wB)) ** 2))
        Lam = lam_h1 + lam_h2
        e_sos = ecore_minus_eta_b1 - (lam_h1 - float(np.sum(evals))) - 0.5 * float(np.sum(W_in ** 2))
        e_gap = energy_upper - e_sos
        lam_eff = float(np.sqrt(max(0.0, e_gap * (2.0 * Lam - e_gap))))
        return dict(e1_mha=1e3 * e1, e2_mha=1e3 * e2, lam_eff=lam_eff, Lam=Lam, e_gap=e_gap, lam_h2=lam_h2)

    def flip_b1(wo: int, gr: int) -> int:
        b0 = wo & 1
        b1n = ((wo >> 1) & 1) ^ 1
        cands = [x for x in range(128) if (((x >> 6) ^ (x >> 5)) & 1) == gr and (x & 1) == b0 and ((x >> 1) & 1) == b1n]
        return min(cands, key=lambda x: min(abs(x - wo), 128 - abs(x - wo)))

    def opt_hl(bit_arr, weight_arr):
        h = np.zeros(77, dtype=np.int64)
        l = np.zeros(16, dtype=np.int64)
        for _ in range(14):
            for b in range(77):
                m = banks_arr == b
                t = bit_arr[m] ^ l[low_addr[m]]
                w = weight_arr[m]
                h[b] = 1 if w[t == 1].sum() > w[t == 0].sum() else 0
            for lo in range(16):
                m = low_addr == lo
                t = bit_arr[m] ^ h[banks_arr[m]]
                w = weight_arr[m]
                l[lo] = 1 if w[t == 1].sum() > w[t == 0].sum() else 0
        return h[banks_arr] ^ l[low_addr]

    def check_slot_nouts(W_all, slots_check):
        out = {}
        for k in slots_check:
            dk = W_all[:, 5 * k:5 * k + 5] ^ (W_all[:, 5 * (k - 1):5 * (k - 1) + 5] if k > 0 else 0)
            G = dk[:76 * 16].reshape(76, 16, 5)
            piv = {}
            for w in range(5):
                for b in range(7):
                    g = (G[:, :, w] >> b) & 1
                    m = g ^ g[:, :1] ^ g[:1, :] ^ g[:1, :1]
                    v = int.from_bytes(np.packbits(m[:, 1:].ravel()).tobytes(), "big")
                    while v and v.bit_length() in piv:
                        v ^= piv[v.bit_length()]
                    if v:
                        piv[v.bit_length()] = v
            out[k] = len(piv)
        return out

    def apply_slot_drop(W_in, k, p2_mask, pairs):
        """Drop slot k's NOUT by 1 via amp-weighted h^l + min-cost legal weight-2 repair pairs."""
        W = W_in.copy()
        c0 = 5 * k
        dk = W[:, c0:c0 + 5] ^ W[:, c0 - 5:c0]
        b1 = (dk >> 1) & 1
        pval = np.zeros(A, dtype=np.int64)
        for j in range(5):
            if (p2_mask >> j) & 1:
                pval ^= b1[:, j]
        cs = [
            np.where(dm_dead[:, c0 + a], 0.0, amp_v91[:, c0 + a] ** 2)
            + np.where(dm_dead[:, c0 + b], 0.0, amp_v91[:, c0 + b] ** 2)
            for a, b in pairs
        ]
        cs_arr = np.stack(cs, axis=0)
        bidx = np.argmin(cs_arr, axis=0)
        wt = cs_arr[bidx, np.arange(A)]
        tgt = opt_hl(pval, wt)
        for adr in range(A):
            if pval[adr] != tgt[adr]:
                a, b = pairs[int(bidx[adr])]
                W[adr, c0 + a] = flip_b1(int(W[adr, c0 + a]), int(gauge_pat[adr & 15, c0 + a]))
                W[adr, c0 + b] = flip_b1(int(W[adr, c0 + b]), int(gauge_pat[adr & 15, c0 + b]))
        return W

    def crush_lam_wW(W_all, w_in, W_in, max_iter=600):
        Rt_, Bt_, Ct_ = w_in.shape
        u_all = px_decode(W_all)
        u_1b = torch.from_numpy(u_all[:N]).to(DEV)
        u_2b = u_all[N:].reshape(Rt_, Bt_, N)
        P_t = torch.from_numpy(((u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :])).to(DEV)
        wc, Wc = w_in.copy(), W_in.copy()
        for alpha_lam in (1e-5, 5e-5, 2e-4):
            w64 = torch.nn.Parameter(torch.from_numpy(wc.copy()).to(DEV))
            W64 = torch.nn.Parameter(torch.from_numpy(Wc.copy()).to(DEV))
            opt = torch.optim.LBFGS([w64, W64], lr=1.0, max_iter=max_iter // 3, history_size=40,
                                    tolerance_grad=1e-11, tolerance_change=1e-13, line_search_fn="strong_wolfe")
            best_feas = [1e30, wc.copy(), Wc.copy()]
            best_any = [1e30, wc.copy(), Wc.copy()]
            def clos():
                opt.zero_grad()
                X_rc = torch.bmm(w64.transpose(1, 2), P_t)
                Xf = X_rc.reshape(Rt_ * Ct_, M_pair)
                e2 = torch.sqrt(fast_e2_sq(Xf) + 1e-16)
                wx_pair = torch.einsum("rc,rcm->m", W64, X_rc) * inv_ps_t64
                wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEV)
                wx_mat[pr_t, pc_t] = wx_pair
                wx_mat[pc_t, pr_t] = wx_pair
                h1_p = 0.5 * ((h1_base_t64 - wx_mat) + (h1_base_t64 - wx_mat).T)
                evals_t, evecs_t = torch.linalg.eigh(h1_p)
                with torch.no_grad():
                    ri, ci = linear_sum_assignment(-np.abs((u_1b @ evecs_t).detach().cpu().numpy()))
                    perm = torch.empty(N, dtype=torch.long, device=DEV)
                    perm[torch.from_numpy(ri).to(DEV)] = torch.from_numpy(ci).to(DEV)
                e1 = torch.sqrt(torch.sum(((u_1b.T * evals_t[perm].unsqueeze(0)) @ u_1b - h1_p) ** 2) + 1e-16)
                wB = W64 + w64.sum(dim=1)
                lam_h1 = torch.sum(torch.sqrt(evals_t * evals_t + 1e-12))
                lam_h2 = 0.25 * torch.sum((torch.sum(torch.sqrt(w64 * w64 + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
                Lam_t = lam_h1 + lam_h2
                e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W64 * W64)
                e_gap = energy_upper - e_sos
                lam_eff_sm = torch.sqrt(torch.clamp(e_gap * (2.0 * Lam_t - e_gap), min=1.0))
                loss = (
                    4000.0 * torch.relu(e1 - 0.01980) ** 2
                    + 4000.0 * torch.relu(e2 - 0.01980) ** 2
                    + 100.0 * torch.relu(3.9152 - e_gap) ** 2
                    + alpha_lam * lam_eff_sm
                )
                loss.backward()
                e1m, e2m, eg, le = 1e3 * float(e1.item()), 1e3 * float(e2.item()), float(e_gap.item()), float(lam_eff_sm.item())
                if e1m <= 19.99 and e2m <= 19.99 and eg > 3.91495 and le < best_feas[0]:
                    best_feas[:] = [le, w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy()]
                key = max(0.0, e1m - 19.95) ** 2 + max(0.0, e2m - 19.95) ** 2 + 10.0 * max(0.0, 3.915 - eg) ** 2 + 1e-3 * le
                if np.isfinite(key) and key < best_any[0]:
                    best_any[:] = [key, w64.detach().cpu().numpy().copy(), W64.detach().cpu().numpy().copy()]
                return loss
            try:
                opt.step(clos)
            except Exception as exc:
                print(f"    [crush_lam a={alpha_lam:.1e}] stop: {exc}", flush=True)
            wc, Wc = (best_feas[1], best_feas[2]) if best_feas[0] < 1e20 else (best_any[1], best_any[2])
            st_m = eval_full(W_all, wc, Wc)
            print(f"    [crush_lam a={alpha_lam:.1e}] e1={st_m['e1_mha']:.4f} e2={st_m['e2_mha']:.4f} lam_eff={st_m['lam_eff']:.5f} E_gap={st_m['e_gap']:.5f}", flush=True)
            del opt, w64, W64
        return wc, Wc, eval_full(W_all, wc, Wc)

    def compile_slot_best(W_all, sk, v91_t):
        """Try 16-class Affine Stage-B + Zero-pfix FIRST (targeting < v91_t!), fallback to multi-seed H8."""
        best_kmx, best_t, method = None, 10 ** 9, "none"
        spec_list = [[7, 14], [6, 9], [11, 3], [5, 13]]
        # 1) Try upgraded 16-class Affine Stage-B!
        for si, sp in enumerate(spec_list):
            try:
                _ir, kmx_txt, st = ASB.compile_affine_slot(
                    W_all, sk, special_cols=sp, max_toffolis=v91_t + 3,
                    terminal_counts=(1, 2), seed=si * 37 + sk,
                    time_limit=120.0, mu_seconds=20, verbose=False,
                )
                if st["qubits"] <= 128 and st["toffolis"] < best_t:
                    best_t, best_kmx, method = int(st["toffolis"]), kmx_txt, f"affine({sp})"
                    print(f"      k={sk} affine({sp}) seed={si}: {best_t} T (pfix={st.get('pfix')})", flush=True)
                    if best_t <= v91_t - 4:
                        break
            except Exception as exc:
                print(f"      k={sk} affine({sp}) miss: {str(exc)[:100]}", flush=True)
        # 2) Also try standard multi-seed H8 and keep whichever is strictly smaller!
        for si in range(5):
            try:
                _ir, kmx_txt, st = H8.compile_slot(
                    W_all, sk, batch_size=5, brot=7,
                    special_cols=[7, 14], time_limit=55.0, seed=si * 29 + sk, verbose=False,
                )
                if st["qubits"] <= 128 and st["toffolis"] < best_t:
                    best_t, best_kmx, method = int(st["toffolis"]), kmx_txt, f"h8(s={si})"
            except Exception as exc:
                print(f"      k={sk} h8 s={si} err: {str(exc)[:80]}", flush=True)
        return best_kmx, best_t, method

    V91_SLOT_T = {0: 245, 1: 240, 2: 213, 3: 212, 4: 212, 5: 240, 6: 213, 7: 240, 8: 205, 9: 212, 10: 212, 11: 240, 12: 209, 13: 206, 14: 205}
    best_verified = None
    tried = []
    missions = []

    def save_summary():
        (OUT / SUMMARY_NAME).write_text(
            json.dumps(dict(best_verified=best_verified, tried=tried, missions=missions, elapsed_s=round(time.time() - t0, 2)), indent=2, default=str)
        )

    def official_verify(cand_dir):
        res = V.verify(str(cand_dir))
        out = {}
        for k, v in res.items():
            if isinstance(v, (np.floating, np.integer)):
                out[k] = v.item()
            elif isinstance(v, dict):
                out[k] = {kk: (vv.item() if isinstance(vv, (np.floating, np.integer)) else vv) for kk, vv in v.items()}
            else:
                out[k] = v
        return out

    def run_rk23_mission(tag, drop_specs, recompile_slots):
        nonlocal best_verified
        print(f"\n================ MISSION {tag} (recompile={recompile_slots}) ================", flush=True)
        W_cur = W_v91.copy()
        for (k, p2_mask, pairs) in drop_specs:
            W_cur = apply_slot_drop(W_cur, k, p2_mask, pairs)
        nouts = check_slot_nouts(W_cur, recompile_slots)
        du = np.linalg.norm(px_decode(W_cur) - u_v91, axis=1)
        st0 = eval_full(W_cur, w64_v91, W64_v91)
        print(f"  [{tag}] NOUTs={nouts} rms(du)={np.sqrt(np.mean(du**2)):.5f} raw: e1={st0['e1_mha']:.4f} e2={st0['e2_mha']:.4f} lam_eff={st0['lam_eff']:.5f}", flush=True)

        w_f, W_f, st_f = crush_lam_wW(W_cur, w64_v91, W64_v91, max_iter=600)
        missions.append(dict(tag=tag, nouts=nouts, rms_du=float(np.sqrt(np.mean(du ** 2))), raw=st0, post_crush=st_f))
        save_summary()
        if st_f["e2_mha"] > 20.60 or st_f["e1_mha"] > 20.60:
            print(f"  [{tag}] post-crush above 20.60 mHa ({st_f['e1_mha']:.4f}, {st_f['e2_mha']:.4f}), skipping compile.", flush=True)
            return

        stage = OUT / f"stage_{tag}"
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True, exist_ok=True)
        for sk in range(15):
            if sk not in recompile_slots:
                shutil.copy(V91_DIR / f"angle_k_{sk}.kmb", stage / f"angle_k_{sk}.kmb")
        z_new = dict(z_v91)
        z_new["angle_words"] = W_cur.astype(z_v91["angle_words"].dtype)
        z_new["U"] = np.ascontiguousarray(px_decode(W_cur)[N:].reshape(9, 127, N), dtype=np.float64)
        z_new["W"] = np.ascontiguousarray(w_f, dtype=np.float64)
        z_new["H2_I"] = np.ascontiguousarray(W_f + w_f.sum(axis=1), dtype=np.float64)
        if "offset_W" in z_new:
            z_new["offset_W"] = np.ascontiguousarray(W_f, dtype=np.float64)
        dr.write_npz(stage / "submission.npz", z_new)

        kmx_dir = OUT / f"kmx_{tag}"
        kmx_dir.mkdir(parents=True, exist_ok=True)
        slot_tof = {}
        delta_t_pass = 0
        for sk in sorted(recompile_slots):
            best_kmx, best_t, method = compile_slot_best(W_cur, sk, V91_SLOT_T[sk])
            if best_kmx is None:
                tried.append(dict(tag=tag, status="compile_fail", failed_slot=sk))
                save_summary()
                return
            slot_tof[str(sk)] = dict(T=best_t, v91_T=V91_SLOT_T[sk], method=method)
            delta_t_pass += (best_t - V91_SLOT_T[sk])
            kp = kmx_dir / f"angle_k_{sk}.kmx"
            kp.write_text(best_kmx)
            kickmix.Circuit.from_file(str(kp), format="kmx").to_file(str(stage / f"angle_k_{sk}.kmb"), format="kmb")
            print(f"    [{tag}] k={sk}: {best_t} T (V91={V91_SLOT_T[sk]} T, delta={best_t - V91_SLOT_T[sk]:+d}) via {method}", flush=True)
        print(f"  [{tag}] TOTAL delta_T/pass = {delta_t_pass:+d} (new T_pass={3304 + delta_t_pass})", flush=True)

        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists():
            shutil.rmtree(refit_b)
        rep_b = dr.run(stage, refit_b, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                       arm="B", rounds=12, max_evals=1200, kick_rounds=4, e2t=19.99992, gap_margin=1e-7,
                       threads=4, gauge_procs=4, verify_after=False)
        (OUT / f"refit_{tag}_B.json").write_text(json.dumps(rep_b, indent=2, default=str))
        after_b = rep_b.get("after") or {}
        print(f"  [{tag}] refitB: passes={rep_b.get('after_passes')} after={after_b}", flush=True)
        if not (rep_b.get("after_passes") and float(after_b.get("error_1_mHa", 99)) <= 20.0 and float(after_b.get("error_2_mHa", 99)) <= 20.0 and float(after_b.get("E_gap", 0)) > E_GAP_MIN):
            tried.append(dict(tag=tag, status="gate_fail", after=after_b, slot_tof=slot_tof, delta_t_pass=delta_t_pass))
            save_summary()
            return
        final_dir = refit_b / "dfthcsos"
        refit_a = OUT / f"refitA_{tag}"
        if refit_a.exists():
            shutil.rmtree(refit_a)
        try:
            rep_a = dr.run(final_dir, refit_a, verifier_dir=str(VERIF_DIR), kickmix_dir=str(Path(kickmix.__file__).parent),
                           arm="A", rounds=8, max_evals=800, kick_rounds=3, e2t=19.99992, gap_margin=1e-7,
                           threads=4, gauge_procs=4, verify_after=False)
            after_a = rep_a.get("after") or {}
            if rep_a.get("after_passes") and float(after_a.get("error_1_mHa", 99)) <= 20.0 and float(after_a.get("error_2_mHa", 99)) <= 20.0 and float(after_a.get("E_gap", 0)) > E_GAP_MIN:
                final_dir = refit_a / "dfthcsos"
        except Exception as exc:
            print(f"  [{tag}] arm=A warn: {exc}", flush=True)

        vres = official_verify(final_dir)
        (OUT / f"official_{tag}.json").write_text(json.dumps(vres, indent=2, default=str))
        score = vres.get("score")
        delta = None if score is None else float(score) - V91_SCORE
        print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={score} delta={delta} lam_eff={vres.get('lambda_eff')} T={vres.get('toffoli_count')} Q={vres.get('num_qubits')} ***", flush=True)
        tried.append(dict(tag=tag, recompile_slots=recompile_slots, slot_tof=slot_tof, delta_t_pass=delta_t_pass,
                          status=vres.get("status"), score=score, delta=delta, toffoli_count=vres.get("toffoli_count"),
                          num_qubits=vres.get("num_qubits"), lambda_eff=vres.get("lambda_eff"),
                          metrics=vres.get("metrics"), resources=vres.get("resources")))
        if vres.get("status") == "PASS" and score is not None:
            if float(score) < V91_SCORE:
                pdir = OUT / f"pass_{tag}"
                if pdir.exists():
                    shutil.rmtree(pdir)
                shutil.copytree(final_dir, pdir)
            if best_verified is None or float(score) < float(best_verified["score"]):
                best_verified = {**vres, "tag": tag, "recompile_slots": recompile_slots, "slot_tof": slot_tof}
                bdir = OUT / "best_verified_dfthcsos"
                if bdir.exists():
                    shutil.rmtree(bdir)
                shutil.copytree(final_dir, bdir)
                print(f"  [{tag}] NEW BEST VERIFIED {float(score):,.2f} -> {bdir}!!", flush=True)
        save_summary()

    save_summary()
    P_6 = [(i, j) for i in (0, 1, 2) for j in (3, 4)]
    # M1: k=9 ONLY (NOUT 24->23, rms(du)=0.00210!!)
    run_rk23_mission("M1_k9_rk23", [(9, 0b00111, P_6)], [9, 10])
    # M2: k=3 ONLY (NOUT 24->23, rms(du)=0.00266!!)
    run_rk23_mission("M2_k3_rk23", [(3, 0b00111, P_6)], [3, 4])
    # M3: k=12 ONLY (NOUT 24->23, rms(du)=0.00315!!)
    run_rk23_mission("M3_k12_rk23", [(12, 0b00011, [(1, 3), (0, 4)])], [12, 13])
    # M4: k=14 ONLY (NOUT 23->22, rms(du)=0.00346!! 14/15 V91 loaders verbatim!)
    run_rk23_mission("M4_k14_rk22_affine", [(14, 0b01001, [(0, 1), (3, 4)])], [14])
    # M5: STACKED COMBO (k=9 + k=3 + k=12 + k=14!)
    run_rk23_mission(
        "M5_stack_k9_k3_k12_k14",
        [(3, 0b00111, P_6), (9, 0b00111, P_6), (12, 0b00011, [(1, 3), (0, 4)]), (14, 0b01001, [(0, 1), (3, 4)])],
        [3, 4, 9, 10, 12, 13, 14],
    )

    save_summary()
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['score'] if best_verified else None}", flush=True)


if __name__ == "__main__":
    main()
'''


def main():
    b64 = build_code_lzma_b64()
    code = SCRIPT.replace("__B64_TOOLS__", b64)
    kdir = EXP / "kaggle_ccjjllt_v91_affine_rk23"
    kdir.mkdir(parents=True, exist_ok=True)
    py_path = kdir / "run_v91_affine_rk23.py"
    py_path.write_text(code)
    py_compile.compile(str(py_path), doraise=True)
    meta = {
        "id": "ccjjllt/qcc-chem-v91-affine-rk23-k9k3k12-20261203",
        "title": "qcc-chem-v91-affine-rk23-k9k3k12-20261203",
        "code_file": "run_v91_affine_rk23.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
        "kernel_sources": ["ccjjllt/qcc-chem-gpu-turbo-v2-20261201"],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Built ccjjllt/qcc-chem-v91-affine-rk23-k9k3k12-20261203 -> {py_path} ({py_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
