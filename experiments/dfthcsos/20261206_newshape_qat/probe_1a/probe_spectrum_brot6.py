#!/usr/bin/env python3
"""Probe 1A (Kaggle CPU): Exact FeMoCo T_eff Spectrum, RC Lower Bounds & brot=6 Tree Error_1."""
from __future__ import annotations

import glob
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

# Locate verifiers on /kaggle/input
COMP_CANDS = glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True)
assert COMP_CANDS, f"Cannot find dfthcsos verifier in /kaggle/input: {glob.glob('/kaggle/input/*')}"
VER_ROOT = str(Path(COMP_CANDS[0]).resolve().parents[1])
if VER_ROOT not in sys.path:
    sys.path.insert(0, VER_ROOT)

from dfthcsos.scoreinfra import dfthc_math, reference
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

OUT = Path("/kaggle/working")


def find_aaron_npz() -> tuple[dict[str, np.ndarray], np.ndarray]:
    zips = glob.glob("/kaggle/input/**/submission*", recursive=True)
    for zp in sorted(zips):
        p = Path(zp)
        if p.is_file() and zipfile.is_zipfile(p):
            with zipfile.ZipFile(p) as zf:
                if "dfthcsos/submission.npz" in zf.namelist():
                    raw = zf.read("dfthcsos/submission.npz")
                    with np.load(io.BytesIO(raw), allow_pickle=False) as d:
                        arrs = {k: np.array(d[k]) for k in d.files}
                    print(f"Loaded baseline submission.npz from {p}", flush=True)
                    return arrs, np.array(arrs["tree_edges"], dtype=np.int64)
    raise FileNotFoundError("Cannot find aaronflouro submission.npz")


def balanced_binary_tree(N: int) -> np.ndarray:
    edges = []
    for c in range(1, N):
        p = (c - 1) // 2
        edges.append((p, c))
    return np.array(edges, dtype=np.int64)


def bfs_tree_from_vec_order(N: int, branching: int = 2) -> np.ndarray:
    edges = []
    for c in range(1, N):
        p = (c - 1) // branching
        edges.append((p, c))
    return np.array(edges, dtype=np.int64)


def path_tree(N: int) -> np.ndarray:
    return np.array([(i, i + 1) for i in range(N - 1)], dtype=np.int64)


def star_tree(N: int) -> np.ndarray:
    return np.array([(0, i) for i in range(1, N)], dtype=np.int64)


def encode_givens_angles(u_mat: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Invert reconstruct_u_vectors(theta_over_pi, edges) exactly on a general tree!

    Forward loop does for (p, c) in edges:
      [pv'; cv'] = [[cos t, -sin t], [sin t, cos t]] [pv; cv], starting from v = e_0.
    Wait: forward modifies parent_p possibly multiple times and sets child_c ONCE!
    Working BACKWARD over edges: at step e=(p, c), child_c is finalized (never touched again after e!),
    while parent_p had previous value pv_before and c started at 0 before edge e!
    WAIT: check! In reconstruct_u_vectors:
      vectors[:, 0] = 1.0 (all others 0.0)
      for edge (p, c):
        pv = vectors[:, p], cv = vectors[:, c]  (at first touch of c, cv == 0!)
        vec[:, p] = cos(t)*pv - sin(t)*0 = cos(t)*pv
        vec[:, c] = sin(t)*pv + cos(t)*0 = sin(t)*pv  !
    So reverse from last edge to first edge recovers the EXACT angles modulo pi!
    """
    A, N = u_mat.shape
    v = np.array(u_mat, dtype=np.float64, copy=True)
    # Normalize rows first
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    thetas_over_pi = np.zeros((A, N - 1), dtype=np.float64)
    for idx in range(len(edges) - 1, -1, -1):
        p, c = int(edges[idx, 0]), int(edges[idx, 1])
        xp = v[:, p]
        xc = v[:, c]
        # Before this edge, child c was 0, so (xp, xc) = r * (cos t, sin t) with r = hypot(xp, xc).
        # Wait: sign of r matches pv_before! Pick theta in [0, 2pi) such that pv_before = +hypot?
        # Even better: only overall vector sign matters for outer product! Choose r = sqrt(xp^2+xc^2) * sgn?
        # Wait: on tree root 0 at idx=0, pv must end up +1.0! So always set new pv = +hypot(xp, xc)!
        # Wait: if pv is modified at multiple children, pv_before needs to have consistent sign with earlier edges!
        # Choosing +hypot always leaves pv >= 0 all the way up to root! And if at root v[:, 0] < 0? Since hypot >= 0, v[:, 0] == +1.0 ALWAYS!
        t = np.arctan2(xc, xp)  # in (-pi, pi]
        # map to [0, 2pi)
        t = np.mod(t, 2.0 * np.pi)
        thetas_over_pi[:, idx] = t / np.pi
        v[:, p] = np.hypot(xp, xc)
        v[:, c] = 0.0
    return thetas_over_pi


def greedy_coord_refine_onebody(
    words_init: np.ndarray,
    edges: np.ndarray,
    brot: int,
    h1_thc: np.ndarray,
    S: np.ndarray,
    beta_1: float,
    electrons: int,
    W_rc: np.ndarray,
    X_rc: np.ndarray,
    max_sweeps: int = 4,
) -> tuple[float, np.ndarray]:
    N = edges.shape[0] + 1
    mask = (1 << brot) - 1
    scale = 1 << (brot - 1)
    h1_prime = dfthc_math.build_h1_prime(h1_thc, S, beta_1, electrons, W_rc, X_rc)
    evals, evecs = np.linalg.eigh(h1_prime)
    # Match order
    words = words_init.copy()
    u_cur = dfthc_math.reconstruct_u_vectors(words / scale, edges)
    from scipy.optimize import linear_sum_assignment
    overlaps = np.abs(u_cur @ evecs)
    ri, ci = linear_sum_assignment(-overlaps)
    # Target matrix h1_prime_target reconstructed with fixed matching initially, then re-evaluate exact
    matched_evals = np.empty(N, dtype=np.float64)
    matched_evals[ri] = evals[ci]

    def exact_err1(w):
        u = dfthc_math.reconstruct_u_vectors(w / scale, edges)
        return dfthc_math.h1_thc_reconstruction_error(u, h1_thc, S, beta_1, electrons, W_rc, X_rc), u

    best_err, u_cur = exact_err1(words)
    # Fast Frobenius objective with matched eigenvalues: H_rec = sum_j lam_j u_j u_j^T
    # Note minimizing ||H_rec - h1_prime||_F directly lowers exact error_1 (identical up to assignment).
    H_rec = np.einsum("j,jp,jq->pq", matched_evals, u_cur, u_cur)
    diff = H_rec - h1_prime
    cur_f2 = float(np.sum(diff * diff))
    for sweep in range(max_sweeps):
        improved = 0
        for row in range(N):
            lam_r = matched_evals[row]
            u_r = u_cur[row].copy()
            # Rank-1 target: diff_without_r = diff - lam_r * u_r u_r^T
            diff_no_r = diff - lam_r * np.outer(u_r, u_r)
            for col in range(N - 1):
                w0 = int(words[row, col])
                best_w = w0
                best_row_f2 = cur_f2
                best_ur = u_r
                for d in (-2, -1, 1, 2):
                    w_cand = (w0 + d) & mask
                    w_tmp = words[row].copy()
                    w_tmp[col] = w_cand
                    u_cand = dfthc_math.reconstruct_u_vectors((w_tmp / scale)[None, :], edges)[0]
                    # ||diff_no_r + lam_r * u_cand u_cand^T||_F^2 = ||diff_no_r||^2 + lam_r^2 + 2*lam_r * u_cand^T diff_no_r u_cand
                    val = float(np.sum(diff_no_r * diff_no_r) + lam_r * lam_r + 2.0 * lam_r * (u_cand @ diff_no_r @ u_cand))
                    if val < best_row_f2 - 1e-14:
                        best_row_f2 = val
                        best_w = w_cand
                        best_ur = u_cand
                if best_w != w0:
                    words[row, col] = best_w
                    u_r = best_ur
                    cur_f2 = best_row_f2
                    diff = diff_no_r + lam_r * np.outer(u_r, u_r)
                    improved += 1
            u_cur[row] = u_r
        err_now, _ = exact_err1(words)
        print(f"  sweep {sweep}: improved={improved}, err1={err_now:.6f}", flush=True)
        if improved == 0:
            break
    err_final, _ = exact_err1(words)
    return err_final, words


def main():
    t0 = time.time()
    ref = reference.load_reference(reference.check_fcidump())
    shifts = reference.load_fixed_shifts()
    N = int(ref["orbitals"])
    S = np.asarray(dfthc_math.symmetric_from_lower(shifts["Hsym_lower"], N), dtype=np.float64)
    beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
    oei = np.asarray(ref["oei"], dtype=np.float64)
    tei = np.asarray(ref["tei"], dtype=np.float64)
    h1_thc = oei - 0.5 * np.einsum("prrq->pq", tei)

    # 1. Exact isometric (2926, 2926) symmetric T_eff matrix!
    # Packed tril indices (p >= q)
    tril_r, tril_c = np.tril_indices(N)
    M = len(tril_r)  # 2926
    mult = np.where(tril_r == tril_c, 1.0, math.sqrt(2.0))
    # Build T_eff_full = tei + 0.5*(S otimes I + I otimes S) in 4D, or directly via packed indices!
    diag = np.arange(N)
    T_eff = tei.copy()
    T_eff[:, :, diag, diag] += 0.5 * S[:, :, None]
    T_eff[diag, diag, :, :] += 0.5 * S[None, :, :]
    T_pack = T_eff[np.ix_(tril_r, )]  # wait, pair indexing:
    T_mat = T_eff[tril_r[:, None], tril_c[:, None], tril_r[None, :], tril_c[None, :]]
    # Exact symmetry & isometric Frobenius scaling:
    T_mat = T_mat * (mult[:, None] * mult[None, :])
    max_asym = float(np.max(np.abs(T_mat - T_mat.T)))
    full_norm = float(np.linalg.norm(T_eff.ravel()))
    mat_norm = float(np.linalg.norm(T_mat.ravel()))
    print(f"T_mat isometric check: M={M}, max_asym={max_asym:.3e}, tensor_norm={full_norm:.6f}, mat_norm={mat_norm:.6f}", flush=True)
    del T_eff

    evals = np.linalg.eigvalsh(T_mat)  # ascending
    # Compare positive eigenvalues (PSD low-rank sum_k X_k otimes X_k!) vs largest |eig| (indefinite X_k otimes Y_k not allowed; remember H2 = +sum_rc X_rc otimes X_rc is STRICTLY PSD!)
    pos_evals = np.sort(evals[evals > 0])[::-1]
    neg_tail_sq = float(np.sum(evals[evals <= 0] ** 2))
    abs_evals = np.sort(np.abs(evals))[::-1]
    print(f"Eigenvalues: total={len(evals)}, positive={len(pos_evals)}, max_pos={pos_evals[0]:.4f}, min_neg={evals[0]:.6f}, neg_tail_error2={math.sqrt(neg_tail_sq):.6f}", flush=True)

    psd_bounds = {}
    sv_bounds = {}
    print("\n=== EXACT ECKART-YOUNG ERROR_2 LOWER BOUNDS vs TOTAL RANK K = R*C ===")
    for K in [250, 280, 300, 320, 340, 360, 380, 405, 420, 432, 450, 468, 480, 504, 540, 600]:
        # Best PSD rank-K matrix has error_2^2 = neg_tail_sq + sum(pos_evals[K:]**2)
        e2_psd = math.sqrt(neg_tail_sq + float(np.sum(pos_evals[K:] ** 2)))
        e2_sv = math.sqrt(float(np.sum(abs_evals[K:] ** 2)))
        psd_bounds[K] = e2_psd
        sv_bounds[K] = e2_sv
        print(f"  K={K:3d}: PSD_floor(sum X^T X) = {e2_psd:.6f} Ha ({e2_psd*1000:6.3f} mHa) | general_SV_floor = {e2_sv:.6f}", flush=True)

    # 2. Save compact top-K eigendecomposition + uncompressed symmetric T_mat (float64 ~68 MB or float32 + residual) for Colab T4!
    # Actually T_mat compressed zlib numpy is ~30 MB; let's save T_mat + oei + h1_thc + S + beta_1 + reference scalars
    np.savez_compressed(
        OUT / "femoco_compact.npz",
        T_mat=T_mat.astype(np.float64),
        tril_r=tril_r.astype(np.int32),
        tril_c=tril_c.astype(np.int32),
        mult=mult.astype(np.float64),
        oei=oei.astype(np.float64),
        h1_thc=h1_thc.astype(np.float64),
        S=S.astype(np.float64),
        beta_1=np.array(beta_1, dtype=np.float64),
        ecore=np.array(float(ref["ecore"]), dtype=np.float64),
        electrons=np.array(int(ref["electrons"]), dtype=np.int64),
        energy_upper=np.array(float(reference.UPPER_ENERGY), dtype=np.float64),
    )
    print(f"Saved femoco_compact.npz ({(OUT / 'femoco_compact.npz').stat().st_size / 1e6:.2f} MB)", flush=True)

    # 3. Evaluate baseline Aaron Flouro & brot=6 tree sensitivity for error_1 <= 0.020
    arrs, baseline_edges = find_aaron_npz()
    u_aaron = np.asarray(arrs["U"], dtype=np.float64)
    w_aaron = np.asarray(arrs["W"], dtype=np.float64)
    H2_I_aaron = np.asarray(arrs["H2_I"], dtype=np.float64)
    W_rc = H2_I_aaron - np.sum(w_aaron, axis=1)
    X_rc = dfthc_math.reconstruct_x(u_aaron, w_aaron)
    X_rc = np.tril(X_rc) + np.swapaxes(np.tril(X_rc, k=-1), -1, -2)
    h1_prime = dfthc_math.build_h1_prime(h1_thc, S, beta_1, int(ref["electrons"]), W_rc, X_rc)
    evals_h1, evecs_h1 = np.linalg.eigh(h1_prime)
    u_1b = evecs_h1.T.copy()  # (76, 76), exact eigenvectors of h1_prime

    trees = {
        "aaron_baseline": baseline_edges,
        "balanced_bin": balanced_binary_tree(N),
        "branch3": bfs_tree_from_vec_order(N, 3),
        "branch4": bfs_tree_from_vec_order(N, 4),
        "path": path_tree(N),
        "star": star_tree(N),
    }

    tree_results = {}
    print("\n=== ONE-BODY ERROR_1 vs GIVENS TREE & BROT (exact round + 4-sweep coord refine) ===")
    for brot in [5, 6, 7]:
        scale = 1 << (brot - 1)
        mask = (1 << brot) - 1
        tree_results[str(brot)] = {}
        for tname, edges in trees.items():
            t_pi = encode_givens_angles(u_1b, edges)
            # verify encode invertibility in float64
            u_check = dfthc_math.reconstruct_u_vectors(t_pi, edges)
            # note eigenvectors up to global sign
            dots = np.abs(np.sum(u_check * u_1b, axis=1))
            assert np.min(dots) > 1 - 1e-10, f"Tree {tname} failed float64 encode inverse! min_dot={np.min(dots)}"
            words = np.rint(t_pi * scale).astype(np.int64) & mask
            u_q = dfthc_math.reconstruct_u_vectors(words / scale, edges)
            err_round = dfthc_math.h1_thc_reconstruction_error(u_q, h1_thc, S, beta_1, int(ref["electrons"]), W_rc, X_rc)
            err_ref = err_round
            if brot in (5, 6) and tname in ("aaron_baseline", "balanced_bin", "branch3", "branch4", "star"):
                print(f"Refining brot={brot}, tree={tname}, round_err1={err_round:.6f} ...", flush=True)
                err_ref, _ = greedy_coord_refine_onebody(
                    words, edges, brot, h1_thc, S, beta_1, int(ref["electrons"]), W_rc, X_rc, max_sweeps=4
                )
            tree_results[str(brot)][tname] = {"round_err1": err_round, "refined_err1": err_ref}
            print(f"brot={brot} tree={tname:15s} | round_err1={err_round:.6f} | refined_err1={err_ref:.6f}", flush=True)

    summary = {
        "elapsed_s": time.time() - t0,
        "neg_tail_error2": math.sqrt(neg_tail_sq),
        "psd_bounds": psd_bounds,
        "sv_bounds": sv_bounds,
        "tree_results": tree_results,
    }
    (OUT / "probe1a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nDONE in {summary['elapsed_s']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
