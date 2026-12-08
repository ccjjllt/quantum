#!/usr/bin/env python3
"""Audit c2b92683 (244,298,424.42, C=45, T=12,872):
  1. Unpack & verify c2b92683_base/ and aaron_base/ with unmodified dfthcsos/verify.py.
  2. X-ray all 15 Aaron Flouro angle_k_0..14.kmb loaders (gates, dead words, GF(2) column degrees, 2t vs 1t).
  3. X-ray C=45 -> C=44 feasibility (per-copy norms, per-block singular values, exact-D_sub C=44 min e2).
"""
import glob
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

OUT = Path("/kaggle/working")


def shab(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def find_comp_dir() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation"),
    ):
        if (p / "verifiers" / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent.parent
    raise FileNotFoundError("competition dir not found")


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"/kaggle/input/**/{name}", recursive=True))
    if not hits:
        raise FileNotFoundError(f"{name} not found in /kaggle/input")
    return Path(hits[0])


def gf2_rank_rows(mat: np.ndarray) -> int:
    """GF(2) rank of boolean matrix [nrows, ncols] with ncols <= 64 or general."""
    rows = mat.astype(np.uint8).copy()
    r, c = rows.shape
    rank = 0
    for col in range(c):
        piv = -1
        for i in range(rank, r):
            if rows[i, col]:
                piv = i
                break
        if piv < 0:
            continue
        if piv != rank:
            rows[[rank, piv]] = rows[[piv, rank]]
        mask = rows[:, col].astype(bool)
        mask[rank] = False
        rows[mask] ^= rows[rank]
        rank += 1
    return rank


def anf_degree_16(bits16: np.ndarray) -> int:
    """Exact algebraic degree (0..4) of a 4-bit Boolean truth table of length 16."""
    c = bits16.astype(np.uint8).copy()
    for b in range(4):
        step = 1 << b
        for i in range(0, 16, 2 * step):
            c[i + step : i + 2 * step] ^= c[i : i + step]
    nz = np.nonzero(c)[0]
    if len(nz) == 0:
        return -1
    return max(int(bin(int(idx)).count("1")) for idx in nz)


def main():
    t0 = time.time()
    comp = find_comp_dir()
    ver = comp / "verifiers"
    kick = comp / "kickmix"
    sys.path[:0] = [str(kick), str(ver)]

    import kickmix as km
    import dfthcsos.verify as V

    good_zip = find_file("submission.zip")
    aaron_bin = find_file("submission_zip.bin")
    print(f"Found goodpjw zip: {good_zip} | aaron bin: {aaron_bin}", flush=True)

    c2b_dir = OUT / "c2b92683_base"
    aaron_dir = OUT / "aaron_base"
    c2b_dir.mkdir(parents=True, exist_ok=True)
    aaron_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(good_zip, "r") as zz:
        for n in zz.namelist():
            if n.startswith("dfthcsos/"):
                fn = n.split("/", 1)[1]
                (c2b_dir / fn).write_bytes(zz.read(n))

    with zipfile.ZipFile(aaron_bin, "r") as zz:
        for n in zz.namelist():
            if n.startswith("dfthcsos/"):
                fn = n.split("/", 1)[1]
                (aaron_dir / fn).write_bytes(zz.read(n))

    print("c2b92683 submission.npz sha256:", shab((c2b_dir / "submission.npz").read_bytes()), flush=True)
    print("aaron    submission.npz sha256:", shab((aaron_dir / "submission.npz").read_bytes()), flush=True)

    res = V.verify(str(c2b_dir))
    res_clean = {
        k: (v.item() if isinstance(v, (np.floating, np.integer)) else
            ({k2: (v2.item() if isinstance(v2, (np.floating, np.integer)) else v2) for k2, v2 in v.items()} if isinstance(v, dict) else v))
        for k, v in res.items()
    }
    (OUT / "c2b92683_verify.json").write_text(json.dumps(res_clean, indent=2, default=str))
    print(
        f"OFFICIAL VERIFY c2b92683 ({time.time()-t0:.1f}s): status={res_clean['status']} "
        f"score={res_clean['score']:.4f} lam_eff={res_clean['lambda_eff']:.12f} T={res_clean['toffoli_count']}",
        flush=True,
    )

    with np.load(c2b_dir / "submission.npz", allow_pickle=False) as z:
        arr = {k: z[k].copy() for k in z.files}
    with np.load(aaron_dir / "submission.npz", allow_pickle=False) as z:
        arr_a = {k: z[k].copy() for k in z.files}

    print("\n=== ARRAY SHAPES & WORD DIFF ===", flush=True)
    for k in arr:
        print(f"  {k:15s}: shape={arr[k].shape} dtype={arr[k].dtype}", flush=True)
    print("  words diff (c2b vs aaron):", int(np.sum(arr["angle_words"] != arr_a["angle_words"])), flush=True)
    print("  edges diff (c2b vs aaron):", int(np.sum(arr["tree_edges"] != arr_a["tree_edges"])), flush=True)

    words = arr["angle_words"]  # (1219, 75)
    edges = arr["tree_edges"]   # (75, 2)
    NV, NW = words.shape
    vec = np.zeros((NV, 76), dtype=np.float64)
    vec[:, 0] = 1.0
    AMP = np.zeros((NV, NW), dtype=np.float64)
    for r, (p, c) in enumerate(edges):
        AMP[:, r] = np.abs(vec[:, p])
        th = np.pi * words[:, r].astype(np.float64) / 64.0
        pv, cv = vec[:, p].copy(), vec[:, c].copy()
        vec[:, p] = np.cos(th) * pv - np.sin(th) * cv
        vec[:, c] = np.sin(th) * pv + np.cos(th) * cv

    # =========================================================================
    # ATTACK 1 X-RAY: All 15 angle_k_0..14.kmb loaders + GF(2) column structure
    # =========================================================================
    print("\n=== ATTACK 1 X-RAY: 15 AARON FLOURO LOADERS (3,225 T/pass) ===", flush=True)
    loader_stats = []
    tot_tof = 0
    for k in range(15):
        c = km.Circuit.from_file(str(c2b_dir / f"angle_k_{k}.kmb"), "kmb")
        b = io.BytesIO()
        c.to_file(b, format="kmx")
        counts = {}
        max_q = 0
        for line in b.getvalue().decode().splitlines():
            t = line.split()
            if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
                continue
            counts[t[0]] = counts.get(t[0], 0) + 1
            for x in t[1:]:
                if x.startswith("q"):
                    max_q = max(max_q, int(x[1:]))
        tof = counts.get("CCX", 0) + counts.get("CCZ", 0)
        tot_tof += tof

        # Word diff D_k = words_k ^ words_{k-1} (35 bits across 1219 addrs)
        w_cur = words[:, 5 * k : 5 * k + 5]
        w_prv = np.zeros_like(w_cur) if k == 0 else words[:, 5 * (k - 1) : 5 * k]
        dw = w_cur ^ w_prv
        bits35 = np.stack([((dw[:, j] >> i) & 1).astype(np.uint8) for j in range(5) for i in range(7)], axis=1)  # (1219, 35)
        dead_k = AMP[:, 5 * k : 5 * k + 5] < 1e-9  # (1219, 5)
        # Pad 1219 -> 77 * 16 = 1232 (last 13 entries in bank 76 are don't care)
        pad = np.zeros((77 * 16, 35), dtype=np.uint8)
        pad[:NV] = bits35
        pad_b = pad.reshape(77, 16, 35)

        dead_pad = np.ones((77 * 16, 5), dtype=bool)
        dead_pad[:NV] = dead_k
        dead_b = dead_pad.reshape(77, 16, 5)
        # Banks with >= 1 dead word in slot j
        dead_banks_per_slot = [int(np.sum(np.any(dead_b[:, :, j], axis=1))) for j in range(5)]

        # Low-degree per bank across first 76 full banks (0..75), per column 0..34
        col_max_deg = []
        col_zero_cnt = 0
        col_deg3_cnt = 0
        col_deg4_cnt = 0
        for col in range(35):
            if col % 7 == 6:
                col_max_deg.append(-1)
                continue
            degs = [anf_degree_16(pad_b[bk, :, col]) for bk in range(76)]
            md = max(degs)
            col_max_deg.append(md)
            if md < 0:
                col_zero_cnt += 1
            elif md == 3:
                col_deg3_cnt += 1
            elif md == 4:
                col_deg4_cnt += 1

        # Also check how many non-cached-style linear/quad terms vs HMR (cached ANDs)
        info = dict(
            k=k,
            tof=tof,
            hmr=counts.get("HMR", 0),
            cx=counts.get("CX", 0),
            cz=counts.get("CZ", 0),
            max_q=max_q + 1,
            dead_words=int(np.sum(dead_k)),
            dead_banks=dead_banks_per_slot,
            col_zero=col_zero_cnt,
            col_deg3=col_deg3_cnt,
            col_deg4=col_deg4_cnt,
            col_max_deg=col_max_deg,
        )
        loader_stats.append(info)
        print(
            f"  k={k:2d}: T={tof:3d} HMR={counts.get('HMR',0):3d} CX={counts.get('CX',0):4d} Q={max_q+1:3d} | "
            f"dead_w={int(np.sum(dead_k)):4d} dead_bk={dead_banks_per_slot} | "
            f"deg<=2:{30-col_zero_cnt-col_deg3_cnt-col_deg4_cnt:2d} deg3:{col_deg3_cnt:2d} deg4:{col_deg4_cnt:2d} zero:{col_zero_cnt:2d}",
            flush=True,
        )
    print(f"  TOTAL 1-pass Toffoli = {tot_tof} (2*tot + 6422 = {2*tot_tof + 6422})", flush=True)

    # Check Aaron vs V91 Loader Toffoli count diff & remaining Toffoli structure
    # Note: in a 5-slot loader, how many Toffolis are spent on cached bank/low/mix ANDs vs word products?
    # Total CCX = cached_ANDs (HMR!) + word_products! Let's print (tof - hmr) = word_products!
    print("\n  Decomposition: T_loader = HMR (cached features) + (T - HMR) (word products):", flush=True)
    for info in loader_stats:
        print(f"    k={info['k']:2d}: T={info['tof']:3d} = HMR({info['hmr']:3d}) + Prod({info['tof']-info['hmr']:3d})", flush=True)

    # =========================================================================
    # ATTACK 3 X-RAY: C=45 -> C=44 Feasibility & Bottleneck Diagnosis
    # =========================================================================
    print("\n=== ATTACK 3 X-RAY: C=45 -> C=44 FEASIBILITY ===", flush=True)
    W = arr["W"].astype(np.float64)     # (9, 127, 45)
    H2I = arr["H2_I"].astype(np.float64) # (9, 45)
    R, B, C = W.shape

    inputs = V.load_inputs(c2b_dir / "submission.npz")
    from dfthcsos.scoreinfra.dfthc_math import reconstruct_u_vectors, split_u_vectors
    theta_over_pi = words.astype(np.float64) / 64.0
    u_all = reconstruct_u_vectors(theta_over_pi, edges)
    u_all = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
    _, u_b_rho = split_u_vectors(u_all, inputs.w)
    u_b_rho = u_b_rho / np.linalg.norm(u_b_rho, ord=2, axis=2, keepdims=True)

    N = inputs.num_orbitals
    M = N * (N + 1) // 2
    tril_i, tril_j = np.tril_indices(N)
    pack_scale = np.where(tril_i == tril_j, 1.0, np.sqrt(2.0))
    S = np.asarray(inputs.S, dtype=np.float64)
    tei = np.asarray(inputs.ref["tei"], dtype=np.float64)
    T_eff = tei.copy()
    diag = np.arange(N)
    T_eff[:, :, diag, diag] += 0.5 * S[:, :, None]
    T_eff[diag, diag, :, :] += 0.5 * S[None, :, :]
    T_pack = T_eff[tril_i, tril_j][:, tril_i, tril_j] * (pack_scale[:, None] * pack_scale[None, :])
    del T_eff, tei

    A_pack = (u_b_rho[:, :, tril_i] * u_b_rho[:, :, tril_j]) * pack_scale[None, None, :]
    A_2d = A_pack.reshape(R * B, M)
    Q_qr, R_qr = np.linalg.qr(A_2d.T, mode="reduced")
    K = Q_qr.shape[1]
    C_A = np.ascontiguousarray(R_qr.T.reshape(R, B, K))
    QT = Q_qr.T @ T_pack
    T_sub = 0.5 * (QT @ Q_qr + (QT @ Q_qr).T)
    T_rem = T_pack - Q_qr @ QT
    T_cross = T_rem @ Q_qr
    T_pp = T_rem - T_cross @ Q_qr.T
    T_perp_norm2 = float(np.sum(T_pp * T_pp) + 2.0 * np.sum(T_cross * T_cross))
    del T_pack, T_rem, T_cross, T_pp, QT, A_pack, Q_qr, R_qr

    print(f"  Subspace K={K} (out of M={M}), T_perp_min_e2 = {np.sqrt(T_perp_norm2):.8f}", flush=True)

    # Inspect per-(r, c) copy weight norms & rank/eigenvalues of Y2
    Y = np.empty((R, C, K), dtype=np.float64)
    for r in range(R):
        Y[r] = W[r].T @ C_A[r]
    Y2 = Y.reshape(R * C, K)
    # Eigenvalues of Y2.T @ Y2 vs T_sub!
    eig_T = np.linalg.eigvalsh(T_sub)
    print(f"  T_sub rank>1e-6: {int(np.sum(np.abs(eig_T) > 1e-6))} / {K}, top5={eig_T[-5:][::-1].round(4)}, bot5={eig_T[:5].round(4)}", flush=True)
    # Notice! T_sub has BOTH positive and negative eigenvalues? No, Y2.T @ Y2 is PSD! Let's check negative eigenvalues of T_sub!
    neg_eigs = eig_T[eig_T < -1e-4]
    print(f"  T_sub negative eigs (count={len(neg_eigs)}): sum(neg^2)={np.sum(neg_eigs**2):.6e}, sqrt={np.sqrt(np.sum(neg_eigs**2)+T_perp_norm2):.8f}", flush=True)
    # Wait: how many eigenvalues of Y2.T @ Y2 are > 1e-3?
    eig_Y = np.linalg.eigvalsh(Y2.T @ Y2)
    print(f"  Y2.T@Y2 rank>1e-4: {int(np.sum(eig_Y > 1e-4))} / {K} (note R*C = {R*C})", flush=True)
    print(f"  Smallest 10 positive eigs of Y2.T@Y2: {eig_Y[eig_Y > 1e-8][:10].round(6)}", flush=True)

    # Per-copy norms across c=0..44 (global copy c) and per-block (r, c)
    copy_frob = np.linalg.norm(W, axis=(0, 1))
    copy_l1 = np.sum(np.abs(W), axis=(0, 1)) + np.sum(np.abs(H2I), axis=0)
    order_c = np.argsort(copy_frob)
    print("  Weakest 8 global copies (c, frob, l1):", [(int(c), round(float(copy_frob[c]), 5), round(float(copy_l1[c]), 5)) for c in order_c[:8]], flush=True)

    # Also check per-block (r, c) weakest norms!
    rc_frob = np.linalg.norm(W, axis=1)  # (9, 45)
    for r in range(R):
        oc = np.argsort(rc_frob[r])[:3]
        print(f"    Block r={r}: weakest 3 copies={(oc.tolist(), rc_frob[r, oc].round(5).tolist())}", flush=True)

    # Test dropping global weakest copy (and each of weakest 3 copies) and minimizing exact e2!
    c44_results = []
    for drop_c in order_c[:3]:
        keep = [c for c in range(C) if c != int(drop_c)]
        w_44 = W[:, :, keep].copy()
        C44 = C - 1

        def e2_fun_grad(x_flat):
            w = x_flat.reshape(R, B, C44)
            Y_ = np.empty((R, C44, K), dtype=np.float64)
            for r in range(R):
                Y_[r] = w[r].T @ C_A[r]
            Y2_ = Y_.reshape(R * C44, K)
            D_sub = Y2_.T @ Y2_ - T_sub
            e2_sq = float(np.sum(D_sub * D_sub)) + T_perp_norm2
            e2 = float(np.sqrt(e2_sq))
            dY2 = (2.0 / e2) * (Y2_ @ D_sub)
            dY = dY2.reshape(R, C44, K)
            gw = np.empty_like(w)
            for r in range(R):
                gw[r] = C_A[r] @ dY[r].T
            return e2, gw.ravel()

        e2_init, _ = e2_fun_grad(w_44.ravel())
        res_44 = minimize(e2_fun_grad, w_44.ravel(), method="L-BFGS-B", jac=True, options=dict(maxiter=250, maxcor=40, ftol=1e-15, gtol=1e-11))
        print(f"  C=44 drop global c={int(drop_c):2d}: init_e2={e2_init:.6f} -> min_e2(250it)={res_44.fun:.6f} (nit={res_44.nit})", flush=True)
        c44_results.append(dict(mode="global_drop", drop_c=int(drop_c), init_e2=e2_init, min_e2=float(res_44.fun), nit=int(res_44.nit)))

    # Also test dropping the single weakest (r, c_r) INDEPENDENTLY per block r (still C=44 in each block)!
    w_indep = np.empty((R, B, C - 1), dtype=np.float64)
    dropped_rc = []
    for r in range(R):
        dc = int(np.argmin(rc_frob[r]))
        dropped_rc.append(dc)
        keep = [c for c in range(C) if c != dc]
        w_indep[r] = W[r, :, keep]

    def e2_fun_grad_indep(x_flat):
        w = x_flat.reshape(R, B, C - 1)
        Y_ = np.empty((R, C - 1, K), dtype=np.float64)
        for r in range(R):
            Y_[r] = w[r].T @ C_A[r]
        Y2_ = Y_.reshape(R * (C - 1), K)
        D_sub = Y2_.T @ Y2_ - T_sub
        e2 = float(np.sqrt(float(np.sum(D_sub * D_sub)) + T_perp_norm2))
        dY = ((2.0 / e2) * (Y2_ @ D_sub)).reshape(R, C - 1, K)
        gw = np.empty_like(w)
        for r in range(R):
            gw[r] = C_A[r] @ dY[r].T
        return e2, gw.ravel()

    e2_ind0, _ = e2_fun_grad_indep(w_indep.ravel())
    res_ind = minimize(e2_fun_grad_indep, w_indep.ravel(), method="L-BFGS-B", jac=True, options=dict(maxiter=400, maxcor=50, ftol=1e-15, gtol=1e-11))
    print(f"  C=44 per-block weakest drop {dropped_rc}: init_e2={e2_ind0:.6f} -> min_e2(400it)={res_ind.fun:.6f}", flush=True)

    (OUT / "xray_summary.json").write_text(json.dumps(dict(
        c2b92683_verify=res_clean,
        loader_stats=loader_stats,
        tot_tof_per_pass=tot_tof,
        c44_results=c44_results,
        c44_indep=dict(dropped_rc=dropped_rc, init_e2=e2_ind0, min_e2=float(res_ind.fun), nit=int(res_ind.nit)),
    ), indent=2, default=str))
    print(f"\nX-RAY COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
