#!/usr/bin/env python3
"""Build Kaggle CPU kernel for Telescoping Gauge-Invariant k=11 Wiring + Discrete Healing + Official Verification."""
import base64, gzip, json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
TOOLS = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools")
KDIR = EXP / "kaggle_tele_k11"
KDIR.mkdir(parents=True, exist_ok=True)

def pack(p: Path) -> str:
    return base64.b64encode(gzip.compress(p.read_bytes(), compresslevel=9)).decode("ascii")

b64_refit = pack(TOOLS / "dfthc_refit" / "dfthc_refit.py")
b64_gauge = pack(TOOLS / "dfthc_refit" / "gauge.py")
b64_h8 = pack(EXP / "h8_standalone.py")

BODY = r'''
import base64, gzip, json, os, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

def main():
    t0 = time.time()
    OUT = Path("/kaggle/working")
    TOOLS_DIR = OUT / "tools"
    TOOLS_DIR.mkdir(parents=True, exist_ok=True)
    (TOOLS_DIR / "dfthc_refit.py").write_bytes(gzip.decompress(base64.b64decode(B64_REFIT)))
    (TOOLS_DIR / "gauge.py").write_bytes(gzip.decompress(base64.b64decode(B64_GAUGE)))
    (TOOLS_DIR / "h8_standalone.py").write_bytes(gzip.decompress(base64.b64decode(B64_H8)))
    sys.path.insert(0, str(TOOLS_DIR))

    VERIF_DIR = Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/verifiers")
    if not VERIF_DIR.exists():
        VERIF_DIR = Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers")
    sys.path.insert(0, str(VERIF_DIR))

    import kickmix
    import dfthc_refit as dr
    import h8_standalone as H8
    from dfthcsos.verify import load_inputs, verify as official_verify

    SUB_ZIP = Path("/kaggle/input/vqcc-33-40-sota-deferred-phase-repair/submission.zip")
    if not SUB_ZIP.exists():
        SUB_ZIP = Path("/kaggle/input/notebooks/b05204047elias/vqcc-33-40-sota-deferred-phase-repair/submission.zip")
    BASE_DIR = OUT / "v91_base"
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(SUB_ZIP) as zf:
        for m in zf.namelist():
            if m.startswith("dfthcsos/") and not m.endswith("/"):
                (BASE_DIR / Path(m).name).write_bytes(zf.read(m))

    inp = load_inputs(BASE_DIR / "submission.npz")
    z_base = dict(np.load(BASE_DIR / "submission.npz", allow_pickle=False))
    W_v91 = z_base["angle_words"].astype(np.int64)
    edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
    w64_v91 = inp.w.astype(np.float64)
    W64_v91 = inp.W.astype(np.float64)
    R, B, C = w64_v91.shape
    NVEC, N = W_v91.shape[0], 76
    SCALE_RAD = np.pi / 64.0
    N2B_ALL = NVEC - N  # 1143 (a = 76..1218)

    pair_rows, pair_cols = np.triu_indices(N)
    M_pair = len(pair_rows)
    pair_scale_64 = np.where(pair_rows == pair_cols, 1.0, np.sqrt(2.0)).astype(np.float64)
    pair_scale_32 = pair_scale_64.astype(np.float32)

    S_mat = inp.S.astype(np.float64)
    tei_s = inp.ref["tei"].astype(np.float64) + 0.5 * (
        np.einsum("pq,rs->pqrs", S_mat, np.eye(N)) + np.einsum("pq,rs->pqrs", np.eye(N), S_mat)
    )
    T_64 = tei_s[pair_rows[:, None], pair_cols[:, None], pair_rows[None, :], pair_cols[None, :]] * (
        pair_scale_64[:, None] * pair_scale_64[None, :]
    )
    h1_base = inp.ref["h1_thc"].astype(np.float64) - 0.5 * inp.ref["electrons"] * S_mat + inp.beta_1 * np.eye(N)
    alpha_rb = np.einsum("rc,rbc->rb", W64_v91, w64_v91)
    s_sc = np.sum(w64_v91 * w64_v91, axis=2)

    a_all2b = np.arange(N, NVEC, dtype=np.int64)
    r_all2b = (a_all2b - N) // B
    b_all2b = (a_all2b - N) % B
    sc_all2b = s_sc[r_all2b, b_all2b]
    al_all2b = alpha_rb[r_all2b, b_all2b]

    def decode_rows_np(words_sub, start_edge=0, v_init=None):
        th = words_sub.astype(np.float64) * SCALE_RAD
        if v_init is None:
            v = np.zeros((th.shape[0], N), dtype=np.float64)
            v[:, 0] = 1.0
        else:
            v = v_init.copy()
        for j in range(start_edge, 75):
            p, c = edges_list[j]
            cs = np.cos(th[:, j]); sn = np.sin(th[:, j])
            vp = v[:, p].copy(); vc = v[:, c].copy()
            v[:, p] = cs * vp - sn * vc
            v[:, c] = sn * vp + cs * vc
        return v

    def decode_prefix(words_sub, end_edge):
        th = words_sub[:, :end_edge].astype(np.float64) * SCALE_RAD
        v = np.zeros((th.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        for j in range(end_edge):
            p, c = edges_list[j]
            cs = np.cos(th[:, j]); sn = np.sin(th[:, j])
            vp = v[:, p].copy(); vc = v[:, c].copy()
            v[:, p] = cs * vp - sn * vc
            v[:, c] = sn * vp + cs * vc
        return v

    def slot_ranks_split(words_np, k):
        addr = np.arange(words_np.shape[0], dtype=np.int64)
        prev = words_np[:, 5*(k-1):5*k] if k > 0 else np.zeros((words_np.shape[0], 5), dtype=np.int64)
        cur = words_np[:, 5*k:5*k+5]
        delta = cur ^ prev
        bits = ((delta[:, :, None] >> np.arange(7)) & 1).astype(np.uint8)
        mb = (bits ^ bits[addr & ~15] ^ bits[addr & 15] ^ bits[0]).reshape(words_np.shape[0], 35)
        def rk(arr):
            piv = {}
            for c in range(35):
                v = int.from_bytes(np.packbits(arr[:, c]).tobytes(), "big")
                while v and v.bit_length() in piv: v ^= piv[v.bit_length()]
                if v: piv[v.bit_length()] = v
            return len(piv)
        return rk(mb), rk(mb[80:])

    def eval_exact_64(words_np, w64=w64_v91, W64=W64_v91):
        u_all = decode_rows_np(words_np)
        u_1b, u_2b = u_all[:N], u_all[N:].reshape(R, B, N)
        P = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = np.einsum("rbm,rbc->rcm", P, w64)
        Xf = X_rc.reshape(R * C, M_pair)
        S_res = Xf.T @ Xf - T_64
        e2 = float(np.sqrt(np.sum(S_res * S_res)))
        wx_pair = np.einsum("rc,rcm->m", W64, X_rc) / pair_scale_64
        wx_mat = np.zeros((N, N), dtype=np.float64)
        wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evals, evecs = np.linalg.eigh(h1_p)
        ri, ci = linear_sum_assignment(-np.abs(u_1b @ evecs))
        matched = np.empty(N, dtype=np.float64); matched[ri] = evals[ci]
        h1_res = (u_1b.T * matched[None, :]) @ u_1b - h1_p
        e1 = float(np.linalg.norm(h1_res))
        return dict(e1_mha=1e3 * e1, e2_mha=1e3 * e2, u_all=u_all, P=P, S_res=S_res, X_rc=X_rc,
                    h1_p=h1_p, h1_res=h1_res, matched=matched)

    def apply_tele_mask(W_in, a_slice, s, mask_val):
        """Apply telescoping bit5^bit6-preserving XOR mask_val to slots k=11, 12, 13, 14 on word s!"""
        for k_t in (11, 12, 13, 14):
            W_in[a_slice, 5 * k_t + s] ^= mask_val

    def verify_tele_invariance(W_cand):
        """Assert k=0..10 untouched, bit5^bit6 untouched on k=11..14, and delta_12,13,14 bit-identical to V91!"""
        assert (W_cand[:, :55] == W_v91[:, :55]).all(), "slots 0..10 changed!"
        for k_t in (11, 12, 13, 14):
            b56_new = ((W_cand[:, 5*k_t:5*k_t+5] >> 5) ^ (W_cand[:, 5*k_t:5*k_t+5] >> 6)) & 1
            b56_old = ((W_v91[:, 5*k_t:5*k_t+5] >> 5) ^ (W_v91[:, 5*k_t:5*k_t+5] >> 6)) & 1
            assert (b56_new == b56_old).all(), f"bit5^bit6 broken on k={k_t}!"
        for k_t in (12, 13, 14):
            d_new = W_cand[:, 5*k_t:5*k_t+5] ^ W_cand[:, 5*(k_t-1):5*k_t]
            d_old = W_v91[:, 5*k_t:5*k_t+5] ^ W_v91[:, 5*(k_t-1):5*k_t]
            assert (d_new == d_old).all(), f"delta_{k_t} changed!"

    print("=== WAVE 3: TELESCOPING GAUGE-INVARIANT k=11 WIRING (240 T -> ~207-220 T, 14/15 LOADERS UNTOUCHED!) ===", flush=True)
    st0 = eval_exact_64(W_v91)
    assert abs(st0["e1_mha"] - 20.0) < 0.01 and abs(st0["e2_mha"] - 20.0) < 0.01
    print(f"V91 baseline: e1={st0['e1_mha']:.6f}, e2={st0['e2_mha']:.6f}, k11 split={slot_ranks_split(W_v91, 11)}", flush=True)

    # Precompute exact telescoping cost tables for ALL NVEC rows (a=0..75 1-body AND a=76..1218 2-body!)
    # Masks M in 0..15 cover ALL (b0, b1) in {0,1}^2 with 4 step-direction choices (0, 4, 8, 12) -> captures +1/-1, +2/-2, +3/-3, +4/-4!
    v_pre_11 = decode_prefix(W_v91, 55)  # exact state right before k=11!
    P_all2b = st0["P"].astype(np.float32)[r_all2b, b_all2b]
    Sr_32 = st0["S_res"].astype(np.float32)
    Y_all2b = np.einsum("rbc,rcm->rbm", w64_v91, st0["X_rc"]).astype(np.float32)[r_all2b, b_all2b]
    Sy_all2b = Y_all2b @ Sr_32
    yn2_all2b = np.sum(Y_all2b.astype(np.float64) ** 2, axis=1)

    u1b_0 = st0["u_all"][:N]
    matched_0 = st0["matched"]
    h1_res_0 = st0["h1_res"]
    e1_sq_0 = float(np.sum(h1_res_0 * h1_res_0))

    # Cost tables over ALL NVEC rows x 5 words x 16 masks M in 0..15!
    # For a < 76 (1-body): dE1_sq_1b[a, s, M] = exact delta(||U1b^T diag(matched) U1b - h1_p||_F^2) when u_1b[a] moves!
    # For a >= 76 (2-body): dL2_tbl[a, s, M] = exact delta(e2^2), dL1q_tbl[a, s, M] = alpha^2 * ||D||_F^2!
    dL2_tbl = np.zeros((NVEC, 5, 16), dtype=np.float64)
    dL1_tbl = np.zeros((NVEC, 5, 16), dtype=np.float64)

    t_pre = time.time()
    for s in range(5):
        for M_val in range(1, 16):
            W_sub = W_v91.copy()
            for k_t in (11, 12, 13, 14):
                W_sub[:, 5 * k_t + s] ^= M_val
            u_new = decode_rows_np(W_sub, start_edge=55, v_init=v_pre_11)
            # 1-body exact rank-2 Frobenius update for a = 0..75:
            # H1_new = H1_old + lam_a * (u_n u_n^T - u_o u_o^T)
            # ||R + lam*(u_n u_n^T - u_o u_o^T)||_F^2 - ||R||_F^2
            # = 2*lam*(u_n^T R u_n - u_o^T R u_o) + lam^2*(2 - 2*(u_n^T u_o)^2)
            un1 = u_new[:N]
            uo1 = u1b_0
            Run = un1 @ h1_res_0
            Ruo = uo1 @ h1_res_0
            uRu_diff = np.sum(un1 * Run, axis=1) - np.sum(uo1 * Ruo, axis=1)
            dot_no = np.sum(un1 * uo1, axis=1)
            dE1_sq = 2.0 * matched_0 * uRu_diff + (matched_0 * matched_0) * (2.0 - 2.0 * dot_no * dot_no)
            dL1_tbl[:N, s, M_val] = np.maximum(dE1_sq, 0.0)
            # 2-body exact quartic dL_2b + alpha^2 * ||D||^2 for a = 76..1218:
            un2 = u_new[N:]
            D = (un2[:, pair_rows] * un2[:, pair_cols]).astype(np.float32) * pair_scale_32[None, :] - P_all2b
            Sd = D @ Sr_32
            dSd = np.sum(Sd * D, axis=1, dtype=np.float64)
            d_n2 = np.sum(D * D, axis=1, dtype=np.float64)
            yd = np.sum(D * Y_all2b, axis=1, dtype=np.float64)
            Syd = np.sum(D * Sy_all2b, axis=1, dtype=np.float64)
            dL2 = 4.0*Syd + 2.0*sc_all2b*dSd + 2.0*yn2_all2b*d_n2 + 2.0*yd*yd + 4.0*sc_all2b*yd*d_n2 + sc_all2b*sc_all2b*d_n2*d_n2
            dL2_tbl[N:, s, M_val] = np.maximum(dL2, 0.0)
            dL1_tbl[N:, s, M_val] = (al_all2b * al_all2b) * d_n2

    print(f"Precomputed exact telescoping k=11..14 cost tables (1219 x 5 x 15) in {time.time()-t_pre:.2f}s!", flush=True)

    delta11 = W_v91[:, 55:60] ^ W_v91[:, 50:55]
    b0_11 = (delta11 & 1).astype(np.int64)        # (NVEC, 5)
    b1_11 = ((delta11 >> 1) & 1).astype(np.int64) # (NVEC, 5)

    def build_tele_k11_b0_and_b1(n_b1_parities, freeze_1b=False, beta1=0.05):
        """
        Impose ALL 5 bit0 parities (rk: 30 -> 25) AND n_b1_parities in {0, 1, 2} bit1 parities (25 -> 25-n_b1)
        on k=11 via telescoping shift M in 0..15 across k=11..14!
        """
        C_tot = dL2_tbl + beta1 * dL1_tbl  # (NVEC, 5, 16)
        # For each (a, s) and required (tb0, tb1) in {0,1}^2, pick best M in {tb0 + 2*tb1 + 4*q : q in 0..3}!
        best_c = np.zeros((NVEC, 5, 2, 2), dtype=np.float64)
        best_M = np.zeros((NVEC, 5, 2, 2), dtype=np.int64)
        for tb0 in (0, 1):
            for tb1 in (0, 1):
                ms = [tb0 + 2*tb1 + 4*q for q in range(4)]
                sub = C_tot[:, :, ms]
                idx = np.argmin(sub, axis=2)
                best_c[:, :, tb0, tb1] = np.take_along_axis(sub, idx[:, :, None], axis=2)[:, :, 0]
                best_M[:, :, tb0, tb1] = np.array(ms, dtype=np.int64)[idx]

        start_b = 5 if freeze_1b else 1
        g0_b0 = b0_11[:16, :]  # (16, 5)

        if n_b1_parities == 0:
            # Each word s is completely independent; tb1 is FREE (pick min over tb1 in {0,1})!
            c_b0 = best_c.min(axis=3)      # (NVEC, 5, 2)
            t1_opt = best_c.argmin(axis=3) # (NVEC, 5, 2)
            W_n = W_v91.copy()
            for s in range(5):
                for b in range(start_b, 77):
                    a0 = 16*b; a1 = min(NVEC, a0+16); ln = a1 - a0
                    syn = b0_11[a0:a1, s] ^ g0_b0[:ln, s]
                    c0 = float(c_b0[np.arange(a0, a1), s, syn].sum())
                    c1 = float(c_b0[np.arange(a0, a1), s, syn ^ 1].sum())
                    fb = 1 if c1 < c0 else 0
                    for il in range(ln):
                        a = a0 + il
                        tb0 = int(syn[il] ^ fb)
                        tb1 = int(t1_opt[a, s, tb0])
                        mv = int(best_M[a, s, tb0, tb1])
                        if mv: apply_tele_mask(W_n, a, s, mv)
            return W_n

        # For n_b1_parities == 1 (mask=11111) or 2 (m1={L0,L1,M}, m2={M,R0,R1}):
        # First optimize bit0 bank offsets f0[b, s] jointly with bit1 bank offsets f1[b]!
        # For each bank b, we have 5 bit0 offsets (32 combos) x 2^(n_b1) bit1 offsets (2 or 4) -> ONLY 64 or 128 combos per bank!
        # Even cleaner: for a fixed tb0_vec (5 bits) on row a, the min-cost bit1 assignment with parity target p1 is exact DP over s=0..4!
        if n_b1_parities == 1:
            y1 = b1_11[:, 0] ^ b1_11[:, 1] ^ b1_11[:, 2] ^ b1_11[:, 3] ^ b1_11[:, 4]
            g0_b1 = y1[:16]
            # First pick f0[b, s] using c_b0 (exact for bit0), then jointly refine (f0[b, :], f1[b]) over all 64 combos!
            W_n = W_v91.copy()
            # Vectorize DP over 5 words for all (a, tb0_5bit, p1_target in {0,1}):
            # Only 32 x 2 = 64 states per row a!
            row_cost = np.zeros((NVEC, 32, 2), dtype=np.float64)
            row_tb1  = np.zeros((NVEC, 32, 2, 5), dtype=np.int8)
            for tb0_mask in range(32):
                # DP over s=0..4 for parity par in {0,1}
                dp_c = np.full((NVEC, 2), 1e30, dtype=np.float64)
                dp_c[:, 0] = 0.0
                dp_ch = np.zeros((NVEC, 5, 2), dtype=np.int8)
                for s in range(5):
                    tb0_s = (tb0_mask >> s) & 1
                    c_s0 = best_c[:, s, tb0_s, 0]
                    c_s1 = best_c[:, s, tb0_s, 1]
                    nc0_a = dp_c[:, 0] + c_s0; nc0_b = dp_c[:, 1] + c_s1
                    nc1_a = dp_c[:, 1] + c_s0; nc1_b = dp_c[:, 0] + c_s1
                    ch0 = (nc0_b < nc0_a).astype(np.int8)
                    ch1 = (nc1_b < nc1_a).astype(np.int8)
                    dp_ch[:, s, 0] = ch0; dp_ch[:, s, 1] = ch1
                    dp_c[:, 0] = np.minimum(nc0_a, nc0_b)
                    dp_c[:, 1] = np.minimum(nc1_a, nc1_b)
                row_cost[:, tb0_mask, :] = dp_c
                # Backtrack tb1 choices for both parities 0 and 1!
                for p_end in (0, 1):
                    cur_p = np.full(NVEC, p_end, dtype=np.int8)
                    for s in range(4, -1, -1):
                        ch = np.where(cur_p == 0, dp_ch[:, s, 0], dp_ch[:, s, 1])
                        row_tb1[:, tb0_mask, p_end, s] = ch
                        cur_p ^= ch
            syn0_all = np.zeros(NVEC, dtype=np.int64)
            for s in range(5):
                syn0_all |= ((b0_11[:, s] ^ g0_b0[np.arange(NVEC) & 15, s]) << s)
            syn1_all = y1 ^ g0_b1[np.arange(NVEC) & 15]
            for b in range(start_b, 77):
                a0 = 16*b; a1 = min(NVEC, a0+16); ln = a1 - a0
                ai = np.arange(a0, a1)[:, None]
                s0 = syn0_all[a0:a1][:, None] ^ np.arange(32)[None, :]  # (ln, 32)
                s1_0 = syn1_all[a0:a1][:, None]
                s1_1 = s1_0 ^ 1
                sums0 = row_cost[ai, s0, s1_0].sum(axis=0)  # (32,)
                sums1 = row_cost[ai, s0, s1_1].sum(axis=0)  # (32,)
                if sums0.min() <= sums1.min():
                    f0_o, f1_o = int(np.argmin(sums0)), 0
                else:
                    f0_o, f1_o = int(np.argmin(sums1)), 1
                for il in range(ln):
                    a = a0 + il
                    tb0_m = int(syn0_all[a] ^ f0_o)
                    p1_t = int(syn1_all[a] ^ f1_o)
                    for s in range(5):
                        tb0_s = (tb0_m >> s) & 1
                        tb1_s = int(row_tb1[a, tb0_m, p1_t, s])
                        mv = int(best_M[a, s, tb0_s, tb1_s])
                        if mv: apply_tele_mask(W_n, a, s, mv)
            return W_n

        # n_b1_parities == 2: exact DP over ALL 5 words for m1={0,1,2} (00111) and m2={2,3,4} (11100) (or best of 5 middle words M_w!)
        best_W2, best_sc2 = None, 1e30
        for M_w in range(5):
            rem = [x for x in range(5) if x != M_w]
            L0, L1, R0, R1 = rem[0], rem[1], rem[2], rem[3]
            y1 = b1_11[:, L0] ^ b1_11[:, L1] ^ b1_11[:, M_w]
            y2 = b1_11[:, M_w] ^ b1_11[:, R0] ^ b1_11[:, R1]
            g0_y1, g0_y2 = y1[:16], y2[:16]
            syn0_all = np.zeros(NVEC, dtype=np.int64)
            for s in range(5):
                syn0_all |= ((b0_11[:, s] ^ g0_b0[np.arange(NVEC) & 15, s]) << s)
            sy1_all = y1 ^ g0_y1[np.arange(NVEC) & 15]
            sy2_all = y2 ^ g0_y2[np.arange(NVEC) & 15]

            # Exact cost for (a, tb0_mask in 0..31, p1 in 0..1, p2 in 0..1):
            # Enumerate all 32 tb1_mask in 0..31? 32 x 32 = 1024 -> better: factor across L={L0,L1}, M={M_w}, R={R0,R1}!
            # For fixed tb0_mask (32) and cM in {0,1}: L needs parity p1^cM (2 combos on L0,L1), R needs parity p2^cM (2 combos on R0,R1)!
            row_cost = np.full((NVEC, 32, 4), 1e30, dtype=np.float64)
            row_tb1m = np.zeros((NVEC, 32, 4), dtype=np.int8)
            for tb0_m in range(32):
                bL0 = (tb0_m >> L0) & 1; bL1 = (tb0_m >> L1) & 1
                bM  = (tb0_m >> M_w) & 1
                bR0 = (tb0_m >> R0) & 1; bR1 = (tb0_m >> R1) & 1
                # Best (cost, bitmask_L) for L parity in {0,1}
                cL_p = [None, None]; mL_p = [None, None]
                c_00 = best_c[:, L0, bL0, 0] + best_c[:, L1, bL1, 0]
                c_11 = best_c[:, L0, bL0, 1] + best_c[:, L1, bL1, 1]
                cL_p[0] = np.minimum(c_00, c_11); mL_p[0] = np.where(c_00 <= c_11, 0, (1<<L0)|(1<<L1))
                c_01 = best_c[:, L0, bL0, 0] + best_c[:, L1, bL1, 1]
                c_10 = best_c[:, L0, bL0, 1] + best_c[:, L1, bL1, 0]
                cL_p[1] = np.minimum(c_01, c_10); mL_p[1] = np.where(c_01 <= c_10, 1<<L1, 1<<L0)
                cR_p = [None, None]; mR_p = [None, None]
                r_00 = best_c[:, R0, bR0, 0] + best_c[:, R1, bR1, 0]
                r_11 = best_c[:, R0, bR0, 1] + best_c[:, R1, bR1, 1]
                cR_p[0] = np.minimum(r_00, r_11); mR_p[0] = np.where(r_00 <= r_11, 0, (1<<R0)|(1<<R1))
                r_01 = best_c[:, R0, bR0, 0] + best_c[:, R1, bR1, 1]
                r_10 = best_c[:, R0, bR0, 1] + best_c[:, R1, bR1, 0]
                cR_p[1] = np.minimum(r_01, r_10); mR_p[1] = np.where(r_01 <= r_10, 1<<R1, 1<<R0)
                for p1 in (0, 1):
                    for p2 in (0, 1):
                        pi = (p1 << 1) | p2
                        v0 = best_c[:, M_w, bM, 0] + cL_p[p1] + cR_p[p2]
                        v1 = best_c[:, M_w, bM, 1] + cL_p[p1 ^ 1] + cR_p[p2 ^ 1]
                        use1 = v1 < v0
                        row_cost[:, tb0_m, pi] = np.where(use1, v1, v0)
                        row_tb1m[:, tb0_m, pi] = np.where(use1, (1<<M_w) | mL_p[p1^1] | mR_p[p2^1], mL_p[p1] | mR_p[p2])

            W_n = W_v91.copy()
            sy12_all = (sy1_all << 1) | sy2_all
            tot_est = 0.0
            for b in range(start_b, 77):
                a0 = 16*b; a1 = min(NVEC, a0+16); ln = a1 - a0
                ai = np.arange(a0, a1)[:, None]
                s0 = syn0_all[a0:a1][:, None] ^ np.arange(32)[None, :]
                best_v = 1e30; best_f = (0, 0)
                for f12 in range(4):
                    s12 = (sy12_all[a0:a1] ^ f12)[:, None]
                    sums = row_cost[ai, s0, s12].sum(axis=0)
                    f0_c = int(np.argmin(sums))
                    if float(sums[f0_c]) < best_v:
                        best_v = float(sums[f0_c]); best_f = (f0_c, f12)
                tot_est += best_v
                f0_o, f12_o = best_f
                for il in range(ln):
                    a = a0 + il
                    tb0_m = int(syn0_all[a] ^ f0_o)
                    p12 = int(sy12_all[a] ^ f12_o)
                    tb1_m = int(row_tb1m[a, tb0_m, p12])
                    for s in range(5):
                        mv = int(best_M[a, s, (tb0_m >> s) & 1, (tb1_m >> s) & 1])
                        if mv: apply_tele_mask(W_n, a, s, mv)
            if tot_est < best_sc2:
                best_sc2, best_W2 = tot_est, W_n
        return best_W2

    def tele_discrete_heal(W_in, rounds=6, freeze_1b=False, beta1=0.10):
        """
        Parity-preserving telescoping discrete coordinate descent on k=11..14!
        ONLY uses M in {4, 8, 12, 16, 20, 24, 28} -> ZERO change to bit0, bit1, bit5^bit6!
        100% preserves k=11 rank AND keeps ALL 14 other loaders (k=0..10, 12..14) byte-identical V91!
        """
        W_cur = W_in.copy()
        HEAL_MASKS = [4, 8, 12, 16, 20, 24, 28]
        for rd in range(rounds):
            st = eval_exact_64(W_cur)
            v_pre = decode_prefix(W_cur, 55)
            # 1) Heal 1-body (a=0..75) directly on exact e1 (unless freeze_1b)!
            n_acc_1b = 0
            if not freeze_1b:
                h1_res = st["h1_res"].copy()
                u1 = st["u_all"][:N].copy()
                m_ev = st["matched"]
                for a in range(N):
                    best_d, best_sm = -1e-11, None
                    uo = u1[a]
                    Ruo = float(uo @ (h1_res @ uo))
                    for s in range(5):
                        for mv in HEAL_MASKS:
                            row_w = W_cur[a:a+1].copy()
                            for k_t in (11, 12, 13, 14): row_w[0, 5*k_t + s] ^= mv
                            un = decode_rows_np(row_w, start_edge=55, v_init=v_pre[a:a+1])[0]
                            Run = float(un @ (h1_res @ un))
                            dot = float(un @ uo)
                            dE1 = 2.0 * m_ev[a] * (Run - Ruo) + (m_ev[a]**2) * (2.0 - 2.0 * dot * dot)
                            if dE1 < best_d:
                                best_d, best_sm = dE1, (s, mv, un)
                    if best_sm is not None:
                        s, mv, un = best_sm
                        apply_tele_mask(W_cur, a, s, mv)
                        h1_res += m_ev[a] * (np.outer(un, un) - np.outer(uo, uo))
                        u1[a] = un
                        n_acc_1b += 1

            # 2) Heal 2-body (a=76..1218, or 80..1218 if freeze_1b) via batched exact dL2 + beta1*dL1!
            a_start = 80 if freeze_1b else N
            P_2b = st["P"].astype(np.float32)[r_all2b, b_all2b]
            Sr_32 = st["S_res"].astype(np.float32)
            Y_2b = np.einsum("rbc,rcm->rbm", w64_v91, st["X_rc"]).astype(np.float32)[r_all2b, b_all2b]
            Sy_2b = Y_2b @ Sr_32
            yn2_2b = np.sum(Y_2b.astype(np.float64) ** 2, axis=1)
            # Project h1_res off-diagonal for signed first-order 1-body healing!
            u1_cur = st["u_all"][:N]
            H1_in = u1_cur @ st["h1_res"] @ u1_cur.T
            np.fill_diagonal(H1_in, 0.0)
            G1_mat = u1_cur.T @ H1_in @ u1_cur
            G1_vec_32 = (G1_mat[pair_rows, pair_cols] * pair_scale_64).astype(np.float32)

            best_sc = np.zeros(N2B_ALL, dtype=np.float64)
            best_s  = np.full(N2B_ALL, -1, dtype=np.int64)
            best_mv = np.zeros(N2B_ALL, dtype=np.int64)
            for s in range(5):
                for mv in HEAL_MASKS:
                    W_sub = W_cur[N:].copy()
                    for k_t in (11, 12, 13, 14): W_sub[:, 5*k_t + s] ^= mv
                    un2 = decode_rows_np(W_sub, start_edge=55, v_init=v_pre[N:])
                    D = (un2[:, pair_rows] * un2[:, pair_cols]).astype(np.float32) * pair_scale_32[None, :] - P_2b
                    Sd = D @ Sr_32
                    dSd = np.sum(Sd * D, axis=1, dtype=np.float64)
                    d_n2 = np.sum(D * D, axis=1, dtype=np.float64)
                    yd = np.sum(D * Y_2b, axis=1, dtype=np.float64)
                    Syd = np.sum(D * Sy_2b, axis=1, dtype=np.float64)
                    dL2 = 4.0*Syd + 2.0*sc_all2b*dSd + 2.0*yn2_2b*d_n2 + 2.0*yd*yd + 4.0*sc_all2b*yd*d_n2 + sc_all2b*sc_all2b*d_n2*d_n2
                    dG1 = (D @ G1_vec_32).astype(np.float64)
                    dL1 = 2.0 * al_all2b * dG1 + (al_all2b * al_all2b) * d_n2
                    sc_tot = dL2 + beta1 * dL1
                    imp = sc_tot < best_sc
                    best_sc[imp] = sc_tot[imp]; best_s[imp] = s; best_mv[imp] = mv

            # Accept top-K most improving rows per batch (damped so simultaneous edits don't overshoot!)
            if freeze_1b:
                best_sc[:4] = 0.0  # keep a=76..79 frozen!
            cand_idx = np.where(best_sc < -1e-9)[0]
            if len(cand_idx) == 0 and n_acc_1b == 0:
                break
            order = cand_idx[np.argsort(best_sc[cand_idx])]
            # Line-search batch fraction (top 100%, 50%, 25%, 10% of improving moves) for guaranteed monotone improvement!
            cur_obj = st["e2_mha"]**2 + beta1 * (st["e1_mha"]**2)
            accepted = 0
            for frac in (0.35, 0.15, 0.05, 1.0):
                k_take = max(1, int(len(order) * frac)) if len(order) > 0 else 0
                if k_take == 0: continue
                W_try = W_cur.copy()
                for idx_i in order[:k_take]:
                    apply_tele_mask(W_try, N + int(idx_i), int(best_s[idx_i]), int(best_mv[idx_i]))
                m_try = eval_exact_64(W_try)
                obj_try = m_try["e2_mha"]**2 + beta1 * (m_try["e1_mha"]**2)
                if obj_try < cur_obj:
                    W_cur = W_try; accepted = k_take
                    print(f"    heal rd {rd+1}: 1b={n_acc_1b} 2b={accepted}/{len(order)} -> e1={m_try['e1_mha']:.5f}, e2={m_try['e2_mha']:.5f}", flush=True)
                    break
            if accepted == 0 and n_acc_1b == 0:
                break
        return W_cur

    # Build 4 clean candidates!
    SPECS = [
        ("tele_k11_full_rk24",  1, False, 0.05),
        ("tele_k11_full_rk23",  2, False, 0.05),
        ("tele_k11_full_rk25",  0, False, 0.05),
        ("tele_k11_froz1b_m24", 1, True,  0.05),
        ("tele_k11_froz1b_m23", 2, True,  0.05),
    ]

    best_verified = None
    tried = []

    for cname, nb1, frz1b, b1w in SPECS:
        print(f"\n================ {cname} ================", flush=True)
        W_cand = build_tele_k11_b0_and_b1(nb1, freeze_1b=frz1b, beta1=b1w)
        verify_tele_invariance(W_cand)
        rk_t, rk_c = slot_ranks_split(W_cand, 11)
        m_pre = eval_exact_64(W_cand)
        print(f"  initial: k11 split=({rk_t},{rk_c}) | pre e1={m_pre['e1_mha']:.5f} mHa, e2={m_pre['e2_mha']:.5f} mHa ({time.time()-t0:.1f}s)", flush=True)

        # Heal via parity-preserving telescoping discrete coordinate descent!
        W_cand = tele_discrete_heal(W_cand, rounds=6, freeze_1b=frz1b, beta1=0.15)
        verify_tele_invariance(W_cand)
        rk_t2, rk_c2 = slot_ranks_split(W_cand, 11)
        m_healed = eval_exact_64(W_cand)
        print(f"  healed:  k11 split=({rk_t2},{rk_c2}) | pre e1={m_healed['e1_mha']:.5f} mHa, e2={m_healed['e2_mha']:.5f} mHa ({time.time()-t0:.1f}s)", flush=True)

        if m_healed["e2_mha"] > 28.0:
            print(f"  Skip {cname}: healed e2={m_healed['e2_mha']:.4f} > 28.0", flush=True)
            tried.append(dict(name=cname, pre_e1=m_healed["e1_mha"], pre_e2=m_healed["e2_mha"], status="too_high"))
            continue

        # Run official dfthc_refit with procs=1 (SAFE on Python 3.13!)
        cand_dir = OUT / f"work_{cname}"
        cand_dir.mkdir(parents=True, exist_ok=True)
        z_new = dict(z_base)
        z_new["angle_words"] = W_cand.astype(z_base["angle_words"].dtype)
        tmp_npz = cand_dir / "submission_pre.npz"
        dr.write_npz(tmp_npz, z_new)

        P = dr.femoco_problem(tmp_npz, W_cand.astype(np.int64), 7, VERIF_DIR)
        res = dr.alternate(
            P, P.y0(), arm="B", rounds=8, max_evals=800,
            e1t=19.9990, e2t=19.9990, gap_margin=1e-6, seed=0,
            log=lambda **kw: print("   refit:", json.dumps({k: v for k, v in kw.items() if k in ("event","round","lambda_eff","error_1","error_2","E_gap")}, default=str), flush=True) if kw.get("event") in ("round","done") else None,
            min_gain=1e-6, patience=2, kick_rounds=1, procs=1
        )
        if res["result"] is None:
            print(f"  {cname}: refit failed.", flush=True)
            tried.append(dict(name=cname, pre_e1=m_healed["e1_mha"], pre_e2=m_healed["e2_mha"], status="refit_fail"))
            continue
        y = res["result"]["y"]
        after = P.official(y)
        if not P.passes(after):
            print(f"  {cname}: refit failed official gates.", flush=True)
            tried.append(dict(name=cname, status="gate_fail", after=after))
            continue
        lam_eff = float(after["lambda_eff"])
        print(f"  {cname} REFIT PASS! lam_eff={lam_eff:.8f} (d_lam={lam_eff - 46.9105999:+.6f}) e1={after['error_1']*1e3:.5f} e2={after['error_2']*1e3:.5f}", flush=True)

        # Compile ONLY angle_k_11.kmb with upgraded H8! (ALL 14 other loaders stay 100% BYTE-IDENTICAL V91!)
        best_kmx = None; best_t = 999
        for si, (sc, mc_cfg, tl) in enumerate([
            ([7, 14], [4, 5], 100.0),
            ([6, 9],  [4, 5], 100.0),
            ([3, 11], [5, 4], 100.0),
        ]):
            try:
                ir, kmx_txt, st_h8 = H8.compile_slot(W_cand, 11, special_cols=sc, max_classes=mc_cfg, time_limit=tl, seed=si*19+11, verbose=True)
                if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                    best_t = st_h8["toffolis"]; best_kmx = kmx_txt
            except Exception as e:
                print(f"    k=11 H8 seed {si}: {e}", flush=True)
        if best_kmx is None:
            tried.append(dict(name=cname, lam_eff=lam_eff, status="h8_fail"))
            continue

        dt_pass = best_t - 240
        proj_cost = lam_eff * 405 * (13108 + 2 * dt_pass)
        print(f"  {cname}: k11 = {best_t} T (vs V91 240 T = {dt_pass:+d} T/pass, dT={2*dt_pass:+d}) -> proj_cost = {proj_cost:,.2f} (vs V91 {proj_cost - 249036178.11:+,.2f})", flush=True)

        sub_dir = OUT / f"dfthcsos_{cname}"
        if sub_dir.exists(): shutil.rmtree(sub_dir)
        shutil.copytree(BASE_DIR, sub_dir)
        w_opt, wB_opt = P.split(y)
        z_out = dict(z_new)
        z_out["W"] = np.ascontiguousarray(w_opt, dtype=np.float64)
        z_out["H2_I"] = np.ascontiguousarray(wB_opt, dtype=np.float64)
        if "offset_W" in z_out:
            z_out["offset_W"] = np.ascontiguousarray(wB_opt - w_opt.sum(1), dtype=np.float64)
        dr.write_npz(sub_dir / "submission.npz", z_out)
        kp = cand_dir / "angle_k_11.kmx"
        kp.write_text(best_kmx)
        kickmix.Circuit.from_file(str(kp)).to_file(str(sub_dir / "angle_k_11.kmb"))

        print(f"  Running UNMODIFIED OFFICIAL dfthcsos/verify.py on {sub_dir} ...", flush=True)
        try:
            vres = official_verify(sub_dir)
        except Exception as e:
            print(f"  *** OFFICIAL VERIFY {cname} FAILED: {e} ***", flush=True)
            tried.append(dict(name=cname, k11_tof=best_t, lam_eff=lam_eff, status="verify_fail", error=str(e)))
            continue
        print(f"  *** OFFICIAL VERIFY {cname}: status={vres['status']} score={vres['score']:,.2f} "
              f"(delta={vres['score'] - 249036178.11:+,.2f}) T={vres['toffoli_count']} Q={vres['num_qubits']} lam_eff={vres['lambda_eff']:.8f} ***", flush=True)
        print("  METRICS:", json.dumps(vres["metrics"]), flush=True)
        tried.append(dict(name=cname, k11_tof=best_t, status=vres["status"], score=vres["score"],
                          toffoli_count=vres["toffoli_count"], num_qubits=vres["num_qubits"], lambda_eff=vres["lambda_eff"],
                          metrics=vres["metrics"], resources=vres["resources"]))
        if vres["status"] == "PASS" and (best_verified is None or vres["score"] < best_verified["score"]):
            best_verified = dict(name=cname, k11_tof=best_t, **vres)
            bdir = OUT / "best_verified_dfthcsos"
            if bdir.exists(): shutil.rmtree(bdir)
            shutil.copytree(sub_dir, bdir)
        (OUT / "tele_k11_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))

    (OUT / "tele_k11_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
    print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified score: {best_verified['score'] if best_verified else None}", flush=True)

if __name__ == "__main__":
    main()
'''

script_path = KDIR / "run_tele_k11.py"
script_path.write_text(f"#!/usr/bin/env python3\nB64_REFIT = {b64_refit!r}\nB64_GAUGE = {b64_gauge!r}\nB64_H8 = {b64_h8!r}\n" + BODY)
meta = {
    "id": "jiyujia/qcc-chem-tele-k11-20261201",
    "title": "qcc-chem-tele-k11-20261201",
    "code_file": "run_tele_k11.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["b05204047elias/vqcc-33-40-sota-deferred-phase-repair"],
    "model_sources": [],
}
(KDIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("Built:", script_path, script_path.stat().st_size, "bytes")
