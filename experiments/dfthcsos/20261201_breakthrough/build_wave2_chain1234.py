#!/usr/bin/env python3
"""Build Kaggle CPU kernel for Wave 2: Top-Down 1-Body-Frozen Zero-Carry Multi-Slot Compression on Chain k=12, 13, 14."""
import base64, gzip, json
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
TOOLS = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools")
KDIR = EXP / "kaggle_wave2_chain1234"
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
N2B = NVEC - 80

pair_rows, pair_cols = np.triu_indices(N)
M = len(pair_rows)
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

a_2b = np.arange(80, NVEC, dtype=np.int64)
r_2b = (a_2b - N) // B
b_2b = (a_2b - N) % B
sc_2b = s_sc[r_2b, b_2b]
al_2b = alpha_rb[r_2b, b_2b]

XOR4 = np.array([((c & 1) << 2) | (((c >> 1) & 1) << 3) | (((c >> 2) & 1) << 4) | (96 if (c >> 3) & 1 else 0)
                 for c in range(16)], dtype=np.int64)

PARTITIONS_212 = []
for M_w in range(5):
    rem = [x for x in range(5) if x != M_w]
    for pi in [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2)]:
        PARTITIONS_212.append(((rem[pi[0]], rem[pi[1]]), M_w, (rem[pi[2]], rem[pi[3]])))


def decode_rows_np(words_sub, start_edge=0, v_init=None):
    th = words_sub.astype(np.float64) * SCALE_RAD
    if v_init is None:
        v = np.zeros((th.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
    else:
        v = v_init.copy()
    for j in range(start_edge, 75):
        p, c = edges_list[j]
        th_j = th[:, j]
        cs = np.cos(th_j); sn = np.sin(th_j)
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
    Xf = X_rc.reshape(R * C, M)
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
    return dict(e1_mha=1e3 * e1, e2_mha=1e3 * e2, u_all=u_all, P=P, S_res=S_res, X_rc=X_rc, h1_res=h1_res)


def precompute_slot_4plane_tables(W_in, slot_k):
    """Exact dL_2b and dL_1b_quad tables for ALL 5 x 15 zero-carry XOR4 edits on ANY slot k (exact downstream Givens!)."""
    st = eval_exact_64(W_in)
    P_2b = st["P"].astype(np.float32)[r_2b, b_2b]
    Sr_32 = st["S_res"].astype(np.float32)
    Y_2b = np.einsum("rbc,rcm->rbm", w64_v91, st["X_rc"]).astype(np.float32)[r_2b, b_2b]
    Sy_2b = Y_2b @ Sr_32
    yn2_2b = np.sum(Y_2b.astype(np.float64) ** 2, axis=1)

    v_pre = decode_prefix(W_in[80:], 5 * slot_k)
    dL2_tbl = np.zeros((N2B, 5, 16), dtype=np.float64)
    dL1_tbl = np.zeros((N2B, 5, 16), dtype=np.float64)
    for s in range(5):
        W_sub = W_in[80:].copy()
        w_old = W_sub[:, 5 * slot_k + s].copy()
        for c_val in range(1, 16):
            W_sub[:, 5 * slot_k + s] = w_old ^ XOR4[c_val]
            u_new = decode_rows_np(W_sub, start_edge=5 * slot_k, v_init=v_pre)
            D = (u_new[:, pair_rows] * u_new[:, pair_cols]).astype(np.float32) * pair_scale_32[None, :] - P_2b
            Sd = D @ Sr_32
            dSd = np.sum(Sd * D, axis=1, dtype=np.float64)
            d_n2 = np.sum(D * D, axis=1, dtype=np.float64)
            yd = np.sum(D * Y_2b, axis=1, dtype=np.float64)
            Syd = np.sum(D * Sy_2b, axis=1, dtype=np.float64)
            dL2 = 4.0*Syd + 2.0*sc_2b*dSd + 2.0*yn2_2b*d_n2 + 2.0*yd*yd + 4.0*sc_2b*yd*d_n2 + sc_2b*sc_2b*d_n2*d_n2
            dL2_tbl[:, s, c_val] = np.maximum(dL2, 0.0)
            dL1_tbl[:, s, c_val] = (al_2b * al_2b) * d_n2
    return dL2_tbl, dL1_tbl, st


def compress_slot_4plane(W_in, slot_k, mask_2, mask_1, dL2_tbl, dL1_tbl, beta1=0.05):
    assert (mask_2 & mask_1) == 0
    active = mask_2 | mask_1
    b_two = [i for i in range(4) if (mask_2 >> i) & 1]
    b_one = [i for i in range(4) if (mask_1 >> i) & 1]
    n_two = len(b_two); n_one = len(b_one); n_act = n_two + n_one
    N1 = 1 << n_act; N2 = 1 << n_two; n_states = N1 * N2
    ord_bits = b_two + b_one
    exp_full = np.array([sum((1 << ord_bits[j]) for j in range(n_act) if (i >> j) & 1) for i in range(N1)], dtype=np.int64)
    Q_m = (1 << n_two) - 1; U_m = (N1 - 1) ^ Q_m
    u_vals = [u for u in range(N1) if (u & Q_m) == 0]

    delta_k = W_in[:, 5*slot_k:5*slot_k+5] ^ (W_in[:, 5*(slot_k-1):5*slot_k] if slot_k > 0 else 0)
    D4 = (((delta_k >> 2) & 1) | (((delta_k >> 3) & 1) << 1) | (((delta_k >> 4) & 1) << 2) | (((delta_k >> 5) & 1) << 3)).astype(np.int64)
    C_tbl = dL2_tbl + beta1 * dL1_tbl

    parts = PARTITIONS_212 if mask_2 != 0 else [PARTITIONS_212[0]]
    scored = []
    for part in parts:
        (L0, L1), M_w, (R0, R1) = part
        cL_min = np.minimum(C_tbl[:, L0, :], C_tbl[:, L1, :])
        sL_arg = np.where(C_tbl[:, L0, :] <= C_tbl[:, L1, :], L0, L1)
        cR_min = np.minimum(C_tbl[:, R0, :], C_tbl[:, R1, :])
        sR_arg = np.where(C_tbl[:, R0, :] <= C_tbl[:, R1, :], R0, R1)
        cM_val = C_tbl[:, M_w, :]

        best_cost = np.full((N2B, n_states), 1e30, dtype=np.float64)
        best_mode = np.zeros((N2B, n_states), dtype=np.int8)
        best_x1 = np.zeros((N2B, n_states), dtype=np.int8)
        best_x2 = np.zeros((N2B, n_states), dtype=np.int8)

        for t1 in range(N1):
            t1Q = t1 & Q_m; t1U = t1 & U_m
            for t2 in range(N2):
                sti = t1 * N2 + t2
                t12Q = (t1Q ^ t2) & Q_m
                for u_sub in u_vals:
                    u_rem = t1U ^ u_sub
                    cL = int(exp_full[t1Q | u_sub]); cR = int(exp_full[t2 | u_rem])
                    v0 = cL_min[:, cL] + cR_min[:, cR]
                    m0 = v0 < best_cost[:, sti]
                    best_cost[m0, sti] = v0[m0]; best_mode[m0, sti] = 0; best_x1[m0, sti] = cL; best_x2[m0, sti] = cR
                    if n_two > 0:
                        cM = int(exp_full[t2 | u_sub]); cL1 = int(exp_full[t12Q | u_rem])
                        v1 = cM_val[:, cM] + cL_min[:, cL1]
                        m1 = v1 < best_cost[:, sti]
                        best_cost[m1, sti] = v1[m1]; best_mode[m1, sti] = 1; best_x1[m1, sti] = cM; best_x2[m1, sti] = cL1
                        cM2 = int(exp_full[t1Q | u_sub]); cR2 = int(exp_full[t12Q | u_rem])
                        v2 = cM_val[:, cM2] + cR_min[:, cR2]
                        m2 = v2 < best_cost[:, sti]
                        best_cost[m2, sti] = v2[m2]; best_mode[m2, sti] = 2; best_x1[m2, sti] = cM2; best_x2[m2, sti] = cR2
                    else:
                        cM3 = int(exp_full[u_sub]); cL3 = int(exp_full[u_rem])
                        v1 = cM_val[:, cM3] + cL_min[:, cL3]
                        m1 = v1 < best_cost[:, sti]
                        best_cost[m1, sti] = v1[m1]; best_mode[m1, sti] = 1; best_x1[m1, sti] = cM3; best_x2[m1, sti] = cL3
                        v2 = cM_val[:, cM3] + cR_min[:, cL3]
                        m2 = v2 < best_cost[:, sti]
                        best_cost[m2, sti] = v2[m2]; best_mode[m2, sti] = 2; best_x1[m2, sti] = cM3; best_x2[m2, sti] = cL3

        y_all_4 = D4[:, 0] ^ D4[:, 1] ^ D4[:, 2] ^ D4[:, 3] ^ D4[:, 4]
        y_m1_4  = D4[:, L0] ^ D4[:, L1] ^ D4[:, M_w]
        y_m2_4  = D4[:, M_w] ^ D4[:, R0] ^ D4[:, R1]
        y1 = np.zeros(NVEC, dtype=np.int64); y2 = np.zeros(NVEC, dtype=np.int64)
        for j, bpos in enumerate(b_two):
            y1 |= ((y_m1_4 >> bpos) & 1) << j
            y2 |= ((y_m2_4 >> bpos) & 1) << j
        for j, bpos in enumerate(b_one):
            y1 |= ((y_all_4 >> bpos) & 1) << (n_two + j)
        g1_0, g2_0 = y1[:16], y2[:16]
        f1_grid = np.repeat(np.arange(N1), N2); f2_grid = np.tile(np.arange(N2), N1)
        tot = 0.0; f_opts = []
        for b in range(5, 77):
            a0 = 16 * b; a1 = min(NVEC, a0 + 16); ln = a1 - a0
            s1 = (y1[a0:a1] ^ g1_0[:ln])[:, None]
            s2 = (y2[a0:a1] ^ g2_0[:ln])[:, None]
            st_mat = (s1 ^ f1_grid[None, :]) * N2 + (s2 ^ f2_grid[None, :])
            ai = np.arange(a0 - 80, a1 - 80)[:, None]
            sums = best_cost[ai, st_mat].sum(axis=0)
            oi = int(np.argmin(sums)); tot += float(sums[oi]); f_opts.append((int(f1_grid[oi]), int(f2_grid[oi])))
        scored.append((tot, part, y1, y2, g1_0, g2_0, f_opts, best_mode, best_x1, best_x2, sL_arg, sR_arg))

    scored.sort(key=lambda x: x[0])
    tot, part, y1, y2, g1_0, g2_0, f_opts, best_mode, best_x1, best_x2, sL_arg, sR_arg = scored[0]
    (L0, L1), M_w, (R0, R1) = part
    W_n = W_in.copy()
    for bi, b in enumerate(range(5, 77)):
        a0 = 16 * b; a1 = min(NVEC, a0 + 16); ln = a1 - a0
        f1_o, f2_o = f_opts[bi]
        for idx_l in range(ln):
            a = a0 + idx_l; ai_s = a - 80
            sti = int((y1[a] ^ g1_0[idx_l]) ^ f1_o) * N2 + int((y2[a] ^ g2_0[idx_l]) ^ f2_o)
            md = int(best_mode[ai_s, sti]); x1 = int(best_x1[ai_s, sti]); x2 = int(best_x2[ai_s, sti])
            if md == 0:
                if x1: W_n[a, 5*slot_k + int(sL_arg[ai_s, x1])] ^= XOR4[x1]
                if x2: W_n[a, 5*slot_k + int(sR_arg[ai_s, x2])] ^= XOR4[x2]
            elif md == 1:
                if x1: W_n[a, 5*slot_k + M_w] ^= XOR4[x1]
                if x2: W_n[a, 5*slot_k + int(sL_arg[ai_s, x2])] ^= XOR4[x2]
            else:
                if x1: W_n[a, 5*slot_k + M_w] ^= XOR4[x1]
                if x2: W_n[a, 5*slot_k + int(sR_arg[ai_s, x2])] ^= XOR4[x2]
    return W_n


def add_bit1_drops_slot(W_in, slot_k, n_drops, beta1=0.05):
    """Dynamic zero-carry bit1 parity drop on ANY slot_k (preserves all existing bit1 parities on b>=5!)."""
    if n_drops == 0:
        return W_in.copy()
    delta_k = W_in[:, 5*slot_k:5*slot_k+5] ^ (W_in[:, 5*(slot_k-1):5*slot_k] if slot_k > 0 else 0)
    b1 = ((delta_k >> 1) & 1).astype(np.uint8)
    b1_0 = b1[:16]
    P_ex = []
    for m in range(1, 32):
        y = np.zeros(NVEC, dtype=np.uint8)
        for s in range(5):
            if (m >> s) & 1: y ^= b1[:, s]
        y0 = y[:16]
        M71 = y[80:1216].reshape(71, 16) ^ y0[None, :]
        ok71 = (M71 == M71[:, :1]).all()
        ok76 = ((y[1216:] ^ y0[:3]) == (y[1216] ^ y0[0])).all()
        if ok71 and ok76:
            P_ex.append(m)
    P_ex_set = {0} | set(P_ex)
    ker_S = [S for S in range(1, 32) if all((bin(S & pm).count("1") & 1) == 0 for pm in P_ex)]
    st_in = eval_exact_64(W_in)
    P_in = st_in["P"].astype(np.float32)[r_2b, b_2b]
    Sr_in = st_in["S_res"].astype(np.float32)
    Y_in = np.einsum("rbc,rcm->rbm", w64_v91, st_in["X_rc"]).astype(np.float32)[r_2b, b_2b]
    Sy_in = Y_in @ Sr_in
    yn2_in = np.sum(Y_in.astype(np.float64) ** 2, axis=1)
    v_pre = decode_prefix(W_in[80:], 5 * slot_k)

    sub_costs = np.zeros((N2B, len(ker_S)), dtype=np.float64)
    for si, Sm in enumerate(ker_S):
        W_sub = W_in[80:].copy()
        for s in range(5):
            if (Sm >> s) & 1:
                W_sub[:, 5 * slot_k + s] ^= 2
        u_new = decode_rows_np(W_sub, start_edge=5 * slot_k, v_init=v_pre)
        D = (u_new[:, pair_rows] * u_new[:, pair_cols]).astype(np.float32) * pair_scale_32[None, :] - P_in
        Sd = D @ Sr_in
        dSd = np.sum(Sd * D, axis=1, dtype=np.float64)
        d_n2 = np.sum(D * D, axis=1, dtype=np.float64)
        yd = np.sum(D * Y_in, axis=1, dtype=np.float64)
        Syd = np.sum(D * Sy_in, axis=1, dtype=np.float64)
        dL2 = np.maximum(4.0*Syd + 2.0*sc_2b*dSd + 2.0*yn2_in*d_n2 + 2.0*yd*yd + 4.0*sc_2b*yd*d_n2 + sc_2b*sc_2b*d_n2*d_n2, 0.0)
        sub_costs[:, si] = dL2 + beta1 * (al_2b * al_2b) * d_n2

    if n_drops == 1:
        cands_m = [(m,) for m in range(1, 32) if m not in P_ex_set]
    else:
        cands_m = []; seen = set()
        for m1 in range(1, 32):
            if m1 in P_ex_set: continue
            sp1 = P_ex_set | {m1 ^ p for p in P_ex_set}
            for m2 in range(m1 + 1, 32):
                if m2 in sp1: continue
                sp2 = frozenset(sp1 | {m2 ^ p for p in sp1})
                if sp2 not in seen:
                    seen.add(sp2); cands_m.append((m1, m2))

    n_syn = 1 << n_drops
    scored = []
    for ms in cands_m:
        syn_S = [sum(((bin(Sm & m).count("1") & 1) << j) for j, m in enumerate(ms)) for Sm in ker_S]
        c_syn = np.full((N2B, n_syn), 1e30, dtype=np.float64)
        s_syn = np.zeros((N2B, n_syn), dtype=np.int64)
        c_syn[:, 0] = 0.0
        for si, sy in enumerate(syn_S):
            if sy == 0: continue
            mi = sub_costs[:, si] < c_syn[:, sy]
            c_syn[mi, sy] = sub_costs[mi, si]; s_syn[mi, sy] = ker_S[si]
        y = np.zeros(NVEC, dtype=np.int64)
        for j, m in enumerate(ms):
            yj = np.zeros(NVEC, dtype=np.uint8)
            for s in range(5):
                if (m >> s) & 1: yj ^= b1[:, s]
            y |= yj.astype(np.int64) << j
        g0 = y[:16]
        tot = 0.0; f_opts = []
        for b in range(5, 77):
            a0 = 16 * b; a1 = min(NVEC, a0 + 16); ln = a1 - a0
            sy_b = (y[a0:a1] ^ g0[:ln])[:, None]
            ai = np.arange(a0 - 80, a1 - 80)[:, None]
            sums = c_syn[ai, sy_b ^ np.arange(n_syn)[None, :]].sum(axis=0)
            fo = int(np.argmin(sums)); tot += float(sums[fo]); f_opts.append(fo)
        scored.append((tot, ms, y, g0, f_opts, s_syn))

    scored.sort(key=lambda x: x[0])
    _, ms, y, g0, f_opts, s_syn = scored[0]
    W_n = W_in.copy()
    for bi, b in enumerate(range(5, 77)):
        a0 = 16 * b; a1 = min(NVEC, a0 + 16); ln = a1 - a0
        fo = f_opts[bi]
        for idx_l in range(ln):
            a = a0 + idx_l
            tv = int((y[a] ^ g0[idx_l]) ^ fo)
            if tv:
                Sm = int(s_syn[a - 80, tv])
                for s in range(5):
                    if (Sm >> s) & 1: W_n[a, 5*slot_k + s] ^= 2
    return W_n


print("=== WAVE 2: TOP-DOWN 1-BODY-FROZEN CHAIN COMPRESSION ON k=12, 13, 14 ===", flush=True)
st0 = eval_exact_64(W_v91)
assert abs(st0["e1_mha"] - 20.0) < 0.01 and abs(st0["e2_mha"] - 20.0) < 0.01
print(f"V91 baseline verified: e1={st0['e1_mha']:.6f}, e2={st0['e2_mha']:.6f}", flush=True)

# 3 clean multi-slot configs on k=12, 13, 14 (keeping angle_k_0..11.kmb 100% BYTE-IDENTICAL V91!):
# Format: (name, [(slot_k, d1_bit1, mask_2, mask_1), ...])
CONFIGS = [
    ("cfgB_aggr_16_15_15", [(12, 0, 0b1111, 0b0000), (13, 0, 0b1111, 0b0000), (14, 0, 0b1111, 0b0000)]),
    ("cfgA_mod_18_17_16",  [(12, 0, 0b0111, 0b0000), (13, 0, 0b0111, 0b0000), (14, 1, 0b0111, 0b0000)]),
    ("cfgC_safe_20_19_17", [(12, 0, 0b0011, 0b0000), (13, 0, 0b0011, 0b0000), (14, 2, 0b0011, 0b0000)]),
]

V91_T = {12: 209, 13: 206, 14: 205}
best_verified = None
tried = []

for cname, steps in CONFIGS:
    print(f"\n================ {cname} ================", flush=True)
    W_cur = W_v91.copy()
    for sk, d1, m2, m1 in steps:
        dL2, dL1, _ = precompute_slot_4plane_tables(W_cur, sk)
        W_cur = compress_slot_4plane(W_cur, sk, m2, m1, dL2, dL1, beta1=0.05)
        if d1 > 0:
            W_cur = add_bit1_drops_slot(W_cur, sk, d1, beta1=0.05)
        rk_t, rk_c = slot_ranks_split(W_cur, sk)
        met = eval_exact_64(W_cur)
        print(f"  after k={sk}: split=({rk_t},{rk_c}) | pre e1={met['e1_mha']:.5f} mHa, e2={met['e2_mha']:.5f} mHa ({time.time()-t0:.1f}s)", flush=True)
    assert (W_cur[:80] == W_v91[:80]).all(), "1-body rows modified!"
    assert (W_cur[:, :60] == W_v91[:, :60]).all(), "slots 0..11 modified!"
    pre_met = eval_exact_64(W_cur)
    if pre_met["e2_mha"] > 30.0:
        print(f"  Skip {cname}: pre e2={pre_met['e2_mha']:.4f} > 30.0", flush=True)
        tried.append(dict(name=cname, pre_e1=pre_met["e1_mha"], pre_e2=pre_met["e2_mha"], status="pre_too_high"))
        continue

    cand_dir = OUT / f"work_{cname}"
    cand_dir.mkdir(parents=True, exist_ok=True)
    z_new = dict(z_base)
    z_new["angle_words"] = W_cur.astype(z_base["angle_words"].dtype)
    tmp_npz = cand_dir / "submission_pre.npz"
    dr.write_npz(tmp_npz, z_new)

    P = dr.femoco_problem(tmp_npz, W_cur.astype(np.int64), 7, VERIF_DIR)
    res = dr.alternate(
        P, P.y0(), arm="B", rounds=10, max_evals=1000,
        e1t=19.9990, e2t=19.9990, gap_margin=1e-6, seed=0,
        log=lambda **kw: print("   refit:", json.dumps({k: v for k, v in kw.items() if k in ("event","round","lambda_eff","error_1","error_2","E_gap")}, default=str), flush=True) if kw.get("event") in ("round","done") else None,
        min_gain=1e-6, patience=2, kick_rounds=1, procs=4
    )
    if res["result"] is None:
        print(f"  {cname}: refit failed.", flush=True)
        tried.append(dict(name=cname, pre_e1=pre_met["e1_mha"], pre_e2=pre_met["e2_mha"], status="refit_fail"))
        continue
    y = res["result"]["y"]
    after = P.official(y)
    if not P.passes(after):
        print(f"  {cname}: refit failed official gates.", flush=True)
        tried.append(dict(name=cname, status="gate_fail", after=after))
        continue
    lam_eff = float(after["lambda_eff"])
    print(f"  {cname} REFIT PASS! lam_eff={lam_eff:.8f} (d_lam={lam_eff - 46.9105999:+.6f}) e1={after['error_1']*1e3:.5f} e2={after['error_2']*1e3:.5f}", flush=True)

    # Compile k=12, 13, 14 with upgraded H8!
    slot_kmx = {}; slot_tof = {}
    ok_all = True
    for sk in (12, 13, 14):
        best_kmx = None; best_t = 999
        for si, (sc, mc_cfg, tl) in enumerate([
            ([7, 14], [4, 5], 80.0),
            ([6, 9],  [4, 5], 80.0),
            ([3, 11], [5, 4], 80.0),
        ]):
            try:
                ir, kmx_txt, st_h8 = H8.compile_slot(W_cur, sk, special_cols=sc, max_classes=mc_cfg, time_limit=tl, seed=si*17+sk, verbose=True)
                if st_h8["qubits"] <= 128 and st_h8["toffolis"] < best_t:
                    best_t = st_h8["toffolis"]; best_kmx = kmx_txt
            except Exception as e:
                print(f"    k={sk} H8 seed {si}: {e}", flush=True)
        if best_kmx is None:
            ok_all = False; break
        slot_kmx[sk] = best_kmx; slot_tof[sk] = best_t
        print(f"  --> k={sk}: {best_t} T (vs V91 {V91_T[sk]} T = {best_t - V91_T[sk]:+d} T/pass)", flush=True)
    if not ok_all:
        tried.append(dict(name=cname, lam_eff=lam_eff, status="h8_fail"))
        continue

    dt_pass = sum(slot_tof[sk] - V91_T[sk] for sk in (12, 13, 14))
    proj_cost = lam_eff * 405 * (13108 + 2 * dt_pass)
    print(f"  {cname}: total dT/pass = {dt_pass:+d} (dT={2*dt_pass:+d}) -> proj_cost = {proj_cost:,.2f} (vs V91 {proj_cost - 249036178.11:+,.2f})", flush=True)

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
    for sk in (12, 13, 14):
        kp = cand_dir / f"angle_k_{sk}.kmx"
        kp.write_text(slot_kmx[sk])
        kickmix.Circuit.from_file(str(kp)).to_file(str(sub_dir / f"angle_k_{sk}.kmb"))

    print(f"  Running UNMODIFIED OFFICIAL dfthcsos/verify.py on {sub_dir} ...", flush=True)
    try:
        vres = official_verify(sub_dir)
    except Exception as e:
        print(f"  *** OFFICIAL VERIFY {cname} FAILED: {e} ***", flush=True)
        tried.append(dict(name=cname, slot_tof=slot_tof, lam_eff=lam_eff, status="verify_fail", error=str(e)))
        continue
    print(f"  *** OFFICIAL VERIFY {cname}: status={vres['status']} score={vres['score']:,.2f} "
          f"(delta={vres['score'] - 249036178.11:+,.2f}) T={vres['toffoli_count']} Q={vres['num_qubits']} lam_eff={vres['lambda_eff']:.8f} ***", flush=True)
    print("  METRICS:", json.dumps(vres["metrics"]), flush=True)
    tried.append(dict(name=cname, slot_tof=slot_tof, status=vres["status"], score=vres["score"],
                      toffoli_count=vres["toffoli_count"], num_qubits=vres["num_qubits"], lambda_eff=vres["lambda_eff"],
                      metrics=vres["metrics"], resources=vres["resources"]))
    if vres["status"] == "PASS" and (best_verified is None or vres["score"] < best_verified["score"]):
        best_verified = dict(name=cname, slot_tof=slot_tof, **vres)
        bdir = OUT / "best_verified_dfthcsos"
        if bdir.exists(): shutil.rmtree(bdir)
        shutil.copytree(sub_dir, bdir)
    (OUT / "wave2_chain1234_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))

(OUT / "wave2_chain1234_summary.json").write_text(json.dumps(dict(best_verified=best_verified, tried=tried, elapsed_s=round(time.time()-t0, 2)), indent=2, default=str))
print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified score: {best_verified['score'] if best_verified else None}", flush=True)
'''

script_path = KDIR / "run_wave2_chain1234.py"
script_path.write_text(f"#!/usr/bin/env python3\nB64_REFIT = {b64_refit!r}\nB64_GAUGE = {b64_gauge!r}\nB64_H8 = {b64_h8!r}\n" + BODY)
meta = {
    "id": "jiyujia/qcc-chem-wave2-chain1234-20261201",
    "title": "qcc-chem-wave2-chain1234-20261201",
    "code_file": "run_wave2_chain1234.py",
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
