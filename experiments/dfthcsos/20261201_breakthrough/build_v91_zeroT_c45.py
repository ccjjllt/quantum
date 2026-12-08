#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-zerot-c45-20261201 (PRIVATE Kaggle CPU):

Zero-Toffoli Direct Clifford-CNOT Patching on V91's exact 3,304-T/pass loaders (k=0..14)
combined with fast exact rank-16 bank-move sweeps + packed FP64 (w, W) L-BFGS + dfthc_refit
+ UNMODIFIED official dfthcsos/verify.py:
  - Mission A (C=46, 13,108 T exact): break V91's fixed-word KKT wall via zero-T bank moves -> lambda_eff < 46.9106!
  - Mission B (C=45, 13,030 T = -78 T!): push C=45 from 20.429 mHa -> <19.95 mHa -> official PASS ~247.5M!
  - Mission C (C=44, 12,949 T = -159 T!): push C=44 from 21.365 mHa -> <19.95 mHa -> official PASS ~246.0M!
  - Mission D (C=43, 12,870 T = -238 T!): push C=43 from 22.770 mHa -> <19.95 mHa -> official PASS ~244.5M!
"""
import base64, gzip, json, py_compile
from pathlib import Path

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
REFIT_DIR = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/dfthc_refit")
H8_DIR = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_voodoo2_tools/h8_loaders")

b64_refit = base64.b64encode(gzip.compress((REFIT_DIR / "dfthc_refit.py").read_bytes(), compresslevel=9)).decode("ascii")
b64_gauge = base64.b64encode(gzip.compress((REFIT_DIR / "gauge.py").read_bytes(), compresslevel=9)).decode("ascii")
b64_lift = base64.b64encode(gzip.compress((H8_DIR / "loader_lift.py").read_bytes(), compresslevel=9)).decode("ascii")

BODY = r'''#!/usr/bin/env python3
"""V91 Zero-Toffoli Direct Clifford-CNOT Patching + C=46/45/44/43 Optimization + Official Verify."""
import base64, glob, gzip, json, math, os, shutil, sys, tempfile, time, traceback, zipfile
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

torch.set_num_threads(4)
t0 = time.time()
OUT = Path("/kaggle/working")
TOOLS = OUT / "tools"
TOOLS.mkdir(parents=True, exist_ok=True)

(TOOLS / "dfthc_refit.py").write_bytes(gzip.decompress(base64.b64decode(B64_REFIT)))
(TOOLS / "gauge.py").write_bytes(gzip.decompress(base64.b64decode(B64_GAUGE)))
(TOOLS / "loader_lift.py").write_bytes(gzip.decompress(base64.b64decode(B64_LIFT)))
sys.path.insert(0, str(TOOLS))

def find_path(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"Not found: {patterns}")

verif_file = find_path(["/kaggle/input/**/verifiers/dfthcsos/verify.py"])
VERIF_DIR = verif_file.parent.parent
COMP_DIR = VERIF_DIR.parent
sys.path.insert(0, str(VERIF_DIR))

km_hits = sorted(glob.glob(str(COMP_DIR) + "/**/kickmix*.so", recursive=True))
KM_DIR = Path(km_hits[0]).parent if km_hits else None
if KM_DIR:
    sys.path.insert(0, str(KM_DIR))
import kickmix
import dfthc_refit as dr
import loader_lift as LL
from dfthcsos.verify import load_inputs, verify as official_verify
from dfthcsos.scoreinfra import dfthc_math as dm

BASE_DIR = OUT / "v91_base"
BASE_DIR.mkdir(parents=True, exist_ok=True)
v91_hits = sorted(glob.glob("/kaggle/input/**/v91_base/submission.npz", recursive=True))
if v91_hits:
    src_v91 = Path(v91_hits[0]).parent
    for fp in src_v91.iterdir():
        if fp.is_file():
            shutil.copy2(fp, BASE_DIR / fp.name)
else:
    sub_zip = find_path(["/kaggle/input/**/submission.zip"])
    with zipfile.ZipFile(sub_zip) as zf:
        for m in zf.namelist():
            if m.startswith("dfthcsos/") and not m.endswith("/"):
                (BASE_DIR / Path(m).name).write_bytes(zf.read(m))

base_res = official_verify(BASE_DIR)
V91_SCORE = float(base_res["score"])
print("BASELINE OFFICIAL VERIFY:", json.dumps({k: base_res[k] for k in ("status","score","lambda_eff","toffoli_count","num_qubits")}), flush=True)

inp = load_inputs(BASE_DIR / "submission.npz")
z_base = dict(np.load(BASE_DIR / "submission.npz", allow_pickle=False))
W_v91 = z_base["angle_words"].astype(np.int64)
edges_list = [(int(p), int(c)) for p, c in z_base["tree_edges"]]
w_v91 = inp.w.astype(np.float64)    # (9, 127, 46)
W_off_v91 = inp.W.astype(np.float64) # (9, 46)
R, B, C0 = w_v91.shape
N = inp.num_orbitals
NVEC = W_v91.shape[0]
assert (R, B, C0, N, NVEC) == (9, 127, 46, 76, 1219)
A = NVEC
D_MASK = (1 << A) - 1
N_ADDR = 1 << 11
SCALE_RAD = math.pi / 64.0
E_GAP_MIN = 3.914898

# Exact packed lower-triangle two-body target T_64 (2926 x 2926) matching dfthc_math to 1e-14
pair_rows, pair_cols = np.tril_indices(N)
M_pair = len(pair_rows)
pair_scale = np.where(pair_rows == pair_cols, 1.0, math.sqrt(2.0))
inv_ps = 1.0 / pair_scale
tei = np.asarray(inp.ref["tei"], dtype=np.float64)
oei = np.asarray(inp.ref["oei"], dtype=np.float64)
S_mat = np.asarray(inp.S, dtype=np.float64)
beta_1 = float(inp.beta_1)
eta = float(inp.ref["electrons"])
ecore = float(inp.ref["ecore"])
energy_upper = float(inp.energy_upper)

tei_shifted = tei.copy()
diag_idx = np.arange(N)
tei_shifted[:, :, diag_idx, diag_idx] += 0.5 * S_mat[:, :, None]
tei_shifted[diag_idx, diag_idx, :, :] += 0.5 * S_mat[None, :, :]
T_64 = tei_shifted[pair_rows[:, None], pair_cols[:, None], pair_rows[None, :], pair_cols[None, :]]
T_64 = (T_64 * pair_scale[:, None]) * pair_scale[None, :]
T_64 = 0.5 * (T_64 + T_64.T)
T_t64 = torch.from_numpy(np.ascontiguousarray(T_64))
del tei_shifted

h1_thc = oei - 0.5 * np.einsum("prrq->pq", tei)
# Exact h1_base = h1_thc + beta_1*I + (eta/2 - ...) -> check via dfthc_math.build_h1_prime with zero X!
X_zero = np.zeros((1, 1, N, N), dtype=np.float64)
W_zero = np.zeros((1, 1), dtype=np.float64)
h1_base_64 = dm.build_h1_prime(h1_thc, S_mat, beta_1, eta, W_zero, X_zero)
h1_base_t64 = torch.from_numpy(np.ascontiguousarray(h1_base_64))
pr_t = torch.from_numpy(pair_rows.astype(np.int64))
pc_t = torch.from_numpy(pair_cols.astype(np.int64))
inv_ps_t64 = torch.from_numpy(inv_ps)
ecore_minus_eta_b1 = ecore - eta * beta_1

def decode_theta_rows(W_rows):
    th = W_rows.astype(np.float64) * SCALE_RAD
    v = np.zeros((th.shape[0], N), dtype=np.float64)
    v[:, 0] = 1.0
    cs, sn = np.cos(th), np.sin(th)
    for j, (p, c) in enumerate(edges_list):
        vp = v[:, p].copy(); vc = v[:, c].copy()
        v[:, p] = cs[:, j] * vp - sn[:, j] * vc
        v[:, c] = sn[:, j] * vp + cs[:, j] * vc
    return v

# ---- Pre-analyze all 15 V91 loaders for exact live non-word spans at insert_at ----
def load_kmx_lines_and_span(kmb_path, prev_tt):
    c = kickmix.Circuit.from_file(str(kmb_path), format="kmb")
    with tempfile.NamedTemporaryFile("w", suffix=".kmx", delete=False) as tf:
        c.to_file(tf.name, format="kmx"); p = Path(tf.name)
    raw_lines = p.read_text().splitlines()
    regs, ops = LL.parse(p); p.unlink(missing_ok=True)
    sel_qs = regs["selection"]
    word_qs = [q for w in range(5) for q in regs[f"word_{w}"]]
    word_set = set(word_qs)
    init = {q: prev_tt[i] for i, q in enumerate(word_qs)}
    val_end = LL.truth_sim(sel_qs, ops, init)
    out_tt = [val_end[q] for q in word_qs]
    return raw_lines, regs, sel_qs, word_qs, word_set, out_tt

def analyze_wired_loader(kmb_path, prev_tt):
    raw_lines, regs, sel_qs, word_qs, word_set, out_tt = load_kmx_lines_and_span(kmb_path, prev_tt)
    first_hmr = min(i for i, l in enumerate(raw_lines) if l.strip().startswith("HMR "))
    insert_at = max(
        i for i in range(first_hmr)
        if raw_lines[i].strip().split()[:1] in (["CX"], ["X"]) and raw_lines[i].strip().split()[-1] in word_set
    ) + 1
    state = {}
    for bi, q in enumerate(sel_qs):
        v = 0
        for a in range(N_ADDR):
            if (a >> bi) & 1: v |= 1 << a
        state[q] = v
    for qi, q in enumerate(word_qs):
        state[q] = prev_tt[qi]
    for line in raw_lines[:insert_at]:
        s = line.strip()
        if not s or s.startswith(("#", "QUBITS", "REGISTER", "APPEND_TO_REGISTER")): continue
        toks = s.split(); g = toks[0]
        if g == "X": state[toks[1]] = state.get(toks[1], 0) ^ ((1 << N_ADDR) - 1)
        elif g == "CX": state[toks[2]] = state.get(toks[2], 0) ^ state.get(toks[1], 0)
        elif g in ("CCX", "TOF", "AND"): state[toks[3]] = state.get(toks[3], 0) ^ (state.get(toks[1], 0) & state.get(toks[2], 0))
    cand_names = ["1"] + [q for q in sorted(state.keys()) if q not in word_set]
    piv = {}
    for idx, nm in enumerate(cand_names):
        v = D_MASK if nm == "1" else (state[nm] & D_MASK)
        c_mask = 1 << idx
        while v:
            h = v.bit_length() - 1
            if h not in piv: piv[h] = (v, c_mask); break
            pv, pc = piv[h]; v ^= pv; c_mask ^= pc
    T_map = {}
    for j in range(35):
        w = {q: (1 if i == j else 0) for i, q in enumerate(word_qs)}
        for line in raw_lines[insert_at:]:
            toks = line.strip().split()
            if toks and toks[0] == "CX" and toks[1] in w and toks[2] in w:
                w[toks[2]] ^= w[toks[1]]
        T_map[j] = sum((w[word_qs[i]] << i) for i in range(35))
    tpiv = {}
    for j in range(35):
        v, c_m = T_map[j], 1 << j
        while v:
            h = v.bit_length() - 1
            if h not in tpiv: tpiv[h] = (v, c_m); break
            pv, pc = tpiv[h]; v ^= pv; c_m ^= pc
    return dict(
        raw_lines=raw_lines, insert_at=insert_at, sel_qs=sel_qs, word_qs=word_qs,
        cand_names=cand_names, piv=piv, tpiv=tpiv, out_tt=out_tt,
    )

def in_piv(piv, vec):
    v = vec & D_MASK
    while v:
        h = v.bit_length() - 1
        if h not in piv: return False
        v ^= piv[h][0]
    return True

def solve_piv(piv, vec):
    v, c_mask = vec & D_MASK, 0
    while v:
        h = v.bit_length() - 1
        if h not in piv: raise RuntimeError("vec not in live non-word span!")
        pv, pc = piv[h]; v ^= pv; c_mask ^= pc
    return c_mask

WIRED_SET = {2, 3, 4, 6, 8, 9, 10, 12, 13, 14}
MOVE_SLOTS = [2, 3, 8, 9, 12, 13, 14]  # k and (k+1 if k<14) are BOTH in WIRED_SET!

loader_info = {}
prev_tt = [0] * 35
for k in range(15):
    kmb_p = BASE_DIR / f"angle_k_{k}.kmb"
    if k in WIRED_SET:
        info = analyze_wired_loader(kmb_p, prev_tt)
        loader_info[k] = info
        prev_tt = info["out_tt"]
    else:
        _, _, _, _, _, prev_tt = load_kmx_lines_and_span(kmb_p, prev_tt)

# Build exact legal zero-Toffoli bank moves (2-body banks b=5..75, plus bank-76 pair when both non-free!)
bank_vecs = [sum(1 << a for a in range(b * 16, min(A, (b + 1) * 16))) for b in range(77)]
LEGAL_BANK_MOVES_2B = {}  # k -> list of tuples of bank indices (either (b,) or (b, 76))
LEGAL_BANK_MOVES_1B = {}  # k -> list of tuples for 1-body banks b=0..3
for k in MOVE_SLOTS:
    pivs = [loader_info[k]["piv"]] + ([loader_info[k + 1]["piv"]] if k < 14 else [])
    moves_2b = []
    for b in range(5, 76):
        if all(in_piv(pv, bank_vecs[b]) for pv in pivs):
            moves_2b.append((b,))
        elif all(in_piv(pv, bank_vecs[b] ^ bank_vecs[76]) for pv in pivs):
            moves_2b.append((b, 76))
    moves_1b = []
    for b in range(0, 4):
        if all(in_piv(pv, bank_vecs[b]) for pv in pivs):
            moves_1b.append((b,))
    LEGAL_BANK_MOVES_2B[k] = moves_2b
    LEGAL_BANK_MOVES_1B[k] = moves_1b
    print(f"Slot k={k:2d}: legal zero-T 2b bank moves={len(moves_2b)} (singles={sum(1 for m in moves_2b if len(m)==1)}, b76-pairs={sum(1 for m in moves_2b if len(m)==2)}), 1b moves={len(moves_1b)}", flush=True)

def emit_patched_loaders(W_new, dst_dir):
    """Copy all 15 V91 loaders, patching ONLY modified wired slots k in WIRED_SET with zero extra Toffolis!"""
    dst_dir.mkdir(parents=True, exist_ok=True)
    for k in range(15):
        shutil.copy2(BASE_DIR / f"angle_k_{k}.kmb", dst_dir / f"angle_k_{k}.kmb")
    # Compute bit-diffs delta_W[k, q] = (W_new[k] ^ W_v91[k]) on bits q=0..34
    diff_W = {}
    for k in range(15):
        d = {}
        for s in range(5):
            xor_col = W_new[:, 5 * k + s] ^ W_v91[:, 5 * k + s]
            for b in range(7):
                rows = np.flatnonzero((xor_col >> b) & 1)
                if len(rows):
                    v = 0
                    for a in rows: v |= 1 << int(a)
                    d[7 * s + b] = v
        diff_W[k] = d
        # Verify o_5 ^ o_6 invariant!
        for s in range(5):
            assert d.get(7 * s + 5, 0) == d.get(7 * s + 6, 0), f"b5^b6 violated at k={k} s={s}!"
    # For each slot k, loader k's required final-output XOR patch is diff_W[k] ^ diff_W[k-1]!
    for k in range(15):
        d_prev = diff_W[k - 1] if k > 0 else {}
        d_curr = diff_W[k]
        delta_by_q = {}
        for q in set(d_prev.keys()) | set(d_curr.keys()):
            v = d_prev.get(q, 0) ^ d_curr.get(q, 0)
            if v: delta_by_q[q] = v
        if not delta_by_q:
            continue
        assert k in WIRED_SET, f"Unexpected diff on unwired slot k={k}!"
        info = loader_info[k]
        pre_delta = {}
        for q_final, vec in delta_by_q.items():
            v, c_m = 1 << q_final, 0
            while v:
                h = v.bit_length() - 1
                pv, pc = info["tpiv"][h]; v ^= pv; c_m ^= pc
            for j in range(35):
                if (c_m >> j) & 1:
                    pre_delta[j] = pre_delta.get(j, 0) ^ vec
        patch = []
        for j, vec in pre_delta.items():
            c_mask = solve_piv(info["piv"], vec)
            out_q = info["word_qs"][j]
            for idx, nm in enumerate(info["cand_names"]):
                if (c_mask >> idx) & 1:
                    patch.append(f"X {out_q}" if nm == "1" else f"CX {nm} {out_q}")
        new_lines = info["raw_lines"][:info["insert_at"]] + patch + info["raw_lines"][info["insert_at"]:]
        with tempfile.NamedTemporaryFile("w", suffix=".kmx", delete=False) as tf:
            tf.write("\n".join(new_lines) + "\n"); kmx_p = Path(tf.name)
        circ = kickmix.Circuit.from_file(str(kmx_p), format="kmx")
        assert circ.num_qubits <= 128, f"k={k} qubits={circ.num_qubits} > 128!"
        circ.to_file(str(dst_dir / f"angle_k_{k}.kmb"), format="kmb")
        kmx_p.unlink(missing_ok=True)

# ---- Fast exact rank-16 greedy bank-move optimizer + packed FP64 (w, W) L-BFGS ----
def svd_truncate_wW(w_in, W_in, C_target):
    if C_target == w_in.shape[2]:
        return w_in.copy(), W_in.copy()
    w_out = np.zeros((R, B, C_target), dtype=np.float64)
    W_out = np.zeros((R, C_target), dtype=np.float64)
    for r in range(R):
        aug = np.vstack([w_in[r], W_in[r:r+1]])  # (128, C_in)
        U_s, s_s, _ = np.linalg.svd(aug, full_matrices=False)
        trunc = U_s[:, :C_target] * s_s[:C_target][None, :]
        w_out[r] = trunc[:B]
        W_out[r] = trunc[B]
    return w_out, W_out

def eval_exact(W_words, w_np, W_np):
    u_all = decode_theta_rows(W_words)
    return dm.evaluate_dfthc_vectors(
        u_all, w_np, W_np, S_mat, beta_1, inp.ref, energy_upper=energy_upper
    )

def optimize_wW_packed(W_words, w_init, W_init, mode="feas", max_evals=500):
    Ct = w_init.shape[2]
    u_all = decode_theta_rows(W_words)
    u_1b = torch.from_numpy(np.ascontiguousarray(u_all[:N]))
    u_2b = u_all[N:].reshape(R, B, N)
    P_np = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :]
    P_t = torch.from_numpy(np.ascontiguousarray(P_np))
    w_p = torch.nn.Parameter(torch.from_numpy(np.ascontiguousarray(w_init.copy())))
    W_p = torch.nn.Parameter(torch.from_numpy(np.ascontiguousarray(W_init.copy())))
    opt = torch.optim.LBFGS([w_p, W_p], lr=1.0, max_iter=max_evals, max_eval=int(max_evals * 1.1),
                            history_size=30, line_search_fn="strong_wolfe")
    best = [1e30, w_init.copy(), W_init.copy()]

    def clos():
        opt.zero_grad()
        X_rc = torch.einsum("rbm,rbc->rcm", P_t, w_p)
        Xf = X_rc.reshape(R * Ct, M_pair)
        S_res = Xf.T @ Xf - T_t64
        e2_sq = torch.sum(S_res * S_res)
        if mode == "pure_e2":
            loss = e2_sq
            loss.backward()
            lv = float(e2_sq.item())
            if np.isfinite(lv) and lv < best[0]:
                best[0] = lv; best[1] = w_p.detach().numpy().copy(); best[2] = W_p.detach().numpy().copy()
            return loss
        e2 = torch.sqrt(e2_sq + 1e-18)
        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) * inv_ps_t64
        wx_mat = torch.zeros((N, N), dtype=torch.float64)
        wx_mat[pr_t, pc_t] = wx_pair
        wx_mat = wx_mat + wx_mat.T - torch.diag(torch.diag(wx_mat))
        h1_p = 0.5 * ((h1_base_t64 - wx_mat) + (h1_base_t64 - wx_mat).T)
        evals_t, evecs_t = torch.linalg.eigh(h1_p)
        with torch.no_grad():
            ov = torch.abs(u_1b @ evecs_t.detach()).numpy()
            ri, ci = linear_sum_assignment(-ov)
            perm = np.empty(N, dtype=np.int64); perm[ri] = ci
        matched_t = evals_t[torch.from_numpy(perm)]
        h1_res = (u_1b.T * matched_t[None, :]) @ u_1b - h1_p
        e1_sq = torch.sum(h1_res * h1_res)
        e1 = torch.sqrt(e1_sq + 1e-18)
        lam_h1 = torch.sum(torch.abs(evals_t))
        wB = W_p + torch.sum(w_p, dim=1)
        lh2_sm = 0.25 * torch.sum((torch.sum(torch.sqrt(w_p * w_p + 1e-10), dim=1) + torch.sqrt(wB * wB + 1e-10)) ** 2)
        e_sos = ecore_minus_eta_b1 - (lam_h1 - torch.sum(evals_t)) - 0.5 * torch.sum(W_p * W_p)
        e_gap = energy_upper - e_sos
        loss = (
            200.0 * torch.relu(e2 - 0.01975) ** 2
            + 200.0 * torch.relu(e1 - 0.01975) ** 2
            + 0.05 * e2_sq + 0.01 * e1_sq
            + 5.0 * torch.relu(3.918 - e_gap) ** 2
            + 2e-8 * lh2_sm
        )
        loss.backward()
        lv = float(loss.item())
        if np.isfinite(lv) and lv < best[0]:
            best[0] = lv; best[1] = w_p.detach().numpy().copy(); best[2] = W_p.detach().numpy().copy()
        return loss

    opt.step(clos)
    return best[1], best[2]

def greedy_zeroT_bank_sweep(W_words, w_np, W_np, n_sweeps=8, masks=(1, 2, 3, 4, 96)):
    """Exact rank-16 fast bank-move coordinate descent over ALL legal zero-Toffoli bank moves!"""
    W_cur = W_words.copy()
    Ct = w_np.shape[2]
    u_2b = decode_theta_rows(W_cur[N:]).reshape(R, B, N)
    P_cur = (u_2b[:, :, pair_rows] * u_2b[:, :, pair_cols]) * pair_scale[None, None, :]  # (9, 127, 2926)
    X_rc = np.einsum("rbm,rbc->rcm", P_cur, w_np)  # (9, Ct, 2926)
    Xf = X_rc.reshape(R * Ct, M_pair)
    S_res = Xf.T @ Xf - T_64
    e2_sq = float(np.sum(S_res * S_res))
    total_acc = 0

    # Precompute bank -> list of (a, r, b_local) for banks 5..76
    bank_rows_2b = {}
    for b in range(5, 77):
        a0, a1 = b * 16, min(A, (b + 1) * 16)
        rows = []
        for a in range(a0, a1):
            idx2 = a - N
            rows.append((a, idx2 // B, idx2 % B))
        bank_rows_2b[b] = rows

    for sw in range(n_sweeps):
        acc = 0
        for k in MOVE_SLOTS:
            for b_tup in LEGAL_BANK_MOVES_2B[k]:
                rows = []
                for b in b_tup:
                    rows.extend(bank_rows_2b[b])
                a_arr = np.array([x[0] for x in rows], dtype=np.int64)
                r_set = sorted(set(x[1] for x in rows))
                W_sub_orig = W_cur[a_arr].copy()
                # Cache current block X_r and S_res @ X_r.T for speed!
                for s in range(5):
                    col = 5 * k + s
                    best_m = 0; best_de2 = -1e-9; best_dP = None; best_dX = None
                    for m in masks:
                        W_try = W_sub_orig.copy()
                        W_try[:, col] ^= m
                        u_try = decode_theta_rows(W_try)
                        P_try = (u_try[:, pair_rows] * u_try[:, pair_cols]) * pair_scale[None, :]
                        # Compute exact delta(e2^2) from rank-<=16 change in X_rc!
                        # Group rows by r in r_set (usually 1 or 2 blocks!)
                        dX_list = []
                        X_old_list = []
                        for r_i in r_set:
                            loc_idx = [ii for ii, x in enumerate(rows) if x[1] == r_i]
                            b_idx = [rows[ii][2] for ii in loc_idx]
                            dP_r = P_try[loc_idx] - P_cur[r_i, b_idx]  # (nb, M_pair)
                            dX_r = w_np[r_i, b_idx].T @ dP_r           # (Ct, M_pair)
                            dX_list.append((r_i, b_idx, P_try[loc_idx], dX_r))
                            X_old_list.append(X_rc[r_i])
                        # Stack across touched r_set (1 or 2 blocks):
                        # Delta(Xf.T @ Xf) = sum_r (X_r.T @ dX_r + dX_r.T @ X_r + dX_r.T @ dX_r)
                        # Let A_m = [X_old; dX], B_m = [dX; X_old + dX], then Delta(Xf.T @ Xf) = A_m.T @ B_m!
                        #Wait: even faster using small (2*Ct x 2*Ct) Gram products!
                        # Tr(2 S_res (X^T dX + dX^T X + dX^T dX)) + ||X^T dX + dX^T X + dX^T dX||_F^2
                        # Let dX_all = vstack(dX_r), X_all = vstack(X_old_r) -> shape (K_t, M_pair), K_t = len(r_set)*Ct <= 92!
                        dX_all = np.vstack([x[3] for x in dX_list])
                        X_all = np.vstack(X_old_list)
                        # Wait: M_delta = X_all^T dX_all + dX_all^T X_all + dX_all^T dX_all
                        # Term 1: 2 * <S_res, M_delta> = 2 * (2 * <S_res @ X_all^T, dX_all^T> + <S_res @ dX_all^T, dX_all^T>)
                        # Notice S_res @ dX_all^T costs (2926 x 2926) @ (2926 x 46) — STILL fast, OR wait:
                        # Compute Sd = dX_all @ S_res -> shape (46, 2926) -> 1.5 ms!
                        # Better: notice dX_r has RANK <= nb <= 16!! Factor dX_r = W_sub^T @ dP_r!
                        # SO ONLY MULTIPLY S_res BY dP_all (nb <= 19 rows, NOT 46..92 rows)!!
                        # Let's check exactness with direct rank-nb algebra:
                        # Delta_G = sum_r (dP_r^T @ (W_sub_r @ X_r) + (W_sub_r @ X_r)^T @ dP_r + dP_r^T @ (W_sub_r @ W_sub_r^T) @ dP_r)!
                        # Wait: with nb <= 19 rows, U_f = vstack([dP_r]), V_f = vstack([W_sub_r @ X_r]):
                        # Actually exact direct dM via low-rank factorization:
                        # For each touched r: let C_r = W_sub_r @ X_r (nb_r, M), Q_r = W_sub_r @ W_sub_r.T (nb_r, nb_r).
                        # Wait: M_delta = U^T V + V^T U + U^T Q U where U (nb, M), V (nb, M), Q (nb, nb) sym!
                        # Let Z = [U; V] (2*nb, M), K = [[Q, I], [I, 0]] (2*nb, 2*nb) -> M_delta = Z^T K Z!!
                        # THEN:
                        #   <S_res, M_delta> = Tr(K (Z S_res Z^T))
                        #   ||M_delta||_F^2  = Tr((K (Z Z^T))^2)
                        # EVERY MATRIX MULTIPLY IS ONLY (<=38 x 2926) -> 0.15 MILLISECONDS EXACT TO 1e-13!!
                        U_blocks, V_blocks, Q_blocks = [], [], []
                        for r_i, b_idx, _, _ in dX_list:
                            W_sub = w_np[r_i, b_idx]  # (nb_r, Ct)
                            dP_r = P_try[[ii for ii, x in enumerate(rows) if x[1] == r_i]] - P_cur[r_i, b_idx]
                            U_blocks.append(dP_r)
                            V_blocks.append(W_sub @ X_rc[r_i])
                            Q_blocks.append(W_sub @ W_sub.T)
                        U_m = np.vstack(U_blocks)  # (nb, M)
                        V_m = np.vstack(V_blocks)  # (nb, M)
                        nb = U_m.shape[0]
                        Q_m = np.zeros((nb, nb), dtype=np.float64)
                        off = 0
                        for Qb in Q_blocks:
                            k_q = Qb.shape[0]; Q_m[off:off+k_q, off:off+k_q] = Qb; off += k_q
                        # Compute SU = U_m @ S_res (nb x M) -> 0.08 ms!
                        SU = U_m @ S_res
                        t1 = 2.0 * (2.0 * float(np.sum(SU * V_m)) + float(np.sum((Q_m @ U_m) * SU)))
                        # Compute Gram blocks of Z = [U; V]:
                        UU = U_m @ U_m.T; UV = U_m @ V_m.T; VV = V_m @ V_m.T
                        # K @ (Z Z^T) = [[Q, I],[I, 0]] @ [[UU, UV],[UV.T, VV]] = [[Q@UU + UV.T, Q@UV + VV], [UU, UV]]
                        A11 = Q_m @ UU + UV.T
                        A12 = Q_m @ UV + VV
                        t2 = float(np.sum(A11 * A11.T) + 2.0 * np.sum(A12 * UU.T) + np.sum(UV * UV.T))
                        de2 = t1 + t2
                        if de2 < best_de2:
                            best_de2 = de2; best_m = m; best_dX = dX_list
                    if best_m != 0:
                        W_cur[a_arr, col] ^= best_m
                        W_sub_orig[:, col] ^= best_m
                        # Exact rank-nb update to P_cur, X_rc, S_res!
                        for r_i, b_idx, P_new_r, dX_r in best_dX:
                            X_old = X_rc[r_i]
                            S_res += X_old.T @ dX_r + dX_r.T @ X_old + dX_r.T @ dX_r
                            X_rc[r_i] = X_old + dX_r
                            P_cur[r_i, b_idx] = P_new_r
                        e2_sq += best_de2
                        acc += 1; total_acc += 1
        print(f"    [zeroT sweep {sw+1}/{n_sweeps}] accepted={acc:4d}, e2={1e3*math.sqrt(max(e2_sq,0.0)):.5f} mHa", flush=True)
        if acc == 0:
            break
    return W_cur, total_acc, 1e3 * math.sqrt(max(e2_sq, 0.0))

def write_cand_npz(dst_npz, W_words, w_np, W_np):
    u_all = decode_theta_rows(W_words)
    z_new = dict(z_base)
    z_new["angle_words"] = W_words.astype(z_base["angle_words"].dtype)
    z_new["U"] = np.ascontiguousarray(u_all[N:].reshape(R, B, N), dtype=np.float64)
    z_new["W"] = np.ascontiguousarray(w_np, dtype=np.float64)
    z_new["H2_I"] = np.ascontiguousarray(W_np + w_np.sum(axis=1), dtype=np.float64)
    if "offset_W" in z_new:
        z_new["offset_W"] = np.ascontiguousarray(W_np, dtype=np.float64)
    dr.write_npz(dst_npz, z_new)

best_verified = dict(tag="V91_baseline", score=V91_SCORE, res=base_res)
BEST_DIR = OUT / "best_verified_dfthcsos"
if BEST_DIR.exists(): shutil.rmtree(BEST_DIR)
shutil.copytree(BASE_DIR, BEST_DIR)
results = []

def save_summary():
    (OUT / "v91_zerot_c45_summary.json").write_text(json.dumps(dict(
        baseline_score=V91_SCORE, best_verified=best_verified, results=results, elapsed_s=round(time.time()-t0, 2)
    ), indent=2, default=str))

for C_target in [46, 45, 44, 43]:
    tag = f"V91_zeroT_C{C_target}"
    print(f"\n================ {tag} (C={C_target}) ================", flush=True)
    W_cur = W_v91.copy()
    w_cur, W_off_cur = svd_truncate_wW(w_v91, W_off_v91, C_target)
    st0 = eval_exact(W_cur, w_cur, W_off_cur)
    print(f"  [{tag}] init: e1={st0['error_1']*1e3:.4f}, e2={st0['error_2']*1e3:.4f} mHa, lam_eff={st0['lambda_eff']:.5f}", flush=True)
    if C_target < 46:
        w_cur, W_off_cur = optimize_wW_packed(W_cur, w_cur, W_off_cur, mode="pure_e2", max_evals=350)
        st1 = eval_exact(W_cur, w_cur, W_off_cur)
        print(f"  [{tag}] post-pure_e2 (frozen W): e1={st1['error_1']*1e3:.4f}, e2={st1['error_2']*1e3:.4f} mHa", flush=True)
    # Alternate zero-Toffoli bank sweeps + (w, W) L-BFGS!
    n_outer = 4 if C_target >= 45 else 6
    for ro in range(n_outer):
        W_cur, n_acc, e2_sw = greedy_zeroT_bank_sweep(W_cur, w_cur, W_off_cur, n_sweeps=6)
        w_cur, W_off_cur = optimize_wW_packed(W_cur, w_cur, W_off_cur, mode="feas" if e2_sw < 20.3 else "pure_e2", max_evals=450)
        st = eval_exact(W_cur, w_cur, W_off_cur)
        print(f"  [{tag} outer {ro+1}/{n_outer}] e1={st['error_1']*1e3:.4f}, e2={st['error_2']*1e3:.4f} mHa, lam_eff={st['lambda_eff']:.5f}, E_gap={st['E_gap']:.5f}", flush=True)
        if st["error_2"] * 1e3 < 19.65 and st["error_1"] * 1e3 < 19.95 and st["E_gap"] > 3.915:
            if C_target == 46 and ro >= 1: break
            if C_target < 46 and ro >= 1: break
    # Final feasibility pull if needed
    st = eval_exact(W_cur, w_cur, W_off_cur)
    if st["error_2"] * 1e3 <= 20.05 and (st["error_1"] * 1e3 > 19.95 or st["E_gap"] <= 3.915):
        w_cur, W_off_cur = optimize_wW_packed(W_cur, w_cur, W_off_cur, mode="feas", max_evals=600)
        st = eval_exact(W_cur, w_cur, W_off_cur)
        print(f"  [{tag} final feas] e1={st['error_1']*1e3:.4f}, e2={st['error_2']*1e3:.4f} mHa, lam_eff={st['lambda_eff']:.5f}, E_gap={st['E_gap']:.5f}", flush=True)

    rec = dict(tag=tag, C=C_target, pre_refit=st, words_changed=int((W_cur != W_v91).sum()))
    if st["error_2"] * 1e3 <= 20.02 and st["error_1"] * 1e3 <= 20.02 and st["E_gap"] > E_GAP_MIN:
        stage_dir = OUT / f"stage_{tag}"
        if stage_dir.exists(): shutil.rmtree(stage_dir)
        emit_patched_loaders(W_cur, stage_dir)
        write_cand_npz(stage_dir / "submission.npz", W_cur, w_cur, W_off_cur)
        refit_b = OUT / f"refitB_{tag}"
        if refit_b.exists(): shutil.rmtree(refit_b)
        print(f"  [{tag}] Running dfthc_refit arm=B (rounds=12, max_evals=1200)...", flush=True)
        try:
            rep_b = dr.run(
                stage_dir, refit_b, verifier_dir=str(VERIF_DIR),
                kickmix_dir=str(KM_DIR) if KM_DIR else None,
                arm="B", rounds=12, max_evals=1200, kick_rounds=3,
                e2t=19.99985, gap_margin=1e-7, threads=4, gauge_procs=4, verify_after=False,
            )
            rec["refit_B"] = rep_b.get("after")
            print(f"  [{tag}] arm=B after={rep_b.get('after')} passes={rep_b.get('after_passes')}", flush=True)
            cand_dir = refit_b / "dfthcsos"
            if rep_b.get("after_passes"):
                refit_a = OUT / f"refitA_{tag}"
                if refit_a.exists(): shutil.rmtree(refit_a)
                rep_a = dr.run(
                    cand_dir, refit_a, verifier_dir=str(VERIF_DIR),
                    kickmix_dir=str(KM_DIR) if KM_DIR else None,
                    arm="A", rounds=8, max_evals=800, kick_rounds=3,
                    e2t=19.99985, gap_margin=1e-7, threads=4, gauge_procs=4, verify_after=False,
                )
                rec["refit_A"] = rep_a.get("after")
                print(f"  [{tag}] arm=A after={rep_a.get('after')} passes={rep_a.get('after_passes')}", flush=True)
                if rep_a.get("after_passes"):
                    cand_dir = refit_a / "dfthcsos"
            vres = official_verify(cand_dir)
            rec["official"] = vres
            sc = vres.get("score")
            delta = None if sc is None else float(sc) - V91_SCORE
            print(f"  *** OFFICIAL VERIFY [{tag}]: status={vres.get('status')} score={sc} delta={delta} "
                  f"lam_eff={vres.get('lambda_eff')} T={vres.get('toffoli_count')} Q={vres.get('num_qubits')} ***", flush=True)
            if vres.get("status") == "PASS" and sc is not None and float(sc) < float(best_verified["score"]):
                best_verified = dict(tag=tag, C=C_target, score=float(sc), delta=delta, res=vres)
                if BEST_DIR.exists(): shutil.rmtree(BEST_DIR)
                shutil.copytree(cand_dir, BEST_DIR)
                print(f"  >>> NEW BEST VERIFIED PASS: {tag} score={float(sc):,.2f} (delta={delta:+,.2f}) <<<", flush=True)
        except Exception as e:
            print(f"  [{tag}] refit/verify error: {e}", flush=True)
            traceback.print_exc()
            rec["error"] = str(e)
    else:
        rec["status"] = "infeasible"
    results.append(rec)
    save_summary()

print(f"\nALL DONE in {time.time()-t0:.1f}s! Best verified: {best_verified['tag']} score={best_verified['score']:,.2f}", flush=True)
'''

kdir = EXP / "kaggle_v91_zerot_c45"
kdir.mkdir(parents=True, exist_ok=True)
header = f"B64_REFIT = {b64_refit!r}\nB64_GAUGE = {b64_gauge!r}\nB64_LIFT = {b64_lift!r}\n\n"
kpath = kdir / "run_v91_zerot_c45.py"
# Put header after imports
body_parts = BODY.split('t0 = time.time()\n', 1)
full_src = body_parts[0] + 't0 = time.time()\n' + header + body_parts[1]
kpath.write_text(full_src)
py_compile.compile(str(kpath), doraise=True)
meta = {
    "id": "jiyujia/qcc-chem-v91-zerot-c45-20261201",
    "title": "qcc-chem-v91-zerot-c45-20261201",
    "code_file": "run_v91_zerot_c45.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["jiyujia/qcc-chem-v91-prune-c-20261201"],
}
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print(f"Built & compile-checked {kpath} ({kpath.stat().st_size:,} bytes)!")
