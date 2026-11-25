"""Turn 3 follow-up (k2): (1) the achievable dead-word count at the gate, (2) a stronger
verified packing.

(1) bisects the number of pruned tiny-amplitude words n (smallest amplitudes first) and
    measures the EXACT official e2, so we know the maximum dead-word count that still
    passes e1,e2 <= 20 mHa.
(2) re-runs the local hill-climb packing (sum of cell-count^4, seeded) and verifies the
    official metrics are unchanged to machine precision.
"""
import json, math, sys, time, traceback, types
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

T0 = time.time()
WORK = Path("/kaggle/working")
SUMMARY = {}


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def dump():
    SUMMARY["elapsed_s"] = round(time.time() - T0, 1)
    json.dump(SUMMARY, open(WORK / "summary.json", "w"), indent=2)


input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
sys.path.insert(0, str(verifiers_dir.parent / "kickmix"))
sys.path.insert(1, str(verifiers_dir))
import kickmix as km  # noqa: E402,F401
from dfthcsos import verify as dfv  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402
msrc_dir = next(input_root.rglob("onebody_quant.py")).parent
_df = verifiers_dir / "dfthcsos"
shim = types.ModuleType("paths")
shim.FCIDUMP = _df / "FeMoCo76o113e.fcidump"
shim.SHIFTS = _df / "FeMoCo76o113e.fixed_shifts.npz"
shim.BASELINE = _df / "submission.npz"
shim.UPPER_ENERGY = -22140.27335
shim.FLOORS = {"lambda_floor": 49.0, "sos_gap_floor": 3.914898}
shim.KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")
sys.modules["paths"] = shim
_stub = types.ModuleType("dfthc")
_sga = types.ModuleType("dfthc.df_thc_sga")
_trn = types.ModuleType("dfthc.train_df_thc_sga"); _trn.Initialize = lambda *a, **k: None
_stub.df_thc_sga, _stub.train_df_thc_sga = _sga, _trn
sys.modules.setdefault("dfthc", _stub)
sys.modules.setdefault("dfthc.df_thc_sga", _sga)
sys.modules.setdefault("dfthc.train_df_thc_sga", _trn)
sys.path.insert(2, str(msrc_dir))
import encode  # noqa: E402
import onebody  # noqa: E402
import refine  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
jax.config.update("jax_enable_x64", True)

BASE = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
import zipfile
with zipfile.ZipFile(BASE) as z:
    for m in z.namelist():
        if m.startswith("dfthcsos/"):
            z.extract(m, "/tmp/base")
bz = np.load("/tmp/base/dfthcsos/submission.npz", allow_pickle=False)
U0 = np.asarray(bz["U"], np.float64); w0 = np.asarray(bz["W"], np.float64)
H2_0 = np.asarray(bz["H2_I"], np.float64); words0 = np.asarray(bz["angle_words"], np.int64)
edges = np.asarray(bz["tree_edges"], np.int64)
R, B, N = U0.shape; C = w0.shape[2]; BROT = 7; SCALE = 64.0
inp = dfv.load_inputs({k: np.asarray(bz[k]) for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower")})
ref, S, beta_1 = inp.ref, np.asarray(inp.S, np.float64), float(inp.beta_1)
tei = np.asarray(ref["tei"], np.float64)
ii, jj = np.tril_indices(N)
mm = np.where(ii == jj, 1.0, math.sqrt(2.0))
P = len(ii)
tt = tei.copy(); dg = np.arange(N)
tt[:, :, dg, dg] += 0.5 * S[:, :, None]; tt[dg, dg, :, :] += 0.5 * S[None, :, :]
T_pack = tt.reshape(N * N, N * N)[np.ix_(ii * N + jj, ii * N + jj)]
Tw = mm[:, None] * T_pack * mm[None, :]
T2 = float(np.sum(Tw ** 2)); del tt, T_pack
log(f"loaded; ||Tw||={np.sqrt(T2):.4f}")


def decode_amp(words):
    a = np.asarray(words, np.float64) / SCALE
    v = np.zeros((a.shape[0], N)); v[:, 0] = 1.0
    amp = np.zeros((a.shape[0], len(edges)))
    for t, (p, q) in enumerate(edges):
        p, q = int(p), int(q)
        amp[:, t] = np.hypot(v[:, p], v[:, q])
        th = np.pi * a[:, t]; c, s = np.cos(th), np.sin(th)
        vp, vq = v[:, p].copy(), v[:, q].copy()
        v[:, p] = c * vp - s * vq; v[:, q] = s * vp + c * vq
    return v, amp


def pair_A(V, w):
    u = V[N:].reshape(R, B, N)
    u = u / np.linalg.norm(u, axis=2, keepdims=True)
    pr = (u[:, :, ii] * u[:, :, jj]) * mm[None, None, :]
    return np.einsum("rbc,rbp->rcp", w, pr).reshape(R * C, -1)


def official(words, w, W):
    d = {"U": encode.decode(words, edges, BROT)[N:].reshape(R, B, N), "W": w,
         "H2_I": W + w.sum(axis=1), "H1_I": np.asarray(bz["H1_I"]),
         "Hsym_lower": np.asarray(bz["Hsym_lower"]), "tree_edges": edges, "angle_words": words}
    m = refine.official(d, BROT)
    ok = (m["error_1"] <= 0.020 and m["error_2"] <= 0.020 and m["E_gap"] > 3.914898
          and m["Lambda"] > 49.0 and m["lambda_eff"] <= 47.0)
    return d, m, bool(ok)


V0, A0 = decode_amp(words0)
Wup0 = H2_0 - w0.sum(1)
d0, m0, ok0 = official(words0, w0, Wup0)
log("BASE " + json.dumps({k: round(v, 9) for k, v in m0.items()}) + f" ok={ok0}")
SUMMARY["base"] = {k: m0[k] for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")}

# ---------------------------------------------------------------- (1) n-bisection
cand = np.flatnonzero((A0 < 0.003).ravel())
cand = cand[cand // (N - 1) >= N]                      # two-body rows only
order = cand[np.argsort(A0.ravel()[cand])]             # smallest amplitude first
log(f"candidate pool (amp<0.003, two-body): {len(order)}")
curve = []
for n in (50, 100, 200, 400, 800, 1600, 3200, len(order)):
    w2 = words0.copy()
    flat = w2.ravel()
    flat[order[:n]] = 0
    w2 = flat.reshape(w2.shape)
    V1, A1 = decode_amp(w2)
    A_ = pair_A(V1, w0)
    e2 = float(np.linalg.norm(A_.T @ A_ - Tw))
    dead = int((A1[N:] == 0).sum())
    # refreshed one-body + offsets (the shipped one-body words break as soon as X moves)
    p = refine.Problem(V1[N:].reshape(R, B, N), w0, ref, S, beta_1)
    W = refine.optimize_offsets(p, -p.sum_w, margin=0.002, maxiter=400)
    one = onebody.refresh(p.h1(W), edges, BROT, kicks=10)
    dC, mC, okC = official(np.vstack([one, w2[N:]]), w0, W)
    rec = {"n": int(n), "e2_pairs_mHa": round(1e3 * e2, 3), "dead_2body": dead,
           "e1_mHa": round(1e3 * mC["error_1"], 4), "e2_mHa": round(1e3 * mC["error_2"], 4),
           "lambda_eff": mC["lambda_eff"], "ok": okC}
    curve.append(rec)
    log(f"n={n:6d}: dead {dead:5d} e2(pair) {1e3*e2:8.3f} mHa | official e1 {1e3*mC['error_1']:.3f} "
        f"e2 {1e3*mC['error_2']:.3f} leff {mC['lambda_eff']:.6f} ok={okC}")
    if okC:
        np.savez(WORK / f"submission_n{n}.npz", **dC)
        np.save(WORK / f"dead_mask_n{n}.npy", A1 == 0)
    dump()
SUMMARY["n_curve"] = curve

# ---------------------------------------------------------------- (2) improved packing
def pack_hill(dead2, p=4, swaps=20000, seed=0):
    d = dead2.copy(); order = np.arange(d.shape[0])
    blk = (N + order) // 16; nc = blk.max() + 1
    M = np.zeros((nc, d.shape[1]), np.int64); np.add.at(M, blk, d)
    rng = np.random.default_rng(seed)
    for it in range(swaps):
        r = rng.integers(0, R)
        i = r * B + rng.integers(0, B); j = r * B + rng.integers(0, B)
        if i == j:
            continue
        bi, bj = blk[i], blk[j]
        if bi == bj:
            continue
        di, dj = d[i], d[j]
        na, nb = M[bi] - di + dj, M[bj] - dj + di
        delta = float((na.astype(float) ** p).sum() + (nb.astype(float) ** p).sum()
                      - (M[bi].astype(float) ** p).sum() - (M[bj].astype(float) ** p).sum())
        if delta > 0:
            M[bi], M[bj] = na, nb
            d[[i, j]] = d[[j, i]]
            order[[i, j]] = order[[j, i]]
    cap = np.array([(blk == b).sum() for b in range(nc)])
    full = int(((M == cap[:, None]) & (cap[:, None] > 0)).sum())
    conc = int((M >= 8).sum())
    return order, {"score_p4": float((M.astype(float) ** 4).sum()), "full_cells": full,
                   "cells_ge8": conc, "max_cell": int(M.max()), "cells": int(nc)}


try:
    if curve:
        bestn = min(curve, key=lambda r: r["e2_mHa"])
    dead2 = (A0[N:] == 0)
    order, st = pack_hill(dead2)
    pw = words0.copy(); pw[N:] = words0[N:][order]
    pU = U0.reshape(R * B, N)[order].reshape(R, B, N)
    pW = w0.reshape(R * B, C)[order].reshape(R, B, C)
    dP, mP, okP = official(pw, pW, Wup0)
    dm = max(abs(mP[k] - m0[k]) for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff"))
    log(f"PACK v2 {st} | max|dmetric| {dm:.3e} lambda_eff {mP['lambda_eff']:.12f} ok={okP}")
    SUMMARY["pack_v2"] = {"stats": st, "max_abs_metric_diff": float(dm), "ok": okP,
                          "lambda_eff": mP["lambda_eff"]}
    np.savez(WORK / "submission_packed_base.npz", **dP, perm=order)
    np.save(WORK / "dead_mask_base.npy", A0 == 0)
except Exception:
    SUMMARY["pack_v2_error"] = traceback.format_exc()[-1200:]
    log("pack v2 failed:", traceback.format_exc()[-700:])

SUMMARY["done"] = True
dump()
log("ALL DONE")
