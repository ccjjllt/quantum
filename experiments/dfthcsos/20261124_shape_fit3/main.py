"""Chem shape fit1: (9,127,45/44/42) quantized feasibility + brot=6 one-body test.

All heavy work runs on Kaggle CPU. Outputs: summary.json + candidate npz in /kaggle/working.
"""
import hashlib
import json
import math
import os
import sys
import time
import types
import traceback
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

T0 = time.time()
input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402,F401
from dfthcsos import verify as dfv  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402
from dfthcsos.scoreinfra.reference import (  # noqa: E402
    UPPER_ENERGY, check_fcidump, load_fixed_shifts, load_reference)

EXPECTED_ZIP_SHA = "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"
zip_path = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
with zip_path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED_ZIP_SHA
with zipfile.ZipFile(zip_path) as zf:
    for m in zf.namelist():
        if m.startswith("dfthcsos/"):
            zf.extract(m, "/tmp/v4_extract")
df_dir = Path("/tmp/v4_extract/dfthcsos")
npz_path = df_dir / "submission.npz"

z0 = np.load(npz_path, allow_pickle=False)
U0 = np.asarray(z0["U"], np.float64)
w0 = np.asarray(z0["W"], np.float64)
H2_I0 = np.asarray(z0["H2_I"], np.float64)
W0 = H2_I0 - w0.sum(axis=1)
edges0 = np.asarray(z0["tree_edges"], np.int64)
words0 = np.asarray(z0["angle_words"], np.int64)
R0, B0, C0 = w0.shape
N = U0.shape[2]
print(f"baseline shape {(R0, B0, C0)} N={N} words {words0.shape}", flush=True)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
print(f"JAX {jax.__version__} {jax.devices()}", flush=True)

msrc_dir = next(input_root.rglob("onebody_quant.py")).parent
dfthcsos_dir = verifiers_dir / "dfthcsos"

paths_shim = types.ModuleType("paths")
paths_shim.FCIDUMP = dfthcsos_dir / "FeMoCo76o113e.fcidump"
paths_shim.SHIFTS = dfthcsos_dir / "FeMoCo76o113e.fixed_shifts.npz"
paths_shim.BASELINE = npz_path
paths_shim.UPPER_ENERGY = UPPER_ENERGY
paths_shim.FLOORS = {"lambda_floor": 49.0, "sos_gap_floor": 3.914898}
paths_shim.KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")
sys.modules["paths"] = paths_shim


def _levels(edges):
    runs, current, used = [], [], set()
    for t, (p, q) in enumerate(edges):
        if p in used or q in used:
            runs.append(np.array(current))
            current, used = [], set()
        current.append(t)
        used.update((int(p), int(q)))
    return runs + [np.array(current)]


LEVELS0 = _levels(edges0)
print(f"edge levels: {[len(l) for l in LEVELS0]}", flush=True)


def jax_decode(theta, edges, n, levels=None):
    levels = _levels(edges) if levels is None else levels
    c, s = jnp.cos(jnp.pi * theta), jnp.sin(jnp.pi * theta)
    u = jnp.zeros((theta.shape[0], n), theta.dtype).at[:, 0].set(1.0)
    for ts in levels:
        p, q = edges[ts, 0], edges[ts, 1]
        up, uq = u[:, p], u[:, q]
        u = u.at[:, p].set(c[:, ts] * up - s[:, ts] * uq).at[:, q].set(s[:, ts] * up + c[:, ts] * uq)
    return u


quantize_shim = types.ModuleType("quantize")
quantize_shim.decode = jax_decode
quantize_shim.levels = _levels
sys.modules["quantize"] = quantize_shim

sys.path.insert(2, str(msrc_dir))
import encode  # noqa: E402
import onebody  # noqa: E402
import onebody_quant  # noqa: E402
import refine  # noqa: E402

# ---------------------------------------------------------------- problem tensors
ref = load_reference(check_fcidump())
shifts = load_fixed_shifts()
S = np.asarray(dm.symmetric_from_lower(shifts["Hsym_lower"], N), np.float64)
beta_1 = float(shifts["H1_I"]) - 0.5 * float(np.trace(S))
eta = int(ref["electrons"])
h1_base = np.asarray(ref["h1_thc"], np.float64) - 0.5 * eta * S + beta_1 * np.eye(N)
energy_base = float(UPPER_ENERGY - ref["ecore"] + eta * beta_1)

i_idx, j_idx = np.tril_indices(N)
m_mult = np.where(i_idx == j_idx, 1.0, np.sqrt(2.0))
t = np.asarray(ref["tei"], np.float64).copy()
d = np.arange(N)
t[:, :, d, d] += 0.5 * S[:, :, None]
t[d, d, :, :] += 0.5 * S[None, :, :]
T_pack = t.reshape(N * N, N * N)[np.ix_(i_idx * N + j_idx, i_idx * N + j_idx)]
Tw_np = m_mult[:, None] * T_pack * m_mult[None, :]
T2 = float(np.sum(Tw_np ** 2))
del t, T_pack
P = len(i_idx)

Tw_j = jnp.asarray(Tw_np, dtype=jnp.float64)
m_j = jnp.asarray(m_mult, dtype=jnp.float64)
ii_j = jnp.asarray(i_idx, dtype=jnp.int32)
jj_j = jnp.asarray(j_idx, dtype=jnp.int32)


@jax.custom_vjp
def e2_sq_from_A(A):
    G = A @ A.T
    ATw = A @ Tw_j
    return jnp.sum(G * G) - 2.0 * jnp.sum(A * ATw) + T2


def _fwd(A):
    G = A @ A.T
    ATw = A @ Tw_j
    return jnp.sum(G * G) - 2.0 * jnp.sum(A * ATw) + T2, (A, G, ATw)


def _bwd(res, g):
    A, G, ATw = res
    return (g * 4.0 * (G @ A - ATw),)


e2_sq_from_A.defvjp(_fwd, _bwd)


def eval_e2_np(U, w):
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    pairs = (u[:, :, i_idx] * u[:, :, j_idx]) * m_mult[None, None, :]
    A = np.einsum("rbc,rbp->rcp", w, pairs).reshape(-1, P)
    return float(np.linalg.norm(A.T @ A - Tw_np))


@jax.jit
def jit_e2_from_Uw(U, w):
    u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
    pairs = (u[:, :, ii_j] * u[:, :, jj_j]) * m_j[None, None, :]
    A = jnp.einsum("rbc,rbp->rcp", w, pairs).reshape(-1, P)
    return jnp.sqrt(jnp.maximum(e2_sq_from_A(A), 1e-30))


e2_base = eval_e2_np(U0, w0)
e2_jit = float(jit_e2_from_Uw(jnp.asarray(U0), jnp.asarray(w0)))
print(f"baseline e2 np={1e3*e2_base:.6f} jax={1e3*e2_jit:.6f} mHa", flush=True)
assert abs(e2_base - e2_jit) < 1e-8

SUMMARY = {"elapsed_s": None, "baseline_e2_mHa": round(1e3 * e2_base, 6)}


def dump():
    SUMMARY["elapsed_s"] = round(time.time() - T0, 1)
    with open("/kaggle/working/summary.json", "w") as f:
        json.dump(SUMMARY, f, indent=2)
    print("wrote summary", flush=True)


# ---------------------------------------------------------------- fast w-only refit
def fast_refit_w_only(U, w_init, iters=400):
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    R, B, C = w_init.shape
    pairs = (u[:, :, i_idx] * u[:, :, j_idx]) * m_mult[None, None, :]
    flat_u = u.reshape(R * B, N)
    K4 = jnp.asarray(((flat_u @ flat_u.T) ** 2).reshape(R, B, R, B), dtype=jnp.float64)
    flat_p = pairs.reshape(R * B, -1)
    TP = Tw_np @ flat_p.T
    Qb = np.stack([flat_p[r * B:(r + 1) * B] @ TP[:, r * B:(r + 1) * B] for r in range(R)])
    Qb = jnp.asarray(0.5 * (Qb + Qb.swapaxes(1, 2)), dtype=jnp.float64)
    sc = max(float(np.std(w_init)), 1e-6)

    @jax.jit
    def vg(y):
        def loss(y_in):
            w = y_in.reshape(R, B, C) * sc
            V = jnp.einsum("rbsd,sdk->rbsk", K4, w)
            G = jnp.einsum("rbc,rbsk->rcsk", w, V)
            return jnp.sum(G * G) - 2.0 * jnp.einsum("rbc,rbd,rdc->", w, Qb, w) + T2
        return jax.value_and_grad(loss)(y)

    y0 = jnp.asarray((w_init / sc).ravel(), dtype=jnp.float64)
    _ = vg(y0)

    def fun(y_np):
        v, g = vg(jnp.asarray(y_np))
        return float(v), np.asarray(g, dtype=np.float64)

    res = minimize(fun, np.asarray(y0), jac=True, method="L-BFGS-B",
                   options={"maxiter": iters, "maxcor": 30, "ftol": 1e-16, "gtol": 1e-13})
    w_opt = res.x.reshape(R, B, C) * sc
    return w_opt, eval_e2_np(U, w_opt)


# ---------------------------------------------------------------- continuous (U,w) fit
class Budget(Exception):
    pass


def fit_continuous(U_init, w_init, max_iters=600, max_sec=400.0):
    R, B, N_ = U_init.shape
    C = w_init.shape[2]
    n_u = U_init.size
    sc_w = max(float(np.std(w_init)), 1e-4)

    @jax.jit
    def vg(params):
        U_p, w_sc = params

        def obj(pp):
            Uu, ww = pp
            w_p = ww * sc_w
            u = Uu / jnp.linalg.norm(Uu, axis=2, keepdims=True)
            pairs = (u[:, :, ii_j] * u[:, :, jj_j]) * m_j[None, None, :]
            A = jnp.einsum("rbc,rbp->rcp", w_p, pairs).reshape(-1, P)
            return jnp.sqrt(jnp.maximum(e2_sq_from_A(A), 1e-30))
        return jax.value_and_grad(obj)(params)

    x0 = np.concatenate([U_init.ravel(), (w_init / sc_w).ravel()])
    p0 = (jnp.asarray(U_init, dtype=jnp.float64), jnp.asarray(w_init / sc_w, dtype=jnp.float64))
    _ = vg(p0)
    t_s = time.time()
    best = {"e2": float("inf"), "U": U_init.copy(), "w": w_init.copy()}
    cnt = [0]
    hist = []

    def fun(x_np):
        U_np = x_np[:n_u].reshape(R, B, N_)
        w_sc = x_np[n_u:].reshape(R, B, C)
        v, (gU, gw) = vg((jnp.asarray(U_np), jnp.asarray(w_sc)))
        cnt[0] += 1
        if cnt[0] % 50 == 0 or time.time() - t_s > max_sec:
            e = eval_e2_np(U_np, w_sc * sc_w)
            if e < best["e2"]:
                best.update(e2=e, U=U_np.copy(), w=(w_sc * sc_w).copy())
            if cnt[0] % 50 == 0:
                hist.append({"it": cnt[0], "e2_mHa": round(1e3 * e, 4), "s": round(time.time() - t_s, 1)})
                print(f"    it {cnt[0]:4d}: e2={1e3*e:.4f} mHa ({time.time()-t_s:.0f}s)", flush=True)
        if time.time() - t_s > max_sec:
            raise Budget
        return float(v), np.concatenate([np.asarray(gU, np.float64).ravel(), np.asarray(gw, np.float64).ravel()])

    try:
        res = minimize(fun, x0, jac=True, method="L-BFGS-B",
                       options={"maxiter": max_iters, "maxfun": 2 * max_iters, "maxcor": 30,
                                "ftol": 1e-15, "gtol": 1e-11})
        U_end = res.x[:n_u].reshape(R, B, N_)
        w_end = res.x[n_u:].reshape(R, B, C) * sc_w
        e = eval_e2_np(U_end, w_end)
        if e < best["e2"]:
            best.update(e2=e, U=U_end, w=w_end)
    except Budget:
        print(f"    wall budget {max_sec:.0f}s hit at {cnt[0]} evals", flush=True)
    sec = round(time.time() - t_s, 1)
    print(f"  continuous: {1e3*best['e2']:.4f} mHa in {sec}s ({cnt[0]} evals)", flush=True)
    return best["U"], best["w"], best["e2"], hist, sec, cnt[0]


# ---------------------------------------------------------------- word helpers
def np_decode(words, edges, brot):
    return encode.decode(np.asarray(words, np.int64) % (1 << brot), edges, brot)


def e2_words(words, w, edges, brot=7):
    return eval_e2_np(np_decode(words, edges, brot).reshape(w.shape[0], w.shape[1], N), w)


def _e2_grad_th(th, w):
    def f(th_in):
        u = jax_decode(th_in, edges0, N, LEVELS0)
        u = u / jnp.linalg.norm(u, axis=1, keepdims=True)
        pairs = (u[:, ii_j] * u[:, jj_j]) * m_j[None, :]
        A = jnp.einsum("rbc,rbp->rcp", w, pairs.reshape(w.shape[0], w.shape[1], P)).reshape(-1, P)
        return jnp.sqrt(jnp.maximum(e2_sq_from_A(A), 1e-30))
    return jax.value_and_grad(f)(th)


e2_grad_th = jax.jit(_e2_grad_th)


def discrete_refine(k, w, edges, brot=7, rounds=6, budget_s=300):
    """k: int words (M, N-1) signed gauge; w: current weights. Batch gradient flips + w refit."""
    scale = float(1 << (brot - 1))
    lo, hi = -(1 << (brot - 2)), (1 << (brot - 2)) - 1
    t_s = time.time()
    best_k = np.asarray(k, np.int64).copy()
    best_w = np.asarray(w, np.float64).copy()
    best_e = e2_words(best_k % (1 << brot), best_w, edges, brot)
    print(f"    start words e2={1e3*best_e:.4f} mHa", flush=True)
    for rnd in range(rounds):
        if time.time() - t_s > budget_s:
            print("    discrete budget hit", flush=True)
            break
        _, g = e2_grad_th(jnp.asarray(best_k / scale), jnp.asarray(best_w))
        g = np.asarray(g, np.float64)
        order = np.argsort(-np.abs(g), axis=None)
        cand_best = None
        for n in (16, 64, 256, 1024):
            flat = best_k.ravel().copy()
            pick = order[:n]
            step = -np.sign(g.ravel()[pick]).astype(np.int64)
            flat[pick] = np.clip(flat[pick] + step, lo, hi)
            cand = flat.reshape(best_k.shape)
            if np.array_equal(cand, best_k):
                continue
            e = e2_words(cand % (1 << brot), best_w, edges, brot)
            if cand_best is None or e < cand_best[0]:
                cand_best = (e, cand)
        if cand_best is None or cand_best[0] >= best_e - 1e-12:
            print(f"    round {rnd}: no improving batch (best {1e3*cand_best[0]:.4f})", flush=True)
            break
        best_e, best_k = cand_best
        print(f"    round {rnd}: batch n={n} -> {1e3*best_e:.4f} mHa", flush=True)
        best_w, e_w = fast_refit_w_only(np_decode(best_k, edges, brot).reshape(
            best_w.shape[0], best_w.shape[1], N), best_w, iters=250)
        if e_w < best_e:
            best_e = e_w
        print(f"      after w refit: {1e3*e_w:.4f} mHa", flush=True)
    return best_k % (1 << brot), best_w, best_e


def shape_heur(R, B, C, brot):
    sf = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    t_heur = int(sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations())
    q_p = sf.outer_state_prep_qubit_cost()["persistent"] + sf.inner_state_prep_qubit_cost()["persistent"] + 5 * brot
    q_t = max(sf.outer_state_prep_qubit_cost()["temporary"], sf.inner_state_prep_qubit_cost()["temporary"])
    return t_heur, int(q_p + q_t)


def assemble_official(words2, w, edges, brot=7, kicks=10):
    R, B, C = w.shape
    u_q = np_decode(words2, edges, brot).reshape(R, B, N)
    p = refine.Problem(u_q, w, ref, S, beta_1)
    W = refine.optimize_offsets(p, -p.sum_w, margin=0.002, maxiter=400)
    best = None
    for rnd in range(2):
        w_r, W = refine.rotate_columns(w, W, sweeps=2, seed=rnd, hops=6)
        p = refine.Problem(u_q, w_r, ref, S, beta_1)
        W = refine.optimize_offsets(p, W, margin=0.002, maxiter=600)
        one = onebody.refresh(p.h1(W), edges, brot, kicks=kicks)
        data = {
            "U": u_q,
            "W": w_r,
            "H2_I": W + w_r.sum(axis=1),
            "H1_I": np.asarray(shifts["H1_I"]),
            "Hsym_lower": np.asarray(shifts["Hsym_lower"]),
            "tree_edges": edges,
            "angle_words": np.vstack([one, words2 % (1 << brot)]),
        }
        m = refine.official(data, brot)
        ok = (m["error_1"] <= 0.020 and m["error_2"] <= 0.020
              and m["E_gap"] > 3.914898 and m["Lambda"] > 49.0)
        print(f"    assemble round {rnd}: e1={1e3*m['error_1']:.4f} e2={1e3*m['error_2']:.4f} mHa "
              f"Lam={m['Lambda']:.5f} gap={m['E_gap']:.9f} l_eff={m['lambda_eff']:.7f} ok={ok}", flush=True)
        if best is None or (ok and not best[2]) or (ok == best[2] and m["lambda_eff"] < best[1]["lambda_eff"]):
            best = (data, m, ok)
    return best


def report_shape(name, data, m, ok, brot=7):
    R, B, C = data["W"].shape
    th, Q = shape_heur(R, B, C, brot)
    rec = {"shape": [R, B, C, brot], "ok": bool(ok), "t_heur": th, "q_heur": Q,
           "e1_mHa": round(1e3 * m["error_1"], 5), "e2_mHa": round(1e3 * m["error_2"], 5),
           "Lambda": round(m["Lambda"], 7), "E_gap": round(m["E_gap"], 9),
           "lambda_eff": round(m["lambda_eff"], 8),
           # ANGLES: baseline 6714 for 15 circuits (address width unchanged by C)
           "proj_cost_base_angles": round(m["lambda_eff"] * (th + 6714) * Q, 2)}
    print(f"  REPORT {name}: {rec}", flush=True)
    return rec



# ================================================================ discrete descent from the shipped words
def discrete_descent(k0, w0_, edges, brot=7, rounds=14, budget_s=600, tag=""):
    """k0: signed int words (M, N-1) in [-2**(brot-2), 2**(brot-2)); w0_: weights.
    Batch gradient flips with tabu, exact e2 evaluation, w refit after each accepted batch."""
    scale = float(1 << (brot - 1))
    lo, hi = -(1 << (brot - 2)), (1 << (brot - 2)) - 1
    tt = time.time()
    best_k = np.asarray(k0, np.int64).copy()
    best_w = np.asarray(w0_, np.float64).copy()
    best_e = e2_words(best_k % (1 << brot), best_w, edges, brot)
    print(f"  [{tag}] start e2={1e3*best_e:.4f} mHa", flush=True)
    tabu = np.zeros(best_k.size, np.int64)
    for rnd in range(rounds):
        if time.time() - tt > budget_s:
            print(f"  [{tag}] budget hit at round {rnd}", flush=True)
            break
        _, g = e2_grad_th(jnp.asarray(best_k / scale), jnp.asarray(best_w))
        g = np.asarray(g, np.float64).ravel()
        score = np.abs(g).copy()
        score[tabu > 0] = -np.inf
        order = np.argsort(-score)
        best_cand = None
        for n in (32, 128, 512, 2048, 6000):
            flat = best_k.ravel().copy()
            pick = order[:n]
            step = -np.sign(g[pick]).astype(np.int64)
            flat[pick] = np.clip(flat[pick] + step, lo, hi)
            cand = flat.reshape(best_k.shape)
            if np.array_equal(cand, best_k):
                continue
            e = e2_words(cand % (1 << brot), best_w, edges, brot)
            if best_cand is None or e < best_cand[0]:
                best_cand = (e, cand, pick)
        if best_cand is None or best_cand[0] >= best_e - 1e-12:
            print(f"  [{tag}] round {rnd}: no improving batch", flush=True)
            break
        best_e, best_k = best_cand[0], best_cand[1]
        tabu = np.maximum(tabu - 1, 0)
        tabu[best_cand[2]] = 2
        best_w, e_w = fast_refit_w_only(np_decode(best_k, edges, brot).reshape(
            best_w.shape[0], best_w.shape[1], N), best_w, iters=300)
        if e_w < best_e:
            best_e = e_w
        print(f"  [{tag}] round {rnd}: n={n} -> {1e3*best_cand[0]:.4f}, w-refit {1e3*e_w:.4f} mHa "
              f"({time.time()-tt:.0f}s)", flush=True)
    return best_k % (1 << brot), best_w, best_e


def trunc_w(C):
    u0n = U0 / np.linalg.norm(U0, axis=2, keepdims=True)
    pairs0 = (u0n[:, :, i_idx] * u0n[:, :, j_idx]) * m_mult[None, None, :]
    A0 = np.einsum("rbc,rbp->rcp", w0, pairs0)
    w_tr = np.zeros((R0, B0, C))
    for r in range(R0):
        G = A0[r] @ A0[r].T
        ev, evec = np.linalg.eigh(G)
        w_tr[r] = w0[r] @ evec[:, np.argsort(-ev)[:C]]
    return w_tr


# ================================================================ run
BROT = 7
k_words0 = np.where(words0[N:] > 31, words0[N:] - 128, words0[N:]).astype(np.int64)
print(f"shipped two-body words: {k_words0.shape}, range [{k_words0.min()},{k_words0.max()}]", flush=True)
rec = {}
for C, budget, tag in ((45, 620, "c45"), (44, 420, "c44")):
    if time.time() - T0 > 2300:
        print(f"skipping C={C} (time)", flush=True)
        break
    try:
        print(f"\n===== discrete descent from shipped words, C={C} =====", flush=True)
        w_ref, e_ref = fast_refit_w_only(U0, trunc_w(C), iters=500)
        print(f"  [{tag}] C={C} w-only refit from U0: {1e3*e_ref:.4f} mHa", flush=True)
        k2, w2, e2d = discrete_descent(k_words0, w_ref, edges0, 7, rounds=16, budget_s=budget, tag=tag)
        words2 = onebody.signed_gauge(k2 % 128, edges0, 7)
        rec[tag] = {"C": C, "e2_start_mHa": round(1e3 * e_ref, 4), "e2_descent_mHa": round(1e3 * e2d, 4)}
        print(f"  [{tag}] final discrete e2 = {1e3*e2d:.4f} mHa", flush=True)
        SUMMARY.update(rec)
        dump()
        if e2d < 0.0208:
            data, m, ok = assemble_official(words2, w2, edges0, 7, kicks=14)
            rec[tag]["official"] = report_shape(tag, data, m, ok)
            np.savez(f"/kaggle/working/shape_{tag}_quant.npz", **data)
            SUMMARY.update(rec)
            dump()
    except Exception:
        rec[tag + "_err"] = traceback.format_exc()
        SUMMARY.update(rec)
        dump()

SUMMARY["done"] = True
dump()
print("ALL DONE", flush=True)
