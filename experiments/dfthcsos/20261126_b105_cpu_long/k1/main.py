"""Turn 6 — (9,105,46) sel=10 shape, long Kaggle-CPU run (11.0 h).

Same trainer and SVD-merge warm start as 20261126_shape_budget/k1 (which measured seed
876.5 mHa -> 27.89 mHa in 6,250 evals at 2.5 ev/s), but:
  * source table = goodpjw2008 v23 (`...lb-33-25733`),
  * kappa = 0 (pure continuous e2),
  * 11.0 h wall budget,
  * best-so-far checkpointing every 30 min via nonlocal_pack[0] (the train_a100.py logic),
    and `v_f` used as the e2 when kappa == 0 so no extra forward pass stalls the CPU,
  * continuous lambda_eff at the end (k1's cont_lambda).
"""
import json, math, sys, time, traceback, types, zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

T0 = time.time()
WORK = Path("/kaggle/working")
SUMMARY = {}
N, P2 = 76, 2926
TARGET_B = 105                # target B (C follows the source table)
BROT = 7
import os
HOURS = float(os.environ.get('B105_HOURS', '11.0'))
CKPT_EVERY_S = 1800.0         # 30 min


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
from dfthcsos.scoreinfra.reference import load_reference, load_fixed_shifts  # noqa: E402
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
import encode  # noqa: E402,F401
import refine  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

# ---------------------------------------------------------------- source table (v23)
zips = sorted([p for p in input_root.rglob("submission.zip")], key=lambda p: -p.stat().st_size)
log(f"candidate zips: {[(str(p), p.stat().st_size) for p in zips[:3]]}")
BASE = None
for p in zips:
    try:
        with zipfile.ZipFile(p) as z:
            hits = [n for n in z.namelist() if n.endswith("dfthcsos/submission.npz")]
        if hits:
            BASE = p
            log(f"using {p} :: {hits[0]}")
            break
    except Exception:
        continue
assert BASE is not None, "no dfthcsos submission.npz in the attached sources"
with zipfile.ZipFile(BASE) as z:
    hits = [n for n in z.namelist() if n.endswith("dfthcsos/submission.npz")]
    z.extract(hits[0], "/tmp/src")
SRC = np.load("/tmp/src/" + hits[0], allow_pickle=False)
U_src = np.asarray(SRC["U"], np.float64)
W_src = np.asarray(SRC["W"], np.float64)
Rs, Bs, Ns = U_src.shape
Cs = W_src.shape[2]
log(f"source U{U_src.shape} W{W_src.shape} words{SRC['angle_words'].shape}")
SUMMARY["source"] = {"zip": BASE.name, "U": list(U_src.shape), "W": list(W_src.shape)}
assert Ns == N, "unexpected number of orbitals"
if (Rs, Cs) != (9, 46):
    log(f"WARNING: source shape (R={Rs}, C={Cs}) differs from (9, 46); following the source")

# ---------------------------------------------------------------- tensors
REF = load_reference(_df / "FeMoCo76o113e.fcidump")
SH = load_fixed_shifts(_df / "FeMoCo76o113e.fixed_shifts.npz")
S = np.asarray(dm.symmetric_from_lower(SH["Hsym_lower"], N), np.float64)
beta_1 = float(SH["H1_I"]) - 0.5 * float(np.trace(S))
tei = np.asarray(REF["tei"], np.float64)
ii, jj = np.tril_indices(N)
mm = np.where(ii == jj, 1.0, math.sqrt(2.0))
tt = tei.copy(); dg = np.arange(N)
tt[:, :, dg, dg] += 0.5 * S[:, :, None]
tt[dg, dg, :, :] += 0.5 * S[None, :, :]
T_pack = tt.reshape(N * N, N * N)[np.ix_(ii * N + jj, ii * N + jj)]
Tw = mm[:, None] * T_pack * mm[None, :]
T2 = float(np.sum(Tw ** 2)); del tt, T_pack
Tw_j = jnp.asarray(Tw)
ii_j, jj_j, mm_j = jnp.asarray(ii, jnp.int32), jnp.asarray(jj, jnp.int32), jnp.asarray(mm)
log(f"||Tw|| = {np.sqrt(T2):.4f}")

# ---------------------------------------------------------------- packed-pair objective
@jax.custom_vjp
def e2sq(A):
    G = A @ A.T
    ATw = A @ Tw_j
    return jnp.sum(G * G) - 2.0 * jnp.sum(A * ATw) + T2


def _fwd(A):
    G = A @ A.T; ATw = A @ Tw_j
    return jnp.sum(G * G) - 2.0 * jnp.sum(A * ATw) + T2, (A, G, ATw)


def _bwd(res, g):
    A, G, ATw = res
    return (g * 4.0 * (G @ A - ATw),)


e2sq.defvjp(_fwd, _bwd)


def pair_rows(U):
    return (U[:, ii] * U[:, jj]) * mm[None, :]


def eval_e2(U3, W):
    R, B, _ = U3.shape
    C = W.shape[2]
    u = U3 / np.linalg.norm(U3, axis=2, keepdims=True)
    pa = pair_rows(u.reshape(-1, N)).reshape(R, B, P2)
    A = np.einsum("rbc,rbp->rcp", W, pa).reshape(-1, P2)
    return float(np.linalg.norm(A.T @ A - Tw))


def merge_down(U, W, Bt):
    R, B, _ = U.shape
    Uo = np.zeros((R, Bt, N))
    for r in range(R):
        live = list(np.argsort(-np.linalg.norm(W[r], axis=1)))
        kept = {b: U[r, b].copy() for b in live}
        kw = {b: np.abs(W[r, b]).sum() for b in live}
        while len(live) > Bt:
            b = live.pop(); a = live.pop()
            va, vb = kept[a], kept[b]
            M = kw[a] * np.outer(va, va) + kw[b] * np.outer(vb, vb)
            _, vec = np.linalg.eigh(M)
            v = vec[:, -1]
            kept[a] = v / np.linalg.norm(v)
            kw[a] = kw[a] + kw[b]
            del kept[b], kw[b]
            live.append(a)
        for j, b in enumerate(live):
            Uo[r, j] = kept[b]
    return Uo


def ls_weights(U3, Aref, R, C):
    pa = pair_rows(U3.reshape(-1, N)).reshape(R, -1, P2)
    B = pa.shape[1]
    W = np.zeros((R, B, C))
    for r in range(R):
        G = pa[r] @ pa[r].T
        W[r] = np.linalg.solve(0.5 * (G + G.T) + 1e-10 * np.eye(B),
                               pa[r] @ Aref[r * C:(r + 1) * C].T)
    return W


def cont_lambda(U3, W):
    R, B, _ = U3.shape
    u = U3 / np.linalg.norm(U3, axis=2, keepdims=True)
    p = refine.Problem(u, W, REF, S, beta_1)
    Wup = refine.optimize_offsets(p, -p.sum_w, margin=0.002, maxiter=800)
    h1p = p.h1(Wup)
    lam, vec = np.linalg.eigh(h1p)
    u_all = np.vstack([vec.T, u.reshape(-1, N)])
    m = dm.evaluate_dfthc_vectors(u_all, W, Wup, S, beta_1, REF, energy_upper=-22140.27335)
    return {k: (float(v) if not isinstance(v, bool) else bool(v)) for k, v in m.items()}


# ---------------------------------------------------------------- seed
R, B, C = Rs, TARGET_B, Cs
log(f"TARGET shape (R,B,C) = ({R}, {B}, {C})")
u_src = U_src / np.linalg.norm(U_src, axis=2, keepdims=True)
pa0 = pair_rows(u_src.reshape(-1, N)).reshape(Rs, Bs, P2)
A0 = np.einsum("rbc,rbp->rcp", W_src, pa0).reshape(Rs * Cs, -1)
log(f"source e2 = {1e3*eval_e2(u_src, W_src):.3f} mHa (sanity)")
U_init = merge_down(u_src, W_src, B)
W_init = ls_weights(U_init, A0, Rs, Cs)
seed_e2 = eval_e2(U_init, W_init)
log(f"SEED (9,{B},{C}) merge+SVD e2 = {1e3*seed_e2:.3f} mHa  (k1 measured 876.5)")
SUMMARY["seed_e2_mHa"] = round(1e3 * seed_e2, 3)
dump()

# ---------------------------------------------------------------- training
sc = max(float(np.std(W_init)), 1e-6)
n_u = U_init.size


@jax.jit
def vg(U, ws):
    def obj(Uu, ww):
        u = Uu / jnp.linalg.norm(Uu, axis=2, keepdims=True)
        pa = (u[:, :, ii_j] * u[:, :, jj_j]) * mm_j[None, None, :]
        A = jnp.einsum("rbc,rbp->rcp", ww, pa).reshape(-1, P2)
        return jnp.sqrt(jnp.maximum(e2sq(A), 1e-30))
    return jax.value_and_grad(obj, argnums=(0, 1))(U, ws)


_v0, (_gU0, _gw0) = vg(jnp.asarray(U_init), jnp.asarray(W_init))
float(_v0)                                   # JIT warm-up (not counted in ev/s)
log("jit warm-up done")

state = {"evals": 0, "seconds": 0.0, "best": seed_e2, "stop": False, "last_ck": 0.0}
nonlocal_pack = [(U_init.copy(), W_init.copy())]
t_start = time.time()
curve = open(WORK / "curve.jsonl", "a")
logf = open(WORK / "log.txt", "a")


def logboth(msg):
    print(msg, flush=True)
    logf.write(msg + "\n"); logf.flush()


def save():
    Ub, Wb = nonlocal_pack[0]
    np.savez(WORK / "ckpt_b105.npz", U=Ub, W=Wb, best_e2=state["best"], evals=state["evals"],
             seconds=state["seconds"], shape=np.asarray([R, B, C, BROT]))
    rec = {"t": round(state["seconds"], 1), "evals": state["evals"],
           "best_mHa": round(1e3 * state["best"], 4), "ev_s": round(ev_s(), 2), "ckpt": True}
    curve.write(json.dumps(rec) + "\n"); curve.flush()
    logboth(f"CKPT ev {state['evals']:6d} t={state['seconds']:8.1f}s best={1e3*state['best']:.3f} mHa")


def ev_s():
    return state["evals"] / max(1e-9, state["seconds"])


class Done(Exception):
    pass


def fun(x):
    Uv = x[:n_u].reshape(R, B, N); wv = x[n_u:].reshape(R, B, C)
    Wcur = wv * sc
    v, (gU, gw) = vg(jnp.asarray(Uv), jnp.asarray(Wcur))
    v_f = float(v)                      # kappa = 0 -> v IS the continuous e2 (no extra eval)
    gU_np = np.asarray(gU, np.float64).ravel()
    gw_np = np.asarray(gw, np.float64).ravel() * sc
    state["evals"] += 1
    state["seconds"] = time.time() - t_start
    if v_f < state["best"]:
        state["best"] = v_f
        nonlocal_pack[0] = (Uv.copy(), Wcur.copy())
    if state["evals"] % 1000 == 0:
        rec = {"t": round(state["seconds"], 1), "evals": state["evals"],
               "e2_mHa": round(1e3 * v_f, 4), "best_mHa": round(1e3 * state["best"], 4),
               "ev_s": round(ev_s(), 2)}
        curve.write(json.dumps(rec) + "\n"); curve.flush()
        logboth(f"ev {state['evals']:6d}  t={state['seconds']:8.1f}s  e2={1e3*v_f:.3f} mHa  "
                f"best={1e3*state['best']:.3f} mHa  {ev_s():.2f} ev/s")
    if state["evals"] <= 100 and state["evals"] % 25 == 0:
        logboth(f"  early ev {state['evals']:3d} t={state['seconds']:.0f}s e2={1e3*v_f:.2f} mHa "
                f"{ev_s():.2f} ev/s")
    if state["seconds"] - state["last_ck"] >= CKPT_EVERY_S:
        state["last_ck"] = state["seconds"]
        save()
    if state["seconds"] > HOURS * 3600 or state["stop"]:
        raise Done
    return v_f, np.concatenate([gU_np, gw_np])


try:
    minimize(fun, np.concatenate([U_init.ravel(), (W_init / sc).ravel()]), jac=True,
             method="L-BFGS-B", options={"maxiter": 10 ** 8, "maxfun": 2 * 10 ** 8,
                                         "maxcor": 30, "ftol": 1e-15, "gtol": 1e-12})
    logboth("L-BFGS returned (converged)")
except Done:
    logboth(f"wall budget {HOURS} h reached")
except Exception:
    SUMMARY["train_error"] = traceback.format_exc()[-1500:]
    logboth("training raised: " + traceback.format_exc()[-800:])

save()
U_b, W_b = nonlocal_pack[0]
e_final = eval_e2(U_b, W_b)
logboth(f"FINAL best e2 = {1e3*e_final:.4f} mHa after {state['evals']} evals / "
        f"{state['seconds']:.0f}s ({ev_s():.2f} ev/s)")
SUMMARY.update(final_e2_mHa=round(1e3 * e_final, 4), evals=state["evals"],
               seconds=round(state["seconds"], 1), ev_s=round(ev_s(), 2))
dump()

if True:
    try:
        ml = cont_lambda(U_b, W_b)
        SUMMARY["cont_metrics"] = ml
        logboth("cont_lambda " + json.dumps({k: round(v, 6) for k, v in ml.items()}))
    except Exception:
        SUMMARY["cont_lambda_error"] = traceback.format_exc()[-1200:]
        logboth("cont_lambda failed: " + traceback.format_exc()[-600:])
    dump()

SUMMARY["kill_rule"] = "final continuous e2 <= 15 mHa -> GO sel=10; > 15 mHa -> close sel=10"
SUMMARY["done"] = True
dump()
logboth("ALL DONE")
curve.close(); logf.close()
