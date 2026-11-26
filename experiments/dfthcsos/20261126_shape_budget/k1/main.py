"""Turn 5 kernel — shape-budget convergence probe (Kaggle CPU, one kernel).

For the two most promising sel=10 shapes, warm-start from v21's (U,W) by per-rho SVD
merging, then run the float64 packed-pair L-BFGS trainer and record continuous e2 vs
wall-clock.  Also prints the exact heuristic cost table from the official cost model.

Stages: (9,105,46) then (9,96,46), each with a fixed wall-clock budget.
"""
import json, math, sys, time, traceback, types, zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

T0 = time.time()
WORK = Path("/kaggle/working")
SUMMARY = {}
N, P2 = 76, 2926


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
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402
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
import refine  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

# ---- v21 table (attached goodpjw2008 v21 kernel output)
zips = [p for p in input_root.rglob("submission.zip")]
BASE = sorted(zips, key=lambda p: -int(p.stat().st_size))[0] if zips else None
log(f"input zips: {[(str(p)[-60:], p.stat().st_size) for p in zips]}")
with zipfile.ZipFile(BASE) as z:
    names = [n for n in z.namelist() if n.endswith("dfthcsos/submission.npz")]
    z.extract(names[0], "/tmp/v21")
z21 = np.load("/tmp/v21/dfthcsos/submission.npz", allow_pickle=False)
U0 = np.asarray(z21["U"], np.float64); W0 = np.asarray(z21["W"], np.float64)
log(f"v21 U{U0.shape} W{W0.shape}")

ref = dm  # module alias
from dfthcsos.scoreinfra.reference import load_reference, load_fixed_shifts  # noqa: E402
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
log(f"loaded ref; ||Tw||={np.sqrt(T2):.4f}")

# ---- exact heuristic table
tab = []
for name, R, B, C, brot in (("v21", 9, 127, 46, 7), ("brot6", 9, 127, 46, 6), ("B112", 9, 112, 46, 7),
                            ("B105", 9, 105, 46, 7), ("B96", 9, 96, 46, 7), ("R8B127", 8, 127, 46, 7),
                            ("R10B94", 10, 94, 46, 7), ("C42", 9, 127, 42, 7)):
    sf = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    hT = int(sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations())
    op, ip = sf.outer_state_prep_qubit_cost(), sf.inner_state_prep_qubit_cost()
    Q = int(op["persistent"] + ip["persistent"] + 5 * brot + max(op["temporary"], ip["temporary"]))
    tab.append({"shape": name, "R": R, "B": B, "C": C, "brot": brot, "rows": N + R * B,
                "sel": math.ceil(math.log2(N + R * B)), "hT": hT, "Q": Q})
SUMMARY["heur_table"] = tab
log("heur table " + json.dumps(tab))
dump()

# ---- packed-pair trainer (shape_sel10)
@jax.custom_vjp
def e2sq_A(A):
    G = A @ A.T
    ATw = A @ Tw_j
    return jnp.sum(G * G) - 2.0 * jnp.sum(A * ATw) + T2


def _fwd(A):
    G = A @ A.T; ATw = A @ Tw_j
    return jnp.sum(G * G) - 2.0 * jnp.sum(A * ATw) + T2, (A, G, ATw)


def _bwd(res, g):
    A, G, ATw = res
    return (g * 4.0 * (G @ A - ATw),)


e2sq_A.defvjp(_fwd, _bwd)
ii_j, jj_j, mm_j = jnp.asarray(ii, jnp.int32), jnp.asarray(jj, jnp.int32), jnp.asarray(mm)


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
        G = 0.5 * (G + G.T) + 1e-10 * np.eye(B)
        W[r] = np.linalg.solve(G, pa[r] @ Aref[r * C:(r + 1) * C].T)
    return W


def fit(U_init, W_init, max_sec, tag, iters=200000):
    R, B, _ = U_init.shape
    C = W_init.shape[2]
    n_u = U_init.size
    sc = max(float(np.std(W_init)), 1e-6)

    @jax.jit
    def vg(pp):
        def obj(ppp):
            U, ws = ppp
            u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
            pa = (u[:, :, ii_j] * u[:, :, jj_j]) * mm_j[None, None, :]
            A = jnp.einsum("rbc,rbp->rcp", ws * sc, pa).reshape(-1, P2)
            return jnp.sqrt(jnp.maximum(e2sq_A(A), 1e-30))
        return jax.value_and_grad(obj)(pp)

    _ = vg((jnp.asarray(U_init), jnp.asarray(W_init / sc)))
    ts = time.time()
    best = {"e2": float("inf"), "U": U_init.copy(), "W": W_init.copy()}
    cnt = [0]
    curve = []

    class Budget(Exception):
        pass

    def fun(x):
        U = x[:n_u].reshape(R, B, N)
        ws = x[n_u:].reshape(R, B, C)
        v, (gU, gw) = vg((jnp.asarray(U), jnp.asarray(ws)))
        cnt[0] += 1
        if cnt[0] % 25 == 0:
            e = eval_e2(U, ws * sc)
            if e < best["e2"]:
                best.update(e2=e, U=U.copy(), W=(ws * sc).copy())
            curve.append({"t": round(time.time() - ts, 1), "evals": cnt[0], "e2_mHa": round(1e3 * e, 3)})
            if cnt[0] % 200 == 0:
                log(f"  [{tag}] ev {cnt[0]:5d} t={time.time()-ts:6.0f}s e2={1e3*e:.3f} mHa "
                    f"({cnt[0]/max(1e-9,time.time()-ts):.2f} ev/s)")
        if time.time() - ts > max_sec:
            raise Budget
        return float(v), np.concatenate([np.asarray(gU, np.float64).ravel(), np.asarray(gw, np.float64).ravel()])

    try:
        res = minimize(fun, np.concatenate([U_init.ravel(), (W_init / sc).ravel()]), jac=True,
                       method="L-BFGS-B", options={"maxiter": iters, "maxfun": 2 * iters,
                                                   "maxcor": 30, "ftol": 1e-15, "gtol": 1e-11})
        U = res.x[:n_u].reshape(R, B, N); W = res.x[n_u:].reshape(R, B, C) * sc
        e = eval_e2(U, W)
        if e < best["e2"]:
            best.update(e2=e, U=U, W=W)
    except Budget:
        log(f"  [{tag}] wall budget {max_sec}s at {cnt[0]} evals")
    ev_s = cnt[0] / max(1e-9, time.time() - ts)
    log(f"  [{tag}] FINAL e2={1e3*best['e2']:.3f} mHa in {time.time()-ts:.0f}s ({ev_s:.2f} ev/s)")
    return best["U"], best["W"], best["e2"], curve, ev_s


def cont_lambda(U3, W):
    """continuous lambda_eff with optimised offsets and eigenvector one-body rows."""
    R, B, _ = U3.shape
    C = W.shape[2]
    u = U3 / np.linalg.norm(U3, axis=2, keepdims=True)
    p = refine.Problem(u, W, REF, S, beta_1)
    Wup = refine.optimize_offsets(p, -p.sum_w, margin=0.002, maxiter=600)
    h1p = p.h1(Wup)
    lam, vec = np.linalg.eigh(h1p)
    u_all = np.vstack([vec.T, u.reshape(-1, N)])
    m = dm.evaluate_dfthc_vectors(u_all, W, Wup, S, beta_1, REF,
                                  energy_upper=float(load_reference.__globals__["UPPER_ENERGY"])
                                  if False else -22140.27335)
    return {k: (float(v) if not isinstance(v, bool) else bool(v)) for k, v in m.items()}


u0 = U0 / np.linalg.norm(U0, axis=2, keepdims=True)
A0 = None
pa = pair_rows(u0.reshape(-1, N)).reshape(9, 127, P2)
A0 = np.einsum("rbc,rbp->rcp", W0, pa).reshape(414, -1)
log(f"v21 e2 = {1e3*eval_e2(u0, W0):.4f} mHa (sanity)")

STAGES = [(105, 2500.0), (96, 2500.0)]
res_all = {}
for Bt, budget in STAGES:
    if time.time() - T0 > 9000:
        log("global budget reached; stopping"); break
    try:
        U1 = merge_down(u0, W0, Bt)
        W1 = ls_weights(U1, A0, 9, 46)
        e_seed = eval_e2(U1, W1)
        log(f"=== shape (9,{Bt},46): merge seed e2 = {1e3*e_seed:.1f} mHa")
        Uf, Wf, ef, curve, ev_s = fit(U1, W1, budget, f"B{Bt}")
        ml = cont_lambda(Uf, Wf)
        res_all[f"B{Bt}"] = {"seed_e2_mHa": round(1e3 * e_seed, 1), "final_e2_mHa": round(1e3 * ef, 3),
                             "ev_per_s": round(ev_s, 2), "cont_metrics": ml, "curve": curve}
        log(f"=== (9,{Bt},46) continuous: e2 {1e3*ef:.2f} mHa lam_eff {ml['lambda_eff']:.4f} "
            f"Lambda {ml['Lambda']:.2f} e1 {1e3*ml['error_1']:.2f}")
        np.savez(WORK / f"shape_9_{Bt}_46_cont.npz", U=Uf, W=Wf)
    except Exception:
        res_all[f"B{Bt}"] = {"error": traceback.format_exc()[-1200:]}
        log(f"B{Bt} failed:", traceback.format_exc()[-700:])
    SUMMARY["stages"] = res_all
    dump()

SUMMARY["done"] = True
dump()
log("ALL DONE")
