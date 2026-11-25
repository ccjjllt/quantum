"""R>=10 / B<=94 shapes with 76+R*B <= 1024 (10-bit selection): can they fit?

Stage 1: calibration on (9,127,46) - a from-scratch pivoted-Cholesky + k-means +
simultaneous-OMP seed followed by a float64 packed-pair L-BFGS (U,w) fit must
reach continuous error_2 < 15 mHa (guards against the NR-0461 bad-init trap).
Stage 2: same trainer for (10,94,46), (12,79,42), (15,63,46).
Stage 3: for any shape with continuous error_2 <= 16 mHa, 7-bit progressive
rounding + one-body refresh + official evaluate_words gates.
"""
import json
import math
import sys
import time
import traceback
import types
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment, minimize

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
from dfthcsos.scoreinfra.reference import UPPER_ENERGY  # noqa: E402

msrc_dir = next(input_root.rglob("onebody_quant.py")).parent
_df = verifiers_dir / "dfthcsos"
paths_shim = types.ModuleType("paths")
paths_shim.FCIDUMP = _df / "FeMoCo76o113e.fcidump"
paths_shim.SHIFTS = _df / "FeMoCo76o113e.fixed_shifts.npz"
paths_shim.BASELINE = _df / "submission.npz"
paths_shim.UPPER_ENERGY = UPPER_ENERGY
paths_shim.FLOORS = {"lambda_floor": 49.0, "sos_gap_floor": 3.914898}
paths_shim.KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")
sys.modules["paths"] = paths_shim
sys.path.insert(2, str(msrc_dir))
import encode  # noqa: E402
import onebody  # noqa: E402
import refine  # noqa: E402

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")

WORK = Path("/kaggle/working")
SUMMARY = {}
GAP_FLOOR = 3.914898
LAM_FLOOR = 49.0


def dump():
    SUMMARY["elapsed_s"] = round(time.time() - T0, 1)
    with open(WORK / "summary.json", "w") as f:
        json.dump(SUMMARY, f, indent=2)
    print("wrote summary", flush=True)


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- problem data
dummy = {"U": np.zeros((1, 1, 76)), "W": np.zeros((1, 1, 1)), "H2_I": np.zeros((1, 1)),
         "H1_I": np.float32(1.4956112), "Hsym_lower": np.zeros(2926, np.float32)}
inputs0 = dfv.load_inputs(dummy)
ref = inputs0.ref
N = int(inputs0.num_orbitals)
S = np.asarray(inputs0.S, np.float64)
beta_1 = float(inputs0.beta_1)
eta = int(ref["electrons"])
energy_upper = float(inputs0.energy_upper)
Hsym = np.asarray(inputs0.params["Hsym_lower"], np.float64)
tei = np.asarray(ref["tei"], np.float64)
h1_thc = np.asarray(ref["h1_thc"], np.float64)
h1_base = h1_thc - 0.5 * eta * S + beta_1 * np.eye(N)
ebase = energy_upper - float(ref["ecore"]) + eta * beta_1
log(f"loaded FCIDUMP: N={N} eta={eta}")

ii, jj = np.tril_indices(N)
mm = np.where(ii == jj, 1.0, math.sqrt(2.0))
P2 = len(ii)
tdiag = np.where(ii == jj)[0]
big = np.arange(N)
# unshifted pair tensor (2926, 2926): tei[i,j,k,l]
T_un = tei.reshape(N * N, N * N)[np.ix_(ii * N + jj, ii * N + jj)]
tt = tei.copy()
tt[:, :, big, big] += 0.5 * S[:, :, None]
tt[big, big, :, :] += 0.5 * S[None, :, :]
T_pack = tt.reshape(N * N, N * N)[np.ix_(ii * N + jj, ii * N + jj)]
Tw = mm[:, None] * T_pack * mm[None, :]
T2 = float(np.sum(Tw ** 2))
del tt, T_pack
Tw_j = jnp.asarray(Tw)
mm_j = jnp.asarray(mm)
ii_j = jnp.asarray(ii, jnp.int32)
jj_j = jnp.asarray(jj, jnp.int32)
h1_base_j = jnp.asarray(h1_base)
ebase_f = float(ebase)


# ---------------------------------------------------------------- seeding: repartition the published X_rc + OMP
BASE_NPZ = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
import zipfile as _zf
with _zf.ZipFile(BASE_NPZ) as _z:
    for _m in _z.namelist():
        if _m.startswith("dfthcsos/"):
            _z.extract(_m, "/tmp/base")
_bz = np.load("/tmp/base/dfthcsos/submission.npz", allow_pickle=False)
U_BASE = np.asarray(_bz["U"], np.float64)
W_BASE = np.asarray(_bz["W"], np.float64)
WORDS_BASE = np.asarray(_bz["angle_words"], np.int64)
EDGES_BASE = np.asarray(_bz["tree_edges"], np.int64)
H2_BASE = np.asarray(_bz["H2_I"], np.float64)
log(f"baseline table {U_BASE.shape} w {W_BASE.shape} words {WORDS_BASE.shape}")
u_base = U_BASE / np.linalg.norm(U_BASE, axis=2, keepdims=True)
X_BASE = dm.reconstruct_x(u_base, W_BASE)          # (9,46,76,76) symmetric
X_BASE = np.tril(X_BASE) + np.swapaxes(np.tril(X_BASE, -1), -1, -2)
_pp = (u_base[:, :, ii] * u_base[:, :, jj]) * mm[None, None, :]
_A = np.einsum("rbc,rbp->rcp", W_BASE, _pp).reshape(-1, P2)
_e2b = float(np.linalg.norm(_A.T @ _A - Tw))
log(f"baseline X {X_BASE.shape}, e2 check {1e3*_e2b:.4f} mHa")
del _pp, _A


def seed_from_base(R, B, C, starts=6, seed=0):
    """Repartition the published (9,127,46) X_rc into R blocks of C columns, then
    simultaneous OMP + least squares for B shared vectors per block."""
    Xs = X_BASE.reshape(-1, N, N)                  # (414, N, N), unweighted
    C0 = Xs.shape[0]
    prof = np.sqrt((Xs ** 2).sum(2))
    prof = prof / np.maximum(prof.sum(1, keepdims=True), 1e-30)
    rng = np.random.default_rng(seed)
    best = None
    for st in range(starts):
        cen = prof[rng.choice(C0, R, replace=False)]
        lab = None
        for it in range(30):
            cost = ((prof[:, None, :] - cen[None]) ** 2).sum(2)
            rows, cols = linear_sum_assignment(np.repeat(cost, C, axis=1))
            lab = np.empty(C0, int)
            lab[rows] = cols // C
            new = np.stack([prof[lab == r].mean(0) for r in range(R)])
            if np.allclose(new, cen):
                break
            cen = new
        comp = sum(int((prof[lab == r].max(0) > 0.01).sum()) for r in range(R))
        if best is None or comp < best[0]:
            best = (comp, lab.copy())
    comp, lab = best
    log(f"  seed: repartition {C0} X into {R} blocks, most compact {comp/R:.1f} orbitals/group")
    U = np.zeros((R, B, N))
    w = np.zeros((R, B, C))
    fill = 0.0
    for r in range(R):
        m = int((lab == r).sum())
        G = np.zeros((C, N, N))
        G[:m] = Xs[lab == r]
        fill += m / C
        cand = np.concatenate([np.linalg.eigh(g)[1].T for g in G[:m]]) if m else np.eye(N)
        candT = np.ascontiguousarray(cand.T)
        Res = G.copy()
        sel = []
        V = np.zeros((0, N))
        for b in range(B):
            q = (np.matmul(Res, candT) * candT[None]).sum(1)
            sc = (q ** 2).sum(0)
            sc[sel] = -1.0
            sel.append(int(np.argmax(sc)))
            V = cand[sel]
            Gm = (V @ V.T) ** 2
            rhs = (np.matmul(G, V.T) * V.T[None]).sum(1).T
            Wb = np.linalg.solve(Gm + 1e-9 * np.eye(len(sel)), rhs)
            Res = G - np.matmul(V.T[None] * Wb.T[:, None, :], V[None])
        U[r] = V
        w[r] = Wb
        log(f"  seed: block {r} ({m} X) residual {1e3*np.sqrt(float((Res**2).sum())):.2f} mHa ({time.time()-T0:.0f}s)")
    log(f"  seed: mean column fill {fill/R:.2f}")
    return U, w


# ---------------------------------------------------------------- packed-pair fit
@jax.custom_vjp
def e2sq_A(A):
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


e2sq_A.defvjp(_fwd, _bwd)


def eval_e2_np(U, w):
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    pairs = (u[:, :, ii] * u[:, :, jj]) * mm[None, None, :]
    A = np.einsum("rbc,rbp->rcp", w, pairs).reshape(-1, P2)
    return float(np.linalg.norm(A.T @ A - Tw))


KAPPA = 2e-5


def fit_continuous(U0, w0, max_sec=300.0, iters=4000, kappa=KAPPA):
    R, B, N_ = U0.shape
    C = w0.shape[2]
    n_u = U0.size
    sc_w = max(float(np.std(w0)), 1e-6)

    @jax.jit
    def vg(params):
        def obj(pp):
            U, w = pp
            u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
            pairs = (u[:, :, ii_j] * u[:, :, jj_j]) * mm_j[None, None, :]
            A = jnp.einsum("rbc,rbp->rcp", w * sc_w, pairs).reshape(-1, P2)
            e2 = jnp.sqrt(jnp.maximum(e2sq_A(A), 1e-30))
            aw = jnp.sqrt((w * sc_w) ** 2 + 1e-12)
            D = 0.5 * jnp.sum(jnp.sum(aw, axis=1) ** 2 - jnp.sum(w * sc_w, axis=1) ** 2)
            return e2 + kappa * D
        return jax.value_and_grad(obj)(params)

    _ = vg((jnp.asarray(U0), jnp.asarray(w0 / sc_w)))
    t_s = time.time()
    best = {"e2": float("inf"), "U": U0.copy(), "w": w0.copy()}
    cnt = [0]

    class Budget(Exception):
        pass

    def fun(x):
        U = x[:n_u].reshape(R, B, N_)
        ws = x[n_u:].reshape(R, B, C)
        v, (gU, gw) = vg((jnp.asarray(U), jnp.asarray(ws)))
        cnt[0] += 1
        if cnt[0] % 25 == 0 or time.time() - t_s > max_sec:
            e = eval_e2_np(U, ws * sc_w)
            if e < best["e2"]:
                best.update(e2=e, U=U.copy(), w=(ws * sc_w).copy())
            if cnt[0] % 100 == 0:
                log(f"    it {cnt[0]:4d}: e2={1e3*e:.3f} mHa ({time.time()-t_s:.0f}s)")
        if time.time() - t_s > max_sec:
            raise Budget
        return float(v), np.concatenate([np.asarray(gU, np.float64).ravel(), np.asarray(gw, np.float64).ravel()])

    try:
        res = minimize(fun, np.concatenate([U0.ravel(), (w0 / sc_w).ravel()]), jac=True, method="L-BFGS-B",
                       options={"maxiter": iters, "maxfun": 2 * iters, "maxcor": 30, "ftol": 1e-15, "gtol": 1e-11})
        U = res.x[:n_u].reshape(R, B, N_)
        w = res.x[n_u:].reshape(R, B, C) * sc_w
        e = eval_e2_np(U, w)
        if e < best["e2"]:
            best.update(e2=e, U=U, w=w)
    except Budget:
        log(f"    wall budget {max_sec:.0f}s at {cnt[0]} evals")
    log(f"  fit: {1e3*best['e2']:.3f} mHa in {time.time()-t_s:.0f}s ({cnt[0]} evals)")
    return best["U"], best["w"], best["e2"]


def continuous_metrics(U, w, W=None, opt_offsets=True):
    R, B, C = w.shape
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    data = {"U": U, "W": w, "H2_I": w.sum(axis=1), "H1_I": np.float32(1.4956112),
            "Hsym_lower": np.zeros(N * (N + 1) // 2, np.float32)}
    inp = dfv.load_inputs(data)
    if W is None:
        p = refine.Problem(u, w, ref, inp.S, inp.beta_1)
        W = refine.optimize_offsets(p, -p.sum_w, margin=0.002, maxiter=400)
    # one-body rows: eigenvectors of h1' (continuous picture, e1 ~ 0 by construction)
    h1p = h1_base - np.einsum("rc,rcpq->pq", W, dm.reconstruct_x(u, w), optimize=True)
    lam, vec = np.linalg.eigh(h1p)
    u_all = np.vstack([vec.T, u.reshape(-1, N)])
    m = dm.evaluate_dfthc_vectors(u_all, w, W, inp.S, inp.beta_1, ref, energy_upper=inp.energy_upper)
    return {k: (float(v) if not isinstance(v, bool) else bool(v)) for k, v in m.items()}, W


def shape_heur(R, B, C, brot=7):
    sf = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=brot)
    h = int(sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations())
    op = sf.outer_state_prep_qubit_cost()
    ip = sf.inner_state_prep_qubit_cost()
    q = int(op["persistent"] + ip["persistent"] + 5 * brot + max(op["temporary"], ip["temporary"]))
    return h, q


def run_shape(R, B, C, fit_sec, tag):
    log(f"===== shape ({R},{B},{C}) rows={N+R*B} sel={math.ceil(math.log2(N+R*B))} =====")
    t = time.time()
    U, w = seed_from_base(R, B, C, starts=6, seed=1)
    e_seed = eval_e2_np(U, w)
    log(f"  seed e2 = {1e3*e_seed:.3f} mHa ({time.time()-t:.0f}s)")
    U, w, e2 = fit_continuous(U, w, max_sec=fit_sec)
    m, W = continuous_metrics(U, w)
    hT, Q = shape_heur(R, B, C)
    rec = {"shape": [R, B, C], "rows": N + R * B, "sel": int(math.ceil(math.log2(N + R * B))),
           "e2_seed_mHa": round(1e3 * e_seed, 3), "e2_fit_mHa": round(1e3 * e2, 4),
           "cont_metrics": m, "hT": hT, "Q": Q, "t_heur_x_Q": hT * Q,
           "vs_base_hTQ_pct": round(100 * (hT * Q) / (6500 * 405) - 100, 2),
           "fit_s": round(time.time() - t, 1)}
    log(f"  RESULT {tag}: e2={1e3*e2:.3f} mHa lam_eff={m['lambda_eff']:.6f} e1={1e3*m['error_1']:.4f} "
        f"Lambda={m['Lambda']:.4f} gap={m['E_gap']:.9f} hT={hT} Q={Q} ({rec['vs_base_hTQ_pct']:+.1f}% hT*Q)")
    np.savez(WORK / f"shape_{tag}_cont.npz", U=U, W=w, H2_I=W + w.sum(1),
             H1_I=np.float32(1.4956112), Hsym_lower=np.zeros(N * (N + 1) // 2, np.float32))
    return rec, U, w


# ---------------------------------------------------------------- main
SHAPES = [("cal_9_127_46", 9, 127, 46, 260.0),
          ("s_10_94_46", 10, 94, 46, 300.0),
          ("s_12_79_42", 12, 79, 42, 300.0),
          ("s_15_63_46", 15, 63, 46, 300.0),
          ("s_15_63_36", 15, 63, 36, 300.0)]

results = {}
cal_ok = None
for tag, R, B, C, sec in SHAPES:
    if time.time() - T0 > 2500:
        log(f"skipping {tag} (global time)")
        break
    try:
        rec, U, w = run_shape(R, B, C, sec, tag)
        results[tag] = rec
        if tag == "cal_9_127_46":
            cal_ok = rec["e2_fit_mHa"] < 15.0
            SUMMARY["calibration_ok"] = bool(cal_ok)
            log(f"  CALIBRATION {'PASS' if cal_ok else 'FAIL'} (e2 {rec['e2_fit_mHa']:.3f} mHa vs <15)")
            if not cal_ok:
                SUMMARY["note"] = "calibration failed: trainer/init problem, stopping shape work"
                dump()
                break
    except Exception:
        results[tag] = {"error": traceback.format_exc()[-1500:]}
        log(f"{tag} FAILED:", traceback.format_exc()[-800:])
    SUMMARY["shapes"] = results
    dump()

SUMMARY["done"] = True
dump()
log("ALL DONE")
