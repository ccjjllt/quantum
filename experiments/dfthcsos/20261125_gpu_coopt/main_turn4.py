"""Turn 2 — dfthcsos word co-design on Kaggle CPU.

(1) U-space float64 packed-pair L-BFGS fit of the two-body rows (shape_sel10 trainer).
(2) Progressive rounding to 7-bit words with **bit 0 pinned to 0** on a chosen set of
    batches: bit0 of every word in those batches is 0, so bit0 of the DELTA column of a
    loader whose two batches are both in the set is identically 0 -> 0 CCX there.
    v17's bit0 cost is 48/45/56/52/53 CCX on circuits k=0,1,5,7,11 (254 total, 3.86% of
    T_total); batches {0,1,4,5,6,7,10,11} zero all five.
(3) One-body feasibility probes: brot=7 / brot=6 / even-column variants of e1.
(4) Assembly through refine.Problem/optimize_offsets/rotate_columns + onebody refresh +
    polish(even=...) and the official evaluate_words gate.
"""
import json, math, os, sys, time, traceback, types
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

T0 = time.time()
WORK = Path("/kaggle/working")

def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)

SUMMARY = {}

def dump():
    SUMMARY["elapsed_s"] = round(time.time() - T0, 1)
    with open(WORK / "summary.json", "w") as f:
        json.dump(SUMMARY, f, indent=2)
    log("summary written")

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
sys.path.insert(0, str(verifiers_dir.parent / "kickmix"))
sys.path.insert(1, str(verifiers_dir))
import kickmix as km  # noqa: E402,F401
from dfthcsos import verify as dfv  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402
from dfthcsos.scoreinfra.reference import UPPER_ENERGY  # noqa: E402

msrc_dir = next(input_root.rglob("onebody_quant.py")).parent
_df = verifiers_dir / "dfthcsos"
shim = types.ModuleType("paths")
shim.FCIDUMP = _df / "FeMoCo76o113e.fcidump"
shim.SHIFTS = _df / "FeMoCo76o113e.fixed_shifts.npz"
shim.BASELINE = _df / "submission.npz"
shim.UPPER_ENERGY = UPPER_ENERGY
shim.FLOORS = {"lambda_floor": 49.0, "sos_gap_floor": 3.914898}
shim.KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")
sys.modules["paths"] = shim
sys.path.insert(2, str(msrc_dir))
import encode  # noqa: E402
import onebody  # noqa: E402
import refine  # noqa: E402

# quantize.py (pulled in by onebody_quant) imports dfthc; only `quantize.decode` is
# needed here, so install a stub before touching onebody_quant.
_stub = types.ModuleType("dfthc")
_sga = types.ModuleType("dfthc.df_thc_sga")
_trn = types.ModuleType("dfthc.train_df_thc_sga"); _trn.Initialize = lambda *a, **k: None
_stub.df_thc_sga, _stub.train_df_thc_sga = _sga, _trn
sys.modules.setdefault("dfthc", _stub)
sys.modules.setdefault("dfthc.df_thc_sga", _sga)
sys.modules.setdefault("dfthc.train_df_thc_sga", _trn)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
log(f"jax {jax.__version__} {jax.devices()}")

def onebody_words(h1p, brot=None):
    """One-body words for h1': progressive quantiser, with a dfthc-free fallback."""
    brot = BROT if brot is None else brot
    try:
        return onebody.refresh(h1p, edges, brot, kicks=10)
    except Exception:
        log("    onebody.refresh unavailable:", traceback.format_exc()[-300:])
        _, vecs = np.linalg.eigh(h1p)
        k0 = encode.signed_words(vecs.T, edges, brot)
        return onebody.polish(k0, h1p, edges, brot, sweeps=40, steps=(-2, -1, 1, 2))

# ------------------------------------------------------------------ problem data
BASE = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
import zipfile
with zipfile.ZipFile(BASE) as z:
    for m in z.namelist():
        if m.startswith("dfthcsos/"):
            z.extract(m, "/tmp/base")
bz = np.load("/tmp/base/dfthcsos/submission.npz", allow_pickle=False)
U0 = np.asarray(bz["U"], np.float64)          # (R,B,N) continuous two-body vectors
w0 = np.asarray(bz["W"], np.float64)          # (R,B,C)
H2_0 = np.asarray(bz["H2_I"], np.float64)
words0 = np.asarray(bz["angle_words"], np.int64)
edges = np.asarray(bz["tree_edges"], np.int64)
R, B, N = U0.shape
C = w0.shape[2]
inp = dfv.load_inputs({k: np.asarray(bz[k]) for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower")})
ref, S, beta_1 = inp.ref, np.asarray(inp.S, np.float64), float(inp.beta_1)
eta = int(ref["electrons"])
h1_thc = np.asarray(ref["h1_thc"], np.float64)
tei = np.asarray(ref["tei"], np.float64)
h1_base = h1_thc - 0.5 * eta * S + beta_1 * np.eye(N)
BROT = 7
SCALE = float(1 << (BROT - 1))
log(f"base U{U0.shape} w{w0.shape} words{words0.shape} edges{edges.shape}")

ii, jj = np.tril_indices(N)
mm = np.where(ii == jj, 1.0, math.sqrt(2.0))
P = len(ii)
tt = tei.copy()
dg = np.arange(N)
tt[:, :, dg, dg] += 0.5 * S[:, :, None]
tt[dg, dg, :, :] += 0.5 * S[None, :, :]
T_pack = tt.reshape(N * N, N * N)[np.ix_(ii * N + jj, ii * N + jj)]
Tw_np = mm[:, None] * T_pack * mm[None, :]
T2 = float(np.sum(Tw_np ** 2))
del tt, T_pack
Tw_j = jnp.asarray(Tw_np)
mm_j = jnp.asarray(mm)
ii_j = jnp.asarray(ii, jnp.int32)
jj_j = jnp.asarray(jj, jnp.int32)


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
    A = np.einsum("rbc,rbp->rcp", w, pairs).reshape(-1, P)
    return float(np.linalg.norm(A.T @ A - Tw_np))


def _levels(e):
    runs, cur, used = [], [], set()
    for t, (p, q) in enumerate(e):
        if p in used or q in used:
            runs.append(np.array(cur)); cur, used = [], set()
        cur.append(t); used.update((int(p), int(q)))
    return runs + [np.array(cur)]


LV = _levels(edges)

def jax_decode(th, e=edges, n=N, lv=LV):
    c, s = jnp.cos(jnp.pi * th), jnp.sin(jnp.pi * th)
    u = jnp.zeros((th.shape[0], n), th.dtype).at[:, 0].set(1.0)
    for ts in lv:
        p, q = e[ts, 0], e[ts, 1]
        up, uq = u[:, p], u[:, q]
        u = u.at[:, p].set(c[:, ts] * up - s[:, ts] * uq).at[:, q].set(s[:, ts] * up + c[:, ts] * uq)
    return u


# ------------------------------------------------------------------ base sanity
base_data = {"U": U0, "W": w0, "H2_I": H2_0, "H1_I": np.asarray(bz["H1_I"]),
             "Hsym_lower": np.asarray(bz["Hsym_lower"]), "tree_edges": edges, "angle_words": words0}
try:
    mb = refine.official(base_data, BROT)
    log("BASE official:", json.dumps(mb))
    SUMMARY["base_official"] = mb
except Exception:
    log("base official failed:", traceback.format_exc()[-600:])
log(f"base e2 from words {1e3*eval_e2_np(encode.decode(words0[N:], edges, BROT).reshape(R,B,N), w0):.4f} mHa")
dump()

# ------------------------------------------------------------------ stage 1: one-body probes
EVERY_COLS = lambda ks: np.array(sorted({5*k+j for k in ks for j in range(5) if 5*k+j < N-1}), np.int64)
SETS = {"b1": [0], "b2": [0, 1], "b4": [0, 1, 4, 5], "b8": [0, 1, 4, 5, 6, 7, 10, 11], "all": list(range(15))}
try:
    u2 = encode.decode(words0[N:], edges, BROT).reshape(R, B, N)
    X0 = dm.reconstruct_x(u2, w0)
    h1p0 = dm.build_h1_prime(h1_thc, S, beta_1, eta, H2_0 - w0.sum(1), X0)
    one = onebody_words(h1p0)
    e1_7 = onebody.error(one, h1p0, edges, BROT)
    log(f"one-body brot=7 refresh: e1={1e3*e1_7:.4f} mHa")
    ob = {"brot7": round(1e3 * e1_7, 4)}
    for tag in ("b8", "all"):
        cols = EVERY_COLS(SETS[tag])
        o = one.copy()
        o[:, cols] &= ~1
        o = onebody.polish(o, h1p0, edges, BROT, sweeps=25, even=cols)
        e = onebody.error(o, h1p0, edges, BROT)
        ob[f"brot7_even_{tag}({len(cols)}cols)"] = round(1e3 * e, 4)
        log(f"one-body brot=7 even {tag} ({len(cols)} cols): e1={1e3*e:.4f} mHa")
    ob["brot6"] = None
    try:
        one6 = onebody.polish(encode.signed_words(np.linalg.eigh(h1p0)[1].T, edges, 6), h1p0, edges, 6,
                              sweeps=30, steps=(-2, -1, 1, 2))
        e6 = onebody.error(one6, h1p0, edges, 6)
        ob["brot6"] = round(1e3 * e6, 4)
        log(f"one-body brot=6 refresh: e1={1e3*e6:.4f} mHa")
    except Exception:
        log("brot6 probe failed:", traceback.format_exc()[-400:])
    SUMMARY["onebody"] = ob
except Exception:
    SUMMARY["onebody_error"] = traceback.format_exc()[-1200:]
    log("stage1 failed:", traceback.format_exc()[-900:])
dump()

# ------------------------------------------------------------------ stage 2: continuous U fit
class Budget(Exception):
    pass


def fit_continuous(U_init, w_init, max_sec=380.0, iters=3000, kappa=2e-5):
    n_u = U_init.size
    sc_w = max(float(np.std(w_init)), 1e-6)

    @jax.jit
    def vg(pp):
        def obj(ppp):
            U, ws = ppp
            u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
            pairs = (u[:, :, ii_j] * u[:, :, jj_j]) * mm_j[None, None, :]
            A = jnp.einsum("rbc,rbp->rcp", ws * sc_w, pairs).reshape(-1, P)
            e2 = jnp.sqrt(jnp.maximum(e2sq_A(A), 1e-30))
            aw = jnp.sqrt((ws * sc_w) ** 2 + 1e-12)
            D = 0.5 * jnp.sum(jnp.sum(aw, axis=1) ** 2 - jnp.sum(ws * sc_w, axis=1) ** 2)
            return e2 + kappa * D
        return jax.value_and_grad(obj)(pp)

    _ = vg((jnp.asarray(U_init), jnp.asarray(w_init / sc_w)))
    t_s = time.time()
    best = {"e2": float("inf"), "U": U_init.copy(), "w": w_init.copy()}
    cnt = [0]

    def fun(x):
        U = x[:n_u].reshape(R, B, N)
        ws = x[n_u:].reshape(R, B, C)
        v, (gU, gw) = vg((jnp.asarray(U), jnp.asarray(ws)))
        cnt[0] += 1
        if cnt[0] % 25 == 0:
            e = eval_e2_np(U, ws * sc_w)
            if e < best["e2"]:
                best.update(e2=e, U=U.copy(), w=(ws * sc_w).copy())
            if cnt[0] % 100 == 0:
                log(f"    it {cnt[0]:4d}: e2={1e3*e:.3f} mHa ({time.time()-t_s:.0f}s)")
        if time.time() - t_s > max_sec:
            raise Budget
        return float(v), np.concatenate([np.asarray(gU, np.float64).ravel(), np.asarray(gw, np.float64).ravel()])

    try:
        res = minimize(fun, np.concatenate([U_init.ravel(), (w_init / sc_w).ravel()]), jac=True,
                       method="L-BFGS-B", options={"maxiter": iters, "maxfun": 2 * iters,
                                                   "maxcor": 30, "ftol": 1e-15, "gtol": 1e-11})
        U = res.x[:n_u].reshape(R, B, N); w = res.x[n_u:].reshape(R, B, C) * sc_w
        e = eval_e2_np(U, w)
        if e < best["e2"]:
            best.update(e2=e, U=U, w=w)
    except Budget:
        log(f"    continuous budget {max_sec}s at {cnt[0]} evals")
    log(f"  continuous fit: {1e3*best['e2']:.4f} mHa in {time.time()-t_s:.0f}s ({cnt[0]} evals)")
    return best["U"], best["w"], best["e2"]


Uc, wc, e2c = U0, w0, eval_e2_np(U0, w0)
try:
    log("skipping cold continuous fit (warm path starts from the shipped on-grid table)")
    e2c = eval_e2_np(U0, w0)
    SUMMARY["start_e2_mHa"] = round(1e3 * e2c, 4)
except Exception:
    SUMMARY["continuous_error"] = traceback.format_exc()[-1200:]
    log("stage2 failed:", traceback.format_exc()[-900:])
dump()

# ------------------------------------------------------------------ w-only refit
def fast_refit_w_only(U, w_init, iters=600):
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    pairs = (u[:, :, ii] * u[:, :, jj]) * mm[None, None, :]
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
    res = minimize(lambda y: (lambda v, g: (float(v), np.asarray(g, np.float64)))(*vg(jnp.asarray(y))),
                   np.asarray(y0), jac=True, method="L-BFGS-B",
                   options={"maxiter": iters, "maxcor": 30, "ftol": 1e-16, "gtol": 1e-13})
    w_opt = res.x.reshape(R, B, C) * sc
    return w_opt, eval_e2_np(U, w_opt)


# ------------------------------------------------------------------ stage 3: progressive rounding
def prog_round(U, w, even_cols=(), brot=BROT, stage_iters=110, budget_s=260, tag="plain",
               warm_words=None, even_rows=None):
    """Progressive rounding with bit 0 pinned to 0 on `even_cols` (columns of the 75).

    With `warm_words`, the angles start from that on-grid table and the pinned columns are
    projected to bit 0 == 0 before any freezing: a constrained repair of the shipped point.
    """
    scale = float(1 << (brot - 1))
    R_, B_, N_ = U.shape
    if warm_words is not None:
        th0 = encode.signed_angles(encode.decode(warm_words, edges, brot), edges)
    else:
        th0 = encode.signed_angles(U.reshape(-1, N_), edges)
    even = np.zeros(N_ - 1, bool)
    even[np.asarray(even_cols, np.int64)] = True
    even_mask_flat = np.tile(even, th0.shape[0])
    if even_rows is not None:
        em = np.zeros((R_ * B_, N_ - 1), bool)
        em[np.asarray(even_rows, np.int64), :] = True
        em[:, np.asarray(even_cols, np.int64)] = True
        even_mask_flat = em.ravel()
        even = em.any(axis=0)
    sc_w = max(float(np.std(w)), 1e-4)
    n_th = th0.size
    shp = th0.shape

    def round_steps(t):
        """theta/pi -> nearest grid point (bit 0 pinned to 0 on the `even` columns)."""
        q = np.round(t * scale) / scale
        qf = q.ravel()
        qf[even_mask_flat] = 2.0 * np.round(t.ravel()[even_mask_flat] * scale / 2.0) / scale
        return qf.reshape(t.shape)

    @jax.jit
    def grad_half_sq(th, w_sc):
        def f(a, b):
            u = jax_decode(a); u = u / jnp.linalg.norm(u, axis=1, keepdims=True)
            pr = (u[:, ii_j] * u[:, jj_j]) * mm_j[None, :]
            A = jnp.einsum("rbc,rbp->rcp", b * sc_w, pr.reshape(R_, B_, P)).reshape(-1, P)
            return 0.5 * e2sq_A(A)
        return jax.grad(f, argnums=0)(th, w_sc)

    @jax.jit
    def probe_curv(th, w_sc, V):
        def f(a):
            u = jax_decode(a); u = u / jnp.linalg.norm(u, axis=1, keepdims=True)
            pr = (u[:, ii_j] * u[:, jj_j]) * mm_j[None, :]
            A = jnp.einsum("rbc,rbp->rcp", b_w * sc_w, pr.reshape(R_, B_, P)).reshape(-1, P)
            return jnp.sum(A * (A @ V))
        return jax.grad(f)(th) ** 2

    def loss(th, w_sc):
        u = jax_decode(th); u = u / jnp.linalg.norm(u, axis=1, keepdims=True)
        pr = (u[:, ii_j] * u[:, jj_j]) * mm_j[None, :]
        wp = w_sc * sc_w
        A = jnp.einsum("rbc,rbp->rcp", wp, pr.reshape(R_, B_, P)).reshape(-1, P)
        return jnp.sqrt(jnp.maximum(e2sq_A(A), 1e-30))

    def loss_masked(th_free, w_sc, mask, q):
        th = (mask * q + (1.0 - mask) * th_free).reshape(shp)
        return loss(th, w_sc)

    vg = jax.jit(jax.value_and_grad(loss_masked, argnums=(0, 1)))
    e2_j = jax.jit(loss)
    b_w = jnp.asarray(w / sc_w)

    theta = th0.copy()
    w_sc_np = (w / sc_w).copy()
    frozen = np.zeros(n_th, bool)
    qvals = np.zeros(n_th)
    if warm_words is not None and even_mask_flat.any():
        pin = even_mask_flat.reshape(shp)
        q_pin = 2.0 * np.round(theta[pin] * scale / 2.0) / scale
        qvals[pin] = q_pin
        frozen[pin] = True
        _th = jnp.asarray(np.where(frozen, qvals, theta.ravel()).reshape(shp))
        log(f"    [{tag}] raw pinned projection ({int(pin.sum())} angles): "
            f"e2={1e3*float(loss(_th, jnp.asarray(w / sc_w))):.2f} mHa")
    free0 = ~frozen.copy()
    n_free0 = int(free0.sum())
    rng = np.random.default_rng(0)
    t_q = time.time()
    FREE = (1.0, 0.8, 0.6, 0.45, 0.32, 0.22, 0.14, 0.08, 0.03, 0.0)
    hist = []
    for stage, fr in enumerate(FREE):
        if time.time() - t_q > budget_s:
            log(f"    [{tag}] stage budget at {stage}"); break
        need = int(round((1.0 - fr) * n_free0)) - int((frozen & free0).sum())
        if need > 0:
            th_now = np.where(frozen, qvals, theta.ravel())
            tj = jnp.asarray(th_now.reshape(shp)); wj = jnp.asarray(w_sc_np)
            g = np.asarray(grad_half_sq(tj, wj), np.float64).ravel()
            c = np.zeros(n_th)
            for _ in range(2):
                M = rng.normal(size=(P, P))
                c += np.asarray(probe_curv(tj, wj, jnp.asarray(0.5 * (M + M.T))), np.float64).ravel()
            c /= 2.0
            tg = th_now.reshape(shp)
            q = round_steps(tg).ravel()
            d = q - tg.ravel()
            harm = 2.0 * g * d + c * d * d
            harm[frozen] = -np.inf
            pick = np.argsort(-harm)[:need]
            frozen[pick] = True
            qvals[pick] = q[pick]
        if not frozen.all():
            fq = jnp.asarray(qvals)
            fm = jnp.asarray(frozen.astype(np.float64))
            def fun(x):
                (val, (gt, gw)) = vg(jnp.asarray(x[:n_th]), jnp.asarray(x[n_th:].reshape(w_sc_np.shape)), fm, fq)
                return float(val), np.concatenate([np.asarray(gt, np.float64).ravel(),
                                                   np.asarray(gw, np.float64).ravel()])
            res = minimize(fun, np.concatenate([theta.ravel(), w_sc_np.ravel()]), jac=True,
                           method="L-BFGS-B", options={"maxiter": 220 if fr >= 0.999 else stage_iters,
                                                       "maxcor": 25, "ftol": 1e-14, "gtol": 1e-10})
            theta = res.x[:n_th].reshape(shp)
            w_sc_np = res.x[n_th:].reshape(w_sc_np.shape)
        e_now = float(e2_j(jnp.asarray(np.where(frozen, qvals, theta.ravel()).reshape(shp)), jnp.asarray(w_sc_np)))
        hist.append({"stage": stage, "frozen": round(float(frozen.mean()), 3), "e2_mHa": round(1e3 * e_now, 4)})
        log(f"    [{tag}] stage {stage:2d} frozen={frozen.mean():.3f} e2={1e3*e_now:.4f} mHa ({time.time()-t_q:.0f}s)")
    fin = np.where(frozen, qvals, theta.ravel())
    steps = np.round(fin * scale)
    steps[even_mask_flat] = 2.0 * np.round(fin[even_mask_flat] * scale / 2.0)
    raw = np.mod(steps.astype(np.int64), 1 << brot).reshape(shp)
    words2 = onebody.signed_gauge(raw, edges, brot)
    bad = int((words2[:, even] & 1).sum())
    u_dec = encode.decode(words2, edges, brot).reshape(R_, B_, N_)
    w_opt, e2_fin = fast_refit_w_only(u_dec, w_sc_np * sc_w, iters=500)
    log(f"  [{tag}] final e2={1e3*e2_fin:.4f} mHa, even-col parity violations={bad} ({time.time()-t_q:.0f}s)")
    return words2, w_opt, e2_fin, hist, bad


TIERS = [("tier60", 0.60), ("tier75", 0.75), ("tier85", 0.85)]
best = None
best_even = None
wrow = np.linalg.norm(w0, axis=2)                      # (R,B) leaf weight
order = np.argsort(wrow.ravel())
for tag, frac in TIERS:
    if time.time() - T0 > 2400:
        log(f"global budget: skipping {tag}"); break
    nlow = int(round(frac * wrow.size))
    low = order[:nlow]
    ks = []
    try:
        log(f"  {tag}: {nlow}/{wrow.size} lowest-weight leaves get bit0=0 in all columns")
        words2, wq, e2q, hist, bad = prog_round(U0, w0, even_cols=(), tag=tag, stage_iters=70,
                                                budget_s=380, warm_words=words0[N:], even_rows=low)
        sup = {k: int((words2[:, 5*k:5*k+5] & 1).sum()) for k in range(15)}
        SUMMARY[f"round_{tag}"] = {"nlow_leaves": nlow, "e2_mHa": round(1e3*e2q, 4),
                                   "parity_violations": bad, "bit0_ones_per_batch": sup, "hist": hist}
        np.savez(WORK / f"words_{tag}.npz", angle_words=np.vstack([words0[:N], words2]),
                 W=wq, cols=np.array([], np.int64), low=low)
        if best is None or e2q < best[0]:
            best = (e2q, tag, words2, wq, np.array([], np.int64))
    except Exception:
        SUMMARY[f"round_{tag}_error"] = traceback.format_exc()[-1200:]
        log(f"{tag} failed:", traceback.format_exc()[-700:])
    dump()
for tag, ks in []:
    if time.time() - T0 > 2150:
        log(f"global budget: skipping {tag}"); break
    try:
        cols = EVERY_COLS(ks)
        words2, wq, e2q, hist, bad = prog_round(Uc, wc if tag == "cold" else w0, even_cols=cols,
                                                tag=tag, stage_iters=70, budget_s=330,
                                                warm_words=words0[N:])
        SUMMARY[f"round_{tag}"] = {"batches": ks, "ncols": int(len(cols)),
                                   "e2_mHa": round(1e3 * e2q, 4), "parity_violations": bad, "hist": hist}
        np.savez(WORK / f"words_{tag}.npz", angle_words=np.vstack([words0[:N], words2]),
                 W=wq, batches=np.asarray(ks), cols=cols)
        if best is None or e2q < best[0]:
            best = (e2q, tag, words2, wq, cols)
        if len(cols) and (best_even is None or e2q < best_even[0]):
            best_even = (e2q, tag, words2, wq, cols)
    except Exception:
        SUMMARY[f"round_{tag}_error"] = traceback.format_exc()[-1200:]
        log(f"{tag} failed:", traceback.format_exc()[-800:])
    dump()

# ------------------------------------------------------------------ stage 4: assemble + official
def assemble(words2, w, cols, tag):
    u_q = encode.decode(words2, edges, BROT).reshape(R, B, N)
    p = refine.Problem(u_q, w, ref, S, beta_1)
    W = refine.optimize_offsets(p, -p.sum_w, margin=0.002, maxiter=600)
    out = []
    for rnd in range(2):
        w_r, W = refine.rotate_columns(w, W, sweeps=2, seed=rnd, hops=6)
        p = refine.Problem(u_q, w_r, ref, S, beta_1)
        W = refine.optimize_offsets(p, W, margin=0.002, maxiter=600)
        h1p = p.h1(W)
        one = onebody_words(h1p)
        e1_free = onebody.error(one, h1p, edges, BROT)
        one[:, cols] &= ~1
        one = onebody.polish(one, h1p, edges, BROT, sweeps=25, even=cols)
        e1_even = onebody.error(one, h1p, edges, BROT)
        data = {"U": u_q, "W": w_r, "H2_I": W + w_r.sum(axis=1),
                "H1_I": np.asarray(bz["H1_I"]), "Hsym_lower": np.asarray(bz["Hsym_lower"]),
                "tree_edges": edges, "angle_words": np.vstack([one, words2])}
        m = refine.official(data, BROT)
        ok = (m["error_1"] <= 0.020 and m["error_2"] <= 0.020 and m["E_gap"] > 3.914898
              and m["Lambda"] > 49.0 and m["lambda_eff"] <= 47.0)
        log(f"  ASSEMBLE {tag} r{rnd}: e1={1e3*m['error_1']:.4f} e2={1e3*m['error_2']:.4f} mHa "
            f"Lam={m['Lambda']:.5f} gap={m['E_gap']:.9f} leff={m['lambda_eff']:.8f} ok={ok} "
            f"(one-body e1 free {1e3*e1_free:.3f} / even {1e3*e1_even:.3f})")
        out.append({"round": rnd, "metrics": m, "ok": bool(ok), "e1_onebody_free": 1e3 * e1_free,
                    "e1_onebody_even": 1e3 * e1_even})
        np.savez(WORK / f"cand_{tag}_r{rnd}.npz", **data)
    return out


todo = []
for cand in (best, best_even):
    if cand is not None and cand[1] not in [c[1] for c in todo]:
        todo.append(cand)
for cand in todo:
    e2b, tag, words2, wq, cols = cand
    if time.time() - T0 > 2900:
        log(f"global budget: skipping assemble {tag}"); break
    try:
        res = assemble(words2, wq, cols, tag)
        SUMMARY[f"assemble_{tag}"] = {"tag": tag, "ncols": int(len(cols)),
                                      "e2_in_mHa": round(1e3 * e2b, 4), "rounds": res,
                                      "any_ok": any(r["ok"] for r in res)}
        pass_ = [r for r in res if r["ok"]]
        if pass_:
            bp = min(pass_, key=lambda r: r["metrics"]["lambda_eff"])
            SUMMARY.setdefault("PASSES", []).append({"tag": tag, "ncols": int(len(cols)), **bp})
            log(f"PASS candidate: {tag} ({len(cols)} cols) leff={bp['metrics']['lambda_eff']:.8f}")
    except Exception:
        SUMMARY[f"assemble_{tag}_error"] = traceback.format_exc()[-1500:]
        log(f"assemble {tag} failed:", traceback.format_exc()[-900:])
    dump()
dump()
SUMMARY["done"] = True
dump()
log("ALL DONE")
