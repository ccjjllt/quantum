"""Chem shape set B: continuous floor of the B<=111 frontier, long L-BFGS runs.

Question: is the (R=9, B=111, C=46) shape *capacity* limited (continuous e2 >> 20 mHa)
or only badly optimised (prior run: 36.75 mHa, still descending at 1800 iters from a
212 mHa start)?

Phases
  A  shipped words -> continuous e2 sanity (must equal 19.9999985 mHa)
  B  reference: free-U floor at the shipped shape (9,127,46), 1000 iters
  C  (9,111,46) three warm starts:
       s1 leave-one-out e2 damage subset (the prior start)
       s2 merge the 16 weakest into their nearest kept direction (new)
       s3 drop the 16 smallest w-energy vectors (new)
     each 800 iters, best continued to 2600 iters
  D  (9,105,46) [10-bit selection frontier] from the best start, 1200 iters
  E  naive signed 7-bit rounding + w refit of the best continuous solution
     (only a measurement of the quantization wall; no polish when e2_cont > 24 mHa)

Costs are printed twice: fixed-loader (T += 6714) and linear-loader
(T += 2*3357*rows/1219) projections.
"""
import hashlib
import json
import math
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

t0 = time.time()
input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))
sys.path.insert(2, str(verifiers_dir / "dfthcsos"))

import kickmix as km  # noqa: E402,F401
from dfthcsos import verify as dfv  # noqa: E402
from dfthcsos.scoreinfra import dfthc_math as dm  # noqa: E402
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1  # noqa: E402
from dfthcsos.scoreinfra.reference import UPPER_ENERGY, load_fixed_shifts  # noqa: E402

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
words0 = np.asarray(z0["angle_words"], np.int64)
edges0 = np.asarray(z0["tree_edges"], np.int64)
w0 = np.asarray(z0["W"], np.float64)          # lowercase weights (R,B,C)
W0 = np.asarray(z0["H2_I"], np.float64) - w0.sum(axis=1)
R0, B0, C0 = w0.shape
N = 76
print(f"shipped R={R0} B={B0} C={C0} N={N} words={words0.shape}", flush=True)

inputs = dfv.load_inputs(npz_path)
ref = inputs.ref
S = inputs.S
beta_1 = inputs.beta_1
eta = int(ref["electrons"])

i_idx, j_idx = np.tril_indices(N)
m_mult = np.where(i_idx == j_idx, 1.0, math.sqrt(2.0))
t_ = np.asarray(ref["tei"], np.float64).copy()
d_ = np.arange(N)
t_[:, :, d_, d_] += 0.5 * S[:, :, None]
t_[d_, d_, :, :] += 0.5 * S[None, :, :]
T_pack = t_.reshape(N * N, N * N)[np.ix_(i_idx * N + j_idx, i_idx * N + j_idx)]
Tw = m_mult[:, None] * T_pack * m_mult[None, :]
T2 = float(np.sum(Tw ** 2))
del t_, T_pack

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

jax.config.update("jax_enable_x64", True)
jax.config.update("jax_default_matmul_precision", "highest")
print(f"jax {jax.__version__} {jax.devices()}", flush=True)
Tw_j = jnp.asarray(Tw, dtype=jnp.float64)
m_j = jnp.asarray(m_mult, dtype=jnp.float64)
ii_j = jnp.asarray(i_idx, dtype=jnp.int32)
jj_j = jnp.asarray(j_idx, dtype=jnp.int32)


@jax.custom_vjp
def e2_sq_A(A):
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


e2_sq_A.defvjp(_fwd, _bwd)


def e2_jax(U3, w):
    u = U3 / jnp.linalg.norm(U3, axis=2, keepdims=True)
    pairs = (u[:, :, ii_j] * u[:, :, jj_j]) * m_j[None, None, :]
    A = jnp.einsum("rbc,rbp->rcp", w, pairs).reshape(-1, Tw_j.shape[0])
    return jnp.sqrt(jnp.maximum(e2_sq_A(A), 1e-30))


def e2_np(U3, w):
    u = U3 / np.linalg.norm(U3, axis=2, keepdims=True)
    pairs = (u[:, :, i_idx] * u[:, :, j_idx]) * m_mult[None, None, :]
    A = np.einsum("rbc,rbp->rcp", w, pairs).reshape(-1, len(i_idx))
    return float(np.linalg.norm(A.T @ A - Tw))


def refit_w(U3, w_init, iters=1200):
    vg = jax.jit(jax.value_and_grad(lambda w: 0.5 * (e2_jax(jnp.asarray(U3), w) ** 2)))
    sc = max(float(np.std(w_init)), 1e-6)
    _ = vg(jnp.asarray(w_init))

    def fun(y):
        v, g = vg(jnp.asarray(y).reshape(w_init.shape) * sc)
        return float(v), np.asarray(g, np.float64).ravel() * sc

    res = minimize(fun, (w_init / sc).ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": iters, "maxcor": 30, "ftol": 1e-16, "gtol": 1e-13})
    w_opt = res.x.reshape(w_init.shape) * sc
    return w_opt, float(e2_jax(jnp.asarray(U3), jnp.asarray(w_opt)))


def fit_continuous(U_init, w_init, iters=800, tag="", log_every=100, curves=None):
    """Packed-pair L-BFGS on (U, w); logs e2 every log_every evals and records the curve."""
    n_u = U_init.size
    sc_w = max(float(np.std(w_init)), 1e-4)
    vg = jax.jit(jax.value_and_grad(lambda p: e2_jax(p[0], p[1] * sc_w)))
    p0 = (jnp.asarray(U_init), jnp.asarray(w_init / sc_w))
    _ = vg(p0)
    best = {"e2": e2_np(U_init, w_init), "U": U_init.copy(), "w": w_init.copy()}
    cnt = [0]
    ts = time.time()

    def fun(x):
        Un = x[:n_u].reshape(U_init.shape)
        ws = x[n_u:].reshape(w_init.shape)
        v, (gU, gw) = vg((jnp.asarray(Un), jnp.asarray(ws)))
        cnt[0] += 1
        if cnt[0] % log_every == 0:
            e = e2_np(Un, ws * sc_w)
            if e < best["e2"]:
                best.update(e2=e, U=Un.copy(), w=(ws * sc_w).copy())
            if curves is not None:
                curves.append([cnt[0], 1e3 * e, round(time.time() - ts, 1)])
            print(f"    {tag} {cnt[0]:5d}: {1e3*e:8.3f} mHa ({time.time()-ts:6.0f}s)", flush=True)
        return float(v), np.concatenate([np.asarray(gU, np.float64).ravel(),
                                         np.asarray(gw, np.float64).ravel()])

    x0 = np.concatenate([U_init.ravel(), (w_init / sc_w).ravel()])
    try:
        minimize(fun, x0, jac=True, method="L-BFGS-B",
                 options={"maxiter": iters, "maxfun": 2 * iters, "maxcor": 30,
                          "ftol": 1e-15, "gtol": 1e-11})
    except Exception as exc:  # noqa: BLE001
        print(f"    {tag} fit stopped: {exc!r}", flush=True)
    # final exact evaluation of the returned point
    e_fin = e2_np(best["U"], best["w"])
    if e_fin < best["e2"]:
        best["e2"] = e_fin
    return best["U"], best["w"], best["e2"], round(time.time() - ts, 1), cnt[0]


def decode(words_mat, brot=7, n=N):
    th = words_mat / float(1 << (brot - 1))
    c, s = np.cos(np.pi * th), np.sin(np.pi * th)
    u = np.zeros((th.shape[0], n))
    u[:, 0] = 1.0
    runs, cur, used = [], [], set()
    for k, (p, q) in enumerate(edges0):
        if p in used or q in used:
            runs.append(np.array(cur))
            cur, used = [], set()
        cur.append(k)
        used.update((int(p), int(q)))
    runs.append(np.array(cur))
    for ts_ in runs:
        p, q = edges0[ts_, 0], edges0[ts_, 1]
        up, uq = u[:, p].copy(), u[:, q].copy()
        u[:, p] = c[:, ts_] * up - s[:, ts_] * uq
        u[:, q] = s[:, ts_] * up + c[:, ts_] * uq
    return u


class Problem:
    def __init__(self, u, w):
        self.u, self.w = u, w
        self.sum_w, self.l1_w = w.sum(axis=1), np.abs(w).sum(axis=1)
        self.h1_base = np.asarray(ref["h1_thc"], np.float64) - 0.5 * eta * S + beta_1 * np.eye(N)
        self.energy = UPPER_ENERGY - ref["ecore"] + eta * beta_1

    def h1(self, W):
        k = np.einsum("rc,rbc->rb", W, self.w)
        return self.h1_base - np.einsum("rb,rbp,rbq->pq", k, self.u, self.u, optimize=True)

    def evaluate(self, W):
        vals, vecs = np.linalg.eigh(self.h1(W))
        G = (vecs * np.sign(vals)) @ vecs.T
        c = np.einsum("rbp,pq,rbq->rb", self.u, G, self.u, optimize=True)
        gap = self.energy + np.abs(vals).sum() - vals.sum() + 0.5 * np.sum(W ** 2)
        lam = np.abs(vals).sum() + 0.25 * np.sum((self.l1_w + np.abs(W + self.sum_w)) ** 2)
        d_abs = -np.einsum("rb,rbc->rc", c, self.w)
        return (float(gap), float(lam), d_abs + self.sum_w + W,
                d_abs + 0.5 * (self.l1_w + np.abs(W + self.sum_w)) * np.sign(W + self.sum_w))


def opt_offsets(p, W, margin=2e-3, maxiter=600):
    floor = 3.914898 + margin
    shape = W.shape

    def obj(x):
        gap, lam, gg, gl = p.evaluate(x.reshape(shape))
        rad = gap * (2.0 * lam - gap)
        if rad <= 0:
            return 1e12, np.zeros_like(x)
        f = 0.5 * math.log(rad)
        g = ((lam - gap) * gg + gap * gl) / rad
        if gap < floor:
            f += 1e5 * (floor - gap) ** 2
            g = g - 2e5 * (floor - gap) * gg
        if lam < 49.01:
            f += 1e5 * (49.01 - lam) ** 2
            g = g - 2e5 * (49.01 - lam) * gl
        return f, g.ravel()

    res = minimize(obj, W.ravel(), jac=True, method="L-BFGS-B",
                   options={"maxiter": maxiter, "maxcor": 20, "ftol": 1e-14, "gtol": 1e-9})
    return res.x.reshape(shape)


BASE_SCORE = 251089554.74
Q_ANG = 287
FIXED_LOADER_T = 6714.0
BASE_ROWS = 1219
BASE_PER_PASS = 3357.0


def cost_of(R, B, C, lam, mode="fixed"):
    hc = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=10, beta=7)
    htof = int(hc.outer_state_prep() + hc.inner_state_prep() + hc.givens_rotations())
    hq = (hc.outer_state_prep_qubit_cost()["persistent"]
          + hc.inner_state_prep_qubit_cost()["persistent"])
    ht = max(hc.outer_state_prep_qubit_cost()["temporary"],
             hc.inner_state_prep_qubit_cost()["temporary"])
    rows = N + R * B
    q_tot = hq + (35 if rows > 1024 else 34) + max(ht, Q_ANG)
    t_loader = FIXED_LOADER_T if mode == "fixed" else 2.0 * BASE_PER_PASS * rows / BASE_ROWS
    t_tot = htof + t_loader
    return dict(mode=mode, heurT=htof, loaderT=round(t_loader, 1), T=round(t_tot, 1),
                Q=q_tot, rows=rows, score=lam * t_tot * q_tot,
                ratio=lam * t_tot * q_tot / BASE_SCORE)


def metrics_cont(U2, w, W):
    """Continuous official metrics: one-body rows are exact eigenvectors of h1_prime."""
    u = U2 / np.linalg.norm(U2, axis=2, keepdims=True)
    X = dm.reconstruct_x(u, w)
    X = np.tril(X) + np.swapaxes(np.tril(X, k=-1), -1, -2)
    h1p = dm.build_h1_prime(np.asarray(ref["h1_thc"], np.float64), S, beta_1, eta, W, X)
    _, vecs = np.linalg.eigh(h1p)
    rows = np.vstack([vecs.T, u.reshape(-1, N)])
    return dm.evaluate_dfthc_vectors(rows, w, W, S, beta_1, ref, energy_upper=UPPER_ENERGY)


def price(tag, R, B, C, U2, w, extra=None):
    try:
        p = Problem(U2 / np.linalg.norm(U2, axis=2, keepdims=True), w)
        W = opt_offsets(p, np.zeros((R, C)))
        m = metrics_cont(U2, w, W)
    except Exception:  # noqa: BLE001
        rec = dict(tag=tag, shape=[R, B, C], rows=N + R * B, error=traceback.format_exc()[-1200:])
        if extra:
            rec.update(extra)
        print(f"  {tag:26s} PRICE FAILED {rec['error'][-300:]}", flush=True)
        return rec
    rec = dict(tag=tag, shape=[R, B, C], rows=N + R * B,
               e1_mHa=1e3 * float(m["error_1"]), e2_mHa=1e3 * float(m["error_2"]),
               Lambda=float(m["Lambda"]), E_gap=float(m["E_gap"]),
               lambda_eff=float(m["lambda_eff"]),
               cost_fixed=cost_of(R, B, C, float(m["lambda_eff"]), "fixed"),
               cost_linear=cost_of(R, B, C, float(m["lambda_eff"]), "linear"))
    if extra:
        rec.update(extra)
    cf, cl = rec["cost_fixed"], rec["cost_linear"]
    print(f"  {tag:26s} R={R} B={B} C={C:2d} rows={rec['rows']:4d} "
          f"e1={rec['e1_mHa']:9.4f} e2={rec['e2_mHa']:9.3f} lam_eff={rec['lambda_eff']:9.4f} "
          f"fixed {cf['score']/1e6:8.2f}M ({cf['ratio']:.4f}) "
          f"linear {cl['score']/1e6:8.2f}M ({cl['ratio']:.4f})", flush=True)
    return rec


summary = {"phases": {}, "curves": {}}

try:
    # ---------------------------------------------------------------- A
    print("\n=== A: shipped words continuous sanity ===", flush=True)
    u_all = decode(words0)
    ob, tb0 = u_all[:N], u_all[N:].reshape(R0, B0, N)
    m_shipped = metrics_cont(tb0, w0, W0)
    e2_ship = e2_np(tb0, w0)
    print(f"  shipped e2 {1e3*float(m_shipped['error_2']):.6f} mHa  "
          f"packed {1e3*e2_ship:.6f} mHa  e1 {1e3*float(m_shipped['error_1']):.4f}", flush=True)
    summary["phases"]["A"] = dict(e2_mHa=1e3 * float(m_shipped["error_2"]),
                                  e2_packed_mHa=1e3 * e2_ship,
                                  e1_mHa=1e3 * float(m_shipped["error_1"]),
                                  Lambda=float(m_shipped["Lambda"]),
                                  E_gap=float(m_shipped["E_gap"]),
                                  lambda_eff=float(m_shipped["lambda_eff"]))
    assert abs(e2_ship - float(m_shipped["error_2"])) < 2e-9

    # ---------------------------------------------------------------- B
    print("\n=== B: carry the v1 continuous B=127 solution (14.93 mHa) ===", flush=True)
    prev = next((q for q in input_root.rglob("cont_9_127_46.npz")), None)
    U127c = w127c = None
    if prev is not None:
        zz = np.load(prev)
        U127c, w127c = np.asarray(zz["U"], np.float64), np.asarray(zz["w"], np.float64)
        print(f"  loaded {prev}  U{U127c.shape} w{w127c.shape}", flush=True)
        assert U127c.shape == (9, 127, 76) and w127c.shape == (9, 127, 46)
        summary["phases"]["B_loaded"] = dict(path=str(prev),
                                             e2_mHa=1e3 * e2_np(U127c, w127c))
    else:
        print("  v1 output not mounted: falling back to shipped words only", flush=True)

    # ---------------------------------------------------------------- helpers
    def damage_drop(U, w, keepB):
        """Keep the `keepB` vectors whose removal would hurt e2 least (leave-one-out)."""
        R, B, _ = w.shape
        u = U / np.linalg.norm(U, axis=2, keepdims=True)
        pairs = (u[:, :, i_idx] * u[:, :, j_idx]) * m_mult[None, None, :]
        A = np.einsum("rbc,rbp->rcp", w, pairs)
        A2 = A.reshape(-1, len(i_idx))
        Rres = A2.T @ A2 - Tw
        drop = np.zeros((R, B))
        for r in range(R):
            for b in range(B):
                pv, wv = pairs[r, b], w[r, b]
                wa = wv @ A[r]
                delta = -(np.outer(pv, wa) + np.outer(wa, pv)) + float(wv @ wv) * np.outer(pv, pv)
                drop[r, b] = float(np.linalg.norm(Rres + delta)) - float(np.linalg.norm(Rres))
        keep = np.stack([np.sort(np.setdiff1d(np.arange(B), np.argsort(drop[r])[:B - keepB]))
                         for r in range(R)])
        assert keep.shape == (R, keepB), keep.shape
        return keep, drop

    def merge_into(U, w, keep):
        """Fold dropped vectors into their nearest kept direction (rank-1 merge)."""
        R, B, _ = w.shape
        Rk, Bk = keep.shape
        u = U / np.linalg.norm(U, axis=2, keepdims=True)
        out = np.take_along_axis(u, keep[:, :, None], axis=1).copy()
        for r in range(R):
            acc = {int(k): np.zeros((N, N)) for k in keep[r]}
            for b in np.setdiff1d(np.arange(B), keep[r]):
                cos = np.abs(u[r, keep[r]] @ u[r, b])
                k = int(keep[r][int(np.argmax(cos))])
                for c in range(w.shape[2]):
                    acc[k] += w[r, b, c] * np.outer(u[r, b], u[r, b])
            for k, M in acc.items():
                ev, evec = np.linalg.eigh(M)
                out[r, np.where(keep[r] == k)[0][0]] = evec[:, -1]
        wk = np.take_along_axis(w, keep[:, :, None], axis=1).copy()
        return out, wk

    # ---------------------------------------------------------------- C
    print("\n=== C: (9,111,46) warm starts ===", flush=True)
    starts = {}
    if U127c is not None:
        k127, _ = damage_drop(U127c, w127c, 111)
        U_s0, w_s0 = np.take_along_axis(U127c, k127[:, :, None], axis=1).copy(), \
            np.take_along_axis(w127c, k127[:, :, None], axis=1).copy()
        starts["s0_cont127_drop"] = (U_s0, w_s0)
        print(f"  s0 continuous-127 subset start: {1e3*e2_np(U_s0, w_s0):.2f} mHa", flush=True)
    k_words, _ = damage_drop(tb0, w0, 111)
    U_s1, w_s1 = np.take_along_axis(tb0, k_words[:, :, None], axis=1).copy(), \
        np.take_along_axis(w0, k_words[:, :, None], axis=1).copy()
    starts["s1_words_subset"] = (U_s1, w_s1)
    print(f"  s1 shipped-words subset start: {1e3*e2_np(U_s1, w_s1):.2f} mHa", flush=True)
    U_m, w_m = merge_into(tb0, w0, k_words)
    starts["s2_merge"] = (U_m, w_m)
    print(f"  s2 merge start: {1e3*e2_np(U_m, w_m):.2f} mHa", flush=True)

    results, best = {}, None
    for name, (Ustart, w_s) in starts.items():
        assert Ustart.shape[1] == 111, Ustart.shape
        w_r, e_r = refit_w(Ustart, w_s, iters=250)
        cur = []
        Uf, wf, ef, sec, nev = fit_continuous(Ustart, w_r, iters=700, tag=name, curves=cur)
        summary["curves"][name] = cur
        results[name] = dict(e2_start_mHa=1e3 * e2_np(Ustart, w_s),
                             e2_refit_mHa=1e3 * e_r, e2_fit_mHa=1e3 * ef,
                             fit_s=sec, evals=nev)
        print(f"  {name}: refit {1e3*e_r:.2f} -> fit {1e3*ef:.2f} mHa", flush=True)
        if best is None or ef < best[2]:
            best = (Uf, wf, ef, name)
    Ub111, wb111, best_e, best_name = best
    cur = []
    Ub111, wb111, e2_111, sec, nev = fit_continuous(Ub111, wb111, iters=1300,
                                                    tag=f"{best_name}_cont", curves=cur)
    summary["curves"]["best_continued"] = summary["curves"][best_name] + cur
    results["best"] = dict(start=best_name, e2_cont_mHa=1e3 * e2_111,
                           extra_s=sec, extra_evals=nev)
    assert Ub111.shape == (9, 111, 76), Ub111.shape
    summary["phases"]["C_111"] = price("B=111 C=46 cont", 9, 111, 46, Ub111, wb111,
                                       extra=dict(**results))
    np.savez("/kaggle/working/cont_9_111_46_long.npz", U=Ub111, w=wb111)

    # ---------------------------------------------------------------- D
    print("\n=== D: (9,105,46) 10-bit selection frontier ===", flush=True)
    k105, _ = damage_drop(Ub111, wb111, 105)
    U105 = np.take_along_axis(Ub111, k105[:, :, None], axis=1).copy()
    w105 = np.take_along_axis(wb111, k105[:, :, None], axis=1).copy()
    assert U105.shape == (9, 105, 76), U105.shape
    w105, e105r = refit_w(U105, w105, iters=250)
    cur = []
    U105, w105, e2_105, sec, nev = fit_continuous(U105, w105, iters=900, tag="B105", curves=cur)
    summary["curves"]["B105"] = cur
    summary["phases"]["D_105"] = price("B=105 C=46 cont", 9, 105, 46, U105, w105,
                                       extra=dict(e2_start_mHa=1e3 * e2_np(U105, w105),
                                                  refit_mHa=1e3 * e105r, fit_mHa=1e3 * e2_105,
                                                  fit_s=sec, evals=nev))
    np.savez("/kaggle/working/cont_9_105_46.npz", U=U105, w=w105)

    # ---------------------------------------------------------------- E
    print("\n=== E: 7-bit signed rounding measurement ===", flush=True)

    def naive_words(vectors, brot=7):
        a = np.array(vectors, np.float64)
        a /= np.linalg.norm(a, axis=1, keepdims=True)
        theta = np.zeros((len(a), len(edges0)))
        for t in range(len(edges0) - 1, -1, -1):
            p, q = edges0[t]
            s = np.where(a[:, p] > 0, 1.0, np.where(a[:, p] < 0, -1.0,
                                                     np.where(a[:, q] > 0, -1.0, 1.0)))
            theta[:, t] = np.arctan2(s * a[:, q], s * a[:, p])
            a[:, p] = s * np.hypot(a[:, p], a[:, q])
            a[:, q] = 0.0
        sc = 1 << (brot - 1)
        k = np.clip(np.round(theta / np.pi * sc), -sc // 2, sc // 2 - 1).astype(np.int64)
        return k % (1 << brot)

    E = {}
    for tag, (Uu, ww, BX) in {"B111": (Ub111, wb111, 111), "B105": (U105, w105, 105)}.items():
        wd = naive_words(Uu.reshape(-1, N)).reshape(R0, BX, N - 1)
        ud = decode(wd.reshape(-1, N - 1)).reshape(R0, BX, N)
        w_r, e_r = refit_w(ud, ww, iters=400)
        p = Problem(ud / np.linalg.norm(ud, axis=2, keepdims=True), w_r)
        Wq = opt_offsets(p, np.zeros((R0, C0)))
        m = metrics_cont(ud, w_r, Wq)
        E[tag] = dict(e2_cont_mHa=1e3 * e2_np(Uu, ww), e2_round_mHa=1e3 * e_r,
                      e2_mHa=1e3 * float(m["error_2"]),
                      lambda_eff=float(m["lambda_eff"]),
                      cost_fixed=cost_of(9, BX, C0, float(m["lambda_eff"]), "fixed"),
                      cost_linear=cost_of(9, BX, C0, float(m["lambda_eff"]), "linear"))
        print(f"  {tag} cont {E[tag]['e2_cont_mHa']:.2f} -> rounded+refit "
              f"{1e3*float(m['error_2']):.2f} mHa lam_eff {float(m['lambda_eff']):.4f}", flush=True)
        np.savez(f"/kaggle/working/round7_{BX}.npz", words=wd, w=w_r, W=Wq)
    summary["phases"]["E_round"] = E
except Exception:
    summary["error"] = traceback.format_exc()
    print(summary["error"], flush=True)

summary["elapsed_s"] = round(time.time() - t0, 1)
with open("/kaggle/working/summary.json", "w") as f:
    json.dump(summary, f, indent=1, default=float)
print("\nDONE", summary["elapsed_s"], flush=True)
print(json.dumps(summary, indent=1, default=float)[:14000], flush=True)
