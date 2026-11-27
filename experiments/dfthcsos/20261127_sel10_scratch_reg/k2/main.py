"""Turn 7 — regularized `sel=10` training recipes on Kaggle CPU (multi-arm benchmark).

Arms (all on the packed-pair objective e2 = ||A^T A - T_w||, A = [sum_b w_bc u_b u_b^T]):
  1  smooth staged basis fade, 127 -> 122 -> 117 -> 112 -> 108 -> 105, from v27 (9,127,46):
     weights of the dropped bases are faded 1 -> 0 while Adam refits the rest (middle.py's
     recipe), objective e2 + kappa*D(w), then float64 L-BFGS with kappa > 0.
  3  variable projection: alternate an exact quartic W refit (K4/Qb forms) with Adam steps on U
     only, both with kappa*D(w), then L-BFGS.
  2  from-scratch control: random orthogonal U + scaled W on (10,94,46), AdamW-style warmup +
     cosine decay, kappa*D(w) (tests the NR-0461 basin claim on this objective).

D(w) = 0.5 * sum_rc [(sum_b |w|)^2 - (sum_b w)^2] (zero iff every square is PSD).
lambda_eff is measured with the offsets solved by refine.optimize_offsets (k1's cont_lambda).
"""
import json, math, os, sys, time, traceback, types, zipfile
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

T0 = time.time()
WORK = Path("/kaggle/working")
SUMMARY = {}
N, P2 = 76, 2926
KAPPA = 3e-5
DEADLINE = 2.3 * 3600.0          # global wall budget (seconds since T0)


def until(frac: float) -> float:
    """Absolute epoch time at `frac` of the global budget (all deadline checks use this)."""
    return T0 + min(frac, 1.0) * DEADLINE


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

# ---------------------------------------------------------------- source table (v27, else v23)
zips = sorted([p for p in input_root.rglob("submission.zip")], key=lambda p: -p.stat().st_size)
log(f"zips: {[(str(p), p.stat().st_size) for p in zips]}")
pref = None
for tag in ("25906", "25737"):
    for p in zips:
        if tag in str(p):
            pref = p
            break
    if pref is not None:
        break
BASE = pref or (zips[0] if zips else None)
assert BASE is not None, "no submission.zip attached"
with zipfile.ZipFile(BASE) as z:
    hits = [n for n in z.namelist() if n.endswith("dfthcsos/submission.npz")]
    z.extract(hits[0], "/tmp/src")
SRC = np.load("/tmp/src/" + hits[0], allow_pickle=False)
U_src = np.asarray(SRC["U"], np.float64)
W_src = np.asarray(SRC["W"], np.float64)
Rs, Bs, Ns = U_src.shape
Cs = W_src.shape[2]
log(f"source {BASE.name}: U{U_src.shape} W{W_src.shape}")
SUMMARY["source"] = {"zip": BASE.name, "U": list(U_src.shape), "W": list(W_src.shape)}
assert Ns == N and Rs == 9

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
    u = U3 / np.linalg.norm(U3, axis=2, keepdims=True)
    pa = pair_rows(u.reshape(-1, N)).reshape(R, B, P2)
    A = np.einsum("rbc,rbp->rcp", W, pa).reshape(-1, P2)
    return float(np.linalg.norm(A.T @ A - Tw))


def Dw(w):
    return float(0.5 * np.sum(np.sum(np.abs(w), axis=1) ** 2 - np.sum(w, axis=1) ** 2))


def lam_eff(U3, W):
    R, B, _ = U3.shape
    u = U3 / np.linalg.norm(U3, axis=2, keepdims=True)
    p = refine.Problem(u, W, REF, S, beta_1)
    Wup = refine.optimize_offsets(p, -p.sum_w, margin=0.002, maxiter=400)
    h1p = p.h1(Wup)
    _, vec = np.linalg.eigh(h1p)
    u_all = np.vstack([vec.T, u.reshape(-1, N)])
    m = dm.evaluate_dfthc_vectors(u_all, W, Wup, S, beta_1, REF, energy_upper=-22140.27335)
    return {k: (float(v) if not isinstance(v, bool) else bool(v)) for k, v in m.items()}


def report_metrics(tag, U3, W, curve, evals, full=True):
    e2 = eval_e2(U3, W)
    d = Dw(W)
    rec = {"arm": tag, "evals": int(evals), "e2_mHa": round(1e3 * e2, 4), "D": round(d, 4),
           "t": round(time.time() - T0, 1)}
    if not full:
        curve.write(json.dumps(rec) + "\n"); curve.flush()
        log(f"  [{tag}] ev {evals:6d} e2 {1e3*e2:8.3f} mHa  D {d:8.3f}")
        return rec
    try:
        ml = lam_eff(U3, W)
        rec.update(lam_eff=round(ml["lambda_eff"], 4), Lambda=round(ml["Lambda"], 3),
                   E_gap=round(ml["E_gap"], 6))
        log(f"  [{tag}] ev {evals:6d} e2 {1e3*e2:8.3f} mHa  D {d:8.3f}  lam_eff {ml['lambda_eff']:7.3f}"
            f"  Lambda {ml['Lambda']:7.2f}")
    except Exception:
        log(f"  [{tag}] ev {evals:6d} e2 {1e3*e2:8.3f} mHa  D {d:8.3f}  (lam_eff failed)")
    curve.write(json.dumps(rec) + "\n"); curve.flush()
    return rec


# ---------------------------------------------------------------- objective with mask + kappa
def make_loss(mask=None, kappa=KAPPA):
    """mask: (R,1,1) or (R,B,1) multiplier on w; s fades it (passed at call time)."""
    def loss(U, w, s):
        m = 1.0 if mask is None else (mask + s * (1.0 - mask))
        we = w * m
        u = U / jnp.linalg.norm(U, axis=2, keepdims=True)
        pa = (u[:, :, ii_j] * u[:, :, jj_j]) * mm_j[None, None, :]
        A = jnp.einsum("rbc,rbp->rcp", we, pa).reshape(-1, P2)
        e2 = jnp.sqrt(jnp.maximum(e2sq(A), 1e-30))
        aw = jnp.sqrt(we * we + 1e-12)
        D = 0.5 * jnp.sum(jnp.sum(aw, axis=1) ** 2 - jnp.sum(we, axis=1) ** 2)
        return e2 + kappa * D, (e2, D)
    return loss


def adam_fit(theta, steps, sched, mask=None, kappa=KAPPA, tag="", curve=None, evals0=0,
             lr=3e-3, lr_final=2e-4, b1=0.9, b2=0.999, eps=1e-8, log_every=200, deadline=None):
    """Minimal Adam on (U, w) with a manual warmup+decay schedule (no optax dependency)."""
    loss = make_loss(mask, kappa)
    vg = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))
    U, w = theta
    mU, vU = np.zeros_like(U), np.zeros_like(U)
    mw, vw = np.zeros_like(w), np.zeros_like(w)
    ev = evals0
    best = (eval_e2(U, w), U.copy(), w.copy())
    warm = max(10, steps // 20)
    t_s = time.time()
    for i in range(steps):
        s = sched(i)
        if i < warm:
            cur = lr * (i + 1) / warm
        else:
            frac = (i - warm) / max(1, steps - warm)
            cur = lr * (lr_final / lr) ** frac
        (val, (e2v, Dv)), (gU, gw) = vg(jnp.asarray(U), jnp.asarray(w), jnp.asarray(s))
        val = float(val); ev += 1
        gU = np.asarray(gU, np.float64); gw = np.asarray(gw, np.float64)
        mU = b1 * mU + (1 - b1) * gU; vU = b2 * vU + (1 - b2) * gU * gU
        mw = b1 * mw + (1 - b1) * gw; vw = b2 * vw + (1 - b2) * gw * gw
        c1 = 1 - b1 ** (i + 1); c2 = 1 - b2 ** (i + 1)
        U = U - cur * (mU / c1) / (np.sqrt(vU / c2) + eps)
        w = w - cur * (mw / c1) / (np.sqrt(vw / c2) + eps)
        if (i + 1) % log_every == 0 or i == steps - 1:
            e = eval_e2(U, w)
            if e < best[0]:
                best = (e, U.copy(), w.copy())
            log(f"  [{tag}] step {i+1:5d}/{steps} s={s:.2f} e2 {1e3*e:8.3f} mHa  D {Dw(w):7.3f}"
                f"  lr {cur:.2e}  ({time.time()-t_s:.0f}s, {ev/max(1e-9,time.time()-t_s):.2f} ev/s)")
            if curve is not None:
                curve.write(json.dumps({"arm": tag, "evals": ev, "e2_mHa": round(1e3 * e, 4),
                                        "D": round(Dw(w), 4), "s": s,
                                        "t": round(time.time() - T0, 1)}) + "\n"); curve.flush()
        if deadline is not None and time.time() > deadline:
            log(f"  [{tag}] deadline at step {i+1}"); break
    e = eval_e2(U, w)
    if e < best[0]:
        best = (e, U.copy(), w.copy())
    return best[1], best[2], ev, best[0]


def lbfgs_fit(theta, max_sec, tag="", curve=None, evals0=0, kappa=KAPPA, mask=None):
    U0, w0 = theta
    R, B, _ = U0.shape
    C = w0.shape[2]
    n_u = U0.size
    loss = make_loss(mask, kappa)
    vg = jax.jit(jax.value_and_grad(loss, argnums=(0, 1), has_aux=True))
    best = {"e2": eval_e2(U0, w0), "U": U0.copy(), "w": w0.copy()}
    cnt = [evals0]
    t_s = time.time()

    class Budget(Exception):
        pass

    def fun(x):
        U = x[:n_u].reshape(R, B, N); w = x[n_u:].reshape(R, B, C)
        (val, _), (gU, gw) = vg(jnp.asarray(U), jnp.asarray(w), jnp.asarray(0.0))
        cnt[0] += 1
        if cnt[0] % 25 == 0:
            e = eval_e2(U, w)
            if e < best["e2"]:
                best.update(e2=e, U=U.copy(), w=w.copy())
        if cnt[0] % 200 == 0 and curve is not None:
            curve.write(json.dumps({"arm": tag, "evals": cnt[0], "e2_mHa": round(1e3 * best["e2"], 4),
                                    "D": round(Dw(best["w"]), 4),
                                    "t": round(time.time() - T0, 1)}) + "\n"); curve.flush()
            log(f"  [{tag}] lbfgs ev {cnt[0]:6d} best {1e3*best['e2']:8.3f} mHa "
                f"({cnt[0]/max(1e-9,time.time()-t_s):.2f} ev/s)")
        if time.time() - t_s > max_sec or time.time() > until(1.0):
            raise Budget
        return float(val), np.concatenate([np.asarray(gU, np.float64).ravel(),
                                          np.asarray(gw, np.float64).ravel()])

    try:
        minimize(fun, np.concatenate([U0.ravel(), w0.ravel()]), jac=True, method="L-BFGS-B",
                 options={"maxiter": 10 ** 7, "maxfun": 2 * 10 ** 7, "maxcor": 30,
                          "ftol": 1e-15, "gtol": 1e-12})
    except Budget:
        pass
    log(f"  [{tag}] lbfgs done: best {1e3*best['e2']:.3f} mHa after {cnt[0]} evals")
    return best["U"], best["w"], cnt[0], best["e2"]


def base_importance(w):
    return (w ** 2).sum(axis=2)          # (R,B) per-base energy over copies


# ================================================================ Arm 1: smooth basis fade
curve = open(WORK / "curve.jsonl", "a")
RES = {}
t_arm = time.time()
try:
    seeded = None
    for cand in input_root.rglob("arm1_fade105.npz"):
        seeded = cand
        break
    if seeded is not None:
        z = np.load(seeded)
        U, w = np.asarray(z["U"], np.float64), np.asarray(z["W"], np.float64)
        log(f"CONTINUING arm1 from {seeded}: U{U.shape} W{w.shape} e2 {1e3*eval_e2(U,w):.2f} mHa")
    else:
        U, w = U_src.copy(), W_src.copy()
    R, B, C = U.shape[0], U.shape[1], W_src.shape[2]
    ev = 0
    report_metrics("arm1_seed", U, w, curve, ev)
    stages = [] if seeded is not None else [122, 117, 112, 108, 105]
    FADE, STAGE_FIT = 260, 130
    for target in stages:
        if time.time() > until(0.45):
            log("arm1: deadline before stage", target); break
        imp = base_importance(w)
        keep = np.argsort(-imp, axis=1)[:, :target]           # (R,target) ascending original idx
        m = np.zeros((R, B, 1))
        rows = np.arange(R)[:, None]
        m[rows, keep, 0] = 1.0
        mask = jnp.asarray(m)
        U, w, ev, e2 = adam_fit((U, w), FADE, lambda i: max(0.0, 1.0 - i / FADE), mask=mask,
                                tag=f"arm1_fade{target}", curve=curve, evals0=ev, log_every=65,
                                deadline=until(0.55))
        U = np.take_along_axis(U, keep[:, :, None], axis=1)
        w = np.take_along_axis(w, keep[:, :, None], axis=1)
        B = target
        U, w, ev, e2 = adam_fit((U, w), STAGE_FIT, lambda i: 0.0, mask=None,
                                tag=f"arm1_fit{target}", curve=curve, evals0=ev, log_every=65,
                                deadline=until(0.55))
        report_metrics(f"arm1_stage{target}", U, w, curve, ev, full=(target == stages[-1]))
    U, w, ev, e2 = lbfgs_fit((U, w), max_sec=max(60.0, min(1250.0, until(0.55) - time.time())),
                             tag="arm1_lbfgs", curve=curve, evals0=ev)
    rec = report_metrics("ARM1_final", U, w, curve, ev)
    np.savez(WORK / "arm1_fade105.npz", U=U, W=w, H2_I=w.sum(axis=1))
    RES["arm1"] = rec
    SUMMARY["arms"] = RES
    dump()
    log(f"ARM1 final: {json.dumps(rec)}")
    ARM1 = (U.copy(), w.copy())
except Exception:
    SUMMARY["arm1_error"] = traceback.format_exc()[-1500:]
    log("arm1 failed:", traceback.format_exc()[-900:])
    ARM1 = None
    dump()

# ================================================================ Arm 3: variable projection
try:
    if ARM1 is not None and time.time() < until(0.75):
        U, w = ARM1[0].copy(), ARM1[1].copy()
        R, B, C = U.shape
        ev = 0

        def quartic_w(U, w, iters=60):
            """Exact fast W refit at fixed U (K4/Qb forms) - the 'W' half of varpro."""
            u = U / np.linalg.norm(U, axis=2, keepdims=True)
            pa = (u[:, :, ii] * u[:, :, jj]) * mm[None, None, :]
            fu = u.reshape(R * B, N)
            K4 = jnp.asarray(((fu @ fu.T) ** 2).reshape(R, B, R, B), dtype=jnp.float64)
            fp = pa.reshape(R * B, -1)
            TP = Tw @ fp.T
            Qb = np.stack([fp[r * B:(r + 1) * B] @ TP[:, r * B:(r + 1) * B] for r in range(R)])
            Qb = jnp.asarray(0.5 * (Qb + Qb.swapaxes(1, 2)), dtype=jnp.float64)
            sc = max(float(np.std(w)), 1e-6)

            @jax.jit
            def vg(y):
                def loss(yy):
                    ww = yy.reshape(R, B, C) * sc
                    V = jnp.einsum("rbsd,sdk->rbsk", K4, ww)
                    G = jnp.einsum("rbc,rbsk->rcsk", ww, V)
                    return jnp.sum(G * G) - 2.0 * jnp.einsum("rbc,rbd,rdc->", ww, Qb, ww) + T2
                return jax.value_and_grad(loss)(y)

            y0 = jnp.asarray((w / sc).ravel(), dtype=jnp.float64)
            _ = vg(y0)
            res = minimize(lambda y: (lambda v, g: (float(v), np.asarray(g, np.float64)))(*vg(jnp.asarray(y))),
                           np.asarray(y0), jac=True, method="L-BFGS-B",
                           options={"maxiter": iters, "maxcor": 30, "ftol": 1e-16, "gtol": 1e-13})
            return res.x.reshape(R, B, C) * sc

        w = quartic_w(U, w, iters=120)
        log(f"  [arm3] exact W refit: e2 {1e3*eval_e2(U, w):.3f} mHa  D {Dw(w):.3f}")
        for rnd in range(3):
            if time.time() > until(0.90):
                break
            U, w, ev, e2 = adam_fit((U, w), 240, lambda i: 0.0, mask=None, tag=f"arm3_U{rnd}",
                                    curve=curve, evals0=ev, lr=1e-3, lr_final=1e-4, log_every=60,
                                    deadline=until(0.90))
            w = quartic_w(U, w, iters=80)
            log(f"  [arm3] round {rnd}: e2 {1e3*eval_e2(U, w):.3f} mHa  D {Dw(w):.3f}")
            report_metrics(f"arm3_r{rnd}", U, w, curve, ev)
        U, w, ev, e2 = lbfgs_fit((U, w), max_sec=max(60.0, min(650.0, until(0.90) - time.time())),
                                 tag="arm3_lbfgs", curve=curve, evals0=ev)
        rec = report_metrics("ARM3_final", U, w, curve, ev)
        np.savez(WORK / "arm3_varpro.npz", U=U, W=w, H2_I=w.sum(axis=1))
        RES["arm3"] = rec
        SUMMARY["arms"] = RES
        dump()
        log(f"ARM3 final: {json.dumps(rec)}")
except Exception:
    SUMMARY["arm3_error"] = traceback.format_exc()[-1500:]
    log("arm3 failed:", traceback.format_exc()[-900:])
    dump()

# ================================================================ Arm 2: from-scratch control
try:
    if time.time() < until(0.93):
        R2, B2, C2 = 10, 94, 46
        rng = np.random.default_rng(0)
        U = np.zeros((R2, B2, N))
        for r in range(R2):
            Q, _ = np.linalg.qr(rng.normal(size=(B2, N)))
            U[r] = Q
        w = 0.02 * rng.normal(size=(R2, B2, C2))
        log(f"  [arm2] from-scratch (10,94,46): e2 {1e3*eval_e2(U, w):.1f} mHa, D {Dw(w):.3f}")
        ev = 0
        report_metrics("arm2_seed", U, w, curve, ev, full=False)
        U, w, ev, e2 = adam_fit((U, w), 700, lambda i: 0.0, mask=None, tag="arm2_scratch",
                                curve=curve, evals0=ev, lr=2e-3, lr_final=1e-4, log_every=100,
                                deadline=until(1.0))
        rec = report_metrics("ARM2_final", U, w, curve, ev)
        np.savez(WORK / "arm2_scratch.npz", U=U, W=w, H2_I=w.sum(axis=1))
        RES["arm2"] = rec
        SUMMARY["arms"] = RES
        dump()
        log(f"ARM2 final: {json.dumps(rec)}")
except Exception:
    SUMMARY["arm2_error"] = traceback.format_exc()[-1500:]
    log("arm2 failed:", traceback.format_exc()[-900:])

# ---------------------------------------------------------------- power-law fits
try:
    recs = [json.loads(l) for l in open(WORK / "curve.jsonl")]
    fits = {}
    for arm in ("arm1_lbfgs", "arm3_lbfgs", "arm2_scratch"):
        pts = [(r["evals"], r["e2_mHa"]) for r in recs if r.get("arm") == arm and r["e2_mHa"] > 0]
        if len(pts) >= 3:
            x = np.log([p[0] for p in pts]); y = np.log([p[1] for p in pts])
            p = -np.polyfit(x, y, 1)[0]
            e_last = pts[-1][1]
            need = pts[-1][0] * (e_last / 15.0) ** (1.0 / p) if p > 0.01 else float("inf")
            fits[arm] = {"p": round(float(p), 4), "last_e2_mHa": e_last,
                         "last_evals": pts[-1][0], "evals_to_15mHa": round(float(need), 0)}
    SUMMARY["power_law"] = fits
    log("power law " + json.dumps(fits))
except Exception:
    SUMMARY["power_law_error"] = traceback.format_exc()[-800:]

SUMMARY["done"] = True
dump()
log("ALL DONE")
curve.close()
