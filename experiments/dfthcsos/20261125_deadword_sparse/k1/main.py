"""Turn 3 — dead-word amplification / sparse-word table for dfthcsos (Kaggle CPU).

Stage B: prune Givens words whose pre-rotation amplitude is below tau (two-body rows only;
the one-body rows 0..75 stay bit-identical), refit w, and measure the EXACT official metrics.
Also the variant with a refreshed one-body block, and Stage C's exact (rho,b) permutation
packing of the dead words.
"""
import json, math, os, sys, time, traceback, types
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
jax.config.update("jax_default_matmul_precision", "highest")

BASE = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
import zipfile
with zipfile.ZipFile(BASE) as z:
    for m in z.namelist():
        if m.startswith("dfthcsos/"):
            z.extract(m, "/tmp/base")
bz = np.load("/tmp/base/dfthcsos/submission.npz", allow_pickle=False)
U0 = np.asarray(bz["U"], np.float64)
w0 = np.asarray(bz["W"], np.float64)
H2_0 = np.asarray(bz["H2_I"], np.float64)
words0 = np.asarray(bz["angle_words"], np.int64)
edges = np.asarray(bz["tree_edges"], np.int64)
R, B, N = U0.shape
C = w0.shape[2]
BROT = 7
SCALE = float(1 << (BROT - 1))
inp = dfv.load_inputs({k: np.asarray(bz[k]) for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower")})
ref, S, beta_1 = inp.ref, np.asarray(inp.S, np.float64), float(inp.beta_1)
eta = int(ref["electrons"])
h1_thc = np.asarray(ref["h1_thc"], np.float64)
tei = np.asarray(ref["tei"], np.float64)
log(f"U{U0.shape} w{w0.shape} words{words0.shape} edges{edges.shape}")

ii, jj = np.tril_indices(N)
mm = np.where(ii == jj, 1.0, math.sqrt(2.0))
P = len(ii)
tt = tei.copy(); dg = np.arange(N)
tt[:, :, dg, dg] += 0.5 * S[:, :, None]
tt[dg, dg, :, :] += 0.5 * S[None, :, :]
T_pack = tt.reshape(N * N, N * N)[np.ix_(ii * N + jj, ii * N + jj)]
Tw = mm[:, None] * T_pack * mm[None, :]
T2 = float(np.sum(Tw ** 2))
del tt, T_pack
Tw_j = jnp.asarray(Tw)


def decode_amp(words, edges):
    a = np.asarray(words, np.float64) / SCALE
    M = a.shape[0]
    v = np.zeros((M, N)); v[:, 0] = 1.0
    amp = np.zeros((M, len(edges)))
    for t, (p, q) in enumerate(edges):
        p, q = int(p), int(q)
        amp[:, t] = np.hypot(v[:, p], v[:, q])
        th = np.pi * a[:, t]
        c, s = np.cos(th), np.sin(th)
        vp, vq = v[:, p].copy(), v[:, q].copy()
        v[:, p] = c * vp - s * vq
        v[:, q] = s * vp + c * vq
    return v, amp


def eval_e2(U, w):
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    pr = (u[:, :, ii] * u[:, :, jj]) * mm[None, None, :]
    A = np.einsum("rbc,rbp->rcp", w, pr).reshape(-1, P)
    return float(np.linalg.norm(A.T @ A - Tw))


def fast_refit_w(U, w_init, iters=600):
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    pr = (u[:, :, ii] * u[:, :, jj]) * mm[None, None, :]
    fu = u.reshape(R * B, N)
    K4 = jnp.asarray(((fu @ fu.T) ** 2).reshape(R, B, R, B), dtype=jnp.float64)
    fp = pr.reshape(R * B, -1)
    TP = Tw @ fp.T
    Qb = np.stack([fp[r * B:(r + 1) * B] @ TP[:, r * B:(r + 1) * B] for r in range(R)])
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
    w = res.x.reshape(R, B, C) * sc
    return w, eval_e2(U, w)


def data_of(words2, one, w, W):
    return {"U": encode.decode(np.vstack([one, words2]), edges, BROT)[N:].reshape(R, B, N),
            "W": w, "H2_I": W + w.sum(axis=1),
            "H1_I": np.asarray(bz["H1_I"]), "Hsym_lower": np.asarray(bz["Hsym_lower"]),
            "tree_edges": edges, "angle_words": np.vstack([one, words2])}


def official(words2, one, w, W):
    d = data_of(words2, one, w, W)
    m = refine.official(d, BROT)
    ok = (m["error_1"] <= 0.020 and m["error_2"] <= 0.020 and m["E_gap"] > 3.914898
          and m["Lambda"] > 49.0 and m["lambda_eff"] <= 47.0)
    return d, m, bool(ok)


# ---------------------------------------------------------------- sanity
base_words = words0.copy()
V, A = decode_amp(base_words, edges)
log(f"base dead (amp==0): {int((A==0).sum())} total, {int((A[N:]==0).sum())} two-body; "
    f"|V|==0: {int((V==0).sum())}")
d0, m0, ok0 = official(words0[N:], words0[:N], w0, H2_0 - w0.sum(1))
log("BASE official: " + json.dumps({k: round(v, 9) for k, v in m0.items()}) + f" ok={ok0}")
SUMMARY["base"] = {**{k: m0[k] for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")},
                   "dead_2body": int((A[N:] == 0).sum())}
dump()

# ---------------------------------------------------------------- Stage B sweep
best = None
for tau in (0.003, 0.005, 0.008, 0.012, 0.018, 0.025):
    try:
        t_s = time.time()
        w2 = base_words.copy()
        sel = (A < tau)
        sel[:N] = False                      # one-body rows stay bit-identical
        w2[sel] = 0
        V1, A1 = decode_amp(w2, edges)
        dead1 = int((A1[N:] == 0).sum())
        U1 = V1[N:].reshape(R, B, N)
        e2_raw = eval_e2(U1, w0)
        wq, e2_w = fast_refit_w(U1, w0, iters=300)
        # (a) frozen one-body rows
        _, mf, okf = official(w2[N:], w2[:N], wq, H2_0 - w0.sum(1))
        # (b) refreshed one-body rows + offsets
        u_q = V1[N:].reshape(R, B, N)
        p = refine.Problem(u_q, wq, ref, S, beta_1)
        W = refine.optimize_offsets(p, -p.sum_w, margin=0.002, maxiter=600)
        one = onebody.refresh(p.h1(W), edges, BROT, kicks=10)
        _, mr, okr = official(w2[N:], one, wq, W)
        rec = {"tau": tau, "pruned": int(sel.sum()), "dead_2body": dead1,
               "e2_raw_mHa": round(1e3 * e2_raw, 4), "e2_wrefit_mHa": round(1e3 * e2_w, 4),
               "frozen": {k: mf[k] for k in ("error_1", "error_2", "lambda_eff")}, "frozen_ok": okf,
               "refreshed": {k: mr[k] for k in ("error_1", "error_2", "lambda_eff")}, "refreshed_ok": okr,
               "s": round(time.time() - t_s, 1)}
        SUMMARY[f"tau_{tau}"] = rec
        log(f"tau={tau}: pruned {int(sel.sum())}, dead {dead1}, e2 raw {1e3*e2_raw:.3f} -> "
            f"wrefit {1e3*e2_w:.3f} mHa | frozen e1={1e3*mf['error_1']:.3f} e2={1e3*mf['error_2']:.3f} "
            f"leff={mf['lambda_eff']:.6f} ok={okf} | refreshed e1={1e3*mr['error_1']:.3f} "
            f"e2={1e3*mr['error_2']:.3f} leff={mr['lambda_eff']:.6f} ok={okr}")
        if okr and (best is None or mr["lambda_eff"] < best[0]):
            best = (mr["lambda_eff"], tau, w2, wq, W, one, mr)
        np.savez(WORK / f"words_tau{tau}.npz", angle_words=np.vstack([w2[:N], w2[N:]]),
                 W=wq, H2_I=H2_0, dead=(A1 == 0))
    except Exception:
        SUMMARY[f"tau_{tau}_error"] = traceback.format_exc()[-1000:]
        log(f"tau={tau} failed:", traceback.format_exc()[-600:])
    dump()

# ---------------------------------------------------------------- Stage C packing
def pack_hill(dead2, swaps=6000, seed=0):
    d = dead2
    order = np.arange(d.shape[0])
    addr = N + order
    blk = addr // 16
    nc = blk.max() + 1
    M = np.zeros((nc, d.shape[1]), np.int64)
    np.add.at(M, blk, d)
    s = int((M * M).sum())
    rng = np.random.default_rng(seed)
    for it in range(swaps):
        r = rng.integers(0, R)
        i = r * B + rng.integers(0, B)
        j = r * B + rng.integers(0, B)
        if i == j:
            continue
        di, dj = d[i], d[j]
        delta = 0
        bi, bj = (N + i) // 16, (N + j) // 16
        for c in range(d.shape[1]):
            a, b = M[bi, c], M[bj, c]
            if bi == bj:
                continue
            delta += (a - di[c] + dj[c]) ** 2 - a * a + (b - dj[c] + di[c]) ** 2 - b * b
        if delta > 0:
            M[bi] -= di; M[bj] -= dj; M[bi] += dj; M[bj] += di
            d[[i, j]] = d[[j, i]]
            order[[i, j]] = order[[j, i]]
            s += delta
    return order, s


try:
    t_s = time.time()
    # pack the base table (its dead mask) and check the metrics are bit-identical
    dead2 = (A[N:] == 0)
    order, sc = pack_hill(dead2)
    perm_words = base_words.copy()
    perm_words[N:] = base_words[N:][order]
    perm_U = U0.reshape(R * B, N)[order].reshape(R, B, N)
    perm_w = w0.reshape(R * B, C)[order].reshape(R, B, C)
    Wup0 = H2_0 - w0.sum(1)                     # offsets are per (rho, c): invariant under a b-permutation
    dA, mA, okA = official(perm_words[N:], perm_words[:N], perm_w, Wup0)
    dm = np.abs(np.asarray([mA[k] for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")])
                - np.asarray([m0[k] for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")]))
    log(f"PACK base: score {sc}, max |dmetric| = {dm.max():.3e} (must be 0), "
        f"lambda_eff {mA['lambda_eff']:.12f} vs {m0['lambda_eff']:.12f}")
    SUMMARY["pack_base"] = {"score": int(sc), "max_abs_metric_diff": float(dm.max()),
                            "lambda_eff": mA["lambda_eff"], "ok": okA}
    np.savez(WORK / "submission_packed_base.npz", **dA, perm=order)
    np.save(WORK / "dead_mask_base.npy", (A == 0))
    dump()
except Exception:
    SUMMARY["pack_error"] = traceback.format_exc()[-1200:]
    log("pack failed:", traceback.format_exc()[-700:])

# save the best passing candidate (packed)
if best is not None:
    try:
        leff, tau, w2, wq, W, one, mr = best
        V1, A1 = decode_amp(w2, edges)
        dead2 = (A1[N:] == 0)
        order, sc = pack_hill(dead2)
        cw = np.vstack([one, w2[N:]]).copy()
        cw[N:] = cw[N:][order]
        cU = encode.decode(cw, edges, BROT)[N:].reshape(R, B, N)
        cwc = wq.reshape(R * B, C)[order].reshape(R, B, C)
        cW = W                                    # offsets are per (rho, c): unchanged by a b-permutation
        dC, mC, okC = official(cw[N:], cw[:N], cwc, cW)
        log(f"PACK best (tau={tau}): {json.dumps({k: round(v,9) for k,v in mC.items()})} ok={okC} "
            f"score {sc} dead {int(dead2.sum())}")
        SUMMARY["pack_best"] = {"tau": tau, "metrics": mC, "ok": okC, "score": int(sc),
                                "dead_2body": int(dead2.sum())}
        np.savez(WORK / "submission_best_packed.npz", **dC, perm=order)
        np.savez(WORK / "submission_best_unpacked.npz", **data_of(w2[N:], one, wq, W))
        np.save(WORK / "dead_mask_best.npy", A1 == 0)
        dump()
    except Exception:
        SUMMARY["pack_best_error"] = traceback.format_exc()[-1200:]
        log("pack best failed:", traceback.format_exc()[-700:])

SUMMARY["done"] = True
dump()
log("ALL DONE")
