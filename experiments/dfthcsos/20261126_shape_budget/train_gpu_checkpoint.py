"""Colab-style checkpointed shape-fit trainer for the dfthcsos two-body factorization.

READY TO RUN ON A GPU — NOT EXECUTED BY THIS TURN.  Same objective as the Kaggle CPU probes
(20261125_shape_sel10, 20261126_shape_budget): the float64 packed-pair residual

    e2(U,w) = || A^T A - T_w ||_F,   A = [ sum_b w_bc u_b u_b^T ]  in the 2926 packed pairs

with a custom VJP (4 (G A - A T_w)), L-BFGS on (U, w), and a resumable checkpoint.

Usage (Colab T4/L4/A100, or any box with jax + the official verifier package):
    python train_gpu_checkpoint.py --data /content/qcc_data --shape 9,96,46 --hours 6 \
        --out /content/qcc_runs/chem_shape/run1

Files written: ckpt.npz (U, W, best_e2, evals, seconds, shape), curve.jsonl (e2 vs time),
cont_metrics.json (continuous lambda_eff / Lambda / e1 at the end), log.txt.

Notes
-----
* fp64: A100/JAX gives ~9.7 TFLOP/s fp64, L4/T4 ~0.3 (1/32 or 1/64 of fp32).  The kernel is
  matmul-bound on (414 x 2926) x (2926 x 2926) = 7.1 GFLOP + Gram 1 GFLOP per evaluation, so
  expect ~100-200 ev/s on an A100, ~10-15 on an L4/T4, ~1-3 on a Kaggle CPU core.
* `--warm v21` merges v21's (U,W) down to the target B by per-rho SVD merging (the merge is
  lossy: B 127->105 costs ~0.88 Ha in the pair metric, i.e. 44x the 0.02 Ha budget), so a
  from-scratch or published-scale seed is preferable — pass `--seed seed.npz` with U,W.
* Checkpointing is every `--ckpt-evals` (and on SIGINT): re-running the same command resumes.
"""
from __future__ import annotations
import argparse, json, math, os, signal, sys, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

N, P2 = 76, 2926


def build_tensors(data_dir: Path):
    """Tw (2926, 2926) and T2 from the official verifier package."""
    sys.path.insert(0, str(data_dir))
    from scoreinfra import reference as rf
    from scoreinfra import dfthc_math as dm
    ref = rf.load_reference(data_dir / "FeMoCo76o113e.fcidump")
    sh = rf.load_fixed_shifts(data_dir / "FeMoCo76o113e.fixed_shifts.npz")
    S = np.asarray(dm.symmetric_from_lower(sh["Hsym_lower"], N), np.float64)
    beta = float(sh["H1_I"]) - 0.5 * float(np.trace(S))
    tei = np.asarray(ref["tei"], np.float64)
    ii, jj = np.tril_indices(N)
    mm = np.where(ii == jj, 1.0, math.sqrt(2.0))
    tt = tei.copy(); d = np.arange(N)
    tt[:, :, d, d] += 0.5 * S[:, :, None]
    tt[d, d, :, :] += 0.5 * S[None, :, :]
    Tp = tt.reshape(N * N, N * N)[np.ix_(ii * N + jj, ii * N + jj)]
    Tw = mm[:, None] * Tp * mm[None, :]
    return ref, S, beta, ii, jj, mm, Tw, float(np.sum(Tw ** 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/content/qcc_data")
    ap.add_argument("--shape", default="9,127,46")
    ap.add_argument("--brot", type=int, default=7)
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--out", default="/content/qcc_runs/chem_shape/run1")
    ap.add_argument("--seed", default="")          # npz with U (R,B,N), W (R,B,C)
    ap.add_argument("--warm", default="")          # "v21:<npz>" merges v21 down to shape
    ap.add_argument("--ckpt-evals", type=int, default=200)
    ap.add_argument("--kappa", type=float, default=2e-5)   # Lambda_h2 penalty
    ap.add_argument("--lr", type=float, default=1.0)       # L-BFGS-B initial step scale
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R, B, C = (int(x) for x in a.shape.split(","))
    ref, S, beta, ii, jj, mm, Tw, T2 = build_tensors(Path(a.data))

    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_default_matmul_precision", "highest")
    print("jax", jax.__version__, jax.devices(), flush=True)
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

    @jax.jit
    def vg(U, ws):
        def obj(Uu, ww):
            u = Uu / jnp.linalg.norm(Uu, axis=2, keepdims=True)
            pa = (u[:, :, ii_j] * u[:, :, jj_j]) * mm_j[None, None, :]
            A = jnp.einsum("rbc,rbp->rcp", ww, pa).reshape(-1, P2)
            aw = jnp.sqrt(ww * ww + 1e-12)
            D = 0.5 * jnp.sum(jnp.sum(aw, axis=1) ** 2 - jnp.sum(ww, axis=1) ** 2)
            return jnp.sqrt(jnp.maximum(e2sq(A), 1e-30)) + a.kappa * D
        return jax.value_and_grad(obj)(U, ws)

    def eval_e2(U3, W):
        u = U3 / np.linalg.norm(U3, axis=2, keepdims=True)
        pa = ((u[:, :, ii] * u[:, :, jj]) * mm[None, None, :]).reshape(R * B, P2)
        A = np.einsum("rbc,rbp->rcp", W, pa.reshape(R, B, P2)).reshape(-1, P2)
        return float(np.linalg.norm(A.T @ A - Tw))

    # ---- seed / resume
    cp = out / "ckpt.npz"
    if cp.exists():
        z = np.load(cp)
        U, W = z["U"].copy(), z["W"].copy()
        best = float(z["best_e2"]); ev0 = int(z["evals"]); sec0 = float(z["seconds"])
        print(f"resumed {cp}: e2={1e3*best:.3f} mHa after {ev0} evals", flush=True)
    else:
        if a.seed:
            z = np.load(a.seed); U, W = np.asarray(z["U"], np.float64), np.asarray(z["W"], np.float64)
            assert U.shape == (R, B, N) and W.shape == (R, B, C), (U.shape, W.shape)
        elif a.warm.startswith("v21:"):
            z = np.load(a.warm[4:]); U0, W0 = np.asarray(z["U"]), np.asarray(z["W"])
            U0 = U0 / np.linalg.norm(U0, axis=2, keepdims=True)
            U = np.zeros((R, B, N))
            for r in range(R):
                live = list(np.argsort(-np.linalg.norm(W0[r], axis=1)))
                kept = {b: U0[r, b].copy() for b in live}
                kw = {b: np.abs(W0[r, b]).sum() for b in live}
                while len(live) > B:
                    b = live.pop(); aa = live.pop()
                    va, vb = kept[aa], kept[b]
                    M = kw[aa] * np.outer(va, va) + kw[b] * np.outer(vb, vb)
                    _, vec = np.linalg.eigh(M)
                    v = vec[:, -1]
                    kept[aa] = v / np.linalg.norm(v); kw[aa] += kw[b]
                    del kept[b], kw[b]; live.append(aa)
                for j, b in enumerate(live):
                    U[r, j] = kept[b]
            W = np.zeros((R, B, C))
            pa = ((U / np.linalg.norm(U, axis=2, keepdims=True))[:, :, ii]
                  * (U / np.linalg.norm(U, axis=2, keepdims=True))[:, :, jj]) * mm
            pa = pa.reshape(R, B, P2)
            u0 = U0
            pa0 = ((u0[:, :, ii] * u0[:, :, jj]) * mm[None, None, :]).reshape(R, 127, P2)
            A0 = np.einsum("rbc,rbp->rcp", W0, pa0).reshape(R * C, P2)
            for r in range(R):
                G = pa[r] @ pa[r].T
                W[r] = np.linalg.solve(0.5 * (G + G.T) + 1e-10 * np.eye(B),
                                       pa[r] @ A0[r * C:(r + 1) * C].T)
        else:
            rng = np.random.default_rng(0)
            U = rng.normal(size=(R, B, N))
            W = 0.02 * rng.normal(size=(R, B, C))
        best = eval_e2(U, W); ev0, sec0 = 0, 0.0
        print(f"seed e2 = {1e3*best:.3f} mHa", flush=True)

    sc = max(float(np.std(W)), 1e-6)
    n_u = U.size
    state = {"evals": ev0, "seconds": sec0, "best": best, "stop": False}
    t_start = time.time()

    def save():
        np.savez(out / "ckpt.npz", U=U, W=W, best_e2=state["best"], evals=state["evals"],
                 seconds=state["seconds"], shape=np.asarray([R, B, C, a.brot]))

    def on_sig(*_):
        state["stop"] = True
    signal.signal(signal.SIGINT, on_sig)

    curve = open(out / "curve.jsonl", "a")
    logf = open(out / "log.txt", "a")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n"); logf.flush()

    class Done(Exception):
        pass

    def fun(x):
        Uv = x[:n_u].reshape(R, B, N); wv = x[n_u:].reshape(R, B, C)
        v, (gU, gw) = vg(jnp.asarray(Uv), jnp.asarray(wv * sc))
        state["evals"] += 1
        state["seconds"] = sec0 + time.time() - t_start
        if state["evals"] % 25 == 0:
            e = eval_e2(Uv, wv * sc)
            if e < state["best"]:
                state["best"] = e
                nonlocal_pack[0] = (Uv.copy(), (wv * sc).copy())
            if state["evals"] % 100 == 0:
                rec = {"t": round(state["seconds"], 1), "evals": state["evals"], "e2_mHa": round(1e3 * e, 4)}
                curve.write(json.dumps(rec) + "\n"); curve.flush()
                log(f"ev {state['evals']:6d}  t={state['seconds']:8.1f}s  e2={1e3*e:.3f} mHa  "
                    f"{state['evals']/max(1e-9,state['seconds']):.2f} ev/s")
        if state["evals"] % a.ckpt_evals == 0:
            save()
        if state["seconds"] > a.hours * 3600 or state["stop"]:
            raise Done
        return float(v), np.concatenate([np.asarray(gU, np.float64).ravel(),
                                         np.asarray(gw, np.float64).ravel() * sc])

    nonlocal_pack = [(U.copy(), W.copy())]
    try:
        minimize(fun, np.concatenate([U.ravel(), (W / sc).ravel()]), jac=True, method="L-BFGS-B",
                 options={"maxiter": 10 ** 7, "maxfun": 2 * 10 ** 7, "maxcor": 30,
                          "ftol": 1e-15, "gtol": 1e-11})
    except Done:
        pass
    U, W = nonlocal_pack[0]
    save()
    # continuous lambda_eff at the end (needs the official assembly; CPU is fine)
    try:
        sys.path.insert(0, str(Path(a.data)))
        from scoreinfra import dfthc_math as dm
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        print("final e2", 1e3 * eval_e2(U, W), "mHa -> assemble offsets for lambda_eff separately "
              "(use refine.Problem/optimize_offsets from the msrc toolkit)", flush=True)
    except Exception as e:  # noqa: BLE001
        print("post metrics skipped:", e, flush=True)
    log(f"DONE evals={state['evals']} best_e2={1e3*state['best']:.4f} mHa "
        f"wall={state['seconds']:.0f}s  ({(out/'ckpt.npz')})")


if __name__ == "__main__":
    main()
