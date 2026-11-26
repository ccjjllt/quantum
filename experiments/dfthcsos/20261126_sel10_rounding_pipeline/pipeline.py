"""Post-training pipeline for a sel=10 (9,105,46,7) factorization (reusable).

Steps: 7-bit rounding of the two-body U angles (verifier gauge `to_words(tree_angles)`),
one-body refresh, offset refinement (refine.refine -> column rotations + L-BFGS on lambda_eff),
write submission.npz in the official format, then reload it with the official `evaluate_words`.

The heavy *progressive* angle/weight refit lives in `quantize.py` (JAX/optax); the dry-run
below uses direct nearest 7-bit rounding because the probe checkpoint is at 37.5 mHa (far
above the 15 mHa GO gate), so the tax is measured, not optimised.  Pass --quantized to feed a
quantize.py output (two-body `words` + refit `w`) instead of rounding U directly.

usage: python pipeline.py CKPT.npz OUT.npz [--via-quantize]
Runs on Kaggle CPU (needs the verifier fcidump); the kaggle/ kernel embeds the checkpoint.
"""
import argparse, json, sys, types, time
from pathlib import Path
import numpy as np

t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

inp = Path("/kaggle/input") if Path("/kaggle/input").exists() else Path("/nonexistent")
ver = next(inp.rglob("verify_submission_dqi.py")).parents[1]
sys.path.insert(0, str(ver.parent / "kickmix")); sys.path.insert(1, str(ver))
from dfthcsos import verify as dfv
from dfthcsos.scoreinfra import dfthc_math as dm
from dfthcsos.scoreinfra.reference import load_reference, load_fixed_shifts
msrc = next(inp.rglob("onebody_quant.py")).parent
_df = ver / "dfthcsos"
shim = types.ModuleType("paths")
shim.FCIDUMP = _df / "FeMoCo76o113e.fcidump"; shim.SHIFTS = _df / "FeMoCo76o113e.fixed_shifts.npz"
shim.BASELINE = _df / "submission.npz"; shim.UPPER_ENERGY = -22140.27335
shim.FLOORS = {"lambda_floor": 49.0, "sos_gap_floor": 3.914898}
shim.KEYS = ("U", "W", "H2_I", "H1_I", "Hsym_lower")
sys.modules["paths"] = shim
_stub = types.ModuleType("dfthc"); _sga = types.ModuleType("dfthc.df_thc_sga")
_trn = types.ModuleType("dfthc.train_df_thc_sga"); _trn.Initialize = lambda *a, **k: None
_stub.df_thc_sga, _stub.train_df_thc_sga = _sga, _trn
sys.modules.setdefault("dfthc", _stub); sys.modules.setdefault("dfthc.df_thc_sga", _sga)
sys.modules.setdefault("dfthc.train_df_thc_sga", _trn)
sys.path.insert(2, str(msrc))
import encode, refine, onebody  # noqa: E402,F401

N = 76

def run(ckpt, out, via_quantize=False, brot=7, rounds=2, maxiter=800):
    z = np.load(ckpt, allow_pickle=False)
    U = np.asarray(z["U"], np.float64); W = np.asarray(z["W"], np.float64)
    cont_e2 = float(z["best_e2"]); evals = int(z["evals"])
    log("checkpoint", U.shape, W.shape, "continuous e2 mHa", round(1e3 * cont_e2, 3), "evals", evals)
    edges = encode.log_depth_tree()
    if via_quantize:
        # quantize.py writes two-body words (R*B, N-1) and the refit weights w
        q = np.load(via_quantize, allow_pickle=False)
        words2, W = np.asarray(q["words"], np.int64), np.asarray(q["w"], np.float64)
    else:
        words2 = encode.to_words(encode.tree_angles(U.reshape(-1, N), edges), brot)
    _u = encode.decode(words2, edges, brot).reshape(U.shape)
    log("rounded words", words2.shape, "range", int(words2.min()), int(words2.max()),
        "|dU| max", float(np.abs(_u - U / np.linalg.norm(U, axis=2, keepdims=True)).max()))
    REF = load_reference(_df / "FeMoCo76o113e.fcidump")
    SH = load_fixed_shifts(_df / "FeMoCo76o113e.fixed_shifts.npz")
    S = np.asarray(dm.symmetric_from_lower(SH["Hsym_lower"], N), np.float64)
    beta_1 = float(SH["H1_I"]) - 0.5 * float(np.trace(S))
    p7 = refine.Problem(encode.decode(words2, edges, brot).reshape(U.shape), W, REF, S, beta_1)
    raw = refine.official(refine.assemble(words2, W, -p7.sum_w, p7, edges, brot), brot)
    log("raw 7-bit", {k: round(float(raw[k]), 6) for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")})
    best, best_m = refine.refine(words2, W, brot=brot, rounds=rounds, margin=0.002, maxiter=maxiter,
                                 log=lambda *a: log("refine", *a))
    np.savez(out, **best, brot=brot)
    zz = np.load(out, allow_pickle=False)
    inputs = refine.load_inputs({k: zz[k] for k in ("U", "W", "H2_I", "H1_I", "Hsym_lower")})
    m = refine.evaluate_words(inputs, zz["angle_words"], zz["tree_edges"], brot)
    m = {k: float(m[k]) for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff")}
    gate = (m["error_1"] <= 0.020 and m["error_2"] <= 0.020 and m["E_gap"] > 3.914898
            and m["Lambda"] > 49.0 and m["lambda_eff"] <= 47.0)
    return dict(cont_e2_mHa=1e3 * cont_e2, evals=evals, raw7=raw, refined7=best_m, reloaded7=m,
                e2_tax_mHa=1e3 * (m["error_2"] - cont_e2), gate_pass=bool(gate))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("out")
    ap.add_argument("--via-quantize", default=None, help="quantize.py output npz (words,w)")
    a = ap.parse_args()
    res = run(a.ckpt, a.out, via_quantize=a.via_quantize)
    print("RESULT", json.dumps(res))
