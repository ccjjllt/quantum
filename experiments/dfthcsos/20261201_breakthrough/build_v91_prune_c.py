#!/usr/bin/env python3
"""Build the Kaggle CPU script kernel ``kaggle_v91_prune_c`` (V91 dfthcsos C-pruning search).

Outputs (this directory):
  kaggle_v91_prune_c/run_v91_prune_c.py     the kernel: C = 46 -> 40 on frozen V91 words,
                                            torch FP64 search model + dfthc_refit + the
                                            unmodified official dfthcsos.verify.verify
  kaggle_v91_prune_c/kernel-metadata.json   jiyujia/qcc-chem-v91-prune-c-20261201

The kernel embeds gzip+base64 copies of the frozen ``dfthc_refit.py`` and
``gauge.py`` (same mechanism as ``kaggle_refit_polish/run_refit.py``) so the
refit code on Kaggle is byte-identical to the local tools.

Only builds the files: nothing is pushed to Kaggle and no optimisation runs here.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import py_compile
from pathlib import Path

EXP = Path(__file__).resolve().parent
REFIT_DIR = Path(
    "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/"
    "20261201_voodoo2_tools/dfthc_refit"
)
KDIR = EXP / "kaggle_v91_prune_c"

KERNEL_METADATA = {
    "id": "jiyujia/qcc-chem-v91-prune-c-20261201",
    "title": "qcc-chem-v91-prune-c-20261201",
    "code_file": "run_v91_prune_c.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["b05204047elias/vqcc-33-40-sota-deferred-phase-repair"],
}

KERNEL_SRC = r'''#!/usr/bin/env python3
"""V91 dfthcsos C-pruning (C = 46 -> 40) on the frozen official angle words.

CPU-only Kaggle script kernel.  Nothing here changes a word, a loader, ``U`` or
``tree_edges``: only the two-body weights ``W`` (lowercase w, (9,127,C)) and
``H2_I`` (= identity offset + sum_b w, (9,C)) of ``submission.npz`` move.

Protocol
--------
1. extract the V91 ``dfthcsos/`` (submission.npz + angle_k_0..14.kmb) from
   ``/kaggle/input/**/submission.zip`` into /kaggle/working/v91_base;
2. ``dfthcsos.verify.verify`` once -> the exact baseline score;
3. decode ``u_all`` (1219, 76) from the words the loaders actually load
   (official ``evaluate_circuits``) with ``dfthc_math.reconstruct_u_vectors``;
4. torch FP64 search model (packed lower-triangle pair basis with sqrt(2)
   off-diagonals) checked against ``evaluate_dfthc_vectors`` to < 1e-7;
5. 10 s unconstrained error_2 diagnostic at C = 46;
6. C = 45 .. 40: exact SVD warm start of [w_r ; W_r] (128, 46), gauge polish
   (Lambda only), torch L-BFGS stage A (feasibility) + stage B (pure e2),
   accept at e2, e1 < 19.999 mHa and E_gap > 3.9149 Ha, write
   ``dfthcsos_C{C}``, ``dfthc_refit`` arm B (then arm A if B passes), and the
   unmodified official verify;
7. ``v91_prune_c_summary.json`` + ``best_verified_dfthcsos/``.

The official verifier always replaces the submitted ``H1_I`` / ``Hsym_lower``
with the packaged fixed shifts (``reference.load_fixed_shifts``), so those two
arrays are copied unchanged from V91 and are never optimised: doing so cannot
change any official metric.

All numbers that decide a candidate come from the unmodified official
``dfthcsos`` verifier; the torch model is only the search model and is checked
against ``dfthc_math.evaluate_dfthc_vectors`` before the first prune.
"""
import base64
import glob
import gzip
import hashlib
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from pathlib import Path

import numpy as np

T0 = time.time()
OUT = Path("/kaggle/working")

BUDGET_S = float(os.environ.get("QCC_PRUNE_C_BUDGET_S", 10.5 * 3600.0))
REFIT_CAP_S = float(os.environ.get("QCC_PRUNE_C_REFIT_CAP_S", 7200.0))
GAUGE_POLISH = os.environ.get("QCC_PRUNE_C_GAUGE", "1") == "1"
TORCH_THREADS = int(os.environ.get("QCC_PRUNE_C_TORCH_THREADS", "4"))

C_VALUES = (45, 44, 43, 42, 41, 40)
E2_HINGE = 19.85e-3      # stage A hinge on error_2 (Ha)
E1_HINGE = 19.85e-3      # stage A hinge on error_1 (Ha)
GAP_TARGET = 3.92        # stage A hinge on E_gap (Ha)
E2_GATE = 19.999e-3      # accept: error_2 < 19.999 mHa
E1_GATE = 19.999e-3      # accept: error_1 < 19.999 mHa
GAP_GATE = 3.9149        # accept: E_gap > 3.9149 Ha (official floor 3.914898)
E2_GOAL = 19.90e-3       # reported goal from the brief
GAP_GOAL = 3.916         # reported goal from the brief
BASELINE_SCORE = 249036178.10538203

B64_REFIT = "__B64_REFIT__"
B64_GAUGE = "__B64_GAUGE__"


# ----------------------------------------------------------------------------- utilities
def log(msg):
    print("[%9.1fs] %s" % (time.time() - T0, msg), flush=True)


def find_path(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError("Not found: %s" % (patterns,))


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, Path):
        return str(x)
    return x


def metrics_row(m):
    """Plain-python copy of an official metrics dict."""
    out = {}
    for k, v in m.items():
        out[k] = bool(v) if isinstance(v, (bool, np.bool_)) else float(v)
    return out


def passes_gate(m):
    """Candidate gate of the brief: e1, e2 < 19.999 mHa, E_gap > 3.9149 Ha."""
    return bool(
        m["error_2"] < E2_GATE
        and m["error_1"] < E1_GATE
        and m["E_gap"] > GAP_GATE
        and bool(m["gap_in_domain"])
        and m["Lambda"] > 49.0
        and m["E_gap"] <= 2.0 * m["Lambda"]
    )


def goals_hit(m):
    return bool(m["error_2"] <= E2_GOAL and m["error_1"] <= E2_GOAL and m["E_gap"] >= GAP_GOAL)


# ------------------------------------------------------------------ exact official evaluation
def official_exact(inp, u_all, w, off, dm):
    """Unmodified dfthc_math.evaluate_dfthc_vectors on u_all (the official math)."""
    m = dm.evaluate_dfthc_vectors(
        u_all,
        np.ascontiguousarray(w, np.float64),
        np.ascontiguousarray(off, np.float64),
        inp.S,
        inp.beta_1,
        inp.ref,
        energy_upper=inp.energy_upper,
    )
    return metrics_row(m)


# --------------------------------------------------------------------------- torch model
class PairModel:
    """Torch FP64 re-implementation of the official metrics on frozen u_all.

    error_2 uses the packed lower-triangle pair basis: with sqrt(2) on the
    off-diagonals, ``packed(A) . packed(B)`` equals ``<A, B>_F``, so
    ``sum_(rho c) X X^T - T`` in that basis has exactly ||h2_delta||_F^2.  The
    quadratic form is evaluated as

        ||X^T X||_F^2 = sum_(r,s) ||w_r^T G_rs w_s||_F^2,   G_rs = P_r P_s^T
        tr(X^T X T)   = sum_r tr(w_r^T B_r w_r),           B_r  = P_r T P_r^T

    which is algebraically identical to ``||X^T X - T||_F^2`` (checked against
    the explicit 2926 x 2926 product and against the official verifier).
    """

    def __init__(self, inp, u_all):
        import torch

        torch.set_default_dtype(torch.float64)
        self.torch = torch
        self.N = int(inp.num_orbitals)
        N = self.N
        ref = inp.ref
        S = np.asarray(inp.S, np.float64)
        self.eta = int(ref["electrons"])
        self.ecore = float(ref["ecore"])
        self.beta1 = float(inp.beta_1)
        self.EUP = float(inp.energy_upper)
        tei = np.asarray(ref["tei"], np.float64)
        oei = np.asarray(ref["oei"], np.float64)
        h1_thc = oei - 0.5 * np.einsum("prrq->pq", tei)
        A0 = h1_thc - 0.5 * self.eta * S + self.beta1 * np.eye(N)
        rr, cc = np.tril_indices(N)
        sc = np.where(rr == cc, 1.0, math.sqrt(2.0))
        idx = rr * N + cc
        t = tei.copy()
        d = np.arange(N)
        t[:, :, d, d] += 0.5 * S[:, :, None]
        t[d, d, :, :] += 0.5 * S[None, :, :]
        T = t.reshape(N * N, N * N)[np.ix_(idx, idx)] * np.outer(sc, sc)
        del t
        un = u_all / np.linalg.norm(u_all, axis=1, keepdims=True)
        V = un[:N]
        ub = un[N:]
        R, B, _ = 9, 127, N
        if ub.shape != (R * B, N):
            raise ValueError("u_all has %d two-body rows, expected R*B=%d" % (ub.shape[0], R * B))
        ub = ub.reshape(R, B, N)
        P = ub[:, :, rr] * ub[:, :, cc] * sc[None, None, :]
        Bm = np.stack([P[r] @ T @ P[r].T for r in range(R)])
        G = np.empty((R, R, B, B))
        for r in range(R):
            for s in range(R):
                G[r, s] = P[r] @ P[s].T
        self.P_np = P
        self.T_np = T
        self.sc = sc
        self.rr = rr
        self.cc = cc
        self.R, self.B = R, B
        self.P = torch.tensor(P)
        self.G = torch.tensor(G)
        self.Bm = torch.tensor(Bm)
        self.TT = float((T * T).sum())
        self.A0 = torch.tensor(A0)
        self.V = torch.tensor(V)
        self.ub = torch.tensor(ub)
        self.CONST = self.ecore - self.eta * self.beta1

    # --- z
    def e2_sq(self, w, off):
        t = self.torch
        acc = t.zeros((), dtype=t.float64) + self.TT
        tr = t.zeros((), dtype=t.float64)
        for r in range(self.R):
            tr = tr + (w[r] * (self.Bm[r] @ w[r])).sum()
            acc = acc + ((w[r].T @ (self.G[r, r] @ w[r])) ** 2).sum()
            for s in range(r + 1, self.R):
                z = w[r].T @ (self.G[r, s] @ w[s])
                acc = acc + 2.0 * (z * z).sum()
        return acc - 2.0 * tr

    def smooth_lam_h2(self, w, off):
        t = self.torch
        eps = 1e-8
        wB = off + w.sum(1)
        l1 = t.sqrt(w * w + eps * eps).sum(1)
        lB = t.sqrt(wB * wB + eps * eps)
        return 0.25 * ((l1 + lB) ** 2).sum()

    def metrics(self, w, off):
        t = self.torch
        from scipy.optimize import linear_sum_assignment

        wB = off + w.sum(1)
        e2 = t.sqrt(t.clamp(self.e2_sq(w, off), min=1e-30))
        s = t.einsum("rbc,rc->rb", w, off)
        h1p = self.A0
        for r in range(self.R):
            h1p = h1p - self.ub[r].T @ (s[r][:, None] * self.ub[r])
        ev, evec = t.linalg.eigh(h1p)
        with t.no_grad():
            ov = (self.V @ evec).abs().numpy()
            qi, ii = linear_sum_assignment(-ov)
            perm = np.empty(qi.shape[0], dtype=np.int64)
            perm[qi] = ii
        lam = ev[t.as_tensor(perm)]
        D = self.V.T @ (lam[:, None] * self.V) - h1p
        e1 = t.sqrt((D * D).sum())
        lam_h1 = ev.abs().sum()
        gap = self.EUP - (self.CONST - (lam_h1 - ev.sum()) - 0.5 * (off * off).sum())
        trc = w.abs().sum(1) + wB.abs()
        Lam = lam_h1 + 0.25 * (trc * trc).sum()
        le2 = gap * (2.0 * Lam - gap)
        lam_eff = t.sqrt(t.clamp(le2, min=0.0))
        return dict(e1=e1, e2=e2, gap=gap, Lam=Lam, lam_eff=lam_eff,
                    lam_h1=lam_h1, min_abs_ev=ev.abs().min())

    def np_metrics(self, w, off):
        with self.torch.no_grad():
            m = self.metrics(self.torch.tensor(np.asarray(w, np.float64)),
                             self.torch.tensor(np.asarray(off, np.float64)))
            return {k: float(v) for k, v in m.items()}


# ------------------------------------------------------------------------------ warm start
def svd_warm_start(w0, off0, c_target):
    """Exact SVD of the augmented (128, 46) matrix [w_r ; W_r]; top-C right singular components."""
    ws, offs, svs = [], [], []
    for r in range(w0.shape[0]):
        A = np.vstack([w0[r], off0[r][None]])          # (128, 46)
        U, S, Vt = np.linalg.svd(A, full_matrices=False)
        ws.append(U[: w0.shape[1], :c_target] * S[:c_target])
        offs.append(U[w0.shape[1], :c_target] * S[:c_target])
        svs.append(S)
    return np.stack(ws), np.stack(offs), np.stack(svs)


def gauge_point(dr, w, off, seed):
    """dfthc_refit.gauge (procs=1): orthogonal per-rank rotation, e1/e2/gap invariant, Lambda down."""
    wB = off + w.sum(1)
    gw, gwB, _O, info = dr.gauge(
        w, wB, seed=int(seed), kappas=(0.01, 0.05), procs=1, kicks_on=True
    )
    return gw, gwB - gw.sum(1), info


def gauge_preserves(before, after):
    return bool(
        abs(before["error_1"] - after["error_1"]) <= 1e-9
        and abs(before["error_2"] - after["error_2"]) <= 1e-9
        and abs(before["E_gap"] - after["E_gap"]) <= 1e-8
        and abs(before["Lambda"] - after["Lambda"]) <= 1e-6
    )


# ------------------------------------------------------------------------------- L-BFGS
def optimize(model, w_start, off_start, stage, max_evals, label):
    t = model.torch
    w = t.tensor(np.ascontiguousarray(w_start, np.float64), dtype=t.float64, requires_grad=True)
    off = t.tensor(np.ascontiguousarray(off_start, np.float64), dtype=t.float64, requires_grad=True)
    opt = t.optim.LBFGS(
        [w, off], lr=1.0, max_iter=int(max_evals), max_eval=int(max_evals),
        history_size=20, tolerance_grad=0.0, tolerance_change=0.0,
        line_search_fn="strong_wolfe",
    )
    st = {
        "label": label, "stage": stage, "evals": 0, "error": None,
        "best_loss": math.inf, "best_loss_pt": None,
        "best_e2": math.inf, "best_e2_pt": None,
        "best_e1": math.inf, "best_e1_pt": None,
        "last": None,
    }

    def snap():
        return (w.detach().numpy().copy(), off.detach().numpy().copy())

    def closure():
        opt.zero_grad()
        m = model.metrics(w, off)
        if stage == "A":
            loss = (
                t.clamp(m["e2"] - E2_HINGE, min=0.0) ** 2
                + t.clamp(m["e1"] - E1_HINGE, min=0.0) ** 2
                + 1e-3 * m["e2"] ** 2
                + 1e-4 * m["e1"] ** 2
                + t.clamp(GAP_TARGET - m["gap"], min=0.0) ** 2
                + 1e-7 * model.smooth_lam_h2(w, off)
            )
            key = float(loss.detach())
        else:
            loss = m["e2"] ** 2 + 0.05 * m["e1"] ** 2
            key = float(m["e2"].detach())
        st["evals"] += 1
        if not bool(t.isfinite(loss).item()):
            st["error"] = "non-finite loss at eval %d" % st["evals"]
            loss = w.sum() * 0.0 + off.sum() * 0.0
            key = math.inf
        e1 = float(m["e1"].detach())
        e2 = float(m["e2"].detach())
        gap = float(m["gap"].detach())
        lam = float(m["Lam"].detach())
        leff = float(m["lam_eff"].detach())
        st["last"] = dict(evals=st["evals"], e1_mHa=e1 * 1e3, e2_mHa=e2 * 1e3,
                          E_gap=gap, Lambda=lam, lambda_eff=leff)
        if math.isfinite(key) and key < st["best_loss"]:
            st["best_loss"] = key
            st["best_loss_pt"] = snap()
        if e2 < st["best_e2"]:
            st["best_e2"] = e2
            st["best_e2_pt"] = snap()
        if e1 < st["best_e1"]:
            st["best_e1"] = e1
            st["best_e1_pt"] = snap()
        if st["evals"] == 1 or st["evals"] % 100 == 0:
            log("%s eval %4d  e1=%.4f mHa  e2=%.4f mHa  gap=%.9f  Lambda=%.4f  lam_eff=%.6f"
                % (label, st["evals"], e1 * 1e3, e2 * 1e3, gap, lam, leff))
        loss.backward()
        return loss

    t_start = time.time()
    try:
        opt.step(closure)
    except Exception as ex:
        st["error"] = "%s: %s" % (type(ex).__name__, ex)
        log("%s: LBFGS raised %s" % (label, st["error"]))
    st["final"] = snap()
    st["seconds"] = time.time() - t_start
    return st


# -------------------------------------------------------------------------- candidate I/O
def write_candidate(dst, base_dir, z, z_keys, w, off, dr):
    """Copy the 15 loaders byte-identical and write the new (W, H2_I); U/tree/words untouched."""
    wB = off + w.sum(1)
    new = {}
    for k in z_keys:
        if k == "W":
            new[k] = np.ascontiguousarray(w, np.float64)
        elif k == "H2_I":
            new[k] = np.ascontiguousarray(wB, np.float64)
        else:
            new[k] = z[k]
    dst.mkdir(parents=True, exist_ok=True)
    for p in sorted(base_dir.glob("angle_k_*.kmb")):
        shutil.copyfile(p, dst / p.name)
    dr.write_npz(dst / "submission.npz", new)
    return wB


def run_refit(dr_py, verifier_dir, kickmix_dir, src, out_dir, arm, rounds, max_evals, timeout_s):
    """dfthc_refit CLI in its own process (spawn-safe, timeout, memory released after)."""
    cmd = [
        sys.executable, str(dr_py), str(src), str(out_dir),
        "--verifier-dir", str(verifier_dir),
        "--kickmix-dir", str(kickmix_dir),
        "--arm", str(arm),
        "--rounds", str(int(rounds)),
        "--max-evals", str(int(max_evals)),
        "--e2t", "19.99985",
        "--gap-margin", "1e-7",
        "--threads", "4",
        "--gauge-procs", "4",
        "--kick-rounds", "3",
        "--seed", "0",
        "--no-verify-after",
    ]
    log_path = Path(str(out_dir) + ".log")
    rec = {"arm": arm, "rounds": int(rounds), "max_evals": int(max_evals),
           "timeout_s": round(timeout_s, 1), "cmd": cmd, "log": str(log_path)}
    t_start = time.time()
    with log_path.open("wb") as fh:
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout_s)
            rec["returncode"] = rc
            rec["status"] = "done" if rc == 0 else "failed"
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait()
            rec["returncode"] = None
            rec["status"] = "timeout"
    rec["seconds"] = time.time() - t_start
    rep_path = Path(out_dir) / "report.json"
    if rep_path.is_file():
        try:
            rep = json.loads(rep_path.read_text())
            rec["report"] = {
                "stop": rep.get("stop"),
                "before": rep.get("before"),
                "after": rep.get("after"),
                "after_passes": rep.get("after_passes"),
                "settings": rep.get("settings"),
                "wall_s": rep.get("wall_s"),
                "rounds": rep.get("rounds"),
                "result_from_round": rep.get("result_from_round"),
                "targets_held_at_start": rep.get("targets_held_at_start"),
            }
        except Exception as ex:
            rec["report_error"] = "%s: %s" % (type(ex).__name__, ex)
    return rec


def verify_dir(path, official_verify):
    try:
        r = official_verify(Path(path))
        return {
            "status": r["status"],
            "score": float(r["score"]),
            "lambda_eff": float(r["lambda_eff"]),
            "toffoli_count": float(r["toffoli_count"]),
            "num_qubits": int(r["num_qubits"]),
            "brot": int(r["brot"]),
            "submission_sha256": r["submission_sha256"],
            "metrics": metrics_row(r["metrics"]),
            "resources": jsonable(r["resources"]),
        }
    except Exception as ex:
        return {"status": "FAIL", "error": "%s: %s" % (type(ex).__name__, ex)}


# ------------------------------------------------------------------------------------ main
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    TOOLS = OUT / "tools"
    TOOLS.mkdir(parents=True, exist_ok=True)
    (TOOLS / "dfthc_refit.py").write_bytes(gzip.decompress(base64.b64decode(B64_REFIT)))
    (TOOLS / "gauge.py").write_bytes(gzip.decompress(base64.b64decode(B64_GAUGE)))
    sys.path.insert(0, str(TOOLS))
    log("tools: dfthc_refit.py %d bytes, gauge.py %d bytes"
        % ((TOOLS / "dfthc_refit.py").stat().st_size, (TOOLS / "gauge.py").stat().st_size))

    verif_file = find_path(["/kaggle/input/**/verifiers/dfthcsos/verify.py"])
    verif_dir = verif_file.parent.parent
    comp_dir = verif_dir.parent
    sys.path.insert(0, str(verif_dir))
    km_hits = sorted(glob.glob(str(comp_dir) + "/**/kickmix*.so", recursive=True))
    km_dir = Path(km_hits[0]).parent if km_hits else None
    if km_dir is not None:
        sys.path.insert(0, str(km_dir))
    import kickmix
    log("kickmix: %s" % kickmix.__file__)

    import dfthc_refit as dr
    from dfthcsos.verify import verify as official_verify
    from dfthcsos.verify import evaluate_circuits, load_inputs
    from dfthcsos.scoreinfra import dfthc_math as dm
    log("dfthc_refit %s" % dr.__version__)

    torch = None
    try:
        import torch as _torch
        torch = _torch
        torch.set_num_threads(TORCH_THREADS)
        torch.set_default_dtype(torch.float64)
        log("torch %s, %d threads" % (torch.__version__, TORCH_THREADS))
    except Exception as ex:
        log("WARNING: torch unavailable (%s); the pruning loop cannot run" % (ex,))

    # ---------------------------------------------------------------- 1. extract V91
    sub_zip = find_path(["/kaggle/input/**/submission.zip"])
    log("submission.zip: %s" % sub_zip)
    base_dir = OUT / "v91_base"
    if base_dir.exists():
        shutil.rmtree(base_dir)
    base_dir.mkdir(parents=True)
    with zipfile.ZipFile(sub_zip) as zf:
        members = [m for m in zf.namelist() if m.startswith("dfthcsos/") and not m.endswith("/")]
        for m in members:
            (base_dir / m.split("/", 1)[1]).write_bytes(zf.read(m))
    kmb = sorted(base_dir.glob("angle_k_*.kmb"))
    log("extracted %d files, %d loaders, submission.npz=%s"
        % (len(members), len(kmb), (base_dir / "submission.npz").is_file()))
    if len(kmb) != 15 or not (base_dir / "submission.npz").is_file():
        raise RuntimeError("V91 dfthcsos/ is incomplete: %d loaders" % len(kmb))
    base_sha = {p.name: sha256_file(p) for p in kmb + [base_dir / "submission.npz"]}

    # ---------------------------------------------------------------- 2. baseline verify
    log("=== baseline official verify ===")
    base_res = official_verify(base_dir)
    base_score = float(base_res["score"])
    base_metrics = metrics_row(base_res["metrics"])
    log("BASELINE score=%.8f lambda_eff=%.12f toffoli=%s qubits=%d"
        % (base_score, base_res["lambda_eff"], base_res["toffoli_count"], base_res["num_qubits"]))
    log("BASELINE metrics: %s" % json.dumps(base_metrics))
    if abs(base_score / BASELINE_SCORE - 1.0) > 1e-4:
        raise RuntimeError("baseline score %.6f is not the V91 score %.6f" % (base_score, BASELINE_SCORE))

    # ------------------------------------------------------- 3. exact decoded vectors
    inp = load_inputs(base_dir / "submission.npz")
    with np.load(base_dir / "submission.npz", allow_pickle=False) as zf:
        z_keys = list(zf.files)
        z = {k: np.array(zf[k]) for k in z_keys}
    edges = np.asarray(z["tree_edges"], np.int64)
    brot = int(base_res["brot"])
    ev = evaluate_circuits(inp, base_dir, edges)
    words = np.asarray(ev["angle_words"], np.int64)
    if brot != int(ev["brot"]):
        raise RuntimeError("brot %d != evaluate_circuits brot %d" % (brot, ev["brot"]))
    if words.shape != z["angle_words"].shape or not np.array_equal(words, z["angle_words"]):
        raise RuntimeError("words loaded by the circuits differ from submission.npz angle_words")
    ev_metrics = metrics_row(ev["metrics"])
    for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff"):
        if ev_metrics[k] != base_metrics[k]:
            raise RuntimeError("evaluate_circuits %s %.17g != verify %s %.17g"
                               % (k, ev_metrics[k], k, base_metrics[k]))
    u_all = dm.reconstruct_u_vectors(words / float(1 << (brot - 1)), edges)
    log("words %s (brot=%d) match submission.npz exactly; u_all %s row-norm err %.3e"
        % (words.shape, brot, u_all.shape,
           float(np.abs(np.linalg.norm(u_all, axis=1) - 1.0).max())))

    w0 = np.asarray(inp.w, np.float64)
    off0 = np.asarray(inp.W, np.float64)
    if not np.array_equal(w0, np.asarray(z["W"], np.float64)):
        raise RuntimeError("inp.w differs from submission.npz W")
    official0 = official_exact(inp, u_all, w0, off0, dm)
    for k in ("error_1", "error_2", "Lambda", "E_gap", "lambda_eff"):
        if abs(official0[k] - base_metrics[k]) > 1e-9:
            raise RuntimeError("decoded-vector %s %.17g != verify %.17g"
                               % (k, official0[k], base_metrics[k]))
    log("decoded-vector evaluation == verify (max delta < 1e-9): %s" % json.dumps(official0))

    if torch is None:
        raise RuntimeError("torch is required for the C-pruning search")

    # ------------------------------------------------------------- 4. model validation
    log("=== building torch FP64 model (packed lower-triangle pair basis) ===")
    t_build = time.time()
    model = PairModel(inp, u_all)
    log("model built in %.1fs (P %s, T %s)" % (time.time() - t_build, model.P.shape, model.T_np.shape))

    tm0 = model.np_metrics(w0, off0)
    model_check = {}
    for k_model, k_off in (("e1", "error_1"), ("e2", "error_2"), ("gap", "E_gap"),
                           ("Lam", "Lambda"), ("lam_eff", "lambda_eff")):
        d = abs(tm0[k_model] - official0[k_off])
        model_check[k_model] = {"torch": tm0[k_model], "official": official0[k_off], "abs_diff": d}
        log("model check %-7s torch=%.17g official=%.17g |diff|=%.3e"
            % (k_model, tm0[k_model], official0[k_off], d))
        if not d < 1e-7:
            raise RuntimeError("torch %s differs from the official verifier by %.3e (>= 1e-7)"
                               % (k_model, d))

    # explicit packed X^T X, the 1e-12 check of the brief
    X = np.concatenate([np.einsum("bm,bc->cm", model.P_np[r], w0[r]) for r in range(model.R)], axis=0)
    e2_packed = float(np.linalg.norm(X.T @ X - model.T_np))
    del X
    packed_delta = e2_packed - official0["error_2"]
    log("packed X^T X: e2=%.17g official=%.17g delta=%.3e (must be < 1e-12)"
        % (e2_packed, official0["error_2"], packed_delta))
    if not abs(packed_delta) < 1e-12:
        raise RuntimeError("packed pair basis does not reproduce error_2 (delta %.3e)" % packed_delta)
    model_check["packed_e2"] = {"e2": e2_packed, "official": official0["error_2"],
                                "abs_diff": abs(packed_delta)}
    del model.T_np

    # -------------------------------------------------------------- 5. C=46 diagnostic
    log("=== 10 s unconstrained error_2 diagnostic at C=46 (fixed U) ===")
    diag = {"start_e2_mHa": tm0["e2"] * 1e3}
    t_diag = time.time()
    t_diag_wall = 10.0
    wd = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
    offd = torch.tensor(off0, dtype=torch.float64, requires_grad=True)
    optd = torch.optim.LBFGS([wd, offd], lr=1.0, max_iter=40, max_eval=60, history_size=20,
                             tolerance_grad=0.0, tolerance_change=0.0,
                             line_search_fn="strong_wolfe")
    diag_state = {"n": 0, "best": tm0["e2"], "best_pt": (w0.copy(), off0.copy())}

    def diag_closure():
        optd.zero_grad()
        m = model.metrics(wd, offd)
        loss = m["e2"] ** 2
        loss.backward()
        diag_state["n"] += 1
        e2 = float(m["e2"].detach())
        if e2 < diag_state["best"]:
            diag_state["best"] = e2
            diag_state["best_pt"] = (wd.detach().numpy().copy(), offd.detach().numpy().copy())
        return loss

    while time.time() - t_diag < t_diag_wall:
        try:
            optd.step(diag_closure)
        except Exception as ex:
            diag["error"] = "%s: %s" % (type(ex).__name__, ex)
            break
        if diag_state["n"] > 5000:
            break
    diag_w, diag_off = diag_state["best_pt"]
    diag_end = official_exact(inp, u_all, diag_w, diag_off, dm)
    diag.update({
        "seconds": time.time() - t_diag,
        "evals": diag_state["n"],
        "e2_min_mHa_torch": diag_state["best"] * 1e3,
        "e2_min_mHa_official": diag_end["error_2"] * 1e3,
        "error_1_mHa_official": diag_end["error_1"] * 1e3,
        "E_gap_official": diag_end["E_gap"],
        "Lambda_official": diag_end["Lambda"],
        "official": diag_end,
    })
    log("diagnostic: e2_min=%.6f mHa (official %.6f mHa, %.1fs, %d evals)"
        % (diag["e2_min_mHa_torch"], diag["e2_min_mHa_official"], diag["seconds"], diag_state["n"]))

    summary = {
        "tool": "run_v91_prune_c",
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "settings": {
            "budget_s": BUDGET_S, "refit_cap_s": REFIT_CAP_S,
            "gauge_polish": GAUGE_POLISH, "torch_threads": TORCH_THREADS,
            "c_values": list(C_VALUES), "e2_hinge_mHa": E2_HINGE * 1e3,
            "e1_hinge_mHa": E1_HINGE * 1e3, "gap_target": GAP_TARGET,
            "e2_gate_mHa": E2_GATE * 1e3, "e1_gate_mHa": E1_GATE * 1e3,
            "gap_gate": GAP_GATE, "e2_goal_mHa": E2_GOAL * 1e3, "gap_goal": GAP_GOAL,
            "refit": {"arm_B": {"rounds": 12, "max_evals": 1200, "kick_rounds": 3,
                                "e2t_mHa": 19.99985, "gap_margin": 1e-7, "threads": 4,
                                "gauge_procs": 4, "verify_after": False},
                      "arm_A": {"rounds": 8, "max_evals": 800}},
        },
        "baseline": {
            "dir": str(base_dir), "status": base_res["status"], "score": base_score,
            "lambda_eff": float(base_res["lambda_eff"]),
            "toffoli_count": float(base_res["toffoli_count"]),
            "num_qubits": int(base_res["num_qubits"]), "brot": brot,
            "submission_sha256": base_res["submission_sha256"],
            "metrics": base_metrics, "resources": jsonable(base_res["resources"]),
            "loader_sha256": base_sha,
        },
        "frozen": {
            "angle_words_shape": list(words.shape), "angle_words_sha256": hashlib.sha256(
                np.ascontiguousarray(words, dtype="<i8").tobytes()).hexdigest(),
            "brot": brot, "tree_edges_shape": list(edges.shape),
            "u_all_shape": list(u_all.shape),
            "loaders": len(kmb), "note": "U, tree_edges, angle_words and all 15 .kmb are copied unchanged",
        },
        "model_check": model_check,
        "diagnostic_C46": diag,
        "stages": [],
        "best": {"label": "V91 baseline", "dir": str(base_dir), "score": base_score,
                 "lambda_eff": float(base_res["lambda_eff"]), "is_baseline": True},
        "budget": {"budget_s": BUDGET_S, "refit_cap_s": REFIT_CAP_S},
    }
    summary_path = OUT / "v91_prune_c_summary.json"

    def flush_summary():
        summary["elapsed_s"] = round(time.time() - T0, 1)
        summary["remaining_s"] = round(BUDGET_S - (time.time() - T0), 1)
        summary_path.write_text(json.dumps(jsonable(summary), indent=2))

    flush_summary()
    best = {"score": base_score, "dir": base_dir, "label": "V91 baseline", "lambda_eff": float(base_res["lambda_eff"])}
    gauge_ok = GAUGE_POLISH
    dr_py = TOOLS / "dfthc_refit.py"

    # ------------------------------------------------------------------ 6. C loop
    for c_target in C_VALUES:
        rec = {"C_target": int(c_target), "started": time.strftime("%Y-%m-%dT%H:%M:%S")}
        summary["stages"].append(rec)
        if BUDGET_S - (time.time() - T0) < 900:
            rec["skipped"] = "wall_clock_budget"
            log("C=%d skipped: wall-clock budget" % c_target)
            flush_summary()
            break
        log("================ C_target=%d ================" % c_target)
        try:
            # 6a. exact SVD warm start
            w_svd, off_svd, sv = svd_warm_start(w0, off0, c_target)
            rec["svd"] = {"singular_values": sv.tolist(),
                          "tail": sv[:, c_target - 1].tolist() if c_target >= 1 else []}
            warm_o = official_exact(inp, u_all, w_svd, off_svd, dm)
            warm_t = model.np_metrics(w_svd, off_svd)
            rec["warm_start"] = {"official": warm_o,
                                 "torch": {k: warm_t[k] for k in ("e1", "e2", "gap", "Lam", "lam_eff")}}
            log("C=%d warm start: e1=%.4f mHa e2=%.4f mHa gap=%.9f Lambda=%.4f lam_eff=%.6f"
                % (c_target, warm_o["error_1"] * 1e3, warm_o["error_2"] * 1e3,
                   warm_o["E_gap"], warm_o["Lambda"], warm_o["lambda_eff"]))

            # 6a-bis. gauge polish (Lambda only; e1/e2/gap invariant)
            w_cur, off_cur = w_svd, off_svd
            if gauge_ok:
                t_g = time.time()
                try:
                    w_g, off_g, ginfo = gauge_point(dr, w_svd, off_svd, seed=7000 + c_target)
                    g_o = official_exact(inp, u_all, w_g, off_g, dm)
                    ok = gauge_preserves(warm_o, g_o)
                    rec["gauge_pre"] = {
                        "seconds": time.time() - t_g,
                        "lambda2_before": jsonable(ginfo.get("before")),
                        "lambda2_after": jsonable(ginfo.get("after")),
                        "before": warm_o, "after": g_o, "preserved": ok,
                    }
                    if ok:
                        w_cur, off_cur = w_g, off_g
                        log("C=%d gauge: Lambda %.4f -> %.4f (%.1fs), e1/e2/gap preserved"
                            % (c_target, warm_o["Lambda"], g_o["Lambda"], time.time() - t_g))
                    else:
                        rec["gauge_pre"]["status"] = "reverted (metrics moved)"
                        log("C=%d gauge reverted: e1/e2/gap moved" % c_target)
                    if time.time() - t_g > 600:
                        gauge_ok = False
                        rec["gauge_pre"]["disabled_future"] = "gauge call took > 600 s"
                        log("C=%d gauge disabled for the remaining C (slow)" % c_target)
                except Exception as ex:
                    rec["gauge_pre"] = {"status": "error", "error": "%s: %s" % (type(ex).__name__, ex)}
                    log("C=%d gauge failed: %s" % (c_target, rec["gauge_pre"]["error"]))

            # 6b. stage A (feasibility) + stage B (pure e2)
            st_a = optimize(model, w_cur, off_cur, "A", 800, "C%d stage A" % c_target)
            rec["stage_a"] = {
                "evals": st_a["evals"], "seconds": st_a["seconds"], "error": st_a["error"],
                "best_loss": st_a["best_loss"],
                "best_e1_mHa": st_a["best_e1"] * 1e3, "best_e2_mHa": st_a["best_e2"] * 1e3,
                "last": st_a["last"],
            }
            st_b = None
            if st_a["best_e2"] * 1e3 > 19.95 and st_a["best_e2_pt"] is not None:
                log("C=%d stage A e2=%.4f mHa > 19.95, stage B (pure e2)" % (c_target, st_a["best_e2"] * 1e3))
                st_b = optimize(model, st_a["best_e2_pt"][0], st_a["best_e2_pt"][1], "B", 600,
                                "C%d stage B" % c_target)
                rec["stage_b"] = {
                    "evals": st_b["evals"], "seconds": st_b["seconds"], "error": st_b["error"],
                    "best_e2_mHa": st_b["best_e2"] * 1e3, "best_e1_mHa": st_b["best_e1"] * 1e3,
                    "last": st_b["last"],
                }
            else:
                rec["stage_b"] = {"status": "not needed (stage A e2 <= 19.95 mHa)"}

            # 6c. exact selection and acceptance
            points = [("A_best_loss", st_a["best_loss_pt"]), ("A_best_e2", st_a["best_e2_pt"]),
                      ("A_final", st_a["final"])]
            if st_b is not None:
                points += [("B_best_e2", st_b["best_e2_pt"]), ("B_best_e1", st_b["best_e1_pt"]),
                           ("B_final", st_b["final"])]
            points = [(n, pt) for n, pt in points if pt is not None and pt[0] is not None]
            evaluated = []
            for name, (w_p, off_p) in points:
                try:
                    o = official_exact(inp, u_all, w_p, off_p, dm)
                except Exception as ex:
                    continue
                evaluated.append({"name": name, "official": o, "w": w_p, "off": off_p})
            rec["evaluated_points"] = [{"name": e["name"], "official": e["official"],
                                        "passes_gate": passes_gate(e["official"]),
                                        "goals_hit": goals_hit(e["official"])} for e in evaluated]
            rec["min_e2_mHa_official"] = min(e["official"]["error_2"] for e in evaluated) * 1e3 if evaluated else None
            feasible = [e for e in evaluated if passes_gate(e["official"])]
            rec["candidate"] = {"accepted": bool(feasible)}
            if not feasible:
                best_e2 = min(evaluated, key=lambda e: e["official"]["error_2"]) if evaluated else None
                if best_e2 is not None:
                    rec["candidate"]["best_effort"] = {"name": best_e2["name"],
                                                       "official": best_e2["official"]}
                log("C=%d: no point passes the gate (min e2 %.6f mHa)"
                    % (c_target, rec["min_e2_mHa_official"]))
                flush_summary()
                continue

            pick = min(feasible, key=lambda e: e["official"]["lambda_eff"])
            w_sel, off_sel = pick["w"].copy(), pick["off"].copy()
            sel_o = dict(pick["official"])
            log("C=%d accepted point %s: e1=%.4f mHa e2=%.4f mHa gap=%.9f Lambda=%.4f lam_eff=%.6f"
                % (c_target, pick["name"], sel_o["error_1"] * 1e3, sel_o["error_2"] * 1e3,
                   sel_o["E_gap"], sel_o["Lambda"], sel_o["lambda_eff"]))
            rec["candidate"].update({"point": pick["name"], "official": sel_o,
                                     "goals_hit": goals_hit(sel_o)})

            if gauge_ok:
                t_g = time.time()
                try:
                    w_g, off_g, ginfo = gauge_point(dr, w_sel, off_sel, seed=8000 + c_target)
                    g_o = official_exact(inp, u_all, w_g, off_g, dm)
                    ok = gauge_preserves(sel_o, g_o) and passes_gate(g_o)
                    rec["gauge_post"] = {"seconds": time.time() - t_g,
                                         "lambda2_before": jsonable(ginfo.get("before")),
                                         "lambda2_after": jsonable(ginfo.get("after")),
                                         "before": sel_o, "after": g_o, "accepted": ok}
                    if ok:
                        w_sel, off_sel, sel_o = w_g, off_g, g_o
                        log("C=%d post gauge: Lambda %.4f -> %.4f (%.1fs)"
                            % (c_target, rec["gauge_post"]["before"]["Lambda"], g_o["Lambda"],
                               time.time() - t_g))
                    if time.time() - t_g > 600:
                        gauge_ok = False
                        rec["gauge_post"]["disabled_future"] = "gauge call took > 600 s"
                except Exception as ex:
                    rec["gauge_post"] = {"status": "error", "error": "%s: %s" % (type(ex).__name__, ex)}

            # write dfthcsos_C{C} and prove the frozen arrays are untouched
            cand_dir = OUT / ("dfthcsos_C%d" % c_target)
            if cand_dir.exists():
                shutil.rmtree(cand_dir)
            write_candidate(cand_dir, base_dir, z, z_keys, w_sel, off_sel, dr)
            with np.load(cand_dir / "submission.npz", allow_pickle=False) as zf2:
                z2 = {k: np.array(zf2[k]) for k in zf2.files}
            frozen_ok = (np.array_equal(z2["U"], z["U"])
                         and np.array_equal(z2["tree_edges"], z["tree_edges"])
                         and np.array_equal(z2["angle_words"], z["angle_words"]))
            loads_ok = all(sha256_file(cand_dir / p.name) == base_sha[p.name] for p in kmb)
            written = official_exact(inp, u_all, z2["W"], z2["H2_I"] - np.sum(z2["W"], axis=1), dm)
            rec["candidate"].update({
                "dir": str(cand_dir), "frozen_arrays_unchanged": bool(frozen_ok),
                "loaders_unchanged": bool(loads_ok),
                "written_official": written, "passes_gate_written": passes_gate(written),
            })
            if not (frozen_ok and loads_ok):
                raise RuntimeError("frozen V91 arrays/loaders changed in %s" % cand_dir)
            if not passes_gate(written):
                raise RuntimeError("written candidate fails the gate: %s" % json.dumps(written))
            log("C=%d wrote %s (loaders + U/tree/words unchanged); written e2=%.4f mHa lam_eff=%.6f"
                % (c_target, cand_dir.name, written["error_2"] * 1e3, written["lambda_eff"]))

            rec["verify_candidate"] = verify_dir(cand_dir, official_verify)
            log("C=%d candidate official: %s"
                % (c_target, json.dumps({k: rec["verify_candidate"].get(k) for k in ("status", "score", "lambda_eff")})))
            if rec["verify_candidate"].get("status") == "PASS":
                sc = rec["verify_candidate"]["score"]
                if sc < best["score"]:
                    best = {"score": sc, "dir": cand_dir, "label": "dfthcsos_C%d" % c_target,
                            "lambda_eff": rec["verify_candidate"]["lambda_eff"]}
                    summary["best"] = {"label": best["label"], "dir": str(cand_dir), "score": sc,
                                       "lambda_eff": best["lambda_eff"], "is_baseline": False}
                    log("new best verified: %s score=%.6f (delta %+.4f)"
                        % (best["label"], sc, sc - base_score))
                    flush_summary()

            # 6d. dfthc_refit arm B, then arm A if B passes
            rec["refits"] = []
            remaining = BUDGET_S - (time.time() - T0)
            if remaining < 900:
                rec["refits"].append({"status": "skipped_budget", "remaining_s": round(remaining, 1)})
                log("C=%d refit skipped: %.0f s left" % (c_target, remaining))
            else:
                timeout = min(REFIT_CAP_S, max(120.0, remaining - 300.0))
                out_b = OUT / ("refit_C%d_B" % c_target)
                if out_b.exists():
                    shutil.rmtree(out_b)
                log("C=%d dfthc_refit arm B (rounds=12, max_evals=1200, timeout %.0f s)"
                    % (c_target, timeout))
                rb = run_refit(dr_py, verif_dir, km_dir, cand_dir, out_b, "B", 12, 1200, timeout)
                rb["verify"] = verify_dir(out_b / "dfthcsos", official_verify) \
                    if (out_b / "dfthcsos" / "submission.npz").is_file() and rb.get("report") else \
                    {"status": "unavailable", "reason": rb["status"]}
                rec["refits"].append(rb)
                log("C=%d arm B: %s %s verify=%s"
                    % (c_target, rb["status"], rb.get("report", {}).get("stop"),
                       json.dumps({k: rb["verify"].get(k) for k in ("status", "score", "lambda_eff")})))
                if rb["verify"].get("status") == "PASS":
                    sc = rb["verify"]["score"]
                    if sc < best["score"]:
                        best = {"score": sc, "dir": out_b / "dfthcsos", "label": "C%d arm B" % c_target,
                                "lambda_eff": rb["verify"]["lambda_eff"]}
                        summary["best"] = {"label": best["label"], "dir": str(out_b / "dfthcsos"),
                                           "score": sc, "lambda_eff": best["lambda_eff"],
                                           "is_baseline": False}
                        log("new best verified: %s score=%.6f (delta %+.4f)"
                            % (best["label"], sc, sc - base_score))
                        flush_summary()

                b_passes = bool(rb.get("report", {}).get("after_passes")) and rb["verify"].get("status") == "PASS"
                if b_passes:
                    remaining = BUDGET_S - (time.time() - T0)
                    if remaining < 900:
                        rec["refits"].append({"arm": "A", "status": "skipped_budget",
                                              "remaining_s": round(remaining, 1)})
                    else:
                        timeout_a = min(REFIT_CAP_S, max(120.0, remaining - 300.0))
                        out_a = OUT / ("refit_C%d_A" % c_target)
                        if out_a.exists():
                            shutil.rmtree(out_a)
                        log("C=%d arm B passed; chaining arm A (rounds=8, max_evals=800)" % c_target)
                        ra = run_refit(dr_py, verif_dir, km_dir, out_b / "dfthcsos", out_a, "A", 8, 800,
                                       timeout_a)
                        ra["verify"] = verify_dir(out_a / "dfthcsos", official_verify) \
                            if (out_a / "dfthcsos" / "submission.npz").is_file() and ra.get("report") else \
                            {"status": "unavailable", "reason": ra["status"]}
                        rec["refits"].append(ra)
                        log("C=%d arm A: %s %s verify=%s"
                            % (c_target, ra["status"], ra.get("report", {}).get("stop"),
                               json.dumps({k: ra["verify"].get(k) for k in ("status", "score", "lambda_eff")})))
                        if ra["verify"].get("status") == "PASS":
                            sc = ra["verify"]["score"]
                            if sc < best["score"]:
                                best = {"score": sc, "dir": out_a / "dfthcsos",
                                        "label": "C%d arm A" % c_target,
                                        "lambda_eff": ra["verify"]["lambda_eff"]}
                                summary["best"] = {"label": best["label"], "dir": str(out_a / "dfthcsos"),
                                                   "score": sc, "lambda_eff": best["lambda_eff"],
                                                   "is_baseline": False}
                                log("new best verified: %s score=%.6f (delta %+.4f)"
                                    % (best["label"], sc, sc - base_score))
                                flush_summary()
                else:
                    rec["refits"].append({"arm": "A", "status": "not_run", "reason": "arm B did not pass"})
        except Exception as ex:
            rec["error"] = "%s: %s" % (type(ex).__name__, ex)
            log("C=%d ERROR %s" % (c_target, rec["error"]))
            traceback.print_exc()
        finally:
            flush_summary()

    # ------------------------------------------------------------ 7. best + summary
    best_dir = Path(best["dir"])
    if best_dir.is_dir():
        dst = OUT / "best_verified_dfthcsos"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(best_dir, dst)
        summary["best"]["copied_to"] = str(dst)
        log("best verified folder -> %s (from %s)" % (dst, best_dir))
    summary["best"].update({"score": best["score"], "lambda_eff": best["lambda_eff"],
                            "delta_vs_baseline": best["score"] - base_score})
    summary["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    flush_summary()
    log("DONE: %s" % summary_path)
    print(json.dumps(jsonable({
        "baseline_score": base_score,
        "best": summary["best"],
        "best_dir": summary["best"].get("copied_to"),
        "per_C_min_e2_mHa": {s["C_target"]: s.get("min_e2_mHa_official") for s in summary["stages"]},
        "elapsed_s": summary["elapsed_s"],
    }), indent=2), flush=True)


if __name__ == "__main__":
    main()
'''


def _b64_gzip(path: Path) -> str:
    raw = path.read_bytes()
    return base64.b64encode(gzip.compress(raw, compresslevel=9, mtime=0)).decode("ascii")


def main() -> None:
    for name in ("dfthc_refit.py", "gauge.py"):
        if not (REFIT_DIR / name).is_file():
            raise FileNotFoundError(REFIT_DIR / name)

    if "__B64_REFIT__" not in KERNEL_SRC or "__B64_GAUGE__" not in KERNEL_SRC:
        raise RuntimeError("kernel template lost its base64 placeholders")

    b64_refit = _b64_gzip(REFIT_DIR / "dfthc_refit.py")
    b64_gauge = _b64_gzip(REFIT_DIR / "gauge.py")
    src = KERNEL_SRC.replace("__B64_REFIT__", b64_refit).replace("__B64_GAUGE__", b64_gauge)
    if "__B64_" in src:
        raise RuntimeError("unreplaced base64 placeholder")

    KDIR.mkdir(parents=True, exist_ok=True)
    kernel_path = KDIR / "run_v91_prune_c.py"
    meta_path = KDIR / "kernel-metadata.json"
    kernel_path.write_text(src)
    meta_path.write_text(json.dumps(KERNEL_METADATA, indent=2) + "\n")

    py_compile.compile(str(kernel_path), cfile=str(KDIR / "__pycache_check.pyc"),
                       doraise=True)
    (KDIR / "__pycache_check.pyc").unlink()

    # prove the embedded blobs decode back to the exact tool sources
    for blob, path in ((b64_refit, REFIT_DIR / "dfthc_refit.py"),
                       (b64_gauge, REFIT_DIR / "gauge.py")):
        back = gzip.decompress(base64.b64decode(blob))
        if hashlib.sha256(back).digest() != hashlib.sha256(path.read_bytes()).digest():
            raise RuntimeError("embedded %s does not round-trip" % path.name)

    print("wrote %s (%d bytes, sha256 %s)" % (
        kernel_path, kernel_path.stat().st_size, hashlib.sha256(kernel_path.read_bytes()).hexdigest()[:16]))
    print("wrote %s" % meta_path)
    print("embedded dfthc_refit.py: %d bytes -> %d b64 chars" % (
        (REFIT_DIR / "dfthc_refit.py").stat().st_size, len(b64_refit)))
    print("embedded gauge.py:       %d bytes -> %d b64 chars" % (
        (REFIT_DIR / "gauge.py").stat().st_size, len(b64_gauge)))


if __name__ == "__main__":
    main()
