"""Burst 4 — is 20 mHa a floor?  Normalised steepest descent + backtracking line search
on (theta, w, H2_I), then the same on the 6-bit (even-word) grid with straight-through.

Robust line search because the model is sharply curved (raw Adam diverges).
"""
import json, os, sys, time
import numpy as np

T0 = time.time()
def lap(m): print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)

sys.path.insert(0, "/content/qcc_data")
from scoreinfra import reference, dfthc_math  # noqa: E402
import torch  # noqa: E402
torch.backends.cuda.matmul.allow_tf32 = False

ref = reference.load_reference("/content/qcc_data/FeMoCo76o113e.fcidump")
reference.load_fixed_shifts("/content/qcc_data/FeMoCo76o113e.fixed_shifts.npz")
d = np.load("/content/qcc_data/dfthcsos/submission.npz", allow_pickle=False)
N = 76; eta = 113; ecore = float(ref["ecore"]); UPPER = reference.UPPER_ENERGY
w0 = np.asarray(d["W"], np.float64); H2_0 = np.asarray(d["H2_I"], np.float64)
S = np.asarray(dfthc_math.symmetric_from_lower(d["Hsym_lower"], N), np.float64)
beta1 = float(d["H1_I"]) - 0.5 * float(np.trace(S))
edges = np.asarray(d["tree_edges"], np.int64)
words = np.asarray(d["angle_words"], np.int64)
R, B, C = w0.shape
h1_thc = np.asarray(ref["h1_thc"], np.float64)
tei = np.asarray(ref["tei"], np.float64)

dev = "cuda"; TD = dict(dtype=torch.float64, device=dev)
edges_t = torch.as_tensor(edges, **TD); h1_thc_t = torch.as_tensor(h1_thc, **TD)
S_t = torch.as_tensor(S, **TD); eye_t = torch.eye(N, **TD)
T = tei.copy(); dg = np.arange(N)
T[:, :, dg, dg] += 0.5 * S[:, :, None]; T[dg, dg, :, :] += 0.5 * S[None, :, :]
T_mat_t = torch.as_tensor(T.reshape(N * N, N * N).copy(), **TD)
T_norm2 = float(np.sum(T * T))
TN = float(np.linalg.norm(T))
lap(f"||T||_F = {TN:.6f}")

def reconstruct_u(a, edges):
    v = torch.zeros(a.shape[0], len(edges) + 1, **TD); v[:, 0] = 1.0
    for t in range(len(edges)):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        th = np.pi * a[:, t]; co, si = torch.cos(th), torch.sin(th)
        vp, vc = v[:, p].clone(), v[:, c].clone()
        v[:, p] = co * vp - si * vc; v[:, c] = si * vp + co * vc
    return v

def evaluate(a, w_t, h2_t):
    v = reconstruct_u(a, edges_t)
    u = v / v.norm(dim=1, keepdim=True)
    ob = u[:N]; ub = u[N:].reshape(R, B, N)
    X = torch.einsum("tbc,tbp,tbq->tcpq", w_t, ub, ub)
    Wup = h2_t - w_t.sum(dim=1)
    h1p = h1_thc_t - 0.5 * eta * S_t + beta1 * eye_t - torch.einsum("tc,tcpq->pq", Wup, X)
    lam, vec = torch.linalg.eigh(h1p)
    with torch.no_grad():
        from scipy.optimize import linear_sum_assignment
        ov = (ob @ vec).detach().abs().cpu().numpy()
        qi, ij = linear_sum_assignment(-ov)
        matched = np.empty(N); matched[qi] = lam.detach().cpu().numpy()[ij]
        matched_t = torch.as_tensor(matched, **TD)
    h1q = torch.einsum("i,ip,iq->pq", matched_t, ob, ob)
    e1 = torch.linalg.matrix_norm(h1q - h1p)
    x = X.reshape(-1, N * N); G = x @ x.T
    e2 = torch.sqrt(torch.clamp((G * G).sum() - 2.0 * (x * (x @ T_mat_t)).sum() + T_norm2, min=0.0))
    lam_h1 = lam.abs().sum()
    lam_h2 = 0.25 * torch.sum((w_t.abs().sum(dim=1) + h2_t.abs()).square())
    Lam = lam_h1 + lam_h2
    E_SOS = ecore - eta * beta1 - (lam_h1 - lam.sum()) - 0.5 * (Wup ** 2).sum()
    E_gap = UPPER - E_SOS
    lam_eff = torch.sqrt(torch.clamp(E_gap * (2 * Lam - E_gap), min=0.0))
    return dict(e1=e1, e2=e2, Lam=Lam, E_SOS=E_SOS, E_gap=E_gap, lam_eff=lam_eff)

def F_of(m, lam_cap=None):
    f = m["e1"] + m["e2"]
    if lam_cap is not None:
        f = f + 1.0 * torch.clamp(m["lam_eff"] - lam_cap, min=0.0)
    return f

grid = [1.0, 1.0, 1.0]
def quant(a, bits):
    """a -> nearest grid point with `bits` significant levels across [0,1)."""
    step = 2.0 ** (-(bits - 1))
    return torch.round(a / step) * step

def run(tag, bits, rounds, tmax):
    lam_cap = 47.0
    a = torch.as_tensor(words / 64.0, **TD)
    if bits is not None:
        a = quant(a, bits)
    a = a.clone().requires_grad_(True)
    w_t = torch.as_tensor(w0.copy(), **TD).requires_grad_(True)
    h2_t = torch.as_tensor(H2_0.copy(), **TD).requires_grad_(True)
    eta0 = 1e-2
    best = None
    for r in range(rounds):
        a_eff = a if bits is None else a + (quant(a, bits) - a).detach()
        m = evaluate(a_eff, w_t, h2_t)
        f = F_of(m, lam_cap)
        f0 = float(f)
        f.backward()
        with torch.no_grad():
            gs = [a.grad, w_t.grad, h2_t.grad]
            gmax = max(float(g.abs().max()) for g in gs)
            dirs = [-g / gmax for g in gs]
            ok = False
            for trial in range(12):
                for g in gs: g.zero_()
                a2 = (a + eta0 * dirs[0]).detach().requires_grad_(True)
                w2 = (w_t + eta0 * dirs[1]).detach().requires_grad_(True)
                h22 = (h2_t + eta0 * dirs[2]).detach().requires_grad_(True)
                a2e = a2 if bits is None else a2 + (quant(a2, bits) - a2).detach()
                m2 = evaluate(a2e, w2, h22)
                f2 = float(F_of(m2, lam_cap))
                if f2 < f0:
                    a, w_t, h2_t = a2, w2, h22
                    ok = True
                    eta0 *= 1.5
                    break
                eta0 *= 0.35
            if not ok:
                break
        if r % 5 == 0 or not ok:
            with torch.no_grad():
                a_eff = a if bits is None else a + (quant(a, bits) - a).detach()
                mv = evaluate(a_eff, w_t, h2_t)
            print(f"  [{tag}] r={r:3d} eta={eta0:.3e} e1={1000*float(mv['e1']):10.4f} "
                  f"e2={1000*float(mv['e2']):10.4f} lam={float(mv['lam_eff']):.9f} "
                  f"E_gap={float(mv['E_gap']):.6f} Lam={float(mv['Lam']):.4f}", flush=True)
            if best is None or float(mv["e1"] + mv["e2"]) < best[0]:
                best = (float(mv["e1"] + mv["e2"]), a.detach().cpu().numpy().copy(),
                        w_t.detach().cpu().numpy().copy(), h2_t.detach().cpu().numpy().copy(),
                        {k: float(v) for k, v in mv.items()})
        if not ok or time.time() - T0 > tmax:
            break
    lap(f"{tag} stopped (ok={ok})")
    np.savez(f"/content/qcc_runs/chem_coopt/desc_{tag}.npz", a=best[1], w=best[2], H2_I=best[3],
             metrics=np.asarray([best[4][k] for k in ("e1", "e2", "Lam", "E_SOS", "E_gap", "lam_eff")]))
    print(f"{tag} BEST e1={1000*best[4]['e1']:.6f} e2={1000*best[4]['e2']:.6f} "
          f"lam={best[4]['lam_eff']:.9f}", flush=True)
    return best

lap("start 7-bit continuous descent")
run("c7", None, 300, 260)
if time.time() - T0 < 420:
    lap("start 6-bit (even) STE descent")
    run("q6", 6, 300, 540)
print("DONE")
