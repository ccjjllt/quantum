"""Burst 2 — torch identity re-check + Stage A: maximise e1/e2 headroom at fixed words.

Minimise e1+e2 (mHa) over (w, H2_I) alone, subject to lambda_eff <= 47.0 and the
E_gap domain, words held at v17.  Answers: is the 20 mHa error a *weight* limit or
a *word-table* limit?
"""
import json, os, sys, time
import numpy as np

T0 = time.time()
def lap(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)

sys.path.insert(0, "/content/qcc_data")
from scoreinfra import reference, dfthc_math  # noqa: E402
import torch  # noqa: E402
torch.backends.cuda.matmul.allow_tf32 = False

ref = reference.load_reference("/content/qcc_data/FeMoCo76o113e.fcidump")
shifts = reference.load_fixed_shifts("/content/qcc_data/FeMoCo76o113e.fixed_shifts.npz")
d = np.load("/content/qcc_data/dfthcsos/submission.npz", allow_pickle=False)
N = 76; eta = 113; ecore = float(ref["ecore"]); UPPER = reference.UPPER_ENERGY
w0 = np.asarray(d["W"], np.float64); H2_0 = np.asarray(d["H2_I"], np.float64)
S = np.asarray(dfthc_math.symmetric_from_lower(d["Hsym_lower"], N), np.float64)
beta1 = float(d["H1_I"]) - 0.5 * float(np.trace(S))
edges = np.asarray(d["tree_edges"], np.int64)
words = np.asarray(d["angle_words"], np.int64)
brot = 7
R, B, C = w0.shape
h1_thc = np.asarray(ref["h1_thc"], np.float64)
tei = np.asarray(ref["tei"], np.float64)

# static CCX per circuit of the v17 family (kickmix unavailable on the T4 box)
ccx = [245, 240, 215, 215, 215, 240, 215, 240, 209, 215, 215, 240, 215, 209, 205]
lap(f"static CCX {ccx} sum={sum(ccx)}")
Wup0 = H2_0 - w0.sum(axis=1)
met_np = dfthc_math.evaluate_dfthc_angle_words(words, w0, Wup0, S, beta1, ref, brot=brot,
                                               tree_edges=edges, energy_upper=UPPER)
lap("numpy v17: " + json.dumps({k: float(v) for k, v in met_np.items() if not isinstance(v, bool)}))

dev = "cuda"
TD = dict(dtype=torch.float64, device=dev)
edges_t = torch.as_tensor(edges, **TD)
h1_thc_t = torch.as_tensor(h1_thc, **TD)
S_t = torch.as_tensor(S, **TD)
eye_t = torch.eye(N, **TD)
T = tei.copy(); dg = np.arange(N)
T[:, :, dg, dg] += 0.5 * S[:, :, None]
T[dg, dg, :, :] += 0.5 * S[None, :, :]
T_mat_t = torch.as_tensor(T.reshape(N * N, N * N).copy(), **TD)
T_norm2 = float(np.sum(T * T))


def reconstruct_u(a, edges):
    v = torch.zeros(a.shape[0], len(edges) + 1, **TD)
    v[:, 0] = 1.0
    for t in range(len(edges)):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        th = np.pi * a[:, t]
        co, si = torch.cos(th), torch.sin(th)
        vp, vc = v[:, p].clone(), v[:, c].clone()
        v[:, p] = co * vp - si * vc
        v[:, c] = si * vp + co * vc
    return v


def evaluate(a_words, w_t, h2_t):
    v = reconstruct_u(a_words, edges_t)
    u = v / v.norm(dim=1, keepdim=True)
    ob = u[:N]
    ub = u[N:].reshape(R, B, N)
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
    x = X.reshape(-1, N * N)
    G = x @ x.T
    e2 = torch.sqrt(torch.clamp((G * G).sum() - 2.0 * (x * (x @ T_mat_t)).sum() + T_norm2, min=0.0))
    lam_h1 = lam.abs().sum()
    lam_h2 = 0.25 * torch.sum((w_t.abs().sum(dim=1) + h2_t.abs()).square())
    Lam = lam_h1 + lam_h2
    E_SOS = ecore - eta * beta1 - (lam_h1 - lam.sum()) - 0.5 * (Wup ** 2).sum()
    E_gap = UPPER - E_SOS
    lam_eff = torch.sqrt(torch.clamp(E_gap * (2 * Lam - E_gap), min=0.0))
    return dict(e1=e1, e2=e2, Lam=Lam, E_SOS=E_SOS, E_gap=E_gap, lam_eff=lam_eff)


a0 = torch.as_tensor(words / 64.0, **TD)
with torch.no_grad():
    m0 = evaluate(a0, torch.as_tensor(w0, **TD), torch.as_tensor(H2_0, **TD))
print("identity vs numpy: " + " ".join(
    f"{k}={float(m0[k])!r}(np {met_np[n]!r})" for k, n in
    (("e1", "error_1"), ("e2", "error_2"), ("Lam", "Lambda"), ("E_gap", "E_gap"), ("lam_eff", "lambda_eff"))), flush=True)

# ---- Stage A: minimise e1+e2 over (w, H2_I), lambda_eff <= 47.0
w_t = torch.as_tensor(w0.copy(), **TD).requires_grad_(True)
h2_t = torch.as_tensor(H2_0.copy(), **TD).requires_grad_(True)
LAM_T = 47.0

def loss_fn(log_every=False):
    m = evaluate(a0, w_t, h2_t)
    acc = 1000.0 * (m["e1"] + m["e2"])
    pen = 1e4 * torch.clamp(m["lam_eff"] - LAM_T, min=0.0) ** 2
    pen = pen + 1e4 * torch.clamp(-m["E_gap"], min=0.0) ** 2
    pen = pen + 1e4 * torch.clamp(m["E_gap"] - 2 * m["Lam"], min=0.0) ** 2
    return acc + pen, m

t = time.time()
with torch.no_grad():
    _, m = loss_fn()
lap(f"forward time {(time.time()-t)*1000:.0f} ms")
opt = torch.optim.LBFGS([w_t, h2_t], lr=1.0, max_iter=25, history_size=20,
                        line_search_fn="strong_wolfe", tolerance_grad=1e-14, tolerance_change=1e-16)
state = {"it": 0}
def closure():
    opt.zero_grad(set_to_none=True)
    L, m = loss_fn()
    L.backward()
    state["it"] += 1
    if state["it"] % 10 == 0:
        print(f"  it {state['it']:4d} L={float(L):9.5f} e1={1000*float(m['e1']):9.5f} e2={1000*float(m['e2']):9.5f} "
              f"lam_eff={float(m['lam_eff']):.9f} E_gap={float(m['E_gap']):.9f} Lam={float(m['Lam']):.6f}", flush=True)
    return L

best = None
for round_ in range(8):
    opt.step(closure)
    with torch.no_grad():
        L, m = loss_fn()
    cur = (float(m["e1"]), float(m["e2"]))
    print(f"round {round_}: L={float(L):.5f} e1={1000*cur[0]:.6f} e2={1000*cur[1]:.6f} "
          f"lam={float(m['lam_eff']):.9f}", flush=True)
    if best is None or cur[0] + cur[1] < best[0]:
        best = (cur[0] + cur[1], {k: float(v) for k, v in m.items()},
                w_t.detach().cpu().numpy().copy(), h2_t.detach().cpu().numpy().copy())
    if time.time() - T0 > 470:
        print("time budget reached", flush=True); break

os.makedirs("/content/qcc_runs/chem_coopt", exist_ok=True)
np.savez("/content/qcc_runs/chem_coopt/stageA.npz", w=best[2], H2_I=best[3],
         metrics=np.asarray([best[1][k] for k in ("e1", "e2", "Lam", "E_SOS", "E_gap", "lam_eff")]))
print("STAGE A BEST", json.dumps(best[1]), flush=True)
print("DONE")
