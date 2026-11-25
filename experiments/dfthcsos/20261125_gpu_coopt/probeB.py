"""Burst 3 — headroom forensics.

1. numpy metrics of the *continuous* U table in submission.npz (no word quantisation).
2. accuracy cost of projecting the words onto 7/6/5-bit grids (no refit).
3. Adam refit of (w, H2_I) at fixed words (does e2 move below 20 mHa?).
"""
import json, os, sys, time
import numpy as np

T0 = time.time()
def lap(m):
    print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)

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
U = np.asarray(d["U"], np.float64)
brot = 7
R, B, C = w0.shape
h1_thc = np.asarray(ref["h1_thc"], np.float64)
tei = np.asarray(ref["tei"], np.float64)
Wup0 = H2_0 - w0.sum(axis=1)

def show(tag, m):
    print(f"{tag}: e1={1000*float(m['error_1']):.6f} e2={1000*float(m['error_2']):.6f} "
          f"Lam={float(m['Lambda']):.6f} E_gap={float(m['E_gap']):.9f} lam_eff={float(m['lambda_eff']):.9f}", flush=True)

# 1. continuous two-body table: U holds the R*B two-body rows only, so pair it with
#    the word-decoded one-body block (e1 and e2 depend on disjoint halves).
one_body = dfthc_math.reconstruct_u_vectors(words / 64.0, edges)[:N]
u_all = np.concatenate([one_body, np.asarray(d["U"], np.float64).reshape(R * B, N)], axis=0)
mU = dfthc_math.evaluate_dfthc_vectors(u_all, w0, Wup0, S, beta1, ref, energy_upper=UPPER)
show("U continuous (2-body) + word 1-body", mU)
lap("U metrics done")

# 2. word quantisation projections (no refit)
mv = dfthc_math.evaluate_dfthc_angle_words(words, w0, Wup0, S, beta1, ref, brot=brot,
                                           tree_edges=edges, energy_upper=UPPER)
show("words 7-bit (v17)", mv)
for keep in (6, 5, 4):
    step = 1 << (7 - keep)
    wq = (words // step) * step            # clear low bits, keep top `keep` bits
    mq = dfthc_math.evaluate_dfthc_angle_words(wq, w0, Wup0, S, beta1, ref, brot=brot,
                                               tree_edges=edges, energy_upper=UPPER)
    show(f"words keep top {keep} bits", mq)
lap("projection metrics done")

# 3. Adam refit of (w, H2_I)
dev = "cuda"; TD = dict(dtype=torch.float64, device=dev)
edges_t = torch.as_tensor(edges, **TD); h1_thc_t = torch.as_tensor(h1_thc, **TD)
S_t = torch.as_tensor(S, **TD); eye_t = torch.eye(N, **TD)
T = tei.copy(); dg = np.arange(N)
T[:, :, dg, dg] += 0.5 * S[:, :, None]; T[dg, dg, :, :] += 0.5 * S[None, :, :]
T_mat_t = torch.as_tensor(T.reshape(N * N, N * N).copy(), **TD)
T_norm2 = float(np.sum(T * T))

def reconstruct_u(a, edges):
    v = torch.zeros(a.shape[0], len(edges) + 1, **TD); v[:, 0] = 1.0
    for t in range(len(edges)):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        th = np.pi * a[:, t]; co, si = torch.cos(th), torch.sin(th)
        vp, vc = v[:, p].clone(), v[:, c].clone()
        v[:, p] = co * vp - si * vc; v[:, c] = si * vp + co * vc
    return v

def evaluate(a_words, w_t, h2_t):
    v = reconstruct_u(a_words, edges_t)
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

a0 = torch.as_tensor(words / 64.0, **TD)
with torch.no_grad():
    m = evaluate(a0, torch.as_tensor(w0, **TD), torch.as_tensor(H2_0, **TD))
print("torch v17 check: e1=%.9f e2=%.9f lam=%.12f" % (float(m["e1"]), float(m["e2"]), float(m["lam_eff"])), flush=True)

w_t = torch.as_tensor(w0.copy(), **TD).requires_grad_(True)
h2_t = torch.as_tensor(H2_0.copy(), **TD).requires_grad_(True)
L, m = (1000.0 * (evaluate(a0, w_t, h2_t)["e1"] + evaluate(a0, w_t, h2_t)["e2"])), None
M = evaluate(a0, w_t, h2_t)
L = 1000.0 * (M["e1"] + M["e2"])
L.backward()
print("grad norms: |dw|=%.3e |dH2|=%.3e  |w|=%.3e" % (
    float(w_t.grad.abs().max()), float(h2_t.grad.abs().max()), float(w_t.abs().max())), flush=True)
w_t.grad = None; h2_t.grad = None

for lr in (1e-2, 3e-2, 1e-1):
    wt = torch.as_tensor(w0.copy(), **TD).requires_grad_(True)
    ht = torch.as_tensor(H2_0.copy(), **TD).requires_grad_(True)
    opt = torch.optim.Adam([wt, ht], lr=lr)
    hist = []
    for it in range(120):
        opt.zero_grad(set_to_none=True)
        M = evaluate(a0, wt, ht)
        L = 1000.0 * (M["e1"] + M["e2"]) + 1e4 * torch.clamp(M["lam_eff"] - 47.0, min=0) ** 2
        L.backward(); opt.step()
        if it % 30 == 29:
            with torch.no_grad():
                Mv = evaluate(a0, wt, ht)
            hist.append((1000 * float(Mv["e1"]), 1000 * float(Mv["e2"]), float(Mv["lam_eff"])))
    print(f"adam lr={lr}: {hist}", flush=True)
    np.savez(f"/content/qcc_runs/chem_coopt/adam_lr{lr}.npz", w=wt.detach().cpu().numpy(),
             H2_I=ht.detach().cpu().numpy())
lap("adam done")
print("DONE")
