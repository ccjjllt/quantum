"""Burst 4b — sensitivity breakdown + line-searched descent at 7 bits + 6-bit STE QAT."""
import json, os, sys, time
import numpy as np

T0 = time.time()
def lap(m): print(f"[{time.time()-T0:7.1f}s] {m}", flush=True)

os.system("ls -la /content/qcc_runs/chem_coopt/ 2>/dev/null")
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
Wup0 = H2_0 - w0.sum(axis=1)
lap("loaded")

# ---------- 2. numpy sensitivity of clearing bit 0 ----------
def metrics(tab):
    m = dfthc_math.evaluate_dfthc_angle_words(tab, w0, Wup0, S, beta1, ref, brot=7,
                                              tree_edges=edges, energy_upper=UPPER)
    return 1000 * m["error_1"], 1000 * m["error_2"], m["lambda_eff"]

def show(tag, tab):
    e1, e2, le = metrics(tab)
    print(f"  {tag:38s} e1={e1:12.4f} e2={e2:12.4f} lam_eff={le:.9f}", flush=True)

show("shipped 7-bit", words)
t = words.copy(); t[:76] &= ~1
show("clear bit0, one-body rows only", t)
t = words.copy(); t[76:] &= ~1
show("clear bit0, two-body rows only", t)
t = words.copy()
t[76:, 0::5] &= ~1
show("clear bit0, two-body rows, slot 0 only", t)
t = words.copy(); t &= ~1; t[:, 0::5] |= (words[:, 0::5] & 1)
show("clear bit0 everywhere except slot 0", t)
t = words.copy(); t &= ~2
show("clear bit1 everywhere (reference)", t)
lap("sensitivity done")

# ---------- torch ----------
dev = "cuda"; TD = dict(dtype=torch.float64, device=dev)
edges_t = torch.as_tensor(edges, **TD); h1_thc_t = torch.as_tensor(h1_thc, **TD)
S_t = torch.as_tensor(S, **TD); eye_t = torch.eye(N, **TD)
T = tei.copy(); dg = np.arange(N)
T[:, :, dg, dg] += 0.5 * S[:, :, None]; T[dg, dg, :, :] += 0.5 * S[None, :, :]
T_mat_t = torch.as_tensor(T.reshape(N * N, N * N).copy(), **TD)
T_norm2 = float(np.sum(T * T))
lap(f"||T||_F={np.sqrt(T_norm2):.4f}")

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
    return dict(e1=e1, e2=e2, Lam=Lam, E_gap=E_gap, lam_eff=lam_eff, E_SOS=E_SOS)

def report(tag, a, w_t, h2_t):
    with torch.no_grad():
        m = evaluate(a, w_t, h2_t)
    print(f"  {tag:22s} e1={1000*float(m['e1']):12.4f} e2={1000*float(m['e2']):11.4f} "
          f"lam_eff={float(m['lam_eff']):.9f} E_gap={float(m['E_gap']):.6f}", flush=True)
    return {k: float(v) for k, v in m.items()}

# ---------- 3. 7-bit continuous descent ----------
a = torch.as_tensor(words / 64.0, **TD).requires_grad_(True)
w_t = torch.as_tensor(w0.copy(), **TD).requires_grad_(True)
h2 = torch.as_tensor(H2_0.copy(), **TD).requires_grad_(True)
eta0 = 3e-3
best = (1e9, None, None, None, None)
m0 = evaluate(a, w_t, h2); F0 = float(m0["e1"] + m0["e2"])
F0.backward() if False else None
lap(f"start F={F0:.6f}")
for r in range(200):
    m = evaluate(a, w_t, h2)
    F = m["e1"] + m["e2"] + torch.clamp(m["lam_eff"] - 47.0, min=0.0)
    F.backward()
    gs = [a.grad, w_t.grad, h2.grad]
    gm = max(float(g.abs().max()) for g in gs)
    dirs = [-g / gm for g in gs]
    for g in gs:
        g.zero_()
    f0 = float(F)
    cand = None
    for _ in range(10):
        a2 = (a + eta0 * dirs[0]).detach().requires_grad_(True)
        w2 = (w_t + eta0 * dirs[1]).detach().requires_grad_(True)
        h22 = (h2 + eta0 * dirs[2]).detach().requires_grad_(True)
        with torch.no_grad():
            m2 = evaluate(a2, w2, h22)
            f2 = float(m2["e1"] + m2["e2"] + torch.clamp(m2["lam_eff"] - 47.0, min=0.0))
        if f2 < f0:
            cand = (a2, w2, h22); eta0 *= 1.4
            break
        eta0 *= 0.3
    if cand is None:
        print("  line search exhausted", flush=True); break
    a, w_t, h2 = cand
    if r % 10 == 0:
        mm = report(f"c7 r={r} eta={eta0:.1e}", a, w_t, h2)
        if mm["e1"] + mm["e2"] < best[0]:
            best = (mm["e1"] + mm["e2"], a.detach().cpu().numpy(), w_t.detach().cpu().numpy(),
                    h2.detach().cpu().numpy(), mm)
    if time.time() - T0 > 300:
        break
if best[1] is None:
    best = (0, a.detach().cpu().numpy(), w_t.detach().cpu().numpy(), h2.detach().cpu().numpy(),
            report("c7 final", a, w_t, h2))
report("c7 FINAL", torch.as_tensor(best[1], **TD), torch.as_tensor(best[2], **TD), torch.as_tensor(best[3], **TD))
np.savez("/content/qcc_runs/chem_coopt/desc_c7.npz", a=best[1], w=best[2], H2_I=best[3],
         metrics=np.asarray([best[4][k] for k in ("e1", "e2", "Lam", "E_SOS", "E_gap", "lam_eff")]))
lap("c7 saved")

# ---------- 4. 6-bit (even) STE QAT from the c7 point ----------
if time.time() - T0 < 380:
    step = 1 / 32.0
    a = torch.as_tensor(best[1], **TD).requires_grad_(True)
    w_t = torch.as_tensor(best[2], **TD).requires_grad_(True)
    h2 = torch.as_tensor(best[3], **TD).requires_grad_(True)
    opt = torch.optim.Adam([a, w_t, h2], lr=2e-3)
    b6 = (1e9, None, None, None, None)
    for it in range(300):
        for g in opt.param_groups:
            g["lr"] = 2e-3 * (0.5 ** (it / 150.0))
        opt.zero_grad(set_to_none=True)
        aq = torch.round(a / step) * step
        ae = a + (aq - a).detach()
        m = evaluate(ae, w_t, h2)
        F = 1000 * (m["e1"] + m["e2"]) + 1e3 * torch.clamp(m["lam_eff"] - 47.0, min=0.0)
        F.backward(); opt.step()
        if it % 30 == 0 or it == 299:
            with torch.no_grad():
                aq = torch.round(a / step) * step
                mq = evaluate(aq, w_t, h2)
            e1 = 1000 * float(mq["e1"]); e2 = 1000 * float(mq["e2"])
            print(f"  q6 it={it:3d} e1={e1:12.4f} e2={e2:11.4f} lam={float(mq['lam_eff']):.9f}", flush=True)
            if e1 + e2 < b6[0]:
                b6 = (e1 + e2, aq.detach().cpu().numpy(), w_t.detach().cpu().numpy(),
                      h2.detach().cpu().numpy(), {k: float(v) for k, v in mq.items()})
        if time.time() - T0 > 560:
            break
    if b6[1] is not None:
        np.savez("/content/qcc_runs/chem_coopt/desc_q6.npz", a=b6[1], w=b6[2], H2_I=b6[3],
                 metrics=np.asarray([b6[4][k] for k in ("e1", "e2", "Lam", "E_SOS", "E_gap", "lam_eff")]))
        print("  q6 BEST e1=%.4f mHa e2=%.4f mHa lam=%.9f" % (1000 * b6[4]["e1"], 1000 * b6[4]["e2"], b6[4]["lam_eff"]), flush=True)
lap("q6 done")
print("DONE")
