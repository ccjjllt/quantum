"""Burst 1 — GPU float64 differentiable evaluator for dfthcsos angle words.

Ports scoreinfra/dfthc_math.py to torch float64 on cuda, sanity-checks numerical
identity against the numpy reference on the v17 submission, and saves params.
Run via gpu_z1_exec.sh chem_coopt gpu1.py.
"""
import json, os, sys, time
import numpy as np

T0 = time.time()
def lap(msg):
    print(f"[{time.time()-T0:7.1f}s] {msg}", flush=True)

sys.path.insert(0, "/content/qcc_data")
from scoreinfra import reference, dfthc_math  # noqa: E402

lap("imports ok; loading reference FCIDUMP")
ref = reference.load_reference("/content/qcc_data/FeMoCo76o113e.fcidump")
shifts = reference.load_fixed_shifts("/content/qcc_data/FeMoCo76o113e.fixed_shifts.npz")
lap(f"reference loaded N={ref['orbitals']} eta={ref['electrons']} ecore={ref['ecore']}")

SUB = "/content/qcc_data/dfthcsos/submission.npz"
d = np.load(SUB, allow_pickle=False)
lap(f"submission keys: {[(k, d[k].shape, str(d[k].dtype)) for k in d.files]}")

N = int(ref["orbitals"])
eta = int(ref["electrons"])
ecore = float(ref["ecore"])
UPPER = reference.UPPER_ENERGY

# native inputs, exactly as verify.native_inputs
w = np.asarray(d["W"], dtype=np.float64)                    # (R,B,C) lowercase
H2_I = np.asarray(d["H2_I"], dtype=np.float64)              # (R,C)
Wup = H2_I - np.sum(w, axis=1)                              # (R,C) uppercase W
S = np.asarray(dfthc_math.symmetric_from_lower(d["Hsym_lower"], N), dtype=np.float64)
beta1 = float(d["H1_I"]) - 0.5 * float(np.trace(S))
tree_edges = np.asarray(d["tree_edges"], np.int64)
words = np.asarray(d["angle_words"], np.int64)
brot = 7
R, B, C = w.shape
lap(f"w{w.shape} H2_I{H2_I.shape} S{S.shape} tree{tree_edges.shape} words{words.shape} brot={brot}")

h1_thc = np.asarray(ref["h1_thc"], dtype=np.float64)
tei = np.asarray(ref["tei"], dtype=np.float64)

# ---- numpy reference metrics
met_np = dfthc_math.evaluate_dfthc_angle_words(
    words, w, Wup, S, beta1, ref, brot=brot, tree_edges=tree_edges, energy_upper=UPPER)
lap(f"numpy metrics: " + json.dumps({k: (float(v) if not isinstance(v, bool) else v) for k, v in met_np.items()}))

print("static CCX per circuit:", end=" ", flush=True)
ccx_static = []
for k in range(15):
    txt = open(f"/content/qcc_data/dfthcsos/angle_k_{k}.kmb", "rb").read().decode("latin-1")
    cnt = sum(1 for line in txt.splitlines() if line.startswith("CCX"))
    ccx_static.append(cnt)
print(ccx_static, "sum", sum(ccx_static), flush=True)

# ---- torch port
import torch
torch.backends.cuda.matmul.allow_tf32 = False
dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device", dev, torch.cuda.get_device_name(0) if dev == "cuda" else "", flush=True)

TD = dict(dtype=torch.float64, device=dev)


def reconstruct_u(a, edges):
    A = a.shape[0]
    v = torch.zeros(A, len(edges) + 1, **TD)
    v[:, 0] = 1.0
    for t in range(len(edges)):
        p, c = int(edges[t, 0]), int(edges[t, 1])
        th = np.pi * a[:, t]
        co, si = torch.cos(th), torch.sin(th)
        vp, vc = v[:, p].clone(), v[:, c].clone()
        v[:, p] = co * vp - si * vc
        v[:, c] = si * vp + co * vc
    return v


def evaluate_torch(a, w_t, h2_t, record=False):
    """a: (N+RB, N-1) theta/pi (continuous, unquantised). Returns dict of tensors."""
    v = reconstruct_u(a, edges_t)
    u = v / v.norm(dim=1, keepdim=True)
    ob = u[:N]
    ub = u[N:].reshape(R, B, N)
    X = torch.einsum("tbc,tbp,tbq->tcpq", w_t, ub, ub)          # (R,C,N,N)
    Wup_t = h2_t - w_t.sum(dim=1)                               # (R,C)
    h1p = h1_thc_t - 0.5 * eta * S_t + beta1 * eye_t - torch.einsum("tc,tcpq->pq", Wup_t, X)
    lam, vec = torch.linalg.eigh(h1p)
    # error_1: match submitted one-body rows to ideal eigenvectors on |overlap|
    with torch.no_grad():
        ov = (ob @ vec).abs().detach().cpu().numpy()
        from scipy.optimize import linear_sum_assignment
        qi, ij = linear_sum_assignment(-ov)
        matched = np.empty(N, np.float64)
        matched[qi] = lam.detach().cpu().numpy()[ij]
        matched_t = torch.as_tensor(matched, **TD)
    h1q = torch.einsum("i,ip,iq->pq", matched_t, ob, ob)
    # error_1 = || H1_THC(rebuilt) - H1_THC || == || h1_prime_qrom - h1_prime_ideal ||
    e1 = torch.linalg.matrix_norm(h1q - h1p)
    # error_2 via Gram identity
    x = X.reshape(-1, N * N)
    G = x @ x.T
    t2 = (x * (x @ T_mat_t)).sum()
    e2sq = (G * G).sum() - 2.0 * t2 + T_norm2_t
    e2 = torch.sqrt(torch.clamp(e2sq, min=0.0))
    lam_h1 = lam.abs().sum()
    lam_h2 = 0.25 * torch.sum((w_t.abs().sum(dim=1) + h2_t.abs()).square())
    Lam = lam_h1 + lam_h2
    E_SOS = ecore - eta * beta1 - (lam_h1 - lam.sum()) - 0.5 * (Wup_t ** 2).sum()
    E_gap = UPPER - E_SOS
    rad = E_gap * (2 * Lam - E_gap)
    lam_eff = torch.sqrt(torch.clamp(rad, min=0.0))
    out = dict(e1=e1, e2=e2, Lam=Lam, E_gap=E_gap, lam_eff=lam_eff, lam_h1=lam_h1, lam_h2=lam_h2, E_SOS=E_SOS)
    if record:
        out["ok_domain"] = bool(0 < float(E_gap) and float(E_gap) <= 2 * float(Lam))
    return out


edges_t = torch.as_tensor(tree_edges, **TD)
h1_thc_t = torch.as_tensor(h1_thc, **TD)
S_t = torch.as_tensor(S, **TD)
eye_t = torch.eye(N, **TD)
# T = tei + 0.5 S x I + 0.5 I x S  (the shift the verifier subtracts)
T = tei.copy()
dg = np.arange(N)
T[:, :, dg, dg] += 0.5 * S[:, :, None]
T[dg, dg, :, :] += 0.5 * S[None, :, :]
T_mat_t = torch.as_tensor(T.reshape(N * N, N * N).copy(), **TD)
T_norm2_t = torch.as_tensor(float(np.sum(T * T)), **TD)
lap("T_mat built")

a = torch.as_tensor(words / float(1 << (brot - 1)), **TD).requires_grad_(False)
w_t = torch.as_tensor(w.copy(), **TD)
h2_t = torch.as_tensor(H2_I.copy(), **TD)
with torch.no_grad():
    met_t = evaluate_torch(a, w_t, h2_t)
lap("torch metrics: " + json.dumps({k: float(v) for k, v in met_t.items()}))

print("\n=== identity check (numpy vs torch) ===", flush=True)
for key, nk in (("e1", "error_1"), ("e2", "error_2"), ("Lam", "Lambda"), ("E_gap", "E_gap"), ("lam_eff", "lambda_eff")):
    a1 = float(met_t[key]); a2 = float(met_np[nk])
    print(f"{key:8s} torch={a1!r:26s} numpy={a2!r:26s} absdiff={abs(a1-a2):.3e} reldiff={abs(a1-a2)/max(abs(a2),1e-300):.3e}")

# score on the v17 grid
Ttot = 6500 + 2 * sum(ccx_static)
Qtot = 405
print(f"\nT_total={Ttot} Q={Qtot} score={float(met_t['lam_eff'])*Ttot*Qtot:.6f}")

os.makedirs("/content/qcc_runs/chem_coopt", exist_ok=True)
np.savez("/content/qcc_runs/chem_coopt/params.npz",
         words=words.astype(np.int64), w=w, H2_I=H2_I, S=S, beta1=np.float64(beta1),
         tree_edges=tree_edges, brot=np.int64(brot), ccx_static=np.asarray(ccx_static),
         met_np=np.asarray([float(met_np[k]) for k in ("error_1", "error_2", "Lambda", "E_SOS", "E_gap", "lambda_eff")]))
np.savez("/content/qcc_runs/chem_coopt/eval_identity.npz",
         met_t=np.asarray([float(met_t[k]) for k in ("e1", "e2", "Lam", "E_SOS", "E_gap", "lam_eff")]))
lap("saved params.npz + eval_identity.npz")
print("DONE")
