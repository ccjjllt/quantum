#!/usr/bin/env python3
"""FP32-Turbo -> FP64 Exact Race on HIGH-B (B >= 118) Shapes!

Tests the THREE remaining unexplored frontiers where B >= 118 avoids the B <= 105 rank wall:
  1. C-Trimmed V91 (B=127, sel=11): (9,127,42) [-317T], (9,127,40) [-476T], (9,127,38) [-634T]!
  2. Smaller-R, FULL B=127 sel=10/11: (8,127,48) [69bk, Q=404], (7,127,56) [sel=10, 61bk, Q=404],
     (6,127,64) [sel=10, 53bk, Q=404], (8,118,52) [sel=10, 64bk, Q=404]!
  3. High-Headroom brot=6 Donor: (10,127,46) [RC=460, Q=402, T_heur(b=6)=6617 -> -9.76% at brot=6]!
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/highB_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()

fe = np.load("/content/femoco_exact.npz", allow_pickle=False)
vc = np.load("/content/turbo_ckpts/V91_cont.npz", allow_pickle=False)

N = 76
M = N * (N + 1) // 2
pair_rows = torch.tensor(fe["pair_rows"], dtype=torch.long, device=DEVICE)
pair_cols = torch.tensor(fe["pair_cols"], dtype=torch.long, device=DEVICE)
pair_scale_64 = torch.tensor(fe["pair_scale"], dtype=torch.float64, device=DEVICE)
pair_scale_32 = pair_scale_64.to(torch.float32)

tril_i, tril_j = np.tril_indices(M)
T_np = np.zeros((M, M), dtype=np.float64)
T_np[tril_i, tril_j] = fe["T_pair_tril"]
T_np[tril_j, tril_i] = fe["T_pair_tril"]
T_pair_64 = torch.tensor(T_np, dtype=torch.float64, device=DEVICE)
T_pair_32 = T_pair_64.to(torch.float32)
del T_np

h1_thc = torch.tensor(fe["h1_thc"], dtype=torch.float64, device=DEVICE)
S_mat = torch.tensor(fe["S"], dtype=torch.float64, device=DEVICE)
beta_1 = float(fe["beta_1"])
ecore = float(fe["ecore"])
electrons = int(fe["electrons"])
energy_upper = float(fe["energy_upper"])
H1_I_fixed = fe["H1_I"]
Hsym_lower_fixed = fe["Hsym_lower"]
h1_base = h1_thc - 0.5 * electrons * S_mat + beta_1 * torch.eye(N, dtype=torch.float64, device=DEVICE)

U_v91 = vc["U"].astype(np.float64)
w_v91 = vc["W"].astype(np.float64)


def direct_e2_32(U32, w32):
    Un = U32 / torch.linalg.vector_norm(U32, dim=2, keepdim=True).clamp_min(1e-8)
    P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale_32[None, None, :]
    X_rc = torch.einsum("rbm,rbc->rcm", P, w32)
    R, _, C = w32.shape
    Xf = X_rc.reshape(R * C, M)
    delta = Xf.T @ Xf - T_pair_32
    return torch.sqrt(delta.square().sum() + 1e-12)


@torch.no_grad()
def evaluate_exact_64(U64, w64, W64):
    Un = U64 / torch.linalg.vector_norm(U64, dim=2, keepdim=True).clamp_min(1e-12)
    P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_rc = torch.einsum("rbm,rbc->rcm", P, w64)
    R, _, C = w64.shape; Xf = X_rc.reshape(R * C, M)
    tot = Xf.new_zeros(())
    for s in range(0, M, 256):
        sl = slice(s, min(s + 256, M))
        tot += (Xf[:, sl].T @ Xf - T_pair_64[sl]).square().sum()
    e2 = float(tot.sqrt().item())
    wx_pair = torch.einsum("rc,rcm->m", W64, X_rc) / pair_scale_64
    wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
    wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
    h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
    evals = torch.linalg.eigvalsh(h1_p)
    lam_h1 = float(evals.abs().sum().item()); tr_h1 = float(evals.sum().item())
    w_B = W64 + w64.sum(dim=1)
    lam_h2 = float((0.25 * (w64.abs().sum(dim=1) + w_B.abs()).square().sum()).item())
    Lambda = lam_h1 + lam_h2
    e_sos = float(ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W64.square().sum().item())
    e_gap = float(energy_upper - e_sos)
    lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap)) if (0.0 < e_gap < 2.0 * Lambda) else float("nan")
    D_val = float((0.5 * (w64.abs().sum(dim=1).square() - w64.sum(dim=1).square()).sum()).item())
    return {"e2_mha": 1e3 * e2, "Lambda": Lambda, "E_gap": e_gap, "lambda_eff": lam_eff, "D": D_val}


@torch.no_grad()
def jacobi_gauge_64(w, W_off, n_sweeps=12):
    w, W_off = w.clone(), W_off.clone()
    R, B, C = w.shape
    angles = torch.linspace(-0.25 * math.pi, 0.25 * math.pi, 33, device=DEVICE, dtype=torch.float64)
    cg, sg = torch.cos(angles), torch.sin(angles)
    for r in range(R):
        wBr = W_off[r] + w[r].sum(dim=0)
        Mmat = torch.cat([w[r], wBr.unsqueeze(0)], dim=0)
        for _ in range(n_sweeps):
            imp = False
            for i in range(C):
                for j in range(i + 1, C):
                    a, b = Mmat[:, i].clone(), Mmat[:, j].clone()
                    ap = a[:, None] * cg[None, :] - b[:, None] * sg[None, :]
                    bp = a[:, None] * sg[None, :] + b[:, None] * cg[None, :]
                    cost = ap.abs().sum(dim=0).square() + bp.abs().sum(dim=0).square()
                    bi = int(torch.argmin(cost).item())
                    c0 = float((a.abs().sum().square() + b.abs().sum().square()).item())
                    if float(cost[bi].item()) < c0 - 1e-10:
                        th0 = float(angles[bi].item())
                        fine = torch.linspace(th0 - math.pi / 32, th0 + math.pi / 32, 33, device=DEVICE, dtype=torch.float64)
                        cf, sf = torch.cos(fine), torch.sin(fine)
                        apf = a[:, None] * cf[None, :] - b[:, None] * sf[None, :]
                        bpf = a[:, None] * sf[None, :] + b[:, None] * cf[None, :]
                        bi2 = int(torch.argmin(apf.abs().sum(dim=0).square() + bpf.abs().sum(dim=0).square()).item())
                        co, so = cf[bi2], sf[bi2]
                        Mmat[:, i] = co * a - so * b; Mmat[:, j] = so * a + co * b
                        Wi, Wj = W_off[r, i].clone(), W_off[r, j].clone()
                        W_off[r, i] = co * Wi - so * Wj; W_off[r, j] = so * Wi + co * Wj
                        imp = True
            if not imp: break
        w[r] = Mmat[:B]
    return w, W_off


def fit_W_off_64(U, w, max_iter=200):
    with torch.no_grad():
        Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True).clamp_min(1e-12)
        P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = torch.einsum("rbm,rbc->rcm", P, w).detach()
        w_l1 = w.abs().sum(dim=1).detach(); w_sum = w.sum(dim=1).detach()
    W_p = (-w_sum.clone()).detach().requires_grad_(True)
    opt = torch.optim.LBFGS([W_p], lr=0.8, max_iter=max_iter, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad()
        wx_pair = torch.einsum("rc,rcm->m", W_p, X_rc) / pair_scale_64
        wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
        wx_mat[pair_rows, pair_cols] = wx_pair; wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evs = torch.linalg.eigvalsh(h1_p)
        lam_h1 = torch.sqrt(evs.square() + 1e-12).sum(); tr_h1 = evs.sum()
        w_B = W_p + w_sum
        lam_h2 = 0.25 * (w_l1 + torch.sqrt(w_B.square() + 1e-12)).square().sum()
        Lambda = lam_h1 + lam_h2
        e_sos = ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W_p.square().sum()
        e_gap = energy_upper - e_sos
        loss = torch.sqrt(torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)) + 5e4 * torch.relu(3.916 - e_gap).square()
        loss.backward()
        return loss
    opt.step(cl)
    return W_p.detach()


def fp32_opt(U64, w64, n_adam=5000, n_lbfgs=1800, lr=1.5e-3, kappa_D=5e-6, tag="", target_e2=7.0):
    U_p = (U64 / torch.linalg.vector_norm(U64, dim=2, keepdim=True)).to(torch.float32).detach().clone().requires_grad_(True)
    w_p = w64.to(torch.float32).detach().clone().requires_grad_(True)
    if n_adam > 0:
        opt = torch.optim.Adam([{"params": [U_p], "lr": lr}, {"params": [w_p], "lr": lr}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_adam, eta_min=lr * 0.03)
        ts = time.time()
        for st in range(1, n_adam + 1):
            opt.zero_grad()
            e2 = direct_e2_32(U_p, w_p)
            loss = 1e3 * e2
            if kappa_D > 0.0:
                wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1); wsum = w_p.sum(dim=1)
                loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
            loss.backward(); opt.step(); sched.step()
            if st % 100 == 0:
                with torch.no_grad(): U_p.div_(torch.linalg.vector_norm(U_p, dim=2, keepdim=True).clamp_min(1e-8))
            if tag and (st % 2500 == 0 or st == n_adam):
                print(f"    [{tag}:adam] st={st:5d}/{n_adam} ({time.time()-ts:5.1f}s) e2={1e3*float(e2.detach()):7.3f} mHa", flush=True)
            if float(e2.detach()) * 1e3 <= target_e2 and st >= 500: break
    if n_lbfgs > 0:
        ts = time.time(); done = 0
        while done < n_lbfgs:
            sn = min(300, n_lbfgs - done)
            with torch.no_grad(): U_p.div_(torch.linalg.vector_norm(U_p, dim=2, keepdim=True).clamp_min(1e-8))
            opt_l = torch.optim.LBFGS([U_p, w_p], lr=1.0, max_iter=sn, history_size=40, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
            le = [0.0]
            def cl():
                opt_l.zero_grad()
                e2 = direct_e2_32(U_p, w_p)
                loss = 1e3 * e2
                if kappa_D > 0.0:
                    wl1 = torch.sqrt(w_p.square() + 1e-9).sum(dim=1); wsum = w_p.sum(dim=1)
                    loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
                loss.backward(); le[0] = 1e3 * float(e2.detach())
                return loss
            opt_l.step(cl); done += sn
            if tag: print(f"    [{tag}:lbfgs] it={done:4d}/{n_lbfgs} ({time.time()-ts:5.1f}s) e2={le[0]:7.3f} mHa", flush=True)
            if le[0] <= target_e2: break
    with torch.no_grad():
        Uo = U_p.detach().to(torch.float64); Uo /= torch.linalg.vector_norm(Uo, dim=2, keepdim=True)
        return Uo, w_p.detach().to(torch.float64)


def build_highB_seed(R, B, C):
    rng = np.random.default_rng(42)
    U_s = np.zeros((R, B, N), dtype=np.float64)
    w_s = np.zeros((R, B, C), dtype=np.float64)
    # Sort V91's 9 blocks by energy contribution
    blk_en = [np.sum(w_v91[r] ** 2) for r in range(9)]
    ord_r = np.argsort(-np.array(blk_en))
    for g in range(R):
        src_r = int(ord_r[g % 9])
        # Keep top-B atoms of src_r (if B <= 127)
        wn = np.linalg.norm(w_v91[src_r], axis=1)
        ord_b = np.argsort(-wn)
        kb = min(B, 127)
        U_s[g, :kb] = U_v91[src_r, ord_b[:kb]]
        if B > 127:
            v = rng.standard_normal((B - 127, N)); v /= np.linalg.norm(v, axis=1, keepdims=True)
            U_s[g, 127:] = v
        # Keep top-C columns of src_r (if g < 9), else perturb!
        cn = np.linalg.norm(w_v91[src_r], axis=0)
        ord_c = np.argsort(-cn)
        kc = min(C, 46)
        if g < 9:
            w_s[g, :kb, :kc] = w_v91[src_r][ord_b[:kb]][:, ord_c[:kc]]
            if C > 46:
                w_s[g, :kb, 46:] = 1e-3 * rng.standard_normal((kb, C - 46))
        else:
            # New 10th block: small random weights + perturbed directions to absorb residual!
            U_s[g] += 0.05 * rng.standard_normal((B, N))
            U_s[g] /= np.linalg.norm(U_s[g], axis=1, keepdims=True)
            w_s[g] = 1e-3 * rng.standard_normal((B, C))
    return torch.tensor(U_s, device=DEVICE), torch.tensor(w_s, device=DEVICE)


SHAPES = [
    (9, 127, 42),   # C-trim V91: T_heur=6183 (-317T!), B=127!
    (9, 127, 40),   # C-trim V91: T_heur=6024 (-476T!), B=127!
    (9, 127, 38),   # C-trim V91: T_heur=5866 (-634T!), B=127!
    (10, 127, 46),  # brot=6 high-headroom donor: RC=460, Q=402!
    (8, 127, 48),   # 69 banks, Q=404, T_heur=6235!
    (7, 127, 56),   # sel=10, 61 banks, B=127, Q=404, T_heur=6306!
    (8, 118, 52),   # sel=10, 64 banks, B=118, Q=404, T_heur=6499!
    (6, 127, 64),   # sel=10, 53 banks, B=127, Q=404, T_heur=6235!
]

summary = {}
for R, B, C in SHAPES:
    name = f"R{R}_B{B}_C{C}"
    print(f"\n================ HIGH-B RACE {name} (RC={R*C}, nvec={N+R*B}, sel={(N+R*B-1).bit_length()}) ================", flush=True)
    U_c, w_c = build_highB_seed(R, B, C)
    n_ad = 3000 if R == 9 else 6000
    U_c, w_c = fp32_opt(U_c, w_c, n_adam=n_ad, n_lbfgs=1800, lr=1.5e-3, kappa_D=5e-6, tag=name, target_e2=8.0)
    W_c = fit_W_off_64(U_c, w_c, max_iter=150)
    w_c, W_c = jacobi_gauge_64(w_c, W_c, n_sweeps=10)
    W_c = fit_W_off_64(U_c, w_c, max_iter=120)
    m_fin = evaluate_exact_64(U_c, w_c, W_c)
    print(f"  *** [{name}] FINAL CONTINUOUS ({time.time()-t0:.1f}s): {m_fin} ***", flush=True)
    np.savez(
        OUT_DIR / f"{name}_CONT.npz",
        U=U_c.cpu().numpy(), W=w_c.cpu().numpy(),
        H2_I=(W_c + w_c.sum(dim=1)).cpu().numpy(),
        H1_I=H1_I_fixed, Hsym_lower=Hsym_lower_fixed,
    )
    summary[name] = m_fin
    (OUT_DIR / "highB_summary.json").write_text(json.dumps(summary, indent=2))

print("\n================ HIGH-B RACE COMPLETE ================", flush=True)
print(json.dumps(summary, indent=2), flush=True)
