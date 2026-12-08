#!/usr/bin/env python3
"""FP32-Turbo -> FP64 Exact Race on the PROVEN FEASIBLE B>=94 sel=10 & C-Trimmed Goldmine!

Having proven that B=63 (37.7 mHa even at RC=900) and B=79 (37.1 mHa) hit a physical rank wall
while B=96 ALREADY hits 19.25 mHa in 30s and B=127 hits 13.85 mHa in 83s, we immediately race
the HIGHEST-ROI feasible shapes:
  1. (9, 105, 46)  [sel=10, B=105, T_heur=6042, Q=405 -> -7.37% wired / -0.8% unwired!] (EXACT V91 R=9 fade!)
  2. (9, 105, 43)  [sel=10, B=105, T_heur=5808, Q=405 -> -9.1% wired / -2.6% unwired!]
  3. (10, 94, 43)  [sel=10, B=94,  T_heur=5715, Q=405 -> -9.86% wired / -3.3% unwired!]
  4. (10, 94, 46)  [sel=10, B=94,  T_heur=5976, Q=405 -> -7.9% wired / -1.3% unwired!]
  5. (9, 127, 41)  [sel=11, B=127, T_heur=6105, Q=405 -> -6.9% wired!] (EXACT V91 C-trim!)
  6. (8, 118, 52)  [sel=10, B=118, T_heur=6499, Q=404 -> -4.12% wired!]
  7. (7, 127, 56)  [sel=10, B=127, T_heur=6254, Q=404 -> -6.0% wired!]
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/sel10_winners")
OUT_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()

fe = np.load("/content/femoco_exact.npz", allow_pickle=False)
v91 = np.load("/content/v91_diag.npz", allow_pickle=False)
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

# Start directly from V91_cont (13.85 mHa continuous!) for ultra-clean R=9 fades!
U_v91 = vc["U"].astype(np.float64)
w_v91 = vc["W"].astype(np.float64)
W_off_v91 = (vc["H2_I"] - w_v91.sum(axis=1)).astype(np.float64)


def direct_e2_32(U32: torch.Tensor, w32: torch.Tensor) -> torch.Tensor:
    Un = U32 / torch.linalg.vector_norm(U32, dim=2, keepdim=True).clamp_min(1e-8)
    P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale_32[None, None, :]
    X_rc = torch.einsum("rbm,rbc->rcm", P, w32)
    R, _, C = w32.shape
    Xf = X_rc.reshape(R * C, M)
    delta = Xf.T @ Xf - T_pair_32
    return torch.sqrt(delta.square().sum() + 1e-12)


@torch.no_grad()
def evaluate_exact_64(U64: torch.Tensor, w64: torch.Tensor, W64: torch.Tensor) -> dict:
    Un = U64 / torch.linalg.vector_norm(U64, dim=2, keepdim=True).clamp_min(1e-12)
    P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale_64[None, None, :]
    X_rc = torch.einsum("rbm,rbc->rcm", P, w64)
    R, _, C = w64.shape
    Xf = X_rc.reshape(R * C, M)
    tot = Xf.new_zeros(())
    for s in range(0, M, 256):
        sl = slice(s, min(s + 256, M))
        tot += (Xf[:, sl].T @ Xf - T_pair_64[sl]).square().sum()
    e2 = float(tot.sqrt().item())

    wx_pair = torch.einsum("rc,rcm->m", W64, X_rc) / pair_scale_64
    wx_mat = torch.zeros((N, N), dtype=torch.float64, device=DEVICE)
    wx_mat[pair_rows, pair_cols] = wx_pair
    wx_mat[pair_cols, pair_rows] = wx_pair
    h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
    evals = torch.linalg.eigvalsh(h1_p)
    lam_h1 = float(evals.abs().sum().item())
    tr_h1 = float(evals.sum().item())
    w_B = W64 + w64.sum(dim=1)
    lam_h2 = float((0.25 * (w64.abs().sum(dim=1) + w_B.abs()).square().sum()).item())
    Lambda = lam_h1 + lam_h2
    e_sos = float(ecore - electrons * beta_1 - (lam_h1 - tr_h1) - 0.5 * W64.square().sum().item())
    e_gap = float(energy_upper - e_sos)
    lam_eff = math.sqrt(e_gap * (2.0 * Lambda - e_gap)) if (0.0 < e_gap < 2.0 * Lambda) else float("nan")
    D_val = float((0.5 * (w64.abs().sum(dim=1).square() - w64.sum(dim=1).square()).sum()).item())
    return {"e2_mha": 1e3 * e2, "Lambda": Lambda, "E_gap": e_gap, "lambda_eff": lam_eff, "D": D_val}


@torch.no_grad()
def jacobi_gauge_64(w: torch.Tensor, W_off: torch.Tensor, n_sweeps: int = 12):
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
                        Mmat[:, i] = co * a - so * b
                        Mmat[:, j] = so * a + co * b
                        Wi, Wj = W_off[r, i].clone(), W_off[r, j].clone()
                        W_off[r, i] = co * Wi - so * Wj
                        W_off[r, j] = so * Wi + co * Wj
                        imp = True
            if not imp:
                break
        w[r] = Mmat[:B]
    return w, W_off


def fit_W_off_64(U: torch.Tensor, w: torch.Tensor, W_init: torch.Tensor | None = None, max_iter: int = 200):
    with torch.no_grad():
        Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True).clamp_min(1e-12)
        P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = torch.einsum("rbm,rbc->rcm", P, w).detach()
        w_l1 = w.abs().sum(dim=1).detach()
        w_sum = w.sum(dim=1).detach()
    W_p = (W_init.clone() if W_init is not None else -w_sum.clone()).detach().requires_grad_(True)
    opt = torch.optim.LBFGS([W_p], lr=0.8, max_iter=max_iter, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
    def closure():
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
        rad = torch.clamp(e_gap * (2.0 * Lambda - e_gap), min=1.0)
        loss = torch.sqrt(rad) + 5e4 * torch.relu(3.916 - e_gap).square()
        loss.backward()
        return loss
    opt.step(closure)
    return W_p.detach()


def fp32_opt(U64, w64, n_adam=4000, n_lbfgs=1500, lr=2e-3, kappa_D=5e-6, retire_mask=None, retire_alpha=1.0, tag="", target_e2=10.0):
    U_p = (U64 / torch.linalg.vector_norm(U64, dim=2, keepdim=True)).to(torch.float32).detach().clone().requires_grad_(True)
    w_p = w64.to(torch.float32).detach().clone().requires_grad_(True)
    w_anc = w_p.detach().clone() if retire_mask is not None else None
    if n_adam > 0:
        opt = torch.optim.Adam([{"params": [U_p], "lr": lr}, {"params": [w_p], "lr": lr}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_adam, eta_min=lr * 0.03)
        ts = time.time()
        for st in range(1, n_adam + 1):
            opt.zero_grad()
            w_eff = torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_anc, w_p) if retire_mask is not None else w_p
            e2 = direct_e2_32(U_p, w_eff)
            loss = 1e3 * e2
            if kappa_D > 0.0:
                wl1 = torch.sqrt(w_eff.square() + 1e-9).sum(dim=1)
                wsum = w_eff.sum(dim=1)
                loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
            loss.backward()
            if retire_mask is not None and w_p.grad is not None:
                w_p.grad = torch.where(retire_mask.unsqueeze(-1), torch.zeros_like(w_p.grad), w_p.grad)
            opt.step(); sched.step()
            if st % 100 == 0:
                with torch.no_grad():
                    U_p.div_(torch.linalg.vector_norm(U_p, dim=2, keepdim=True).clamp_min(1e-8))
            if tag and (st % 2000 == 0 or st == n_adam):
                print(f"    [{tag}:adam] st={st:5d}/{n_adam} ({time.time()-ts:5.1f}s) e2={1e3*float(e2.detach()):7.3f} mHa", flush=True)
            if float(e2.detach()) * 1e3 <= target_e2 and st >= 400:
                break
    if n_lbfgs > 0:
        ts = time.time(); done = 0
        while done < n_lbfgs:
            sn = min(300, n_lbfgs - done)
            with torch.no_grad():
                U_p.div_(torch.linalg.vector_norm(U_p, dim=2, keepdim=True).clamp_min(1e-8))
            opt_l = torch.optim.LBFGS([U_p, w_p], lr=1.0, max_iter=sn, history_size=40, line_search_fn="strong_wolfe")
            le = [0.0]
            def cl():
                opt_l.zero_grad()
                w_eff = torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_anc, w_p) if retire_mask is not None else w_p
                e2 = direct_e2_32(U_p, w_eff)
                loss = 1e3 * e2
                if kappa_D > 0.0:
                    wl1 = torch.sqrt(w_eff.square() + 1e-9).sum(dim=1)
                    wsum = w_eff.sum(dim=1)
                    loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
                loss.backward()
                if retire_mask is not None and w_p.grad is not None:
                    w_p.grad = torch.where(retire_mask.unsqueeze(-1), torch.zeros_like(w_p.grad), w_p.grad)
                le[0] = 1e3 * float(e2.detach())
                return loss
            opt_l.step(cl); done += sn
            if tag:
                print(f"    [{tag}:lbfgs] it={done:4d}/{n_lbfgs} ({time.time()-ts:5.1f}s) e2={le[0]:7.3f} mHa", flush=True)
            if le[0] <= target_e2:
                break
    with torch.no_grad():
        Uo = U_p.detach().to(torch.float64)
        Uo /= torch.linalg.vector_norm(Uo, dim=2, keepdim=True)
        wo = (torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_anc, w_p.detach()) if retire_mask is not None else w_p.detach()).to(torch.float64)
    return Uo, wo


def fp64_polish(U64, w64, max_iter=200, kappa_D=5e-6):
    U_p = (U64 / torch.linalg.vector_norm(U64, dim=2, keepdim=True)).detach().clone().requires_grad_(True)
    w_p = w64.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([U_p, w_p], lr=1.0, max_iter=max_iter, history_size=35, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")
    def cl():
        opt.zero_grad()
        Un = U_p / torch.linalg.vector_norm(U_p, dim=2, keepdim=True).clamp_min(1e-12)
        P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X = torch.einsum("rbm,rbc->rcm", P, w_p)
        R, _, C = w_p.shape; Xf = X.reshape(R * C, M)
        tot = Xf.new_zeros(())
        for s in range(0, M, 512):
            sl = slice(s, min(s + 512, M))
            tot = tot + (Xf[:, sl].T @ Xf - T_pair_64[sl]).square().sum()
        e2 = torch.sqrt(tot + 1e-18)
        loss = 1e3 * e2
        if kappa_D > 0.0:
            wl1 = torch.sqrt(w_p.square() + 1e-10).sum(dim=1); wsum = w_p.sum(dim=1)
            loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
        loss.backward()
        return loss
    opt.step(cl)
    Uo = U_p.detach() / torch.linalg.vector_norm(U_p.detach(), dim=2, keepdim=True)
    return Uo, w_p.detach()


def build_seed(R_tgt, C_tgt):
    rng = np.random.default_rng(42)
    if R_tgt == 9:
        # EXACT V91_cont seed! Keep top-C_tgt columns per block by ||X_{r,c}||_F!
        U_s = U_v91.copy()
        w_s = np.zeros((9, 127, C_tgt), dtype=np.float64)
        for r in range(9):
            cn = np.linalg.norm(w_v91[r], axis=0)
            ord_c = np.argsort(-cn)
            keep = min(46, C_tgt)
            w_s[r, :, :keep] = w_v91[r][:, ord_c[:keep]]
            if C_tgt > 46:
                w_s[r, :, 46:] = 1e-4 * rng.standard_normal((127, C_tgt - 46))
        return torch.tensor(U_s, device=DEVICE), torch.tensor(w_s, device=DEVICE)

    all_cols = [(r, c) for r in range(9) for c in range(46)]
    bins = [[] for _ in range(R_tgt)]
    base, rem = divmod(414, R_tgt)
    idx = 0
    for g in range(R_tgt):
        cnt = base + (1 if g < rem else 0)
        bins[g] = all_cols[idx : idx + cnt]; idx += cnt
    bin_atoms = [[(d, b) for d in sorted({r for r, _ in bins[g]}) for b in range(127)] for g in range(R_tgt)]
    B0 = max(len(a) for a in bin_atoms)
    U_s = np.zeros((R_tgt, B0, N), dtype=np.float64)
    w_s = np.zeros((R_tgt, B0, C_tgt), dtype=np.float64)
    for g in range(R_tgt):
        atoms = bin_atoms[g]; pos = {ab: i for i, ab in enumerate(atoms)}
        for i, (d, b) in enumerate(atoms): U_s[g, i] = U_v91[d, b]
        for i in range(len(atoms), B0):
            v = rng.standard_normal(N); U_s[g, i] = v / np.linalg.norm(v)
        for ci, (r, c) in enumerate(bins[g][:C_tgt]):
            for b in range(127): w_s[g, pos[(r, b)], ci] = w_v91[r, b, c]
        for ci in range(min(len(bins[g]), C_tgt), C_tgt):
            w_s[g, :len(atoms), ci] = 1e-4 * rng.standard_normal(len(atoms))
    return torch.tensor(U_s, device=DEVICE), torch.tensor(w_s, device=DEVICE)


@torch.no_grad()
def rank_atoms(U, w, n_drop):
    R, B, _ = w.shape
    ret = torch.zeros((R, B), dtype=torch.bool, device=DEVICE)
    Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True)
    for r in range(R):
        wn = torch.linalg.vector_norm(w[r], dim=1)
        G = (Un[r] @ Un[r].T).square(); G.fill_diagonal_(0.0)
        sc = wn * (1.0 - 0.5 * G.max(dim=1).values)
        ret[r, torch.argsort(sc)[:n_drop]] = True
    return ret


def solve_shape(R, B, C, fade_sched, n_adam=6000, n_lbfgs=2100):
    name = f"R{R}_B{B}_C{C}"
    print(f"\n================ WINNER RACE {name} (RC={R*C}, nvec={N+R*B}, sel={(N+R*B-1).bit_length()}) ================", flush=True)
    U_c, w_c = build_seed(R, C)
    for B_next in fade_sched:
        B_now = U_c.shape[1]
        if B_next >= B_now: continue
        ret = rank_atoms(U_c, w_c, B_now - B_next)
        for alpha, na, nl in ((0.5, 300, 150), (0.15, 300, 150), (0.0, 400, 200)):
            U_c, w_c = fp32_opt(U_c, w_c, n_adam=na, n_lbfgs=nl, lr=2e-3, kappa_D=5e-6, retire_mask=ret, retire_alpha=alpha)
        keep = ~ret
        U_n = torch.empty((R, B_next, N), dtype=torch.float64, device=DEVICE)
        w_n = torch.empty((R, B_next, C), dtype=torch.float64, device=DEVICE)
        for r in range(R):
            idx = torch.nonzero(keep[r], as_tuple=False).squeeze(1)
            U_n[r], w_n[r] = U_c[r, idx], w_c[r, idx]
        U_c, w_c = U_n, w_n
        U_c, w_c = fp32_opt(U_c, w_c, n_adam=600, n_lbfgs=400, lr=2e-3, kappa_D=5e-6, tag=f"{name}:B{B_next}", target_e2=10.0)

    U_c, w_c = fp32_opt(U_c, w_c, n_adam=n_adam, n_lbfgs=n_lbfgs, lr=1.5e-3, kappa_D=5e-6, tag=f"{name}:deep", target_e2=10.5)
    U_c, w_c = fp64_polish(U_c, w_c, max_iter=200, kappa_D=5e-6)
    W_c = fit_W_off_64(U_c, w_c, max_iter=200)
    w_c, W_c = jacobi_gauge_64(w_c, W_c, n_sweeps=12)
    W_c = fit_W_off_64(U_c, w_c, W_c, max_iter=150)
    m_fin = evaluate_exact_64(U_c, w_c, W_c)
    print(f"  *** [{name}] FINAL CONTINUOUS ({time.time()-t0:.1f}s): {m_fin} ***", flush=True)
    np.savez(
        OUT_DIR / f"{name}_CONT.npz",
        U=U_c.cpu().numpy(), W=w_c.cpu().numpy(),
        H2_I=(W_c + w_c.sum(dim=1)).cpu().numpy(),
        H1_I=H1_I_fixed, Hsym_lower=Hsym_lower_fixed,
    )
    return m_fin


SHAPES = [
    (9, 105, 46, [116, 105]),       # EXACT V91 R=9 -> B=105! sel=10 (-7.37% wired / -0.8% unwired!)
    (9, 105, 43, [116, 105]),       # sel=10, T_heur=5808 (-9.1% wired / -2.6% unwired!)
    (10, 94, 43, [127, 108, 94]),   # sel=10, T_heur=5715 (-9.86% wired / -3.3% unwired!)
    (10, 94, 46, [127, 108, 94]),   # sel=10, T_heur=5976 (-7.9% wired!)
    (9, 127, 41, []),               # sel=11, B=127, T_heur=6105 (-6.9% wired!)
    (8, 118, 52, [127, 118]),       # sel=10, Q=404, B=118 (-4.12% wired!)
    (7, 127, 56, [127]),            # sel=10, Q=404, B=127 (-6.0% wired!)
]

summary = {}
for R, B, C, sched in SHAPES:
    summary[f"R{R}_B{B}_C{C}"] = solve_shape(R, B, C, sched)
    (OUT_DIR / "sel10_winners_summary.json").write_text(json.dumps(summary, indent=2))

print("\n================ SEL10 WINNERS RACE COMPLETE ================", flush=True)
print(json.dumps(summary, indent=2), flush=True)
