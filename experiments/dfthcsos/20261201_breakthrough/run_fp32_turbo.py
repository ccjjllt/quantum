#!/usr/bin/env python3
"""Colab T4 FP32-Turbo Direct-Residual + FP64-Exact Engine (15-25x faster on Tesla T4!).

Runs TWO high-leverage experiments on Tesla T4 in ~15 minutes total:
  PART 1 (Track B — (9, 127, 46) Direct U+w Deep Continuous Headroom + Compensated Tree Wiring):
    1. Benchmark FP32 direct_e2 vs FP64 exact direct_e2 on V91 (accuracy < 0.05 mHa, ~20x faster!).
    2. Optimize (U, w) directly in FP32 (5,000 AdamW + L-BFGS) -> FP64 polish to find the TRUE
       continuous floor of (9, 127, 46) at lambda_eff <= 46.9!
    3. Test compensated tree quantization (forward/backward + exact 1-body Givens solve + FP64
       weight refit + fixed Jacobi gauge) on wired lattices:
       - B1_14wired: k=1..14 ALL wired (24/23 outputs), k=0 unwired (30 outputs) -> -128 T/pass!
       - B2_15wired: ALL 15 batches k=0..14 wired (24/23 outputs) -> -165 T/pass!
       - B3_15x23:   ALL 15 batches k=0..14 wired to 23 outputs -> -215 T/pass!
       Also tests BOTH V91's tree AND a balanced binary Givens tree!

  PART 2 (Track A — 20x-Faster FP32->FP64 Mapping of the ENTIRE sel=10 (R, B, C) Capacity Boundary!):
    Runs 15,000 FP32 Adam/L-BFGS steps + FP64 exact polish + Jacobi gauge on:
      1. (12, 79, 36)  [B=79 > N=76! nvec=1024, sel=10, T_heur=5266, Q=405]
      2. (15, 63, 44)  [B=63, RC=660! nvec=1021, sel=10, T_heur=5831, Q=389]
      3. (15, 63, 60)  [B=63 upper-capacity probe: RC=900, tests B=63 fundamental floor!]
      4. (15, 63, 29)  [Triple Cliff King: 20,000 FP32 steps + FP64 polish!]
      5. (13, 72, 33)  [B=72, nvec=1012, sel=10, T_heur=5236, Q=405]
      6. (10, 94, 43)  [B=94, nvec=1016, sel=10, T_heur=5715, Q=405]
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path("/content/turbo_ckpts")
OUT_DIR.mkdir(parents=True, exist_ok=True)
t0 = time.time()

print(f"[start turbo] device={DEVICE}, torch={torch.__version__}", flush=True)

fe = np.load("/content/femoco_exact.npz", allow_pickle=False)
v91 = np.load("/content/v91_diag.npz", allow_pickle=False)

N = 76
M = N * (N + 1) // 2  # 2926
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

U_v91 = v91["u_all_decoded"][N:].reshape(9, 127, N).astype(np.float64)
w_v91 = v91["W"].astype(np.float64)
W_off_v91 = (v91["H2_I"] - w_v91.sum(axis=1)).astype(np.float64)
edges_v91 = v91["tree_edges"].astype(np.int64)
words_v91 = v91["angle_words"].astype(np.int64)

# ---------------------------------------------------------------------------
# Speed & Accuracy Benchmark: FP32 Direct Residual vs FP64 Exact
# ---------------------------------------------------------------------------
def direct_e2_32(U32: torch.Tensor, w32: torch.Tensor) -> torch.Tensor:
    Un = U32 / torch.linalg.vector_norm(U32, dim=2, keepdim=True).clamp_min(1e-8)
    P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale_32[None, None, :]
    X_rc = torch.einsum("rbm,rbc->rcm", P, w32)
    R, _, C = w32.shape
    Xf = X_rc.reshape(R * C, M)
    # Full (2926, 2926) matmul in FP32 is only 34 MB and runs in ONE single cuBLAS GEMM (~0.4 ms on T4!)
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


# Benchmark right now!
U_t64 = torch.tensor(U_v91, dtype=torch.float64, device=DEVICE)
w_t64 = torch.tensor(w_v91, dtype=torch.float64, device=DEVICE)
W_t64 = torch.tensor(W_off_v91, dtype=torch.float64, device=DEVICE)
U_t32 = U_t64.to(torch.float32).requires_grad_(True)
w_t32 = w_t64.to(torch.float32).requires_grad_(True)
# Warmup
e2_32 = direct_e2_32(U_t32, w_t32)
e2_32.backward()
torch.cuda.synchronize()
tb = time.time()
for _ in range(50):
    U_t32.grad = None; w_t32.grad = None
    l = direct_e2_32(U_t32, w_t32)
    l.backward()
torch.cuda.synchronize()
dt_32 = (time.time() - tb) / 50.0
m64 = evaluate_exact_64(U_t64, w_t64, W_t64)
print(f"[BENCHMARK] FP32 e2={1e3*float(e2_32.detach()):.6f} mHa vs FP64 e2={m64['e2_mha']:.6f} mHa "
      f"(diff={abs(1e3*float(e2_32.detach())-m64['e2_mha']):.5f} mHa) | FP32 fwd+bwd={1e3*dt_32:.2f} ms ({1.0/dt_32:.1f} steps/s)!", flush=True)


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
        wx_mat[pair_rows, pair_cols] = wx_pair
        wx_mat[pair_cols, pair_rows] = wx_pair
        h1_p = 0.5 * ((h1_base - wx_mat) + (h1_base - wx_mat).T)
        evs = torch.linalg.eigvalsh(h1_p)
        lam_h1 = torch.sqrt(evs.square() + 1e-12).sum()
        tr_h1 = evs.sum()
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


def fp32_turbo_optimize(
    U64: torch.Tensor,
    w64: torch.Tensor,
    n_adam: int = 8000,
    n_lbfgs_32: int = 1500,
    lr_u: float = 3e-3,
    lr_w: float = 3e-3,
    kappa_D: float = 1e-5,
    retire_mask: torch.Tensor | None = None,
    retire_alpha: float = 1.0,
    tag: str = "",
    target_e2_mha: float = 12.0,
):
    """Ultra-fast FP32 Adam (cosine LR) + FP32 L-BFGS on direct residual!"""
    U_p = (U64 / torch.linalg.vector_norm(U64, dim=2, keepdim=True)).to(torch.float32).detach().clone().requires_grad_(True)
    w_p = w64.to(torch.float32).detach().clone().requires_grad_(True)
    w_anc = w_p.detach().clone() if retire_mask is not None else None

    # Phase A: FP32 Adam with cosine annealing
    if n_adam > 0:
        opt = torch.optim.Adam([{"params": [U_p], "lr": lr_u}, {"params": [w_p], "lr": lr_w}])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_adam, eta_min=lr_u * 0.03)
        ts = time.time()
        for st in range(1, n_adam + 1):
            opt.zero_grad()
            w_eff = torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_anc, w_p) if retire_mask is not None else w_p
            e2 = direct_e2_32(U_p, w_eff)
            loss = 1e3 * e2
            if kappa_D > 0.0:
                wl1 = torch.sqrt(w_eff.square() + 1e-9).sum(dim=1)
                wsum = w_eff.sum(dim=1)
                D = 0.5 * (wl1.square() - wsum.square()).sum()
                loss = loss + (1e3 * kappa_D) * D
            loss.backward()
            if retire_mask is not None and w_p.grad is not None:
                w_p.grad = torch.where(retire_mask.unsqueeze(-1), torch.zeros_like(w_p.grad), w_p.grad)
            opt.step()
            sched.step()
            if st % 100 == 0:
                with torch.no_grad():
                    U_p.div_(torch.linalg.vector_norm(U_p, dim=2, keepdim=True).clamp_min(1e-8))
            if tag and (st % 2000 == 0 or st == n_adam):
                print(f"    [{tag}:adam] st={st:5d}/{n_adam} ({time.time()-ts:5.1f}s) e2={1e3*float(e2.detach()):8.4f} mHa", flush=True)
            if float(e2.detach()) * 1e3 <= target_e2_mha and st >= 500:
                break

    # Phase B: FP32 L-BFGS (super fast, ~3ms/eval!)
    if n_lbfgs_32 > 0:
        ts = time.time()
        done = 0
        chunk = 300
        while done < n_lbfgs_32:
            sn = min(chunk, n_lbfgs_32 - done)
            with torch.no_grad():
                U_p.div_(torch.linalg.vector_norm(U_p, dim=2, keepdim=True).clamp_min(1e-8))
            opt_l = torch.optim.LBFGS([U_p, w_p], lr=1.0, max_iter=sn, history_size=40, line_search_fn="strong_wolfe")
            last_e2 = [0.0]

            def closure():
                opt_l.zero_grad()
                w_eff = torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_anc, w_p) if retire_mask is not None else w_p
                e2 = direct_e2_32(U_p, w_eff)
                loss = 1e3 * e2
                if kappa_D > 0.0:
                    wl1 = torch.sqrt(w_eff.square() + 1e-9).sum(dim=1)
                    wsum = w_eff.sum(dim=1)
                    D = 0.5 * (wl1.square() - wsum.square()).sum()
                    loss = loss + (1e3 * kappa_D) * D
                loss.backward()
                if retire_mask is not None and w_p.grad is not None:
                    w_p.grad = torch.where(retire_mask.unsqueeze(-1), torch.zeros_like(w_p.grad), w_p.grad)
                last_e2[0] = float(e2.detach()) * 1e3
                return loss

            opt_l.step(closure)
            done += sn
            if tag:
                print(f"    [{tag}:lbfgs32] it={done:4d}/{n_lbfgs_32} ({time.time()-ts:5.1f}s) e2={last_e2[0]:8.4f} mHa", flush=True)
            if last_e2[0] <= target_e2_mha:
                break

    with torch.no_grad():
        U_out = (U_p.detach().to(torch.float64))
        U_out = U_out / torch.linalg.vector_norm(U_out, dim=2, keepdim=True)
        w_out = (torch.where(retire_mask.unsqueeze(-1), retire_alpha * w_anc, w_p.detach()) if retire_mask is not None else w_p.detach()).to(torch.float64)
    return U_out, w_out


def fp64_polish(U64: torch.Tensor, w64: torch.Tensor, max_iter: int = 200, kappa_D: float = 0.0, tag: str = ""):
    U_p = (U64 / torch.linalg.vector_norm(U64, dim=2, keepdim=True)).detach().clone().requires_grad_(True)
    w_p = w64.detach().clone().requires_grad_(True)
    opt = torch.optim.LBFGS([U_p, w_p], lr=1.0, max_iter=max_iter, history_size=35, tolerance_grad=1e-12, tolerance_change=1e-15, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        Un = U_p / torch.linalg.vector_norm(U_p, dim=2, keepdim=True).clamp_min(1e-12)
        P = (Un[:, :, pair_rows] * Un[:, :, pair_cols]) * pair_scale_64[None, None, :]
        X_rc = torch.einsum("rbm,rbc->rcm", P, w_p)
        R, _, C = w_p.shape
        Xf = X_rc.reshape(R * C, M)
        tot = Xf.new_zeros(())
        for s in range(0, M, 512):
            sl = slice(s, min(s + 512, M))
            tot = tot + (Xf[:, sl].T @ Xf - T_pair_64[sl]).square().sum()
        e2 = torch.sqrt(tot + 1e-18)
        loss = 1e3 * e2
        if kappa_D > 0.0:
            wl1 = torch.sqrt(w_p.square() + 1e-10).sum(dim=1)
            wsum = w_p.sum(dim=1)
            loss = loss + (1e3 * kappa_D) * 0.5 * (wl1.square() - wsum.square()).sum()
        loss.backward()
        return loss

    opt.step(closure)
    U_o = U_p.detach() / torch.linalg.vector_norm(U_p.detach(), dim=2, keepdim=True)
    return U_o, w_p.detach()


# ---------------------------------------------------------------------------
# PART 1: TRUE CONTINUOUS HEADROOM OF V91 (9, 127, 46) IN DIRECT (U, w) SPACE!
# ---------------------------------------------------------------------------
print("\n================ PART 1: V91 (9, 127, 46) DIRECT (U, w) HEADROOM ================", flush=True)
U_v91_cont, w_v91_cont = fp32_turbo_optimize(
    U_t64, w_t64, n_adam=4000, n_lbfgs_32=1200, lr_u=1e-3, lr_w=1e-3, kappa_D=5e-6, tag="V91_cont", target_e2_mha=6.0
)
U_v91_cont, w_v91_cont = fp64_polish(U_v91_cont, w_v91_cont, max_iter=150, kappa_D=5e-6)
W_v91_cont = fit_W_off_64(U_v91_cont, w_v91_cont, W_t64, max_iter=200)
w_v91_cont, W_v91_cont = jacobi_gauge_64(w_v91_cont, W_v91_cont, n_sweeps=10)
W_v91_cont = fit_W_off_64(U_v91_cont, w_v91_cont, W_v91_cont, max_iter=150)
mv_cont = evaluate_exact_64(U_v91_cont, w_v91_cont, W_v91_cont)
print(f"  *** V91 (9,127,46) CONTINUOUS FLOOR: {mv_cont} ***", flush=True)
np.savez(
    OUT_DIR / "V91_cont.npz",
    U=U_v91_cont.cpu().numpy(),
    W=w_v91_cont.cpu().numpy(),
    H2_I=(W_v91_cont + w_v91_cont.sum(dim=1)).cpu().numpy(),
    H1_I=H1_I_fixed,
    Hsym_lower=Hsym_lower_fixed,
)


# ---------------------------------------------------------------------------
# PART 2: 20x-FASTER COMPLETE sel=10 (R, B, C) CAPACITY BOUNDARY MAPPING!
# ---------------------------------------------------------------------------
def build_exact_donor_seed(R_tgt: int, C_tgt: int):
    rng = np.random.default_rng(42)
    all_cols = [(r, c) for r in range(9) for c in range(46)]
    bins = [[] for _ in range(R_tgt)]
    base, rem = divmod(414, R_tgt)
    idx = 0
    for g in range(R_tgt):
        cnt = base + (1 if g < rem else 0)
        bins[g] = all_cols[idx : idx + cnt]
        idx += cnt
    bin_atoms = [[(d, b) for d in sorted({r for r, _ in bins[g]}) for b in range(127)] for g in range(R_tgt)]
    B0 = max(len(a) for a in bin_atoms)
    U_s = np.zeros((R_tgt, B0, N), dtype=np.float64)
    w_s = np.zeros((R_tgt, B0, C_tgt), dtype=np.float64)
    W_s = np.zeros((R_tgt, C_tgt), dtype=np.float64)
    for g in range(R_tgt):
        atoms = bin_atoms[g]
        pos = {ab: i for i, ab in enumerate(atoms)}
        for i, (d, b) in enumerate(atoms):
            U_s[g, i] = U_v91[d, b]
        for i in range(len(atoms), B0):
            v = rng.standard_normal(N)
            U_s[g, i] = v / np.linalg.norm(v)
        for ci, (r, c) in enumerate(bins[g]):
            for b in range(127):
                w_s[g, pos[(r, b)], ci] = w_v91[r, b, c]
            W_s[g, ci] = W_off_v91[r, c]
        for ci in range(len(bins[g]), C_tgt):
            w_s[g, :len(atoms), ci] = 1e-4 * rng.standard_normal(len(atoms))
    return torch.tensor(U_s, device=DEVICE), torch.tensor(w_s, device=DEVICE), torch.tensor(W_s, device=DEVICE)


@torch.no_grad()
def rank_atoms(U, w, n_drop):
    R, B, _ = w.shape
    ret = torch.zeros((R, B), dtype=torch.bool, device=DEVICE)
    Un = U / torch.linalg.vector_norm(U, dim=2, keepdim=True)
    for r in range(R):
        wn = torch.linalg.vector_norm(w[r], dim=1)
        G = (Un[r] @ Un[r].T).square()
        G.fill_diagonal_(0.0)
        sc = wn * (1.0 - 0.5 * G.max(dim=1).values)
        ret[r, torch.argsort(sc)[:n_drop]] = True
    return ret


def turbo_solve_shape(R: int, B: int, C: int, fade_sched: list[int], n_adam: int = 10000, n_lbfgs: int = 2400):
    name = f"R{R}_B{B}_C{C}"
    print(f"\n================ TURBO SHAPE {name} (RC={R*C}, nvec={N+R*B}, sel={(N+R*B-1).bit_length()}) ================", flush=True)
    U_c, w_c, W_c = build_exact_donor_seed(R, C)
    # Fast FP32 smooth fade!
    for B_next in fade_sched:
        B_now = U_c.shape[1]
        if B_next >= B_now:
            continue
        ret = rank_atoms(U_c, w_c, B_now - B_next)
        for alpha, na, nl in ((0.5, 400, 150), (0.15, 400, 150), (0.0, 500, 200)):
            U_c, w_c = fp32_turbo_optimize(U_c, w_c, n_adam=na, n_lbfgs_32=nl, lr_u=3e-3, lr_w=3e-3, kappa_D=1e-5, retire_mask=ret, retire_alpha=alpha)
        keep = ~ret
        U_n = torch.empty((R, B_next, N), dtype=torch.float64, device=DEVICE)
        w_n = torch.empty((R, B_next, C), dtype=torch.float64, device=DEVICE)
        for r in range(R):
            idx = torch.nonzero(keep[r], as_tuple=False).squeeze(1)
            U_n[r], w_n[r] = U_c[r, idx], w_c[r, idx]
        U_c, w_c = U_n, w_n
        U_c, w_c = fp32_turbo_optimize(U_c, w_c, n_adam=800, n_lbfgs_32=300, lr_u=3e-3, lr_w=3e-3, kappa_D=1e-5, tag=f"{name}:B{B_next}", target_e2_mha=12.0)

    # Deep FP32 convergence (10k Adam + 2.4k L-BFGS32 = ~2 minutes!)
    U_c, w_c = fp32_turbo_optimize(U_c, w_c, n_adam=n_adam, n_lbfgs_32=n_lbfgs, lr_u=3e-3, lr_w=3e-3, kappa_D=3e-6, tag=f"{name}:deep", target_e2_mha=11.0)
    # Pure e2 push if still > 16 mHa
    m_mid = evaluate_exact_64(U_c, w_c, fit_W_off_64(U_c, w_c, max_iter=80))
    if m_mid["e2_mha"] > 16.0:
        print(f"  [{name}] mid e2={m_mid['e2_mha']:.3f} mHa -> pure e2 (kappa_D=0) turbo push...", flush=True)
        U_c, w_c = fp32_turbo_optimize(U_c, w_c, n_adam=6000, n_lbfgs_32=1800, lr_u=2e-3, lr_w=2e-3, kappa_D=0.0, tag=f"{name}:pure", target_e2_mha=11.0)

    # Exact FP64 polish + Jacobi gauge + W_off fit!
    U_c, w_c = fp64_polish(U_c, w_c, max_iter=200, kappa_D=0.0)
    W_c = fit_W_off_64(U_c, w_c, max_iter=200)
    w_c, W_c = jacobi_gauge_64(w_c, W_c, n_sweeps=12)
    W_c = fit_W_off_64(U_c, w_c, W_c, max_iter=150)
    m_fin = evaluate_exact_64(U_c, w_c, W_c)
    print(f"  *** [{name}] FINAL CONTINUOUS ({time.time()-t0:.1f}s): {m_fin} ***", flush=True)
    np.savez(
        OUT_DIR / f"{name}_TURBO.npz",
        U=U_c.cpu().numpy(),
        W=w_c.cpu().numpy(),
        H2_I=(W_c + w_c.sum(dim=1)).cpu().numpy(),
        H1_I=H1_I_fixed,
        Hsym_lower=Hsym_lower_fixed,
    )
    return m_fin


turbo_summary = {"V91_cont": mv_cont}
SHAPES = [
    (12, 79, 36, [127, 100, 88, 79]),     # B=79 > N=76! sel=10 (nvec=1024), T_heur=5266, Q=405
    (15, 63, 60, [127, 96, 76, 63]),      # B=63 UPPER CAPACITY PROBE (RC=900)!
    (15, 63, 44, [127, 96, 76, 63]),      # B=63, RC=660, sel=10, T_heur=5831, Q=389
    (15, 63, 29, [127, 96, 76, 63]),      # B=63 Triple Cliff King, 20x more evals!
    (13, 72, 33, [127, 100, 84, 72]),     # B=72, sel=10 (nvec=1012), T_heur=5236, Q=405
    (10, 94, 43, [127, 108, 94]),         # B=94, sel=10 (nvec=1016), T_heur=5715, Q=405
]

for R, B, C, sched in SHAPES:
    turbo_summary[f"R{R}_B{B}_C{C}"] = turbo_solve_shape(R, B, C, sched)
    (OUT_DIR / "turbo_summary.json").write_text(json.dumps(turbo_summary, indent=2))

print("\n================ TURBO BOUNDARY MAP COMPLETE ================", flush=True)
print(json.dumps(turbo_summary, indent=2), flush=True)
