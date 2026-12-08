#!/usr/bin/env python3
"""Kaggle CPU diagnostic kernel for dfthcsos breakthrough campaign.

1. Audits b05204047elias/vqcc-33-40-sota-deferred-phase-repair dfthcsos submission:
   - Official verify() score & metrics
   - Per-loader simulated Toffolis, qubits, ops, bit coding census (bit5^bit6, bit6, etc.)
   - Exact dead-word mask & Givens tree edge depth/structure per batch k=0..14
   - Which specific words/addresses in k0, k1, k5, k7, k11 violate affine bit codes
2. Computes exact FeMoCo shifted TEI in the orthonormalized 2926-pair basis:
   - Full eigendecomposition of 2926x2926 T_pair
   - Truncation error curve (in mHa) for K = 100..1000 positive eigenpairs
   - V91 X^(rho,c) subspace & per-rho rank/truncation analysis (B -> 63/79/95/105)
   - Exports compact femoco_exact.npz and v91_diag.npz for fast Colab T4 loading.
"""
import glob
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

t0 = time.time()
OUT = Path("/kaggle/working")


def find_path(patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat, recursive=True))
        if hits:
            return Path(hits[0])
    raise FileNotFoundError(f"Not found: {patterns}")


# 1. Locate competition verifier, kickmix, and Elias submission.zip
verif_file = find_path(["/kaggle/input/**/verifiers/dfthcsos/verify.py"])
VERIF_DIR = verif_file.parent.parent
COMP_DIR = VERIF_DIR.parent
sys.path.insert(0, str(VERIF_DIR))

# Locate kickmix .so
km_hits = sorted(glob.glob(str(COMP_DIR) + "/**/kickmix*.so", recursive=True))
if km_hits:
    sys.path.insert(0, str(Path(km_hits[0]).parent))
import kickmix as km
from dfthcsos.verify import verify, load_inputs, load_tree_edges, evaluate_words
from dfthcsos.scoreinfra.circuits import (
    load_circuits,
    recover_words_from_circuits,
    register_layout,
    circuit_costs,
    initial_seed,
    submission_sha256,
)
from dfthcsos.scoreinfra.dfthc_math import reconstruct_x, reconstruct_u_vectors

sub_zip = find_path([
    "/kaggle/input/vqcc-33-40-sota-deferred-phase-repair/submission.zip",
    "/kaggle/input/**/vqcc-33-40*/submission.zip",
    "/kaggle/input/**/submission.zip",
])
print(f"Found VERIF_DIR={VERIF_DIR}")
print(f"Found kickmix={km.__file__}")
print(f"Found sub_zip={sub_zip}")

# Extract dfthcsos/ from submission.zip
sub_dir = Path("/tmp/elias_dfthcsos")
sub_dir.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(sub_zip) as zf:
    for name in zf.namelist():
        if name.startswith("dfthcsos/") and not name.endswith("/"):
            rel = name[len("dfthcsos/"):]
            (sub_dir / rel).write_bytes(zf.read(name))

print(f"[{time.time()-t0:.1f}s] Extracted {len(list(sub_dir.iterdir()))} files to {sub_dir}")

# 2. Run official verify()
summary = verify(sub_dir)
print(f"[{time.time()-t0:.1f}s] Official verify PASS: score={summary['score']:.2f}, "
      f"lambda_eff={summary['lambda_eff']:.9f}, T={summary['toffoli_count']}, Q={summary['num_qubits']}")
print("Metrics:", json.dumps(summary["metrics"], indent=2))
print("Resources:", json.dumps(summary["resources"], indent=2))

# 3. Per-loader exact simulated Toffoli cost & word recovery
inputs = load_inputs(sub_dir / "submission.npz")
edges = load_tree_edges(None, sub_dir)
circuits = load_circuits(sub_dir)
digest = submission_sha256(circuits, sub_dir / "submission.npz", edges)
seed = initial_seed(digest, "")
words, layout, total_tof = recover_words_from_circuits(
    circuits, num_vectors=inputs.num_vectors, num_angles=75, shots_per_address=64, seed=seed
)
static_costs = circuit_costs(circuits)

# Simulate each circuit individually (forward & reverse) to measure exact per-loader Toffolis
sim_seed = int.from_bytes(
    np.random.SeedSequence(seed, pool_size=8).generate_state(4, dtype=np.uint64), "little"
)
nvec = inputs.num_vectors
repeats = 64
addresses = np.tile(np.arange(nvec, dtype=np.int64), repeats)
address_bits = ((addresses[None, :] >> np.arange(len(layout.selection))[:, None]) & 1).astype(bool)
place_values = np.int64(1) << np.arange(layout.brot, dtype=np.int64)

per_loader = []
batches = []
sim = km.Simulator(batch_size=nvec * repeats, debug_print=False, seed=sim_seed, counting_operations=True)
sim.use_same_registers_as(circuits[0])
sim.write_across_shots(layout.selection, address_bits)


def set_words(batch):
    sim.clear_for_shot()
    sim.write_across_shots(layout.selection, address_bits)
    if batch is not None:
        tiled = np.tile(batch, (repeats, 1))
        for j, wreg in enumerate(layout.words):
            bits = ((tiled[:, j][None, :] >> np.arange(layout.brot, dtype=np.int64)[:, None]) & 1).astype(bool)
            sim.write_across_shots(wreg, bits)


fwd_tofs = []
prev_cnt = 0
for k, c in enumerate(circuits):
    sim.do(c)
    cnt = sim.operation_statistics().num_toffoli_like
    fwd_tofs.append((cnt - prev_cnt) / (nvec * repeats))
    prev_cnt = cnt
    table = np.stack(
        [place_values @ sim.read_across_shots(w).astype(np.int64) for w in layout.words], axis=1
    ).reshape(repeats, nvec, layout.batch_size)
    batch = table[0]
    batches.append(batch)
    set_words(batch)

rev_tofs = [0.0] * len(circuits)
for k in reversed(range(len(circuits))):
    sim.do(circuits[k])
    cnt = sim.operation_statistics().num_toffoli_like
    rev_tofs[k] = (cnt - prev_cnt) / (nvec * repeats)
    prev_cnt = cnt
    if k > 0:
        set_words(batches[k - 1])

# Compute dead-word mask: a word (a, j) is dead if changing it does NOT change the decoded unit vector u[a]
# On Givens tree: edge j = (p, c) rotates (v[p], v[c]). If v[p] == 0 before step j (and v[c] == 0 initially),
# wait: even simpler, check when parent_val == 0 at step j! Let's compute exact sensitivity per (a, j).
def compute_dead_mask(angle_words, tree_edges, brot=7):
    angles = angle_words / float(1 << (brot - 1))
    n_vec, n_ang = angles.shape
    v = np.zeros((n_vec, n_ang + 1), dtype=np.float64)
    v[:, 0] = 1.0
    dead = np.zeros((n_vec, n_ang), dtype=bool)
    for j, (p, c) in enumerate(tree_edges):
        pv = v[:, p].copy()
        cv = v[:, c].copy()
        dead[:, j] = (np.abs(pv) < 1e-14) & (np.abs(cv) < 1e-14)
        th = np.pi * angles[:, j]
        cs, sn = np.cos(th), np.sin(th)
        v[:, p] = cs * pv - sn * cv
        v[:, c] = sn * pv + cs * cv
    return dead

dead_mask = compute_dead_mask(words, edges, layout.brot)
print(f"[{time.time()-t0:.1f}s] Dead words total: {int(dead_mask.sum())} / {dead_mask.size}")

# Analyze bit coding for every word column j = 0..74 and every batch k = 0..14
def gf2_rank_bits(mat_bits):
    """mat_bits: (n_rows, n_cols) uint8 in {0,1} -> GF(2) rank of columns (plus constant 1 col)."""
    # Use python ints for exactness
    n_rows, n_cols = mat_bits.shape
    piv = {}
    for c in range(n_cols):
        v = 0
        col = mat_bits[:, c]
        for r in np.flatnonzero(col):
            v |= 1 << int(r)
        while v:
            h = v.bit_length() - 1
            if h not in piv:
                piv[h] = v
                break
            v ^= piv[h]
    return len(piv)

word_stats = []
for j in range(75):
    col = words[:, j]
    alive = ~dead_mask[:, j]
    bits = ((col[:, None] >> np.arange(7)[None, :]) & 1).astype(np.uint8)
    b5 = bits[:, 5]
    b6 = bits[:, 6]
    b5x6 = b5 ^ b6
    # Check ALL 127 nontrivial linear functionals of the 7 bits on alive rows
    best_lin_viol = nvec
    best_lin_mask = 0
    best_lin_val = 0
    alive_bits = bits[alive]
    for mask in range(1, 128):
        sel_cols = [b for b in range(7) if (mask >> b) & 1]
        par = np.bitwise_xor.reduce(alive_bits[:, sel_cols], axis=1)
        c1 = int(par.sum())
        c0 = len(par) - c1
        viol = min(c0, c1)
        if viol < best_lin_viol:
            best_lin_viol = viol
            best_lin_mask = mask
            best_lin_val = 0 if c1 <= c0 else 1
    word_stats.append({
        "j": j,
        "k": j // 5,
        "slot": j % 5,
        "edge": [int(edges[j, 0]), int(edges[j, 1])],
        "min": int(col.min()),
        "max": int(col.max()),
        "n_unique": int(len(np.unique(col))),
        "n_dead": int((~alive).sum()),
        "b5x6_zeros": int((b5x6 == 0).sum()),
        "b5x6_ones": int((b5x6 == 1).sum()),
        "b5x6_alive_min": int(min((b5x6[alive] == 0).sum(), (b5x6[alive] == 1).sum())),
        "b6_alive_min": int(min((b6[alive] == 0).sum(), (b6[alive] == 1).sum())),
        "best_lin_mask": int(best_lin_mask),
        "best_lin_val": int(best_lin_val),
        "best_lin_viol": int(best_lin_viol),
    })

# Tree depth per node
depth = np.zeros(76, dtype=int)
children_count = np.zeros(76, dtype=int)
for p, c in edges:
    depth[c] = depth[p] + 1
    children_count[p] += 1

for k in range(15):
    wcols = words[:, 5 * k : 5 * k + 5]
    # 35 output bits
    bmat = np.concatenate(
        [((wcols[:, s : s + 1] >> np.arange(7)[None, :]) & 1).astype(np.uint8) for s in range(5)],
        axis=1,
    )
    # Include constant 1 column to detect affine relations among the 35 output bits
    ones = np.ones((nvec, 1), dtype=np.uint8)
    aff_rank = gf2_rank_bits(np.concatenate([ones, bmat], axis=1)) - 1
    # Check transition delta (XOR with previous batch)
    if k == 0:
        dmat = bmat
    else:
        pcols = words[:, 5 * (k - 1) : 5 * k]
        pmat = np.concatenate(
            [((pcols[:, s : s + 1] >> np.arange(7)[None, :]) & 1).astype(np.uint8) for s in range(5)],
            axis=1,
        )
        dmat = bmat ^ pmat
    delta_aff_rank = gf2_rank_bits(np.concatenate([ones, dmat], axis=1)) - 1
    ws = word_stats[5 * k : 5 * k + 5]
    rec = {
        "k": k,
        "num_qubits": static_costs[k]["num_qubits"],
        "max_magic": static_costs[k]["max_magic"],
        "fwd_tof": float(fwd_tofs[k]),
        "rev_tof": float(rev_tofs[k]),
        "mean_tof_per_pass": float(0.5 * (fwd_tofs[k] + rev_tofs[k])),
        "num_ops": static_costs[k]["num_instructions"],
        "aff_rank_35": int(aff_rank),
        "delta_aff_rank_35": int(delta_aff_rank),
        "b5x6_viols": [w["b5x6_alive_min"] for w in ws],
        "best_lin_viols": [w["best_lin_viol"] for w in ws],
        "best_lin_masks": [w["best_lin_mask"] for w in ws],
        "n_dead_per_word": [w["n_dead"] for w in ws],
        "edge_depths": [int(depth[edges[5 * k + s, 1]]) for s in range(5)],
    }
    per_loader.append(rec)
    print(
        f"k={k:2d} | Q={rec['num_qubits']:3d} T_fwd={rec['fwd_tof']:6.2f} T_rev={rec['rev_tof']:6.2f} "
        f"max={rec['max_magic']:3d} ops={rec['num_ops']:5d} | rank35={aff_rank:2d} drank={delta_aff_rank:2d} | "
        f"b5^b6_viol={rec['b5x6_viols']} lin_viol={rec['best_lin_viols']} depths={rec['edge_depths']}"
    )

print(f"Sum fwd_tof={sum(fwd_tofs):.3f}, sum rev_tof={sum(rev_tofs):.3f}, total={sum(fwd_tofs)+sum(rev_tofs):.3f} (official={total_tof:.3f})")

# Check if flipping signs of u_b^(rho) or 1-body vectors explains violations in k0, k1, k5, k7, k11!
# Specifically, for each word j, check how many violations occur in rows 0..75 (1-body) vs rows 76..1218 (2-body)
print("\nViolation split (rows 0..75 1-body vs rows 76..1218 2-body) for non-coded words:")
for w in word_stats:
    if w["best_lin_viol"] > 0 or w["b5x6_alive_min"] > 0:
        j = w["j"]
        col = words[:, j]
        b5x6 = ((col >> 5) ^ (col >> 6)) & 1
        alive = ~dead_mask[:, j]
        maj = 1 if (b5x6[alive].sum() > (alive.sum() // 2)) else 0
        v_1b = int(((b5x6[:76] != maj) & alive[:76]).sum())
        v_2b = int(((b5x6[76:] != maj) & alive[76:]).sum())
        print(f"  k={w['k']:2d} slot={w['slot']} j={j:2d} edge={w['edge']} depth={depth[w['edge'][1]]}: "
              f"b5^b6 maj={maj} viol=(1b:{v_1b}, 2b:{v_2b}) best_lin=(mask={w['best_lin_mask']:07b}, viol={w['best_lin_viol']}) "
              f"range=[{w['min']},{w['max']}]")

# 4. Exact FeMoCo shifted TEI in orthonormalized 2926-pair basis
print(f"\n[{time.time()-t0:.1f}s] Building exact 2926x2926 shifted TEI T_pair...")
N = 76
rows, cols = np.tril_indices(N)
M = len(rows)  # 2926
scale = np.where(rows == cols, 1.0, np.sqrt(2.0))

tei = inputs.ref["tei"]  # (76, 76, 76, 76) float64
S = inputs.S             # (76, 76) float64

# Pack TEI into (2926, 2926)
T_pair = tei[rows[:, None], cols[:, None], rows[None, :], cols[None, :]].astype(np.float64)
# Add 0.5 * (S (x) I + I (x) S)
s_vec = S[rows, cols]
i_vec = (rows == cols).astype(np.float64)
T_pair += 0.5 * (np.outer(s_vec, i_vec) + np.outer(i_vec, s_vec))
# Apply orthonormalization weights
T_pair *= scale[:, None]
T_pair *= scale[None, :]
T_pair = 0.5 * (T_pair + T_pair.T)  # exact symmetry

# Verify exact identity against V91 X^(rho, c)
u_all = reconstruct_u_vectors(words / float(1 << (layout.brot - 1)), edges)
u_1b = u_all[:N]
u_2b = u_all[N:].reshape(9, 127, N)
X_v91 = reconstruct_x(u_2b, inputs.w)
X_v91 = np.tril(X_v91) + np.swapaxes(np.tril(X_v91, k=-1), -1, -2)
X_v91_pair = X_v91[:, :, rows, cols] * scale[None, None, :]  # (9, 46, 2926)
X_flat = X_v91_pair.reshape(-1, M)  # (414, 2926)

# Check Frobenius norm error in pair basis vs official error_2!
t_norm2 = float(np.sum(T_pair * T_pair))
xt = X_flat @ T_pair
xx = X_flat @ X_flat.T
e2_pair_sq = t_norm2 - 2.0 * float(np.sum(xt * X_flat)) + float(np.sum(xx * xx))
e2_pair = float(np.sqrt(max(0.0, e2_pair_sq)))
e2_official = float(summary["metrics"]["error_2"])
print(f"Exact pair-basis check: e2_pair={e2_pair:.12f}, e2_official={e2_official:.12f}, diff={abs(e2_pair-e2_official):.3e}")
assert abs(e2_pair - e2_official) < 1e-10, "Pair basis mismatch!"

# Eigendecomposition of T_pair
print(f"[{time.time()-t0:.1f}s] Computing eigh(T_pair) 2926x2926...")
eigvals, eigvecs = np.linalg.eigh(T_pair)  # ascending order
# Reverse to descending
eigvals = eigvals[::-1].copy()
eigvecs = eigvecs[:, ::-1].copy()  # columns are eigenvectors

neg_mask = eigvals < 0
pos_mask = eigvals > 0
neg_norm2 = float(np.sum(eigvals[neg_mask] ** 2))
print(f"[{time.time()-t0:.1f}s] eigh done! n_pos={int(pos_mask.sum())}, n_neg={int(neg_mask.sum())}, "
      f"max_eig={eigvals[0]:.6f}, min_eig={eigvals[-1]:.6f}, ||T_pair||_F={np.sqrt(t_norm2):.6f}, "
      f"neg_floor={1e3*np.sqrt(neg_norm2):.4f} mHa")

trunc_curve = {}
for K in [100, 200, 300, 350, 400, 414, 432, 434, 435, 450, 500, 540, 600, 660, 720, 800, 1000, 1500]:
    rem_pos2 = float(np.sum(eigvals[K:][eigvals[K:] > 0] ** 2))
    err_mha = 1e3 * float(np.sqrt(neg_norm2 + rem_pos2))
    trunc_curve[str(K)] = {
        "error_2_mha": err_mha,
        "eigval_K": float(eigvals[K - 1]),
    }
    print(f"  Top K={K:4d} pos eigs: error_2={err_mha:8.4f} mHa (lambda_K={eigvals[K-1]:.6e})")

# 5. Analyze V91 per-rho subspace structure & basis truncation B -> 63, 79, 95, 105
print("\nV91 per-rho analysis:")
rho_analysis = []
for r in range(9):
    Xr = X_v91_pair[r]  # (46, 2926)
    sv = np.linalg.svd(Xr, compute_uv=False)
    frob_r = float(np.linalg.norm(Xr))
    # Also check basis vector contributions in rho r:
    # Xr = W[r].T @ U2[r] where U2[r] is (127, 2926)
    ur = u_2b[r]  # (127, 76)
    wr = inputs.w[r]  # (127, 46)
    b_norms = np.linalg.norm(wr, axis=1)  # (127,)
    # Check effective rank of the 46 matrices X^(r, c) (76x76 each)
    ranks_1e3 = [int(np.sum(np.linalg.svd(X_v91[r, c], compute_uv=False) > 1e-3)) for c in range(46)]
    rec = {
        "rho": r,
        "frob_X": frob_r,
        "sv_max": float(sv[0]),
        "sv_min": float(sv[-1]),
        "sv_gt_1e3": int(np.sum(sv > 1e-3)),
        "sv_gt_1e2": int(np.sum(sv > 1e-2)),
        "b_norm_min": float(b_norms.min()),
        "b_norm_median": float(np.median(b_norms)),
        "b_norm_max": float(b_norms.max()),
        "mean_X_rank_1e3": float(np.mean(ranks_1e3)),
        "max_X_rank_1e3": int(np.max(ranks_1e3)),
    }
    rho_analysis.append(rec)
    print(f"  rho={r}: ||X_r||_F={frob_r:.4f} sv=[{sv[0]:.4f}..{sv[-1]:.4f}] (>1e-3:{rec['sv_gt_1e3']}, >1e-2:{rec['sv_gt_1e2']}) "
          f"mean_X_rank={rec['mean_X_rank_1e3']:.1f} max_X_rank={rec['max_X_rank_1e3']}")

# Also check singular values of top 500 eigenmatrices of T_pair (each reshaped to 76x76)!
print("\nEffective 76x76 matrix ranks of top T_pair eigenmatrices:")
eig_mat_ranks = []
for k in range(500):
    v = eigvecs[:, k] / scale
    mat = np.zeros((N, N), dtype=np.float64)
    mat[rows, cols] = v
    mat[cols, rows] = v
    s = np.abs(np.linalg.eigvalsh(mat))
    s_sorted = np.sort(s)[::-1]
    cum = np.cumsum(s_sorted ** 2) / np.sum(s_sorted ** 2)
    r99 = int(np.searchsorted(cum, 0.99) + 1)
    r999 = int(np.searchsorted(cum, 0.999) + 1)
    r9999 = int(np.searchsorted(cum, 0.9999) + 1)
    eig_mat_ranks.append((r99, r999, r9999))
eig_mat_ranks = np.array(eig_mat_ranks)
for sl, name in [(slice(0, 50), "0..49"), (slice(50, 200), "50..199"), (slice(200, 450), "200..449")]:
    arr = eig_mat_ranks[sl]
    print(f"  eigs {name:8s}: median rank(99%/99.9%/99.99%) = "
          f"{np.median(arr[:,0]):.1f} / {np.median(arr[:,1]):.1f} / {np.median(arr[:,2]):.1f} "
          f"(max 99.9%={arr[:,1].max()})")

# 6. Export compact exact pack for Colab T4!
tril_i, tril_j = np.tril_indices(M)
T_pair_tril = T_pair[tril_i, tril_j]  # float64, 4,282,201 entries (~34 MB)
np.savez(
    OUT / "femoco_exact.npz",
    T_pair_tril=T_pair_tril,
    T_norm2=np.array(t_norm2, dtype=np.float64),
    eigvals_all=eigvals,
    eigvecs_top650=eigvecs[:, :650].T.astype(np.float32),  # (650, 2926)
    h1_thc=inputs.ref["h1_thc"].astype(np.float64),
    oei=inputs.ref["oei"].astype(np.float64),
    S=inputs.S.astype(np.float64),
    beta_1=np.array(inputs.beta_1, dtype=np.float64),
    ecore=np.array(inputs.ref["ecore"], dtype=np.float64),
    electrons=np.array(inputs.ref["electrons"], dtype=np.int64),
    energy_upper=np.array(inputs.energy_upper, dtype=np.float64),
    H1_I=inputs.params["H1_I"],
    Hsym_lower=inputs.params["Hsym_lower"],
    pair_rows=rows.astype(np.int32),
    pair_cols=cols.astype(np.int32),
    pair_scale=scale.astype(np.float64),
)

np.savez(
    OUT / "v91_diag.npz",
    U=inputs.params["U"],
    W=inputs.params["W"],
    H2_I=inputs.params["H2_I"],
    tree_edges=edges,
    angle_words=words,
    u_all_decoded=u_all,
    X_v91_pair=X_v91_pair,
    dead_mask=dead_mask,
)

diag_summary = {
    "baseline_verify": summary,
    "per_loader": per_loader,
    "word_stats": word_stats,
    "e2_pair_check": {"e2_pair": e2_pair, "e2_official": e2_official},
    "spectrum": {
        "n_pos": int(pos_mask.sum()),
        "n_neg": int(neg_mask.sum()),
        "max_eig": float(eigvals[0]),
        "min_eig": float(eigvals[-1]),
        "T_norm": float(np.sqrt(t_norm2)),
        "neg_floor_mha": 1e3 * float(np.sqrt(neg_norm2)),
        "trunc_curve": trunc_curve,
    },
    "rho_analysis": rho_analysis,
}
(OUT / "diag_summary.json").write_text(json.dumps(diag_summary, indent=2))
print(f"[{time.time()-t0:.1f}s] Saved femoco_exact.npz, v91_diag.npz, diag_summary.json!")
for p in sorted(OUT.iterdir()):
    print(f"  {p.name}: {p.stat().st_size / 1e6:.2f} MB")
