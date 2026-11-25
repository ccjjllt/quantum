"""Local structural analysis of the dfthcsos angle table: amplitudes, exact dead words,
sparsity, and a *local* predictor of the e2 damage of any word edit (packed-pair Gram).

Needs only angle_words + tree_edges + U/W (all small).  No FCIDUMP, no simulators.
"""
import sys
import numpy as np
from pathlib import Path

NA, N, BROT = 1219, 76, 7
J = 5


def decode_with_amp(words, edges):
    """reconstruct_u_vectors in float64, plus the pre-rotation amplitude at every edge."""
    w = np.asarray(words, np.float64) / float(1 << (BROT - 1))
    M = w.shape[0]
    v = np.zeros((M, N))
    v[:, 0] = 1.0
    amp = np.zeros((M, len(edges)))
    for t, (p, q) in enumerate(edges):
        p, q = int(p), int(q)
        amp[:, t] = np.hypot(v[:, p], v[:, q])
        th = np.pi * w[:, t]
        c, s = np.cos(th), np.sin(th)
        vp, vq = v[:, p].copy(), v[:, q].copy()
        v[:, p] = c * vp - s * vq
        v[:, q] = s * vp + c * vq
    return v, amp


def pair_matrix(U, w):
    """A (R*C, 2926): the packed-pair representation of X_rc = sum_b w_b u_b u_b^T."""
    R, B, _ = U.shape
    C = w.shape[2]
    u = U / np.linalg.norm(U, axis=2, keepdims=True)
    ii, jj = np.tril_indices(N)
    mm = np.where(ii == jj, 1.0, np.sqrt(2.0))
    pr = (u[:, :, ii] * u[:, :, jj]) * mm[None, None, :]      # (R,B,P)
    return np.einsum("rbc,rbp->rcp", w, pr).reshape(R * C, -1)


def de2_bound(A0, A1):
    """||A1^T A1 - A0^T A0||_F  (upper bound on |e2(A1) - e2(A0)|)."""
    B = np.vstack([A0, A1])
    G = B @ B.T
    n = A0.shape[0]
    d = G[n:, n:] - G[:n, :n]
    return float(np.linalg.norm(d))


if __name__ == "__main__":
    z = np.load("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/"
                "20261125_gpu_coopt/v17/submission.npz")
    words = np.asarray(z["angle_words"], np.int64)
    edges = np.asarray(z["tree_edges"], np.int64)
    U = np.asarray(z["U"], np.float64)
    w = np.asarray(z["W"], np.float64)
    V, A = decode_with_amp(words, edges)
    print("V", V.shape, "exact zeros of V:", int((V == 0).sum()),
          f"({100*(V==0).mean():.2f}%)")
    for tau in (0.01, 0.02, 0.03, 0.05):
        print(f"  |V| < {tau}: {int((np.abs(V) < tau).sum())} ({100*(np.abs(V)<tau).mean():.1f}%)")
    print("amp: exact zeros", int((A == 0).sum()), f"({100*(A==0).mean():.2f}%)")
    for tau in (0.003, 0.005, 0.01, 0.018, 0.03, 0.05):
        print(f"  amp < {tau}: {int((A < tau).sum())}")
    print("per-row dead counts: min/median/max",
          int((A == 0).sum(1).min()), int(np.median((A == 0).sum(1))), int((A == 0).sum(1).max()))
    print("per-col dead counts (75):", sorted((A == 0).sum(0).tolist(), reverse=True)[:12], "...")

    # v18 reference: cell text says 2400 explicitly exploitable dead words
    A0 = pair_matrix(U, w)
    print("\nA0", A0.shape)
    base_norm = float(np.linalg.norm(A0.T @ A0)) if False else None
    for tau in (0.001, 0.003, 0.005, 0.008, 0.012, 0.018, 0.025):
        w2 = words.copy()
        sel = A < tau
        w2[sel] = 0
        V2, A2 = decode_with_amp(w2, edges)
        U2 = V2[76:].reshape(9, 127, 76)
        A1 = pair_matrix(U2, w)
        b = de2_bound(A0, A1)
        print(f"tau={tau:6.3f}: pruned {int(sel.sum()):6d} words, dead now {int((A2==0).sum()):6d}, "
              f"|dV|max={np.abs(V2-V).max():.4f}, |dA(A^T A)||={b:.6f} Ha = {1e3*b:.2f} mHa")
