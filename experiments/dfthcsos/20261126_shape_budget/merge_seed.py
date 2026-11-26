"""SVD-merge warm start: reduce v21's (U, W) from B=127 to B' and measure how much of the
two-body model survives, in the exact pair metric (local, arithmetic only).

For each rho the model is X_rc = sum_b w_bc u_b u_b^T.  Merging two vectors replaces their
two rank-1 terms by the best single rank-1 term (top eigenvector of the |w|-weighted
sum of the two outer products); the weights are then re-solved by exact least squares
against the v21 X.  The reported damage ||A'^T A' - A^T A||_F is a lower bound on |e2'-e2|.
"""
import math
import numpy as np

N, P = 76, 2926


def pair_rows(U):
    ii, jj = np.tril_indices(N)
    mm = np.where(ii == jj, 1.0, math.sqrt(2.0))
    return (U[:, ii] * U[:, jj]) * mm[None, :]


def model_A(U3, W):
    R, B, _ = U3.shape
    C = W.shape[2]
    pa = pair_rows(U3.reshape(-1, N)).reshape(R, B, P)
    return np.einsum("rbc,rbp->rcp", W, pa).reshape(R * C, -1)


def merge_down(U, W, Bt):
    R, B, _ = U.shape
    C = W.shape[2]
    Uo = np.zeros((R, Bt, N))
    for r in range(R):
        live = list(np.argsort(-np.linalg.norm(W[r], axis=1)))
        kept = {b: U[r, b].copy() for b in live}
        kw = {b: np.abs(W[r, b]).sum() for b in live}
        while len(live) > Bt:
            b = live.pop()
            a = live.pop()
            va, vb = kept[a], kept[b]
            M = kw[a] * np.outer(va, va) + kw[b] * np.outer(vb, vb)
            _, vec = np.linalg.eigh(M)
            v = vec[:, -1]
            kept[a] = v / np.linalg.norm(v)
            kw[a] = kw[a] + kw[b]
            del kept[b], kw[b]
            live.append(a)
        for j, b in enumerate(live):
            Uo[r, j] = kept[b]
    return Uo


def ls_weights(U_new, Aref, R, C):
    U3 = np.asarray(U_new, np.float64).reshape(R, -1, N)
    B = U3.shape[1]
    pa = pair_rows(U3.reshape(-1, N)).reshape(R, B, P)
    W = np.zeros((R, B, C))
    for r in range(R):
        G = pa[r] @ pa[r].T
        G = 0.5 * (G + G.T) + 1e-10 * np.eye(B)
        rhs = pa[r] @ Aref[r * C:(r + 1) * C].T          # (B, C)
        W[r] = np.linalg.solve(G, rhs)
    return W


if __name__ == "__main__":
    z = np.load("/tmp/v21/submission.npz")
    U0 = np.asarray(z["U"], np.float64)
    W0 = np.asarray(z["W"], np.float64)
    u0 = U0 / np.linalg.norm(U0, axis=2, keepdims=True)
    A0 = model_A(u0, W0)
    M0 = A0.T @ A0
    print("v21 A", A0.shape, "||A^T A||", round(float(np.linalg.norm(M0)), 4))
    for Bt in (120, 112, 105, 96, 80):
        U1 = merge_down(u0, W0, Bt)
        W1 = ls_weights(U1, A0, 9, 46)
        A1 = model_A(U1, W1)
        d = float(np.linalg.norm(A1.T @ A1 - M0))
        print(f"B'={Bt:3d}: merge+LS damage ||d(A^T A)|| = {d:.4f} Ha = {1e3*d:8.1f} mHa "
              f"-> e2 in [{1e3*max(0, .020-d):.1f}, {1e3*(.020+d):.1f}] mHa")
