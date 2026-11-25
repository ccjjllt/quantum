"""Stage A (local, level a): how many EXACT dead words can the tree choice give?

The pre-rotation amplitude at an edge equals the norm of the final vector on the group of
orbitals merged at that edge, so `amp == 0` iff the vector is exactly zero on that whole
group.  Maximising the dead-word count is therefore a hierarchical merging problem: merge
orbitals whose zero-sets (over rows) overlap.  Row sets are 1143-bit ints, so a merge is one
AND and the gain is one popcount.

The tree is only *shippable* if the 7-bit re-encode keeps the gates, which the shipped table
does not allow (Turn 2), so this is a potential measurement, not a candidate.
"""
import sys
import numpy as np
from collections import Counter

NA, N, BROT = 1219, 76, 7


def amps_from_tree(V, edges):
    """amps[t] = hypot of the merged group at edge t, computed by peeling in reverse order."""
    x = np.asarray(V, np.float64).copy()
    amp = np.zeros((x.shape[0], len(edges)))
    for t in range(len(edges) - 1, -1, -1):
        p, q = int(edges[t][0]), int(edges[t][1])
        amp[:, t] = np.hypot(x[:, p], x[:, q])
        s = np.where(x[:, p] > 0, 1.0, np.where(x[:, p] < 0, -1.0,
                    np.where(x[:, q] > 0, -1.0, 1.0)))
        x[:, p] = s * np.hypot(x[:, p], x[:, q])
        x[:, q] = 0.0
    return amp


def dead_count(V, edges):
    A = amps_from_tree(V, edges)
    return int((A == 0).sum()), A


def row_bits(Z):
    """Z (nrow, norb) bool -> list of ints (bit per row) per orbital."""
    out = []
    for o in range(Z.shape[1]):
        m = 0
        for i in np.flatnonzero(Z[:, o]):
            m |= 1 << int(i)
        out.append(m)
    return out


def greedy_tree(Z, prefer_small=True):
    """Return (parent, child) list of 75 merges, an ordered rooted tree at node 0."""
    R = row_bits(Z)
    groups = {o: [o] for o in range(Z.shape[1])}
    merges = []
    # keep group 0 (root) for last so the tree is rooted at 0
    while len(groups) > 1:
        keys = [g for g in groups if g != 0]
        best = None
        for a_i in range(len(keys)):
            for b_i in range(a_i + 1, len(keys)):
                a, b = keys[a_i], keys[b_i]
                gain = bin(R[a] & R[b]).count("1")
                # prefer merging into a large group when gains tie (keeps the tree shallow)
                size = len(groups[a]) + len(groups[b])
                key = (gain, size if prefer_small else -size)
                if best is None or key > best[0]:
                    best = (key, a, b)
        if best is None:                      # only one non-root group left: merge it into 0
            a, b = 0, keys[0]
        else:
            _, a, b = best
        merges.append((a, b))
        groups[a] = groups[a] + groups.pop(b)
        R[a] = R[a] & R[b]
    return merges


def tree_from_merges(merges, root=0):
    """Order the merges parent-before-child for the verifier."""
    par = {}
    for a, b in merges:
        par[b] = a
    edges = [(par[c], c) for c in range(1, len(merges) + 1)]
    # topological order: parent before child
    out, placed = [], set()
    pending = list(edges)
    while pending:
        nxt = [e for e in pending if e[0] in placed or e[0] == root]
        if not nxt:
            nxt = [pending[0]]
        e = nxt[0]
        out.append(e); placed.add(e[1]); pending.remove(e)
        placed.add(root)
    return np.asarray(out, np.int64)


if __name__ == "__main__":
    z = np.load("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/"
                "20261125_gpu_coopt/v17/submission.npz")
    words = np.asarray(z["angle_words"], np.int64)
    edges0 = np.asarray(z["tree_edges"], np.int64)
    sys.path.insert(0, "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261125_deadword_sparse")
    from analyze_dead import decode_with_amp
    V, _ = decode_with_amp(words, edges0)
    d0, A0 = dead_count(V, edges0)
    print("shipped tree: dead", d0, " two-body", int((A0[76:] == 0).sum()))
    Z = (V[76:] == 0)
    m = greedy_tree(Z)
    edges1 = tree_from_merges(m)
    print("greedy tree edges", edges1.shape, "valid tree:",
          sorted(edges1[:, 1].tolist()) == list(range(1, 76)))
    d1, A1 = dead_count(V, edges1)
    print("greedy tree: dead", d1, " two-body", int((A1[76:] == 0).sum()))
