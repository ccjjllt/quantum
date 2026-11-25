"""Burst 5 — is tree_edges a free accuracy knob?  (the only verifier-visible, cost-free
parameter left: T and Q do not depend on the tree shape, only on N-1 = 75 edges).

Evaluates e1/e2/lambda_eff for the shipped tree, a chain, a star, and random rooted
trees / re-orderings, at fixed words and weights.
"""
import sys, json, time
import numpy as np
sys.path.insert(0, "/content/qcc_data")
from scoreinfra import reference, dfthc_math  # noqa: E402

T0 = time.time()
ref = reference.load_reference("/content/qcc_data/FeMoCo76o113e.fcidump")
d = np.load("/content/qcc_data/dfthcsos/submission.npz", allow_pickle=False)
N = 76; UPPER = reference.UPPER_ENERGY
w0 = np.asarray(d["W"], np.float64); H2_0 = np.asarray(d["H2_I"], np.float64)
S = np.asarray(dfthc_math.symmetric_from_lower(d["Hsym_lower"], N), np.float64)
beta1 = float(d["H1_I"]) - 0.5 * float(np.trace(S))
edges = np.asarray(d["tree_edges"], np.int64)
words = np.asarray(d["angle_words"], np.int64)
Wup0 = H2_0 - w0.sum(axis=1)
print("shipped tree parents:", edges[:, 0].tolist(), flush=True)
print("shipped tree children:", edges[:, 1].tolist(), flush=True)

def ev(tag, E):
    m = dfthc_math.evaluate_dfthc_angle_words(words, w0, Wup0, S, beta1, ref, brot=7,
                                              tree_edges=E, energy_upper=UPPER)
    print(f"  {tag:26s} e1={1000*m['error_1']:12.4f} e2={1000*m['error_2']:12.4f} "
          f"lam={m['lambda_eff']:.9f} ok={m['gap_in_domain']}", flush=True)
    return 1000 * m["error_1"], 1000 * m["error_2"]

def random_tree(rng):
    # random recursive tree rooted at 0, then a random topological order of its edges
    par = [0] + [int(rng.integers(0, i)) for i in range(1, N)]
    edges_ = [(par[i], i) for i in range(1, N)]
    out, placed = [], {0}
    pending = list(edges_)
    while pending:
        ok = [e for e in pending if e[0] in placed]
        e = ok[int(rng.integers(0, len(ok)))]
        out.append(e); placed.add(e[1]); pending.remove(e)
    return np.asarray(out, np.int64)

ev("shipped", edges)
ev("chain 0->1->...->75", np.asarray([[i, i + 1] for i in range(N - 1)], np.int64))
ev("star 0->k", np.asarray([[0, k] for k in range(1, N)], np.int64))
rng = np.random.default_rng(0)
for i in range(10):
    ev(f"random tree #{i}", random_tree(rng))
print("elapsed", time.time() - T0, flush=True)
print("DONE")
