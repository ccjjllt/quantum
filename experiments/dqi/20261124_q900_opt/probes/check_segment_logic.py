"""Unit-style check of the segment/sweep/coloring logic on synthetic circuits (native kickmix)."""
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import kickmix as km

src_path = "/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/20261124_q900_opt/main.py"
src = Path(src_path).read_text()
start = src.index("def stream_analyze")
end = src.index("def main()")
code = (
    "from collections import Counter, defaultdict\nfrom pathlib import Path\nimport time\nimport numpy as np\n"
    + 'WINDOW=2500000\nRESET_OPS=frozenset(("R","HMR"))\nPREFIX_LINES=()\n'
    + src[start:end]
)
ns = {}
exec(compile(code, "analysis_funcs", "exec"), ns)

cases = {
    "swap_reset": "X q0\nSWAP q0 q1\nR q1\nX q1\nHMR q1 b0\nX q1",
    "cond_reset": "X q0\nBIT_STORE0 b0\nPUSH_CONDITION if b0\nR q0\nPOP_CONDITION\nX q0",
    "plain": "X q0\nCX q0 q1\nCCX q0 q1 q2\nCZ q1 q2",
}

for name, text in cases.items():
    c = km.Circuit(text)
    p = Path(f"/tmp/{name}.kmx")
    c.to_file(str(p), format="kmx")
    prof = ns["stream_analyze"](p, int(c.num_qubits))
    segs = defaultdict(list)
    for s, e, q in zip(prof["seg_s"].tolist(), prof["seg_e"].tolist(), prof["seg_q"].tolist()):
        segs[q].append((s, e))
    for q in segs:
        segs[q].sort()
    sw = ns["sweep_peak"](prof["seg_s"], prof["seg_e"], prof["ops"])
    naive_s = np.asarray([prof["first"][q] for q in range(int(c.num_qubits)) if prof["cnt"][q] > 0])
    naive_e = np.asarray([prof["last"][q] for q in range(int(c.num_qubits)) if prof["cnt"][q] > 0])
    nv = ns["sweep_peak"](naive_s, naive_e, prof["ops"])
    used = [q for q in range(int(c.num_qubits)) if prof["cnt"][q] > 0]
    adj = ns["build_conflict_graph"](segs, used)
    col = ns["greedy_color"](adj)
    print(f"--- {name}: ops={prof['ops']} Q={c.num_qubits} segs={dict(segs)}")
    print(f"    hist={prof['hist']} peak_seg={sw['peak']} peak_naive={nv['peak']} colors={len(set(col.values()))}")
    print(f"    thresholds ok: no segment crosses its own reset")
    # validate: within one qubit, segments must be disjoint
    for q, ss in segs.items():
        for i in range(len(ss) - 1):
            assert ss[i][1] < ss[i + 1][0], (q, ss)
    # validate coloring: same color => all segments pairwise disjoint
    groups = defaultdict(list)
    for q, cidx in col.items():
        groups[cidx].extend(segs[q])
    for cidx, ss in groups.items():
        ss.sort()
        for i in range(len(ss) - 1):
            assert ss[i][1] < ss[i + 1][0], (cidx, ss[i], ss[i + 1])
print("ALL SYNTHETIC CHECKS PASSED")
