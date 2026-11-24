"""Local validation of the chunked per-stage dynamic machinery (native kickmix, small circuit).

Splits invsqrt.kmx into tag-delimited chunks, simulates the chunks in order in one simulator, and
compares total Toffoli count and the full final state against simulating the unsplit circuit.
"""
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

import kickmix as km

src = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dqi/experiments/dqi/20261124_q900_opt/cmp/main_dyn.py").read_text()
start = src.index("def split_chunks")
end = src.index("def per_stage_dynamic")
code = (
    "from collections import Counter, defaultdict\nfrom pathlib import Path\nimport time\n"
    'PAID = frozenset(("CCX", "CCZ", "CSWAP", "CCX_CARRY"))\n'
    'TMP = Path("/tmp/dynsmoke")\nTMP.mkdir(exist_ok=True)\n'
    + src[start:end]
)
ns = {}
exec(compile(code, "dyn_funcs", "exec"), ns)
split_chunks = ns["split_chunks"]

kmb = "/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/sample_submission/invsqrt.kmb"
c = km.Circuit.from_file(kmb, format="kmb")
kmx = Path("/tmp/inv_dyn.kmx")
c.to_file(str(kmx), format="kmx")
chunks = split_chunks(kmx, tag_mode=True)
print(f"circuit Q={c.num_qubits} ops={len(c)} -> {len(chunks)} chunks")
print("stages:", [(ch["stage"], ch["ops"], ch["static_paid"]) for ch in chunks][:12], "...")
print("sum chunk ops:", sum(ch["ops"] for ch in chunks), "vs", len(c))
print("sum static paid:", sum(ch["static_paid"] for ch in chunks),
      "vs", int(c.operation_statistics().num_toffoli_like))

subs = [km.Circuit.from_file(ch["path"], format="kmx") for ch in chunks]

NB, BS = 2, 16
# whole-circuit run
sim_w = km.Simulator(batch_size=BS * NB, debug_print=False, counting_operations=True, seed=99)
sim_w.do(c)
T_whole = int(sim_w.operation_statistics().num_toffoli_like)
state_whole = [sim_w.read_within_shot(km.q(i), shot_index=0) for i in range(int(c.num_qubits))]
phase_whole = [repr(sim_w.read_shot_phase(shot_index=i)) for i in range(BS * NB)]

# chunked run, same seed
sim_c = km.Simulator(batch_size=BS * NB, debug_print=False, counting_operations=True, seed=99)
sim_c.use_same_registers_as(c)
per = {}
for ch, sc in zip(chunks, subs):
    sim_c.clear_operation_statistics()
    sim_c.do(sc)
    per[ch["stage"]] = per.get(ch["stage"], 0) + int(sim_c.operation_statistics().num_toffoli_like)
T_chunks = sum(per.values())
state_chunks = [sim_c.read_within_shot(km.q(i), shot_index=0) for i in range(int(c.num_qubits))]
phase_chunks = [repr(sim_c.read_shot_phase(shot_index=i)) for i in range(BS * NB)]

print(f"T whole={T_whole} chunks={T_chunks} equal={T_whole == T_chunks}")
print("final state equal:", state_whole == state_chunks)
print("phase equal:", phase_whole == phase_chunks)
print("per-stage T:", per)
assert T_whole == T_chunks, "Toffoli total mismatch"
assert state_whole == state_chunks, "final state mismatch"
assert phase_whole == phase_chunks, "phase mismatch"
print("CHUNKED DYNAMIC VALIDATION PASSED")
