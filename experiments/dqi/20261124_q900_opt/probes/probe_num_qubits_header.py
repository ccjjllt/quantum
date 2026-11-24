"""Check what a lowered num_qubits header field does (evidence for rejecting the header-exploit idea).

Copies a competition kmb to /tmp, rewrites the u32 at offset 20 (num_qubits) to a smaller value,
and reports what kickmix does on load / simulate / re-serialize.
"""
import hashlib
import shutil
import struct
from pathlib import Path

import kickmix as km
import numpy as np

src = Path("/Users/zhaohuaxiang/ccjjllt/quantum/data/competition/sample_submission/invsqrt.kmb")
dst = Path("/tmp/invsqrt_lowq.kmb")
shutil.copy2(src, dst)
data = bytearray(dst.read_bytes())
print("bytes 16..36:", struct.unpack("<5I", bytes(data[16:36])))
print("size", len(data), "sha", hashlib.sha256(data).hexdigest()[:16])

c0 = km.Circuit.from_file(str(src), format="kmb")
print("orig: nq", c0.num_qubits, "nb", c0.num_bits, "nreg", c0.num_registers, "ops", len(c0))
c0.to_file("/tmp/_orig.kmx", format="kmx")

# find max qubit id referenced
maxq = -1
for line in Path("/tmp/_orig.kmx").read_text().splitlines():
    for tok in line.split():
        if tok[:1] == "q" and tok[1:].isdigit():
            maxq = max(maxq, int(tok[1:]))
print("max referenced qubit id:", maxq, "-> num_qubits must be >=", maxq + 1)

struct.pack_into("<I", data, 20, 250)  # pretend 250 qubits while ops reference up to 259
dst.write_bytes(bytes(data))
print("\npatched num_qubits -> 250 ; bytes 16..36:", struct.unpack("<5I", bytes(data[16:36])))
try:
    c1 = km.Circuit.from_file(str(dst), format="kmb")
    print("patched load OK: nq", c1.num_qubits, "nb", c1.num_bits, "nreg", c1.num_registers, "ops", len(c1))
    st = c1.operation_statistics()
    print("  stats equal:", dict(st) == dict(c0.operation_statistics()))
    print("  depth", c1.reaction_depth(), "vs", c0.reaction_depth())
    try:
        sim = km.Simulator(batch_size=4, seed=1)
        sim.do(c1)
        print("  simulate OK; read q259:", sim.read_within_shot(km.q(259), shot_index=0))
    except Exception as e:  # noqa: BLE001
        print("  simulate FAILED:", type(e).__name__, e)
    try:
        c1.to_file("/tmp/_patched.kmx", format="kmx")
        print("  reserialize OK")
    except Exception as e:  # noqa: BLE001
        print("  reserialize FAILED:", type(e).__name__, e)
except Exception as e:  # noqa: BLE001
    print("patched load FAILED:", type(e).__name__, e)
