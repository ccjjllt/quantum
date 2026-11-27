"""Build the Turn-14 kernel: maoxin82-layout (uncoded 35-output) sel=10 loaders, official check."""
import base64, io, zlib
from pathlib import Path
import numpy as np

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261127_sel10_maoxin82_cpu")
W = np.load("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261126_sel10_loader_probe/w_sel10.npy")
buf = io.BytesIO(); np.savez_compressed(buf, w=W.astype(np.uint8))
TABLE = base64.b85encode(buf.getvalue()).decode()
SRC = base64.b85encode(zlib.compress((EXP / "synth.py").read_bytes(), 9)).decode()

MAIN = r'''"""Turn 14 - `maoxin82`-layout loader prototype on sel=10 (1021,75), uncoded 35-output variant.

Architecture decoded from goodpjw2008 v27's loader emitter: features = 1, the address bits and
cached AND monomials (bank monomials x low monomials); a product is (xor of bank monomials) x
(xor of low monomials) toggling an output mask = one Toffoli; cache ANDs are erased with HMR + CZ
(free in the Toffoli count).  T_loader = cache + products.

The v27/maoxin tables are *coded*: bit5^bit6 of every word is one of five fixed address functions,
so the 5 sixth bits ride along as helpers (30 driven outputs).  The real sel=10 table is uncoded,
so all 35 outputs are driven.  Products here are an exact GF(2) rank decomposition per output bit
(bank monomial x low monomial) merged across outputs.
"""
import base64, io, json, sys, time, zlib
from pathlib import Path
import numpy as np

T0 = time.time()
def log(*a):
    print("[" + ("%.1f" % (time.time() - T0)).rjust(7) + "s]", *a, flush=True)

WORK = Path("/kaggle/working")
TABLE_B85 = "__TABLE__"
SRC_B85 = "__SRC__"

inp = Path("/kaggle/input")
ver = next(inp.rglob("verify_submission_dqi.py")).parents[1]
sys.path.insert(0, str(ver.parent / "kickmix"))
sys.path.insert(1, str(ver))
import kickmix as km
from dfthcsos import verify as dfv

(WORK / "synth.py").write_bytes(zlib.decompress(base64.b85decode(SRC_B85)))
sys.path.insert(0, str(WORK))
import synth as sy
W = np.load(io.BytesIO(base64.b85decode(TABLE_B85)), allow_pickle=False)["w"].astype(np.int64)
log("table", W.shape, "max", int(W.max()))

# ---- code audit: is the table coded (bit5^bit6 constant across the 15 batches per word slot)? ----
Wc = np.zeros((1024, 75), np.uint8); Wc[:len(W)] = W
helpers = ((Wc >> 5) ^ (Wc >> 6)) & 1
mismatch = sum(0 if np.array_equal(helpers[:, 5 * k + j], helpers[:, j]) else 1
               for k in range(15) for j in range(5))
log("code audit: batches whose bit5^bit6 differs from batch 0 (per word slot)", mismatch, "of 75")

outdir = WORK / "circuits"; outdir.mkdir(exist_ok=True)
per = []
for k in range(15):
    t0 = time.time()
    bits = sy.diff_bits(W, k)
    cell = sy.cell_tensor(bits)
    terms = sy.products(cell)
    assert sy.check(terms, cell), "plan tensor mismatch"
    rep = sy.emit(terms, outdir / ("angle_k_%d.kmx" % k))
    rep["k"] = k
    per.append(rep)
    log("k=%2d cache=%d products=%d (ccx %d) T=%d Q=%d monomials=%d (%.1fs)" % (
        k, rep["cache"], rep["products"], rep["toffoli_products"], rep["toffoli"], rep["qubits"],
        rep["monomials"], time.time() - t0))
static = sum(r["toffoli"] for r in per)
log("static T/pass", static, "maxQ", max(r["qubits"] for r in per))

official = None; off_err = None
try:
    family = [km.Circuit.from_file(str(outdir / ("angle_k_%d.kmx" % k))) for k in range(15)]
    words, layout, toffoli = dfv.recover_words_from_circuits(
        family, num_vectors=1021, num_angles=75, shots_per_address=8, seed=12345)
    match = bool(np.array_equal(np.asarray(words, np.int64), np.asarray(W, np.int64)))
    costs = dfv.angles_costs(family, toffoli)
    log("recovered_words_match", match)
    log("angles_costs", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in costs.items()})
    official = dict(toffoli=float(toffoli), toffoli_per_pass=round(float(costs["toffoli_per_pass"]), 3),
                    qubits=int(costs["qubits"]), selection_qubits=int(costs["selection_qubits"]),
                    persistent_qubits=int(costs["persistent_qubits"]),
                    temporary_qubits=int(costs["temporary_qubits"]),
                    recovered_words_match=match)
except Exception as exc:
    off_err = repr(exc); log("OFFICIAL SIMULATION ERROR", off_err)

T_pass = official["toffoli_per_pass"] if official else float(static)
T_total = 6042 + 2 * T_pass
summary = dict(shape=[9, 105, 46], rows=int(W.shape[0]), per_loader=per,
               static_T_pass=static, official=official, official_error=off_err,
               code_audit_batch_mismatch=int(mismatch), hT_sel10=6042,
               T_total=T_total, v27_T_pass=3305, v27_T_total=13110,
               gate_confirmed_2650=bool(T_pass <= 2650), gate_confirmed_2925=bool(T_pass <= 2925))
json.dump(summary, open(WORK / "sel10_maoxin82_summary.json", "w"), indent=1)
log("WROTE sel10_maoxin82_summary.json"); log("DONE")
'''

main = MAIN.replace("__TABLE__", TABLE).replace("__SRC__", SRC)
(EXP / "kernel").mkdir(exist_ok=True)
(EXP / "kernel" / "main.py").write_text(main)
compile(main, "main.py", "exec")
print("main bytes", len(main))
