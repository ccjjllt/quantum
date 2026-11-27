"""Build the Kaggle kernel main.py for the sel=10 4-bit-split compilation (Turn 13)."""
import base64, io, zlib
from pathlib import Path
import numpy as np

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261127_sel10_4bitsplit_cpu")
W = np.load("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261126_sel10_loader_probe/w_sel10.npy")
buf = io.BytesIO(); np.savez_compressed(buf, w=W.astype(np.uint8))
TABLE = base64.b85encode(buf.getvalue()).decode()
SRC = base64.b85encode(zlib.compress((EXP / "sel10_compiler.py").read_bytes(), 9)).decode()

MAIN = r'''"""Turn 13 - compile the real sel=10 (1021,75) word table with the shipped billedenfield/vqcc
4-bit-split all-helper loader compiler (address count generalised 77 -> 64 banks), then verify all 15
loaders with the official dfthcsos simulator.

The shipped table is NOT parity-coded (bits 0-1 of the words are not low-affine, bit 6 of the five
batch-0 words is not separable/identical across batches), so the code-only 6-AND low helper cache
cannot be used.  `coded=False` compiles the real table with an 11-AND monomial tree for the 15 low
coordinates.  The 57-AND high-address cache, the 525-bit tensor, the 5x3 block-cut planner, the GF(2^8)
matching and the polarisation correction are the shipped ones.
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

# ---- official verifier + kickmix ----
inp = Path("/kaggle/input")
ver = next(inp.rglob("verify_submission_dqi.py")).parents[1]
sys.path.insert(0, str(ver.parent / "kickmix"))
sys.path.insert(1, str(ver))
import kickmix as km
from dfthcsos import verify as dfv
from dfthcsos.scoreinfra import circuits as dcirc

# ---- shipped compiler sources (attached dataset) ----
comp = next(inp.rglob("dfthcsos_source/compiler/parity_recover.py")).parent
log("compiler dir", comp)

# ---- our address-generalised planner/emitter ----
(WORK / "sel10_compiler.py").write_bytes(zlib.decompress(base64.b85decode(SRC_B85)))
sys.path.insert(0, str(WORK))
import sel10_compiler as sc
sc.install(str(comp))
W = np.load(io.BytesIO(base64.b85decode(TABLE_B85)), allow_pickle=False)["w"].astype(np.int64)
log("table", W.shape, "max", int(W.max()), "B", sc.B)

# ---- helper-code audit of the real table ----
def code_audit(W):
    """The shipped emitter needs 8-bit words whose bit7 carries the 5 helper functions
    h_j = bit6 ^ bit7, separable as low(address%16) ^ high(address//16).  A 7-bit table (bit7 = 0)
    has h_j = bit6, which is not separable, so the 6-AND helper cache cannot be used."""
    Wc = sc.complete_words(W); B = sc.B
    sep = 0
    for j in range(5):
        t = (((Wc[:, j] >> 7) ^ (Wc[:, j] >> 6)) & 1).reshape(B, 16)
        low = t[0].copy()
        high = t[:, 0] ^ t[0, 0]
        if not np.array_equal(t, high[:, None] ^ low[None, :]):
            sep += 1
    return dict(word_max=int(W.max()), uses_bit7=bool(W.max() > 127),
                nonseparable_helpers=sep)

audit = code_audit(W)
log("helper-code audit", audit)

# ---- compile all 15 loaders ----
outdir = WORK / "circuits"
per = []
for k in range(15):
    t0 = time.time()
    try:
        rep = sc.compile_one(W, k, outdir, time_limit=120, seed=1 + k, coded=False, trials=6, verbose=False)
    except Exception as exc:
        log("k=%d first attempt failed (%r); retry with a larger budget" % (k, exc))
        rep = sc.compile_one(W, k, outdir, time_limit=240, seed=77 + k, coded=False, trials=10, verbose=False)
    per.append(rep)
    log("k=%2d products=%d sum_cuts=%d high=%d low=%d T=%d Q=%d (%.1fs)" % (
        k, rep["product_count"], rep["sum_cuts"], rep["high_cache"], rep["low_cache"],
        rep["toffoli_count"], rep["num_qubits"], time.time() - t0))
static = sum(r["toffoli_count"] for r in per)
log("static T/pass", static, "maxQ", max(r["num_qubits"] for r in per))

# ---- official loader simulator ----
official = None
off_err = None
try:
    family = [km.Circuit.from_file(str(outdir / ("angle_k_%d.kmx" % k))) for k in range(15)]
    words, layout, toffoli = dfv.recover_words_from_circuits(
        family, num_vectors=1021, num_angles=75, shots_per_address=8, seed=12345)
    rec = np.asarray(words, np.int64)
    match = bool(np.array_equal(rec, np.asarray(W, np.int64)))
    costs = dfv.angles_costs(family, toffoli)
    log("recovered_words_match", match)
    log("angles_costs", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in costs.items()})
    official = dict(toffoli=float(toffoli), toffoli_per_pass=round(float(costs["toffoli_per_pass"]), 3),
                    qubits=int(costs["qubits"]), selection_qubits=int(costs["selection_qubits"]),
                    persistent_qubits=int(costs["persistent_qubits"]),
                    temporary_qubits=int(costs["temporary_qubits"]),
                    within_cap=bool(costs["angles_within_cap"]) if "angles_within_cap" in costs else None,
                    recovered_words_match=match)
except Exception as exc:
    off_err = repr(exc)
    log("OFFICIAL SIMULATION ERROR", off_err)

T_pass = official["toffoli_per_pass"] if official else float(static)
T_total = 6042 + 2 * T_pass

summary = dict(
    shape=[9, 105, 46], rows=int(W.shape[0]), contacts=per,
    static_T_pass=static, official=official, official_error=off_err,
    shots_per_address=8, helper_code_audit=audit,
    hT_sel10=6042, T_total=T_total, v27_T_pass=3305, v27_T_total=13110,
    gate_pass_2650=bool(T_pass <= 2650),
    break_even_lambda_vs_v27=round(46.91426562414372 * 13110.0 / T_total, 3))
json.dump(summary, open(WORK / "sel10_4bitsplit_summary.json", "w"), indent=1)
log("WROTE sel10_4bitsplit_summary.json")
log("DONE")
'''

main = MAIN.replace("__TABLE__", TABLE).replace("__SRC__", SRC)
(EXP / "kernel").mkdir(exist_ok=True)
(EXP / "kernel" / "main.py").write_text(main)
compile(main, "main.py", "exec")
print("main bytes", len(main), "table b85", len(TABLE), "src b85", len(SRC))
