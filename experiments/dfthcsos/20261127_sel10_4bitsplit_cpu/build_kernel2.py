"""Build kernel v4: k=1..14 with the shipped 4-bit-split planner, k=0 with the loxigicck tensor
compiler (the shipped architecture has a special ANGLE_0 loader; its 5x3 planner stalls on the
sel=10 batch-0 tensor).  Both emitters use the same 10-selection/5x7-bit register layout.
"""
import base64, io, re, zlib, ast
from pathlib import Path
import numpy as np

EXP = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261127_sel10_4bitsplit_cpu")
W = np.load("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261126_sel10_loader_probe/w_sel10.npy")
buf = io.BytesIO(); np.savez_compressed(buf, w=W.astype(np.uint8))
TABLE = base64.b85encode(buf.getvalue()).decode()
SRC = base64.b85encode(zlib.compress((EXP / "sel10_compiler.py").read_bytes(), 9)).decode()

t12 = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261127_v27_and_sel10_loader/kernel/main.py").read_text()
m = re.search(r"^SRC = (\{.*\})$", t12, re.M)
assert m, "SRC dict not found in the Turn-12 kernel"
LOXI = m.group(1)

MAIN = r'''"""Turn 13 - CPU gate for sel=10: compile the real (1021,75) word table with the shipped
billedenfield/vqcc 4-bit-split all-helper loader compiler (address-count generalised 77 -> 64 banks,
10 selection qubits) and verify all 15 loaders with the official dfthcsos simulator.

k=1..14: shipped 5x3 block-cut planner + GF(2^8) matching + 57-AND high-address cache + 11-AND monomial
low cache (the shipped 6-AND helper cache needs 8-bit words whose bit7 carries a separable helper; the
real table is 7-bit, so the coded cache is unavailable).
k=0: the shipped architecture compiles ANGLE_0 with a special window plan; its 5x3 planner provably
stalls on the sel=10 batch-0 tensor (span stays ~6 below dim on every screened partition), so batch 0
uses the loxigicck tensor compiler, which shares the same register layout (10 selection + 5x7 word).
"""
import base64, io, json, random, sys, time, zlib
from pathlib import Path
import numpy as np

T0 = time.time()
def log(*a):
    print("[" + ("%.1f" % (time.time() - T0)).rjust(7) + "s]", *a, flush=True)

WORK = Path("/kaggle/working")
TABLE_B85 = "__TABLE__"
SRC_B85 = "__SRC__"
LOXI_SRC = __LOXI__

inp = Path("/kaggle/input")
ver = next(inp.rglob("verify_submission_dqi.py")).parents[1]
sys.path.insert(0, str(ver.parent / "kickmix"))
sys.path.insert(1, str(ver))
import kickmix as km
from dfthcsos import verify as dfv
from dfthcsos.scoreinfra import circuits as dcirc

comp = next(inp.rglob("dfthcsos_source/compiler/parity_recover.py")).parent
log("compiler dir", comp)

(WORK / "sel10_compiler.py").write_bytes(zlib.decompress(base64.b85decode(SRC_B85)))
sys.path.insert(0, str(WORK))
import sel10_compiler as sc
sc.install(str(comp))
W = np.load(io.BytesIO(base64.b85decode(TABLE_B85)), allow_pickle=False)["w"].astype(np.int64)
log("table", W.shape, "max", int(W.max()), "B", sc.B)

def code_audit(W):
    Wc = sc.complete_words(W); B = sc.B
    sep = 0
    for j in range(5):
        t = (((Wc[:, j] >> 7) ^ (Wc[:, j] >> 6)) & 1).reshape(B, 16)
        low = t[0].copy(); high = t[:, 0] ^ t[0, 0]
        if not np.array_equal(t, high[:, None] ^ low[None, :]):
            sep += 1
    return dict(word_max=int(W.max()), uses_bit7=bool(W.max() > 127), nonseparable_helpers=sep)
audit = code_audit(W)
log("helper-code audit", audit)

outdir = WORK / "circuits"; outdir.mkdir(exist_ok=True)
per = [None] * 15

# ---------------- k = 0 : loxigicck tensor compiler ----------------
d = WORK / "loxi"; d.mkdir(exist_ok=True)
for name, txt in LOXI_SRC.items():
    (d / name).write_text(txt)
sys.path.insert(0, str(d))
from milestone_tensor_residual import assemble as loxi_assemble
from milestone_tensor_lookup import emit as loxi_emit
from paired_lookup_geometries import delta_at as loxi_delta

def loxi_best(delta, layer, trials=8):
    AC, slots = delta.shape; width = slots * 7; powers = 1 << np.arange(7)
    planes = ((delta[:, :, None] >> np.arange(7)) & 1).reshape(AC, width)
    rng = random.Random(930253 + layer); best = None; best_circ = None
    for attempt in range(trials):
        wiring = list(range(width))
        if attempt: rng.shuffle(wiring)
        perm = (planes[:, wiring].reshape(AC, slots, 7) * powers).sum(axis=2)
        seed = 31091 + layer if attempt == 0 else rng.randrange(1 << 31)
        high, low, raw, _ = loxi_assemble(perm, seed, 1)
        inv = np.argsort(wiring); terms = []
        for a, b, c, e, mask in raw:
            route = 0
            while mask:
                lb = mask & -mask; route |= 1 << wiring[lb.bit_length() - 1]; mask ^= lb
            terms.append((a, b, c, e, route))
        circ = loxi_emit(high[:, inv], low[:, inv], terms)
        cost = int(circ.operation_statistics().num_toffoli_like)
        if best is None or cost < best:
            best, best_circ = cost, circ
    return best_circ, best

t0 = time.time()
circ0, cost0 = loxi_best(loxi_delta(W, 5, 0), 0, 8)
circ0.to_file(str(outdir / "angle_k_0.kmx"), format="kmx")
per[0] = dict(k=0, compiler="loxigicck-tensor", toffoli_count=cost0,
              num_qubits=int(circ0.num_qubits), seconds=round(time.time() - t0, 1))
log("k= 0 loxi T=%d Q=%d (%.1fs)" % (cost0, int(circ0.num_qubits), time.time() - t0))

# ---------------- k = 1..14 : shipped 4-bit-split planner ----------------
for k in range(1, 15):
    t0 = time.time()
    rep = sc.compile_one(W, k, outdir, time_limit=120, seed=1 + k, coded=False, trials=6, verbose=False)
    per[k] = rep
    log("k=%2d products=%d sum_cuts=%d high=%d low=%d T=%d Q=%d (%.1fs)" % (
        k, rep["product_count"], rep["sum_cuts"], rep["high_cache"], rep["low_cache"],
        rep["toffoli_count"], rep["num_qubits"], time.time() - t0))
static = sum(r["toffoli_count"] for r in per)
log("static T/pass", static, "maxQ", max(r["num_qubits"] for r in per))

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
                    within_cap=bool(costs["angles_within_cap"]) if "angles_within_cap" in costs else None,
                    recovered_words_match=match)
except Exception as exc:
    off_err = repr(exc); log("OFFICIAL SIMULATION ERROR", off_err)

T_pass = official["toffoli_per_pass"] if official else float(static)
T_total = 6042 + 2 * T_pass
summary = dict(shape=[9, 105, 46], rows=int(W.shape[0]), contacts=per,
    static_T_pass=static, official=official, official_error=off_err,
    shots_per_address=8, helper_code_audit=audit,
    hT_sel10=6042, T_total=T_total, v27_T_pass=3305, v27_T_total=13110,
    gate_pass_2650=bool(T_pass <= 2650),
    break_even_lambda_vs_v27=round(46.91426562414372 * 13110.0 / T_total, 3))
json.dump(summary, open(WORK / "sel10_4bitsplit_summary.json", "w"), indent=1)
log("WROTE sel10_4bitsplit_summary.json"); log("DONE")
'''

main = MAIN.replace("__TABLE__", TABLE).replace("__SRC__", SRC).replace("__LOXI__", LOXI)
(EXP / "kernel").mkdir(exist_ok=True)
(EXP / "kernel" / "main.py").write_text(main)
compile(main, "main.py", "exec")
print("main bytes", len(main))
