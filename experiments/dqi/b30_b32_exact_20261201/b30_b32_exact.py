"""Exact algebraic & live-state dissection of the 4 giant pure-weight HMR blocks:
  B18 (423T = 205 T/shot, I[k in {28,30}])
  B23 (423T = 209 T/shot, I[k in {24,26}])
  B30 (819T = 402 T/shot, I[k in {18,20,22}])
  B32 (421T = 205 T/shot, I[k in {18,20}])
Goals:
1. Extract exact symbolic bilinear/depth structure of EVERY CCX_ROUND inside B18, B23, B30, B32
   (especially B30's 297T + 204T + 90T + 99T + 99T and B32's 303T + 87T!).
2. Simulate 32 shots/weight for k=18..35 (576 shots) with b_block FORCED=1? Better: run natural HMR
   (with 576 shots, ~288 shots enter each block, ~16 shots per weight k=18..35!) and snapshot ALL 900 qubits
   at EVERY internal round boundary of B30 and B32 (after 297T, after 204T, after zero-test, after 90T, etc.)
   so we see EXACTLY what intermediate 24-bit words W_1, W_2 are computed and which weights make them zero!
3. Also dump the 2,000 lines BEFORE B30 and B32 (skipping CXs, keeping CCX/CCZ/HMR/SWAP/PUSH/POP)
   so we see how q837 and q78 were last used before HMR!
"""
import collections
import gc
import glob
import json
import lzma
import shutil
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/b30_b32")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers")]
import kickmix as km
import numpy as np
from dqi import verify_submission_dqi as dqi_ver

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=576)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
all_q_arr = km.array([km.q(k) for k in range(NQ)])
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB})")

# 1. Exact static algebraic extraction of the CCX rounds inside B18, B23, B30, B32!
TARGET_ROUNDS = [
    ("B18_R303", 115980237, 115993089),
    ("B18_R90",  115993345, 116008135),
    ("B23_R303", 117323921, 117336461),
    ("B23_R89",  117336717, 117351172),
    ("B30_R297", 122458099, 122470620),
    ("B30_R204", 122470646, 122509865),
    ("B30_R90",  122510134, 122545174),
    ("B30_R99a", 122545180, 122550245),
    ("B30_R99b", 122550271, 122585844),
    ("B32_R303", 123233360, 123245744),
    ("B32_R87",  123246000, 123260277),
]
# Also extract non-CX ops in the 6,000 lines BEFORE B18, B23, B30, B32, and FULL zero-test lines inside B30 & B32!
PRE_WINDOWS = {
    "pre_B18": (115974000, 115980236),
    "pre_B23": (117318000, 117323920),
    "pre_B30": (122452000, 122458098),
    "pre_B32": (123227000, 123233359),
}
ZT_WINDOWS = {
    "zt_B30": (122509860, 122510120),
    "zt_B32": (123245740, 123245990),
    "zt_B18": (115993085, 115993335),
}

round_ops = {name: [] for name, _, _ in TARGET_ROUNDS}
pre_noncx = {name: [] for name in PRE_WINDOWS}
zt_ops = {name: [] for name in ZT_WINDOWS}

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 115974000:
            continue
        if L > 123261000:
            break
        for name, s, e in TARGET_ROUNDS:
            if s <= L <= e:
                round_ops[name].append((L, raw.strip()))
        for name, (s, e) in PRE_WINDOWS.items():
            if s <= L <= e:
                st = raw.strip()
                op = st.split()[0] if st else ""
                if op not in ("CX", "BIT_STORE0", "BIT_INVERT"):
                    pre_noncx[name].append((L, st))
        for name, (s, e) in ZT_WINDOWS.items():
            if s <= L <= e:
                zt_ops[name].append((L, raw.strip()))


def analyze_subround(name, ops):
    # Track exact linear+product state! If depth > 1 (nl > 0), break into layers by depth!
    # Also check how many ops are conditional (if b...)!
    cond_ops = collections.Counter()
    st = {}
    def get_v(q):
        v = st.get(q)
        if v is None:
            v = 1 << (q + 1)
            st[q] = v
        return v

    LIN_MASK = (1 << (NQ + 1)) - 1
    ccx_info = []
    depth_of_prod = []
    # Track depth of each wire (0 = initial linear, d = max(depth(c1), depth(c2)) + 1)
    w_depth = collections.defaultdict(int)
    in_cond = 0
    for L, s in ops:
        p = s.split()
        if not p:
            continue
        op = p[0]
        if op == "PUSH_CONDITION":
            in_cond += 1; continue
        if op == "POP_CONDITION":
            if in_cond > 0: in_cond -= 1
            continue
        has_if = (len(p) >= 2 and p[-2] == "if")
        if in_cond > 0 or has_if:
            cond_ops[op] += 1
            continue
        if op == "CX":
            c, t = int(p[1][1:]), int(p[2][1:])
            st[t] = get_v(t) ^ get_v(c)
            w_depth[t] = max(w_depth[t], w_depth[c])
        elif op == "X":
            q = int(p[1][1:])
            st[q] = get_v(q) ^ 1
        elif op == "SWAP":
            q1, q2 = int(p[1][1:]), int(p[2][1:])
            st[q1], st[q2] = get_v(q2), get_v(q1)
            w_depth[q1], w_depth[q2] = w_depth[q2], w_depth[q1]
        elif op == "CCX":
            c1, c2, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            v1, v2 = get_v(c1), get_v(c2)
            d = max(w_depth[c1], w_depth[c2]) + 1
            k = len(ccx_info)
            ccx_info.append((L, c1, c2, t, v1, v2, d))
            depth_of_prod.append(d)
            st[t] = get_v(t) ^ (1 << (NQ + 1 + k))
            w_depth[t] = max(w_depth[t], d)

    # Check output masks & depth histogram
    d_hist = collections.Counter(depth_of_prod)
    # Count which output qubits receive nonlinear products
    out_qs = sorted(q for q, v in st.items() if (v >> (NQ + 1)) != 0)
    # Also count linear input rank for depth-1 CCXs!
    d1_L = [v1 & LIN_MASK for _, _, _, _, v1, _, d in ccx_info if d == 1]
    d1_R = [v2 & LIN_MASK for _, _, _, _, _, v2, d in ccx_info if d == 1]
    def rk(vecs):
        piv = {}
        for v in vecs:
            vv = v
            while vv:
                msb = vv.bit_length() - 1
                if msb in piv: vv ^= piv[msb]
                else: piv[msb] = vv; break
        return len(piv)

    # For depth-1 CCXs, group by output connected components!
    out_masks = [0] * len(ccx_info)
    for q, v in st.items():
        pb = v >> (NQ + 1)
        while pb:
            lsb = pb & -pb
            k = lsb.bit_length() - 1
            out_masks[k] |= (1 << q)
            pb ^= lsb
    # Check distinct out_masks & distinct L/R masks for depth-1
    res = {
        "name": name,
        "num_ops": len(ops),
        "ccx": len(ccx_info),
        "cond_ops": dict(cond_ops),
        "depth_hist": dict(sorted(d_hist.items())),
        "d1_rkL": rk(d1_L),
        "d1_rkR": rk(d1_R),
        "d1_rkIn": rk(d1_L + d1_R),
        "out_qs_count": len(out_qs),
        "out_qs": out_qs,
        "dead_prods": sum(1 for m in out_masks if m == 0),
    }
    log(f"  {name:10s}: ccx={res['ccx']:3d} depth={res['depth_hist']} d1(L={res['d1_rkL']},R={res['d1_rkR']},In={res['d1_rkIn']}) out_qs={res['out_qs_count']} dead_prods={res['dead_prods']} cond={res['cond_ops']}")
    return res


sub_summaries = {name: analyze_subround(name, round_ops[name]) for name, _, _ in TARGET_ROUNDS}

# 2. LIVE SIMULATION (576 shots: 32 per weight k=18..35) WITH B30 & B32 INTERNAL CUTS!
#    Wait: inside B30/B32/B18/B23, only shots where b_block == 1 enter!
#    For 32 shots/weight, ~16 shots/weight enter! That's PLENTY to tell 0/16 vs 8/16 (random) for EVERY qubit!
WEIGHTS = list(range(18, 36))
PER_W = 32
N_SHOTS = len(WEIGHTS) * PER_W  # 576 (multiple of 64 = 9 words!)

tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261202)
max_value = (1 << tables.degree) - 1
rows_exp = np.arange(1, spec.n + 1, dtype=np.int64)[:, None]

weights_arr = np.repeat(WEIGHTS, PER_W).astype(np.int64)
mbuc = rng.integers(0, max_value, size=(N_SHOTS, spec.m), endpoint=True, dtype=np.int64)
syndromes = np.zeros((N_SHOTS, spec.n), dtype=np.int64)
for shot in range(N_SHOTS):
    k = int(weights_arr[shot])
    pos = rng.choice(spec.m, size=k, replace=False)
    vals = rng.integers(1, max_value, size=k, endpoint=True, dtype=np.int64)
    exps = (tables.log[vals][None, :] + rows_exp * pos[None, :]) % tables.order
    syndromes[shot] = np.bitwise_xor.reduce(tables.antilog[exps], axis=1)

input_syndromes = np.ascontiguousarray(dqi_ver.to_bits(syndromes, spec.degree))
input_mbuc = np.ascontiguousarray(dqi_ver.to_bits(mbuc, spec.degree))

# Cut points INSIDE B18, B23, B30, B32!
# NOTE: sim.do(seg) requires PUSH_CONDITION / POP_CONDITION to be balanced inside each segment!
# So to snapshot INSIDE a PUSH_CONDITION if b_block block, we simply close with POP_CONDITION at the end of seg
# and reopen with PUSH_CONDITION if b_block at the start of the next seg!! (Purely syntactic split of the same block!)
LIVE_CUTS = [
    (115980236, "B18_entry", None),
    (115993089, "B18_after_R303", "b49185"),
    (116019598, "B18_exit", None),
    (117323920, "B23_entry", None),
    (117336461, "B23_after_R303", "b49227"),
    (117362467, "B23_exit", None),
    (122458098, "B30_entry", None),
    (122470620, "B30_after_R297", "b49186"),
    (122509865, "B30_after_R204", "b49186"),
    (122510109, "B30_after_ZT", "b49186"),
    (122545174, "B30_after_R90", "b49186"),
    (122550245, "B30_after_R99a", "b49186"),
    (122585844, "B30_after_R99b", "b49186"),
    (122617129, "B30_exit", None),
    (123233359, "B32_entry", None),
    (123245744, "B32_after_R303", "b49183"),
    (123271381, "B32_exit", None),
]
cut_dict = {L: (lbl, cbit) for L, lbl, cbit in LIVE_CUTS}
cut_lines = sorted(cut_dict.keys())

reg_lines = []
with open(kmx_3fb) as f:
    for line in f:
        if line.startswith("APPEND_TO_REGISTER") or line.startswith("REGISTER"):
            reg_lines.append(line)
        elif reg_lines:
            break
reg_kmx = TMP / "regs.kmx"
reg_kmx.write_text("".join(reg_lines))
reg_circ = km.Circuit.from_file(str(reg_kmx), format="kmx")

sim = km.Simulator(batch_size=N_SHOTS, debug_print=False, counting_operations=False, seed=20261202)
sim.use_same_registers_as(reg_circ)
sim.write_across_shots(syndrome_array, input_syndromes)
sim.write_across_shots(mbuc_array, input_mbuc)
del reg_circ
gc.collect()

seg_path = TMP / "seg.kmx"
cut_ptr = 0
next_cut = cut_lines[0]
active_open_cond = None
live_snap_reports = {}

log(f"Running {N_SHOTS}-shot live probe across {len(cut_lines)} internal cuts of B18/B23/B30/B32 ...")
out_f = seg_path.open("w")
with open(kmx_3fb) as f:
    for L, line in enumerate(f):
        if L == next_cut:
            lbl, cbit = cut_dict[L]
            if cbit is not None:
                out_f.write("POP_CONDITION\n")
            out_f.close()
            c = km.Circuit.from_file(str(seg_path), format="kmx")
            sim.do(c)
            del c
            gc.collect()

            cur_q = sim.read_across_shots(all_q_arr)  # (900, 576)
            # If inside conditional block, filter shots where cbit == 1!
            if cbit is not None:
                b_idx = int(cbit[1:])
                b_vec = sim.read_across_shots(km.array([km.b(b_idx)]))[0]
            else:
                b_vec = np.ones(N_SHOTS, dtype=bool)

            # Find all qubits whose zero-pattern on b_vec==1 shots depends on k!
            # Group by zero-on-k tuple!
            pats = collections.defaultdict(list)
            for q in range(NQ):
                z_ks = []
                any_nz = False
                for idx_w, w in enumerate(WEIGHTS):
                    sl = slice(idx_w * PER_W, (idx_w + 1) * PER_W)
                    vals_w = cur_q[q, sl][b_vec[sl]]
                    if vals_w.any():
                        any_nz = True
                    else:
                        z_ks.append(w)
                if any_nz and len(z_ks) > 0:
                    pats[tuple(z_ks)].append(q)
            live_snap_reports[lbl] = {
                "line": L,
                "cond_bit": cbit,
                "active_shots": int(b_vec.sum()),
                "zero_patterns": [
                    {"zero_on": list(zk), "count": len(qs), "qs": qs[:30]}
                    for zk, qs in sorted(pats.items(), key=lambda x: (-len(x[1]), x[0]))
                ],
            }
            # Print any pattern whose zero_on matches {18,20,22} or {18,20} or {24,26} or {28,30} or {22}!
            log(f"  Cut {lbl:16s} @{L} (active={int(b_vec.sum())}): {len(pats)} zero-patterns")
            for zk, qs in sorted(pats.items(), key=lambda x: (-len(x[1]), x[0]))[:10]:
                log(f"    zero_on={list(zk)} -> {len(qs)} qs {qs[:12]}")

            cut_ptr += 1
            if cut_ptr >= len(cut_lines):
                break
            next_cut = cut_lines[cut_ptr]
            out_f = seg_path.open("w")
            if cbit is not None:
                out_f.write(f"PUSH_CONDITION if {cbit}\n")
        if L > 60000 or not (line.startswith("APPEND_TO_REGISTER") or line.startswith("REGISTER")):
            out_f.write(line)

out_f.close()

report = {
    "subround_summaries": sub_summaries,
    "live_snap_reports": live_snap_reports,
    "pre_noncx": {k: v[-80:] for k, v in pre_noncx.items()},
    "zt_ops": zt_ops,
}
(WORK / "b30_b32_exact_report.json").write_text(json.dumps(report, indent=2))
log("Saved b30_b32_exact_report.json! ALL DONE!")
