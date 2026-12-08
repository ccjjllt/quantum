"""Audit ALL T25->T70->T99 (single and multi-target GF(2^24) closing / division) macros in 3fb3bafb:
1. Find every T99 occurrence + exact surrounding token window (-8..+8 tokens) + total Toffoli cost of each macro!
2. Measure exact static liveness (free ancillas!) at entry and peak inside each macro!
3. Dump detailed algebraic structure of 2 representative macros:
   - Single-target closing around 82,326,784 (T25 -> H18 -> T70 -> H12 -> T99 -> H49)
   - Multi-target closing around 82,467,034 (T25 -> H19 -> T73 -> H36 -> T99 -> H24 -> T99 -> H48)
   - Also check the 30x (T25 -> H6 -> T70 -> H13 -> T99 -> H48 -> T31) macro!
4. Check if the T99 / T70 / T25 macros are UNCONDITIONAL and compare exact total Toffolis vs codex's closing317 (317T single / 500T pair)!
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
TMP = Path("/tmp/closing_audit")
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
from dqi import verify_submission_dqi as dqi_ver

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=64)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syn_q_set = {int(str(q)[1:]) for q in syndrome_qubits}
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB})")

# Pass 1: Build complete token stream (CCX_ROUND, HMR_RUN, CCZ, PUSH, POP, CSWAP, R_RUN) with exact live_cnt at start/peak!
FIRST_Q = 82302070
live = [q in syn_q_set for q in range(NQ)]
live_cnt = sum(live)

tokens = []  # [type, count, startL, endL, live_start, live_peak]
cur_type = None
cur_cnt = 0
cur_s = 0
cur_e = 0
cur_lstart = 0
cur_lpeak = 0
cond_depth = 0


def flush():
    global cur_type, cur_cnt, cur_s, cur_e, cur_lstart, cur_lpeak
    if cur_type is not None:
        tokens.append([cur_type, cur_cnt, cur_s, cur_e, cur_lstart, cur_lpeak])
        cur_type = None
        cur_cnt = 0


def push_tok(tt, L, lcnt):
    global cur_type, cur_cnt, cur_s, cur_e, cur_lstart, cur_lpeak
    if cur_type == tt and tt in ("T", "H", "R"):
        cur_cnt += 1
        cur_e = L
        if lcnt > cur_lpeak:
            cur_lpeak = lcnt
    else:
        flush()
        cur_type = tt
        cur_cnt = 1
        cur_s = L
        cur_e = L
        cur_lstart = lcnt
        cur_lpeak = lcnt


with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < FIRST_Q:
            continue
        p = raw.split()
        if not p:
            continue
        op = p[0]
        if op == "CX" and len(p) == 3 and cond_depth == 0:
            c, t = int(p[1][1:]), int(p[2][1:])
            if not live[c]: live[c] = True; live_cnt += 1
            if not live[t]: live[t] = True; live_cnt += 1
            if cur_type == "T" and live_cnt > cur_lpeak:
                cur_lpeak = live_cnt
            continue

        has_if = (len(p) >= 2 and p[-2] == "if")
        p_core = p[:-2] if has_if else p
        is_cond = (cond_depth > 0) or has_if

        if op == "PUSH_CONDITION":
            if cond_depth == 0:
                flush()
                tokens.append(["PUSH", p[-1], L, L, live_cnt, live_cnt])
            cond_depth += 1
            continue
        if op == "POP_CONDITION":
            if cond_depth > 0:
                cond_depth -= 1
                if cond_depth == 0:
                    flush()
                    tokens.append(["POP", 0, L, L, live_cnt, live_cnt])
            continue

        qs = []
        if op in ("CX", "CZ", "SWAP"):
            qs = [int(p_core[1][1:]), int(p_core[2][1:])]
        elif op in ("CCX", "CCZ", "CSWAP"):
            qs = [int(p_core[1][1:]), int(p_core[2][1:]), int(p_core[3][1:])]
        elif op in ("X", "Z", "HMR", "R"):
            qs = [int(p_core[1][1:])]

        if op in ("HMR", "R") and not is_cond:
            q = qs[0]
            if live[q]: live[q] = False; live_cnt -= 1
        else:
            for q in qs:
                if not live[q]: live[q] = True; live_cnt += 1

        if cond_depth > 0:
            # Count Toffolis inside top-level conditional block on the PUSH token? Keep simple: skip inside cond
            continue

        if op == "CCX" and not has_if:
            push_tok("T", L, live_cnt)
        elif op == "HMR" and not has_if:
            push_tok("H", L, live_cnt)
        elif op == "R" and not has_if:
            push_tok("R", L, live_cnt)
        elif op in ("CCZ", "CSWAP"):
            flush()
            tokens.append([op, 1, L, L, live_cnt, live_cnt])

flush()
log(f"Built {len(tokens)} top-level tokens.")

# Collapse R runs (they're just resets after HMR or bit clears) for pattern matching!
clean_toks = [t for t in tokens if t[0] != "R"]

# Find EVERY T25 occurrence and inspect the next 15 clean tokens!
t25_macros = []
for i, tok in enumerate(clean_toks):
    if tok[0] == "T" and tok[1] == 25:
        win = clean_toks[max(0, i - 6) : min(len(clean_toks), i + 16)]
        # Also compute total T in [i-2 .. i+8]
        t_list = [(w[0], w[1], w[4], w[5]) for w in win]
        t25_macros.append({
            "idx": i,
            "line": tok[2],
            "live_at_t25": tok[4],
            "min_live_nearby": min(w[4] for w in win),
            "max_live_nearby": max(w[5] for w in win),
            "win_compact": [(w[0], w[1]) for w in win],
            "win_full": win,
        })

log(f"Found {len(t25_macros)} T25 occurrences!")
# Group by signature of clean_toks[i : i+8] (excluding PUSH/POP bit names)
sigs = collections.Counter()
sig_examples = {}
for m in t25_macros:
    i = m["idx"]
    seg = clean_toks[i : min(len(clean_toks), i + 10)]
    sig = tuple((w[0], w[1] if w[0] in ("T", "H") else 0) for w in seg)
    sigs[sig] += 1
    if sig not in sig_examples:
        sig_examples[sig] = m

log("Top 20 T25-anchored macro signatures:")
top_t25_sigs = []
for sig, cnt in sigs.most_common(20):
    ex = sig_examples[sig]
    t_sum = sum(v for k, v in sig if k == "T")
    log(f"  {cnt:3d}x (T_in_10tok={t_sum:3d}, live@{ex['line']}={ex['live_at_t25']}, peak={ex['max_live_nearby']}): {list(sig)}")
    top_t25_sigs.append({
        "count": cnt,
        "T_in_10tok": t_sum,
        "example_line": ex["line"],
        "example_live": ex["live_at_t25"],
        "example_peak": ex["max_live_nearby"],
        "sig": [list(x) for x in sig],
        "full_context": ex["win_full"],
    })

# Also find EVERY T99 NOT within 10 tokens of a T25!
t25_idx_set = set()
for m in t25_macros:
    for j in range(m["idx"], min(len(clean_toks), m["idx"] + 12)):
        t25_idx_set.add(j)

other_t99_sigs = collections.Counter()
other_t99_ex = {}
for i, tok in enumerate(clean_toks):
    if tok[0] == "T" and tok[1] == 99 and i not in t25_idx_set:
        seg = clean_toks[max(0, i - 4) : min(len(clean_toks), i + 6)]
        sig = tuple((w[0], w[1] if w[0] in ("T", "H") else 0) for w in seg)
        other_t99_sigs[sig] += 1
        if sig not in other_t99_ex:
            other_t99_ex[sig] = (tok[2], tok[4], max(w[5] for w in seg), seg)

log("Top 15 NON-T25 T99 contexts:")
other_t99_list = []
for sig, cnt in other_t99_sigs.most_common(15):
    ln, lv, pk, seg = other_t99_ex[sig]
    log(f"  {cnt:3d}x (live@{ln}={lv}, peak={pk}): {list(sig)}")
    other_t99_list.append({"count": cnt, "line": ln, "live": lv, "peak": pk, "sig": [list(x) for x in sig], "seg": seg})

# Also check EVERY T15 (GF(64) mult = 303 occurrences!) context to see how T15 + T25 + T70 + T99 assemble!
t15_sigs = collections.Counter()
for i, tok in enumerate(clean_toks):
    if tok[0] == "T" and tok[1] == 15:
        seg = clean_toks[max(0, i - 3) : min(len(clean_toks), i + 5)]
        sig = tuple((w[0], w[1] if w[0] in ("T", "H") else 0) for w in seg)
        t15_sigs[sig] += 1
log("Top 12 T15 contexts:")
for sig, cnt in t15_sigs.most_common(12):
    log(f"  {cnt:3d}x : {list(sig)}")

report = {
    "total_clean_tokens": len(clean_toks),
    "total_t25": len(t25_macros),
    "top_t25_sigs": top_t25_sigs,
    "other_t99_sigs": other_t99_list,
    "top_t15_sigs": [[cnt, [list(x) for x in sig]] for sig, cnt in t15_sigs.most_common(20)],
}
(WORK / "closing_audit_report.json").write_text(json.dumps(report, indent=2))
log("Saved closing_audit_report.json! ALL DONE!")
