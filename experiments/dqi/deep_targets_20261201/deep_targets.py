"""Inspect the 3 biggest DQI targets in 3fb3bafb:
1. Top HMR conditional blocks (origin of cond bit, firing rate via live sim, pure phase-repair test).
2. Giant k*42 unconditional CCX rounds (exact CNOT-propagated logical input/output register graph!).
3. Exact CCZ-hit blocks (b49305, b49678) and T99/T70/T25 closing anatomy.
"""
import collections
import gc
import glob
import json
import lzma
import random
import shutil
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/deep_targets")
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
circ.to_file(str(kmx_3fb), format="kmx")
NQ, NB = circ.num_qubits, circ.num_bits
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB})")

# Target conditional blocks from anatomy scan (line numbers are 0-based lines in kmx)
TARGET_BLOCKS = [
    ("b49186_819T", 122458098, 122617128, "b49186"),
    ("b49185_423T", 115980236, 116019597, "b49185"),
    ("b49227_423T", 117323920, 117362466, "b49227"),
    ("b49183_421T", 123233359, 123271380, "b49183"),
    ("b49385_160T", 114947344, 114948860, "b49385"),
    ("b50189_160T", 115110099, 115111453, "b50189"),
    ("b49504_99T",  123934755, 123940275, "b49504"),
    ("b50893_54T",  114716642, 114718279, "b50893"),
    ("b49293_42T",  123919565, 123923368, "b49293"),
    ("b49245_27T",  115478715, 115479850, "b49245"),
    ("b50742_14T",  114655126, 114655374, "b50742"),
    ("b50128_12T",  114416338, 114416560, "b50128"),
    ("ccz_b49305",  104826800, 104833500, "b49305"),
    ("ccz_b49678",  104882500, 104886500, "b49678"),
]
TARGET_BITS = {b for _, _, _, b in TARGET_BLOCKS}

# Track ALL writes to TARGET_BITS before their target block start, PLUS capture block ops for pure-phase check!
bit_writes = collections.defaultdict(list)
block_ops = {name: [] for name, _, _, _ in TARGET_BLOCKS}
block_by_start = [(st, en, name, bit) for name, st, en, bit in TARGET_BLOCKS]

# Also detect ALL CCX rounds with >= 500 CCX (giant k*42 rounds!) AND capture their exact ops (first 15 giant rounds!)
# Plus capture the first 2500 lines after first quantum op (to inspect T25->T70->T99 closing pattern!)
giant_rounds = []
cur_r = None
first_q_line = None
first_q_sample = []

# Wait: also locate the 4026 MBUC blocks to check their EXACT structure (first 5 MBUC blocks!)
mbuc_sample = []

log("Pass 1: Scanning 3fb3bafb.kmx for target blocks, bit origins, and giant k*42 rounds ...")
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        s = raw.strip()
        if not s:
            continue
        # Fast skip classical prefix lines (before 82,000,000) unless writing target bits
        if L < 82000000:
            continue
        p = s.split()
        op = p[0]

        if first_q_line is None and op in ("X", "CX", "CCX", "Z", "CZ", "CCZ", "HMR", "SWAP", "CSWAP"):
            first_q_line = L
        if first_q_line is not None and L < first_q_line + 12000:
            if len(first_q_sample) < 300 or op in ("CCX", "CCZ", "HMR", "PUSH_CONDITION", "POP_CONDITION"):
                if len(first_q_sample) < 1200:
                    first_q_sample.append((L, s))

        # Capture MBUC sample around 99,791,780..99,793,300
        if 99791750 <= L <= 99793300 and len(mbuc_sample) < 600:
            mbuc_sample.append((L, s))

        # Record writes to TARGET_BITS
        if op == "HMR" and len(p) >= 3 and p[2] in TARGET_BITS:
            bit_writes[p[2]].append((L, s))
        elif op in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT") and len(p) >= 2 and p[1] in TARGET_BITS:
            bit_writes[p[1]].append((L, s))

        # Record target block lines
        for st, en, name, _ in block_by_start:
            if st <= L <= en:
                block_ops[name].append((L, s))

        # Track giant unconditional CCX rounds (break on HMR, R, PUSH_CONDITION, POP_CONDITION, CSWAP, inline if)
        if op in ("HMR", "R", "PUSH_CONDITION", "POP_CONDITION", "CSWAP") or (len(p) >= 3 and p[-2] == "if"):
            if cur_r is not None:
                if cur_r["ccx"] >= 420:
                    giant_rounds.append(cur_r)
                cur_r = None
            continue
        if op == "CCX":
            a, b, t = p[1], p[2], p[3]
            if cur_r is not None:
                if a in cur_r["tgts"] or b in cur_r["tgts"] or t in cur_r["ctrls"] or L - cur_r["end"] > 2000:
                    if cur_r["ccx"] >= 420:
                        giant_rounds.append(cur_r)
                    cur_r = None
            if cur_r is None:
                cur_r = {"start": L, "end": L, "ccx": 0, "ctrls": set(), "tgts": set()}
            cur_r["end"] = L
            cur_r["ccx"] += 1
            cur_r["ctrls"].add(a)
            cur_r["ctrls"].add(b)
            cur_r["tgts"].add(t)

if cur_r is not None and cur_r["ccx"] >= 420:
    giant_rounds.append(cur_r)

log(f"Found {len(giant_rounds)} giant CCX rounds (>= 420 CCX), total CCX = {sum(r['ccx'] for r in giant_rounds):,}")

# ==============================================================================
# PART 1: Analyze target conditional blocks (pure phase-repair? + bit origins!)
# ==============================================================================
block_analysis = {}
for name, st, en, bit in TARGET_BLOCKS:
    ops = block_ops[name]
    # Check bit writes BEFORE st
    prev_writes = [w for w in bit_writes[bit] if w[0] < st][-10:]
    # Check if block is PURE PHASE-REPAIR by simulating the block's X/CX/CCX/SWAP/HMR on 64 random 900-bit states!
    # Wait: if the block has inner PUSH_CONDITION on HMR bits measured INSIDE the block, we simulate them too!
    rng = np.random.default_rng(12345)
    state0 = rng.integers(0, 2, size=(NQ, 64), dtype=np.uint8)
    state = state0.copy()
    bits_sim = {}
    cstack = []
    # Force outer condition = 1 (we want to know what the block does WHEN IT FIRES!)
    op_hist = collections.Counter()
    inner_hmrs = 0
    touched_qs = set()
    # Skip the outer PUSH_CONDITION and POP_CONDITION if present
    start_i = 1 if ops and ops[0][1].startswith("PUSH_CONDITION") else 0
    end_i = len(ops) - 1 if ops and ops[-1][1].startswith("POP_CONDITION") else len(ops)
    for _, s in ops[start_i:end_i]:
        p = s.split()
        op = p[0]
        op_hist[op] += 1
        if op == "PUSH_CONDITION":
            cb = p[-1]
            neg = cb.startswith("!")
            bn = cb.lstrip("!")
            val = bits_sim.get(bn, np.zeros(64, dtype=np.uint8))
            cstack.append((1 - val) if neg else val)
            continue
        if op == "POP_CONDITION":
            if cstack:
                cstack.pop()
            continue
        if op in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT"):
            bn = p[1]
            inline_m = np.ones(64, dtype=np.uint8)
            for m in cstack:
                inline_m = inline_m & m
            if len(p) >= 3 and p[-2] == "if":
                cb = p[-1]
                neg = cb.startswith("!")
                v = bits_sim.get(cb.lstrip("!"), np.zeros(64, dtype=np.uint8))
                inline_m = inline_m & ((1 - v) if neg else v)
            cur = bits_sim.get(bn, np.zeros(64, dtype=np.uint8)).copy()
            if op == "BIT_STORE0":
                cur = np.where(inline_m, 0, cur)
            elif op == "BIT_STORE1":
                cur = np.where(inline_m, 1, cur)
            elif op == "BIT_INVERT":
                cur = cur ^ inline_m
            bits_sim[bn] = cur
            continue
        mask = np.ones(64, dtype=np.uint8)
        for m in cstack:
            mask = mask & m
        if len(p) >= 3 and p[-2] == "if":
            cb = p[-1]
            neg = cb.startswith("!")
            v = bits_sim.get(cb.lstrip("!"), np.zeros(64, dtype=np.uint8))
            mask = mask & ((1 - v) if neg else v)
            p = p[:-2]
        qs = [int(t[1:]) for t in p[1:] if t[0] == "q"]
        touched_qs.update(qs)
        if op == "X":
            state[qs[0]] ^= mask
        elif op == "CX":
            state[qs[1]] ^= (state[qs[0]] & mask)
        elif op == "CCX":
            state[qs[2]] ^= (state[qs[0]] & state[qs[1]] & mask)
        elif op == "SWAP":
            a, b = qs
            diff = (state[a] ^ state[b]) & mask
            state[a] ^= diff
            state[b] ^= diff
        elif op == "HMR":
            inner_hmrs += 1
            bn = p[2]
            bits_sim[bn] = rng.integers(0, 2, size=64, dtype=np.uint8)
            state[qs[0]] = np.where(mask, 0, state[qs[0]])
        elif op == "R":
            state[qs[0]] = np.where(mask, 0, state[qs[0]])

    changed_qs = [int(q) for q in range(NQ) if np.any(state[q] != state0[q])]
    block_analysis[name] = {
        "range": [st, en],
        "bit": bit,
        "num_ops": len(ops),
        "op_hist": dict(op_hist),
        "inner_hmrs": inner_hmrs,
        "touched_qubits_count": len(touched_qs),
        "changed_qubits_count": len(changed_qs),
        "changed_qubits_sample": changed_qs[:20],
        "is_pure_phase_on_64_rand": len(changed_qs) == 0,
        "prev_writes_to_bit": prev_writes,
        "head_ops": [s for _, s in ops[:25]],
        "tail_ops": [s for _, s in ops[-20:]],
    }
    log(f"Block {name:14s}: ops={len(ops):6d}, CCX={op_hist['CCX']:3d}, CCZ={op_hist['CCZ']:3d}, "
        f"changed_q={len(changed_qs):3d}, inner_hmr={inner_hmrs:2d}, prev_writes={prev_writes[-2:]}")

# ==============================================================================
# PART 2: Measure EXACT live firing rates of TARGET_BITS on 256 shots!
# Strategy: build a tiny patched circuit or inspect where each bit is last written before block!
# Wait: even cleaner — if prev_writes[-1] is "HMR qX bY", then P(bY=1) is EXACTLY 0.500!
# If prev_writes[-1] is BIT_*, we trace back its dependencies in kmx!
# Let's trace ALL dependencies of any non-HMR target bits!
# ==============================================================================
non_hmr_bits = {}
for name, info in block_analysis.items():
    pw = info["prev_writes_to_bit"]
    if pw and not pw[-1][1].startswith("HMR"):
        non_hmr_bits[name] = (info["bit"], pw[-1][0], pw[-1][1])
log("Non-direct-HMR target bits:", non_hmr_bits)

# Capture 80 lines BEFORE each non-direct-HMR write so we see EXACTLY how that bit is computed!
bit_context = {}
if non_hmr_bits:
    ranges_ctx = [(name, line_no - 120, line_no + 5) for name, (_, line_no, _) in non_hmr_bits.items()]
    for name, _, _ in ranges_ctx:
        bit_context[name] = []
    with open(kmx_3fb) as f:
        for L, raw in enumerate(f):
            if L < 82000000:
                continue
            for name, lo, hi in ranges_ctx:
                if lo <= L <= hi:
                    bit_context[name].append((L, raw.strip()))

# ==============================================================================
# PART 3: Exact CNOT-propagated algebraic recovery of TOP 12 GIANT k*42 ROUNDS!
# ==============================================================================
# Pick diverse giant rounds: largest (2940), 1470, 1428, 1260, two 1134, 966, 672, 588
giant_sorted = sorted(giant_rounds, key=lambda r: (-r["ccx"], r["start"]))
pick_giants = []
seen_sz = collections.Counter()
for r in giant_sorted:
    if seen_sz[r["ccx"]] < 2 and len(pick_giants) < 12:
        pick_giants.append(r)
        seen_sz[r["ccx"]] += 1

log("Inspecting", len(pick_giants), "giant k*42 rounds:", [(r["ccx"], r["start"], r["end"]) for r in pick_giants])
giant_lines = {i: [] for i in range(len(pick_giants))}
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 82000000:
            continue
        for i, r in enumerate(pick_giants):
            if r["start"] - 200 <= L <= r["end"] + 200:
                giant_lines[i].append((L, raw.strip()))

giant_reports = []
for i, r in enumerate(pick_giants):
    lines = giant_lines[i]
    # Track exact linear state of every qubit relative to round entry (start - 200) using bitmasks!
    # A qubit q starts with basis vector {q} (as a Python int bitmask 1 << q)!
    # When CX a b executes: basis[b] ^= basis[a].
    # When CCX a b t executes: record (basis[a], basis[b], t)!
    # WAIT: if CCX writes into t, then t's basis gets a nonlinear term; track target-output basis separately!
    # Even simpler: maintain basis_in[q] for wires NOT yet written by CCX, AND output_map[t_wire] = set of original wires it gets XORed into after the CCX!
    # Actually: in emit_product, a CCX is surrounded by setup CXs and uncompute CXs (target -> dests, src -> pivot).
    # Let's track the FULL linear state backward for targets? No, forward is EXACT for inputs because inputs are never written by CCX inside a single bilinear round!
    # And for outputs: track linear state forward on target wires too — each CCX creates a fresh nonlinear token `p_k` XORed into `t`, and later CXs distribute `p_k` to physical output wires!
    # At the end of the round (`r["end"] + 200`), inspect which physical wires hold each `p_k`!
    # Trim to exact CX-envelope around [r["start"], r["end"]] (no leakage from earlier/later CCX/HMR/COND!)
    lo_idx = 0
    hi_idx = len(lines)
    for idx_l, (L, s) in enumerate(lines):
        if L < r["start"]:
            op0 = s.split()[0] if s.split() else ""
            if op0 in ("CCX", "CCZ", "CSWAP", "HMR", "R", "PUSH_CONDITION", "POP_CONDITION") or " if " in s:
                lo_idx = idx_l + 1
        elif L > r["end"]:
            op0 = s.split()[0] if s.split() else ""
            if op0 in ("CCX", "CCZ", "CSWAP", "HMR", "R", "PUSH_CONDITION", "POP_CONDITION") or " if " in s:
                hi_idx = idx_l
                break
    lines = lines[lo_idx:hi_idx]
    lin_state = {q: (1 << q) for q in range(NQ)}
    nl_state = [0] * NQ  # bitmask of CCX indices (1 << k) held on qubit q!
    ccx_records = []  # (lhs_in_mask, rhs_in_mask, has_nl, line)
    for L, s in lines:
        p = s.split()
        if not p:
            continue
        op = p[0]
        if op == "CX" and len(p) == 3:
            a, b = int(p[1][1:]), int(p[2][1:])
            lin_state[b] ^= lin_state[a]
            nl_state[b] ^= nl_state[a]
        elif op == "SWAP" and len(p) == 3:
            a, b = int(p[1][1:]), int(p[2][1:])
            lin_state[a], lin_state[b] = lin_state[b], lin_state[a]
            nl_state[a], nl_state[b] = nl_state[b], nl_state[a]
        elif op == "CCX" and len(p) == 4 and r["start"] <= L <= r["end"]:
            a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            k = len(ccx_records)
            ccx_records.append((lin_state[a], lin_state[b], nl_state[a] != 0 or nl_state[b] != 0, L))
            nl_state[t] ^= (1 << k)

    # Reconstruct output mask for each CCX k (which physical qubits contain bit k at r["end"]+200)
    out_masks = [0] * len(ccx_records)
    for q in range(NQ):
        m = nl_state[q]
        while m:
            lsb = m & -m
            k = lsb.bit_length() - 1
            out_masks[k] |= (1 << q)
            m ^= lsb

    # Analyze the recovered bilinear tensor!
    # 1. Total distinct input wires (union of all lhs_mask | rhs_mask)
    all_in_union = 0
    all_lhs_union = 0
    all_rhs_union = 0
    all_out_union = 0
    # Group CCXs into chunks of 42 (if ccx % 42 == 0) and inspect each 42-CCX chunk's input & output wire sets!
    chunks = []
    if len(ccx_records) % 42 == 0:
        for c_i in range(len(ccx_records) // 42):
            sub_l = 0
            sub_r = 0
            sub_o = 0
            for k in range(c_i * 42, (c_i + 1) * 42):
                lm, rm, _, _ = ccx_records[k]
                sub_l |= lm
                sub_r |= rm
                sub_o |= out_masks[k]
            chunks.append((sub_l, sub_r, sub_o))
    for k, (lm, rm, has_nl, _) in enumerate(ccx_records):
        all_in_union |= (lm | rm)
        all_lhs_union |= lm
        all_rhs_union |= rm
        all_out_union |= out_masks[k]

    # Check overlaps among chunks! Specifically: how many distinct lhs wire-sets and rhs wire-sets exist across the chunks?!
    chunk_summary = {}
    if chunks:
        lhs_sets = collections.Counter(c[0] for c in chunks)
        rhs_sets = collections.Counter(c[1] for c in chunks)
        # Also undirected (a, b) operand sets (each 12-bit register!)
        op_counts = collections.Counter()
        out_sets = collections.Counter(c[2] for c in chunks)
        for lm, rm, om in chunks:
            op_counts[lm] += 1
            op_counts[rm] += 1
        chunk_summary = {
            "num_chunks_of_42": len(chunks),
            "unique_lhs_masks": len(lhs_sets),
            "unique_rhs_masks": len(rhs_sets),
            "unique_out_masks": len(out_sets),
            "top10_repeated_operands": [
                {"popcount_wires": bin(m).count("1"), "repeats": cnt}
                for m, cnt in op_counts.most_common(10)
            ],
            "top10_repeated_outputs": [
                {"popcount_wires": bin(m).count("1"), "repeats": cnt}
                for m, cnt in out_sets.most_common(10)
            ],
            "chunk_wire_widths_sample": [
                (bin(lm).count("1"), bin(rm).count("1"), bin(lm & rm).count("1"), bin(om).count("1"))
                for lm, rm, om in chunks[:15]
            ],
        }

    # Also compute exact GF(2) span dimensions of LHS forms, RHS forms, and OUTPUT forms!
    def gf2_rank(masks):
        basis = {}
        for m in masks:
            while m:
                b = m.bit_length() - 1
                if b in basis:
                    m ^= basis[b]
                else:
                    basis[b] = m
                    break
        return len(basis)

    lhs_rank = gf2_rank([x[0] for x in ccx_records])
    rhs_rank = gf2_rank([x[1] for x in ccx_records])
    in_rank = gf2_rank([x[0] for x in ccx_records] + [x[1] for x in ccx_records])
    out_rank = gf2_rank(out_masks)

    rep = {
        "ccx_count": len(ccx_records),
        "start": r["start"],
        "end": r["end"],
        "any_nonlinear_ctrl": any(x[2] for x in ccx_records),
        "all_in_wires": bin(all_in_union).count("1"),
        "all_lhs_wires": bin(all_lhs_union).count("1"),
        "all_rhs_wires": bin(all_rhs_union).count("1"),
        "all_out_wires": bin(all_out_union).count("1"),
        "lhs_gf2_rank": lhs_rank,
        "rhs_gf2_rank": rhs_rank,
        "in_gf2_rank": in_rank,
        "out_gf2_rank": out_rank,
        "chunks_42": chunk_summary,
    }
    giant_reports.append(rep)
    log(f"Giant {len(ccx_records):4d}T ({r['start']}): in_rank={in_rank:3d} (L={lhs_rank:3d}, R={rhs_rank:3d}), "
        f"out_rank={out_rank:3d}, chunks={chunk_summary.get('num_chunks_of_42')}, "
        f"top_op_rep={chunk_summary.get('top10_repeated_operands', [])[:3]}, "
        f"top_out_rep={chunk_summary.get('top10_repeated_outputs', [])[:3]}")

out_doc = {
    "first_q_line": first_q_line,
    "block_analysis": block_analysis,
    "non_hmr_bit_contexts": bit_context,
    "giant_rounds_total": len(giant_rounds),
    "giant_rounds_total_ccx": sum(r["ccx"] for r in giant_rounds),
    "giant_reports": giant_reports,
    "mbuc_sample_first150": mbuc_sample[:150],
    "first_q_sample_first200": first_q_sample[:200],
}
(WORK / "deep_targets_report.json").write_text(json.dumps(out_doc, indent=2))
log("Saved deep_targets_report.json! ALL DONE!")
