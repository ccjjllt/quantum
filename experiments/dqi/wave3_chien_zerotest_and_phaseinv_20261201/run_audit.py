"""Wave-3 Strike B (ccjjllt CPU):
1. CHIEN SEARCH ZERO-TEST X-RAY (4,025 x 11 T = 44,275 T/shot!):
   - Dump full structure of 3 Chien search blocks in [99.79M..104.78M], count exact control literals (12 vs 13!),
     check if 11 -> 10 T (-4,025 T/shot!) or root_tail / ancilla reuse applies!
2. ALL ZERO-TEST / ROOT-TAIL CENSUS across the ENTIRE 132M-op circuit:
   - Scan every CCZ and multi-control zero-test (including B18, B23, B30, B32, b49183, and all others) for
     p3_b18-style root_tail / cached-product / projected-wire cuts!
3. UNSCALED X & CLASSICAL-MASK RECIPROCAL HANDOFFS across ALL 18 `phase_inverse_twelve_polynomial` (27-T) blocks (~486 T/shot!):
   - Inspect 300 lines BEFORE/AFTER each of the 18 blocks, identify unscaled 12-bit X (if classically scaled),
     simulate 128 shots to check:
     (a) Do any 2 of the 18 blocks share the SAME X (up to classical GF(2^12) scaling c)? -> Mergeable (-27 T/shot!)
     (b) Does X or X^{-1} appear on ANY 12 qubits at ANY later checkpoint (allowing classical-mask Z if m_j repayment!)?
     (c) Dump exact Stage 1 (13 CCX), Stage 2 (9 CCX), Stage 3 (4 CCX + 1 CCZ) structure of w_27_0!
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
TMP = Path("/tmp/w3_chien_phaseinv")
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

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log("Exported 3fb3bafb.kmx")

report = {}

# Pass 1: Single streaming scan to collect:
# - First 3 Chien search blocks around [99.79M..100.0M]
# - ALL non-Chien CCZ sites and ALL root_tail candidate patterns (CCX + CZ + HMR + conditional CCZ)
# - ALL 18 phase_inverse_twelve_polynomial 27-T blocks (exact line boundaries + 300 lines before/after)
# - Exact zero-test tails of B18, B23, B30, B32, b49183!

chien_sample = []
ccz_non_chien = []  # (L, depth, bit, line)
# Track depth & active bit stack
depth = 0
bit_stack = []
# Track conditional blocks outside Chien search with T >= 10
block_stack = []
non_chien_blocks = []

# Also capture exact line windows for B18, B23, B30, B32, b49183 tails + 27-T blocks!
# First identify all 27-T blocks & B-blocks dynamically during pass 1!
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if 99789000 <= L < 99794500:
            chien_sample.append((L, raw.rstrip()))
        s = raw.strip()
        if not s: continue
        p = s.split()
        op = p[0]
        if op == "PUSH_CONDITION":
            b = p[1]
            depth += 1
            bit_stack.append(b)
            block_stack.append({"start": L, "bit": b, "depth": depth, "ccx": 0, "ccz": 0, "hmr": 0, "cz": 0, "push": 0})
            if len(block_stack) >= 2:
                block_stack[-2]["push"] += 1
        elif op == "POP_CONDITION":
            blk = block_stack.pop()
            blk["end"] = L
            depth -= 1
            bit_stack.pop()
            if blk["depth"] == 1 and (blk["ccx"] + blk["ccz"] >= 10):
                if not (99789000 <= blk["start"] <= 104790000 and blk["ccx"] == 10 and blk["ccz"] == 1):
                    non_chien_blocks.append(blk)
            if block_stack:
                block_stack[-1]["ccx"] += blk["ccx"]
                block_stack[-1]["ccz"] += blk["ccz"]
                block_stack[-1]["hmr"] += blk["hmr"]
                block_stack[-1]["cz"] += blk["cz"]
        elif op == "CCX":
            if block_stack: block_stack[-1]["ccx"] += 1
        elif op == "CCZ":
            if block_stack: block_stack[-1]["ccz"] += 1
            if not (99789000 <= L <= 104790000 and depth == 1):
                ccz_non_chien.append((L, depth, bit_stack[-1] if bit_stack else None, s))
        elif op == "HMR":
            if block_stack: block_stack[-1]["hmr"] += 1
        elif op == "CZ":
            if block_stack: block_stack[-1]["cz"] += 1

log(f"Pass 1 complete! chien_sample={len(chien_sample)} lines, non_chien_blocks(T>=10)={len(non_chien_blocks)}, ccz_non_chien={len(ccz_non_chien)}")

# Analyze Chien sample: find first 3 PUSH_CONDITION blocks with 10 CCX + 1 CCZ!
log("=== CHIEN SEARCH BLOCK ANATOMY ===")
c_blocks = []
in_b = False
cur = []
for L, s in chien_sample:
    if s.startswith("PUSH_CONDITION"):
        in_b = True; cur = [(L, s)]
    elif in_b:
        cur.append((L, s))
        if s.startswith("POP_CONDITION"):
            in_b = False
            ccx_c = sum(1 for _, x in cur if x.startswith("CCX "))
            ccz_c = sum(1 for _, x in cur if x.startswith("CCZ "))
            if ccx_c == 10 and ccz_c == 1:
                c_blocks.append(cur)
                if len(c_blocks) >= 2: break

for idx, blk in enumerate(c_blocks):
    log(f"  Chien block #{idx} [@{blk[0][0]}..{blk[-1][0]}], {len(blk)} lines:")
    for L, s in blk:
        log(f"    {L}: {s}")
report["chien_block_0"] = c_blocks[0] if c_blocks else []

# Print ALL non-Chien conditional blocks with T >= 10!
log(f"=== ALL {len(non_chien_blocks)} NON-CHIEN DEPTH-1 BLOCKS WITH T >= 10 ===")
for blk in non_chien_blocks:
    T = blk["ccx"] + blk["ccz"]
    log(f"  @{blk['start']:9d}..{blk['end']:9d} ({blk['bit']:>8s}): T={T:4d} (CCX={blk['ccx']:3d}, CCZ={blk['ccz']:2d}, HMR={blk['hmr']:3d}, CZ={blk['cz']:3d}, inner_push={blk['push']:2d})")
report["non_chien_blocks"] = non_chien_blocks

# Identify all big zero-test blocks (T >= 100 and CCZ >= 3) AND all 27-T blocks (conditional OR unconditional)!
big_zt = [b for b in non_chien_blocks if b["ccx"] + b["ccz"] >= 100 and b["ccz"] >= 2]
cond_27 = [b for b in non_chien_blocks if b["ccx"] == 26 and b["ccz"] == 1]
# Also find depth-0 CCZs with `if` (top-level 27-T blocks!)
top_ccz_if = [x for x in ccz_non_chien if x[1] == 0 and " if " in x[3]]
log(f"Found {len(big_zt)} big zero-test blocks, {len(cond_27)} conditional 27-T blocks, {len(top_ccz_if)} depth-0 conditional CCZs: {top_ccz_if[:10]}")

# Pass 2: Extract:
# (a) Last 250 lines (zero-test tail!) of EACH big_zt block (B18, B23, B30, B32, b49183, etc.)!
# (b) [start - 300 .. end + 150] around EACH of the 14 cond_27 blocks AND [L - 500 .. L + 150] around each top_ccz_if!
want_ranges = {}
for i, b in enumerate(big_zt):
    want_ranges[f"bigzt_{i}_{b['bit']}_{b['start']}"] = (max(b["start"], b["end"] - 320), b["end"] + 2)
for i, b in enumerate(cond_27):
    want_ranges[f"c27_{i}_{b['bit']}_{b['start']}"] = (b["start"] - 350, b["end"] + 150)
for i, (L, d, bit, s) in enumerate(top_ccz_if[:10]):
    want_ranges[f"topccz_{i}_{L}"] = (L - 550, L + 150)

lo_min = min(lo for lo, hi in want_ranges.values())
hi_max = max(hi for lo, hi in want_ranges.values())
wins = {k: [] for k in want_ranges}
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < lo_min: continue
        if L > hi_max: break
        for k, (lo, hi) in want_ranges.items():
            if lo <= L < hi:
                wins[k].append((L, raw.rstrip()))
kmx_3fb.unlink()
log(f"Pass 2 captured {len(wins)} windows!")

# Analyze ALL big_zt tails: check for exact p3_b18 root_tail pattern & cached product & unused coords!
log("=== BIG ZERO-TEST TAILS AUDIT (B18 / B23 / B30 / B32 / b49183 / ...) ===")
bigzt_summary = []
for i, b in enumerate(big_zt):
    key = f"bigzt_{i}_{b['bit']}_{b['start']}"
    lines = wins[key]
    # Find lines with CCX, CCZ, CZ, HMR, PUSH_CONDITION, POP_CONDITION
    key_ops = [(L, s) for L, s in lines if s.split()[0] in ("CCX", "CCZ", "CZ", "HMR", "PUSH_CONDITION", "POP_CONDITION")]
    # Count exact inner PUSH_CONDITION blocks that contain a CCZ!
    in_ccz_blocks = []
    st = []
    for L, s in key_ops:
        op = s.split()[0]
        if op == "PUSH_CONDITION": st.append([L, s.split()[1], 0, 0])
        elif op == "POP_CONDITION":
            if st:
                rec = st.pop()
                if rec[3] > 0: in_ccz_blocks.append({"start": rec[0], "end": L, "bit": rec[1], "ccx": rec[2], "ccz": rec[3]})
        elif op == "CCX" and st: st[-1][2] += 1
        elif op == "CCZ" and st: st[-1][3] += 1
    # Check if there is an unconditional CZ right after a CCX followed by HMR & conditional CCZ (the exact root_tail motif!)
    root_motifs = []
    for idx in range(len(key_ops) - 2):
        if key_ops[idx][1].startswith("CCX ") and key_ops[idx+1][1].startswith("CZ "):
            root_motifs.append((key_ops[idx], key_ops[idx+1], key_ops[idx+2]))
    rec = {
        "bit": b["bit"], "start": b["start"], "end": b["end"], "T": b["ccx"] + b["ccz"],
        "inner_ccz_blocks": in_ccz_blocks, "root_motifs": root_motifs[:5],
        "n_key_ops": len(key_ops),
    }
    bigzt_summary.append(rec)
    log(f"  {key} (T={b['ccx']+b['ccz']}): inner_ccz_blocks={in_ccz_blocks} | root_motifs={root_motifs[:3]}")
    # Print the tail around root_motifs if any!
    if root_motifs:
        mL = root_motifs[0][0][0]
        log(f"    Tail around {mL}:")
        for L, s in lines:
            if mL - 12 <= L <= mL + 35:
                log(f"      {L}: {s}")
report["bigzt_summary"] = bigzt_summary

# Analyze 27-T blocks: print pre-block context of first 3 cond_27 and all top_ccz_if,
# AND identify the EXACT 12 input qubits of each 27-T block + check whether a classical scaling (CX if b...) precedes it!
log("=== 27-T PHASE-INVERSE BLOCKS: PRE-BLOCK SCALING & STRUCTURE ===")
c27_info = []
for i, b in enumerate(cond_27):
    key = f"c27_{i}_{b['bit']}_{b['start']}"
    lines = wins[key]
    pre = [(L, s) for L, s in lines if L < b["start"]]
    body = [(L, s) for L, s in lines if b["start"] <= L <= b["end"]]
    post = [(L, s) for L, s in lines if L > b["end"]]
    pre_if = [(L, s) for L, s in pre if " if " in s]
    post_if = [(L, s) for L, s in post if " if " in s]
    # Find input qubits of body (qubits read by first CX/CCX before being written, or all qubits touched in body)
    body_qs = sorted({int(tok[1:]) for _, s in body for tok in s.split()[1:] if tok.startswith("q")})
    # Clean ancillas in body: targets of first CCX before being used as controls, or HMR targets at end!
    hmr_qs = [int(s.split()[1][1:]) for _, s in body if s.startswith("HMR ")]
    in_qs = sorted(set(body_qs) - set(hmr_qs))
    # Classical bits used in pre_if (last 200 lines before block)
    pre_bits = sorted({s.split()[-1] for _, s in pre_if[-120:] if s.split()[-1].startswith("b")})
    pre_if_qs = sorted({int(tok[1:]) for _, s in pre_if[-120:] for tok in s.split()[1:] if tok.startswith("q")})
    overlap_in = sorted(set(in_qs) & set(pre_if_qs))
    rec = {
        "idx": i, "bit": b["bit"], "start": b["start"], "end": b["end"],
        "n_body": len(body), "in_qs": in_qs, "hmr_qs": hmr_qs,
        "pre_if_cnt": len(pre_if), "post_if_cnt": len(post_if),
        "n_pre_bits": len(pre_bits), "overlap_in_pre_if": overlap_in,
    }
    c27_info.append(rec)
    log(f"  c27#{i:2d} @{b['start']} ({b['bit']}): in_qs({len(in_qs)})={in_qs} | pre_if={len(pre_if)} (overlap_in={len(overlap_in)}, bits={len(pre_bits)}) | post_if={len(post_if)}")
    if i < 2:
        log(f"    Last 25 pre lines of c27#{i}:")
        for L, s in pre[-25:]:
            log(f"      {L}: {s}")
        log(f"    First 25 post lines of c27#{i}:")
        for L, s in post[:25]:
            log(f"      {L}: {s}")

report["c27_info"] = c27_info

# Also inspect top_ccz_if blocks!
log("=== TOP-LEVEL CONDITIONAL CCZ BLOCKS ===")
top_info = []
for i, (L0, d, bit, s0) in enumerate(top_ccz_if[:10]):
    key = f"topccz_{i}_{L0}"
    lines = wins[key]
    ccx_cnt = sum(1 for _, s in lines if s.startswith("CCX "))
    hmr_cnt = sum(1 for _, s in lines if s.startswith("HMR "))
    log(f"  topccz#{i} @{L0} ({s0}): window CCX={ccx_cnt}, HMR={hmr_cnt}")
    top_info.append({"L": L0, "line": s0, "win_ccx": ccx_cnt, "win_hmr": hmr_cnt})
report["top_ccz_info"] = top_info

# Check if ANY two c27 blocks share ANY input qubits (in_qs) or pre_if_qs!
log("=== C27 INPUT QUBIT OVERLAP MATRIX ===")
for i in range(len(c27_info)):
    for j in range(i + 1, len(c27_info)):
        ov = sorted(set(c27_info[i]["in_qs"]) & set(c27_info[j]["in_qs"]))
        if ov:
            log(f"  c27#{i} & c27#{j} share {len(ov)} in_qs: {ov}")

# Check ALL CCX/CCZ inside c27#0 stage by stage!
body0 = [(L, s) for L, s in wins[f"c27_0_{cond_27[0]['bit']}_{cond_27[0]['start']}"] if cond_27[0]["start"] <= L <= cond_27[0]["end"]]
log(f"=== FULL BODY OF c27#0 ({len(body0)} lines) ===")
report["c27_0_body"] = body0
for L, s in body0:
    if not s.startswith("CX "):
        log(f"  {L}: {s}")

(WORK / "wave3_chien_phaseinv_report.json").write_text(json.dumps(report, indent=2))
log("ALL DONE!")
