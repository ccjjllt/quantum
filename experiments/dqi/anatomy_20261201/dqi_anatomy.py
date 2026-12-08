"""Reverse-engineer the 312k-Toffoli bilinear block anatomy & 175 CCZ-product hits of 3fb3bafb."""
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
TMP = Path("/tmp/dqi_anatomy")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
CODE_DIR = find_file("retain.py").parent
sys.path[:0] = [str(COMP / "kickmix"), str(CODE_DIR)]
import kickmix as km
import retain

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

regq = retain.read_registers(str(kmx_3fb))

# Single-pass deep structural scanner:
# 1. Exact value fingerprints (same as retain.py) + track WHICH qubit holds each product P if target started at |0>!
# 2. Group top-level unconditional CCX into maximal "bilinear rounds" (a round ends whenever a CCX reads a wire written by a CCX in the current round, or on HMR/R/PUSH_CONDITION/CSWAP).
# 3. Also track HMR events (number of consecutive HMRs -> register width 1, 6, 12, 24!) interleaved with bilinear rounds so we see exact algebraic patterns (e.g. [99, HMR24, 42, 42, 42, ...])!
# 4. Track EVERY CCZ that hits a computed CCX product (and check if the CCX target still holds P or if an idle qubit exists!).
# 5. Track ALL 6,029 conditional CCZ + conditional CCX grouped by conditioning bit origin ('hmr' vs 'mbuc')!

rnd = random.Random(20261201).getrandbits
ONE = 1 << 64
LOW = ONE - 1
h = collections.defaultdict(int)
for q in regq:
    h[q] = rnd(64)
memo = {}


def AND(x, y):
    xn, x0, yn, y0 = x >> 64, x & LOW, y >> 64, y & LOW
    if x0 == 0 or y0 == 0 or x0 == y0:
        core = x0 if (x0 == y0) else 0
        free = True
    else:
        k = (x0, y0) if x0 < y0 else (y0, x0)
        core = memo.get(k)
        if core is None:
            core = memo[k] = rnd(64)
        free = False
    return core ^ (y0 if xn else 0) ^ (x0 if yn else 0) ^ (ONE if (xn and yn) else 0), free


bit_origin = {f"b{i}": "mbuc" for i in range(4095 * 12)}
prod_sources = {}  # P -> list of (line, a, b, t, t_was_zero)
live_val_to_qubits = collections.defaultdict(set)
for q, v in h.items():
    live_val_to_qubits[v].add(q)


def set_h(q, new_v):
    old_v = h[q]
    if old_v in live_val_to_qubits:
        live_val_to_qubits[old_v].discard(q)
    h[q] = new_v
    if new_v != 0:
        live_val_to_qubits[new_v].add(q)


# Event timeline of algebraic macros:
# ('CCX_ROUND', start_L, end_L, count, n_ctrl_vals, n_tgt_wires, ctrl_vals_set, tgt_wires_set)
# ('HMR_RUN', start_L, count, bits_list)
# ('COND_BLOCK', start_L, end_L, bit, origin, ccx, ccz, cswap, cz, z)
events = []
cur_round = None
cur_hmr = None


def flush_round():
    global cur_round
    if cur_round is not None:
        events.append((
            "CCX_ROUND",
            cur_round["start"],
            cur_round["end"],
            cur_round["count"],
            len(cur_round["ctrl_wires"]),
            len(cur_round["tgt_wires"]),
            cur_round["n_clean_tgts"],
            frozenset(cur_round["ctrl_wires"]),
            frozenset(cur_round["tgt_wires"]),
        ))
        cur_round = None


def flush_hmr():
    global cur_hmr
    if cur_hmr is not None:
        events.append(("HMR_RUN", cur_hmr["start"], cur_hmr["end"], cur_hmr["count"], cur_hmr["qubits"]))
        cur_hmr = None


ccz_prod_hits = []
ccz_by_origin = collections.Counter()
ccx_cond_by_origin = collections.Counter()
cswap_by_origin = collections.Counter()
cond_blocks = []
cond_stack = []
written = []
active_cond_block = None

# Also track "bilinear multiplication gadgets" delimited by HMR or CSWAP or PUSH_CONDITION:
# Between consecutive HMR_RUNs / COND_BLOCKs, how many CCX occur?
log("Streaming 3fb3bafb.kmx ...")
with open(kmx_3fb) as f:
    for L, line in enumerate(f):
        p = line.split()
        if not p:
            continue
        op = p[0]
        if op in ("INFO_TAG", "APPEND_TO_REGISTER", "REGISTER", "DEBUG_PRINT", "NEG"):
            continue
        if op in ("BIT_INVERT", "BIT_STORE0", "BIT_STORE1"):
            dst = p[1]
            inline_c = [p[-1].lstrip("!")] if (len(p) >= 3 and p[-2] == "if") else []
            origs = {o for _, o in cond_stack} | {bit_origin.get(c, "zero") for c in inline_c}
            if op == "BIT_INVERT":
                origs.add(bit_origin.get(dst, "zero"))
            if "mixed" in origs or ("hmr" in origs and "mbuc" in origs):
                bit_origin[dst] = "mixed"
            elif "hmr" in origs:
                bit_origin[dst] = "hmr"
            elif "mbuc" in origs:
                bit_origin[dst] = "mbuc"
            else:
                bit_origin[dst] = "zero"
            continue

        if op == "PUSH_CONDITION":
            flush_round()
            flush_hmr()
            b = p[-1].lstrip("!")
            orig = bit_origin.get(b, "zero")
            cond_stack.append((b, orig))
            written.append(set())
            if len(cond_stack) == 1:
                active_cond_block = {"start": L, "bit": b, "orig": orig, "CCX": 0, "CCZ": 0, "CSWAP": 0, "CZ": 0, "Z": 0, "CX": 0}
            continue

        if op == "POP_CONDITION":
            if cond_stack:
                cond_stack.pop()
                w = written.pop()
                for q in w:
                    set_h(q, rnd(64))
                if written:
                    written[-1] |= w
                if not cond_stack and active_cond_block is not None:
                    active_cond_block["end"] = L
                    if active_cond_block["CCX"] + active_cond_block["CCZ"] + active_cond_block["CSWAP"] > 0:
                        cond_blocks.append(active_cond_block)
                    events.append(("COND_BLOCK", active_cond_block["start"], L, active_cond_block["orig"],
                                   active_cond_block["CCX"], active_cond_block["CCZ"], active_cond_block["CSWAP"]))
                    active_cond_block = None
            continue

        inline = None
        if len(p) >= 3 and p[-2] == "if":
            inline = p[-1].lstrip("!")
            p = p[:-2]
        qs = [t for t in p[1:] if t[0] == "q"]
        full_cond = list(cond_stack) + ([(inline, bit_origin.get(inline, "zero"))] if inline else [])

        if active_cond_block is not None and op in active_cond_block:
            active_cond_block[op] += 1

        if op == "HMR":
            flush_round()
            q, b = p[1], p[2]
            bit_origin[b] = "hmr"
            if not full_cond:
                set_h(q, 0)
                if cur_hmr is not None and L - cur_hmr["end"] <= 5:
                    cur_hmr["end"] = L
                    cur_hmr["count"] += 1
                    cur_hmr["qubits"].append(q)
                else:
                    flush_hmr()
                    cur_hmr = {"start": L, "end": L, "count": 1, "qubits": [q]}
            else:
                flush_hmr()
                set_h(q, rnd(64))
                if written:
                    written[-1].add(q)
            continue

        if op != "CX" and op != "X" and op != "SWAP":
            flush_hmr()

        if op == "CCZ":
            a, b, c = qs
            va, vb, vc = h[a], h[b], h[c]
            orig_label = "uncond" if not full_cond else (
                "mixed" if any(o == "mixed" for _, o in full_cond) or ({"hmr", "mbuc"} <= {o for _, o in full_cond})
                else ("hmr" if any(o == "hmr" for _, o in full_cond) else ("mbuc" if any(o == "mbuc" for _, o in full_cond) else "other"))
            )
            ccz_by_origin[orig_label] += 1
            for (u, v, w_q), (vu, vv) in (((a, b, c), (va, vb)), ((a, c, b), (va, vc)), ((b, c, a), (vb, vc))):
                pr, free = AND(vu, vv)
                if not free and pr in prod_sources:
                    last_src = prod_sources[pr][-1]
                    holders = sorted(live_val_to_qubits.get(pr, ()))
                    ccz_prod_hits.append({
                        "ccz_line": L,
                        "cond": orig_label,
                        "cond_bits": [cb for cb, _ in full_cond],
                        "ccz_qs": [a, b, c],
                        "matched_pair": [u, v],
                        "third_q": w_q,
                        "src_line": last_src[0],
                        "dist": L - last_src[0],
                        "src_t": last_src[3],
                        "src_t_was_zero": last_src[4],
                        "currently_held_on": holders[:5],
                    })
                    break
            continue

        if op in ("Z", "CZ", "Z_POW"):
            continue

        if full_cond:
            flush_round()
            orig_label = (
                "mixed" if any(o == "mixed" for _, o in full_cond) or ({"hmr", "mbuc"} <= {o for _, o in full_cond})
                else ("hmr" if any(o == "hmr" for _, o in full_cond) else ("mbuc" if any(o == "mbuc" for _, o in full_cond) else "other"))
            )
            if op == "CCX":
                ccx_cond_by_origin[orig_label] += 1
            elif op == "CSWAP":
                cswap_by_origin[orig_label] += 1
            tgs = qs[-1:] if op in ("X", "CX", "CCX", "R") else (qs if op == "SWAP" else qs[1:])
            for q in tgs:
                set_h(q, rnd(64))
                if written:
                    written[-1].add(q)
            continue

        if op == "X":
            set_h(qs[0], h[qs[0]] ^ ONE)
        elif op == "CX":
            set_h(qs[1], h[qs[1]] ^ h[qs[0]])
        elif op == "SWAP":
            va, vb = h[qs[0]], h[qs[1]]
            set_h(qs[0], vb)
            set_h(qs[1], va)
        elif op == "R":
            flush_round()
            set_h(qs[0], 0)
        elif op == "CCX":
            a, b, t = qs
            va, vb, vt = h[a], h[b], h[t]
            P, free = AND(va, vb)
            if not free and P:
                prod_sources.setdefault(P, []).append((L, a, b, t, vt == 0))
            # Check if this CCX continues current bilinear round:
            # Break if a or b was written as a target in cur_round, OR if t was used as a control in cur_round, OR gap > 2000 lines!
            if cur_round is not None:
                if (a in cur_round["tgt_wires"] or b in cur_round["tgt_wires"]
                        or t in cur_round["ctrl_wires"] or L - cur_round["end"] > 2000):
                    flush_round()
            if cur_round is None:
                cur_round = {
                    "start": L, "end": L, "count": 0,
                    "ctrl_wires": set(), "tgt_wires": set(), "n_clean_tgts": 0,
                    "seen_tgts": set(),
                }
            cur_round["end"] = L
            cur_round["count"] += 1
            cur_round["ctrl_wires"].add(a)
            cur_round["ctrl_wires"].add(b)
            if t not in cur_round["seen_tgts"]:
                cur_round["seen_tgts"].add(t)
                if vt == 0:
                    cur_round["n_clean_tgts"] += 1
            cur_round["tgt_wires"].add(t)
            set_h(t, vt ^ P)
        elif op == "CSWAP":
            flush_round()
            cswap_by_origin["uncond"] += 1
            c, a, b = qs
            P, _ = AND(h[c], h[a] ^ h[b])
            set_h(a, h[a] ^ P)
            set_h(b, h[b] ^ P)
        else:
            flush_round()
            for q in qs:
                set_h(q, rnd(64))

flush_round()
flush_hmr()
log(f"Scan complete: {len(events):,} macro events, {len(ccz_prod_hits)} CCZ-product hits")

# Summarize CCX_ROUND sizes & shared-input adjacent rounds!
round_sizes = collections.Counter()
round_toff_by_size = collections.Counter()
ccx_rounds = [e for e in events if e[0] == "CCX_ROUND"]
for e in ccx_rounds:
    cnt = e[3]
    round_sizes[cnt] += 1
    round_toff_by_size[cnt] += cnt

# Detect consecutive/nearby CCX_ROUNDs that share >= 6 control wires (potential shared-multiplier fusion!)
shared_ctrl_pairs = collections.Counter()
shared_ctrl_examples = []
for i in range(len(ccx_rounds) - 1):
    r1 = ccx_rounds[i]
    r2 = ccx_rounds[i + 1]
    if r2[1] - r1[2] < 50000:
        ov = len(r1[7] & r2[7])
        if ov >= 6:
            key = (r1[3], r2[3], ov)
            shared_ctrl_pairs[key] += 1
            if len(shared_ctrl_examples) < 40:
                shared_ctrl_examples.append({
                    "r1_start": r1[1], "r1_cnt": r1[3], "r1_ctrl": r1[4], "r1_tgt": r1[5],
                    "r2_start": r2[1], "r2_cnt": r2[3], "r2_ctrl": r2[4], "r2_tgt": r2[5],
                    "shared_ctrl_wires": ov, "gap_lines": r2[1] - r1[2],
                })

# Also detect HMR_RUN size histogram
hmr_hist = collections.Counter(e[3] for e in events if e[0] == "HMR_RUN")

# Detect n-grams of (CCX_ROUND count, HMR_RUN count) to reveal macro subroutines (like npclose = 99, HMR24, 42, 42, 42, ...)!
tokens = []
for e in events:
    if e[0] == "CCX_ROUND":
        tokens.append(f"T{e[3]}")
    elif e[0] == "HMR_RUN":
        tokens.append(f"H{e[3]}")
    elif e[0] == "COND_BLOCK" and (e[4] + e[5] + e[6]) > 0:
        tokens.append(f"C({e[3]}:{e[4]}x,{e[5]}z,{e[6]}s)")

ngrams_4 = collections.Counter(tuple(tokens[i:i+4]) for i in range(len(tokens) - 3))
ngrams_6 = collections.Counter(tuple(tokens[i:i+6]) for i in range(len(tokens) - 5))

# Conditional CCZ blocks summary
cond_blocks_sorted = sorted(cond_blocks, key=lambda b: -(b["CCX"] + b["CCZ"] + b["CSWAP"]))

# CCZ-prod hits analysis
hits_currently_held = sum(1 for x in ccz_prod_hits if x["currently_held_on"])
hits_src_zero = sum(1 for x in ccz_prod_hits if x["src_t_was_zero"])
hits_by_cond = collections.Counter(x["cond"] for x in ccz_prod_hits)

summary = {
    "ccz_by_origin": dict(ccz_by_origin),
    "ccx_cond_by_origin": dict(ccx_cond_by_origin),
    "cswap_by_origin": dict(cswap_by_origin),
    "total_ccx_rounds": len(ccx_rounds),
    "total_ccx_in_rounds": sum(e[3] for e in ccx_rounds),
    "top50_round_sizes_by_toffoli_share": [
        {"size": sz, "occurrences": round_sizes[sz], "total_toff": tot}
        for sz, tot in round_toff_by_size.most_common(50)
    ],
    "top40_round_sizes_by_frequency": [
        {"size": sz, "occurrences": cnt, "total_toff": sz * cnt}
        for sz, cnt in round_sizes.most_common(40)
    ],
    "hmr_run_widths": dict(hmr_hist.most_common(30)),
    "top30_4grams": [(" -> ".join(k), v) for k, v in ngrams_4.most_common(30)],
    "top30_6grams": [(" -> ".join(k), v) for k, v in ngrams_6.most_common(30)],
    "shared_ctrl_adjacent_top40": [
        {"r1_T": k[0], "r2_T": k[1], "shared_ctrl": k[2], "count": v}
        for k, v in shared_ctrl_pairs.most_common(40)
    ],
    "shared_ctrl_examples": shared_ctrl_examples[:25],
    "ccz_prod_hits_summary": {
        "total": len(ccz_prod_hits),
        "currently_held_on_qubit": hits_currently_held,
        "src_t_was_zero": hits_src_zero,
        "by_cond": dict(hits_by_cond),
        "samples": ccz_prod_hits[:40],
    },
    "cond_blocks_count": len(cond_blocks),
    "cond_blocks_top40": cond_blocks_sorted[:40],
    "token_sample_first200": tokens[:200],
    "token_sample_mid200": tokens[len(tokens)//2 : len(tokens)//2 + 200],
    "token_sample_last200": tokens[-200:],
}

(WORK / "dqi_3fb3bafb_anatomy.json").write_text(json.dumps(summary, indent=2))
print("\n=== ANATOMY HEADLINES ===")
print("ccz_by_origin:", summary["ccz_by_origin"])
print("ccx_cond_by_origin:", summary["ccx_cond_by_origin"])
print("cswap_by_origin:", summary["cswap_by_origin"])
print("CCZ hits computed CCX prod:", summary["ccz_prod_hits_summary"]["total"],
      "currently_held:", hits_currently_held, "by_cond:", dict(hits_by_cond))
print("\nTOP 25 CCX_ROUND SIZES BY TOTAL TOFFOLIS:")
for row in summary["top50_round_sizes_by_toffoli_share"][:25]:
    print(f"  size={row['size']:5d} | occ={row['occurrences']:5d} | total_T={row['total_toff']:7,d}")
print("\nTOP 15 6-GRAMS:")
for pat, cnt in summary["top30_6grams"][:15]:
    print(f"  {cnt:5d}x  {pat}")
print("\nTOP 20 SHARED-CONTROL ADJACENT PAIRS:")
for row in summary["shared_ctrl_adjacent_top40"][:20]:
    print(f"  ({row['r1_T']}, {row['r2_T']}) shared_ctrl={row['shared_ctrl']} : {row['count']}x")
log("ALL DONE!")
