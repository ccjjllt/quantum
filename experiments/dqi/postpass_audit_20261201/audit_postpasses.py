"""Audit retain / andmerge / rankmerge / CCZ-merge / exact liveness on 3fb3bafb (900Q)."""
import collections
import gc
import glob
import hashlib
import json
import lzma
import os
import random
import shutil
import sys
import time
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/postpass_audit")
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

sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers"), str(CODE_DIR)]
import kickmix as km
from dqi import verify_submission_dqi as dqi_ver
import retain
import andmerge
import rankmerge

log("Loaded modules from", CODE_DIR)

# 1. Decompress 3fb3bafb -> kmb -> kmx
kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
T_STAT = circ.operation_statistics().num_toffoli_like
log(f"3fb3bafb: Q={NQ}, B={NB}, ops={len(circ):,}, static_T={T_STAT:,}")

# Quick baseline 2048-shot check (seed=42)
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=2048)
base_v = dqi_ver.verify(circ, spec, seed=42, max_workers=4)
log(f"Baseline 2048-shot (seed=42): mean_T={base_v['toffoli_count']:.4f}, "
    f"val_err={base_v['value_errors']}, phase_err={base_v['phase_errors']}")

circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log("Wrote 3fb3bafb.kmx")

report = {
    "baseline": {
        "qubits": NQ,
        "bits": NB,
        "static_T": T_STAT,
        "mean_T_2048_seed42": base_v["toffoli_count"],
        "val_err": base_v["value_errors"],
        "phase_err": base_v["phase_errors"],
    }
}

# ==============================================================================
# 2. Run retain.scan + retain.plan(max_hops=0 and max_hops=2) on 3fb3bafb!
# ==============================================================================
log("Running retain.scan ...")
regq = retain.read_registers(str(kmx_3fb))
log(f"Syndrome register qubits count: {len(regq)}")
occ, idle, n_lines = retain.scan(str(kmx_3fb), regq)
dup_pairs = sum(len(l) - 1 for l in occ.values() if len(l) > 1)
unique_prods = len(occ)
log(f"retain.scan: n_lines={n_lines:,}, unique_prods={unique_prods:,}, dup_pairs={dup_pairs:,}, idle_qubits={len(idle)}")

# Idle liveness histogram: compute number of provably-zero qubits across the circuit
events = collections.defaultdict(int)
for q, ws in idle.items():
    for z, L, ins in ws:
        events[z] += 1
        events[L] -= 1

sorted_pts = sorted(events.keys())
cur_zero = 0
prev_pt = 0
live_hist = collections.Counter()
peak_islands = []
cur_peak_start = None
max_live = 0
for pt in sorted_pts:
    span = pt - prev_pt
    if span > 0:
        live = NQ - cur_zero
        live_hist[live] += span
        if live > max_live:
            max_live = live
        if live >= NQ:
            if cur_peak_start is None:
                cur_peak_start = prev_pt
        else:
            if cur_peak_start is not None:
                peak_islands.append((cur_peak_start, prev_pt, prev_pt - cur_peak_start))
                cur_peak_start = None
    cur_zero += events[pt]
    prev_pt = pt
if cur_peak_start is not None:
    peak_islands.append((cur_peak_start, prev_pt, prev_pt - cur_peak_start))

log(f"Liveness (provably-zero bound): max_live={max_live}, ops_at_900={live_hist[NQ]:,}, "
    f"num_900_islands={len(peak_islands)}")
report["liveness"] = {
    "max_live": max_live,
    "live_hist_top20": [(k, v) for k, v in sorted(live_hist.items(), reverse=True)[:20]],
    "num_900_islands": len(peak_islands),
    "top20_900_islands": sorted(peak_islands, key=lambda x: -x[2])[:20],
    "first20_900_islands": peak_islands[:20],
    "last20_900_islands": peak_islands[-20:],
}

log("Running retain.plan(max_hops=0) ...")
repl0, post0, st0 = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n_lines, extra=[], max_hops=0)
log("retain(hops=0):", st0)
report["retain_hops0"] = st0

log("Running retain.plan(max_hops=2) ...")
repl2, post2, st2 = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n_lines, extra=[], max_hops=2)
log("retain(hops=2):", st2)
report["retain_hops2"] = st2

# Also check retain with 1 extra qubit? (Just to see how many dup_pairs are width-limited!)
repl_ex, post_ex, st_ex = retain.plan(occ, idle, first_new_bit=NB + 100008, n_lines=n_lines, extra=["q900"], max_hops=0)
log("retain(hops=0, +1 extra q):", st_ex)
report["retain_hops0_plus1q"] = st_ex

del occ, idle, repl0, post0, repl_ex, post_ex
gc.collect()

# ==============================================================================
# 3. Apply retain(hops=2) if >0 saved, then run andmerge & rankmerge!
# ==============================================================================
cur_kmx = kmx_3fb
if st2["toffolis_saved"] > 0:
    kmx_ret = TMP / "3fb_ret.kmx"
    retain.rewrite(str(cur_kmx), str(kmx_ret), repl2, post2)
    cur_kmx = kmx_ret
    log(f"Applied retain(hops=2): saved {st2['toffolis_saved']} static T")
del repl2, post2
gc.collect()

log("Running andmerge.plan ...")
chosen_am, cen_am = andmerge.plan(str(cur_kmx))
log("andmerge census:", cen_am)
report["andmerge"] = cen_am
if chosen_am:
    kmx_am = TMP / "3fb_am.kmx"
    am_rem = andmerge.apply(str(cur_kmx), chosen_am, str(kmx_am))
    log(f"Applied andmerge: removed {am_rem} T")
    if cur_kmx != kmx_3fb:
        cur_kmx.unlink(missing_ok=True)
    cur_kmx = kmx_am

log("Running rankmerge.plan ...")
edits_rk, cen_rk = rankmerge.plan(str(cur_kmx))
log("rankmerge census:", cen_rk)
report["rankmerge"] = cen_rk
if edits_rk:
    kmx_rk = TMP / "3fb_rk.kmx"
    rk_rem = rankmerge.apply(str(cur_kmx), edits_rk, str(kmx_rk))
    log(f"Applied rankmerge: removed {rk_rem} T")
    if cur_kmx != kmx_3fb:
        cur_kmx.unlink(missing_ok=True)
    cur_kmx = kmx_rk

# ==============================================================================
# 4. Extended CCZ / Commuting-Phase / Multi-CCX / Conditional-CCZ Audit!
# ==============================================================================
log("Running extended CCZ & conditional-Toffoli structural audit on", cur_kmx.name)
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


# Track commuting CCZ triples: key = (cond_tuple, frozenset_of_3_val_hashes) -> count
# AND shared-pair CCZs: key = (cond_tuple, pair_of_val_hashes) -> list of third_val_hash (when all 3 wires unmodified between them? Even simpler: any two CCZs in the SAME value-epoch!)
ccz_exact_triple_epoch = collections.Counter()  # (cond, sorted 3-tuple of (val_hash)) -> occurrences
ccz_pair_epoch = collections.defaultdict(list)  # (cond, sorted 2-tuple of val_hash) -> list of (line, third_val, wires)
ccz_total = collections.Counter()  # 'uncond', 'cond'
ccz_degenerate = collections.Counter()  # 'zero_val', 'const_one', 'dup_val'
ccx_degenerate = collections.Counter()  # 'zero_val', 'const_one', 'dup_val'
ccz_hits_computed_ccx_prod = 0
computed_ccx_prods = set()  # set of non-free product fingerprints P computed at top level

cond_stack = []
written = []
with open(cur_kmx) as f:
    for L, line in enumerate(f):
        p = line.split()
        if not p:
            continue
        op = p[0]
        if op in ("INFO_TAG", "APPEND_TO_REGISTER", "REGISTER", "DEBUG_PRINT", "BIT_INVERT", "BIT_STORE0", "BIT_STORE1", "NEG"):
            continue
        if op == "PUSH_CONDITION":
            cond_stack.append(p[-1])
            written.append(set())
            continue
        if op == "POP_CONDITION":
            if cond_stack:
                cond_stack.pop()
                w = written.pop()
                for q in w:
                    h[q] = rnd(64)
                if written:
                    written[-1] |= w
            continue
        inline = None
        if len(p) >= 3 and p[-2] == "if":
            inline = p[-1]
            p = p[:-2]
        qs = [t for t in p[1:] if t[0] == "q"]
        full_cond = tuple(cond_stack) + ((inline,) if inline else ())

        if op == "CCZ":
            a, b, c = qs
            va, vb, vc = h[a], h[b], h[c]
            ccz_total["cond" if full_cond else "uncond"] += 1
            vals = (va, vb, vc)
            if any(v == 0 for v in vals):
                ccz_degenerate["zero_val"] += 1
            elif any(v == ONE for v in vals):
                ccz_degenerate["const_one"] += 1
            elif len({va & LOW, vb & LOW, vc & LOW}) < 3:
                ccz_degenerate["dup_val"] += 1
            else:
                trip = tuple(sorted(vals))
                ccz_exact_triple_epoch[(full_cond, trip)] += 1
                # Check if any pair's AND was computed as a CCX product!
                hit = False
                for u, v in ((va, vb), (va, vc), (vb, vc)):
                    pr, free = AND(u, v)
                    if not free and pr in computed_ccx_prods:
                        hit = True
                    ccz_pair_epoch[(full_cond, tuple(sorted((u & LOW, v & LOW))))].append(L)
                if hit:
                    ccz_hits_computed_ccx_prod += 1
            continue

        if op in ("Z", "CZ", "Z_POW"):
            continue

        if full_cond:
            tgs = qs[-1:] if op in ("X", "CX", "CCX", "HMR", "R") else (qs if op == "SWAP" else qs[1:])
            if op == "CCX":
                a, b, t = qs
                va, vb = h[a], h[b]
                if va == 0 or vb == 0:
                    ccx_degenerate["cond_zero_val"] += 1
                elif va == ONE or vb == ONE:
                    ccx_degenerate["cond_const_one"] += 1
                elif (va & LOW) == (vb & LOW):
                    ccx_degenerate["cond_dup_val"] += 1
            for q in tgs:
                h[q] = rnd(64)
                if written:
                    written[-1].add(q)
            continue

        if op == "X":
            h[qs[0]] ^= ONE
        elif op == "CX":
            h[qs[1]] ^= h[qs[0]]
        elif op == "SWAP":
            h[qs[0]], h[qs[1]] = h[qs[1]], h[qs[0]]
        elif op in ("R", "HMR"):
            h[qs[0]] = 0
        elif op == "CCX":
            a, b, t = qs
            va, vb = h[a], h[b]
            if va == 0 or vb == 0:
                ccx_degenerate["uncond_zero_val"] += 1
            elif va == ONE or vb == ONE:
                ccx_degenerate["uncond_const_one"] += 1
            elif (va & LOW) == (vb & LOW):
                ccx_degenerate["uncond_dup_val"] += 1
            P, free = AND(va, vb)
            if not free and P:
                computed_ccx_prods.add(P)
            h[t] ^= P
        elif op == "CSWAP":
            c, a, b = qs
            P, _ = AND(h[c], h[a] ^ h[b])
            h[a] ^= P
            h[b] ^= P
        else:
            for q in qs:
                h[q] = rnd(64)

ccz_cancel_pairs = sum(v // 2 for v in ccz_exact_triple_epoch.values() if v >= 2)
ccz_shared_pair_excess = sum(len(v) - 1 for v in ccz_pair_epoch.values() if len(v) >= 2)
ccz_shared_pair_uncond = sum(len(v) - 1 for (cond, _), v in ccz_pair_epoch.items() if not cond and len(v) >= 2)
ccz_shared_pair_cond = sum(len(v) - 1 for (cond, _), v in ccz_pair_epoch.items() if cond and len(v) >= 2)

ccz_audit = {
    "ccz_total": dict(ccz_total),
    "ccz_degenerate": dict(ccz_degenerate),
    "ccx_degenerate": dict(ccx_degenerate),
    "ccz_exact_cancel_pairs": ccz_cancel_pairs,
    "ccz_shared_pair_excess_total": ccz_shared_pair_excess,
    "ccz_shared_pair_excess_uncond": ccz_shared_pair_uncond,
    "ccz_shared_pair_excess_cond": ccz_shared_pair_cond,
    "ccz_hits_computed_ccx_prod": ccz_hits_computed_ccx_prod,
}
log("CCZ/CCX audit:", json.dumps(ccz_audit))
report["ccz_ccx_audit"] = ccz_audit

# ==============================================================================
# 5. If cur_kmx changed, compile to .kmb and verify on 2048 paired shots!
# ==============================================================================
if cur_kmx != kmx_3fb:
    log("Compiling candidate circuit from", cur_kmx.name)
    cand = km.Circuit.from_file(str(cur_kmx), format="kmx")
    cand_kmb = TMP / "cand_postpass.kmb"
    cand.to_file(str(cand_kmb), format="kmb")
    c_stat = cand.operation_statistics().num_toffoli_like
    log(f"Candidate: Q={cand.num_qubits}, B={cand.num_bits}, ops={len(cand):,}, static_T={c_stat:,} (delta={c_stat - T_STAT})")
    cv = dqi_ver.verify(cand, spec, seed=42, max_workers=4)
    log(f"Candidate 2048-shot (seed=42): status={cv['status']}, mean_T={cv['toffoli_count']:.4f} "
        f"(delta={cv['toffoli_count'] - base_v['toffoli_count']:+.4f}), "
        f"val_err={cv['value_errors']}, phase_err={cv['phase_errors']}")
    report["candidate_verify_2048"] = {
        "qubits": cand.num_qubits,
        "bits": cand.num_bits,
        "static_T": c_stat,
        "static_T_delta": c_stat - T_STAT,
        "status": cv["status"],
        "mean_T_2048_seed42": cv["toffoli_count"],
        "mean_T_delta": cv["toffoli_count"] - base_v["toffoli_count"],
        "val_err": cv["value_errors"],
        "phase_err": cv["phase_errors"],
        "sha256": cv["circuit_sha256"],
    }
else:
    log("No edits applied by standard retain/andmerge/rankmerge on 3fb3bafb.")

(WORK / "postpass_audit_report.json").write_text(json.dumps(report, indent=2))
print("\n=== SUMMARY ===")
print(json.dumps(report, indent=2))
log("DONE!")
