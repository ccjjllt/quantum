"""Wave-3 Strike H (jiyujia CPU):
1. ACROSS-HMR SHARED-SCALAR CHAIN HUNTER across ALL 132M ops of 3fb3bafb:
   - Tracks EVERY 42-CCX (GF(2^12)) and 99-CCX (GF(2^24)) pure bilinear product across [82.2M..132.04M],
     EVEN WHEN SEPARATED BY HMRs (e.g. scale_words: 42 + H12 + 42 + H12 + ... or 99 + H24 + 99 + H24 + ...)!
   - Tracks exact clean-|0> qubit count at every product (tracking HMR/R resets to |0>, CX/CCX dirtying)!
   - Groups consecutive products sharing the EXACT SAME 12-dim or 24-dim scalar subspace (while that scalar is unmodified!),
     reporting (start_L, end_L, k_targets, dim, min_clean_ancillas) -> finds ANY new Wave-1 Fourier k>=4..7 sites!
2. LINEARITY-OF-TRACE `phase_product` CCZ MERGING HUNTER:
   - Inspects ALL non-Chien CCZ clusters of size >= 10 (6x42, 76x25, 198, 99, 6x10) AND checks whether ANY
     consecutive/nearby CCZ clusters share a common 12-dim or 24-dim scalar register (so sum_j <m_j, w_j*s>
     collapses into ONE single phase_product = -(k-1)*42 or -(k-1)*99 CCZ/shot!!)!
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
TMP = Path("/tmp/w3_strike_h")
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
kmb_3fb.unlink()
log("Exported 3fb3bafb.kmx")


def rref_vecs(vecs):
    basis = {}
    for v in vecs:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in basis: x ^= basis[p]
            else: basis[p] = x; break
    pivs = sorted(basis.keys())
    for p in pivs:
        for q in pivs:
            if q > p and ((basis[q] >> p) & 1):
                basis[q] ^= basis[p]
    return tuple(basis[p] for p in reversed(pivs))


def qs_of_basis(b):
    m = 0
    for v in b: m |= v
    qs = []
    while m:
        low = m & -m
        qs.append(low.bit_length() - 1)
        m ^= low
    return tuple(qs)


# Pass 1: Stream [82.2M..132.04M] maintaining:
# (a) conservative live-qubit bitmask `dirty_q` (starts all 900 dirty at 82.2M? Wait: track from L=54145 so clean |0> is EXACT!)
#     Start with syndrome qubits dirty (or track all ops from 54145: any X/CX/CCX/R/HMR/SWAP!).
#     Actually: start with q0..q899 = dirty at 54145? No, at start of circuit, ancillas are |0> (clean)!
#     Only syndrome qubits (840 qubits) are initialized nonzero -> wait: track `clean[q]` = True if reset by R/HMR and not yet written by nonzero!
#     Even safer: start `clean = [False]*900` (lower bound on true clean |0> qubits: ONLY qubits provably reset by HMR/R and untouched since!)
clean = [False] * 900
depth = 0
# Track depth-0 pure {CX, X, CCX, SWAP} bursts between HMRs/PUSH/POP/CCZ!
cur_ops = []
cur_ccx = 0
cur_start = None
cur_clean_entry = 0

# Collect ALL 42-CCX, 84-CCX, 99-CCX, 198-CCX bursts with their exact (L_qs, R_qs, out_qs, clean_entry, start_L, end_L)!
# Also track a global monotonic "wire version" `ver[q]` incremented whenever q is WRITTEN by CCX/HMR/R/SWAP/cond-CX!
# Wait: pure CX changes linear frame, so even simpler: track `mod_ver[q]` incremented on ANY write to q (CX target, CCX target, X, SWAP, HMR, R)!
# If two consecutive 42-CCX or 99-CCX bursts share the EXACT SAME physical qubit set S (12 or 24 qubits) AND
# ZERO wires in S were modified between burst i and burst i+1 (or only read as CX/CCX controls!), THEY SHARE THE EXACT SAME LIVE SCALAR!!
mod_ver = [0] * 900
# Wait: what if the scalar register has CXs applied and then UN-APPLIED (conjugated by CXs) inside each 42/99-CCX burst?
# Inside each burst, we know the exact linear frame `lin` at burst entry!
# At burst end, check whether `lin[q] == 1 << q` for all q in the scalar register (uncomputed back to entry frame!).
# Even simpler: maintain a rolling exact symbolic frame ONLY between consecutive bursts in a chain, OR check
# `ver_at_entry` vs `ver_at_exit`: between burst i (after its post-CX uncompute) and burst i+1 (before its pre-CX compute),
# check if ANY qubit in `S` was targeted by CCX / HMR / R / cond-op!
nl_ver = [0] * 900  # incremented when q is targeted by CCX, HMR, R, SWAP, or inside depth>0!

prod_events = []  # dicts for 42/99 bursts
ccz_events = []   # dicts for CCZ clusters (size >= 10)

# Also track CCZ clusters on the fly (gap <= 1500 lines)
cur_ccz = []
ccz_last_L = -1000000
ccz_buf = collections.deque(maxlen=4000)

def flush_prod(end_L):
    global cur_ops, cur_ccx, cur_start
    if cur_ccx in (42, 84, 99, 198) and cur_start is not None:
        # Compute exact L, R, Out in entry frame of cur_ops!
        lin, nl, Ls, Rs = {}, {}, [], []
        deps = 0
        for L, op, args in cur_ops:
            if op == "SWAP":
                a, b = int(args[0][1:]), int(args[1][1:])
                lin[a], lin[b] = lin.get(b, 1<<b), lin.get(a, 1<<a)
                nl[a], nl[b] = nl.get(b, 0), nl.get(a, 0)
            elif op == "CX":
                c, t = int(args[0][1:]), int(args[1][1:])
                lin[t] = lin.get(t, 1<<t) ^ lin.get(c, 1<<c)
                nl[t] = nl.get(t, 0) ^ nl.get(c, 0)
            elif op == "CCX":
                a, b, t = int(args[0][1:]), int(args[1][1:]), int(args[2][1:])
                if nl.get(a, 0) or nl.get(b, 0): deps += 1
                Ls.append(lin.get(a, 1<<a)); Rs.append(lin.get(b, 1<<b))
                nl[t] = nl.get(t, 0) ^ (1 << (len(Ls) - 1))
        if deps == 0:
            bL, bR = rref_vecs(Ls), rref_vecs(Rs)
            l_qs, r_qs = qs_of_basis(bL), qs_of_basis(bR)
            out_qs = tuple(sorted(q for q, m in nl.items() if m))
            # Snapshot nl_ver of l_qs and r_qs at exit!
            prod_events.append({
                "start": cur_start, "end": end_L, "n": cur_ccx,
                "rkL": len(bL), "rkR": len(bR), "n_out": len(out_qs),
                "l_qs": l_qs, "r_qs": r_qs, "out_qs": out_qs,
                "bL": bL, "bR": bR,
                "clean_entry": cur_clean_entry,
                "verL": tuple(nl_ver[q] for q in l_qs),
                "verR": tuple(nl_ver[q] for q in r_qs),
            })
    cur_ops = []; cur_ccx = 0; cur_start = None


def flush_ccz():
    global cur_ccz
    if len(cur_ccz) >= 10:
        # Extract concise 3-form in entry frame of buffered ops before/inside cluster!
        st_L, en_L = cur_ccz[0][0], cur_ccz[-1][0]
        # Walk backwards in ccz_buf from st_L across pure CX/X/SWAP/Z/CZ (no CCX/HMR/PUSH/POP)
        buf_list = list(ccz_buf)
        # Find index of st_L
        i0 = next((i for i, x in enumerate(buf_list) if x[0] == st_L), None)
        if i0 is not None:
            lo = i0
            while lo > 0 and buf_list[lo - 1][1] in ("CX", "X", "SWAP", "Z", "CZ") and not buf_list[lo - 1][3]:
                lo -= 1
            hi = next((i for i in range(len(buf_list) - 1, -1, -1) if buf_list[i][0] == en_L), len(buf_list) - 1)
            lin = {}
            trips = []
            bits_used = set()
            for L, op, args, has_if in buf_list[lo:hi + 1]:
                if op == "SWAP" and not has_if:
                    a, b = int(args[0][1:]), int(args[1][1:])
                    lin[a], lin[b] = lin.get(b, 1<<b), lin.get(a, 1<<a)
                elif op == "CX" and not has_if:
                    c, t = int(args[0][1:]), int(args[1][1:])
                    lin[t] = lin.get(t, 1<<t) ^ lin.get(c, 1<<c)
                elif op == "CCZ":
                    a, b, c = int(args[0][1:]), int(args[1][1:]), int(args[2][1:])
                    trips.append((lin.get(a, 1<<a), lin.get(b, 1<<b), lin.get(c, 1<<c)))
                    if has_if: bits_used.add(args[-1])
            flat = [v for tr in trips for v in tr]
            b_all = rref_vecs(flat)
            qs_all = qs_of_basis(b_all)
            ccz_events.append({
                "start": st_L, "end": en_L, "n": len(trips), "dim": len(b_all),
                "qs": qs_all, "ver": tuple(nl_ver[q] for q in qs_all),
                "bits": sorted(bits_used)[:4],
            })
    cur_ccz = []


with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < 54145: continue
        s = raw.rstrip()
        if not s: continue
        p = s.split(); op = p[0]
        has_if = ("if" in p)
        if op == "PUSH_CONDITION":
            flush_prod(L)
            depth += 1
            if L >= 82200000: ccz_buf.append((L, op, p[1:], has_if))
            continue
        elif op == "POP_CONDITION":
            if depth > 0: depth -= 1
            if L >= 82200000: ccz_buf.append((L, op, p[1:], has_if))
            continue

        # Update conservative clean-|0> and nl_ver tracking!
        if op == "HMR" or op == "R":
            q = int(p[1][1:])
            if depth == 0 and not has_if:
                flush_prod(L)
                clean[q] = True
            else:
                clean[q] = False
            nl_ver[q] += 1
        elif op == "SWAP":
            a, b = int(p[1][1:]), int(p[2][1:])
            if depth == 0 and not has_if:
                clean[a], clean[b] = clean[b], clean[a]
            else:
                clean[a] = clean[b] = False
            nl_ver[a] += 1; nl_ver[b] += 1
        elif op == "X":
            q = int(p[1][1:])
            clean[q] = False
        elif op == "CX":
            c, t = int(p[1][1:]), int(p[2][1:])
            if not clean[c] or depth > 0 or has_if:
                clean[t] = False
            if depth > 0 or has_if:
                nl_ver[t] += 1
        elif op == "CCX":
            a, b, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            if (not clean[a] and not clean[b]) or depth > 0 or has_if:
                clean[t] = False
            nl_ver[t] += 1

        if L < 82200000:
            continue

        ccz_buf.append((L, op, p[1:], has_if))
        if op == "CCZ" and not (99789000 <= L <= 104790000 and depth == 1):
            if cur_ccz and L - ccz_last_L > 1500:
                flush_ccz()
            cur_ccz.append((L, s))
            ccz_last_L = L
        elif cur_ccz and L - ccz_last_L > 1500:
            flush_ccz()

        if depth == 0 and not has_if and op in ("CX", "X", "CCX", "SWAP"):
            if op == "CCX":
                if cur_start is None:
                    cur_start = L
                    cur_clean_entry = sum(clean)
                cur_ccx += 1
            if cur_start is not None or len(cur_ops) < 1500:
                cur_ops.append((L, op, p[1:]))
                if cur_start is None and len(cur_ops) > 1500:
                    cur_ops = cur_ops[-800:]
        elif depth == 0 and op not in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT", "NEG", "Z", "CZ"):
            flush_prod(L)

flush_prod(133000000)
flush_ccz()
kmx_3fb.unlink()
log(f"Pass 1 complete! prod_events={len(prod_events)}, ccz_events(>=10)={len(ccz_events)}")

# 1. Group prod_events into ACROSS-HMR shared-scalar chains!
# Two events share a live scalar if they have the SAME (qs, ver) on either L or R!
# Wait: inside a burst, `ver` was snapshotted AFTER the burst, and if the scalar was only read (never CCX/HMR/SWAP target),
# its `nl_ver` NEVER changes across the ENTIRE chain of k products!!
scalar_groups_12 = collections.defaultdict(list)
scalar_groups_24 = collections.defaultdict(list)
for idx, ev in enumerate(prod_events):
    for side, rk, qs, ver in (("L", ev["rkL"], ev["l_qs"], ev["verL"]), ("R", ev["rkR"], ev["r_qs"], ev["verR"])):
        if rk == 12 and len(qs) == 12:
            scalar_groups_12[(qs, ver)].append((idx, side, ev))
        elif rk == 24 and len(qs) == 24:
            scalar_groups_24[(qs, ver)].append((idx, side, ev))

log("=== 1A. ACROSS-HMR SHARED-SCALAR GF(2^12) GROUPS (k >= 2!) ===")
g12_hits = []
for (qs, ver), items in sorted(scalar_groups_12.items(), key=lambda kv: -len(kv[1])):
    if len(items) < 2: continue
    sts = [x[2]["start"] for x in items]
    ens = [x[2]["end"] for x in items]
    cleans = [x[2]["clean_entry"] for x in items]
    ns = [x[2]["n"] for x in items]
    rec = {"k": len(items), "qs": list(qs), "span": [min(sts), max(ens)], "ns": ns, "min_clean": min(cleans), "max_clean": max(cleans)}
    g12_hits.append(rec)
    if len(g12_hits) <= 30:
        log(f"  GF12 k={len(items):2d}: span=[{min(sts):9d}..{max(ens):9d}] (gap={max(ens)-min(sts):8d}) | ns={ns[:10]} | clean=[{min(cleans)}..{max(cleans)}] | qs={list(qs)}")
log(f"  Total GF12 shared-scalar groups (k>=2): {len(g12_hits)} (k>=4: {sum(1 for r in g12_hits if r['k']>=4)}, k>=7: {sum(1 for r in g12_hits if r['k']>=7)})")

log("=== 1B. ACROSS-HMR SHARED-SCALAR GF(2^24) GROUPS (k >= 2!) ===")
g24_hits = []
for (qs, ver), items in sorted(scalar_groups_24.items(), key=lambda kv: -len(kv[1])):
    if len(items) < 2: continue
    sts = [x[2]["start"] for x in items]
    ens = [x[2]["end"] for x in items]
    cleans = [x[2]["clean_entry"] for x in items]
    ns = [x[2]["n"] for x in items]
    rec = {"k": len(items), "qs": list(qs), "span": [min(sts), max(ens)], "ns": ns, "min_clean": min(cleans), "max_clean": max(cleans)}
    g24_hits.append(rec)
    if len(g24_hits) <= 30:
        log(f"  GF24 k={len(items):2d}: span=[{min(sts):9d}..{max(ens):9d}] (gap={max(ens)-min(sts):8d}) | ns={ns[:10]} | clean=[{min(cleans)}..{max(cleans)}] | qs={list(qs)[:10]}...")
log(f"  Total GF24 shared-scalar groups (k>=2): {len(g24_hits)} (k>=4: {sum(1 for r in g24_hits if r['k']>=4)}, k>=7: {sum(1 for r in g24_hits if r['k']>=7)})")

# 2. Check ALL consecutive/nearby CCZ clusters for shared live qubits (same (q, ver) >= 12 qubits!!)!
log("=== 2. CCZ CLUSTER SHARED-LIVE-REGISTER CHECK (LINEARITY-OF-TRACE MERGING!) ===")
ccz_pairs = []
for i in range(len(ccz_events)):
    ei = ccz_events[i]
    si = set(zip(ei["qs"], ei["ver"]))
    for j in range(i + 1, len(ccz_events)):
        ej = ccz_events[j]
        if ej["start"] - ei["end"] > 500000:
            break
        sj = set(zip(ej["qs"], ej["ver"]))
        ov = si & sj
        if len(ov) >= 12:
            rec = {"i": i, "j": j, "li": ei["start"], "lj": ej["start"], "ni": ei["n"], "nj": ej["n"], "ov_live": len(ov), "bits_i": ei["bits"], "bits_j": ej["bits"]}
            ccz_pairs.append(rec)
            if len(ccz_pairs) <= 30:
                log(f"  CCZ LIVE OVERLAP: #{i}(@{ei['start']}, n={ei['n']}, d={ei['dim']}) & #{j}(@{ej['start']}, n={ej['n']}, d={ej['dim']}): {len(ov)} SAME live (q,ver) qubits!! bits={ei['bits']} vs {ej['bits']}")
log(f"  Total CCZ pairs with >=12 shared unmodified live qubits within 500k lines: {len(ccz_pairs)}")

# Also print ALL 6x42 and 6x10 CCZ clusters details!
log("=== ALL 42-CCZ AND 10-CCZ CLUSTERS ===")
for ev in ccz_events:
    if ev["n"] in (42, 10, 99, 198):
        log(f"  @{ev['start']:9d}..{ev['end']:9d}: n={ev['n']:3d}, dim={ev['dim']:3d}, qs({len(ev['qs'])})={ev['qs'][:12]}..., bits={ev['bits']}")

(WORK / "wave3_strike_h_report.json").write_text(json.dumps({
    "g12_hits": g12_hits[:50], "g24_hits": g24_hits[:50], "ccz_pairs": ccz_pairs[:50],
    "ccz_events": [{"start": e["start"], "end": e["end"], "n": e["n"], "dim": e["dim"], "bits": e["bits"]} for e in ccz_events],
}, indent=2))
log("ALL DONE!")
