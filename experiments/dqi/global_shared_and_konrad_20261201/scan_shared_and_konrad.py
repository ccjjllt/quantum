"""2-Minute Targeted Audit on 3fb3bafb (900Q):
1. GLOBAL GAP-INDEPENDENT SHARED-SCALAR SCAN across ALL 42-CCX GF(4096) and 99-CCX GF(2^24) rounds!
   - Specifically inspects [92,132,507 .. 92,163,772] (30 consecutive 42-CCX rounds, 1,293 CCXs that ALL repeat
     later in [92.18M..92.99M]!), [128.03M..128.20M] (126 CCX), [109.00M..109.20M] (98 CCX), [119.1M..123.88M],
     and ALL other 42-CCX / 99-CCX clusters — checking exact shared-scalar group sizes (for R_12(7)=285 and
     R_24(7)=660 Fourier packing!) AND checking WHY [92.13M..92.16M] repeats at [92.18M..92.99M]!
2. KONRAD SELECTOR EXACT APPEND CONTRACT:
   - Dumps Pass 3 entry [24466010..24466150], Pass 3 exit [35985750..35985950], Pass 7 exit [82065550..82065800]
     and cleanup [82065700..82163500] to extract exact bit addresses of NORMAL, WORDS, BEST, LAMBDA, MU,
     and exact (a_i, b_i) formula for appending K_extra = 12..18 extra anchors with ZERO FFT rewrite!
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
TMP = Path("/tmp/gshared")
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
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=16)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
reg_ids = {int(str(q)[1:]) for q in syndrome_qubits}
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB})")

# Helper: GF(2) canonical basis of a set of 64-bit ints (strip bit 64 affine constant!)
LOW = (1 << 64) - 1
def rref_sig(vals):
    basis = []
    for v in vals:
        x = v & LOW
        for b in basis:
            if (x ^ b) < x:
                x ^= b
        if x:
            basis.append(x)
            basis.sort(reverse=True)
    # Full RREF so basis is 100% canonical!
    for i in range(len(basis)):
        hb = 1 << (basis[i].bit_length() - 1)
        for j in range(len(basis)):
            if j != i and (basis[j] & hb):
                basis[j] ^= basis[i]
    return tuple(basis)

# ==============================================================================
# PART 1: STREAM KMX -> KONRAD SNIPS + EXACT 42/99-CCX ROUND & SHARED-SCALAR GROUPER
# ==============================================================================
snips = {
    "p2_end_p3_start": (24465950, 24466200, []),
    "p3_end_p4_start": (35985750, 35986050, []),
    "p7_end_cleanup":  (82065550, 82065850, []),
    "sel_tail":        (82163420, 82163510, []),
    "m92_cl8_cl9":     (92132450, 92134100, []),
    "m92_cl8_rev":     (92988480, 92991600, []),
}

rnd = random.Random(20261201).getrandbits
ONE = 1 << 64
h = [0] * NQ
for q in reg_ids:
    h[q] = rnd(64)
memo = {}
def AND(x, y):
    xn, x0, yn, y0 = x >> 64, x & LOW, y >> 64, y & LOW
    if x0 == 0 or y0 == 0 or x0 == y0:
        core = x0 if (x0 == y0) else 0
    else:
        k = (x0, y0) if x0 < y0 else (y0, x0)
        core = memo.get(k)
        if core is None:
            core = memo[k] = rnd(64)
    return core ^ (y0 if xn else 0) ^ (x0 if yn else 0) ^ (ONE if (xn and yn) else 0)

depth = 0
written = []
saved_h = []
def mark_w(q):
    if written:
        if q not in saved_h[-1]: saved_h[-1][q] = h[q]
        written[-1].add(q)

# Segment top-level CCX into tight multiplication chunks (separated by HMR/R/CCZ/PUSH or gap > 180 lines!)
chunks = []
cur = None

def flush_cur():
    global cur
    if cur is not None and cur["cnt"] >= 15:
        sig_a = rref_sig(cur["ha_vals"])
        sig_b = rref_sig(cur["hb_vals"])
        # Note: CCX(a,b,t) can swap a,b on individual gates; compute combined basis too,
        # OR check if ha_vals and hb_vals separate cleanly into 12+12 or 24+24!
        chunks.append({
            "start": cur["start"], "end": cur["end"], "cnt": cur["cnt"],
            "dim_a": len(sig_a), "dim_b": len(sig_b),
            "sig_a": sig_a, "sig_b": sig_b,
            "tgts": sorted(cur["tgts"]),
            "a_qs": sorted(cur["a_qs"]), "b_qs": sorted(cur["b_qs"]),
        })
    cur = None

with open(kmx_3fb) as f:
    for lineno, line in enumerate(f):
        for k, (lo, hi, arr) in snips.items():
            if lo <= lineno < hi:
                arr.append((lineno, line.rstrip()))
        if lineno < 82302070:
            continue

        c0 = line[0]
        if c0 == 'C' and line[1] == 'X' and line[2] == ' ':
            p = line.split()
            if len(p) == 3:
                a = int(p[1][1:]); b = int(p[2][1:])
                mark_w(b); h[b] ^= h[a]
                continue
        if c0 in ('B', 'N', 'I', 'A', 'R', 'D'):
            if line.startswith(("BIT_", "NEG", "INFO_", "APPEND_", "REGISTER", "DEBUG_")):
                continue
        p = line.split()
        if not p: continue
        op = p[0]
        if op == 'PUSH_CONDITION':
            flush_cur()
            saved_h.append({}); depth += 1; written.append(set()); continue
        if op == 'POP_CONDITION':
            if depth:
                depth -= 1; w = written.pop(); sh = saved_h.pop()
                tc = set()
                for q in w:
                    if h[q] != sh.get(q, h[q]):
                        h[q] = rnd(64); tc.add(q)
                if written:
                    for q in tc:
                        if q not in saved_h[-1]: saved_h[-1][q] = sh[q]
                    written[-1] |= tc
            continue
        cond = None
        if len(p) >= 3 and p[-2] == 'if':
            cond = p[-1]; p = p[:-2]
        qs = [int(t[1:]) for t in p[1:] if t[0] == 'q']
        if op in ('Z', 'CZ', 'CCZ', 'Z_POW'):
            if op == 'CCZ': flush_cur()
            continue
        if cond is not None:
            flush_cur()
            tgts = qs[-1:] if op in ('X', 'CX', 'CCX', 'HMR', 'R') else (qs if op == 'SWAP' else qs[1:])
            for q in tgts: mark_w(q); h[q] = rnd(64)
            continue
        if op == 'X':
            t = qs[0]; mark_w(t); h[t] ^= ONE
        elif op == 'CX':
            a, b = qs; mark_w(b); h[b] ^= h[a]
        elif op == 'SWAP':
            a, b = qs; mark_w(a); mark_w(b); h[a], h[b] = h[b], h[a]
        elif op in ('R', 'HMR'):
            flush_cur()
            t = qs[0]; mark_w(t); h[t] = 0
        elif op == 'CCX':
            a, b, t = qs
            if depth == 0:
                if cur is None or lineno - cur["end"] > 220:
                    flush_cur()
                    cur = {"start": lineno, "end": lineno, "cnt": 0, "ha_vals": [], "hb_vals": [],
                           "tgts": set(), "a_qs": set(), "b_qs": set()}
                cur["end"] = lineno; cur["cnt"] += 1
                cur["ha_vals"].append(h[a]); cur["hb_vals"].append(h[b])
                cur["tgts"].add(t); cur["a_qs"].add(a); cur["b_qs"].add(b)
            P = AND(h[a], h[b])
            mark_w(t); h[t] ^= P
        elif op == 'CSWAP':
            flush_cur()
            c, a, b = qs; P = AND(h[c], h[a] ^ h[b]); mark_w(a); mark_w(b); h[a] ^= P; h[b] ^= P
        else:
            flush_cur()
            for q in qs: mark_w(q); h[q] = rnd(64)
flush_cur()

log(f"Extracted {len(chunks)} top-level CCX chunks (>=15 CCX)!")
cnt_hist = collections.Counter(c["cnt"] for c in chunks)
log(f"Top 20 chunk sizes: {cnt_hist.most_common(20)}")

# Group ALL chunks by shared 12-dim or 24-dim input subspace (sig_a or sig_b)!
by_sig12 = collections.defaultdict(list)
by_sig24 = collections.defaultdict(list)
for idx, c in enumerate(chunks):
    if c["dim_a"] == 12: by_sig12[c["sig_a"]].append((idx, "A"))
    if c["dim_b"] == 12 and c["sig_b"] != c["sig_a"]: by_sig12[c["sig_b"]].append((idx, "B"))
    if c["dim_a"] == 24: by_sig24[c["sig_a"]].append((idx, "A"))
    if c["dim_b"] == 24 and c["sig_b"] != c["sig_a"]: by_sig24[c["sig_b"]].append((idx, "B"))

g12 = sorted([(len(v), v) for v in by_sig12.values() if len(v) >= 2 or sum(chunks[i]["cnt"] for i, _ in v) >= 200], key=lambda x: -sum(chunks[i]["cnt"] for i, _ in x[1]))
g24 = sorted([(len(v), v) for v in by_sig24.values() if len(v) >= 2 or sum(chunks[i]["cnt"] for i, _ in v) >= 200], key=lambda x: -sum(chunks[i]["cnt"] for i, _ in x[1]))
log(f"=== GLOBAL 12-DIM SHARED-SCALAR GROUPS (size >= 2): {len(g12)} groups! ===")
g12_out = []
for sz, lst in g12[:40]:
    cs = [chunks[idx] for idx, _ in lst]
    span = cs[-1]["end"] - cs[0]["start"]
    tot_ccx = sum(c["cnt"] for c in cs)
    t_union = set().union(*(c["tgts"] for c in cs))
    # Count how many consecutive sub-windows of chunks have span < 200k!
    subgroups = []
    cur_sg = [cs[0]]
    for c in cs[1:]:
        if c["start"] - cur_sg[-1]["end"] < 50000:
            cur_sg.append(c)
        else:
            subgroups.append((len(cur_sg), cur_sg[0]["start"], cur_sg[-1]["end"], sum(x["cnt"] for x in cur_sg),
                              len(set().union(*(x["tgts"] for x in cur_sg)))))
            cur_sg = [c]
    subgroups.append((len(cur_sg), cur_sg[0]["start"], cur_sg[-1]["end"], sum(x["cnt"] for x in cur_sg),
                      len(set().union(*(x["tgts"] for x in cur_sg)))))
    g12_out.append({"size": sz, "tot_ccx": tot_ccx, "span": span, "t_union": len(t_union), "subgroups": subgroups,
                    "cnts": [c["cnt"] for c in cs[:20]]})
    log(f"  G12 sz={sz:2d} tot_ccx={tot_ccx:5d} t_union={len(t_union):3d} span={span:9d} subgroups={subgroups[:5]}")

log(f"=== GLOBAL 24-DIM SHARED-SCALAR GROUPS (size >= 2): {len(g24)} groups! ===")
g24_out = []
for sz, lst in g24[:40]:
    cs = [chunks[idx] for idx, _ in lst]
    span = cs[-1]["end"] - cs[0]["start"]
    tot_ccx = sum(c["cnt"] for c in cs)
    t_union = set().union(*(c["tgts"] for c in cs))
    subgroups = []
    cur_sg = [cs[0]]
    for c in cs[1:]:
        if c["start"] - cur_sg[-1]["end"] < 50000:
            cur_sg.append(c)
        else:
            subgroups.append((len(cur_sg), cur_sg[0]["start"], cur_sg[-1]["end"], sum(x["cnt"] for x in cur_sg),
                              len(set().union(*(x["tgts"] for x in cur_sg)))))
            cur_sg = [c]
    subgroups.append((len(cur_sg), cur_sg[0]["start"], cur_sg[-1]["end"], sum(x["cnt"] for x in cur_sg),
                      len(set().union(*(x["tgts"] for x in cur_sg)))))
    g24_out.append({"size": sz, "tot_ccx": tot_ccx, "span": span, "t_union": len(t_union), "subgroups": subgroups,
                    "cnts": [c["cnt"] for c in cs[:20]]})
    log(f"  G24 sz={sz:2d} tot_ccx={tot_ccx:5d} t_union={len(t_union):3d} span={span:9d} subgroups={subgroups[:5]}")

# Inspect [92,130,000 .. 92,170,000] chunks specifically!
c92 = [c for c in chunks if 92130000 <= c["start"] <= 92170000]
log(f"=== CHUNKS IN [92,130,000 .. 92,170,000]: {len(c92)} chunks, total CCX={sum(c['cnt'] for c in c92)} ===")
for c in c92[:35]:
    log(f"  [{c['start']}..{c['end']}] cnt={c['cnt']:3d} dim_a={c['dim_a']:2d} dim_b={c['dim_b']:2d} tgts={len(c['tgts']):2d}")

# Save full report + snips
report = {
    "n_chunks": len(chunks),
    "cnt_hist": cnt_hist.most_common(30),
    "g12": g12_out,
    "g24": g24_out,
    "c92": [{"start": c["start"], "end": c["end"], "cnt": c["cnt"], "dim_a": c["dim_a"], "dim_b": c["dim_b"],
             "tgts": c["tgts"]} for c in c92],
    "snips": {k: v[2] for k, v in snips.items()},
}
out = WORK / "global_shared_and_konrad_report.json"
out.write_text(json.dumps(report, indent=2))
log(f"Saved {out} ({out.stat().st_size:,} bytes)")
