"""Complete static census of ALL unconditional CCX rounds in 3fb3bafb (all 318,962 Toffolis!)
by exact algebraic type:
  1. Classify EVERY giant round (>= 84 CCX, plus all 42T/70T/99T/25T/15T) by:
     - exact depth (nl==0 vs nl>0)
     - exact L/R/In/Out GF(2) ranks!
     - exact count of 1-scalar (rk_L <= 12) vs 2-scalar pencil (rk_L <= 24) vs >24!
  2. Dump exact compact tensors of 2940T (87,445,316), 1653T (94,054,484), 1466T (95,085,698), and R5_70T (clean 36->24)!
  3. Count ALL T25 -> ... -> T70 -> ... -> T99 (single-target vs 2-target shared-divisor GF(2^24) closing macros!)
     across the entire circuit so we know the EXACT ceiling of closing317 / closing500 integration!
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
TMP = Path("/tmp/all_rounds")
TMP.mkdir(parents=True, exist_ok=True)


def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)


def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])


COMP = find_file("verify_submission_dqi.py").parent.parent.parent
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
sys.path[:0] = [str(COMP / "kickmix")]
import kickmix as km

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Wrote 3fb3bafb.kmx (Q={NQ}, B={NB})")

# Pass 1: Fast scan from FIRST_Q to collect ALL unconditional CCX segments separated ONLY by HMR/R/CCZ/PUSH/POP/CSWAP!
# Also analyze every segment >= 84 CCX ON THE FLY using local linear state reset at each non-Clifford boundary!
FIRST_Q = 82302070
LIN_MASK = (1 << (NQ + 1)) - 1


def gf2_rank(vecs):
    piv = {}
    for v in vecs:
        vv = v
        while vv:
            msb = vv.bit_length() - 1
            if msb in piv:
                vv ^= piv[msb]
            else:
                piv[msb] = vv
                break
    return len(piv)


# Note: to stay blazingly fast across 49.7M lines, only track local `st` inside each Clifford+CCX segment!
# Reset `st = {}` on EVERY HMR / R / CCZ / PUSH / POP / CSWAP!
st = {}
ccx_in_seg = []  # (v1, v2, is_nl)
seg_start_ccx = None
seg_end_ccx = None
cond_depth = 0

giant_census = []
tok_stream = []  # ("T", cnt, sL, eL) or ("H", run) or ("Z", 1) or ("C", 1)
hmr_run = 0

# Specific special rounds to dump full compact tensors for!
SPECIAL_STARTS = {
    87445316: "G2940",
    94054484: "G1653",
    95085698: "G1466",
}
special_tensors = {}
saved_clean_70 = False


def get_v(q):
    v = st.get(q)
    if v is None:
        v = 1 << (q + 1)
        st[q] = v
    return v


def flush_hmr():
    global hmr_run
    if hmr_run:
        tok_stream.append(("H", hmr_run))
        hmr_run = 0


def flush_seg():
    global st, ccx_in_seg, seg_start_ccx, seg_end_ccx, saved_clean_70
    cnt = len(ccx_in_seg)
    if cnt > 0:
        tok_stream.append(("T", cnt, seg_start_ccx, seg_end_ccx))
        is_special = any(abs(seg_start_ccx - sp) <= 5000 for sp in SPECIAL_STARTS)
        if cnt >= 84 or is_special or (cnt == 70 and not saved_clean_70):
            nl = sum(1 for _, _, flag in ccx_in_seg if flag)
            in_L = [v1 & LIN_MASK for v1, _, _ in ccx_in_seg]
            in_R = [v2 & LIN_MASK for _, v2, _ in ccx_in_seg]
            rkL = gf2_rank(in_L)
            rkR = gf2_rank(in_R)
            rkIn = gf2_rank(in_L + in_R)
            out_masks = [0] * cnt
            for q, v in st.items():
                pb = v >> (NQ + 1)
                while pb:
                    lsb = pb & -pb
                    k = lsb.bit_length() - 1
                    out_masks[k] |= (1 << q)
                    pb ^= lsb
            rkO = gf2_rank(out_masks)
            rec = {
                "ccx": cnt,
                "sL": seg_start_ccx,
                "eL": seg_end_ccx,
                "nl": nl,
                "rkL": rkL,
                "rkR": rkR,
                "rkIn": rkIn,
                "rkO": rkO,
                "mod42": cnt % 42,
            }
            if cnt >= 84:
                giant_census.append(rec)

            # Save compact tensor for special rounds + first clean 70T (nl==0, rkIn==36, rkO==24)!
            save_key = None
            for sp, nm in SPECIAL_STARTS.items():
                if abs(seg_start_ccx - sp) <= 5000 and nm not in special_tensors:
                    save_key = nm
            if cnt == 70 and nl == 0 and rkIn == 36 and rkO == 24 and not saved_clean_70:
                save_key = "CLEAN_70T"
                saved_clean_70 = True
            if save_key is not None:
                # Remap to minimal wire indices
                in_u = 0
                out_u = 0
                for v1, v2, vo in zip(in_L, in_R, out_masks):
                    in_u |= ((v1 >> 1) | (v2 >> 1))
                    out_u |= vo
                in_ws = [q for q in range(NQ) if (in_u >> q) & 1]
                out_ws = [q for q in range(NQ) if (out_u >> q) & 1]
                imap = {q: i for i, q in enumerate(in_ws)}
                omap = {q: i for i, q in enumerate(out_ws)}
                def rm_i(v):
                    m = 0; x = v >> 1
                    while x:
                        lsb = x & -x; m |= (1 << imap[lsb.bit_length() - 1]); x ^= lsb
                    return (v & 1, hex(m))
                def rm_o(v):
                    m = 0; x = v
                    while x:
                        lsb = x & -x; m |= (1 << omap[lsb.bit_length() - 1]); x ^= lsb
                    return hex(m)
                special_tensors[save_key] = {
                    "meta": rec,
                    "n_in": len(in_ws),
                    "n_out": len(out_ws),
                    "terms": [[rm_i(in_L[k]), rm_i(in_R[k]), rm_o(out_masks[k])] for k in range(cnt)],
                }
                log(f"  Captured special tensor {save_key}: {rec}")
    st = {}
    ccx_in_seg = []
    seg_start_ccx = None
    seg_end_ccx = None


log("Scanning 3fb3bafb.kmx for complete round census ...")
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < FIRST_Q:
            continue
        p = raw.split()
        if not p:
            continue
        op = p[0]

        # Fast-path unconditional CX when cond_depth == 0
        if op == "CX" and len(p) == 3 and cond_depth == 0:
            c = int(p[1][1:])
            t = int(p[2][1:])
            st[t] = get_v(t) ^ get_v(c)
            continue

        if op == "PUSH_CONDITION":
            flush_seg(); flush_hmr()
            cond_depth += 1
            tok_stream.append(("PUSH", L))
            continue
        if op == "POP_CONDITION":
            flush_seg(); flush_hmr()
            if cond_depth > 0:
                cond_depth -= 1
            tok_stream.append(("POP", L))
            continue
        if cond_depth > 0:
            continue
        if len(p) >= 2 and p[-2] == "if":
            # Conditional inline gate breaks clean segment if it's CCX/CCZ/SWAP/CX/X
            if op in ("CCX", "CCZ", "CSWAP", "CX", "SWAP", "X", "HMR", "R"):
                flush_seg(); flush_hmr()
            continue

        if op == "X":
            q = int(p[1][1:])
            st[q] = get_v(q) ^ 1
        elif op == "SWAP":
            q1, q2 = int(p[1][1:]), int(p[2][1:])
            st[q1], st[q2] = get_v(q2), get_v(q1)
        elif op == "CCX":
            flush_hmr()
            c1, c2, t = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            v1, v2 = get_v(c1), get_v(c2)
            is_nl = bool((v1 >> (NQ + 1)) or (v2 >> (NQ + 1)))
            k = len(ccx_in_seg)
            if k == 0:
                seg_start_ccx = L
            seg_end_ccx = L
            ccx_in_seg.append((v1, v2, is_nl))
            st[t] = get_v(t) ^ (1 << (NQ + 1 + k))
        elif op == "HMR":
            flush_seg()
            hmr_run += 1
        elif op in ("R", "CCZ", "CSWAP"):
            flush_seg(); flush_hmr()
            tok_stream.append((op, L))

flush_seg(); flush_hmr()

# Aggregate giant_census (>= 84 CCX) by (rkL_bucket, nl==0, mod42==0)!!
buckets = collections.defaultdict(lambda: {"count": 0, "total_ccx": 0, "sizes": collections.Counter()})
for r in giant_census:
    l_bkt = f"L<={12 if r['rkL']<=12 else (24 if r['rkL']<=24 else (48 if r['rkL']<=48 else (84 if r['rkL']<=84 else 'big')))}"
    key = f"{l_bkt}|nl={'0' if r['nl']==0 else 'pos'}|m42={'0' if r['mod42']==0 else 'nz'}"
    b = buckets[key]
    b["count"] += 1
    b["total_ccx"] += r["ccx"]
    b["sizes"][str(r["ccx"])] += 1

log(f"Total rounds >=84 CCX: {len(giant_census)}, total CCX={sum(r['ccx'] for r in giant_census)}")
for k, v in sorted(buckets.items(), key=lambda x: -x[1]["total_ccx"]):
    log(f"  {k:28s}: rounds={v['count']:3d}  total_ccx={v['total_ccx']:7d}  top_sizes={v['sizes'].most_common(6)}")

# Count T99 closing macros!
t99_indices = [i for i, tok in enumerate(tok_stream) if tok[0] == "T" and tok[1] == 99]
# Classify each T99 by whether it's part of a pair (another T99 within 4 tokens!) or standalone,
# and whether preceded by T25..T70/T73!
t99_patterns = collections.Counter()
for i in t99_indices:
    pat = tuple((tok_stream[j][0], tok_stream[j][1] if tok_stream[j][0] in ("T", "H") else 0)
                for j in range(max(0, i - 4), min(len(tok_stream), i + 5)))
    t99_patterns[str(pat)] += 1

log(f"Total T99 rounds: {len(t99_indices)} (total {len(t99_indices)*99} T)")
log("Top 15 T99 local contexts:")
for pat, c in t99_patterns.most_common(15):
    log(f"  {c:3d}x : {pat}")

report = {
    "giant_count": len(giant_census),
    "giant_total_ccx": sum(r["ccx"] for r in giant_census),
    "giant_buckets": {k: {"count": v["count"], "total_ccx": v["total_ccx"], "top_sizes": v["sizes"].most_common(12)} for k, v in buckets.items()},
    "giant_all": giant_census,
    "t99_count": len(t99_indices),
    "t99_top25_contexts": t99_patterns.most_common(25),
}
(WORK / "all_rounds_census.json").write_text(json.dumps(report, indent=2))
(WORK / "special_tensors.json").write_text(json.dumps(special_tensors))
log(f"Saved all_rounds_census.json + special_tensors.json ({(WORK / 'special_tensors.json').stat().st_size / 1e6:.2f} MB)! ALL DONE!")
