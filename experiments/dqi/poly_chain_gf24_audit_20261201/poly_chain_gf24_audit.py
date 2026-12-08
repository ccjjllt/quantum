"""Dissect the TWO #1-scale targets discovered by deep_goldmine on 3fb3bafb:
1. Full DAG & live-consumer trace of ALL >=168-CCX rounds (esp. the 103,656-CCX chained degree-1
   polynomial multiplications 92.5M..93.5M & reverse mirror 129M..131M, e.g. 92891252 -> 92943406 -> 92992803!).
   Checks whether consecutive (a_0 + a_1 X) * B(X) rounds can be fused via (A_1 * A_2) * B (-1,302 CCX/pair!)
   or subproduct-tree batched!
2. Full census of ALL 99-CCX / 198-CCX GF(2^24) shared-scalar chains (esp. 89.92M..90.88M 7x198 CCX with
   union_L_dim=48, 91.31M..91.62M 4x198 CCX, and ALL reverse mirrors!) to check exact independence &
   reorderability for R_24(7)=660 (-33 CCX per 7-word group) or D16 paired 165 (-33 CCX per pair)!
3. Exact check of ALL 42-T and 99-T atoms across the ENTIRE circuit grouped by identical 12-bit / 24-bit
   scalar fingerprint (even across non-adjacent rounds where the scalar survives unchanged!).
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
TMP = Path("/tmp/poly_gf24")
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
NQ = circ.num_qubits
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
log(f"Exported 3fb3bafb.kmx (Q={NQ})")

def gf2_basis(vals):
    piv = {}
    for v in vals:
        x = v
        while x:
            p = x.bit_length() - 1
            if p not in piv:
                piv[p] = x
                break
            x ^= piv[p]
    return piv

def basis_key(piv):
    # Canonical RREF tuple of a GF(2) subspace (in 128-bit fingerprint space!)
    ps = sorted(piv.keys())
    rows = {p: piv[p] for p in ps}
    for i, p in enumerate(ps):
        v = rows[p]
        for p2 in ps[:i]:
            if (v >> p2) & 1:
                v ^= rows[p2]
        rows[p] = v
    return tuple(rows[p] for p in ps)

def union_dim(p1, p2):
    piv = dict(p1)
    for x in p2.values():
        while x:
            p = x.bit_length() - 1
            if p not in piv:
                piv[p] = x
                break
            x ^= piv[p]
    return len(piv)

# Single pass over kmx_3fb tracking:
#  1) 128-bit random XOR fingerprint (modulo X flips) for every wire
#  2) Exact tag of WHICH round_id created each nonlinear bit! (Store a small bitset/set of round_ids per wire?
#     Even faster: store a 64-bit bloom/round-id set as frozenset of at most 16 recent round_ids, OR just track
#     every wire's fingerprint + a secondary 64-bit random tag per round? No: tracking exact set of round_ids
#     on each wire with XOR? Wait: in GF(2), XORing two wires unions their dependencies (or cancels on uncompute!).
#     For exact consumer trace of the 1470T/1428T/198T rounds, we can assign a SEPARATE bitmask bit (1 << k)
#     for the ~200 big rounds! Python 250-bit int XOR is O(1) and 100% EXACT — including cancellations on uncompute!)
#     WAIT: XORing round-tag bitmask cancels if a round's output is XORed twice, whereas `nl` bits are distinct.
#     Better yet: for EVERY big round `r`, track a UNIQUE random 128-bit mask `round_sig[r]` XORed onto every
#     output wire? No, each CCX gets a fresh random 128-bit fp, and we ALSO keep a per-wire `dep_mask` (int)
#     that ORs? No, OR never cancels on uncompute! Instead, for exact consumer trace of our 20 key rounds
#     (e.g. 92.5M..93.5M and 89.9M..91.7M), just record each CCX's fresh nl_fp -> round_id, and check exact
#     membership? Wait: linear combinations XOR nl_fps together!
#     SOLUTION: Give EACH of the ~200 big rounds a 12-bit / 1-bit per-round random projection? Even simpler:
#     in pass 1 collect all >=84-CCX rounds (exact start/end, L/R fingerprints, gap op histograms, 42-T and 99-T
#     atom breakdown); THEN in pass 2 do an EXACT bit-level dependency trace for the two focused windows:
#       Window A: [92,000,000 .. 94,000,000] (polynomial chain 92891252 -> 92943406 -> 92992803!)
#       Window B: [89,800,000 .. 91,800,000] (7x198 and 4x198 GF(2^24) chains!)
#     AND also check ALL identical 24-bit and 12-bit L/R subspaces across the ENTIRE circuit!

FIRST_Q = 82302070
rng = random.Random(998877)
state_fp = [rng.getrandbits(128) | 1 for _ in range(NQ)]
cur_depth = 0

rounds = []
cur_ccx = []
cur_L, cur_R = [], []
cur_s, cur_e = -1, -1
gap_ops = collections.Counter()

def flush_round():
    global cur_ccx, cur_L, cur_R, cur_s, cur_e, gap_ops
    if len(cur_ccx) >= 84:
        lb = gf2_basis(cur_L)
        rb = gf2_basis(cur_R)
        rounds.append({
            "idx": len(rounds),
            "start": cur_s, "end": cur_e, "n_ccx": len(cur_ccx),
            "rk_L": len(lb), "rk_R": len(rb),
            "L_key": basis_key(lb) if len(lb) <= 48 else None,
            "R_key": basis_key(rb) if len(rb) <= 48 else None,
            "L_piv": lb if len(lb) <= 48 else None,
            "R_piv": rb if len(rb) <= 48 else None,
            "gap_before": dict(gap_ops),
            "L_fps": cur_L if (len(cur_ccx) in (99, 198, 297, 396) or len(cur_ccx) >= 420) else [],
            "R_fps": cur_R if (len(cur_ccx) in (99, 198, 297, 396) or len(cur_ccx) >= 420) else [],
        })
        gap_ops = collections.Counter()
    elif len(cur_ccx) > 0:
        gap_ops["CCX_small"] += len(cur_ccx)
    cur_ccx, cur_L, cur_R = [], [], []
    cur_s, cur_e = -1, -1

winA_lines = []  # [92,400,000 .. 93,600,000]
winB_lines = []  # [89,900,000 .. 91,700,000]

with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < FIRST_Q:
            continue
        if 92400000 <= L <= 93600000:
            winA_lines.append((L, raw.strip()))
        elif 89900000 <= L <= 91700000:
            winB_lines.append((L, raw.strip()))
        p = raw.split()
        if not p:
            continue
        op = p[0]
        if op == "PUSH_CONDITION":
            if cur_depth == 0: flush_round()
            cur_depth += 1
            gap_ops["PUSH"] += 1
            continue
        if op == "POP_CONDITION":
            if cur_depth > 0: cur_depth -= 1
            continue
        has_if = (len(p) >= 2 and p[-2] == "if")
        if cur_depth == 0 and not has_if:
            if op == "CX":
                state_fp[int(p[2][1:])] ^= state_fp[int(p[1][1:])]
            elif op == "SWAP":
                a, b = int(p[1][1:]), int(p[2][1:])
                state_fp[a], state_fp[b] = state_fp[b], state_fp[a]
            elif op in ("X", "Z", "CZ"):
                pass
            elif op in ("R", "HMR"):
                flush_round()
                gap_ops[op] += 1
                state_fp[int(p[1][1:])] = 0
            elif op == "CCX":
                a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                if not cur_ccx:
                    cur_s = L
                cur_e = L
                cur_ccx.append(L)
                cur_L.append(state_fp[a])
                cur_R.append(state_fp[b])
                state_fp[c] ^= rng.getrandbits(128) | 1
            elif op == "CCZ":
                flush_round()
                gap_ops["CCZ"] += 1
            elif op in ("H", "S", "M", "CSWAP"):
                flush_round()
                gap_ops[op] += 1
                for tok in p[1:]:
                    if tok.startswith("q"):
                        state_fp[int(tok[1:])] = rng.getrandbits(128) | 1
        else:
            if cur_depth == 0:
                flush_round()
            gap_ops[f"cond_{op}"] += 1
            if op == "CCX":
                state_fp[int(p[3][1:])] ^= rng.getrandbits(128) | 1
            elif op in ("R", "HMR"):
                state_fp[int(p[1][1:])] = 0

flush_round()
log(f"Pass 1 done: {len(rounds)} rounds (>=84 CCX), winA={len(winA_lines)}, winB={len(winB_lines)}")

# ------------------------------------------------------------------------------
# ANALYSIS 1: GLOBAL SHARED-SCALAR 99-CCX (GF(2^24)) CHAINS & CLUSTERS!
# ------------------------------------------------------------------------------
# Break EVERY 99/198/297/396-CCX round into its 99-CCX chunks and group ALL 99-CCX chunks globally
# by EXACT 24-bit L_key or R_key!!
gf24_atoms = []
for r in rounds:
    if r["n_ccx"] % 99 == 0 and r["L_fps"]:
        n_ch = r["n_ccx"] // 99
        for c in range(n_ch):
            sl = slice(99*c, 99*(c+1))
            lb = gf2_basis(r["L_fps"][sl])
            rb = gf2_basis(r["R_fps"][sl])
            gf24_atoms.append({
                "r_idx": r["idx"], "start": r["start"], "end": r["end"], "n_ccx": r["n_ccx"],
                "ch": c, "rkL": len(lb), "rkR": len(rb),
                "Lk": basis_key(lb) if len(lb) == 24 else None,
                "Rk": basis_key(rb) if len(rb) == 24 else None,
            })

by_scalar24 = collections.defaultdict(list)
for a in gf24_atoms:
    if a["Lk"] is not None:
        by_scalar24[("L", a["Lk"])].append(a)
    if a["Rk"] is not None:
        by_scalar24[("R", a["Rk"])].append(a)

# Deduplicate groups by exact set of (r_idx, ch)
gf24_groups = []
for (side, _), items in by_scalar24.items():
    if len(items) >= 2:
        gf24_groups.append({
            "side": side,
            "count": len(items),
            "first_start": items[0]["start"],
            "last_end": items[-1]["end"],
            "span_ops": items[-1]["end"] - items[0]["start"],
            "rounds": [(x["r_idx"], x["start"], x["n_ccx"], x["ch"]) for x in items],
        })
gf24_groups.sort(key=lambda g: (-g["count"], g["first_start"]))
gf24_count_hist = collections.Counter(g["count"] for g in gf24_groups)
total_gf24_sav_k7 = sum(33 * (g["count"] // 7) for g in gf24_groups)
log(f"GF(2^24) atoms={len(gf24_atoms)}, shared-scalar groups (>=2)={len(gf24_groups)}, hist={dict(gf24_count_hist)}, max_k7_sav={total_gf24_sav_k7}")
for g in gf24_groups[:15]:
    log(f"  GF24 group side={g['side']} cnt={g['count']} span={g['span_ops']:,} starts={[x[1] for x in g['rounds'][:8]]}")

# Also check ALL 42-T atoms inside >=420-CCX rounds for global shared 12-bit scalars!
gf12_by_scalar = collections.defaultdict(list)
for r in rounds:
    if r["n_ccx"] >= 420 and r["n_ccx"] % 42 == 0 and r["L_fps"]:
        n_ch = r["n_ccx"] // 42
        for c in range(n_ch):
            sl = slice(42*c, 42*(c+1))
            lb = gf2_basis(r["L_fps"][sl])
            rb = gf2_basis(r["R_fps"][sl])
            if len(lb) == 12:
                gf12_by_scalar[("L", basis_key(lb))].append((r["idx"], r["start"], c))
            if len(rb) == 12:
                gf12_by_scalar[("R", basis_key(rb))].append((r["idx"], r["start"], c))
gf12_shared_hist = collections.Counter(len(v) for v in gf12_by_scalar.values() if len(v) >= 2)
log(f"GF(2^12) across >=420T rounds global shared-12bit hist: {dict(gf12_shared_hist)}")

# ------------------------------------------------------------------------------
# ANALYSIS 2: EXACT BIT-LEVEL DAG OF WINDOW B [89,900,000 .. 91,700,000] (7x198 & 4x198 GF(2^24) CHAINS!)
# ------------------------------------------------------------------------------
def trace_window_dag(lines, label, min_ccx=84):
    # Track exact linear state over initial 900 wires PLUS one bit per round!
    # Actually track EACH round's output wires as a distinct symbolic group tag!
    # Wait: assign each CCX in round `r` a unique symbolic bit `NQ + ccx_id`, and map `ccx_id -> r`!
    # That gives 100% EXACT bit-level dependency (which rounds feed L, R of round r2, AND which rounds
    # get HMR/R-erased in each gap!!).
    st = [1 << q for q in range(NQ)]
    ccx_owner = []  # ccx_id -> r_idx
    w_rounds = []
    cur_c = []
    cur_s = -1
    cur_e = -1
    cur_d = 0
    gap_hmr_owners = collections.Counter()
    gap_r_owners = collections.Counter()
    gap_op_cnt = collections.Counter()

    def mask_owners(m):
        nl = m >> NQ
        owners = set()
        # Iterate set bits of nl fast!
        while nl:
            lsb = nl & -nl
            cid = lsb.bit_length() - 1
            owners.add(ccx_owner[cid])
            nl ^= lsb
        return owners

    def flush():
        nonlocal cur_c, cur_s, cur_e, gap_hmr_owners, gap_r_owners, gap_op_cnt
        if len(cur_c) >= min_ccx:
            r_idx = len(w_rounds)
            L_own = collections.Counter()
            R_own = collections.Counter()
            for a_m, b_m, cid in cur_c:
                ccx_owner[cid] = r_idx
                for o in mask_owners(a_m): L_own[o] += 1
                for o in mask_owners(b_m): R_own[o] += 1
            w_rounds.append({
                "r": r_idx, "start": cur_s, "end": cur_e, "n_ccx": len(cur_c),
                "L_from_rounds": dict(L_own), "R_from_rounds": dict(R_own),
                "gap_before_ops": dict(gap_op_cnt),
                "gap_before_HMR_of_rounds": dict(gap_hmr_owners),
                "gap_before_R_of_rounds": dict(gap_r_owners),
            })
            gap_hmr_owners = collections.Counter()
            gap_r_owners = collections.Counter()
            gap_op_cnt = collections.Counter()
        else:
            # Assign owner = -1 (small gap CCX)
            for _, _, cid in cur_c:
                ccx_owner[cid] = -1
            if cur_c:
                gap_op_cnt["small_CCX"] += len(cur_c)
        cur_c = []
        cur_s = cur_e = -1

    for L, line in lines:
        p = line.split()
        if not p: continue
        op = p[0]
        if op == "PUSH_CONDITION":
            if cur_d == 0: flush()
            cur_d += 1
            gap_op_cnt["PUSH"] += 1
            continue
        if op == "POP_CONDITION":
            if cur_d > 0: cur_d -= 1
            continue
        has_if = (len(p) >= 2 and p[-2] == "if")
        if cur_d == 0 and not has_if:
            if op == "CX":
                st[int(p[2][1:])] ^= st[int(p[1][1:])]
            elif op == "SWAP":
                a, b = int(p[1][1:]), int(p[2][1:])
                st[a], st[b] = st[b], st[a]
            elif op in ("X", "Z", "CZ"):
                pass
            elif op == "HMR":
                flush()
                q = int(p[1][1:])
                gap_op_cnt["HMR"] += 1
                for o in mask_owners(st[q]): gap_hmr_owners[o] += 1
                st[q] = 0
            elif op == "R":
                flush()
                q = int(p[1][1:])
                gap_op_cnt["R"] += 1
                for o in mask_owners(st[q]): gap_r_owners[o] += 1
                st[q] = 0
            elif op == "CCX":
                a, b, c = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
                if not cur_c: cur_s = L
                cur_e = L
                cid = len(ccx_owner)
                ccx_owner.append(-2)  # provisional
                cur_c.append((st[a], st[b], cid))
                st[c] ^= (1 << (NQ + cid))
            elif op == "CCZ":
                flush()
                gap_op_cnt["CCZ"] += 1
            elif op in ("H", "S", "M", "CSWAP"):
                flush()
                gap_op_cnt[op] += 1
        else:
            if cur_d == 0: flush()
            gap_op_cnt[f"c_{op}"] += 1
            if op == "CCX":
                cid = len(ccx_owner); ccx_owner.append(-1)
                st[int(p[3][1:])] ^= (1 << (NQ + cid))
            elif op in ("R", "HMR"):
                st[int(p[1][1:])] = 0
    flush()
    # At end of window, see which rounds' outputs are STILL LIVE on the 900 wires!
    surviving = collections.Counter()
    for q in range(NQ):
        for o in mask_owners(st[q]):
            surviving[o] += 1
    log(f"DAG {label}: {len(w_rounds)} rounds, surviving at window end: {dict(surviving)}")
    for wr in w_rounds:
        log(f"  r{wr['r']:2d} [{wr['start']}..{wr['end']}] n={wr['n_ccx']:4d} L<-{wr['L_from_rounds']} R<-{wr['R_from_rounds']} | gap_HMR={wr['gap_before_HMR_of_rounds']} gap_R={wr['gap_before_R_of_rounds']} gap_ops={wr['gap_before_ops']}")
    return {"rounds": w_rounds, "surviving_at_end": dict(surviving)}

dag_A = trace_window_dag(winA_lines, "WinA_PolyChain_92.4M_93.6M", min_ccx=84)
dag_B = trace_window_dag(winB_lines, "WinB_GF24Chain_89.9M_91.7M", min_ccx=84)

# Also summarize ALL >=420-CCX rounds across the ENTIRE circuit!
all_big420 = [
    {"idx": r["idx"], "start": r["start"], "end": r["end"], "n_ccx": r["n_ccx"],
     "rk_L": r["rk_L"], "rk_R": r["rk_R"], "gap_before": r["gap_before"]}
    for r in rounds if r["n_ccx"] >= 420
]
log(f"Total >=420-CCX rounds across entire circuit: {len(all_big420)}, sum CCX = {sum(x['n_ccx'] for x in all_big420)}")

out = {
    "gf24_atoms_count": len(gf24_atoms),
    "gf24_shared_hist": dict(gf24_count_hist),
    "gf24_max_k7_sav": total_gf24_sav_k7,
    "gf24_groups_top30": gf24_groups[:30],
    "gf12_global_shared_hist": dict(gf12_shared_hist),
    "dag_A_poly_chain": dag_A,
    "dag_B_gf24_chain": dag_B,
    "all_big420_rounds": all_big420,
}
(WORK / "poly_chain_gf24_report.json").write_text(json.dumps(out, indent=2))
log("DONE! Wrote poly_chain_gf24_report.json")
