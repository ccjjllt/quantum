"""Dissect 3fb3bafb's giant unconditional CCX rounds (128,438T = 40.6% of circuit!),
GF(2^k) arithmetic atoms (99T, 70T, 42T, 25T, 15T), T25->T70->T99 macro layout,
AND full forward+reverse dirty-target CCZ->2*CZ audit across all 6,716 CCZs.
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
TMP = Path("/tmp/giant_tensor")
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

# ==============================================================================
# PASS 1: Single scan from first quantum op:
#  (a) Find ALL unconditional CCX rounds + macro token stream around T99/T70/T25
#  (b) Track exact linear frames L[0..899] for full forward + reverse CCZ->2*CZ audit!
# ==============================================================================
FIRST_Q = 82302070

# Linear-frame tracking using 128-bit random XOR fingerprints (O(1) per CX instead of 300k-bit bigints!).
import random as _rnd
_rng128 = _rnd.Random(20261201)
CONST1_FP = _rng128.getrandbits(128) | 1
L_state = [_rng128.getrandbits(128) | 1 for _ in range(NQ)]
def _fresh_fp():
    return _rng128.getrandbits(128) | 1
# Track which qubits currently hold a given symbolic value (only for fast lookup at CCZ/CCX)
val_qubits = collections.defaultdict(set)
for q in range(NQ):
    val_qubits[L_state[q]].add(q)

# Last write line of every classical bit (for checking condition availability/stability)
bit_last_write = {}

# Forward CCX product map: (min_v, max_v) -> list of (line, target_q, cond_tuple, src_t_was_zero, target_before_v)
# Keep most recent 2 per pair to avoid memory bloat.
fwd_ccx_prod = {}

# Reverse-pending CCZs: pair (min_v, max_v) -> list of ccz_idx
rev_pending = collections.defaultdict(list)
ccz_records = []  # list of dicts for ALL 6,716 CCZs

# Unconditional CCX round detection
all_rounds = []  # (start_line, end_line, ccx_count)
cur_round_start = None
cur_round_end = None
cur_round_ccx = 0

# Token stream for macro inspection (HMR runs, CCX rounds, CCZ, cond blocks)
macro_tokens = []
hmr_run = 0
hmr_start = None

cond_stack = []
NON_CLIFF_BREAK = {"HMR", "R", "CCZ", "PUSH_CONDITION", "POP_CONDITION", "CSWAP"}


def flush_round():
    global cur_round_start, cur_round_end, cur_round_ccx
    if cur_round_ccx > 0:
        all_rounds.append((cur_round_start, cur_round_end, cur_round_ccx))
        macro_tokens.append(("T", cur_round_start, cur_round_end, cur_round_ccx))
        cur_round_start = None
        cur_round_end = None
        cur_round_ccx = 0


def flush_hmr():
    global hmr_run, hmr_start
    if hmr_run > 0:
        macro_tokens.append(("H", hmr_start, hmr_run))
        hmr_run = 0
        hmr_start = None


def set_q(q: int, new_v: int):
    old_v = L_state[q]
    if old_v == new_v:
        return
    s = val_qubits.get(old_v)
    if s is not None:
        s.discard(q)
        if not s:
            del val_qubits[old_v]
    L_state[q] = new_v
    val_qubits[new_v].add(q)


log("Starting Pass 1 (full symbolic frame + round discovery + forward/reverse CCZ audit) ...")
with open(kmx_3fb) as f:
    for line_no, raw in enumerate(f):
        if line_no < FIRST_Q:
            continue
        p = raw.split()
        if not p:
            continue
        op = p[0]

        # Fast-path unconditional CX (85% of all quantum lines!)
        if op == "CX" and len(p) == 3 and not cond_stack:
            c = int(p[1][1:])
            t = int(p[2][1:])
            set_q(t, L_state[t] ^ L_state[c])
            continue

        # Check inline condition
        inline_cond = ()
        if len(p) >= 2 and p[-2] == "if":
            inline_cond = (p[-1],)
            p_core = p[:-2]
        else:
            p_core = p
        eff_cond = tuple(cond_stack) + inline_cond

        if op == "CX":
            # Conditional CX: invalidates target linearly unless we mint fresh nonlinear ID
            t = int(p_core[2][1:])
            set_q(t, _fresh_fp())
            continue

        if op == "X":
            q = int(p_core[1][1:])
            if not eff_cond:
                set_q(q, L_state[q] ^ CONST1_FP)
            else:
                set_q(q, _fresh_fp())
            continue

        if op == "SWAP":
            q1, q2 = int(p_core[1][1:]), int(p_core[2][1:])
            if not eff_cond:
                v1, v2 = L_state[q1], L_state[q2]
                set_q(q1, v2)
                set_q(q2, v1)
            else:
                set_q(q1, _fresh_fp())
                set_q(q2, _fresh_fp())
            continue

        if op in ("Z", "CZ", "NEG"):
            continue

        if op in ("BIT_STORE0", "BIT_STORE1", "BIT_INVERT", "BIT_AND", "BIT_OR", "BIT_XOR", "BIT_COPY"):
            if len(p_core) >= 2 and p_core[1].startswith("b"):
                bit_last_write[p_core[1]] = line_no
            continue

        if op == "PUSH_CONDITION":
            flush_round(); flush_hmr()
            cond_stack.append(p[-1])
            continue

        if op == "POP_CONDITION":
            flush_round(); flush_hmr()
            if cond_stack:
                cond_stack.pop()
            continue

        if op == "HMR":
            flush_round()
            q = int(p_core[1][1:])
            b = p_core[2]
            bit_last_write[b] = line_no
            set_q(q, 0)  # HMR resets qubit to |0>!
            if not eff_cond:
                if hmr_run == 0:
                    hmr_start = line_no
                hmr_run += 1
            continue

        if op == "R":
            flush_round(); flush_hmr()
            q = int(p_core[1][1:])
            set_q(q, 0)
            continue

        if op == "CCX":
            flush_hmr()
            c1, c2, t = int(p_core[1][1:]), int(p_core[2][1:]), int(p_core[3][1:])
            v1, v2 = L_state[c1], L_state[c2]
            vt = L_state[t]
            pair = (v1, v2) if v1 <= v2 else (v2, v1)

            if not eff_cond:
                if cur_round_ccx == 0:
                    cur_round_start = line_no
                cur_round_end = line_no
                cur_round_ccx += 1

            # Check REVERSE pending CCZs matching this CCX pair!
            if pair in rev_pending:
                for ccz_idx in rev_pending[pair]:
                    rec = ccz_records[ccz_idx]
                    if rec["rev_match"] is not None:
                        continue
                    # Check if eff_cond is compatible (empty or subset of ccz cond)
                    ccz_cond_set = set(rec["cond"])
                    cond_ok = (len(eff_cond) == 0) or set(eff_cond).issubset(ccz_cond_set)
                    # Check if any bit in ccz_cond was overwritten since ccz_line!
                    bits_stable = True
                    for cb in rec["cond"]:
                        bname = cb.lstrip("!")
                        if bit_last_write.get(bname, -1) > rec["ccz_line"]:
                            bits_stable = False
                            break
                    # Check which third operand corresponds to this pair!
                    third_v = rec["pair_to_third"][pair]
                    held_qs = sorted(val_qubits.get(third_v, ()))
                    # Exclude t itself (though t changes during CCX, before/after CZ t q_c requires q_c != t!)
                    held_other = [q for q in held_qs if q != t]
                    rec["rev_match"] = {
                        "rev_line": line_no,
                        "rev_t": t,
                        "rev_cond": list(eff_cond),
                        "cond_ok": cond_ok,
                        "bits_stable": bits_stable,
                        "third_held_qs": held_other[:5],
                        "actionable": bool(cond_ok and bits_stable and len(held_other) > 0),
                    }

            # Record forward CCX product (only if unconditional or matching cond)
            if not eff_cond:
                # Save current held qubits for nothing yet; just record pair -> (line, t, vt==0)
                fwd_ccx_prod[pair] = (line_no, t, vt == 0)

            # Update target qubit to fresh nonlinear ID (since CCX adds nonlinear product)
            set_q(t, _fresh_fp())
            continue

        if op == "CCZ":
            flush_round(); flush_hmr()
            q0, q1, q2 = int(p_core[1][1:]), int(p_core[2][1:]), int(p_core[3][1:])
            v0, v1, v2 = L_state[q0], L_state[q1], L_state[q2]
            tri = [(v0, v1, v2), (v0, v2, v1), (v1, v2, v0)]
            pair_to_third = {}
            fwd_match = None
            for va, vb, vc in tri:
                pr = (va, vb) if va <= vb else (vb, va)
                pair_to_third[pr] = vc
                if pr in fwd_ccx_prod and fwd_match is None:
                    src_line, src_t, src_t_zero = fwd_ccx_prod[pr]
                    # Check if all cond bits were ALREADY written BEFORE src_line (Wait: bit_last_write is current!)
                    all_cond_ready_at_src = all(
                        bit_last_write.get(cb.lstrip("!"), -1) < src_line
                        for cb in eff_cond
                    )
                    fwd_match = {
                        "src_line": src_line,
                        "src_t": src_t,
                        "src_t_zero": src_t_zero,
                        "dist": line_no - src_line,
                        "all_cond_ready_at_src": all_cond_ready_at_src,
                    }

            ccz_idx = len(ccz_records)
            ccz_records.append({
                "ccz_line": line_no,
                "qs": [q0, q1, q2],
                "cond": list(eff_cond),
                "fwd_match": fwd_match,
                "rev_match": None,
                "pair_to_third": pair_to_third,
            })
            # Register for future reverse CCX matching (only for non-MBUC / conditional or all CCZs!)
            for pr in pair_to_third:
                rev_pending[pr].append(ccz_idx)
            continue

        if op == "CSWAP":
            flush_round(); flush_hmr()
            q1, q2 = int(p_core[2][1:]), int(p_core[3][1:])
            set_q(q1, _fresh_fp())
            set_q(q2, _fresh_fp())
            continue

flush_round(); flush_hmr()

# Summarize CCZ audit!
n_ccz = len(ccz_records)
fwd_hits = [r for r in ccz_records if r["fwd_match"] is not None]
fwd_ready = [r for r in fwd_hits if r["fwd_match"]["all_cond_ready_at_src"]]
rev_hits = [r for r in ccz_records if r["rev_match"] is not None]
rev_actionable = [r for r in rev_hits if r["rev_match"]["actionable"]]
rev_stable = [r for r in rev_hits if r["rev_match"]["bits_stable"]]
rev_held = [r for r in rev_hits if len(r["rev_match"]["third_held_qs"]) > 0]
either_actionable = [r for r in ccz_records if (r["fwd_match"] and r["fwd_match"]["all_cond_ready_at_src"]) or (r["rev_match"] and r["rev_match"]["actionable"])]

log(f"Pass 1 done! Total rounds={len(all_rounds)}, Total CCZs={n_ccz}")
log(f"  CCZ forward matches: {len(fwd_hits)} (cond_ready_at_src: {len(fwd_ready)})")
log(f"  CCZ REVERSE matches: {len(rev_hits)} (bits_stable: {len(rev_stable)}, third_held: {len(rev_held)}, ACTIONABLE: {len(rev_actionable)})")

# Summarize rounds by size
size_cnt = collections.Counter(c for _, _, c in all_rounds)
size_toff = collections.Counter()
for _, _, c in all_rounds:
    size_toff[c] += c
log("Top 20 round sizes by total Toffolis:", size_toff.most_common(20))

# ==============================================================================
# PASS 2: Extract EXACT bilinear tensors for representative rounds + T25->T70->T99 macro dump!
# ==============================================================================
# Select target rounds to inspect in full detail!
targets = []
wanted_sizes = {
    2940: 1,
    1653: 1,
    1470: 2,
    1466: 1,
    1428: 1,
    1134: 2,
    966: 1,
    99: 3,
    70: 3,
    42: 3,
    25: 3,
    15: 3,
}
picked_counts = collections.Counter()
for idx_r, (sL, eL, cnt) in enumerate(all_rounds):
    if cnt in wanted_sizes and picked_counts[cnt] < wanted_sizes[cnt]:
        # Expand window backward/forward slightly? No, exact round [sL, eL] starts at first CCX;
        # wait: setup CXs for first CCX happen BEFORE sL! So grab from prev_round_end + 1 (capped at 5000 lines before sL)
        # to next_round_start - 1 (capped at 5000 lines after eL), stopping at any HMR/CCZ/PUSH/POP!
        targets.append({
            "round_idx": idx_r,
            "ccx_count": cnt,
            "sL": sL,
            "eL": eL,
            "win_s": max(FIRST_Q, sL - 4000),
            "win_e": eL + 4000,
            "name": f"R{idx_r}_{cnt}T_{picked_counts[cnt]}",
        })
        picked_counts[cnt] += 1

log(f"Selected {len(targets)} representative rounds for exact bilinear tensor extraction.")
# Sort non-overlapping windows (or handle overlapping cleanly)
round_ops = {t["name"]: [] for t in targets}

# Also dump macro token sequences around first 5 T99 occurrences!
t99_macro_windows = []
for ti, tok in enumerate(macro_tokens):
    if tok[0] == "T" and tok[3] == 99 and len(t99_macro_windows) < 6:
        lo = max(0, ti - 25)
        hi = min(len(macro_tokens), ti + 25)
        t99_macro_windows.append({
            "token_idx": ti,
            "t99_line": tok[1],
            "window": [list(x) for x in macro_tokens[lo:hi]],
        })

# Read ops for each target window in one linear scan!
active_ranges = sorted((t["win_s"], t["win_e"], t["name"]) for t in targets)
min_w = min(r[0] for r in active_ranges)
max_w = max(r[1] for r in active_ranges)

with open(kmx_3fb) as f:
    for line_no, raw in enumerate(f):
        if line_no < min_w:
            continue
        if line_no > max_w:
            break
        for ws, we, name in active_ranges:
            if ws <= line_no <= we:
                round_ops[name].append((line_no, raw.strip()))

# Analyze each target round: trim window at nearest non-Clifford break BEFORE sL and AFTER eL!
def analyze_round(t: dict, ops: list):
    sL, eL = t["sL"], t["eL"]
    # Find last break strictly before sL and first break strictly after eL
    start_idx = 0
    end_idx = len(ops)
    for i, (ln, s) in enumerate(ops):
        op = s.split()[0]
        if ln < sL and op in ("HMR", "R", "CCZ", "CCX", "CSWAP", "PUSH_CONDITION", "POP_CONDITION"):
            start_idx = i + 1
        elif ln > eL and op in ("HMR", "R", "CCZ", "CCX", "CSWAP", "PUSH_CONDITION", "POP_CONDITION"):
            end_idx = i
            break
    sub = ops[start_idx:end_idx]

    # Track exact affine GF(2) state over initial wires (bit 0 = const 1, bit q+1 = q at start of window)
    # Wait: what if CCX target is later used as CCX control (depth > 1)? Track nonlinear IDs too!
    st = {}
    nl_count = 0
    nl_sources = {}  # nl_bit -> (ccx_idx, L_mask, R_mask)
    ccx_list = []
    used_as_nl_ctrl = 0

    def get_v(q):
        v = st.get(q)
        if v is None:
            v = 1 << (q + 1)
            st[q] = v
        return v

    # To keep linear-effect after CCX clean, separate linear part (bits 0..NQ) and nonlinear product bits (bits >= NQ+1)!
    LIN_MASK = (1 << (NQ + 1)) - 1
    out_acc = collections.defaultdict(int)  # prod_idx -> output bitmask over NQ+1.. wait: track via reverse or adjoint!
    # Actually, computing EXACT output wire mapping is super clean if we track which CCX product bit ends up in each final qubit!
    # At the end of `sub`, st[q] has:
    #   - linear bits (0..NQ): net Clifford map of the round
    #   - product bits (NQ+1 + k): exact set of output qubits that receive CCX #k!!
    # WAIT A SECOND! That handles ALL post-CCX CX uncomputations & fan-outs AUTOMATICALLY and EXACTLY!!
    for ln, s in sub:
        p = s.split()
        op = p[0]
        if op == "CX":
            c, q = int(p[1][1:]), int(p[2][1:])
            st[q] = get_v(q) ^ get_v(c)
        elif op == "X":
            q = int(p[1][1:])
            st[q] = get_v(q) ^ 1
        elif op == "SWAP":
            q1, q2 = int(p[1][1:]), int(p[2][1:])
            v1, v2 = get_v(q1), get_v(q2)
            st[q1], st[q2] = v2, v1
        elif op == "CCX":
            c1, c2, q = int(p[1][1:]), int(p[2][1:]), int(p[3][1:])
            v1, v2 = get_v(c1), get_v(c2)
            if (v1 >> (NQ + 1)) or (v2 >> (NQ + 1)):
                used_as_nl_ctrl += 1
            k = len(ccx_list)
            ccx_list.append((v1, v2))
            st[q] = get_v(q) ^ (1 << (NQ + 1 + k))

    # Extract final output mask for each CCX #k!
    # Product bit (NQ+1+k) appears in st[q] for all final qubits q where product k lands!
    out_masks = [0] * len(ccx_list)
    for q, v in st.items():
        prod_bits = v >> (NQ + 1)
        while prod_bits:
            lsb = prod_bits & -prod_bits
            k = lsb.bit_length() - 1
            out_masks[k] |= (1 << q)
            prod_bits ^= lsb

    # Linear part of each CCX input
    in_L = [v1 & LIN_MASK for v1, _ in ccx_list]
    in_R = [v2 & LIN_MASK for _, v2 in ccx_list]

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
        return len(piv), sorted(piv.values())

    def support_bits(mask):
        res = []
        m = mask
        while m:
            lsb = m & -m
            res.append(lsb.bit_length() - 1)
            m ^= lsb
        return res

    # Union of input qubits (ignore const bit 0 when listing wires, track const separately)
    L_union = 0
    R_union = 0
    O_union = 0
    has_const_L = any(v & 1 for v in in_L)
    has_const_R = any(v & 1 for v in in_R)
    for v1, v2, vo in zip(in_L, in_R, out_masks):
        L_union |= (v1 >> 1)
        R_union |= (v2 >> 1)
        O_union |= vo

    L_wires = support_bits(L_union)
    R_wires = support_bits(R_union)
    O_wires = support_bits(O_union)
    in_wires = sorted(set(L_wires) | set(R_wires))

    rk_L, _ = gf2_rank(in_L)
    rk_R, _ = gf2_rank(in_R)
    rk_in, _ = gf2_rank(in_L + in_R)
    rk_O, _ = gf2_rank(out_masks)

    # Connected components of CCXs by SHARED OUTPUT WIRES!
    # (Tells us immediately if a 1470T/2940T/1653T round splits into independent output words or overlaps!)
    wire_to_ccx = collections.defaultdict(list)
    for k, vo in enumerate(out_masks):
        for q in support_bits(vo):
            wire_to_ccx[q].append(k)
    visited = [False] * len(ccx_list)
    out_comps = []
    for k in range(len(ccx_list)):
        if visited[k]:
            continue
        comp_k = []
        comp_o = 0
        comp_l = 0
        comp_r = 0
        q_bfs = collections.deque([k])
        visited[k] = True
        while q_bfs:
            u = q_bfs.popleft()
            comp_k.append(u)
            comp_o |= out_masks[u]
            comp_l |= (in_L[u] >> 1)
            comp_r |= (in_R[u] >> 1)
            for qw in support_bits(out_masks[u]):
                for nb in wire_to_ccx[qw]:
                    if not visited[nb]:
                        visited[nb] = True
                        q_bfs.append(nb)
        # Ranks inside this output-connected component
        c_rkL, _ = gf2_rank([in_L[u] for u in comp_k])
        c_rkR, _ = gf2_rank([in_R[u] for u in comp_k])
        c_rkIn, _ = gf2_rank([in_L[u] for u in comp_k] + [in_R[u] for u in comp_k])
        c_rkO, _ = gf2_rank([out_masks[u] for u in comp_k])
        out_comps.append({
            "ccx": len(comp_k),
            "out_wires": comp_o.bit_count(),
            "out_rank": c_rkO,
            "L_rank": c_rkL,
            "R_rank": c_rkR,
            "in_rank": c_rkIn,
            "L_wires": comp_l.bit_count(),
            "R_wires": comp_r.bit_count(),
            "L_R_overlap": (comp_l & comp_r).bit_count(),
        })
    out_comps.sort(key=lambda x: -x["ccx"])

    # Also check exact bilinear map equivalence for small clean rounds (ccx <= 120) or first 1653/1466/2940
    # Compact coordinate encoding using sorted wire lists!
    compact_terms = None
    if len(ccx_list) <= 1700 and used_as_nl_ctrl == 0:
        in_map = {q: i for i, q in enumerate(in_wires)}
        out_map = {q: i for i, q in enumerate(O_wires)}
        def remap_in(v):
            m = 0
            c = v & 1
            for q in support_bits(v >> 1):
                m |= (1 << in_map[q])
            return (c, hex(m))
        def remap_out(v):
            m = 0
            for q in support_bits(v):
                m |= (1 << out_map[q])
            return hex(m)
        # Save full compact terms for ONE of each key type (15, 25, 42, 70, 99, 1466, 1653, 1470, 1134)!
        if t["name"].endswith("_0") and t["ccx_count"] in (15, 25, 42, 70, 99, 1466, 1653, 1470, 1134):
            compact_terms = [
                [remap_in(in_L[k]), remap_in(in_R[k]), remap_out(out_masks[k])]
                for k in range(len(ccx_list))
            ]

    # Check if linear part of net Clifford map is identity (or permutation) on non-output wires
    summary = {
        "name": t["name"],
        "ccx_count": len(ccx_list),
        "sL": sL,
        "eL": eL,
        "window_ops": len(sub),
        "used_as_nl_ctrl": used_as_nl_ctrl,
        "has_const_L": has_const_L,
        "has_const_R": has_const_R,
        "num_L_wires": len(L_wires),
        "num_R_wires": len(R_wires),
        "num_in_wires": len(in_wires),
        "num_O_wires": len(O_wires),
        "L_R_wire_overlap": len(set(L_wires) & set(R_wires)),
        "in_O_wire_overlap": len(set(in_wires) & set(O_wires)),
        "rk_L": rk_L,
        "rk_R": rk_R,
        "rk_in": rk_in,
        "rk_O": rk_O,
        "num_out_components": len(out_comps),
        "out_components_top20": out_comps[:20],
    }
    return summary, compact_terms


round_summaries = []
compact_tensors = {}
for t in targets:
    summ, cterms = analyze_round(t, round_ops[t["name"]])
    round_summaries.append(summ)
    if cterms is not None:
        compact_tensors[t["name"]] = {
            "summary": summ,
            "terms": cterms,
        }
    log(f"  {summ['name']:18s}: ccx={summ['ccx_count']:4d} nl={summ['used_as_nl_ctrl']:3d} "
        f"in={summ['num_in_wires']:3d}(rk={summ['rk_in']:3d},L={summ['rk_L']:3d},R={summ['rk_R']:3d}) "
        f"out={summ['num_O_wires']:3d}(rk={summ['rk_O']:3d}) comps={summ['num_out_components']:3d} "
        f"top_comp={summ['out_components_top20'][:3]}")

# Save reports
ccz_report = {
    "total_ccz": n_ccz,
    "fwd_hits": len(fwd_hits),
    "fwd_cond_ready_at_src": len(fwd_ready),
    "rev_hits": len(rev_hits),
    "rev_bits_stable": len(rev_stable),
    "rev_third_held": len(rev_held),
    "rev_actionable": len(rev_actionable),
    "either_actionable": len(either_actionable),
    "fwd_ready_samples": [
        {k: v for k, v in r.items() if k != "pair_to_third"} for r in fwd_ready[:30]
    ],
    "rev_actionable_samples": [
        {k: v for k, v in r.items() if k != "pair_to_third"} for r in rev_actionable[:50]
    ],
    "rev_hits_samples": [
        {k: v for k, v in r.items() if k != "pair_to_third"} for r in rev_hits[:30]
    ],
    "rev_actionable_by_cond": collections.Counter(tuple(r["cond"]) for r in rev_actionable).most_common(30),
}

report = {
    "round_size_toff_top30": size_toff.most_common(30),
    "round_size_cnt_top30": size_cnt.most_common(30),
    "round_summaries": round_summaries,
    "t99_macro_windows": t99_macro_windows,
    "ccz_audit": ccz_report,
}
(WORK / "giant_tensor_report.json").write_text(json.dumps(report, indent=2))
(WORK / "compact_tensors.json").write_text(json.dumps(compact_tensors))
log(f"Saved giant_tensor_report.json + compact_tensors.json ({(WORK / 'compact_tensors.json').stat().st_size / 1e6:.2f} MB)! ALL DONE!")
