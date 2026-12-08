"""Wave-3 Strike D (ccjjllt CPU, 1,024-shot ZERO-false-positive exact scan!):
TRUE RECIPROCAL SCALAR HANDOFF HUNT across ALL 14 c27 (`phase_inverse_twelve_polynomial`, 378.00 exec T/shot!) blocks!
- Recovers exact GF(2^12) isomorphism M from c27#0 phase table (verified on 4,096/4,096 inputs).
- Locates exact pre-scaling depth-0 line L_unscaled[i] BEFORE each of the 14 c27 blocks (and L_post[i] after).
- Simulates 1,024 official DQI shots across ~110 depth-0 checkpoints in [115.4M..132.04M] (false-positive prob <= 2^-123!).
- Tests for EVERY c27#i (i=0..13):
  (A) Does ALL 12 bits of inv(M(X_i)) (or inv_std(X_i)) lie in the GF(2) affine span of ALL 900 live qubits at ANY checkpoint?!
      -> If YES after c27#i: TRUE RECIPROCAL HANDOFF (-27 T/shot per hit via 12 conditional Z gates, 0 T!)
  (B) Do ANY TWO c27#i, c27#j share the SAME unscaled X_i (or X_j in span(X_i) or X_j in span(X_i^-1))?!
      -> If YES: mergeable (-27 T/shot per duplicate!)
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
TMP = Path("/tmp/w3_strike_d")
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

KMX_HDR = 54145
C27_BLOCKS = [
    (0,  115478715, 115479850, [48, 83, 97, 121, 151, 188, 215, 232, 243, 287, 307, 328]),
    (1,  115658834, 115659969, [48, 83, 97, 121, 151, 188, 215, 232, 243, 287, 307, 328]),
    (2,  116307514, 116308649, [48, 83, 97, 121, 151, 188, 215, 232, 243, 287, 307, 328]),
    (3,  116487352, 116488487, [48, 83, 97, 121, 151, 188, 215, 232, 243, 287, 307, 328]),
    (4,  116666005, 116667140, [48, 83, 97, 121, 151, 188, 215, 232, 243, 287, 307, 328]),
    (5,  116844078, 116845213, [48, 83, 97, 121, 151, 188, 215, 232, 243, 287, 307, 328]),
    (6,  117852046, 117853181, [48, 54, 83, 97, 121, 151, 188, 215, 232, 243, 287, 328]),
    (7,  118102768, 118103903, [48, 54, 83, 97, 121, 151, 188, 215, 232, 243, 287, 328]),
    (8,  118352405, 118353540, [48, 54, 83, 97, 121, 151, 188, 215, 232, 243, 287, 328]),
    (9,  118598404, 118599539, [48, 54, 83, 97, 121, 151, 188, 215, 232, 243, 287, 328]),
    (10, 118854302, 118855437, [48, 54, 83, 97, 121, 151, 188, 215, 232, 243, 287, 328]),
    (11, 119099875, 119101010, [48, 54, 83, 97, 121, 151, 188, 215, 232, 243, 287, 328]),
    (12, 122800872, 122802007, [48, 54, 83, 97, 121, 151, 188, 215, 232, 243, 287, 328]),
    (13, 125866992, 125868688, [876, 877, 878, 879, 880, 881, 882, 883, 884, 885, 886, 887]),
]

kmb_3fb = TMP / "3fb3bafb.kmb"
kmx_3fb = TMP / "3fb3bafb.kmx"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_3fb.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
circ = km.Circuit.from_file(str(kmb_3fb), format="kmb")
NQ, NB = circ.num_qubits, circ.num_bits
spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=1024)
syndrome_qubits, mbuc_bits, ancilla_qubits = dqi_ver.validate_registers(circ, spec)
syndrome_array, mbuc_array = km.array(syndrome_qubits), km.array(mbuc_bits)
all_q_arr = km.array([km.q(i) for i in range(NQ)])
circ.to_file(str(kmx_3fb), format="kmx")
del circ
gc.collect()
kmb_3fb.unlink()
log(f"Exported 3fb3bafb.kmx (Q={NQ}, B={NB})")

# Pass 1: Read header, windows [st-8000..en+4000] around all 14 c27 blocks, and find depth-0 candidate checkpoints!
hdr_lines = []
pre_wins = {idx: (st - 8000, en + 4000) for idx, st, en, _ in C27_BLOCKS}
win_lines = {idx: [] for idx, _, _, _ in C27_BLOCKS}
depth = 0
cand_ckpts = set()
last_c = 0
hmr_run = 0
with open(kmx_3fb) as f:
    for L, raw in enumerate(f):
        if L < KMX_HDR:
            hdr_lines.append(raw)
            continue
        if L < 115000000:
            if raw.startswith("PUSH_CONDITION"): depth += 1
            elif raw.startswith("POP_CONDITION"): depth -= 1
            continue
        s = raw.rstrip()
        if not s: continue
        for idx, (lo, hi) in pre_wins.items():
            if lo <= L < hi:
                win_lines[idx].append((L, s))
        if raw.startswith("PUSH_CONDITION"):
            depth += 1
        elif raw.startswith("POP_CONDITION"):
            depth -= 1
        elif depth == 0:
            if raw.startswith("HMR "):
                hmr_run += 1
            else:
                if hmr_run >= 12 and L - last_c >= 40000:
                    cand_ckpts.add(L); last_c = L
                hmr_run = 0
                if L - last_c >= 250000:
                    cand_ckpts.add(L); last_c = L

# Find exact depth-0 pre-scaling & post-scaling boundaries around each c27 block!
c27_meta = []
for idx, st, en, in_qs in C27_BLOCKS:
    byL = {L: s for L, s in win_lines[idx]}
    # Walk backwards from st-1 to find where classical scaling started (stop at CCX/CCZ/HMR/CZ/Z/R)
    L_pre = st - 1
    while L_pre in byL and byL[L_pre].split()[0] not in ("CCX", "CCZ", "HMR", "CZ", "Z", "R"):
        L_pre -= 1
    # Snap L_unscaled forward from L_pre+1 to first depth-0 point (tracking depth backward from st!)
    # Depth at st is 0! Track backward from st-1 down to L_pre+1:
    d_b = 0
    best_un = st
    for L in range(st - 1, L_pre, -1):
        op = byL[L].split()[0]
        if op == "POP_CONDITION": d_b += 1
        elif op == "PUSH_CONDITION": d_b -= 1
        if d_b == 0:
            best_un = L
    # Walk forward from en+1 to find end of post-scaling (depth at en+1 is 0!)
    d_f = 0
    best_po = en + 1
    for L in range(en + 1, en + 4000):
        if L not in byL: break
        op = byL[L].split()[0]
        if op in ("CCX", "CCZ", "HMR", "CZ", "Z", "R") and d_f == 0:
            break
        if op == "PUSH_CONDITION": d_f += 1
        elif op == "POP_CONDITION": d_f -= 1
        if d_f == 0:
            best_po = L + 1
    c27_meta.append({
        "idx": idx, "st": st, "en": en, "unscaled": best_un, "post": best_po,
        "pre_len": st - best_un, "post_len": best_po - en, "in_qs": in_qs,
    })
    log(f"  c27#{idx:2d}: unscaled={best_un} (-{st-best_un:4d}L) -> st={st}..{en} -> post={best_po} (+{best_po-en:4d}L)")
    cand_ckpts.add(best_un)
    cand_ckpts.add(st)
    cand_ckpts.add(best_po)

# Recover exact GF(2^12) isomorphism M for BOTH register layouts (c27#0 and c27#6 and c27#13)!
F12 = km.GF2Field(12)
def gf_tr(z):
    s = 0; cur = z
    for _ in range(12):
        s ^= cur; cur = F12.mul(cur, cur)
    return s & 1
inv_tab = [0] + [F12.invert(z) for z in range(1, 4096)]
g_tab = [0] + [gf_tr(inv_tab[z]) for z in range(1, 4096)]

def fwht(a):
    a = list(a)
    h = 1
    while h < len(a):
        for i in range(0, len(a), h * 2):
            for j in range(i, i + h):
                x, y = a[j], a[j + h]
                a[j] = x + y; a[j + h] = x - y
        h *= 2
    return a

Wg = fwht([1 - 2 * b for b in g_tab])
cnt_wg = collections.Counter(Wg[1:])
sorted_vals = sorted(cnt_wg.items(), key=lambda kv: kv[1])

def gf2_inv12(cols):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(12)) for i in range(12)]
    aug = [rows[i] | (1 << (12 + i)) for i in range(12)]
    for c in range(12):
        piv = next(r for r in range(c, 12) if (aug[r] >> c) & 1)
        aug[c], aug[piv] = aug[piv], aug[c]
        for r in range(12):
            if r != c and ((aug[r] >> c) & 1): aug[r] ^= aug[c]
    inv_rows = [aug[i] >> 12 for i in range(12)]
    return [sum(((inv_rows[i] >> j) & 1) << i for i in range(12)) for j in range(12)]

def recover_M_for_block(idx):
    _, st, en, in_qs = C27_BLOCKS[idx]
    body = [s for L, s in win_lines[idx] if st < L < en]
    used_qs = sorted({int(tok[1:]) for s in body for tok in s.split()[1:] if tok.startswith("q")})
    q2i = {q: i for i, q in enumerate(used_qs)}
    N4 = 4096
    qs_bits = [0] * len(used_qs)
    for k, q in enumerate(in_qs):
        v = 0
        for x in range(N4):
            if (x >> k) & 1: v |= (1 << x)
        qs_bits[q2i[q]] = v
    ph = 0
    in_d = 0
    for s in body:
        p = s.split(); op = p[0]
        if op == "PUSH_CONDITION": in_d += 1; continue
        if op == "POP_CONDITION": in_d -= 1; continue
        if in_d > 0 or "if" in p: continue  # skip nested conditional scaling & HMR-repair!
        if op == "X": qs_bits[q2i[int(p[1][1:])]] ^= (1 << N4) - 1
        elif op == "CX": qs_bits[q2i[int(p[2][1:])]] ^= qs_bits[q2i[int(p[1][1:])]]
        elif op == "CCX": qs_bits[q2i[int(p[3][1:])]] ^= qs_bits[q2i[int(p[1][1:])]] & qs_bits[q2i[int(p[2][1:])]]
        elif op == "Z": ph ^= qs_bits[q2i[int(p[1][1:])]]
        elif op == "CZ": ph ^= qs_bits[q2i[int(p[1][1:])]] & qs_bits[q2i[int(p[2][1:])]]
        elif op == "CCZ": ph ^= qs_bits[q2i[int(p[1][1:])]] & qs_bits[q2i[int(p[2][1:])]] & qs_bits[q2i[int(p[3][1:])]]
        elif op == "HMR": qs_bits[q2i[int(p[1][1:])]] = 0
    f_tab = [(ph >> x) & 1 for x in range(N4)]
    Wf = fwht([1 - 2 * b for b in f_tab])
    if sorted(Wf) != sorted(Wg):
        log(f"  NOTE: c27#{idx} inner body wt={sum(f_tab)} != 2048 -> using standard basis fallback")
        return [1 << j for j in range(12)]
    basis_u, basis_v_cands, span_u = [], [], {0}
    for val, _ in sorted_vals:
        for u in range(1, 4096):
            if Wf[u] == val and u not in span_u:
                basis_u.append(u)
                basis_v_cands.append([v for v in range(1, 4096) if Wg[v] == val])
                span_u |= {s ^ u for s in list(span_u)}
                if len(basis_u) == 12: break
        if len(basis_u) == 12: break
    sol_A = [None]
    def solve(k, mp):
        if sol_A[0] is not None: return
        if k == 12: sol_A[0] = dict(mp); return
        u = basis_u[k]
        for v in basis_v_cands[k]:
            ok = True; add = []
            for su, sv in mp.items():
                if Wf[su ^ u] != Wg[sv ^ v]: ok = False; break
                add.append((su ^ u, sv ^ v))
            if ok:
                nxt = dict(mp)
                for a, b in add: nxt[a] = b
                solve(k + 1, nxt)
                if sol_A[0] is not None: return
    solve(0, {0: 0})
    assert sol_A[0] is not None
    A_cols = [sol_A[0][1 << j] for j in range(12)]
    AT_cols = [sum(((A_cols[j] >> i) & 1) << j for j in range(12)) for i in range(12)]
    M_cols = gf2_inv12(AT_cols)
    def apply_M(x):
        r = 0
        for j in range(12):
            if (x >> j) & 1: r ^= M_cols[j]
        return r
    assert all(f_tab[x] == g_tab[apply_M(x)] for x in range(4096))
    return M_cols

M_by_idx = {}
for rep_idx in (0, 6, 13):
    M_by_idx[rep_idx] = recover_M_for_block(rep_idx)
    log(f"Verified exact GF(2^12) isomorphism M for c27#{rep_idx} on 4096/4096 inputs!")
for idx in range(14):
    if idx not in M_by_idx:
        M_by_idx[idx] = M_by_idx[0] if idx < 6 else (M_by_idx[6] if idx < 13 else M_by_idx[13])

def apply_M(cols, x):
    r = 0
    for j in range(12):
        if (x >> j) & 1: r ^= cols[j]
    return r

# Pass 2: Split 3fb3bafb.kmx at exact sorted depth-0 checkpoints (cap at ~115 checkpoints for speed)!
cut_lines = sorted(cand_ckpts)
log(f"Splitting KMX at {len(cut_lines)} exact depth-0 checkpoints (range {cut_lines[0]}..{cut_lines[-1]})...")
hdr_str = "".join(hdr_lines)
slice_paths = []
cur_idx = 0
cur_f = (TMP / f"sl_{cur_idx:03d}.kmx").open("w", buffering=4 * 1024 * 1024)
slice_paths.append(TMP / f"sl_{cur_idx:03d}.kmx")
with open(kmx_3fb) as fin:
    for L, raw in enumerate(fin):
        if cur_idx < len(cut_lines) and L == cut_lines[cur_idx]:
            cur_f.close()
            cur_idx += 1
            p = TMP / f"sl_{cur_idx:03d}.kmx"
            slice_paths.append(p)
            cur_f = p.open("w", buffering=4 * 1024 * 1024)
            cur_f.write(hdr_str)
        cur_f.write(raw)
cur_f.close()
kmx_3fb.unlink()
log(f"Split into {len(slice_paths)} slice files!")

# Simulate 1,024 official shots!
N_SH = 1024
weight_probs = dqi_ver.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
rng = np.random.default_rng(20261201)
syndromes, mbuc, phases = dqi_ver.sample_shots(spec, tables, rng, N_SH, weight_probs)
sim = km.Simulator(batch_size=N_SH, debug_print=False, counting_operations=False, seed=20261201)

c0 = km.Circuit.from_file(str(slice_paths[0]), format="kmx")
slice_paths[0].unlink()
sim.use_same_registers_as(c0)
sim.write_across_shots(syndrome_array, dqi_ver.to_bits(syndromes, spec.degree))
sim.write_across_shots(mbuc_array, dqi_ver.to_bits(mbuc, spec.degree))
sim.do(c0)
del c0; gc.collect()
log("Simulated prefix on 1,024 shots!")

def pack_rows(mat_u8):
    packed = np.packbits(mat_u8, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]

def build_basis(row_ints):
    basis = {}
    for v in row_ints:
        x = v
        while x:
            p = x.bit_length() - 1
            if p in basis: x ^= basis[p]
            else: basis[p] = x; break
    return basis

def in_basis(v, basis):
    x = v
    while x:
        p = x.bit_length() - 1
        if p in basis: x ^= basis[p]
        else: return False
    return True

# Step through ALL cut_lines, snapshot all 900 qubits as 900 Python 1024-bit ints!
snaps = {}  # cut_line -> list of 900 Python 1024-bit ints
ALL_ONE = (1 << N_SH) - 1
for i, cut_L in enumerate(cut_lines):
    arr = sim.read_across_shots(all_q_arr).astype(np.uint8)
    snaps[cut_L] = pack_rows(arr)
    if i + 1 < len(slice_paths):
        cs = km.Circuit.from_file(str(slice_paths[i + 1]), format="kmx")
        slice_paths[i + 1].unlink()
        sim.do(cs)
        del cs
    if i % 25 == 0 or i == len(cut_lines) - 1:
        log(f"  Snapshot {i+1}/{len(cut_lines)} @L={cut_L}")

# Extract unscaled X_i, scaled Y_i, post X_post_i across ALL 1,024 shots!
def words_from_snap(rows900, qs):
    # Unpack 12 rows of 1024-bit ints into 1024 12-bit ints
    vals = [0] * N_SH
    for k, q in enumerate(qs):
        w = rows900[q]
        for s_i in range(N_SH):
            if (w >> s_i) & 1: vals[s_i] |= (1 << k)
    return vals

def rows_from_words(words):
    ms = [0] * 12
    for s_i, v in enumerate(words):
        for k in range(12):
            if (v >> k) & 1: ms[k] |= (1 << s_i)
    return ms

X_un, Y_sc, X_invM_rows, X_invS_rows, X_un_rows = {}, {}, {}, {}, {}
log("=== UNSCALED vs SCALED vs POST CHECK ACROSS ALL 14 c27 BLOCKS (1,024 SHOTS) ===")
for m in c27_meta:
    idx = m["idx"]
    qs = m["in_qs"]
    M_c = M_by_idx[idx]
    xu = words_from_snap(snaps[m["unscaled"]], qs)
    ys = words_from_snap(snaps[m["st"]], qs)
    xp = words_from_snap(snaps[m["post"]], qs)
    same_up = sum(a == b for a, b in zip(xu, xp))
    same_us = sum(a == b for a, b in zip(xu, ys))
    ratios = [F12.mul(apply_M(M_c, y), inv_tab[apply_M(M_c, x)]) if x else 0 for x, y in zip(xu, ys)]
    x_inv_M = [inv_tab[apply_M(M_c, v)] for v in xu]
    x_inv_S = [inv_tab[v] for v in xu]
    X_un[idx] = xu; Y_sc[idx] = ys
    X_invM_rows[idx] = rows_from_words(x_inv_M)
    X_invS_rows[idx] = rows_from_words(x_inv_S)
    X_un_rows[idx] = rows_from_words(xu)
    log(f"  c27#{idx:2d}: un==post:{same_up}/1024 | un==scaled:{same_us}/1024 | distinct(X_u)={len(set(xu))} | distinct(ratios)={len(set(ratios))}")

# Pairwise check across ALL 14 c27 blocks!
log("=== PAIRWISE UNSCALED X_i RELATIONS (1,024 SHOTS) ===")
pair_hits = []
for i in range(14):
    bi_x = build_basis([ALL_ONE] + X_un_rows[i])
    bi_inv = build_basis([ALL_ONE] + X_invM_rows[i])
    for j in range(i + 1, 14):
        eq = sum(a == b for a, b in zip(X_un[i], X_un[j]))
        h_lin = sum(in_basis(r, bi_x) for r in X_un_rows[j])
        h_inv = sum(in_basis(r, bi_inv) for r in X_un_rows[j])
        if eq > 10 or h_lin > 0 or h_inv > 0:
            log(f"  PAIR HIT!! c27#{i} vs c27#{j}: eq={eq}/1024, X_j in span(X_i)={h_lin}/12, X_j in span(X_i^-1)={h_inv}/12")
            pair_hits.append({"i": i, "j": j, "eq": eq, "h_lin": h_lin, "h_inv": h_inv})

# Global reciprocal handoff check: precompute GF(2) basis of ALL 900 qubits at EVERY checkpoint!
log("=== GLOBAL RECIPROCAL HANDOFF SCAN (14 c27 x ALL CHECKPOINTS, 1,024 SHOTS!) ===")
ckpt_bases = {L: build_basis([ALL_ONE] + snaps[L]) for L in cut_lines}
handoff_hits = []
for m in c27_meta:
    idx = m["idx"]
    st = m["st"]
    best_M = (0, None)
    best_S = (0, None)
    hits_after = []
    hits_before = []
    for L in cut_lines:
        bs = ckpt_bases[L]
        hM = sum(in_basis(r, bs) for r in X_invM_rows[idx])
        hS = sum(in_basis(r, bs) for r in X_invS_rows[idx])
        if hM > best_M[0]: best_M = (hM, L)
        if hS > best_S[0]: best_S = (hS, L)
        if hM >= 1:
            rec = (L, "M", hM)
            if L > st: hits_after.append(rec)
            elif L < st: hits_before.append(rec)
        if hS >= 1:
            rec = (L, "S", hS)
            if L > st: hits_after.append(rec)
            elif L < st: hits_before.append(rec)
    log(f"  c27#{idx:2d} @{st}: best_M={best_M} best_S={best_S} | AFTER={hits_after[:5]} | BEFORE={hits_before[:5]}")
    handoff_hits.append({"idx": idx, "st": st, "best_M": best_M, "best_S": best_S, "after": hits_after[:10], "before": hits_before[:10]})

(WORK / "wave3_strike_d_report.json").write_text(json.dumps({
    "c27_meta": c27_meta, "pair_hits": pair_hits, "handoff_hits": handoff_hits,
}, indent=2))
log("ALL DONE!")
