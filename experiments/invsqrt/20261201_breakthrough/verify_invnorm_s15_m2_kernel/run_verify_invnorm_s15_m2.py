#!/usr/bin/env python3
"""
Gate A (all 3,133,452 inputs, shots-per-x 1) + Gate B (full 3-salt unmodified
official verify_submission_invsqrt.py across "", "private-1", "private-2")
for invsqrt_invnorm_s15_m2 (07_InvNorm 28 CSWAPs -> 26 CCXs via 3-ancilla
reordered s15 bilinear ALG, saving -2.00 T/shot = -72.00 cost: 60,159.25 -> 60,087.25).
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from collections import Counter
from functools import reduce
from itertools import combinations
from operator import xor
from pathlib import Path

t0 = time.time()

# Locate baseline invsqrt.kmb from attached kernel source
BASE_ZIP = Path("/kaggle/input/vqcc-33-40-sota-deferred-phase-repair/submission.zip")
if not BASE_ZIP.exists():
    cands = list(Path("/kaggle/input").rglob("submission.zip"))
    assert cands, f"Could not find submission.zip under /kaggle/input: {list(Path('/kaggle/input').iterdir())}"
    BASE_ZIP = cands[0]

VERIFIER = Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers/invsqrt/verify_submission_invsqrt.py")
if not VERIFIER.exists():
    cands = list(Path("/kaggle/input").rglob("verify_submission_invsqrt.py"))
    assert cands, "Could not find verify_submission_invsqrt.py"
    VERIFIER = cands[0]

WORK = Path("/kaggle/working")
TMP = Path("/tmp/invnorm_s15_m2")
TMP.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(BASE_ZIP) as zf:
    raw_kmb = zf.read("invsqrt.kmb")
base_sha = hashlib.sha256(raw_kmb).hexdigest()
print(f"[{time.time()-t0:.1f}s] Baseline invsqrt.kmb sha256={base_sha} ({len(raw_kmb)} bytes)", flush=True)
assert base_sha == "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87", f"Unexpected baseline sha: {base_sha}"

base_kmb_path = TMP / "base.kmb"
base_kmx_path = TMP / "base.kmx"
base_kmb_path.write_bytes(raw_kmb)

# Import kickmix from competition verifier environment (sys.path)
km_so = list(Path("/kaggle/input").rglob("kickmix*.so"))
km_dir = str(km_so[0].parent) if km_so else str(VERIFIER.parent.parent)
sys.path.insert(0, km_dir)
import kickmix as km
sub_env = dict(os.environ)
sub_env["PYTHONPATH"] = km_dir + (":" + sub_env["PYTHONPATH"] if sub_env.get("PYTHONPATH") else "")
print(f"Using kickmix from {km_dir}", flush=True)

c_base = km.Circuit.from_file(str(base_kmb_path), format="kmb")
c_base.to_file(str(base_kmx_path), format="kmx")
lines = base_kmx_path.read_text().splitlines()
print(f"[{time.time()-t0:.1f}s] Decoded baseline kmx: {len(lines)} lines", flush=True)

# --- Exact 3-ancilla s15 bilinear compiler for 07_InvNorm [34815..35374) ---
ORIG_GATES = [
    (1, 1), (3, 5), (5, 8), (146, 438), (170, 102), (292, 877),
    (341, 511), (438, 731), (6, 56420), (14, 51815), (204, 66730),
    (409, 65877), (3, 788487)
]
ORIG_PRODS = [1024, 4194304, 265216, 528384, 7000240, 8337786, 1330244, 2641954, 8098910, 1997325]
ORDER_3ANC = [5, 7, 2, 3, 4, 6, 11, 1, 0, 10, 8, 9, 12]

def reorder_alg(gates, products, order, n=10):
    inv = {old: new for new, old in enumerate(order)}
    def remap(mask):
        res = mask & ((1 << n) - 1)
        for old in range(len(gates)):
            if (mask >> (n + old)) & 1:
                res |= 1 << (n + inv[old])
        return res
    ngates = [(gates[old][0], remap(gates[old][1])) for old in order]
    nprods = [remap(p) for p in products]
    for j, (_, a) in enumerate(ngates):
        assert a < (1 << (n + j))
    return ngates, nprods

def bits(x): return [i for i in range(x.bit_length()) if x & (1 << i)]
def xsum(it): return reduce(xor, it, 0)
def piv(cols):
    tab = {}
    for i, v in enumerate(cols):
        h = 1 << i
        while v:
            k = v.bit_length()
            if k not in tab: tab[k] = (v, h); break
            z, b = tab[k]; v ^= z; h ^= b
    return tab
def coeff(v, tab):
    h = 0
    while v: z, b = tab[v.bit_length()]; v ^= z; h ^= b
    return h
def independent(seq):
    r = []; vv = {}
    for v in seq:
        z = v
        while z:
            k = z.bit_length()
            if k not in vv: vv[k] = z; r.append(v); break
            z ^= vv[k]
    return r
def inspan(v, t):
    try: coeff(v, t); return True
    except KeyError: return False

def compile_lane(alg, ins, outs, spare, flags, columns, next_bit_id):
    gates, products = alg
    n = len(ins)
    q = list(ins) + list(spare)
    rows = [1 << i for i in range(n)]
    tables = []
    for e, mask in enumerate(columns):
        vals = [(1 << i) & mask for i in range(n)]
        for m, a in gates:
            vals.append(xsum(vals[i] for i in bits(a)) if (m >> e) & 1 else 0)
        tables.append(vals)
    out = []
    def qop(op, *w): out.append(" ".join([op] + [f"q{i}" for i in w]))
    def cx(c, t): qop("CX", c, t)
    def cond_coeffs(m): return [v for i, v in enumerate(flags) if (m ^ (m >> 1)) >> i & 1]
    def down(want):
        nonlocal rows, next_bit_id
        new = independent(list(want) + rows)
        r = len(rows); k = len(want)
        assert len(new) == r and new[:k] == want
        P = piv(rows); M = [coeff(z, P) for z in new]
        ops = []
        for i in range(r):
            j = next(j for j in range(i, r) if M[j] >> i & 1)
            if j != i: M[i], M[j] = M[j], M[i]; ops.append(("SWAP", q[i], q[j]))
            for j in range(r):
                if i != j and M[j] >> i & 1: M[j] ^= M[i]; ops.append(("CX", q[i], q[j]))
        assert M == [1 << i for i in range(r)]
        slots = list(q); site = {p: p for p in q}
        for op, i, j in reversed(ops):
            if op == "SWAP": site[i], site[j] = site[j], site[i]
            else: qop(op, site[i], site[j])
        q[:] = [site[p] for p in slots]
        for j in range(k, r):
            bid = next_bit_id; next_bit_id += 1
            out.append(f"HMR q{q[j]} b{bid}")
            uses = {}; prevcoef = 0
            for e, vals in enumerate(tables):
                def val(row): return xsum(vals[i] for i in bits(row))
                R = [val(x) for x in want]
                d = val(new[j]) ^ xsum(R[b] for b in bits(prevcoef))
                best = None
                for h in range(k + 1):
                    for cc in combinations(range(k), h):
                        if xsum(R[b] for b in cc) == d:
                            best = sum(1 << b for b in cc); break
                    if best is not None: break
                assert best is not None
                c = prevcoef ^ best; prevcoef = c
                for b in bits(c): uses[q[b]] = uses.get(q[b], 0) ^ (1 << e)
            for w, m in sorted(uses.items()):
                if m & 1: out.append(f"Z q{w} if b{bid}")
                for f in cond_coeffs(m): out.append(f"CZ q{f} q{w} if b{bid}")
        rows = new[:k]
    for j, (m, a) in enumerate(gates):
        low = (1 << (n + j)) - 1; g = low + 1
        F = [v & (2 * g - 1) for _, v in gates[j + 1:]] + [z & (2 * g - 1) for z in products]
        y = next(v for v in F if v & g); b0 = y ^ g
        K = independent([v ^ y if v & g else v for v in F])
        KT = piv(K); AT = piv(K + [a])
        inplace = not inspan(b0, AT)
        if inplace:
            b0 = next((r for r in rows if inspan(r ^ b0, KT)), b0)
            S = independent([r for r in rows if inspan(r, AT)] + K + [a]) + [b0]
            down(S); tar = len(rows) - 1
        else:
            span = K + [b0, a]; T = piv(span)
            down(independent([r for r in rows if inspan(r, T)] + span)); tar = len(rows)
        oi = bits(coeff(a, piv(rows))); assert oi and tar not in oi
        x = q[oi[0]]
        for h in oi[1:]: cx(q[h], x)
        ff = cond_coeffs(m); assert ff
        f = ff[0]
        for b in ff[1:]: cx(b, f)
        if m & 1: qop("X", f)
        qop("CCX", f, x, q[tar])
        if m & 1: qop("X", f)
        for b in reversed(ff[1:]): cx(b, f)
        for h in reversed(oi[1:]): cx(q[h], x)
        if inplace: rows[tar] ^= g
        else: rows.append(g)
    down(products)
    for j, d in enumerate(outs):
        if q[j] != d:
            k = q.index(d); qop("SWAP", q[j], d); q[j], q[k] = q[k], q[j]
    return out, next_bit_id

# Locate exact 07_InvNorm anchor in lines (independent of REGISTER header offset)
anchor_start = lines.index("CX q18 q12", 34700)
anchor_flag_start = lines.index("CX q31 q26", anchor_start)
anchor_flag_end = lines.index("CX q33 q32", anchor_flag_start) + 1
print(f"Found 07_InvNorm slice: [{anchor_start}..{anchor_flag_end}), flag_conv=[{anchor_flag_start}..{anchor_flag_end})", flush=True)
old_block = lines[anchor_start:anchor_flag_end]
assert sum(o.startswith("CSWAP ") for o in old_block) == 28
assert sum(o.startswith("CCX ") for o in old_block) == 0
assert not any(" if " in o for o in old_block)

max_b = max(int(m) for op in lines for m in re.findall(r"\bb(\d+)\b", op))
alg3 = reorder_alg(ORIG_GATES, ORIG_PRODS, ORDER_3ANC)
C_inv = [(1 << (10 - e)) - 1 for e in range(10)] + [0]
FLAGS = [32, 33, 28, 26, 29, 25, 31, 27, 22, 24]
IN_EVEN = [18, 16, 14, 12, 10, 8, 6, 4, 2, 0]
IN_ODD  = [19, 17, 15, 13, 11, 9, 7, 5, 3, 1]
SPARE = [23, 34, 35]

next_b = max_b + 1
ev_ops, next_b = compile_lane(alg3, IN_EVEN, IN_EVEN, SPARE, FLAGS, C_inv, next_b)
od_ops, next_b = compile_lane(alg3, IN_ODD,  IN_ODD,  SPARE, FLAGS, C_inv, next_b)
flag_conv = lines[anchor_flag_start:anchor_flag_end]
new_lines = lines[:anchor_start] + flag_conv + ev_ops + od_ops + lines[anchor_flag_end:]

out_kmx = WORK / "invsqrt_invnorm_s15_m2.kmx"
out_kmb = WORK / "invsqrt.kmb"
out_kmx.write_text("\n".join(new_lines) + "\n")
c_new = km.Circuit.from_file(str(out_kmx), format="kmx")
c_new.to_file(str(out_kmb), format="kmb")
new_sha = hashlib.sha256(out_kmb.read_bytes()).hexdigest()
print(f"[{time.time()-t0:.1f}s] Built {out_kmb} sha256={new_sha} ({out_kmb.stat().st_size} bytes)", flush=True)

# Gate A + Gate B: Unmodified official verify_submission_invsqrt.py across 3 salts!
results = {
    "baseline_sha256": base_sha,
    "candidate_sha256": new_sha,
    "candidate_bytes": out_kmb.stat().st_size,
    "salts": {}
}

# First quick Gate A (--shots-per-x 4 --batch-size 16 across ALL 3,133,452 inputs)
cmd_ga = [sys.executable, str(VERIFIER), str(out_kmb), "--shots-per-x", "4", "--batch-size", "16"]
print(f"\n[{time.time()-t0:.1f}s] Running Gate A (all 3,133,452 inputs, shots-per-x=4, batch=16)...", flush=True)
r_ga = subprocess.run(cmd_ga, capture_output=True, text=True, env=sub_env)
print(r_ga.stdout, flush=True)
if r_ga.stderr: print("STDERR:", r_ga.stderr, flush=True)
assert r_ga.returncode == 0, f"Gate A FAILED rc={r_ga.returncode}"
results["gate_a"] = {"rc": r_ga.returncode, "stdout": r_ga.stdout}

# Now Gate B: FULL 200,540,928 shots (default shots-per-x=64) across 3 salts!
for salt in ["", "private-1", "private-2"]:
    cmd = [sys.executable, str(VERIFIER), str(out_kmb)]
    if salt:
        cmd += ["--salt", salt]
    t_s = time.time()
    print(f"\n[{time.time()-t0:.1f}s] Running Gate B official verifier salt={salt!r}...", flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True, env=sub_env)
    dt = time.time() - t_s
    print(f"[salt={salt!r} done in {dt:.1f}s, rc={r.returncode}]", flush=True)
    print(r.stdout, flush=True)
    if r.stderr: print("STDERR:", r.stderr, flush=True)
    assert r.returncode == 0, f"Gate B FAILED on salt={salt!r} rc={r.returncode}"
    results["salts"][salt] = {"rc": r.returncode, "elapsed_s": round(dt, 2), "stdout": r.stdout}

(WORK / "verify_invnorm_s15_m2_report.json").write_text(json.dumps(results, indent=2))
print(f"\n[{time.time()-t0:.1f}s] ALL 3 SALTS PASSED OFFICIAL VERIFICATION!", flush=True)
