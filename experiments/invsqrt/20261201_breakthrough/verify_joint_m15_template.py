#!/usr/bin/env python3
"""
Parallel 3-salt official verification for invsqrt_joint_m15:
  - Target 1 [29654..30038): exact 6-row carry-save reduction (18 CCX -> 17 CCX, -1.00 T/shot)
  - Target 2 [30038..30615): exact P26/P34 caching + 1 fair CCZ (31 CCX -> 30 CCX + 1 CCZ, -0.50 T/shot)
Total expected reduction: -1.50 Toffolis/shot = -54.00 cost (60,159.250841 -> ~60,105.250841).
Salt configured by SALT_VAL below.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

SALT_VAL = "__SALT__"
RUN_GATE_A = __RUN_GATE_A__
t0 = time.time()

BASE_ZIP = Path("/kaggle/input/vqcc-33-40-sota-deferred-phase-repair/submission.zip")
if not BASE_ZIP.exists():
    BASE_ZIP = next(Path("/kaggle/input").rglob("submission.zip"))
VERIFIER = Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers/invsqrt/verify_submission_invsqrt.py")
if not VERIFIER.exists():
    VERIFIER = next(Path("/kaggle/input").rglob("verify_submission_invsqrt.py"))

km_so = list(Path("/kaggle/input").rglob("kickmix*.so"))
km_dir = str(km_so[0].parent) if km_so else str(VERIFIER.parent.parent)
sys.path.insert(0, km_dir)
import kickmix as km

sub_env = dict(os.environ)
sub_env["PYTHONPATH"] = km_dir + (":" + sub_env["PYTHONPATH"] if sub_env.get("PYTHONPATH") else "")

WORK = Path("/kaggle/working")
TMP = Path("/tmp/joint_m15")
TMP.mkdir(parents=True, exist_ok=True)

with zipfile.ZipFile(BASE_ZIP) as zf:
    raw_kmb = zf.read("invsqrt.kmb")
base_sha = hashlib.sha256(raw_kmb).hexdigest()
assert base_sha == "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"

base_kmb = TMP / "base.kmb"
base_kmx = TMP / "base.kmx"
base_kmb.write_bytes(raw_kmb)
km.Circuit.from_file(str(base_kmb), format="kmb").to_file(str(base_kmx), format="kmx")
lines = base_kmx.read_text().splitlines()

# --- Part 1: Exact s14_r6 carry-save reduction on [29654..30038) (18 CCX -> 17 CCX) ---
CLEAN = (22, 23, 24, 26, 27, 30, 34, 35)
ONE = 1 << 36
def bits_of(m):
    res = []
    while m:
        v = m & -m; res.append(v.bit_length() - 1); m ^= v
    return res
def par(xs):
    r = 0
    for x in xs: r ^= x
    return r

class Emitter:
    def __init__(self, next_bid):
        self.out = []; self.next_bid = next_bid
    def X(self, q): self.out.append(f"X q{q}")
    def CX(self, c, t): self.out.append(f"CX q{c} q{t}")
    def apply_linear_xor(self, dst, expr):
        for b in bits_of(expr):
            if b == 36: self.X(dst)
            else: self.CX(b, dst)
    def emit_and(self, dst, f1, f2):
        ws1 = set(bits_of(f1[0] & ((1 << 36) - 1))) ^ set(f1[1])
        ws2 = set(bits_of(f2[0] & ((1 << 36) - 1))) ^ set(f2[1])
        p1 = None; p2 = None
        for a in sorted(ws1 - ws2):
            p1 = a; p2 = next(iter(sorted(ws2))); break
        else:
            for b in sorted(ws2 - ws1):
                p2 = b; p1 = next(iter(sorted(ws1))); break
            else:
                raise AssertionError(f"Overlapping forms {ws1} {ws2}")
        order = [(f1, p1, ws1), (f2, p2, ws2)] if p1 not in ws2 else [(f2, p2, ws2), (f1, p1, ws1)]
        undos = []
        for (lm, lw), pv, ws in order:
            u = []
            for o in sorted(ws):
                if o != pv: self.out.append(f"CX q{o} q{pv}"); u.append(f"CX q{o} q{pv}")
            if lm & ONE: self.out.append(f"X q{pv}"); u.append(f"X q{pv}")
            undos.append(u[::-1])
        self.out.append(f"CCX q{p1} q{p2} q{dst}")
        for u in reversed(undos): self.out.extend(u)
        return (f1, f2)
    def emit_maj(self, dst, f_a, f_b, f_c):
        f_ac = (f_a[0] ^ f_c[0], tuple(sorted(set(f_a[1]) ^ set(f_c[1]))))
        f_bc = (f_b[0] ^ f_c[0], tuple(sorted(set(f_b[1]) ^ set(f_c[1]))))
        for w in sorted(set(bits_of(f_c[0] & ((1 << 36) - 1))) ^ set(f_c[1])):
            self.out.append(f"CX q{w} q{dst}")
        if f_c[0] & ONE: self.out.append(f"X q{dst}")
        self.emit_and(dst, f_ac, f_bc)
        return (f_c, f_ac, f_bc)
    def _emit_phase_linear(self, f, bid):
        ws = sorted(set(bits_of(f[0] & ((1 << 36) - 1))) ^ set(f[1]))
        for w in ws: self.out.append(f"Z q{w} if b{bid}")
        if f[0] & ONE: self.out.append(f"NEG if b{bid}")
    def _emit_phase_and(self, f1, f2, bid):
        ws1 = sorted(set(bits_of(f1[0] & ((1 << 36) - 1))) ^ set(f1[1]))
        ws2 = sorted(set(bits_of(f2[0] & ((1 << 36) - 1))) ^ set(f2[1]))
        h1 = bool(f1[0] & ONE); h2 = bool(f2[0] & ONE)
        z_set = set(); cz_set = set(); neg = False
        if h1 and h2: neg = not neg
        if h1:
            for w in ws2: z_set ^= {w}
        if h2:
            for w in ws1: z_set ^= {w}
        for u in ws1:
            for v in ws2:
                if u == v: z_set ^= {u}
                else: cz_set ^= {(u, v) if u < v else (v, u)}
        if neg: self.out.append(f"NEG if b{bid}")
        for w in sorted(z_set): self.out.append(f"Z q{w} if b{bid}")
        for u, v in sorted(cz_set): self.out.append(f"CZ q{u} q{v} if b{bid}")
    def erase_and(self, w, desc):
        bid = self.next_bid; self.next_bid += 1
        self.out.append(f"HMR q{w} b{bid}")
        self._emit_phase_and(desc[0], desc[1], bid)
    def erase_maj(self, w, desc):
        bid = self.next_bid; self.next_bid += 1
        self.out.append(f"HMR q{w} b{bid}")
        self._emit_phase_linear(desc[0], bid)
        self._emit_phase_and(desc[1], desc[2], bid)

def F(mask, *live): return (mask, tuple(sorted(live)))

def build_rewrite6(next_bid):
    def Q(i): return 1 << i
    A = [Q(8)^Q(9), Q(7)^Q(9), Q(6)^Q(9), Q(5)^Q(9), Q(4)^Q(9), Q(3)^Q(9)]
    B = [Q(9)^Q(10), Q(10)^Q(11), Q(11)^Q(12), Q(12)^Q(13), Q(13)^Q(14), Q(14)^Q(15)^ONE, Q(15)^Q(16), Q(16)^Q(17)]
    D = [0]
    for b in B: D.append(D[-1] ^ b)
    H = D[6]
    def z(i, k): return A[i] ^ D[i+k] ^ H
    L = [z(i, 0) for i in range(0, 6, 2)]
    ss = [z(i, 2) for i in range(0, 6, 2)]
    M = [z(i+1, 2) for i in range(0, 6, 2)]
    sigma = par(ss)
    em = Emitter(next_bid)
    q_m, q_h, q_t = 26, 22, 24
    s0, s1, s2 = 23, 30, 35
    em.apply_linear_xor(q_m, B[0] ^ H)
    em.apply_linear_xor(q_h, D[2] ^ H)
    d_u = em.emit_maj(s0, F(H), F(L[0]), F(L[1]))
    d_v = em.emit_maj(s1, F(H ^ L[0] ^ L[1]), F(L[2]), F(ONE ^ sigma))
    d_car = em.emit_maj(s2, F(0, s0), F(0, s1), F(0, q_m))
    em.emit_maj(q_t, F(0, q_h), F(0, s2), F(z(0, 3)))
    em.CX(s2, q_h); em.apply_linear_xor(q_h, z(0, 3))
    em.erase_maj(s2, d_car)
    em.CX(s0, q_m); em.CX(s1, q_m)
    em.erase_maj(s1, d_v); em.erase_maj(s0, d_u)
    for j in range(3):
        i = 2 * j
        d_K = em.emit_maj(s0, F(z(i, 1)), F(z(i+1, 0)), F(z(i+1, 1)))
        d_car = em.emit_maj(s1, F(0, s0), F(M[j]), F(0, q_m))
        em.emit_maj(q_t, F(0, q_h), F(0, s1), F(z(j + 1, 3)))
        em.CX(s1, q_h); em.apply_linear_xor(q_h, z(j + 1, 3))
        em.erase_maj(s1, d_car)
        em.CX(s0, q_m); em.apply_linear_xor(q_m, M[j])
        em.erase_maj(s0, d_K)
    d_c = em.emit_maj(s0, F(ss[0]), F(ss[1]), F(ss[2]))
    d_mc = em.emit_and(s1, F(0, q_m), F(0, s0))
    em.CX(s1, q_t)
    em.emit_maj(q_t, F(0, q_h), F(0, s0, s1), F(z(4, 3)))
    em.CX(s0, q_h); em.CX(s1, q_h); em.apply_linear_xor(q_h, z(4, 3))
    em.erase_and(s1, d_mc)
    em.CX(s0, q_m); em.erase_maj(s0, d_c)
    em.emit_maj(q_t, F(0, q_h), F(z(5, 3)), F(sigma))
    em.apply_linear_xor(q_h, z(5, 3) ^ sigma)
    em.apply_linear_xor(q_m, B[6] ^ H ^ Q(15) ^ Q(16))
    em.apply_linear_xor(q_h, B[0] ^ B[7] ^ D[6] ^ H ^ Q(10) ^ Q(15) ^ Q(16) ^ Q(17) ^ ONE)
    em.apply_linear_xor(q_t, par(A[i] ^ D[i] ^ H for i in range(6)) ^ Q(15) ^ Q(16) ^ Q(17) ^ Q(18))
    return em.out

def kmx(s): return s.strip().splitlines()

assert lines[29654] == "CX q10 q26" and lines[30037] == "CX q15 q14" and lines[30038] == "CX q16 q15"
max_b = max(int(m) for o in lines for m in re.findall(r"\bb(\d+)\b", o))
r6_ops = build_rewrite6(max_b + 1)

# --- Part 2: Exact late P26/P34 caching + 1 fair CCZ on [30038..30615) (31 CCX -> 30 CCX + 1 CCZ) ---
lo, hi = 30038, 30615
late = lines[lo:hi]
edits = [
    (30142, 30143, []),
    (30244, 30244, kmx("""
HMR q34 b1930
CX q27 q20
CX q22 q0
CX q27 q0
CX q31 q0
X q0
CCX q20 q0 q34
X q0
CX q31 q0
CX q27 q0
CX q22 q0
CX q27 q20
CX q34 q24
CX q34 q29
""")),
    (30253, 30262, kmx("""
HMR q23 b1929
CX q31 q22
X q22
""")),
    (30268, 30281, kmx("""
Z q23 if b1930
CX q31 q22
X q22
CZ q22 q21 if b1929
CX q22 q21
CZ q21 q23 if b1929
CX q31 q26
CX q20 q26
X q26
CX q23 q20
CZ q26 q20 if b1930
CCZ q21 q26 q20 if b1929
CX q23 q20
X q26
CX q20 q26
CX q31 q26
CX q22 q21
X q22
CX q31 q22
CX q20 q26
CX q23 q26
""")),
    (30307, 30308, ["SWAP q23 q34"]),
]
for start, stop, rows in reversed(edits):
    late[start - lo : stop - lo] = rows

late_sha = hashlib.sha256(("\n".join(late) + "\n").encode("ascii")).hexdigest()
assert late_sha == "1e42eae2e51d9800d5a0a1451d187866d3dff0d57c459f870387f377877b64ee", f"late sha mismatch: {late_sha}"
assert len(r6_ops) == 510 and sum(o.startswith("CCX ") for o in r6_ops) == 17

joint = lines[:29654] + r6_ops + late + lines[hi:]
kmx_text = "\n".join(joint) + "\n"
kmx_sha = hashlib.sha256(kmx_text.encode("ascii")).hexdigest()

out_kmx = WORK / "invsqrt_joint_m15.kmx"
out_kmb = WORK / "invsqrt.kmb"
out_kmx.write_text(kmx_text)
km.Circuit.from_file(str(out_kmx), format="kmx").to_file(str(out_kmb), format="kmb")
kmb_sha = hashlib.sha256(out_kmb.read_bytes()).hexdigest()
print(f"[{time.time()-t0:.1f}s] Built joint_m15 kmb sha256={kmb_sha} ({out_kmb.stat().st_size} bytes) salt={SALT_VAL!r}", flush=True)

res = {"baseline_sha256": base_sha, "candidate_kmx_sha256": kmx_sha, "candidate_kmb_sha256": kmb_sha, "candidate_bytes": out_kmb.stat().st_size, "salt": SALT_VAL}

if RUN_GATE_A:
    cmd_ga = [sys.executable, str(VERIFIER), str(out_kmb), "--shots-per-x", "4", "--batch-size", "16"]
    print(f"[{time.time()-t0:.1f}s] Running Gate A (all 3,133,452 inputs, shots-per-x=4, batch=16)...", flush=True)
    r_ga = subprocess.run(cmd_ga, capture_output=True, text=True, env=sub_env)
    print(r_ga.stdout, flush=True)
    if r_ga.stderr: print("STDERR:", r_ga.stderr, flush=True)
    assert r_ga.returncode == 0
    res["gate_a"] = {"rc": r_ga.returncode, "stdout": r_ga.stdout}

cmd = [sys.executable, str(VERIFIER), str(out_kmb)]
if SALT_VAL:
    cmd += ["--salt", SALT_VAL]
ts = time.time()
print(f"[{time.time()-t0:.1f}s] Running Gate B official 200,540,928-shot verifier salt={SALT_VAL!r}...", flush=True)
r = subprocess.run(cmd, capture_output=True, text=True, env=sub_env)
dt = time.time() - ts
print(f"[salt={SALT_VAL!r} done in {dt:.1f}s, rc={r.returncode}]", flush=True)
print(r.stdout, flush=True)
if r.stderr: print("STDERR:", r.stderr, flush=True)
assert r.returncode == 0
res["gate_b"] = {"rc": r.returncode, "elapsed_s": round(dt, 2), "stdout": r.stdout}
(WORK / f"verify_joint_m15_{SALT_VAL or 'empty'}.json").write_text(json.dumps(res, indent=2))
print(f"[{time.time()-t0:.1f}s] PASSED official verification for salt={SALT_VAL!r}!", flush=True)
