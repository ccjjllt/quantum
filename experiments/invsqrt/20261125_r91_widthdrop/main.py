"""invsqrt Wave4 turn2: R91 all-input quadratic solver on the 39-wide plateau.

Builds the 39-wire src_dq18c tape (emit -> xpair -> relabel, the same circuit the
pipeline uses before P1/R91), enumerates every scratch wire's write-free
intervals, and for each candidate (w, t0) tests on ALL 3,133,452 inputs whether
the measured value f (HMR erases it) is exactly

    f = g(wires live right after the HMR) + h(wires at a later op t)

with g, h of degree <= 2 over GF(2) -- i.e. repayable by Z/CZ/NEG Clifford gates
only.  HMR is X-basis, so only wires whose value is not read before the next
write are legitimate 0-Toffoli drops; live wires are reported as a degree
diagnostic only.

Coins: measured outcomes are the tape's own HMR coins; COINS=one first (a DEAD
verdict there is a valid rejection because the verifier samples all outcomes).
"""
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

T0 = time.time()
INP = Path("/kaggle/input")
WORK = Path("/kaggle/working")
WORK.mkdir(parents=True, exist_ok=True)
H = Path("/tmp/tbhome")
S = {}
MAXX = 3 * (2 ** 10 - 2) ** 2


def log(*a):
    print(f"[{time.time()-T0:7.1f}s]", *a, flush=True)


def save():
    (WORK / "summary.json").write_text(json.dumps(S, indent=2, default=str))


verifiers_dir = next(INP.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
TB = next(INP.rglob("f9_i1_stack.sh")).parents[1]
log("source", TB)

# ------------------------------------------------------------------ layout
if H.exists():
    shutil.rmtree(H)
tools = H / "Quantum/tools"
tools.mkdir(parents=True)
shutil.copytree(TB / "tools", tools, dirs_exist_ok=True)
ws = H / "qcc/ws/invsqrt_fc"
shutil.copytree(TB / "src_s18_srcM", ws / "s18/srcM")
(ws / "s18/cfg").mkdir(parents=True)
for c in ("cfg_M.json", "cfg_b312g.json"):
    shutil.copy(TB / "cfg" / c, ws / "s18/cfg" / c)
shutil.copytree(TB / "data/r59b0", ws / "best/r59b0")
(H / "qcc/data").mkdir(parents=True)
os.symlink(kickmix_dir, H / "qcc/data/kickmix")
(H / "qcc/.venv/bin").mkdir(parents=True)
PY = H / "qcc/.venv/bin/python"
PY.write_text('#!/bin/sh\nexec %s "$@"\n' % sys.executable)
PY.chmod(0o755)
for f in list(tools.rglob("*")) + list((H / "qcc/ws").rglob("*")):
    if f.is_file() and f.suffix in (".py", ".sh", ".json", ""):
        try:
            t = f.read_text()
        except UnicodeDecodeError:
            continue
        if "<HOME>" in t:
            f.write_text(t.replace("<HOME>", str(H)))
for c in ("cfg_M.json", "cfg_b312g.json"):
    p = ws / "s18/cfg" / c
    d = json.loads(p.read_text())
    d.pop("_fc18m9", None)
    p.write_text(json.dumps(d, indent=1))

SRC = H / "qcc/ws/f9_i1/src/el"       # the pipeline copies s18/srcM here before genpatch
SRC.parent.mkdir(parents=True, exist_ok=True)
shutil.copytree(ws / "s18/srcM", SRC)
R59 = ws / "best/r59b0"
BASE_ENV = {**os.environ, "HOME": str(H), "PYTHONDONTWRITEBYTECODE": "1"}


def run(cmd, cwd=None, env=None, timeout=1800, label=""):
    t = time.time()
    e = dict(BASE_ENV)
    if env:
        e.update(env)
    p = subprocess.run(cmd, cwd=str(cwd) if cwd else None, env=e,
                       capture_output=True, text=True, timeout=timeout)
    out = (p.stdout or "") + (("\nSTDERR:\n" + p.stderr) if p.stderr else "")
    log(f"[{label}] rc={p.returncode} {time.time()-t:.1f}s :: {' '.join(map(str, cmd))[:130]}")
    return p.returncode, out


rc, out = run([str(PY), str(tools / "s5_inv_h1end_genpatch.py"), str(SRC)], cwd=tools, label="genpatch")
assert rc == 0, out[-2000:]
# cfg: cfg_M + q18 stub + b312 r91 entries
PROG = json.loads((TB / "prog/dq18c.staged.json").read_text())
PROG.setdefault("internal", 0)
PROG["target_name"] = "q18"
(SRC / "fcsup").mkdir(exist_ok=True)
(SRC / "fcsup/sc8_q18.prog.json").write_text(json.dumps(PROG, indent=1))
c = json.loads((ws / "s18/cfg/cfg_M.json").read_text())
c["fc2_src"] = str(SRC)
c["h1c"]["cubprog"] = str(SRC / "cub_rot2e6e_acc.json")
c["r91_splitdebt"] = json.loads((ws / "s18/cfg/cfg_b312g.json").read_text())["r91_splitdebt"]
O = H / "emit"
WD = H / "width"
O.mkdir(parents=True, exist_ok=True)
(O / "cfg.json").write_text(json.dumps(c, indent=1))
shutil.copy(R59 / "angles.json", O / "angles.json")
EMIT_ENV = {
    "R41_XT": "MAIN", "C1ADD": "1", "C1PRED": "ctop", "C1UNDO": "1", "C1MIX": "1",
    "C1CCZ": "1", "C1MIXBEST": "1", "FCGEN": "7,3,0;9,3,1", "R41_XC": "DIV1",
    "FXACCCAP": "30", "R55_NET": str(R59 / "router.json"), "NUMBA_CACHE_DIR": "/tmp/nb_t2",
}
rc, out = run([str(PY), "-I", str(tools / "r64_inv_stack_xcrun.py"), "emit", str(SRC), str(O),
               str(O / "angles.json"), str(O / "cfg.json")], cwd="/tmp", env=EMIT_ENV, label="emit")
S["emit"] = {"rc": rc, "tail": out[-1200:]}
assert (O / "invsqrt.kmx").exists(), S["emit"]
OE = H / "early"
OX = H / "xpair"
for cmd, lbl in (([str(PY), str(tools / "r63_inv_ghost_early.py"), str(O / "invsqrt.kmx"),
                   str(OE / "invsqrt.kmx"), "q18,q19,q20,q21"], "early"),
                 ([str(PY), str(tools / "inv_i39_xpair.py"), str(OE / "invsqrt.kmx"),
                   str(OX / "invsqrt.kmx")], "xpair"),
                 ([str(PY), str(tools / "inv_i39_relabel.py"), str(OX / "invsqrt.kmx"),
                   str(WD / "invsqrt.kmx")], "relabel")):
    (OE if lbl == "early" else OX if lbl == "xpair" else WD).mkdir(parents=True, exist_ok=True)
    rc, out = run(cmd, cwd=tools, label=lbl)
    S[lbl] = {"rc": rc, "tail": out[-800:]}
KMX = WD / "invsqrt.kmx"
assert KMX.exists(), S
shutil.copy(KMX, WORK / "relabelled.kmx")
save()

# ------------------------------------------------------------------ parse tape
TOF = ("CCX", "CCZ", "CSWAP")
PHASE = ("Z", "CZ", "CCZ", "Z_POW", "NEG")
WRITES = {"X": (0,), "CX": (1,), "CCX": (2,), "SWAP": (0, 1), "CSWAP": (1, 2),
          "R": (0,), "HMR": (0,)}


def parse(path):
    ops = []
    for line in open(path):
        s = line.strip()
        if not s or s.startswith("APPEND_TO_REGISTER") or s.startswith("REGISTER") or s.startswith("INFO_TAG"):
            continue
        cond = None
        if " if " in s:
            s, cc = s.split(" if ")
            cond = int(cc.strip()[1:])
        p = s.split()
        ops.append((p[0], p[1:], cond))
    return ops


ops = parse(KMX)
nq = 1 + max(int(a[1:]) for nm, args, cnd in ops for a in args if a.startswith("q"))
xset = {int(l.split()[1][1:]) for l in open(KMX) if l.startswith("APPEND_TO_REGISTER")}
log("tape ops", len(ops), "qubits", nq, "x", len(xset))

# occupancy (invsqrt_pp_width model) + access map
accesses = [[] for _ in range(nq)]
for idx, (nm, args, cnd) in enumerate(ops):
    qs = [int(a[1:]) for a in args if a.startswith("q")]
    if nm in PHASE:
        for q in qs:
            accesses[q].append((idx, "r"))
    elif nm in ("PUSH_CONDITION", "POP_CONDITION", "BIT_INVERT", "NEG"):
        continue
    else:
        w = WRITES.get(nm)
        if w is None:
            for q in qs:
                accesses[q].append((idx, "w"))
        else:
            for j, q in enumerate(qs):
                accesses[q].append((idx, "w" if j in w else "r"))
keys = [[a[0] for a in accesses[q]] for q in range(nq)]

# push blocks and touched wires
blocks = {}
stack = []
for idx, (nm, args, cnd) in enumerate(ops):
    if nm == "PUSH_CONDITION":
        stack.append(idx)
    elif nm == "POP_CONDITION" and stack:
        s = stack.pop()
        wsx = set()
        for j in range(s, idx + 1):
            wsx.update(int(a[1:]) for a in ops[j][1] if a.startswith("q"))
        blocks[s] = (idx, wsx)
block_of = [None] * len(ops)
for s, (e, wsx) in blocks.items():
    for j in range(s, e + 1):
        block_of[j] = wsx

# value occupancy via the sound fingerprint model (conditional writes invalidated at POP)
import bisect
import random
rnd = random.Random(7).getrandbits
ONE = 1 << 64
LOW = ONE - 1
h = [rnd(64) for _ in range(nq)]
memo = {}
unknown = []


def AND(x, y):
    xn, x0, yn, y0 = x >> 64, x & LOW, y >> 64, y & LOW
    if x0 == 0 or y0 == 0 or x0 == y0:
        return x0 if x0 == y0 else 0
    k = (x0, y0) if x0 < y0 else (y0, x0)
    cc = memo.get(k)
    if cc is None:
        cc = memo[k] = rnd(64)
    return cc ^ (y0 if xn else 0) ^ (x0 if yn else 0) ^ (ONE if (xn and yn) else 0)


occ = []
for idx, (nm, args, cnd) in enumerate(ops):
    qs = [int(a[1:]) for a in args if a.startswith("q")]
    if nm == "PUSH_CONDITION":
        unknown.append(set())
    elif nm == "POP_CONDITION":
        if unknown:
            w = unknown.pop()
            for q in w:
                h[q] = rnd(64)
            if unknown:
                unknown[-1].update(w)
    elif nm == "X":
        h[qs[0]] ^= ONE
    elif nm == "CX":
        h[qs[1]] ^= h[qs[0]]
    elif nm == "SWAP":
        h[qs[0]], h[qs[1]] = h[qs[1]], h[qs[0]]
    elif nm in ("R", "HMR"):
        h[qs[0]] = 0
    elif nm == "CCX":
        h[qs[2]] ^= AND(h[qs[0]], h[qs[1]])
    elif nm == "CSWAP":
        P = AND(h[qs[0]], h[qs[1]] ^ h[qs[2]])
        h[qs[1]] ^= P
        h[qs[2]] ^= P
    elif nm in PHASE:
        pass
    elif nm == "BIT_INVERT":
        pass
    else:
        for q in qs:
            h[q] = rnd(64)
    S_occ = {q for q in range(nq) if h[q] != 0}
    S_occ.update(qs)
    if block_of[idx] is not None:
        S_occ.update(block_of[idx])
    occ.append(len(S_occ))
peak = max(occ)
peak_ops = [i for i, v in enumerate(occ) if v == peak]
log("occupancy peak", peak, "at", len(peak_ops), "ops", peak_ops[0], peak_ops[-1])
S["plateau"] = {"peak": peak, "n_peak": len(peak_ops), "first": peak_ops[0], "last": peak_ops[-1],
                "qubits": nq}

# write-free intervals per scratch wire, ranked by peak overlap
def is_write(nm, qs, w):
    if nm == "SWAP":
        return w in qs
    ww = WRITES.get(nm)
    return bool(ww) and w in qs and qs.index(w) in ww


cands = []
for w in sorted(set(range(nq)) - xset):
    writes = [idx for idx, (nm, args, cnd) in enumerate(ops)
              if any(int(a[1:]) == w for a in args if a.startswith("q")) and is_write(nm, [int(a[1:]) for a in args if a.startswith("q")], w)]
    bounds = [-1] + writes + [len(ops)]
    best = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        lo, hi = a + 1, b - 1
        if hi <= lo:
            continue
        npk = sum(1 for i in range(lo, hi + 1) if i in set(peak_ops))
        if not npk:
            continue
        reads = 0
        for idx in range(lo, hi + 1):
            nm, args, cnd = ops[idx]
            qs = [int(x[1:]) for x in args if x.startswith("q")]
            if w in qs and not is_write(nm, qs, w):
                reads += 1
        best.append((npk, lo, hi, reads))
    best.sort(reverse=True)
    for npk, lo, hi, reads in best[:2]:
        cands.append({"w": w, "t0": lo, "hi": hi, "peak_ops": npk, "reads": reads})
log("candidates", len(cands))
S["candidates"] = cands
save()

# ------------------------------------------------------------------ exact simulator + solver
def packw(bits):
    W = (MAXX + 63) // 64
    return np.packbits(bits.astype(np.uint8).reshape(W, 64)[:, ::-1], axis=1).view(">u8").astype(np.uint64).ravel()


N = MAXX
W = (N + 63) // 64
xs = np.arange(1, N + 1, dtype=np.uint64)
pad = np.zeros(W * 64, dtype=np.uint64)
pad[:N] = xs
valid = np.zeros(W, dtype=np.uint64)
valid[: N // 64] = np.uint64(0xFFFFFFFFFFFFFFFF)
if N % 64:
    valid[N // 64] = np.uint64((1 << (N % 64)) - 1)
x0 = [packw(((pad >> np.uint64(j)) & np.uint64(1)).astype(bool)) for j in range(22)]
zero = np.zeros(W, dtype=np.uint64)


def simulate(mode, want_t0, want_t):
    """mode 0: all coins 0; 1: all coins 1; 11/23: seeded random coins."""
    q = np.zeros((nq, W), dtype=np.uint64)
    for j in range(22):
        q[j] = x0[j]
    bits = {}
    stack = []
    rng = np.random.default_rng(mode if mode not in (0, 1) else 1234 + mode)
    snapB, snapA = {}, {}
    for i, (nm, args, cnd) in enumerate(ops):
        qs = [int(a[1:]) for a in args if a.startswith("q")]
        if i in want_t0:
            snapB[i] = q.copy()
        m = valid
        if stack:
            m = stack[-1]
        if cnd is not None:
            m = m & bits.get(cnd, zero)
        if nm == "X":
            q[qs[0]] ^= m
        elif nm == "CX":
            q[qs[1]] ^= q[qs[0]] & m
        elif nm == "CCX":
            q[qs[2]] ^= q[qs[0]] & q[qs[1]] & m
        elif nm == "CSWAP":
            t = (q[qs[1]] ^ q[qs[2]]) & q[qs[0]] & m
            q[qs[1]] ^= t
            q[qs[2]] ^= t
        elif nm == "HMR":
            b = int(args[1][1:])
            if mode == 0:
                coin = zero
            elif mode == 1:
                coin = valid
            else:
                coin = rng.integers(0, 2 ** 63, size=W, dtype=np.uint64) ^ (
                    rng.integers(0, 2, size=W, dtype=np.uint64) << np.uint64(63))
                coin &= valid
            old = bits.get(b, zero)
            bits[b] = (coin & m) | (old & ~m)
            q[qs[0]] &= ~m
        elif nm == "BIT_INVERT":
            b = int(args[0][1:])
            bits[b] = bits.get(b, zero) ^ m
        elif nm == "PUSH_CONDITION":
            stack.append(m)
        elif nm == "POP_CONDITION":
            stack.pop()
        if i in want_t:
            snapA[i] = q.copy()
    return snapB, snapA


def bit_of(words, idx):
    return ((words[idx >> 6] >> (idx & 63).astype(np.uint64)) & np.uint64(1)).astype(bool)


def solve(cols_s, f_s):
    K, M = cols_s.shape
    A = np.concatenate([cols_s, f_s[:, None]], axis=1)
    nb = M + 1
    nw = (nb + 63) // 64
    padc = np.zeros((K, nw * 64), dtype=bool)
    padc[:, :nb] = A
    R = np.packbits(padc.reshape(K, nw, 64)[:, :, ::-1], axis=2).view(">u8").astype(np.uint64).reshape(K, nw)
    used = np.zeros(K, dtype=bool)
    piv = {}
    for c0 in range(M):
        w0, s0 = divmod(c0, 64)
        colbits = ((R[:, w0] >> np.uint64(s0)) & np.uint64(1)).astype(bool)
        cand = np.flatnonzero(colbits & ~used)
        if len(cand) == 0:
            continue
        p = cand[0]
        used[p] = True
        piv[c0] = p
        others = np.flatnonzero(colbits)
        others = others[others != p]
        if len(others):
            R[others] ^= R[p]
    wt, st = divmod(M, 64)
    tb = ((R[:, wt] >> np.uint64(st)) & np.uint64(1)).astype(bool)
    if tb[~used].any():
        return False, None, len(piv)
    coef = np.zeros(M, dtype=bool)
    for c0, p in piv.items():
        coef[c0] = tb[p]
    return True, coef, len(piv)


def test_candidate(snapB, snapA, w, t0, t, rng_seed=12345):
    f = snapB[t0][w].copy()
    H = snapB[t0].copy()
    H[w] = zero
    T = snapA[t]
    hs = [k for k in range(nq) if k != w and H[k].any()]
    ts = [k for k in range(nq) if T[k].any()]
    mons = ([("H", ())] + [("H", (k,)) for k in hs]
            + [("H", (hs[a], hs[b])) for a in range(len(hs)) for b in range(a + 1, len(hs))])
    mons += ([("T", (k,)) for k in ts]
             + [("T", (ts[a], ts[b])) for a in range(len(ts)) for b in range(a + 1, len(ts))])
    Hd = {k: H[k] for k in hs}
    Td = {k: T[k] for k in ts}

    def mw(m):
        kind, wsx = m
        D = Hd if kind == "H" else Td
        if not wsx:
            return valid
        if len(wsx) == 1:
            return D[wsx[0]]
        return D[wsx[0]] & D[wsx[1]]

    rng = np.random.default_rng(rng_seed)
    idx = np.unique(np.concatenate([np.arange(4096), rng.integers(0, N, 16384)])).astype(np.int64)
    verdict, coef, rk = None, None, None
    for rnd_i in range(12):
        cols = np.stack([bit_of(mw(m), idx) for m in mons], axis=1)
        fs = bit_of(f, idx)
        ok, coef, rk = solve(cols, fs)
        if not ok:
            verdict = "DEAD"
            break
        acc = np.zeros(W, dtype=np.uint64)
        for m, cb in zip(mons, coef):
            if cb:
                acc ^= mw(m)
        diff = (acc ^ f) & valid
        nbad = int(np.unpackbits(diff.view(np.uint8)).sum())
        if nbad == 0:
            verdict = "ALIVE"
            break
        bad = np.flatnonzero(np.unpackbits(diff.view(np.uint8), bitorder="little")[:N])
        add = bad if len(bad) <= 4096 else rng.choice(bad, 4096, replace=False)
        idx = np.unique(np.concatenate([idx, add]))
    return {"w": w, "t0": t0, "t": t, "verdict": verdict or "UNRESOLVED",
            "nH": len(hs), "nT": len(ts), "nmon": len(mons), "rank": rk,
            "nbad": (nbad if verdict == "ALIVE" else None)}


t0s = sorted({c["t0"] for c in cands})
his = sorted({c["hi"] for c in cands})
ts = sorted(set(t0s) | set(his) | {peak_ops[-1]})
log("simulate coins=one; snapshots at", len(t0s), "t0 and", len(ts), "t")
snapB, snapA = simulate(1, set(t0s), set(ts))
log("snapshots done")


def test_affine_T(snapB, snapA, w, t0, hi, rng_seed=12345):
    """Can f = value of w at t0 be re-created at op hi with X/CX only (affine)?"""
    f = snapB[t0][w].copy()
    T = snapA[hi]
    ts = [k for k in range(nq) if k != w and T[k].any()]   # w is |0> after the HMR: not a source
    mons = [()] + [(k,) for k in ts]
    rng = np.random.default_rng(rng_seed)
    idx = np.unique(np.concatenate([np.arange(4096), rng.integers(0, N, 16384)])).astype(np.int64)
    verdict, coef, rk, nbad = None, None, None, None
    for rnd_i in range(12):
        cols = np.stack([bit_of(T[m[0]] if m else valid, idx) for m in mons], axis=1)
        ok, coef, rk = solve(cols, bit_of(f, idx))
        if not ok:
            verdict = "DEAD"
            break
        acc = np.zeros(W, dtype=np.uint64)
        for m, cb in zip(mons, coef):
            if cb:
                acc ^= (T[m[0]] if m else valid)
        diff = (acc ^ f) & valid
        nbad = int(np.unpackbits(diff.view(np.uint8)).sum())
        if nbad == 0:
            verdict = "ALIVE"
            break
        bad = np.flatnonzero(np.unpackbits(diff.view(np.uint8), bitorder="little")[:N])
        add = bad if len(bad) <= 4096 else rng.choice(bad, 4096, replace=False)
        idx = np.unique(np.concatenate([idx, add]))
    return {"w": w, "t0": t0, "t": hi, "verdict": verdict or "UNRESOLVED",
            "nT": len(ts), "rank": rk, "nbad": nbad, "n_terms": int(coef.sum()) if (coef is not None and verdict == "ALIVE") else None}


def test_phase_at(snapB, snapA, w, t0, hi, rng_seed=12345):
    return test_candidate(snapB, snapA, w, t0, hi, rng_seed)


res = []
for c in cands:
    ra = test_affine_T(snapB, snapA, c["w"], c["t0"], c["hi"])
    rp = test_phase_at(snapB, snapA, c["w"], c["t0"], c["hi"])
    rec = {"w": c["w"], "t0": c["t0"], "hi": c["hi"], "reads": c["reads"], "peak_ops": c["peak_ops"],
           "affine_value_repair": ra["verdict"], "affine_terms": ra.get("n_terms"),
           "phase_deg2_repair": rp["verdict"]}
    res.append(rec)
    log("RESULT", json.dumps(rec))
    S["results2"] = res
    save()
log("zero-read candidates:")
for c in cands:
    if c["reads"] == 0:
        log("  ", json.dumps(c))
alive_aff = [r for r in res if r["affine_value_repair"] == "ALIVE"]
log("affine-value ALIVE:", len(alive_aff), "of", len(res))
S["affine_alive"] = alive_aff
save()
if alive_aff:
    log("re-simulate coins=seed 11 for the affine hits")
    snapB2, snapA2 = simulate(11, set(t0s), set(ts))
    for r in alive_aff:
        r2 = test_affine_T(snapB2, snapA2, r["w"], r["t0"], r["hi"], rng_seed=999)
        r["seed11_affine"] = r2["verdict"]
        log("SEED11 AFFINE", json.dumps(r2))
    S["affine_alive"] = alive_aff
    save()
log("ALL DONE")
