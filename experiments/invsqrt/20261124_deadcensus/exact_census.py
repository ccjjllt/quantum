"""invsqrt turn 1 / exp 2 -- exact all-x Toffoli census + patched candidate.

Idea
----
Score only charges (a) Toffoli-like gates (CCX/CCZ/CSWAP) actually executed per
shot and (b) T/rotation synthesis.  X, CX, SWAP, CZ, Z, NEG, HMR, BIT_* are
free.  Therefore an *exact* toffoli deletion is worth -37 score per shot
(-0.0607% cost), and five of them are already -0.3% cost.

Two deletion classes are decided exactly over every benchmark input
x = 1..3,133,452 (the verifier enumerates all of them):

  * DELETE   : an unconditional toffoli-like gate with a control that is 0 for
               every x at that point of the tape.
  * DOWNGRADE: an unconditional toffoli-like gate with a control that is 1 for
               every x  ->  CCX->CX, CCZ->CZ, CSWAP->SWAP (both free).

Both are *tape* facts: they hold for every HMR transcript, so the patched tape
is exactly equivalent to the parent for all shots.

The simulator is a bit-sliced (one bit per x) Z-basis simulator.  A per-wire
`known` flag is maintained; a wire is known when its value is a deterministic
function of x (x itself, |0> scratch, values produced by unconditional gates
from known wires).  Any write under a classical condition or inside a
PUSH_CONDITION block makes the wire unknown until an HMR/R reset restores |0>.

Checks run here (cheap, before any full verification):
  1. exact all-x value/phase equivalence certificate patched == parent,
  2. official verifier 1 pass (shots_per_x=1, 3,133,452 shots, batch 12).

A full 200,540,928-shot verification is only run in a second kernel if the
1-pass score beats 60,927.
"""

import hashlib
import io
import json
import sys
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

T0 = time.time()
input_root = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/invcensus")
TMP.mkdir(parents=True, exist_ok=True)

verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))
import kickmix as km
import invsqrt.verify_submission_invsqrt as vsi

EXPECTED_ZIP_SHA = "cd1e720be3b26f77790aaa95b28a21777126d0494503c52aaf8779e6d27f51e6"
zip_path = next(p for p in input_root.rglob("submission.zip") if "qcc-v4-portfolio" in p.as_posix())
with zip_path.open("rb") as f:
    assert hashlib.file_digest(f, "sha256").hexdigest() == EXPECTED_ZIP_SHA

base_kmb = TMP / "base_6b592145.kmb"
with zipfile.ZipFile(zip_path) as zf:
    base_kmb.write_bytes(zf.read("invsqrt.kmb"))
assert hashlib.sha256(base_kmb.read_bytes()).hexdigest() == (
    "6b59214530108d8c49c648f96c53b963d9b8477f8813db1edcf478bf45f6cf03")

base_circ = km.Circuit.from_file(str(base_kmb), format="kmb")
NQ = int(base_circ.num_qubits)
buf = io.BytesIO()
base_circ.to_file(buf, format="kmx")
TEXT = buf.getvalue().decode("ascii").splitlines()

NX = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1).max_x
W = (NX + 63) // 64
ONES = np.uint64(0xFFFFFFFFFFFFFFFF)
VALID = np.full(W, ONES, dtype=np.uint64)
_rem = NX % 64
if _rem:
    VALID[-1] = np.uint64((1 << _rem) - 1)

print(f"nq={NQ} lines={len(TEXT)} NX={NX} W={W}", flush=True)

summary = {"nq": NQ, "lines": len(TEXT), "NX": int(NX)}


def save():
    (WORK / "summary.json").write_text(json.dumps(summary, indent=2, default=str))


save()


def x_lanes():
    x = np.arange(1, NX + 1, dtype=np.int64)
    x = np.concatenate([x, np.ones(W * 64 - NX, dtype=np.int64)])
    out = np.zeros((22, W), dtype=np.uint64)
    for j in range(22):
        out[j] = np.packbits(((x >> j) & 1).astype(np.uint8),
                             bitorder="little").view(np.uint64)
    return out


XL = x_lanes()


def popcount_valid(a):
    # count set bits among valid lanes only
    n = NX // 64
    c = int(np.unpackbits(a[:n].view(np.uint8)).sum())
    if _rem:
        last = int(a[n]) & ((1 << _rem) - 1)
        c += bin(last).count("1")
    return c


def parse_kind(line):
    t = line.split()
    if not t:
        return "", [], False
    kind = t[0]
    wires = []
    for tok in t[1:]:
        if len(tok) > 1 and tok[0] == "q" and tok[1:].isdigit():
            wires.append(int(tok[1:]))
        else:
            break
    cond = ("if" in t[1:])
    return kind, wires, cond


TOF = {"CCX", "CCZ", "CSWAP"}


def simulate(lines, census=False):
    """Bit-sliced value + Z-phase simulation. Returns (S, P, known, info)."""
    S = np.zeros((NQ, W), dtype=np.uint64)
    P = np.zeros(W, dtype=np.uint64)
    known = [False] * NQ
    xw = []
    for line in lines:
        if line.startswith("APPEND_TO_REGISTER"):
            xw.append(int(line.split()[1][1:]))
    for j, w in enumerate(xw[:22]):
        S[w] = XL[j]
        known[w] = True
    depth = 0
    info = {"delete": [], "downgrade": [], "fire": [], "unknown_kinds": Counter(),
            "tof_total": 0, "tof_known": 0, "nrot": 0, "ops": 0}
    for idx, line in enumerate(lines):
        kind, w, condk = parse_kind(line)
        if kind == "REGISTER" or kind == "APPEND_TO_REGISTER":
            continue
        if kind == "PUSH_CONDITION":
            depth += 1
            continue
        if kind == "POP_CONDITION":
            depth -= 1
            continue
        if not w:
            # NEG / BIT_* / CLASSICAL: no data movement
            if kind == "NEG":
                if depth == 0 and not condk:
                    P ^= ONES
            continue
        cond = condk or depth > 0
        info["ops"] += 1
        if kind == "X":
            S[w[0]] ^= ONES
            if cond:
                known[w[0]] = False
        elif kind == "CX":
            a, b = w
            if cond:
                S[b] ^= S[a]
                known[b] = False
            else:
                S[b] ^= S[a]
                if not known[a]:
                    known[b] = False
        elif kind == "SWAP":
            a, b = w
            S[a], S[b] = S[b].copy(), S[a].copy()
            if cond:
                known[a] = known[b] = False
            else:
                known[a], known[b] = known[b], known[a]
        elif kind == "CCX":
            a, b, c = w
            info["tof_total"] += 1
            if census and not cond:
                if known[a] and known[b] and known[c]:
                    info["tof_known"] += 1
                    ca, cb = popcount_valid(S[a]), popcount_valid(S[b])
                    if ca == 0 or cb == 0:
                        which = "a" if ca == 0 else "b"
                        info["delete"].append({"idx": idx, "kind": kind, "wires": w,
                                               "why": f"control {which} == 0 over all x",
                                               "text": line})
                    elif ca == NX or cb == NX:
                        ctrl = "a" if ca == NX else "b"
                        keep = [b, c] if ctrl == "a" else [a, c]
                        info["downgrade"].append({"idx": idx, "kind": kind, "wires": w,
                                                  "why": f"control {ctrl} == 1 over all x",
                                                  "new": f"CX q{keep[0]} q{keep[1]}",
                                                  "text": line})
                    else:
                        info["fire"].append((popcount_valid(S[a] & S[b] & VALID), idx, kind, w))
            S[c] ^= S[a] & S[b]
            if cond or not known[a] or not known[b]:
                known[c] = False
        elif kind == "CCZ":
            a, b, c = w
            info["tof_total"] += 1
            if census and not cond:
                if known[a] and known[b] and known[c]:
                    info["tof_known"] += 1
                    cnt = {q: popcount_valid(S[q]) for q in (a, b, c)}
                    zeros = [q for q in (a, b, c) if cnt[q] == 0]
                    ones = [q for q in (a, b, c) if cnt[q] == NX]
                    if zeros:
                        info["delete"].append({"idx": idx, "kind": kind, "wires": w,
                                               "why": f"control q{zeros[0]} == 0 over all x",
                                               "text": line})
                    elif len(ones) >= 1:
                        keep = [q for q in (a, b, c) if q != ones[0]]
                        info["downgrade"].append({"idx": idx, "kind": kind, "wires": w,
                                                  "why": f"control q{ones[0]} == 1 over all x",
                                                  "new": f"CZ q{keep[0]} q{keep[1]}",
                                                  "text": line})
                    else:
                        info["fire"].append((popcount_valid(S[a] & S[b] & S[c] & VALID), idx, kind, w))
            P ^= S[a] & S[b] & S[c]
        elif kind == "CSWAP":
            a, b, c = w
            info["tof_total"] += 1
            if census and not cond:
                if known[a] and known[b] and known[c]:
                    info["tof_known"] += 1
                    ca = popcount_valid(S[a])
                    if ca == 0:
                        info["delete"].append({"idx": idx, "kind": kind, "wires": w,
                                               "why": "control == 0 over all x", "text": line})
                    elif ca == NX:
                        info["downgrade"].append({"idx": idx, "kind": kind, "wires": w,
                                                  "why": "control == 1 over all x",
                                                  "new": f"SWAP q{b} q{c}", "text": line})
                    else:
                        info["fire"].append((popcount_valid((S[a] & (S[b] ^ S[c]) & VALID)), idx, kind, w))
            d = S[a] & (S[b] ^ S[c])
            S[b] ^= d
            S[c] ^= d
            if cond or not known[a] or not known[b] or not known[c]:
                known[b] = known[c] = False
        elif kind == "CZ":
            a, b = w
            P ^= S[a] & S[b]
        elif kind == "Z":
            P ^= S[w[0]]
        elif kind == "Z_POW":
            info["nrot"] += 1
        elif kind in ("HMR", "R"):
            q = w[0]
            # HMR measures X (outcome transcript bit, here 0), then resets |0>.
            if cond:
                known[q] = False
            else:
                S[q][:] = 0
                known[q] = True
        else:
            info["unknown_kinds"][kind] += 1
            for q in w:
                known[q] = False
    return S, P, known, info


# ---- census on the parent ----
t1 = time.time()
S0, P0, K0, info0 = simulate(TEXT, census=True)
dt = time.time() - t1
print(f"parent sim {dt:.1f}s tof(total/known)={info0['tof_total']}/{info0['tof_known']} "
      f"delete={len(info0['delete'])} downgrade={len(info0['downgrade'])}", flush=True)
summary["parent_sim_s"] = round(dt, 1)
summary["tof_total"] = info0["tof_total"]
summary["tof_known"] = info0["tof_known"]
summary["unknown_kinds"] = dict(info0["unknown_kinds"])
summary["delete"] = info0["delete"]
summary["downgrade"] = info0["downgrade"]
summary["min_fire"] = [
    {"idx": i, "kind": k, "wires": w, "fire": f, "fire_frac": round(f / NX, 6)}
    for f, i, k, w in sorted(info0["fire"])[:25]
]
summary["known_wires_end"] = int(sum(K0))
save()

print("min fire counts (fire, idx, kind, wires):",
      [(f, i, k, w) for f, i, k, w in sorted(info0["fire"])[:10]], flush=True)

# ---- patch ----
dels = {d["idx"] for d in info0["delete"]}
dows = {d["idx"]: d["new"] for d in info0["downgrade"]}
patched = []
for idx, line in enumerate(TEXT):
    if idx in dels:
        continue
    if idx in dows:
        patched.append(dows[idx])
    else:
        patched.append(line)
summary["patched_lines"] = len(patched)
save()

# ---- exact equivalence certificate over all x ----
S1, P1, K1, info1 = simulate(patched, census=False)
same_S = bool(np.array_equal(S0, S1))
same_P = bool(np.array_equal(P0, P1))
summary["certificate"] = {"same_all_x_state": same_S, "same_all_x_zphase": same_P,
                          "patched_tof_total": info1["tof_total"]}
print("CERTIFICATE", summary["certificate"], flush=True)
save()

# ---- build kmb ----
pmx = TMP / "patched.kmx"
pmx.write_text("\n".join(patched) + "\n", encoding="ascii")
pc = km.Circuit.from_file(str(pmx), format="kmx")
pkmb = TMP / "patched.kmb"
pc.to_file(str(pkmb), format="kmb")
summary["patched_stats"] = {
    "sha256": hashlib.sha256(pkmb.read_bytes()).hexdigest(),
    "num_qubits": int(pc.num_qubits),
    "num_ops": len(pc),
    "num_toffoli_like_static": int(pc.operation_statistics().num_toffoli_like),
}
print("patched_stats", summary["patched_stats"], flush=True)
save()

# ---- official 1-pass verification of parent and patched ----
def one_pass(path, label):
    c = km.Circuit.from_file(str(path), format="kmb")
    spec = vsi.ProblemSpecInvSqrt.for_n_p(10, shots_per_x=1, precision_bits=24)
    t = time.time()
    res = dict(vsi.verify(c, spec, salt="", batch_size=12))
    res["time_s"] = round(time.time() - t, 1)
    res["sha256"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    print(f"VERIFY 1-pass [{label}]", json.dumps(res), flush=True)
    summary[f"verify1_{label}"] = res
    save()
    return res


r_par = one_pass(base_kmb, "parent")
r_new = one_pass(pkmb, "patched")

# ---- keep the candidate only if it wins ----
if (str(r_new.get("status", "")).endswith("PASS")
        and float(r_new["score"]) < 60927.0
        and same_S and same_P):
    (WORK / "invsqrt_patched.kmb").write_bytes(pkmb.read_bytes())
    summary["candidate"] = "invsqrt_patched.kmb"
    print("CANDIDATE KEPT", r_new["score"], flush=True)
else:
    summary["candidate"] = None
    print("NO CANDIDATE", flush=True)

summary["elapsed_s"] = round(time.time() - T0, 1)
save()
print(f"ALL DONE {time.time() - T0:.1f}s", flush=True)
