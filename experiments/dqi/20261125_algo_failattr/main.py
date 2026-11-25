"""qcc-dqi-algo-failattr: attribute every failing shot of 4b572141 to its input error weight.

Runs the official 102,400-shot workload (same sampling, same seeds as the verifier) for
several salts on the *same* circuit, and records per salt:
  - shots per error weight k (from the verifier's own DQI weight distribution),
  - for every failing shot: weight k, zero-syndrome count, and a numpy
    Berlekamp-Massey / Chien decode of that syndrome (deg sigma, #roots).
That separates a "deterministic weight-threshold bug" (failure prob depends only on k)
from a "rare value/position-dependent bug" (same k, ~1e-5 rate).
Diagnostic only: no verifier PASS claim, no T counting, nothing is modified.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

WORK = Path("/kaggle/working")
input_root = Path("/kaggle/input")
# Robust discovery: the module sits in <root>/dqi/, kickmix in <root>/kickmix/.
V_FILE = next(input_root.rglob("verify_submission_dqi.py"))
V_DIR = V_FILE.parent
kickmix_dir = next(p for p in input_root.rglob("kickmix") if p.is_dir())
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(V_DIR))
print("verifier dir", V_DIR, "kickmix dir", kickmix_dir, flush=True)
import kickmix as km  # noqa: E402
import verify_submission_dqi as V  # noqa: E402

TARGET_SHA = "4b5721411adc239f61fc11c773a2358b75dfe7cb15586efae4f0459c77d77e52"
SALTS = ["", "salt-alpha-1", "salt-beta-2", "salt-gamma-3", "salt-delta-4", "salt-epsilon-5"]
NUM_SHOTS = 102_400
BATCH = 256
STATE = {}


def find_circuit() -> Path:
    """Locate 4b572141's dqi.kmb: bare file first, then inside any submission.zip."""
    cands = []
    for p in input_root.rglob("dqi.kmb"):
        cands.append(("bare", p))
    for z in input_root.rglob("submission.zip"):
        cands.append(("zip", z))
    print("candidates:", [str(c[1]) for c in cands], flush=True)
    for kind, p in cands:
        if kind == "bare":
            h = hashlib.sha256()
            with p.open("rb") as f:
                for b in iter(lambda: f.read(2**20), b""):
                    h.update(b)
            print("  bare", p, h.hexdigest(), flush=True)
            if h.hexdigest() == TARGET_SHA:
                return p
    import zipfile

    for kind, p in cands:
        if kind != "zip":
            continue
        with zipfile.ZipFile(p) as zf:
            names = [n for n in zf.namelist() if n.endswith("dqi.kmb")]
            if not names:
                print("  zip without dqi.kmb", p, flush=True)
                continue
            for n in names:
                dst = WORK / "cand.kmb"
                with zf.open(n) as src, dst.open("wb") as out:
                    for b in iter(lambda: src.read(2**20), b""):
                        out.write(b)
                h = hashlib.sha256()
                with dst.open("rb") as f:
                    for b in iter(lambda: f.read(2**20), b""):
                        h.update(b)
                print("  zip", p, n, h.hexdigest(), flush=True)
                if h.hexdigest() == TARGET_SHA:
                    return dst
                dst.unlink()
    raise SystemExit("4b572141 dqi.kmb not found in any input")


class GF:
    """GF(2^12) tables taken from kickmix (diagnostic numpy probe)."""

    def __init__(self, deg=12):
        self.q = 1 << deg
        self.ord = self.q - 1
        f = km.GF2Field(deg)
        self.exp = np.array([f.pow(f.primitive_element, k) for k in range(self.ord)], dtype=np.int64)
        self.log = np.zeros(self.q, dtype=np.int64)
        self.log[self.exp] = np.arange(self.ord)

    def mul(self, a, b):
        return 0 if (a == 0 or b == 0) else int(self.exp[(self.log[a] + self.log[b]) % self.ord])

    def div(self, a, b):
        return 0 if a == 0 else int(self.exp[(self.log[a] - self.log[b]) % self.ord])


def berlekamp_massey(S, gf: GF):
    C, B, L, m, b = [1], [1], 0, 1, 1
    for i in range(len(S)):
        d = S[i]
        for j in range(1, min(L, len(C) - 1) + 1):
            if C[j]:
                d ^= gf.mul(C[j], S[i - j])
        if d == 0:
            m += 1
            continue
        T = C[:]
        coef = gf.div(d, b)
        need = len(B) + m - len(C)
        if need > 0:
            C += [0] * need
        for j in range(len(B)):
            if B[j]:
                C[j + m] ^= gf.mul(coef, B[j])
        if 2 * L <= i:
            L, B, b, m = i + 1 - L, T, d, 1
        else:
            m += 1
    while len(C) > 1 and C[-1] == 0:
        C.pop()
    return C, L


def decode_probe(S, gf: GF):
    C, L = berlekamp_massey([int(x) for x in S], gf)
    deg = len(C) - 1
    roots = 0
    for j in range(4095):
        x = int(gf.exp[j % gf.ord])
        y = 0
        for coef in reversed(C):
            y = gf.mul(y, x) ^ coef
        if y == 0:
            roots += 1
    return {"deg": deg, "L": int(L), "n_roots": roots, "roots_eq_deg": roots == deg}


def work(task):
    start, rng_seed, sim_seed = task
    spec, tables, wprobs = STATE["spec"], STATE["tables"], STATE["wprobs"]
    rng = np.random.default_rng(rng_seed)
    syndromes, mbuc, phases = V.sample_shots(spec, tables, rng, BATCH, wprobs)
    sim = km.Simulator(batch_size=BATCH, debug_print=False, counting_operations=False, seed=sim_seed)
    sim.use_same_registers_as(STATE["circuit"])
    inp = V.to_bits(syndromes, spec.degree)
    sim.write_across_shots(STATE["syn"], inp)
    sim.write_across_shots(STATE["mbuc"], V.to_bits(mbuc, spec.degree))
    sim.do(STATE["circuit"])
    val_err = (sim.read_across_shots(STATE["syn"]) ^ inp).any(axis=0)
    if len(STATE["anc"]):
        val_err = val_err | sim.read_across_shots(STATE["anc"]).any(axis=0)
    phase_err = (sim.read_phase_flipped_across_shots() ^ phases) & ~val_err
    idx = np.flatnonzero(val_err)
    return (start, int(val_err.sum()), int(phase_err.sum()),
            idx.tolist(), syndromes[idx] if len(idx) else None)


def main():
    path = find_circuit()
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            h.update(b)
    digest = h.hexdigest()
    print("circuit", path, digest, flush=True)
    if digest != TARGET_SHA:
        raise SystemExit(f"unexpected circuit sha {digest}")
    circuit = km.Circuit.from_file(path, format="kmb")
    spec = V.ProblemSpecDQI.benchmark_instance()
    syn_q, mbuc_b, anc_q = V.validate_registers(circuit, spec)
    tables = V.FieldTables(km.GF2Field(spec.degree))
    wprobs = V.optimal_dqi_weights(spec.m, spec.max_errors, spec.degree, spec.r) ** 2
    cid = V._circuit_sha256(circuit)
    gf = GF(spec.degree)
    STATE.update({"circuit": circuit, "syn": km.array(syn_q), "mbuc": km.array(mbuc_b),
                  "anc": anc_q, "spec": spec, "tables": tables, "wprobs": wprobs})
    report = {"circuit_sha256": digest, "num_qubits": circuit.num_qubits,
              "salts": {}}
    pooled = {}
    for salt in SALTS:
        base = V._initial_seed(cid, salt)
        starts = list(range(0, NUM_SHOTS, BATCH))
        seeds = np.array(np.random.SeedSequence(base, pool_size=8)
                         .generate_state(8 * len(starts), dtype=np.uint64)).reshape(-1, 2, 4)
        tasks = [(s, int.from_bytes(seeds[i, 0], "little"), int.from_bytes(seeds[i, 1], "little"))
                 for i, s in enumerate(starts)]
        wcount = np.zeros(len(wprobs), dtype=np.int64)
        for s, rng_seed, _ in tasks:
            rng = np.random.default_rng(rng_seed)
            wcount += np.bincount(rng.choice(len(wprobs), size=BATCH, p=wprobs),
                                  minlength=len(wprobs))
        res = V._run_parallel(work, tasks, 4)
        ve = sum(r[1] for r in res)
        pe = sum(r[2] for r in res)
        fails = []
        for start, nv, npe, idx, synd in res:
            if not len(idx):
                continue
            rng = np.random.default_rng(int.from_bytes(seeds[start // BATCH, 0], "little"))
            w = rng.choice(len(wprobs), size=BATCH, p=wprobs)
            for pos, i in enumerate(idx):
                fails.append({"global": start + int(i), "weight": int(w[i]),
                              "zero_syndromes": int(np.count_nonzero(synd[pos] == 0)),
                              "decode": decode_probe(synd[pos], gf)})
        report["salts"][salt or "(default)"] = {
            "value_errors": ve, "phase_errors": pe,
            "weight_counts": {int(i): int(c) for i, c in enumerate(wcount) if c},
            "failures": fails}
        for i, c in enumerate(wcount):
            pooled.setdefault(i, 0)
            pooled[i] += int(c)
        print(salt or "(default)", "val", ve, "phase", pe,
              "fail_weights", [f["weight"] for f in fails], flush=True)
    report["pooled_weight_counts"] = {k: v for k, v in pooled.items() if v}
    (WORK / "failattr.json").write_text(json.dumps(report, indent=1))
    allf = [f for v in report["salts"].values() for f in v["failures"]]
    print("total failures", len(allf), "weights", sorted(f["weight"] for f in allf), flush=True)
    print("total shots", NUM_SHOTS * len(SALTS), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
