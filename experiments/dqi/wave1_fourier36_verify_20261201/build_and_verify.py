"""Wave-1 DQI Candidate: 3fb3bafb + Exact GF(4096) Shared-Scalar Fourier k=7 Patch (-36.0 T/shot, 0 extra qubits, 0 errors).
1. Reconstructs and locally certifies site 1 ([97596053, 97641069)) and site 2 ([105070471, 105128533)) directly from 3fb3bafb.kmb.
2. Splices literal KMX replacements with 100% gate-by-gate boundary verification.
3. Runs 2,048-shot paired comparison vs 3fb3bafb.
4. Runs unmodified official verify_submission_dqi.py across 5 independent salts ("", "draw-01", "draw-02", "draw-03", "draw-04") x 102,400 shots!
"""
import base64
import gc
import glob
import hashlib
import json
import lzma
import os
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

T0 = time.time()
INPUT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
TMP = Path("/tmp/wave1_fourier36")
MOD_DIR = TMP / "mods"
TMP.mkdir(parents=True, exist_ok=True)

BUNDLE = {
  "hw31/euclid.py": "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",
  "shared_scalar_rank/single_product.py": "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",
  "shared_scalar_rank/fourier.py": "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",
  "shared_scalar_rank/physical_sites.py": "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"
}

def log(*a):
    print(f"[{time.time() - T0:6.1f}s]", *a, flush=True)

def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def find_file(name: str) -> Path:
    hits = sorted(glob.glob(f"{INPUT}/**/{name}", recursive=True))
    assert hits, f"Missing {name}"
    return Path(hits[0])

# Unpack embedded verified generator modules
for rel, b64 in BUNDLE.items():
    p = MOD_DIR / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(zlib.decompress(base64.b64decode(b64)))
(MOD_DIR / "hw31" / "__init__.py").write_text("")
sys.path[:0] = [str(MOD_DIR), str(MOD_DIR / "shared_scalar_rank")]

COMP = find_file("verify_submission_dqi.py").parent.parent.parent
VER_PY = COMP / "verifiers/dqi/verify_submission_dqi.py"
KONRAD_3FB = find_file("dqi_3fb3bafb.kmb.xz")
sys.path[:0] = [str(COMP / "kickmix"), str(COMP / "verifiers")]

import kickmix as km
import numpy as np
from dqi import verify_submission_dqi as dqi_ver
import physical_sites as ps

kmb_base = TMP / "3fb3bafb.kmb"
with lzma.open(KONRAD_3FB, "rb") as src, kmb_base.open("wb") as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
base_sha = sha256_file(kmb_base)
assert base_sha == ps.DIGEST, f"Unexpected base sha: {base_sha}"
log(f"Verified base 3fb3bafb.kmb sha256={base_sha}")

# Step 1: Extract & certify both physical sites directly from 3fb3bafb.kmb!
replacements = {}
with kmb_base.open("rb") as stream:
    for site in (1, 2):
        start, end, cx, x = ps.SITES[site - 1]
        ops = ps.window(stream, site)
        terms, affine, (poly, scalar), constants = ps.certificate(ops)
        ps.native_compare(ops, terms, affine, site, shots=256)
        old_lines = [
            f"{({49: 'CCX', 33: 'CX', 17: 'X'}[op])} " + " ".join(f"q{q}" for q in qs)
            for op, qs in ops
        ]
        new_lines = [
            f"{name} " + " ".join(f"q{q}" for q in qs)
            for name, qs in ps.literal_gates(ops, terms, affine)
        ]
        replacements[site] = (start, end, old_lines, new_lines)
        log(f"Certified site {site}: [{start}, {end}) old_ops={len(old_lines)} new_ops={len(new_lines)} poly={hex(poly)} native_256=PASS")

# Step 2: Export 3fb3bafb.kmx, verify exact 1-to-1 gate match on both slices, and splice!
kmx_base = TMP / "3fb3bafb.kmx"
kmx_new = TMP / "dqi_wave1_fourier36.kmx"
circ_base = km.Circuit.from_file(str(kmb_base), format="kmb")
base_stats = circ_base.operation_statistics()
base_nq = circ_base.num_qubits
log(f"Base circuit: Q={base_nq}, len={len(circ_base)}, stats={base_stats}")
circ_base.to_file(str(kmx_base), format="kmx")
del circ_base
gc.collect()

# Count header/non-op lines before first gate (KMX puts 4,165+ register definitions at top!)
VALID_OPS = {
    "BIT_STORE0", "BIT_STORE1", "BIT_INVERT", "BIT_COPY", "BIT_XOR", "BIT_AND",
    "BIT_OR", "BIT_NOT", "BIT_NAND", "BIT_NOR", "BIT_XNOR", "BIT_EQ",
    "X", "Z", "H", "S", "CX", "CZ", "CCX", "CCZ", "SWAP", "CSWAP", "R", "HMR",
    "M", "MR", "PUSH_CONDITION", "POP_CONDITION", "NEG",
}
first_lines = []
hdr_count = None
with kmx_base.open("r") as f:
    for i, line in enumerate(f):
        s = line.strip()
        if i < 5:
            first_lines.append((i, s[:80]))
        if not s or s.startswith("#"):
            continue
        tok = s.split()[0]
        if tok in VALID_OPS:
            hdr_count = i
            first_lines.append((i, f"FIRST_OP: {s[:80]}"))
            break
assert hdr_count is not None, f"Could not find first op! sample={first_lines}"
log(f"Detected KMX header line count = {hdr_count}; sample lines: {first_lines}")

# Stream-splice with 100% exact line-by-line verification!
s1, e1, old1, new1 = replacements[1]
s2, e2, old2, new2 = replacements[2]
assert e1 < s2

# Wait: confirm whether KMX registers are at top (hdr_count) AND whether op_idx aligns 1-to-1 with KMB op_idx!
# Note: KMB op stream excludes register headers; check first line at op_idx == s1!
mismatches = 0
matched_1 = 0
matched_2 = 0
with kmx_base.open("r") as fin, kmx_new.open("w") as fout:
    # Copy header lines verbatim
    for _ in range(hdr_count):
        fout.write(fin.readline())
    op_idx = 0
    for raw in fin:
        s = raw.strip()
        if not s or s.startswith("#"):
            fout.write(raw)
            continue
        if s1 <= op_idx < e1:
            exp = old1[op_idx - s1]
            if s != exp:
                if mismatches < 5:
                    log(f"MISMATCH site1 op={op_idx}: got={s!r} exp={exp!r}")
                mismatches += 1
            else:
                matched_1 += 1
            if op_idx == s1:
                for nl in new1:
                    fout.write(nl + "\n")
        elif s2 <= op_idx < e2:
            exp = old2[op_idx - s2]
            if s != exp:
                if mismatches < 5:
                    log(f"MISMATCH site2 op={op_idx}: got={s!r} exp={exp!r}")
                mismatches += 1
            else:
                matched_2 += 1
            if op_idx == s2:
                for nl in new2:
                    fout.write(nl + "\n")
        else:
            fout.write(raw)
        op_idx += 1

log(f"Splice done: total_ops={op_idx}, matched_1={matched_1}/{len(old1)}, matched_2={matched_2}/{len(old2)}, mismatches={mismatches}")
assert mismatches == 0 and matched_1 == len(old1) and matched_2 == len(old2), "Exact gate splice verification failed!"

# Step 3: Compile patched KMX -> KMB
kmb_new = TMP / "dqi_wave1_fourier36.kmb"
circ_new = km.Circuit.from_file(str(kmx_new), format="kmx")
new_stats = circ_new.operation_statistics()
new_nq = circ_new.num_qubits
log(f"New circuit: Q={new_nq}, len={len(circ_new)}, stats={new_stats}")
assert new_nq == base_nq == 900
old_t = int(base_stats.num_toffoli_like)
new_t = int(new_stats.num_toffoli_like)
log(f"Static Toffoli-like: {old_t} -> {new_t} (delta = {new_t - old_t})")
assert new_t - old_t == -36, f"Expected -36 static T, got {new_t - old_t}"
circ_new.to_file(str(kmb_new), format="kmb")
new_sha = sha256_file(kmb_new)
log(f"Wrote dqi_wave1_fourier36.kmb sha256={new_sha}")

# Step 4: Fast 2,048-shot paired check vs 3fb3bafb using official dqi_ver.verify!
def paired_check(path_a: Path, path_b: Path, n_shots: int = 2048):
    spec = dqi_ver.ProblemSpecDQI.benchmark_instance(num_shots=n_shots)
    tables = dqi_ver.FieldTables(km.GF2Field(spec.degree))
    shots = dqi_ver.sample_shots(spec, tables, np.random.default_rng(42), n_shots)
    out = {}
    for label, p in [("base", path_a), ("new", path_b)]:
        c = km.Circuit.from_file(str(p), format="kmb")
        r = dqi_ver.verify(c, spec, seed=42, shots=shots)
        del c
        gc.collect()
        out[label] = {
            "val_err": r["value_errors"],
            "ph_err": r["phase_errors"],
            "mean_T": r["mean_toffoli_like_per_shot"] if "mean_toffoli_like_per_shot" in r else r.get("toffolis", r.get("mean_toffolis")),
            "score": r["score"],
            "raw_keys": {k: v for k, v in r.items() if isinstance(v, (int, float, str))},
        }
        # Extract exact mean_T robustly from score / (rep * Q^2) if key differs
        if out[label]["mean_T"] is None:
            for k, v in r.items():
                if "toffoli" in k.lower() and isinstance(v, float):
                    out[label]["mean_T"] = v
                    break
        log(f"Paired 2048-shot [{label}]: val_err={out[label]['val_err']} ph_err={out[label]['ph_err']} mean_T={out[label]['mean_T']}")
    return out

del circ_new
gc.collect()
paired = paired_check(kmb_base, kmb_new, 2048)
delta_paired = paired["new"]["mean_T"] - paired["base"]["mean_T"]
log(f"Paired 2048-shot delta mean_T = {delta_paired:+.6f}")
assert abs(delta_paired - (-36.0)) < 1e-6, f"Expected exact -36.0 delta, got {delta_paired}"

# Compress output KMB early so it is preserved even if anything later times out!
out_xz = WORK / "dqi_wave1_fourier36.kmb.xz"
with kmb_new.open("rb") as src, lzma.open(out_xz, "wb", preset=1) as dst:
    shutil.copyfileobj(src, dst, 4 * 1024 * 1024)
log(f"Saved compressed artifact {out_xz} ({out_xz.stat().st_size / 1e6:.2f} MB)")

# Step 5: Unmodified official verify_submission_dqi.py across 5 independent salts!
SALTS = ["", "draw-01", "draw-02", "draw-03", "draw-04"]

def run_official_5salt(kmb_path: Path, tag: str):
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{COMP / 'kickmix'}:{COMP / 'verifiers'}"
    results = []
    for salt in SALTS:
        cmd = [sys.executable, str(VER_PY), str(kmb_path)]
        if salt:
            cmd += ["--salt", salt]
        t_s = time.time()
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        dt = time.time() - t_s
        txt = proc.stdout.strip()
        log(f"[{tag} salt={salt!r} {dt:.1f}s] {txt}")
        # Parse JSON or key=val from stdout
        rec = {"salt": salt, "elapsed_s": round(dt, 2), "stdout": txt}
        try:
            rec["parsed"] = json.loads(txt)
        except Exception:
            pass
        results.append(rec)
    return results

res_new = run_official_5salt(kmb_new, "wave1_fourier36")
summary = {
    "candidate": "dqi_wave1_fourier36",
    "base_sha256": base_sha,
    "new_sha256": new_sha,
    "qubits": new_nq,
    "static_toffoli_base": old_t,
    "static_toffoli_new": new_t,
    "static_delta": new_t - old_t,
    "paired_2048": paired,
    "official_5salt_new": res_new,
}
(WORK / "wave1_fourier36_verify.json").write_text(json.dumps(summary, indent=2))
log("Wrote wave1_fourier36_verify.json (new 5-salt complete!). Running base 5-salt comparison...")

res_base = run_official_5salt(kmb_base, "base_3fb3bafb")
summary["official_5salt_base"] = res_base
(WORK / "wave1_fourier36_verify.json").write_text(json.dumps(summary, indent=2))
log("ALL 5+5 OFFICIAL SALTS COMPLETE! Saved final wave1_fourier36_verify.json")
