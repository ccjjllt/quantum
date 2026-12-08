from collections import defaultdict
from hashlib import file_digest, sha256 as sha256_bytes
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import json
import os
import subprocess
import sys
import tempfile

ARCHIVE_SHA256 = '9ac7b7c8a45eab35bd8f7dd58357de542d786d2cc9d9b21bc98c4023d124b7ec'
BASELINE_INVSQRT_SHA256 = "c52e0b946cdd58bff7453e7b5db64c81f59cf7d7f0595263b309f575ef361bbc"
SOTA_INVSQRT_SHA256 = "c04bf1d09ff7e51bede10680cdeef79e87781dfa5c179fa2bea34f28a4cafa87"
DQI_SHA256 = "3fb3bafb43fe78f55c2d3f8b8ca996dd20738f177992cef3fca227b481ffcc0f"

INPUT_ROOT = Path(os.environ.get("QCC_INPUT", "/kaggle/input"))
WORK_DIR = Path(os.environ.get("QCC_WORKING", "/kaggle/working"))


def find_comp_dir():
    if "QCC_COMP" in os.environ:
        return Path(os.environ["QCC_COMP"])
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "kickmix.so" in files:
            return Path(root).parent
    raise FileNotFoundError(f"Could not locate kickmix.so under {INPUT_ROOT}")


COMP_DIR = find_comp_dir()
print(f"Competition data root: {COMP_DIR}")


def file_sha256(path):
    with Path(path).open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def find_source_zip():
    for root, _, files in os.walk(INPUT_ROOT, followlinks=True):
        if "submission.zip" in files:
            candidate = Path(root) / "submission.zip"
            if file_sha256(candidate) == ARCHIVE_SHA256:
                return candidate
    raise FileNotFoundError(
        "Could not locate pinned V91 submission.zip. Attach b05204047elias/when-fewer-qubits-cost-less."
    )


def apply_deferred_phase_patches(regs, ops, patches):
    """Apply verified deferred phase-repair patches to a parsed kickmix circuit."""
    begins = {p["start"]: p for p in patches}
    insert = defaultdict(list)
    for p in patches:
        for cut, qs, bits in p["edits"]:
            gate = " ".join((["NEG", "Z", "CZ"][len(qs)], *(f"q{q}" for q in qs)))
            if len(bits) == 1:
                insert[cut].append(f"{gate} if b{bits[0]}")
            elif bits:
                insert[cut].extend(f"PUSH_CONDITION if b{b}" for b in bits)
                insert[cut].append(gate)
                insert[cut].extend("POP_CONDITION" for b in bits)
            else:
                insert[cut].append(gate)

    emitted = list(regs)
    i = 0
    while i <= len(ops):
        emitted.extend(insert[i])
        window = begins.get(i)
        if window is not None:
            emitted.extend(window["body"])
            i = window["stop"]
        else:
            if i < len(ops):
                emitted.append(ops[i])
            i += 1
    return emitted


sys.path.insert(0, str(COMP_DIR / "kickmix"))
import kickmix as km

source_zip = find_source_zip()
print(f"Found pinned public archive: {source_zip}")

STAGE_DIR = Path(tempfile.mkdtemp(prefix="vqcc_sota_"))
with ZipFile(source_zip) as zf:
    zf.extractall(STAGE_DIR)

baseline_invsqrt = STAGE_DIR / "invsqrt.kmb"
assert file_sha256(baseline_invsqrt) == BASELINE_INVSQRT_SHA256, "Baseline invsqrt SHA-256 mismatch!"
assert file_sha256(STAGE_DIR / "dqi.kmb") == DQI_SHA256, "DQI SHA-256 mismatch!"

c_base = km.Circuit.from_file(str(baseline_invsqrt))
regs, ops = [], []
for line in str(c_base).splitlines():
    if line.startswith(("APPEND_TO_REGISTER", "REGISTER")):
        regs.append(line)
    elif line.strip():
        ops.append(line)

print(f"Baseline invsqrt.kmb : {c_base.num_qubits} qubits | {len(ops):,} ops | SHA-256 {BASELINE_INVSQRT_SHA256[:12]}...")

patched_lines = apply_deferred_phase_patches(regs, ops, PATCHES)
c_sota = km.Circuit("\n".join(patched_lines) + "\n")
sota_invsqrt = STAGE_DIR / "invsqrt.kmb"
c_sota.to_file(str(sota_invsqrt), format="kmb")

got_sha = file_sha256(sota_invsqrt)
print(f"Compiled SOTA invsqrt: {c_sota.num_qubits} qubits | {len(c_sota):,} ops | SHA-256 {got_sha}")
assert c_sota.num_qubits == 36
assert got_sha == SOTA_INVSQRT_SHA256, f"Expected {SOTA_INVSQRT_SHA256}, got {got_sha}"
print("EXACT BYTE-FOR-BYTE REPRODUCTION VERIFIED!")