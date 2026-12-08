"""Fast 5-second Kaggle CPU Audit of:
1. Full 1,000-op Toffoli/CSWAP/CCZ/HMR map of c04bf1d0 (finding ALL forward/backward asymmetries!).
2. Complete dump of Forward Normalizer [0..1050] & Inverse Normalizer [34300..35471] (14 CSWAP vs 28 CSWAP!).
3. Complete dump of Phaser [10540..11675] (already also in cegar_phaser, guaranteed fast here!).
"""
from __future__ import annotations

import os
import sys
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

T0 = time.time()


def main():
    comp_dir = sub_zip = None
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if "kickmix.so" in files and comp_dir is None:
            comp_dir = Path(root).parent
        if "submission.zip" in files and "vqcc-33-40-sota" in root:
            sub_zip = Path(root) / "submission.zip"
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        Path("/tmp/c04bf1d0.kmb").write_bytes(zf.read("invsqrt.kmb"))
    c = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    ops = [ln for ln in str(c).splitlines() if ln.strip() and not ln.startswith(("REGISTER", "APPEND_TO_REGISTER"))]
    print(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(ops)}", flush=True)

    # 1. Bucket census every 1000 ops
    print("\n=== 1000-OP BUCKET GATE CENSUS ===", flush=True)
    for b0 in range(0, len(ops), 1000):
        b1 = min(len(ops), b0 + 1000)
        uc = Counter()
        cc = Counter()
        depth = 0
        for ln in ops[b0:b1]:
            g = ln.split()[0]
            if g == "PUSH_CONDITION":
                depth += 1
            elif g == "POP_CONDITION":
                depth -= 1
            is_c = (depth > 0) or (" if " in ln)
            if g in ("CCX", "CSWAP", "CCZ", "HMR", "Z_POW"):
                (cc if is_c else uc)[g] += 1
        print(f"  [{b0:5d}..{b1:5d}): uCCX={uc['CCX']:3d} uCSW={uc['CSWAP']:2d} | "
              f"cCCX={cc['CCX']:3d} cCCZ={cc['CCZ']:2d} | uHMR={uc['HMR']:3d} cHMR={cc['HMR']:3d} | ZP={uc['Z_POW']:2d}", flush=True)

    # 2. Save exact ops for Forward Normalizer, Phaser, Inverse Normalizer
    Path("/kaggle/working/norm_fwd_0_1050.txt").write_text(
        "\n".join(f"{i:5d}: {ops[i]}" for i in range(0, 1050)) + "\n"
    )
    Path("/kaggle/working/norm_inv_34300_end.txt").write_text(
        "\n".join(f"{i:5d}: {ops[i]}" for i in range(34300, len(ops))) + "\n"
    )
    Path("/kaggle/working/phaser_10540_11675.txt").write_text(
        "\n".join(f"{i:5d}: {ops[i]}" for i in range(10540, 11675)) + "\n"
    )

    # Print summary of Forward Normalizer [0..1050] vs Inverse Normalizer [34300..35471]
    for name, lo, hi in [("FWD_NORM [0..1050]", 0, 1050), ("INV_NORM [34300..35471]", 34300, len(ops))]:
        cnt = Counter(ops[i].split()[0] for i in range(lo, hi))
        print(f"\n=== {name}: {dict(cnt)} ===", flush=True)
        for i in range(lo, hi):
            g = ops[i].split()[0]
            if g in ("CCX", "CSWAP", "CCZ", "HMR", "Z_POW"):
                print(f"  {i:5d}: {ops[i]}", flush=True)

    print(f"\nDONE in {time.time()-T0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
