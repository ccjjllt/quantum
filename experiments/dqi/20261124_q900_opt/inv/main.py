"""Inventory the attached inputs, then measure every DQI circuit candidate found.

Goal: locate a 890Q DQI member (public line `5291b30cf5a5` / `175a61e31f5a`, leotang09 generator),
report sha256 / num_qubits / num_bits / registers / ops / static Toffoli / op histogram and any
INFO_TAG stage names, so a stage-by-stage T comparison against the 900Q `4b572141` can be built.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import lzma
import shutil
import sys
import time
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
TMP = Path("/tmp/inv")
TMP.mkdir(parents=True, exist_ok=True)

input_root = Path("/kaggle/input")
verifiers_dir = next(input_root.rglob("verify_submission_dqi.py")).parents[1]
kickmix_dir = verifiers_dir.parent / "kickmix"
sys.path.insert(0, str(kickmix_dir))
sys.path.insert(1, str(verifiers_dir))

import kickmix as km  # noqa: E402


def sha_of(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory() -> dict:
    inv: dict[str, dict] = {}
    for top in sorted(input_root.iterdir()):
        files = []
        for p in sorted(top.rglob("*")):
            if p.is_file():
                files.append({"rel": str(p.relative_to(top)), "size": p.stat().st_size})
        inv[top.name] = {"n": len(files), "bytes": sum(f["size"] for f in files), "files": files[:400]}
    (WORK / "inventory.json").write_text(json.dumps(inv, indent=1))
    return inv


def stage_tags(kmx_path: Path, cap: int = 4_000_000) -> dict:
    """Count INFO_TAG names in the first `cap` lines (cheap presence probe)."""
    tags: Counter = Counter()
    n = 0
    with kmx_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith('INFO_TAG "'):
                tags[line.strip().split('"', 2)[1]] += 1
            n += 1
            if n > cap:
                break
    return {"n_lines_scanned": n, "tag_kinds": len(tags), "tags_top": tags.most_common(60)}


def measure(name: str, path: Path, kmb_sha: str) -> dict:
    t0 = time.time()
    c = km.Circuit.from_file(str(path), format="kmb")
    st = c.operation_statistics()
    info = {
        "name": name,
        "kmb_sha256": kmb_sha,
        "bytes": path.stat().st_size,
        "num_qubits": int(c.num_qubits),
        "num_bits": int(c.num_bits),
        "num_registers": int(c.num_registers),
        "num_ops": int(len(c)),
        "static_toffoli_like": int(st.num_toffoli_like),
        "reaction_depth": int(c.reaction_depth()),
        "op_hist": dict(st),
        "load_seconds": round(time.time() - t0, 2),
    }
    print(f"  {name}: Q={info['num_qubits']} B={info['num_bits']} R={info['num_registers']} "
          f"ops={info['num_ops']:,} T={info['static_toffoli_like']:,} depth={info['reaction_depth']}", flush=True)
    if 850 <= info["num_qubits"] <= 950:
        kmx = TMP / f"{name}.kmx"
        c.to_file(str(kmx), format="kmx")
        info["stage_probe"] = stage_tags(kmx)
        print(f"    stage probe: {info['stage_probe']['tag_kinds']} tag kinds", flush=True)
        kmx.unlink(missing_ok=True)
    del c
    return info


def main() -> None:
    t0 = time.time()
    inv = inventory()
    print("input sources:", {k: (v["n"], v["bytes"]) for k, v in inv.items()}, flush=True)

    cands: list[tuple[str, Path, str]] = []  # (label, kmb path, sha)

    for top in sorted(input_root.iterdir()):
        for p in sorted(top.rglob("*")):
            if not p.is_file():
                continue
            nm = p.name.lower()
            if p.suffix == ".kmb" and "dqi" in nm:
                dst = TMP / f"{top.name}__{p.name}"
                shutil.copy2(p, dst)
                cands.append((f"{top.name}:{p.name}", dst, sha_of(dst)))
            elif nm.endswith(".kmb.xz") and "dqi" in nm:
                dst = TMP / f"{top.name}__{p.name[:-3]}"
                with lzma.open(p, "rb") as s, dst.open("wb") as d:
                    shutil.copyfileobj(s, d, length=1 << 20)
                cands.append((f"{top.name}:{p.name}", dst, sha_of(dst)))
            elif p.suffix == ".zip":
                try:
                    with zipfile.ZipFile(p) as zf:
                        members = [m for m in zf.namelist() if m.lower().endswith(".kmb") and "dqi" in m.lower()]
                        for m in members:
                            dst = TMP / f"{top.name}__{p.parent.name}__{Path(m).name}"
                            with zf.open(m) as s, dst.open("wb") as d:
                                shutil.copyfileobj(s, d, length=1 << 20)
                            cands.append((f"{top.name}:{p.relative_to(top)}!{m}", dst, sha_of(dst)))
                except zipfile.BadZipFile:
                    print("bad zip:", p, flush=True)

    print(f"\ncandidates: {len(cands)}", flush=True)
    out = []
    for label, path, sha in cands:
        out.append(measure(label, path, sha))
        path.unlink(missing_ok=True)

    # small generator sources for later inspection
    src_dir = WORK / "gen_src"
    src_dir.mkdir(exist_ok=True)
    copied = []
    for top in sorted(input_root.iterdir()):
        for p in sorted(top.rglob("*")):
            if p.is_file() and p.suffix in (".py", ".json", ".md") and p.stat().st_size < 300_000:
                tok = p.as_posix()
                if any(t in tok for t in ("t7421", "eligible", "reproducible", "task-generators")):
                    dst = src_dir / f"{top.name[:24]}__{p.name}"
                    if not dst.exists():
                        shutil.copy2(p, dst)
                        copied.append({"src": tok, "dst": dst.name, "size": p.stat().st_size})

    (WORK / "circuits.json").write_text(json.dumps(out, indent=2))
    (WORK / "sources_copied.json").write_text(json.dumps(copied, indent=1))
    shutil.rmtree(TMP, ignore_errors=True)
    print("DONE", json.dumps({"candidates": len(out), "elapsed": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
