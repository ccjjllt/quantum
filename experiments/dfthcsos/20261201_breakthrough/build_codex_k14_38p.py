#!/usr/bin/env python3
"""Build jiyujia/qcc-chem-v91-codex-k14-38p-20261203:
Exact 65,535-extension quotient-map screen + clean_cover(G, L, 38) on k=14 B1 (width=7, dim W=75)!
"""
import base64
import io
import json
import lzma
import py_compile
import tarfile
import zipfile
from pathlib import Path

BASE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
ZIP_PATH = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261203_v91_affine_stage_b/v91_affine_cpu.zip")
K14_MOD = BASE / "k14_deadplant.py"

WANT_FROM_ZIP = [
    "affine_stage_b.py",
    "evidence.py",
    "h8_standalone_brot.py",
    "h9_drop.py",
    "loader_emit.py",
    "loader_lift.py",
    "mu_search.py",
    "no_pfix.py",
    "qv2_dead_mask.npy",
    "ir/angle_k_14.ir.json",
]

buf = io.BytesIO()
with zipfile.ZipFile(ZIP_PATH) as z, tarfile.open(fileobj=buf, mode="w") as tf:
    for name in WANT_FROM_ZIP:
        data = z.read(name)
        ti = tarfile.TarInfo(name=name)
        ti.size = len(data)
        tf.addfile(ti, io.BytesIO(data))
    b = K14_MOD.read_bytes()
    ti = tarfile.TarInfo(name=K14_MOD.name)
    ti.size = len(b)
    tf.addfile(ti, io.BytesIO(b))

xz_bytes = lzma.compress(buf.getvalue(), preset=6)
b64_str = base64.b64encode(xz_bytes).decode("ascii")

SCRIPT_TMPL = r'''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-codex-k14-38p-20261203: Exact 65,535 extension screen + clean_cover on k=14 B1."""
import base64
import glob
import io
import json
import lzma
import shutil
import sys
import tarfile
import time
from itertools import combinations
from pathlib import Path

import numpy as np

B64_BUNDLE = "__B64_BUNDLE__"
OUT = Path("/kaggle/working")


def find_v91_dir() -> Path:
    for pat in ("/kaggle/input/**/v91_base", "/kaggle/input/**/best_verified_dfthcsos"):
        for h in sorted(glob.glob(pat, recursive=True)):
            hp = Path(h)
            if (hp / "submission.npz").is_file():
                return hp
    raise FileNotFoundError("v91_base not found")


def clean_cover(G, L, cap, deadline):
    import h8_standalone_brot as H

    N = len(L)
    if N > 2 * cap:
        return None
    fans = G.kernels(H.nullspace(L, G.a * G.b))
    pool, available = [], H.Span()
    for s, K in fans:
        for x, y in combinations(K, 2):
            u, v = G.feat(x, s), G.feat(y, s)
            pool.append((u, v, (x, y, s)))
            available.add(u)
            available.add(v)
    if len(available) != N:
        return None
    need = max(0, N - cap)

    def search(start, span, chosen):
        if time.monotonic() >= deadline:
            raise TimeoutError
        if len(chosen) == need:
            out, S = chosen[:], span.copy()
            for u, v, plane in pool:
                if len(S) == N:
                    break
                before = len(S)
                S.add(u)
                S.add(v)
                if len(S) > before:
                    out.append(plane)
            return out
        for i in range(start, len(pool) - (need - len(chosen)) + 1):
            u, v, plane = pool[i]
            S = span.copy()
            if S.add(u) and S.add(v):
                hit = search(i + 1, S, chosen + [plane])
                if hit is not None:
                    return hit
        return None

    return search(0, H.Span(), [])


def main():
    t0 = time.time()
    v91_dir = find_v91_dir()
    work_dir = Path("/tmp/v91_k14_38p")
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True)
    raw_tar = lzma.decompress(base64.b64decode(B64_BUNDLE))
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        tf.extractall(work_dir)
    sys.path.insert(0, str(work_dir))

    import h8_standalone_brot as H
    from h9_drop import planes, ro_masks, slot_structure
    import k14_deadplant as KD

    KD.worker_init(str(work_dir))
    with np.load(v91_dir / "submission.npz", allow_pickle=False) as z:
        words = z["angle_words"].copy()

    ir = json.loads((work_dir / "ir" / "angle_k_14.ir.json").read_text())
    prev = planes(words, 13)
    rm = ro_masks(ir)
    st = slot_structure(ir, prev)
    sp = st[-2]
    reg = [l for l in range(1, 16) if l not in sp]
    grid, codec = KD.make_grid(words, 14)
    prods = [f for f in ir["features"] if f["kind"] == "product"]
    b23_c = [codec.reduce(rm[f["name"]])[1] for f in prods[39:120]]
    us = H.nullspace(b23_c, codec.n)
    assert len(us) == 7

    rows = []
    for b in range(76):
        vec = 0
        for j, u in enumerate(us):
            for i, l in enumerate(reg):
                if KD.dot(grid[b][l], u):
                    vec |= 1 << (j * 13 + i)
        rows.append(vec)
    W = KD.independent(rows)
    assert len(W) == 75
    G = H.Group(13, 7, W, seed=7)

    # Precompute quotient basis for F2^91 / W (dim 16!)
    # Reduce any v in F2^91 mod W, map into 16-bit quotient vector q(v)!
    piv_w = {}
    for v in W:
        while v:
            h = v.bit_length() - 1
            if h not in piv_w:
                piv_w[h] = v
                break
            v ^= piv_w[h]
    w_ordered = sorted(piv_w.items(), reverse=True)
    q_bits = [i for i in range(91) if i not in piv_w]
    assert len(q_bits) == 16
    q_pos = {bit: idx for idx, bit in enumerate(q_bits)}

    def mod_w_16(v):
        for h, pv in w_ordered:
            if (v >> h) & 1:
                v ^= pv
        out = 0
        while v:
            b = v & -v
            idx = b.bit_length() - 1
            out |= 1 << q_pos[idx]
            v ^= b
        return out

    # For each mask s in 1..127: compute im(A_s) in F2^16 and ker(A_s) dim!
    # Vectorized over all g in 1..65535 using uint8 counters!
    plane_capable = np.zeros(65536, dtype=np.int32)
    extra_dim = np.zeros(65536, dtype=np.int32)
    base_capable = 0
    for s in range(1, 128):
        tr = H.Tracked()
        for y_bit in range(13):
            qv = mod_w_16(G.feat(1 << y_bit, s))
            tr.add(qv)
        ker_dim = 13 - len(tr.piv)
        if ker_dim >= 2:
            base_capable += 1
        # Enumerate im(A_s) inside F2^16 (at most 2^13 = 8192 elements!)
        basis_im = [pv for pv, _ in tr.piv.values()]
        im_vals = np.array([0], dtype=np.int32)
        for bv in basis_im:
            im_vals = np.concatenate([im_vals, im_vals ^ bv])
        # g in im_vals (nonzero) increases dim(A_s^-1(<g>)) from ker_dim to ker_dim + 1!
        extra_dim[im_vals] += 1
        if ker_dim == 1:
            plane_capable[im_vals] += 1

    total_capable = base_capable + plane_capable
    max_cap = int(total_capable[1:].max())
    max_ext = int(extra_dim[1:].max())
    print(f"Screened all 65,535 extensions in {time.time()-t0:.2f}s: base_capable={base_capable}, max_plane_capable={max_cap}, max_extra_dim={max_ext}", flush=True)

    # Rank candidate g by total_capable and extra_dim, check exact avail_rank == 76 and clean_cover!
    cands = np.argsort(-(total_capable[1:] * 100 + extra_dim[1:]))[:500] + 1
    full_avail = []
    winner = None
    for idx_c, g16 in enumerate(cands):
        g91 = 0
        for bi, qbit in enumerate(q_bits):
            if (int(g16) >> bi) & 1:
                g91 |= 1 << qbit
        L = W + [g91]
        fans = G.kernels(H.nullspace(L, 91))
        avail = H.Span()
        for s, K in fans:
            for x, y in combinations(K, 2):
                avail.add(G.feat(x, s))
                avail.add(G.feat(y, s))
        if len(avail) == 76:
            full_avail.append(int(g16))
            print(f"  [CAND {idx_c}] g16={hex(int(g16))} avail_rank=76!! Running clean_cover(38)...", flush=True)
            try:
                cov = clean_cover(G, L, 38, time.monotonic() + 60.0)
                if cov is not None:
                    winner = dict(g16=hex(int(g16)), planes=cov)
                    (OUT / "k14_38p_b1_cover.json").write_text(json.dumps(winner, indent=2))
                    print("  *** FOUND EXACT 38-PLANE COVER FOR k=14 B1!! ***", flush=True)
                    break
            except TimeoutError:
                print(f"  [CAND {idx_c}] clean_cover timed out (60s)", flush=True)
        elif idx_c < 10:
            print(f"  [TOP {idx_c}] g16={hex(int(g16))} plane_capable={int(total_capable[g16])} avail_rank={len(avail)}/76", flush=True)

    summary = dict(
        base_capable=base_capable,
        max_plane_capable=max_cap,
        max_extra_dim=max_ext,
        n_full_avail_top500=len(full_avail),
        winner=winner is not None,
        elapsed_s=round(time.time() - t0, 2),
    )
    (OUT / "k14_38p_summary.json").write_text(json.dumps(summary, indent=2))
    print("SUMMARY:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
'''

kdir = BASE / "kaggle_jiyujia_v91_codex_k14_38p"
kdir.mkdir(parents=True, exist_ok=True)
sp = kdir / "run_k14_38p.py"
sp.write_text(SCRIPT_TMPL.replace("__B64_BUNDLE__", b64_str))
py_compile.compile(str(sp), doraise=True)
meta = {
    "id": "jiyujia/qcc-chem-v91-codex-k14-38p-20261203",
    "title": "qcc-chem-v91-codex-k14-38p-20261203",
    "code_file": "run_k14_38p.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": ["jiyujia/qcc-chem-v91-prune-c-20261201"],
    "model_sources": [],
}
(kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("Built", kdir)
