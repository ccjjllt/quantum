#!/usr/bin/env python3
"""Build 100% self-contained private ccjjllt/qcc-chem-v91-k13-cuda-20261203 Kaggle GPU kernel!
Zero external kernel_sources, zero datasets — embeds v91_affine scripts + k13/k14 IR + words/edges
+ our Zero-Saturation Warp-Cooperative CUDA 5-group 1t engine (~180 KB total!).
"""
import base64
import io
import json
import lzma
from pathlib import Path
import numpy as np

BASE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
AFF = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/v91_h9_drop_tail_out/v91_affine")
NPZ = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/gpu_monster_out/v91_base/submission.npz")
OUT_DIR = BASE / "kaggle_ccjjllt_v91_k13_cuda"
OUT_DIR.mkdir(parents=True, exist_ok=True)

embedded = {}

def add_bytes(rel_path: str, raw: bytes):
    embedded[rel_path] = base64.b85encode(lzma.compress(raw, preset=6)).decode("ascii")

# 1. All support .py + qv2_dead_mask.npy from v91_affine
for fn in (
    "affine_stage_b.py", "evidence.py", "h8_standalone_brot.py", "h9_drop.py",
    "loader_emit.py", "loader_lift.py", "mu_search.py", "no_pfix.py", "qv2_dead_mask.npy",
):
    add_bytes(fn, (AFF / fn).read_bytes())

# 2. IR for k=13 (target) and k=14 (selftest!)
for fn in ("ir/angle_k_13.ir.json", "ir/angle_k_14.ir.json"):
    add_bytes(fn, (AFF / fn).read_bytes())

# 3. Minimal submission.npz with ONLY angle_words + tree_edges (compact ~30 KB!)
with np.load(NPZ, allow_pickle=False) as z:
    buf = io.BytesIO()
    np.savez(buf, angle_words=z["angle_words"], tree_edges=z["tree_edges"])
    add_bytes("v91_min.npz", buf.getvalue())

# 4. Our CUDA 5-group 1t solver stack
for fn in ("k14_deadplant.py", "fivegroup_1t_solver.py", "cuda_5grp_1t.cu", "fivegroup_1t_cuda.py"):
    add_bytes(fn, (BASE / fn).read_bytes())

meta = {
    "id": "ccjjllt/qcc-chem-v91-k13-cuda-20261203",
    "title": "qcc-chem-v91-k13-cuda-20261203",
    "code_file": "run_ccjjllt_k13_cuda.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": [],
    "model_sources": [],
}
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

driver = f'''#!/usr/bin/env python3
"""ccjjllt/qcc-chem-v91-k13-cuda-20261203:
Self-contained Kaggle GPU (P100 / T4 x2) Zero-Saturation Warp-Cooperative CUDA 5-group 1t solver on k=13 (206->205T)!
"""
import base64
import glob
import json
import lzma
import os
import subprocess
import sys
import time
from pathlib import Path

EMBEDDED = {json.dumps(embedded)}

OUT = Path("/kaggle/working")
WORK = OUT / "k13_cuda_work"
WORK.mkdir(parents=True, exist_ok=True)


def find_km():
    hits = sorted(glob.glob("/kaggle/input/**/kickmix*.so", recursive=True))
    return Path(hits[0]).parent if hits else None


def main():
    t0 = time.time()
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total", "--format=csv,noheader"]
    ).decode().strip().splitlines()
    print("=== KAGGLE ccjjllt GPUs DETECTED ===", flush=True)
    caps = []
    for ln in smi:
        print(" ", ln, flush=True)
        caps.append(ln.split(",")[2].strip().replace(".", ""))
    n_gpus = len(caps)
    arch = f"sm_{{caps[0]}}"
    print(f"Using n_gpus={{n_gpus}}, nvcc -arch={{arch}}", flush=True)

    # Unpack all embedded files cleanly
    for rel, b85 in EMBEDDED.items():
        dst = WORK / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        raw = lzma.decompress(base64.b85decode(b85))
        if rel == "fivegroup_1t_cuda.py":
            dst.write_text(raw.decode("utf-8").replace("-arch=sm_75", f"-arch={{arch}}"))
        else:
            dst.write_bytes(raw)

    v91_min = WORK / "v91_min.npz"
    km_dir = find_km()
    env0 = os.environ.copy()
    env0["CUDA_VISIBLE_DEVICES"] = "0"
    env0["PYTHONPATH"] = (f"{{km_dir}}:" if km_dir else "") + f"{{WORK}}:" + env0.get("PYTHONPATH", "")

    print("\\n=== Running CUDA --selftest on GPU 0 ===", flush=True)
    subprocess.check_call(
        ["python3", "-u", str(WORK / "fivegroup_1t_cuda.py"), "--selftest",
         "--work-dir", str(WORK), "--v91-npz", str(v91_min)],
        env=env0,
    )

    # Launch 1 worker per GPU! GPU 0 attacks tm=0x1D2F4F (seed 1333 -> cubic pooling with Colab T4s!),
    # GPU 1 (if T4 x2) attacks tm=0x744411,0x696B5E (seed 1344) in parallel!
    gpu_configs = [
        (0, "1D2F4F,696B5E,744411", 1333, OUT / "k13_cuda_gpu0"),
        (1, "744411,696B5E,1D2F4F", 1344, OUT / "k13_cuda_gpu1"),
    ]
    procs = []
    for gi, tms, sd, odir in gpu_configs[:n_gpus]:
        odir.mkdir(parents=True, exist_ok=True)
        env = env0.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gi)
        lp = OUT / f"gpu{{gi}}_k13.log"
        cmd = [
            "python3", "-u", str(WORK / "fivegroup_1t_cuda.py"),
            "--slot", "13", "--tm-hex", tms,
            "--time-limit", "30000", "--per-tm", "14400", "--seed", str(sd),
            "--work-dir", str(WORK), "--v91-npz", str(v91_min), "--out-dir", str(odir),
        ]
        print(f"Launching GPU {{gi}} worker: tm={{tms}} seed={{sd}} -> {{odir}}", flush=True)
        lf = open(lp, "w")
        p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((gi, p, odir, lp, lf))

    last_print = time.time()
    winner = None
    while True:
        alive = 0
        for gi, p, odir, lp, lf in procs:
            if p.poll() is None:
                alive += 1
            if (odir / "win_k13.json").is_file():
                winner = (gi, odir)
                break
        if winner is not None:
            gi, odir = winner
            print(f"\\n*** WINNER ON GPU {{gi}}!! {{odir / 'win_k13.json'}} ***", flush=True)
            for _, p, _, _, lf in procs:
                if p.poll() is None:
                    p.terminate()
                lf.close()
            break
        if time.time() - last_print > 180:
            last_print = time.time()
            print(f"\\n--- Progress @ {{(time.time()-t0)/60:.1f}} min ---", flush=True)
            for gi, p, odir, lp, _ in procs:
                tail = lp.read_text().splitlines()[-3:] if lp.is_file() else []
                wins = [x.name for x in sorted(odir.glob("col0_*.json"))]
                print(f"  GPU {{gi}} (rc={{p.poll()}} col0={{wins}}): " + " | ".join(tail), flush=True)
        if alive == 0:
            for _, _, _, _, lf in procs:
                lf.close()
            break
        time.sleep(15)

    summary = dict(elapsed_s=round(time.time() - t0, 1), n_gpus=n_gpus, arch=arch, winner=str(winner))
    if winner is not None:
        gi, odir = winner
        summary["win_meta"] = json.loads((odir / "win_k13.json").read_text())
        try:
            sys.path.insert(0, str(WORK))
            if km_dir:
                sys.path.insert(0, str(km_dir))
            import numpy as np
            import k14_deadplant as KD
            from affine_stage_b import _emit_plan
            from h9_drop import planes, ro_masks, expand, values, ev
            KD.worker_init(str(WORK))
            bc = sorted(odir.glob("both_cols_k13_*.json"))[0]
            data = json.loads(bc.read_text())
            changed = np.load(odir / "changed_words_k13.npy")
            with np.load(v91_min, allow_pickle=False) as z:
                words = z["angle_words"].copy()
            k = 13
            sp = tuple(data["sp"])
            reg = [l for l in range(1, 16) if l not in sp]
            grid, codec = KD.make_grid(words, k)
            ir = json.loads((WORK / "ir" / f"angle_k_{{k}}.ir.json").read_text())
            tt = values(ir, planes(words, k - 1))[0]
            rm = ro_masks(ir)
            P = []
            for f in ir["features"]:
                if f["kind"] != "product": continue
                u_tt, v_tt = ev(expand(ir, f["inputs"][0]), tt), ev(expand(ir, f["inputs"][1]), tt)
                u0, v0 = u_tt & 1, v_tt & 1
                y1 = sum((((u_tt >> l) & 1) ^ u0) << i for i, l in enumerate(reg))
                y2 = sum((((v_tt >> l) & 1) ^ v0) << i for i, l in enumerate(reg))
                if not y1 and not y2: continue
                A1 = sum((((u_tt >> (16 * b)) & 1) ^ u0) << b for b in range(77))
                A2 = sum((((v_tt >> (16 * b)) & 1) ^ v0) << b for b in range(77))
                _, c_m = codec.reduce(rm.get(f["name"], 0))
                if y1 and y2 and y1 != y2: A1, A2 = A2, A1
                elif not y1: y1, y2, A1, A2 = y2, 0, A1, 0
                elif not y2: y1, y2, A1, A2 = y1, 0, A2, 0
                elif y1 == y2: y2, A1, A2 = 0, A1 ^ A2, 0
                P.append(dict(y1=y1, y2=y2, A1=A1, A2=A2, mask=c_m))
            final = [list(row) for row in grid]
            for key, delta in data["edits"].items():
                b_s, c_s = key.split(",")
                final[int(b_s)][int(c_s)] ^= int(delta)
            sols = {{int(kk): vv for kk, vv in data["sols"].items()}}
            for s in sols.values():
                s["assigned"] = {{int(ak): int(av) for ak, av in s["assigned"].items()}}
            a2 = {{j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}}
            for s in sols.values():
                a2.update(s["assigned"])
            plan = _emit_plan(P, final, 77, 1219, list(sp), data["tm"], sols, a2)
            _, kmx, stats = KD.deadplant_zero_pfix(changed, k, plan, seed=1333, seconds=180, max_toffolis=205)
            (OUT / "angle_k_13_205T.kmx").write_text(kmx)
            summary["emit_stats"] = stats
            print(f"*** EMITTED angle_k_13_205T.kmx!! stats={{stats}} ***", flush=True)
        except Exception as exc:
            summary["emit_err"] = str(exc)
            print(f"Emit note: {{exc}}", flush=True)

    (OUT / "k13_cuda_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"ALL DONE in {{time.time()-t0:.1f}}s!", flush=True)


if __name__ == "__main__":
    main()
'''
(OUT_DIR / "run_ccjjllt_k13_cuda.py").write_text(driver)
print(f"Built {OUT_DIR / 'run_ccjjllt_k13_cuda.py'} ({len(driver):,} bytes)")
