#!/usr/bin/env python3
"""Build self-contained jiyujia/qcc-chem-v91-k13-cuda-20261203 private Kaggle GPU kernel!
Auto-detects GPU count (runs 2 parallel GPU workers on T4 x2!) and compute_cap (sm_75 / sm_60),
uses zero-saturation randomized-easy-pool Warp-Cooperative CUDA 5-group 1t solver on k=13 (206->205T),
and immediately emits angle_k_13.kmx when both columns solve!
"""
import base64
import json
import lzma
from pathlib import Path

BASE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/experiments/dfthcsos/20261201_breakthrough")
POOL_FILE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/dfthcsos/artifacts/20261201_breakthrough/colab_t4_k13_pool/pooled_lists_k13_c11_tm1d2f4f_s0.json")
OUT_DIR = BASE / "kaggle_jiyujia_v91_k13_cuda"
OUT_DIR.mkdir(parents=True, exist_ok=True)

files_to_embed = [
    "k14_deadplant.py",
    "fivegroup_1t_solver.py",
    "cuda_5grp_1t.cu",
    "fivegroup_1t_cuda.py",
]
embedded = {}
for fn in files_to_embed:
    raw = (BASE / fn).read_bytes()
    embedded[fn] = base64.b85encode(lzma.compress(raw, preset=6)).decode("ascii")
if POOL_FILE.is_file():
    embedded["pooled_lists_k13_c11_tm1d2f4f_s0.json"] = base64.b85encode(
        lzma.compress(POOL_FILE.read_bytes(), preset=6)
    ).decode("ascii")

meta = {
    "id": "jiyujia/qcc-chem-v91-k13-cuda-20261203",
    "title": "qcc-chem-v91-k13-cuda-20261203",
    "code_file": "run_k13_cuda.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["google-verifiable-quantum-circuit-compilation"],
    "kernel_sources": [
        "jiyujia/qcc-chem-v91-prune-c-20261201",
        "jiyujia/qcc-chem-v91-h9-drop-tail-20261201",
    ],
    "model_sources": [],
}
(OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")

driver = f'''#!/usr/bin/env python3
"""jiyujia/qcc-chem-v91-k13-cuda-20261203:
Multi-GPU (T4 x2 / P100) Zero-Saturation Warp-Cooperative CUDA 5-group 1t solver on k=13 (206->205T)!
"""
import base64
import glob
import json
import lzma
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

EMBEDDED = {json.dumps(embedded)}

OUT = Path("/kaggle/working")
WORK = OUT / "k13_cuda_work"
WORK.mkdir(parents=True, exist_ok=True)


def find_input(pat):
    hits = sorted(glob.glob(pat, recursive=True))
    return Path(hits[0]) if hits else None


def main():
    t0 = time.time()
    # 1. Detect GPUs & compute capability!
    smi = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,name,compute_cap,memory.total", "--format=csv,noheader"]
    ).decode().strip().splitlines()
    print("=== KAGGLE GPUs DETECTED ===", flush=True)
    caps = []
    for ln in smi:
        print(" ", ln, flush=True)
        parts = [x.strip() for x in ln.split(",")]
        cap = parts[2].replace(".", "")
        caps.append(cap)
    n_gpus = len(caps)
    arch = f"sm_{{caps[0]}}"
    print(f"Using n_gpus={{n_gpus}}, nvcc -arch={{arch}}", flush=True)

    # 2. Locate mounted v91_affine & v91_base!
    v91_affine = find_input("/kaggle/input/**/v91_affine")
    v91_base = find_input("/kaggle/input/**/v91_base/submission.npz")
    km_so = find_input("/kaggle/input/**/kickmix*.so")
    assert v91_affine and v91_base, f"Missing inputs: affine={{v91_affine}} base={{v91_base}}"
    print(f"Inputs: v91_affine={{v91_affine}} v91_base={{v91_base}} km={{km_so}}", flush=True)

    # Copy v91_affine files into WORK
    for item in v91_affine.iterdir():
        dst = WORK / item.name
        if item.is_dir():
            if not dst.exists():
                shutil.copytree(item, dst)
        else:
            shutil.copy2(item, dst)

    # Unpack embedded CUDA + Python sources and patch -arch=sm_75 -> detected arch!
    for fn, b85 in EMBEDDED.items():
        raw = lzma.decompress(base64.b85decode(b85))
        if fn == "fivegroup_1t_cuda.py":
            txt = raw.decode("utf-8").replace("-arch=sm_75", f"-arch={{arch}}")
            (WORK / fn).write_text(txt)
        else:
            (WORK / fn).write_bytes(raw)

    # Pre-compile libfg1t_cuda.so once and verify selftest!
    env0 = os.environ.copy()
    env0["CUDA_VISIBLE_DEVICES"] = "0"
    if km_so:
        env0["PYTHONPATH"] = str(km_so.parent) + ":" + str(WORK) + ":" + env0.get("PYTHONPATH", "")
    else:
        env0["PYTHONPATH"] = str(WORK) + ":" + env0.get("PYTHONPATH", "")

    print("\\n=== Running CUDA --selftest on GPU 0 ===", flush=True)
    subprocess.check_call(
        ["python3", "-u", str(WORK / "fivegroup_1t_cuda.py"), "--selftest",
         "--work-dir", str(WORK), "--v91-npz", str(v91_base)],
        env=env0,
    )

    # 3. Launch 1 worker per GPU (on T4 x2: BOTH GPUs pool cubically on tm=0x1D2F4F seeded from
    #    banked A=1524,B=1470,C=146 before rotating to 744411,696B5E! 8.3h uninterrupted!)
    procs = []
    gpu_configs = [
        (0, "1D2F4F,696B5E,744411", 1333, OUT / "k13_cuda_gpu0"),
        (1, "1D2F4F,744411,696B5E", 1344, OUT / "k13_cuda_gpu1"),
    ]
    time_budget = "30000"  # 8.3 hours (safe under Kaggle 12h GPU limit!)
    per_tm = "18000"       # 5 hours on pooled tm=0x1D2F4F!

    seed_pool = WORK / "pooled_lists_k13_c11_tm1d2f4f_s0.json"
    for gi, tms, sd, odir in gpu_configs[:n_gpus]:
        odir.mkdir(parents=True, exist_ok=True)
        if seed_pool.is_file():
            dst_ck = odir / "lists_k13_c11_tm1d2f4f_s0.json"
            if not dst_ck.is_file():
                shutil.copy2(seed_pool, dst_ck)
        env = env0.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gi)
        log_path = OUT / f"gpu{{gi}}_k13.log"
        cmd = [
            "python3", "-u", str(WORK / "fivegroup_1t_cuda.py"),
            "--slot", "13", "--tm-hex", tms,
            "--time-limit", time_budget, "--per-tm", per_tm, "--seed", str(sd),
            "--work-dir", str(WORK), "--v91-npz", str(v91_base), "--out-dir", str(odir),
        ]
        print(f"Launching GPU {{gi}} worker: tm={{tms}} seed={{sd}} -> {{odir}}", flush=True)
        lf = open(log_path, "w")
        p = subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((gi, p, odir, log_path, lf))

    # Monitor workers, sync multi-GPU cubic pools locally every 90s, & stop early if EITHER solves both columns!
    last_print = time.time()
    last_sync = time.time()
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
        if n_gpus > 1 and time.time() - last_sync > 90:
            last_sync = time.time()
            try:
                merged = {{"A": {{}}, "B": {{}}, "C": {{}}}}
                for _, _, odir, _, _ in procs:
                    ckp = odir / "lists_k13_c11_tm1d2f4f_s0.json"
                    if not ckp.is_file():
                        continue
                    try:
                        d_ck = json.loads(ckp.read_text())
                    except Exception:
                        continue
                    for nm in ("A", "B", "C"):
                        for grp, s5 in d_ck.get(nm, []):
                            key = tuple(sorted(int(b) for b in grp))
                            if key not in merged[nm]:
                                merged[nm][key] = (list(key), [int(x) for x in s5])
                if any(merged[nm] for nm in ("A", "B", "C")):
                    out_obj = {{nm: list(merged[nm].values()) for nm in ("A", "B", "C")}}
                    for _, _, odir, _, _ in procs:
                        sp_tmp = odir / "lists_k13_c11_tm1d2f4f_s0.json.sync.tmp"
                        sp_dst = odir / "lists_k13_c11_tm1d2f4f_s0.json.sync"
                        sp_tmp.write_text(json.dumps(out_obj))
                        os.replace(sp_tmp, sp_dst)
            except Exception:
                pass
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

    # Summarize & emit KMX if witness landed!
    summary = dict(elapsed_s=round(time.time() - t0, 1), n_gpus=n_gpus, arch=arch, winner=str(winner))
    if winner is not None:
        gi, odir = winner
        summary["win_meta"] = json.loads((odir / "win_k13.json").read_text())
        # Try immediate zero-pfix KMX emission right here on Kaggle where kickmix is available!
        try:
            if str(WORK) not in sys.path:
                sys.path.insert(0, str(WORK))
            if km_so and str(km_so.parent) not in sys.path:
                sys.path.insert(0, str(km_so.parent))
            import numpy as np
            import k14_deadplant as KD
            from affine_stage_b import _emit_plan
            from h9_drop import planes, ro_masks, expand, values, ev
            KD.worker_init(str(WORK))
            bc = sorted(odir.glob("both_cols_k13_*.json"))[0]
            data = json.loads(bc.read_text())
            changed = np.load(odir / "changed_words_k13.npy")
            with np.load(v91_base, allow_pickle=False) as z:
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
(OUT_DIR / "run_k13_cuda.py").write_text(driver)
print(f"Built {OUT_DIR / 'run_k13_cuda.py'} ({len(driver):,} bytes)")
