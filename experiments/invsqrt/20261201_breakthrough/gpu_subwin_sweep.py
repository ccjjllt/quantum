"""70-second GPU Reverse-Sweep Z+CZ on ALL 163 Pure Phase-Only Conditional Sub-Windows (64.50 T/shot!)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/content")
from gpu_f2_sweep import compile_cuda_lib, reconstruct_exact_death_cuts, run_reverse_sweep

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def main():
    npz = np.load("/content/invsqrt_trace_65536.npz")
    report = json.loads(Path("/content/diag_report.json").read_text())
    sw_npz = np.load("/content/subwin_targets_81920.npz")
    sw_meta = json.loads(Path("/content/subwin_meta.json").read_text())

    state_vecs = np.ascontiguousarray(npz["state_vecs"], dtype=np.uint64)
    init_sids = npz["init_sids"]
    events = npz["events"]
    num_ops = int(report["num_ops"])

    t_vecs = np.ascontiguousarray(sw_npz["target_vecs"], dtype=np.uint64)
    t_names = sw_meta["names"]
    t_meta = sw_meta["meta"]

    # Filter to non-zero, transcript-independent pure phase-only sub-windows!
    keep = [i for i, m in enumerate(t_meta) if m["nonzero_words"] > 0 and m["indep_ok"]]
    t_vecs = np.ascontiguousarray(t_vecs[keep])
    t_names = [t_names[i] for i in keep]
    t_meta = [t_meta[i] for i in keep]
    log(f"Testing {len(t_names)} nonzero transcript-independent pure phase-only sub-windows "
        f"(sum expT={sum(m['exp_toff'] for m in t_meta):.2f} T/shot)!")

    state_last, pair_last = reconstruct_exact_death_cuts(init_sids, events, num_ops)
    z_cols = [(dcut, sid, -1, q, -1) for sid, (dcut, q) in state_last.items()]
    cz_cols = [(dcut, s1, s2, q1, q2) for (s1, s2), (dcut, q1, q2) in pair_last.items()]
    all_cols_sorted = sorted(z_cols + cz_cols, key=lambda x: (-x[0], 0 if x[2] < 0 else 1))

    sweep_meta = []
    for m in t_meta:
        sweep_meta.append({
            "kind": "hmr_repair",
            "bit": m["bit"],
            "hmr_idx": m["t_min"] - 1,  # queries at t_min = start!
            "exp_toff": m["exp_toff"],
            "excl_toff": m["exp_toff"],
            "start": m["start"],
            "stop": m["stop"],
            "b0_val": m["b0_val"],
        })

    f2lib = compile_cuda_lib()
    res = run_reverse_sweep(f2lib, state_vecs, t_vecs, t_names, sweep_meta, all_cols_sorted, "SUBWIN_163_Z_PLUS_CZ", max_R=30000, batch_K=2048)
    hits = res["witnesses"]
    log(f"=== SUBWIN Z+CZ RESULT: {len(hits)} HITS (sum expT={sum(w['meta']['exp_toff'] for w in hits.values()):.3f} T/shot) ===")
    for nm, w in sorted(hits.items(), key=lambda kv: -kv[1]["meta"]["exp_toff"]):
        m = w["meta"]
        log(f"  [HIT] {nm:10s}: [{m['start']:5d}..{m['stop']:5d}) expT={m['exp_toff']:.3f} | edits={w['n_edits']}")
    Path("/content/subwin_zcz_hits.json").write_text(json.dumps(hits, indent=2))


if __name__ == "__main__":
    main()
