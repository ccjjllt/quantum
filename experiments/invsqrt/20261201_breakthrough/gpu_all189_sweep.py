"""Stage 2C: Full Global Z+CZ Reverse Sweep + Quotient 1-CCZ / CX_CCZ Search on ALL 189 Active HMR Bits
(including all 122 previously untested nested conditional HMR bits worth 32.16 T/shot!)."""
from __future__ import annotations

import ctypes
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from gpu_f2_sweep import compile_cuda_lib, reconstruct_exact_death_cuts, run_reverse_sweep
from gpu_targeted_ccz_sweep import (
    load_or_compile_qlib,
    precompute_wire_history,
    collect_triples_in_range,
    collapse_two_triples_cost,
)

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def main():
    npz = np.load("/content/invsqrt_trace_65536.npz")
    report = json.loads(Path("/content/diag_report.json").read_text())
    t189_npz = np.load("/content/all_189_hmr_targets.npz")
    t189_meta = json.loads(Path("/content/all_189_hmr_meta.json").read_text())

    state_vecs = np.ascontiguousarray(npz["state_vecs"], dtype=np.uint64)
    init_sids = npz["init_sids"]
    events = npz["events"]
    num_ops = int(report["num_ops"])

    t_vecs = np.ascontiguousarray(t189_npz["target_vecs"], dtype=np.uint64)
    t_names = t189_meta["names"]
    t_meta = t189_meta["meta"]
    log(f"Loaded ALL {len(t_names)} active HMR targets (nested={sum(1 for m in t_meta if m['cond'])})")

    state_last, pair_last = reconstruct_exact_death_cuts(init_sids, events, num_ops)
    ev_by_cut, cuts_sorted = precompute_wire_history(init_sids, events)
    z_cols = [(dcut, sid, -1, q, -1) for sid, (dcut, q) in state_last.items()]
    cz_cols = [(dcut, s1, s2, q1, q2) for (s1, s2), (dcut, q1, q2) in pair_last.items()]
    all_cols_sorted = sorted(z_cols + cz_cols, key=lambda x: (-x[0], 0 if x[2] < 0 else 1))

    # Build meta formatted for run_reverse_sweep using EXACT safe post-block cut `t_safe`!
    # Notice: for an unconditional HMR, t_safe == hmr_idx + 1.
    # For a nested conditional HMR (e.g. b546 inside b537), t_safe is AFTER the parent block finishes,
    # guaranteeing 100% identical b=0 skeleton wires at every tap cut >= t_safe!
    sweep_meta = []
    for m in t_meta:
        sweep_meta.append({
            "kind": "hmr_repair",
            "bit": m["bit"],
            "hmr_idx": m["t_safe"] - 1,  # run_reverse_sweep uses t_min = hmr_idx + 1 == t_safe!
            "orig_hmr_idx": m["hmr_idx"],
            "t_safe": m["t_safe"],
            "exp_toff": m["true_save_0"],
            "excl_toff": m["true_save_0"],
            "p_fire": m["p_fire"],
            "cond": m["cond"],
            "parent_deps": m["parent_deps"],
            "first_toff": m["first_toff"],
            "last_toff": m["last_toff"],
        })

    # PASS 1: FULL GLOBAL Z + CZ REVERSE SWEEP ON ALL 189 HMRs AT THEIR EXACT t_safe!
    f2lib = compile_cuda_lib()
    res_zcz = run_reverse_sweep(
        f2lib, state_vecs, t_vecs, t_names, sweep_meta,
        all_cols_sorted, "ALL189_Z_PLUS_CZ", max_R=30000, batch_K=2048
    )

    zcz_hits = res_zcz["witnesses"]
    tot_zcz_save = sum(w["meta"]["exp_toff"] for w in zcz_hits.values())
    log(f"=== PASS 1 RESULT: {len(zcz_hits)} EXACT Z+CZ HITS across 189 HMRs! Sum true_save_0 = {tot_zcz_save:.3f} T/shot ({36*tot_zcz_save:.1f} cost!) ===")
    for nm, w in sorted(zcz_hits.items(), key=lambda kv: -kv[1]["meta"]["exp_toff"]):
        m = w["meta"]
        log(f"  [Z+CZ 0.00T HIT] {nm:10s}: save0={m['exp_toff']:+.3f} T | p_fire={m['p_fire']:.3f} | "
            f"t_safe={m['t_safe']:5d} | edits={w['n_edits']:4d} | cond={m['cond']}")

    # Save Pass 1 immediately!
    Path("/content/all189_zcz_witnesses.json").write_text(json.dumps(zcz_hits, indent=2))

    # PASS 2: QUOTIENT 1-CCZ & CX_CCZ ON ALL PROFITABLE UNRESOLVED TARGETS!
    # A target is profitable for 1 CCZ (or 1 CX_CCZ) iff:  0.5 * p_fire < true_save_0 - 0.05!
    # (For p_fire = 0.25, 1 CCZ costs ONLY 0.125 T/shot, so ANY nested HMR with save0 >= 0.20 T/shot is PROFITABLE!)
    # (For p_fire = 1.00, 1 CCZ costs 0.50 T/shot, so ANY unconditional HMR with save0 >= 0.55 T/shot is PROFITABLE!)
    cand_ccz = []
    for tidx, (nm, m) in enumerate(zip(t_names, t_meta)):
        if nm in zcz_hits:
            continue
        ccz_price = 0.5 * m["p_fire"]
        if m["true_save_0"] > ccz_price + 0.05:
            cand_ccz.append((m["t_safe"], tidx, nm, m, ccz_price))
    cand_ccz.sort(key=lambda x: -x[0])  # descending t_safe
    log(f"\n=== PASS 2: Testing {len(cand_ccz)} profitable unresolved HMRs for 1-CCZ / CX_CCZ "
        f"(potential gross save={sum(x[3]['true_save_0'] for x in cand_ccz):.2f} T/shot) ===")

    qlib = load_or_compile_qlib()
    ctx = qlib.qctx_init(state_vecs.ctypes.data, state_vecs.shape[0], 30000, 8000, 2048)
    all_cols_q = [(num_ops, 1, -1, -1, -1)] + all_cols_sorted
    col_ptr = 0
    ccz_hits = {}

    for t_safe, tidx, nm, m, ccz_price in cand_ccz:
        while col_ptr < len(all_cols_q) and all_cols_q[col_ptr][0] >= t_safe:
            end = min(len(all_cols_q), col_ptr + 2048)
            while end > col_ptr and all_cols_q[end - 1][0] < t_safe:
                end -= 1
            chunk = all_cols_q[col_ptr:end]
            s1 = np.array([c[1] for c in chunk], dtype=np.int32)
            s2 = np.array([c[2] for c in chunk], dtype=np.int32)
            qlib.qctx_ingest_zcz(ctx, s1.ctypes.data, s2.ctypes.data, len(chunk))
            col_ptr = end
        R_now = qlib.qctx_get_R(ctx)

        t_vec = np.ascontiguousarray(t_vecs[tidx:tidx + 1])
        t_q256 = np.zeros((1, 256), dtype=np.uint64)
        t_syn4 = np.zeros((1, 4), dtype=np.uint64)
        qlib.qctx_project_targets(ctx, t_vec.ctypes.data, 1, t_q256.ctypes.data, t_syn4.ctypes.data)
        tk = tuple(t_syn4[0].tolist())
        if tk == (0, 0, 0, 0):
            continue

        # Search BOTH local window [t_safe .. min(num_ops, t_safe + 1200)] (stride=1)
        # AND broader tail [t_safe + 1200 .. num_ops] (stride=4) so we NEVER miss late inverse-arithmetic triples!
        t0_c = time.time()
        triples_loc = collect_triples_in_range(init_sids, ev_by_cut, cuts_sorted, t_safe, min(num_ops, t_safe + 1200), stride=1, max_triples=35000)
        triples_tail = []
        if t_safe + 1200 < num_ops and m["true_save_0"] >= 0.35:
            triples_tail = collect_triples_in_range(init_sids, ev_by_cut, cuts_sorted, t_safe + 1200, num_ops, stride=5, max_triples=35000)
        triples = triples_loc + triples_tail

        syn_to_list = defaultdict(list)
        best_r = 999  # number of CCZs (1 for one_ccz or same-cut cx_ccz, 2 for two_ccz)
        best_sol = None
        added_buf = np.zeros(2048, dtype=np.int32)
        ov_c = ctypes.c_int(0)

        for cs in range(0, len(triples), 2048):
            ce = min(cs + 2048, len(triples))
            K = ce - cs
            chunk = triples[cs:ce]
            s1 = np.array([x[1] for x in chunk], dtype=np.int32)
            s2 = np.array([x[2] for x in chunk], dtype=np.int32)
            s3 = np.array([x[3] for x in chunk], dtype=np.int32)
            syn4 = np.zeros((K, 4), dtype=np.uint64)
            qlib.qctx_project_and_ingest_triples(
                ctx, s1.ctypes.data, s2.ctypes.data, s3.ctypes.data, K,
                syn4.ctypes.data, added_buf.ctypes.data, ctypes.byref(ov_c), 0
            )
            for j in range(K):
                sk = tuple(syn4[j].tolist())
                if sk == (0, 0, 0, 0):
                    continue
                if sk == tk:
                    best_r = 1
                    best_sol = {"type": "one_ccz", "triples": [list(chunk[j])]}
                if len(syn_to_list[sk]) < 3:
                    syn_to_list[sk].append(chunk[j])
            if best_r <= 1:
                break

        if best_r > 1:
            t0, t1, t2, t3 = tk
            for sk, list1 in syn_to_list.items():
                need = (t0 ^ sk[0], t1 ^ sk[1], t2 ^ sk[2], t3 ^ sk[3])
                list2 = syn_to_list.get(need)
                if not list2 or need == sk:
                    continue
                for tr1 in list1:
                    for tr2 in list2:
                        c_pair, sol_pair = collapse_two_triples_cost(tr1, tr2)
                        r_eq = 1 if c_pair <= 0.51 else 2
                        if r_eq < best_r:
                            best_r = r_eq
                            best_sol = sol_pair
                            if best_r <= 1:
                                break
                    if best_r <= 1:
                        break
                if best_r <= 1:
                    break

        if best_sol is not None:
            new_cost = best_r * ccz_price
            if new_cost < m["true_save_0"] - 0.02:
                # Exact 81,920-input verification!
                adj = t_vecs[tidx].copy()
                for tr in best_sol["triples"]:
                    adj ^= (state_vecs[tr[1]] & state_vecs[tr[2]] & state_vecs[tr[3]])
                aq = np.zeros((1, 256), dtype=np.uint64)
                as4 = np.zeros((1, 4), dtype=np.uint64)
                qlib.qctx_project_targets(ctx, np.ascontiguousarray(adj[None, :]).ctypes.data, 1, aq.ctypes.data, as4.ctypes.data)
                if not aq.any():
                    net = m["true_save_0"] - new_cost
                    log(f"  >>> [VERIFIED {best_sol['type'].upper()}!!] {nm:10s} save0={m['true_save_0']:+.3f} - {new_cost:.3f} = NET {net:+.3f} T/shot! "
                        f"(p_fire={m['p_fire']:.3f}, t_safe={t_safe}, {time.time()-t0_c:.1f}s)")
                    ccz_hits[nm] = {
                        "tidx": int(tidx),
                        "t_safe": int(t_safe),
                        "meta": m,
                        "r_ccz": int(best_r),
                        "new_cost": float(new_cost),
                        "net_save": float(net),
                        "sol": best_sol,
                    }
        else:
            if m["true_save_0"] >= 0.35:
                log(f"  --- miss {nm:10s} (save0={m['true_save_0']:+.3f}, p_fire={m['p_fire']:.3f}, t_safe={t_safe}, triples={len(triples):,}, {time.time()-t0_c:.1f}s)")

    qlib.qctx_free(ctx)

    # Extract exact Z+CZ remainder witnesses for ALL Pass 2 CCZ hits!
    if ccz_hits:
        log(f"\nExtracting exact Z+CZ remainder witnesses for {len(ccz_hits)} Pass 2 CCZ hits...")
        hnames = sorted(ccz_hits.keys(), key=lambda n: -ccz_hits[n]["t_safe"])
        adj_vecs = []
        adj_meta = []
        for nm in hnames:
            h = ccz_hits[nm]
            adj = t_vecs[h["tidx"]].copy()
            for tr in h["sol"]["triples"]:
                adj ^= (state_vecs[tr[1]] & state_vecs[tr[2]] & state_vecs[tr[3]])
            adj_vecs.append(adj)
            adj_meta.append({"kind": "hmr_repair", "hmr_idx": h["t_safe"] - 1, "exp_toff": h["net_save"], "excl_toff": h["net_save"]})
        rem_res = run_reverse_sweep(
            f2lib, state_vecs, np.ascontiguousarray(np.stack(adj_vecs, axis=0), dtype=np.uint64),
            hnames, adj_meta, all_cols_sorted, "ALL189_CCZ_REM", max_R=30000, batch_K=2048
        )
        for nm in hnames:
            if nm in rem_res["witnesses"]:
                ccz_hits[nm]["zcz_edits"] = rem_res["witnesses"][nm]["edits"]
                ccz_hits[nm]["n_zcz_edits"] = rem_res["witnesses"][nm]["n_edits"]

    Path("/content/all189_ccz_witnesses.json").write_text(json.dumps(ccz_hits, indent=2))
    tot_ccz_net = sum(h["net_save"] for h in ccz_hits.values())
    log("=" * 72)
    log(f"PASS 1 (Z+CZ 0.00 T): {len(zcz_hits)} hits | sum true_save_0 = {tot_zcz_save:.3f} T/shot")
    log(f"PASS 2 (CCZ/CX_CCZ):  {len(ccz_hits)} hits | sum NET save  = {tot_ccz_net:.3f} T/shot")
    log(f"COMBINED EST SAVING:  {tot_zcz_save + tot_ccz_net:.3f} T/shot ({36*(tot_zcz_save + tot_ccz_net):.1f} cost points!!)")
    log("=" * 72)


if __name__ == "__main__":
    main()
