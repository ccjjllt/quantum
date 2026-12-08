"""GPU Script: (1) Forward-from-t_min ultra-compact witness compression for hmr_b1387,
(2) Exact Single-Cut Degree-3 / Codex Plucker CX-CCZ scan on top 17 unresolved marginal HMR targets,
(3) Global Z+CZ Reverse Sweep on all 438 long-range HMR bits."""
from __future__ import annotations

import ctypes
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, "/content")
from gpu_f2_sweep import compile_cuda_lib, reconstruct_exact_death_cuts, run_reverse_sweep
from gpu_targeted_ccz_sweep import load_or_compile_qlib, precompute_wire_history


def test_single_cut_plucker(lib, ctx, cur_wires, target_q256_list, target_labels, cut_idx):
    """Test if ANY target lies in the single-cut cubic span of the d<=36 live wires at cut_idx."""
    live = [(qi, sid) for qi, sid in enumerate(cur_wires) if sid > 1]
    uniq_live = []
    seen_s = set()
    for qi, sid in live:
        if sid not in seen_s:
            seen_s.add(sid)
            uniq_live.append((qi, sid))
    d = len(uniq_live)
    if d < 3:
        return []
    triples = []
    for a in range(d):
        for b in range(a + 1, d):
            for c_ in range(b + 1, d):
                triples.append((uniq_live[a][1], uniq_live[b][1], uniq_live[c_][1], a, b, c_))
    K = len(triples)
    lib.qctx_reset_qbasis(ctx)
    s1 = np.array([t[0] for t in triples], dtype=np.int32)
    s2 = np.array([t[1] for t in triples], dtype=np.int32)
    s3 = np.array([t[2] for t in triples], dtype=np.int32)
    added_idx = np.zeros(K, dtype=np.int32)
    ov = ctypes.c_int(0)
    for cs in range(0, K, 2048):
        ce = min(cs + 2048, K)
        lib.qctx_project_and_ingest_triples(
            ctx,
            s1[cs:ce].ctypes.data, s2[cs:ce].ctypes.data, s3[cs:ce].ctypes.data,
            ce - cs, None, added_idx.ctypes.data, ctypes.byref(ov), 1
        )
    qR = lib.qctx_get_qR(ctx)
    Kt = len(target_q256_list)
    tz = np.zeros(Kt, dtype=np.int32)
    vz = np.zeros(Kt, dtype=np.int32)
    lib.qctx_query_qtargets(ctx, target_q256_list.ctypes.data, Kt, tz.ctypes.data, vz.ctypes.data, None)
    hits = []
    for i in range(Kt):
        if tz[i] and vz[i]:
            hits.append((target_labels[i], cut_idx, d, qR, K))
    return hits

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def reconstruct_earliest_cuts_from(init_sids: np.ndarray, events: np.ndarray, start_cut: int, num_ops: int):
    """Find EARLIEST legal cut >= start_cut where each state and co-existing pair appears on live wires."""
    n_q = len(init_sids)
    cur = init_sids.tolist()
    ev_by_cut = defaultdict(list)
    for cut, q, ns in events.tolist():
        ev_by_cut[cut].append((q, ns))
    cuts_sorted = sorted(ev_by_cut.keys())

    idx = 0
    while idx < len(cuts_sorted) and cuts_sorted[idx] <= start_cut:
        for q, ns in ev_by_cut[cuts_sorted[idx]]:
            cur[q] = ns
        idx += 1

    state_first: dict[int, tuple[int, int]] = {}
    pair_first: dict[tuple[int, int], tuple[int, int, int]] = {}

    def record_all(cut_c: int):
        for q in range(n_q):
            s = cur[q]
            if s > 1 and s not in state_first:
                state_first[s] = (cut_c, q)
        for q1 in range(n_q):
            s1 = cur[q1]
            if s1 <= 1:
                continue
            for q2 in range(q1 + 1, n_q):
                s2 = cur[q2]
                if s2 <= 1 or s1 == s2:
                    continue
                pk = (s1, s2) if s1 < s2 else (s2, s1)
                if pk not in pair_first:
                    pair_first[pk] = (cut_c, q1, q2) if s1 < s2 else (cut_c, q2, q1)

    record_all(start_cut)

    while idx < len(cuts_sorted):
        cut = cuts_sorted[idx]
        idx += 1
        changes = ev_by_cut[cut]
        for q, ns in changes:
            cur[q] = ns
        for q, ns in changes:
            if ns > 1:
                if ns not in state_first:
                    state_first[ns] = (cut, q)
                for q2 in range(n_q):
                    if q2 == q:
                        continue
                    s2 = cur[q2]
                    if s2 > 1 and s2 != ns:
                        pk = (ns, s2) if ns < s2 else (s2, ns)
                        if pk not in pair_first:
                            pair_first[pk] = (cut, q, q2) if ns < s2 else (cut, q2, q)

    return state_first, pair_first


def compress_forward_witness(f2lib, state_vecs, init_sids, events, num_ops, target_vec, t_min, name="hmr_b1387"):
    """Forward-sweep Z+CZ from t_min ascending, stopping the instant target enters span, then back-substitute!"""
    log(f"=== PART 1: Forward-from-{t_min} compact witness compression for {name} ===")
    t0 = time.time()
    state_first, pair_first = reconstruct_earliest_cuts_from(init_sids, events, t_min, num_ops)
    z_cols = [(fcut, sid, -1, q, -1) for sid, (fcut, q) in state_first.items()]
    cz_cols = [(fcut, s1, s2, q1, q2) for (s1, s2), (fcut, q1, q2) in pair_first.items()]
    # Sort ASCENDING by cut, then NEG < Z < CZ!
    cols_asc = [(t_min, 1, -1, -1, -1)] + sorted(z_cols + cz_cols, key=lambda x: (x[0], 0 if x[2] < 0 else 1, x[3], x[4]))
    log(f"  {len(cols_asc):,} forward cols from t_min={t_min}")

    ctx = f2lib.solver_init(state_vecs.ctypes.data, state_vecs.shape[0], 25000, 1024)
    pivot_origins = []
    added_buf = np.zeros(1024, dtype=np.int32)
    ov_cnt = ctypes.c_int(0)
    t_sub = np.ascontiguousarray(target_vec[None, :])
    tz = np.zeros(1, dtype=np.int32)
    vz = np.zeros(1, dtype=np.int32)

    hit_cut = -1
    hit_R = -1
    col_ptr = 0
    while col_ptr < len(cols_asc):
        # Ingest one small chunk (up to 512 cols)
        end = min(len(cols_asc), col_ptr + 512)
        chunk = cols_asc[col_ptr:end]
        s1 = np.array([c[1] for c in chunk], dtype=np.int32)
        s2 = np.array([c[2] for c in chunk], dtype=np.int32)
        n_add = f2lib.solver_ingest_batch(ctx, s1.ctypes.data, s2.ctypes.data, len(chunk), added_buf.ctypes.data, ctypes.byref(ov_cnt))
        for j in range(n_add):
            pivot_origins.append(chunk[int(added_buf[j])])
        col_ptr = end
        f2lib.solver_query_targets(ctx, t_sub.ctypes.data, 1, tz.ctypes.data, vz.ctypes.data, None, None)
        if tz[0] and vz[0]:
            hit_cut = chunk[-1][0]
            hit_R = f2lib.solver_get_R(ctx)
            log(f"  >>> {name} ENTERED FORWARD SPAN at cut <= {hit_cut}, R={hit_R:,} (elapsed={time.time()-t0:.1f}s)!")
            break

    if hit_R < 0:
        log(f"  ERROR: {name} did not enter forward span!")
        f2lib.solver_free(ctx)
        return None

    # Exact witness recovery via back-substitution on the hit_R pivots
    n_panels = (hit_R + 7) // 8
    h_tmasks = np.zeros((n_panels, 1), dtype=np.uint8)
    f2lib.solver_query_targets(ctx, t_sub.ctypes.data, 1, tz.ctypes.data, vz.ctypes.data, None, h_tmasks.ctypes.data)
    u = np.zeros(hit_R, dtype=np.uint8)
    for p in range(n_panels):
        r0 = p * 8
        for b in range(min(8, hit_R - r0)):
            u[r0 + b] = (h_tmasks[p, 0] >> b) & 1

    # Compute M_bytes for 0..hit_R-1
    M_bytes = np.zeros((hit_R, n_panels), dtype=np.uint8)
    q_chunk = 512
    for rs in range(0, hit_R, q_chunk):
        re = min(rs + q_chunk, hit_R)
        K = re - rs
        tmp_tz = np.zeros(K, dtype=np.int32)
        tmp_vz = np.zeros(K, dtype=np.int32)
        tmp_masks = np.zeros((n_panels, K), dtype=np.uint8)
        orig_batch = np.empty((K, state_vecs.shape[1]), dtype=np.uint64)
        for j in range(K):
            a, b = pivot_origins[rs + j][1], pivot_origins[rs + j][2]
            orig_batch[j] = (state_vecs[a] & state_vecs[b]) if b >= 0 else state_vecs[a]
        f2lib.solver_query_targets(
            ctx, orig_batch.ctypes.data, K,
            tmp_tz.ctypes.data, tmp_vz.ctypes.data, None, tmp_masks.ctypes.data
        )
        M_bytes[rs:re, :] = tmp_masks.T

    f2lib.solver_free(ctx)

    # Back-substitute
    w_bits = np.zeros(hit_R, dtype=np.uint8)
    u_work = u.copy()
    for r in range(hit_R - 1, -1, -1):
        if u_work[r]:
            w_bits[r] = 1
            row = M_bytes[r]
            for p in range((r // 8) + 1):
                byte = int(row[p])
                if byte:
                    r0 = p * 8
                    for b in range(min(8, r + 1 - r0)):
                        if (byte >> b) & 1:
                            u_work[r0 + b] ^= 1

    sel_idxs = np.flatnonzero(w_bits).tolist()
    edits = []
    acc = np.zeros(state_vecs.shape[1], dtype=np.uint64)
    for r in sel_idxs:
        cut, s1, s2, q1, q2 = pivot_origins[r]
        if s1 == 1 and s2 < 0:
            edits.append([int(cut), []])
            acc ^= state_vecs[1]
        elif s2 < 0:
            edits.append([int(cut), [int(q1)]])
            acc ^= state_vecs[s1]
        else:
            edits.append([int(cut), [int(q1), int(q2)]])
            acc ^= (state_vecs[s1] & state_vecs[s2])

    exact_ok = bool(np.array_equal(acc, target_vec))
    edits.sort(key=lambda e: (e[0], len(e[1]), e[1]))
    ts = [e[0] for e in edits]
    log(f"  Forward witness for {name}: n_edits={len(edits)}, t_range=[{min(ts)}, {max(ts)}], exact_81920_ok={exact_ok}!")
    assert exact_ok, f"Witness mismatch for {name}!"

    # Second compression pass: Z first, then CZ, inside [t_min .. max(ts)]!
    cols_zfirst = [c for c in cols_asc if c[0] <= max(ts)]
    cols_zfirst.sort(key=lambda x: (0 if x[2] < 0 else 1, x[0], x[3], x[4]))
    ctx2 = f2lib.solver_init(state_vecs.ctypes.data, state_vecs.shape[0], min(25000, len(cols_zfirst) + 16), 1024)
    piv2 = []
    cp2 = 0
    hit_R2 = -1
    while cp2 < len(cols_zfirst):
        end = min(len(cols_zfirst), cp2 + 512)
        chunk = cols_zfirst[cp2:end]
        s1 = np.array([c[1] for c in chunk], dtype=np.int32)
        s2 = np.array([c[2] for c in chunk], dtype=np.int32)
        n_add = f2lib.solver_ingest_batch(ctx2, s1.ctypes.data, s2.ctypes.data, len(chunk), added_buf.ctypes.data, ctypes.byref(ov_cnt))
        for j in range(n_add):
            piv2.append(chunk[int(added_buf[j])])
        cp2 = end
        f2lib.solver_query_targets(ctx2, t_sub.ctypes.data, 1, tz.ctypes.data, vz.ctypes.data, None, None)
        if tz[0] and vz[0]:
            hit_R2 = f2lib.solver_get_R(ctx2)
            break
    if hit_R2 > 0:
        np2 = (hit_R2 + 7) // 8
        hm2 = np.zeros((np2, 1), dtype=np.uint8)
        f2lib.solver_query_targets(ctx2, t_sub.ctypes.data, 1, tz.ctypes.data, vz.ctypes.data, None, hm2.ctypes.data)
        u2 = np.zeros(hit_R2, dtype=np.uint8)
        for p in range(np2):
            r0 = p * 8
            for b in range(min(8, hit_R2 - r0)):
                u2[r0 + b] = (hm2[p, 0] >> b) & 1
        M2 = np.zeros((hit_R2, np2), dtype=np.uint8)
        for rs in range(0, hit_R2, q_chunk):
            re = min(rs + q_chunk, hit_R2)
            K = re - rs
            t_tz = np.zeros(K, dtype=np.int32)
            t_vz = np.zeros(K, dtype=np.int32)
            tm2 = np.zeros((np2, K), dtype=np.uint8)
            ob = np.empty((K, state_vecs.shape[1]), dtype=np.uint64)
            for j in range(K):
                a, b = piv2[rs + j][1], piv2[rs + j][2]
                ob[j] = (state_vecs[a] & state_vecs[b]) if b >= 0 else state_vecs[a]
            f2lib.solver_query_targets(ctx2, ob.ctypes.data, K, t_tz.ctypes.data, t_vz.ctypes.data, None, tm2.ctypes.data)
            M2[rs:re, :] = tm2.T
        f2lib.solver_free(ctx2)
        w2 = np.zeros(hit_R2, dtype=np.uint8)
        uw2 = u2.copy()
        for r in range(hit_R2 - 1, -1, -1):
            if uw2[r]:
                w2[r] = 1
                row = M2[r]
                for p in range((r // 8) + 1):
                    byte = int(row[p])
                    if byte:
                        r0 = p * 8
                        for b in range(min(8, r + 1 - r0)):
                            if (byte >> b) & 1:
                                uw2[r0 + b] ^= 1
        edits2 = []
        acc2 = np.zeros(state_vecs.shape[1], dtype=np.uint64)
        for r in np.flatnonzero(w2).tolist():
            cut, s1, s2, q1, q2 = piv2[r]
            if s1 == 1 and s2 < 0:
                edits2.append([int(cut), []]); acc2 ^= state_vecs[1]
            elif s2 < 0:
                edits2.append([int(cut), [int(q1)]]); acc2 ^= state_vecs[s1]
            else:
                edits2.append([int(cut), [int(q1), int(q2)]]); acc2 ^= (state_vecs[s1] & state_vecs[s2])
        assert np.array_equal(acc2, target_vec)
        edits2.sort(key=lambda e: (e[0], len(e[1]), e[1]))
        log(f"  Z-first compressed witness for {name}: n_edits={len(edits2)} (vs {len(edits)}), t_range=[{edits2[0][0]}, {edits2[-1][0]}]!")
        if len(edits2) < len(edits):
            edits = edits2
    else:
        f2lib.solver_free(ctx2)

    return {"name": name, "t_min": t_min, "n_edits": len(edits), "edits": edits}


def run_single_cut_plucker_scan(qlib, state_vecs, init_sids, events, num_ops, t189_vecs, t189_names, t189_meta, all_cols_sorted):
    log("\n=== PART 2: Exact Single-Cut Degree-3 / Codex Plucker Scan on Top 18 Unresolved Targets ===")
    ev_by_cut, cuts_sorted = precompute_wire_history(init_sids, events)

    # Precompute wire snapshots at every cut in cuts_sorted (compact list of 36-int tuples!)
    # Select ~180 key cuts across [21325..35471] + local cuts around each target
    target_bits = [1388, 1384, 1380, 1403, 1613, 1315, 1354, 1262, 1408, 1615, 596, 1609, 1612, 1604, 1610, 1606, 1180, 520]
    tmap = {}
    for idx, (nm, m) in enumerate(zip(t189_names, t189_meta)):
        if m["bit"] in target_bits:
            tmap[m["bit"]] = (idx, nm, m)

    targets = sorted(tmap.values(), key=lambda x: -x[2]["t_safe"])  # descending t_safe!
    log(f"  Selected {len(targets)} high-leverage targets: {[x[1] for x in targets]}")

    # Helper to get wire state at any cut
    def get_wires_at(target_cuts):
        target_cuts_s = sorted(set(target_cuts))
        out = {}
        cur = init_sids.tolist()
        ci = 0
        ei = 0
        while ci < len(target_cuts_s):
            tc = target_cuts_s[ci]
            while ei < len(cuts_sorted) and cuts_sorted[ei] <= tc:
                for q, ns in ev_by_cut[cuts_sorted[ei]]:
                    cur[q] = ns
                ei += 1
            out[tc] = list(cur)
            ci += 1
        return out

    ctx = qlib.qctx_init(state_vecs.ctypes.data, state_vecs.shape[0], 30000, 8000, 2048)
    all_cols_q = [(num_ops, 1, -1, -1, -1)] + all_cols_sorted
    col_ptr = 0
    plucker_hits = []

    for tidx, nm, m in targets:
        t_safe = m["t_safe"]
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

        t_vec = np.ascontiguousarray(t189_vecs[tidx:tidx + 1])
        t_q256 = np.zeros((1, 256), dtype=np.uint64)
        t_syn4 = np.zeros((1, 4), dtype=np.uint64)
        qlib.qctx_project_targets(ctx, t_vec.ctypes.data, 1, t_q256.ctypes.data, t_syn4.ctypes.data)
        if tuple(t_syn4[0].tolist()) == (0, 0, 0, 0):
            log(f"  {nm}: already in Z+CZ!")
            continue

        # Choose candidate cuts: dense in [t_safe .. min(num_ops, t_safe + 400)] (every 15 events)
        # + [first_toff .. last_toff + 50] + 15 tail cuts
        cand_cuts = [t_safe, m["first_toff"], m["last_toff"], min(num_ops, m["last_toff"] + 1)]
        local_ev = [c for c in cuts_sorted if t_safe <= c <= min(num_ops, max(t_safe + 400, m["last_toff"] + 100))]
        if local_ev:
            step = max(1, len(local_ev) // 25)
            cand_cuts.extend(local_ev[::step])
        tail_ev = [c for c in cuts_sorted if c > max(t_safe + 400, m["last_toff"] + 100)]
        if tail_ev:
            step = max(1, len(tail_ev) // 15)
            cand_cuts.extend(tail_ev[::step])
        cand_cuts.append(num_ops)
        cand_cuts = sorted(set(c for c in cand_cuts if c >= t_safe))

        wires_map = get_wires_at(cand_cuts)
        t0_s = time.time()
        hits_for_t = []
        for c in cand_cuts:
            hs = test_single_cut_plucker(qlib, ctx, wires_map[c], t_q256, [nm], c)
            if hs:
                hits_for_t.extend(hs)
                log(f"  >>> SINGLE-CUT CUBIC SPAN HIT! {nm} (save0={m['true_save_0']:.3f}T) @ cut={c}: d={hs[0][2]}, qR={hs[0][3]}/{hs[0][4]} (h={hs[0][4]-hs[0][3]})!")
                # Stop after finding 3 cuts for this target to keep runtime super fast!
                if len(hits_for_t) >= 3:
                    break
        log(f"  Checked {nm:10s} (save0={m['true_save_0']:+.3f}T, t_safe={t_safe:5d}, R={R_now:5d}): {len(cand_cuts):2d} cuts -> {len(hits_for_t)} cubic-span hits ({time.time()-t0_s:.1f}s)")
        for h in hits_for_t:
            plucker_hits.append({
                "name": h[0], "bit": m["bit"], "save0": m["true_save_0"],
                "t_safe": t_safe, "cut": h[1], "d": h[2], "qR": h[3], "n_triples": h[4], "h_null": h[4] - h[3]
            })

    qlib.qctx_free(ctx)
    return plucker_hits


def main():
    npz = np.load("/content/invsqrt_trace_65536.npz")
    report = json.loads(Path("/content/diag_report.json").read_text())
    t189_npz = np.load("/content/all_189_hmr_targets.npz")
    t189_meta = json.loads(Path("/content/all_189_hmr_meta.json").read_text())

    state_vecs = np.ascontiguousarray(npz["state_vecs"], dtype=np.uint64)
    init_sids = npz["init_sids"]
    events = npz["events"]
    num_ops = int(report["num_ops"])
    t189_vecs = np.ascontiguousarray(t189_npz["target_vecs"], dtype=np.uint64)
    t189_names = t189_meta["names"]
    t189_m = t189_meta["meta"]

    f2lib = compile_cuda_lib()

    # PART 1: Compress hmr_b1387 witness!
    idx_1387 = t189_names.index("hmr_b1387")
    w1387 = compress_forward_witness(f2lib, state_vecs, init_sids, events, num_ops, t189_vecs[idx_1387], 24024, "hmr_b1387")
    Path("/content/b1387_compact_witness.json").write_text(json.dumps(w1387, indent=2))

    # Build global death cuts once for Parts 2 & 3
    state_last, pair_last = reconstruct_exact_death_cuts(init_sids, events, num_ops)
    z_cols = [(dcut, sid, -1, q, -1) for sid, (dcut, q) in state_last.items()]
    cz_cols = [(dcut, s1, s2, q1, q2) for (s1, s2), (dcut, q1, q2) in pair_last.items()]
    all_cols_sorted = sorted(z_cols + cz_cols, key=lambda x: (-x[0], 0 if x[2] < 0 else 1))

    # PART 2: Exact Single-Cut Degree-3 / Plucker Scan
    qlib = load_or_compile_qlib()
    plucker_hits = run_single_cut_plucker_scan(qlib, state_vecs, init_sids, events, num_ops, t189_vecs, t189_names, t189_m, all_cols_sorted)
    Path("/content/plucker_results.json").write_text(json.dumps(plucker_hits, indent=2))

    # PART 3: All 438 Long-Range HMRs vs Global Z+CZ
    log("\n=== PART 3: Global Z+CZ Reverse Sweep on ALL 438 Long-Range HMR bits ===")
    lr_npz = np.load("/content/longrange_hmr_targets.npz")
    lr_meta = json.loads(Path("/content/longrange_hmr_meta.json").read_text())
    lr_vecs = np.ascontiguousarray(lr_npz["target_vecs"], dtype=np.uint64)
    lr_names = lr_meta["names"]
    lr_sweep_meta = [
        {"kind": "hmr_repair", "bit": m["bit"], "hmr_idx": m["hmr_idx"], "exp_toff": 0.0, "excl_toff": 0.0}
        for m in lr_meta["meta"]
    ]
    res_lr = run_reverse_sweep(f2lib, state_vecs, lr_vecs, lr_names, lr_sweep_meta, all_cols_sorted, "LONGRANGE_438_Z_PLUS_CZ", max_R=30000, batch_K=2048)
    Path("/content/longrange_zcz_hits.json").write_text(json.dumps({
        "n_hits": len(res_lr["hits"]),
        "hits": res_lr["hits"],
        "R_final": res_lr["R_final"],
        "total_overfit": res_lr["total_overfit"],
    }, indent=2))
    log(f"ALL 3 PARTS DONE! b1387 edits={w1387['n_edits'] if w1387 else -1}, plucker_hits={len(plucker_hits)}, lr_zcz_hits={len(res_lr['hits'])}")


if __name__ == "__main__":
    main()
