"""Targeted GPU Reverse-Sweep Quotient-Space CCZ (1-CCZ, 2-CCZ, CX-conjugated 1-CCZ) + Exact Witness Extractor.

Sweeps Z+CZ basis once from cut 35471 down to 6607. At EVERY heavy unresolved target's exact legal t_min = hmr_idx + 1,
scans ALL co-existing triples in its local use window [first_use-50 .. last_use+200] (plus broader suffix for b1408/b1180!),
finds 1-CCZ (0.50 T), 2-CCZ (1.00 T), and same-cut CX-conjugated 1-CCZ (0.50 T!), verifies on all 81,920 inputs,
and recovers exact Z+CZ+CCZ witnesses!
"""
from __future__ import annotations

import ctypes
import json
import subprocess
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


# Reuse compiled /tmp/libqccz.so and /tmp/libf2sweep.so (compile if missing)
from gpu_f2_sweep import compile_cuda_lib, reconstruct_exact_death_cuts  # noqa: E402


def load_or_compile_qlib() -> ctypes.CDLL:
    so = Path("/tmp/libqccz.so")
    assert so.exists(), "/tmp/libqccz.so missing — run gpu_ccz_quotient first!"
    lib = ctypes.CDLL(str(so))
    lib.qctx_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.qctx_init.restype = ctypes.c_void_p
    lib.qctx_free.argtypes = [ctypes.c_void_p]
    lib.qctx_reset_qbasis.argtypes = [ctypes.c_void_p]
    lib.qctx_get_R.argtypes = [ctypes.c_void_p]
    lib.qctx_get_R.restype = ctypes.c_int
    lib.qctx_get_qR.argtypes = [ctypes.c_void_p]
    lib.qctx_get_qR.restype = ctypes.c_int
    lib.qctx_ingest_zcz.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.qctx_ingest_zcz.restype = ctypes.c_int
    lib.qctx_project_targets.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p]
    lib.qctx_project_and_ingest_triples.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int
    ]
    lib.qctx_project_and_ingest_triples.restype = ctypes.c_int
    lib.qctx_query_qtargets.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    return lib


def precompute_wire_history(init_sids: np.ndarray, events: np.ndarray):
    """Build fast cut-indexed event list and state snapshots every 500 ops."""
    ev_by_cut = defaultdict(list)
    for cut, q, ns in events.tolist():
        ev_by_cut[cut].append((q, ns))
    cuts_sorted = sorted(ev_by_cut.keys())
    cur = init_sids.tolist()
    snaps = {0: list(cur)}
    for cut in cuts_sorted:
        for q, ns in ev_by_cut[cut]:
            cur[q] = ns
        if cut % 500 == 0:
            snaps[cut] = list(cur)
    return ev_by_cut, cuts_sorted


def collect_triples_in_range(init_sids, ev_by_cut, cuts_sorted, lo_cut, hi_cut, *, stride=1, max_triples=60000):
    """Collect ALL unique co-existing wire triples (s1 < s2 < s3, all > 1) in [lo_cut, hi_cut] with exact physical qubits!"""
    n_q = len(init_sids)
    cur = init_sids.tolist()
    seen = set()
    out = []  # (cut, s1, s2, s3, q1, q2, q3) where q1,q2,q3 correspond to s1,s2,s3!
    # Advance to lo_cut
    idx = 0
    while idx < len(cuts_sorted) and cuts_sorted[idx] < lo_cut:
        for q, ns in ev_by_cut[cuts_sorted[idx]]:
            cur[q] = ns
        idx += 1

    # Enumerate ALL triples at lo_cut itself!
    live = [(qi, cur[qi]) for qi in range(n_q) if cur[qi] > 1]
    # Deduplicate same sid at lo_cut
    ulive = []
    ss = set()
    for qi, si in live:
        if si not in ss:
            ss.add(si)
            ulive.append((qi, si))
    m = len(ulive)
    for a in range(m):
        qa, sa = ulive[a]
        for b in range(a + 1, m):
            qb, sb = ulive[b]
            for c_ in range(b + 1, m):
                qc, sc = ulive[c_]
                arr = sorted([(sa, qa), (sb, qb), (sc, qc)])
                t = (arr[0][0], arr[1][0], arr[2][0])
                if t not in seen:
                    seen.add(t)
                    out.append((lo_cut, t[0], t[1], t[2], arr[0][1], arr[1][1], arr[2][1]))

    # Incrementally enumerate triples touching changed wires in (lo_cut .. hi_cut]
    ev_n = 0
    while idx < len(cuts_sorted) and cuts_sorted[idx] <= hi_cut:
        cut = cuts_sorted[idx]
        idx += 1
        changes = ev_by_cut[cut]
        for q, ns in changes:
            cur[q] = ns
        ev_n += 1
        if stride > 1 and (ev_n % stride != 0):
            continue
        changed_qs = [q for q, ns in changes if ns > 1]
        if not changed_qs:
            continue
        live = [(qi, cur[qi]) for qi in range(n_q) if cur[qi] > 1]
        for qc in changed_qs:
            sc = cur[qc]
            others = [(qi, si) for qi, si in live if qi != qc and si != sc]
            # deduplicate other sids
            uoth = []
            os_ = set()
            for qi, si in others:
                if si not in os_:
                    os_.add(si)
                    uoth.append((qi, si))
            mo = len(uoth)
            for a in range(mo):
                qa, sa = uoth[a]
                for b in range(a + 1, mo):
                    qb, sb = uoth[b]
                    arr = sorted([(sc, qc), (sa, qa), (sb, qb)])
                    t = (arr[0][0], arr[1][0], arr[2][0])
                    if t not in seen:
                        seen.add(t)
                        out.append((cut, t[0], t[1], t[2], arr[0][1], arr[1][1], arr[2][1]))
                        if len(out) >= max_triples:
                            return out
    return out


def collapse_two_triples_cost(tr1, tr2):
    """
    Check if two triples tr1=(cut1, s1,s2,s3, q1,q2,q3) and tr2=(cut2, s1',s2',s3', q1',q2',q3')
    collapse into ONE CX-conjugated CCZ (cost 0.50 T/shot!) instead of TWO raw CCZs (cost 1.00 T/shot)!
    Exact condition: same cut (cut1 == cut2) AND share 2 common state IDs (hence 2 common wires)!
    """
    c1, a1, b1, d1, qa1, qb1, qd1 = tr1
    c2, a2, b2, d2, qa2, qb2, qd2 = tr2
    if c1 == c2:
        map1 = {a1: qa1, b1: qb1, d1: qd1}
        map2 = {a2: qa2, b2: qb2, d2: qd2}
        common = set(map1.keys()) & set(map2.keys())
        if len(common) == 2:
            c_list = sorted(common)
            u1 = (set(map1.keys()) - common).pop()
            u2 = (set(map2.keys()) - common).pop()
            # CX q_u2 q_u1; CCZ q_c0 q_c1 q_u1 if b; CX q_u2 q_u1 -> 0.50 T/shot!!
            return 0.50, {
                "type": "cx_ccz",
                "cut": int(c1),
                "ctrl_qs": [int(map1[c_list[0]]), int(map1[c_list[1]])],
                "xor_qs": [int(map1[u1]), int(map2[u2])],
                "triples": [list(tr1), list(tr2)],
            }
    return 1.00, {
        "type": "two_ccz",
        "triples": [list(tr1), list(tr2)],
    }


def main():
    lib = load_or_compile_qlib()
    npz = np.load("/content/invsqrt_trace_65536.npz")
    report = json.loads(Path("/content/diag_report.json").read_text())
    sweep = json.loads(Path("/content/f2_sweep_results.json").read_text())

    state_vecs = np.ascontiguousarray(npz["state_vecs"], dtype=np.uint64)
    target_vecs = np.ascontiguousarray(npz["target_vecs"], dtype=np.uint64)
    init_sids = npz["init_sids"]
    events = npz["events"]
    target_names = report["target_names"]
    target_meta = report["target_meta"]
    num_ops = int(report["num_ops"])
    already_hit = set(sweep["z_plus_cz"]["hits"])

    state_last, pair_last = reconstruct_exact_death_cuts(init_sids, events, num_ops)
    ev_by_cut, cuts_sorted = precompute_wire_history(init_sids, events)
    z_cols = [(dcut, sid, -1, q, -1) for sid, (dcut, q) in state_last.items()]
    cz_cols = [(dcut, s1, s2, q1, q2) for (s1, s2), (dcut, q1, q2) in pair_last.items()]
    all_cols = [(num_ops, 1, -1, -1, -1)] + sorted(z_cols + cz_cols, key=lambda x: (-x[0], 0 if x[2] < 0 else 1))

    # Select ALL unresolved HMR targets with exp_toff >= 0.95 (covers ALL 14 div2 rows, b1408, b1180, b339, b332,
    # b1388, b1384, b1380, b1262, b1315, b1354, b1403, b581, b596, b1604..1615, b543..1140!)
    targets = []
    for tidx, (name, m) in enumerate(zip(target_names, target_meta)):
        if name in already_hit:
            continue
        if m["kind"] == "hmr_repair" and m.get("exp_toff", 0) >= 0.95:
            t_min = m["hmr_idx"] + 1
            targets.append((t_min, tidx, name, m))
    targets.sort(key=lambda x: -x[0])  # DESCENDING t_min!
    log(f"Targeting ALL {len(targets)} unresolved HMR blocks >= 0.95 T/shot (sum excl={sum(x[3].get('excl_toff',0) for x in targets):.2f}, sum down={sum(x[3].get('exp_toff',0) for x in targets):.2f})")

    ctx = lib.qctx_init(state_vecs.ctypes.data, state_vecs.shape[0], 30000, 8000, 2048)
    col_ptr = 0
    ccz_hits = {}
    t_start_all = time.time()

    for idx_t, (t_min, tidx, name, m) in enumerate(targets):
        # Advance Z+CZ suffix basis down to t_min!
        while col_ptr < len(all_cols) and all_cols[col_ptr][0] >= t_min:
            end = min(len(all_cols), col_ptr + 2048)
            while end > col_ptr and all_cols[end - 1][0] < t_min:
                end -= 1
            chunk = all_cols[col_ptr:end]
            s1 = np.array([c[1] for c in chunk], dtype=np.int32)
            s2 = np.array([c[2] for c in chunk], dtype=np.int32)
            lib.qctx_ingest_zcz(ctx, s1.ctypes.data, s2.ctypes.data, len(chunk))
            col_ptr = end
        R_now = lib.qctx_get_R(ctx)

        # Project this target mod Z+CZ(t_min)!
        t_vec = np.ascontiguousarray(target_vecs[tidx:tidx + 1])
        t_q256 = np.zeros((1, 256), dtype=np.uint64)
        t_syn4 = np.zeros((1, 4), dtype=np.uint64)
        lib.qctx_project_targets(ctx, t_vec.ctypes.data, 1, t_q256.ctypes.data, t_syn4.ctypes.data)
        tk = tuple(t_syn4[0].tolist())
        if tk == (0, 0, 0, 0):
            log(f"  [SURPRISE 0-CCZ HIT] {name} @ t_min={t_min}")
            continue

        # Define search window: local window around [t_min .. last_use + 150] (dense stride=1!)
        fu = int(m["first_use"])
        lu = int(m["last_use"])
        lo_win = max(t_min, fu - 50)
        hi_win = min(num_ops, lu + 150)
        # For b1408 (37.73T) and b1180 (26.13T), search ALL THE WAY to num_ops with stride=2 if local misses!
        is_mega = name in ("hmr_b1408", "hmr_b1180")
        max_tr = 90000 if is_mega else 45000
        triples = collect_triples_in_range(init_sids, ev_by_cut, cuts_sorted, lo_win, hi_win, stride=1, max_triples=max_tr)

        # Project triples mod Z+CZ and search for r=1 (0.50 T) and r=2 / CX-CCZ (0.50 or 1.00 T)!
        # IMPORTANT: keep ALL triples sharing a syndrome? Keep up to 4 triples per syndrome (especially at SAME cut!)
        # Wait: for CX-CCZ collapse, if two triples have need == tk ^ sk, checking same-cut pairs FIRST guarantees finding 0.50 T CX-CCZ!
        syn_to_list = defaultdict(list)
        best_cost = 999.0
        best_sol = None
        t0_t = time.time()

        # Also check multi-CCZ quotient span for mega targets (b1408, b1180, b1388)!
        do_qbasis = is_mega or (m["exp_toff"] >= 4.0)
        if do_qbasis:
            lib.qctx_reset_qbasis(ctx)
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
            ing_flag = 1 if (do_qbasis and lib.qctx_get_qR(ctx) < 6000) else 0
            lib.qctx_project_and_ingest_triples(
                ctx, s1.ctypes.data, s2.ctypes.data, s3.ctypes.data, K,
                syn4.ctypes.data, added_buf.ctypes.data, ctypes.byref(ov_c), ing_flag
            )
            for j in range(K):
                sk = tuple(syn4[j].tolist())
                if sk == (0, 0, 0, 0):
                    continue
                if sk == tk:
                    best_cost = 0.50
                    best_sol = {"type": "one_ccz", "triples": [list(chunk[j])]}
                if len(syn_to_list[sk]) < 3:
                    syn_to_list[sk].append(chunk[j])
            if best_cost <= 0.50:
                break

        # If no 1-CCZ found, search ALL r=2 pairs (prioritizing same-cut CX-CCZ collapse = 0.50 T!!)
        if best_cost > 0.50:
            t0, t1, t2, t3 = tk
            for sk, list1 in syn_to_list.items():
                need = (t0 ^ sk[0], t1 ^ sk[1], t2 ^ sk[2], t3 ^ sk[3])
                list2 = syn_to_list.get(need)
                if not list2 or need == sk:
                    continue
                for tr1 in list1:
                    for tr2 in list2:
                        c_pair, sol_pair = collapse_two_triples_cost(tr1, tr2)
                        if c_pair < best_cost:
                            best_cost = c_pair
                            best_sol = sol_pair
                            if best_cost <= 0.50:
                                break
                    if best_cost <= 0.50:
                        break
                if best_cost <= 0.50:
                    break

        # Check multi-CCZ span for mega targets if still no 1/2-CCZ!
        in_multi = False
        qR_val = 0
        if best_sol is None and do_qbasis:
            qR_val = lib.qctx_get_qR(ctx)
            tz = np.zeros(1, dtype=np.int32)
            vz = np.zeros(1, dtype=np.int32)
            lib.qctx_query_qtargets(ctx, t_q256.ctypes.data, 1, tz.ctypes.data, vz.ctypes.data, None)
            in_multi = bool(tz[0] and vz[0])

        # For mega targets (b1408, b1180) that didn't hit in local window, ALSO scan full tail [hi_win..num_ops] (stride=2)!
        if best_sol is None and is_mega and hi_win < num_ops:
            log(f"  [{name}] local [{lo_win}..{hi_win}] ({len(triples):,} triples, qR={qR_val}, in_multi={in_multi}) missed; scanning full tail [{hi_win}..{num_ops}]...")
            tail_tr = collect_triples_in_range(init_sids, ev_by_cut, cuts_sorted, hi_win, num_ops, stride=2, max_triples=140000)
            for cs in range(0, len(tail_tr), 2048):
                ce = min(cs + 2048, len(tail_tr))
                K = ce - cs
                chunk = tail_tr[cs:ce]
                s1 = np.array([x[1] for x in chunk], dtype=np.int32)
                s2 = np.array([x[2] for x in chunk], dtype=np.int32)
                s3 = np.array([x[3] for x in chunk], dtype=np.int32)
                syn4 = np.zeros((K, 4), dtype=np.uint64)
                ing_flag = 1 if lib.qctx_get_qR(ctx) < 7000 else 0
                lib.qctx_project_and_ingest_triples(
                    ctx, s1.ctypes.data, s2.ctypes.data, s3.ctypes.data, K,
                    syn4.ctypes.data, added_buf.ctypes.data, ctypes.byref(ov_c), ing_flag
                )
                for j in range(K):
                    sk = tuple(syn4[j].tolist())
                    if sk == (0, 0, 0, 0):
                        continue
                    if sk == tk:
                        best_cost = 0.50
                        best_sol = {"type": "one_ccz", "triples": [list(chunk[j])]}
                    if len(syn_to_list[sk]) < 2:
                        syn_to_list[sk].append(chunk[j])
                if best_cost <= 0.50:
                    break
            if best_cost > 0.50:
                t0, t1, t2, t3 = tk
                for sk, list1 in syn_to_list.items():
                    need = (t0 ^ sk[0], t1 ^ sk[1], t2 ^ sk[2], t3 ^ sk[3])
                    list2 = syn_to_list.get(need)
                    if not list2 or need == sk:
                        continue
                    for tr1 in list1:
                        for tr2 in list2:
                            c_pair, sol_pair = collapse_two_triples_cost(tr1, tr2)
                            if c_pair < best_cost:
                                best_cost = c_pair
                                best_sol = sol_pair
                                if best_cost <= 0.50:
                                    break
                        if best_cost <= 0.50:
                            break
                    if best_cost <= 0.50:
                        break
            qR_val = lib.qctx_get_qR(ctx)
            tz = np.zeros(1, dtype=np.int32)
            vz = np.zeros(1, dtype=np.int32)
            lib.qctx_query_qtargets(ctx, t_q256.ctypes.data, 1, tz.ctypes.data, vz.ctypes.data, None)
            in_multi = bool(tz[0] and vz[0])

        # Verify ANY found solution on ALL 81,920 inputs (train + val) right now!!
        if best_sol is not None:
            adj = target_vecs[tidx].copy()
            for tr in best_sol["triples"]:
                adj ^= (state_vecs[tr[1]] & state_vecs[tr[2]] & state_vecs[tr[3]])
            adj_2d = np.ascontiguousarray(adj[None, :])
            aq = np.zeros((1, 256), dtype=np.uint64)
            as4 = np.zeros((1, 4), dtype=np.uint64)
            lib.qctx_project_targets(ctx, adj_2d.ctypes.data, 1, aq.ctypes.data, as4.ctypes.data)
            exact_ok = not bool(aq.any())
            if exact_ok:
                saving = m["exp_toff"] - best_cost
                log(f"  >>> [VERIFIED {best_sol['type'].upper()}!! cost={best_cost:.2f} T] {name:10s} "
                    f"(down={m['exp_toff']:5.2f}, excl={m['excl_toff']:5.2f}, NET={saving:+.2f} T/shot!) "
                    f"@ t_min={t_min:5d} | {best_sol} ({time.time()-t0_t:.1f}s)")
                ccz_hits[name] = {
                    "tidx": int(tidx),
                    "t_min": int(t_min),
                    "R_at_tmin": int(R_now),
                    "meta": m,
                    "ccz_cost": float(best_cost),
                    "sol": best_sol,
                }
            else:
                log(f"  [SYNDROME COLLISION REJECTED] {name}")
        else:
            log(f"  --- MISS {name:10s} (down={m['exp_toff']:5.2f}, excl={m['excl_toff']:5.2f}) @ [{lo_win}..{hi_win}] "
                f"triples={len(triples):,} qR={qR_val} in_multi={in_multi} ({time.time()-t0_t:.1f}s)")

    lib.qctx_free(ctx)
    log(f"\n=== Targeted CCZ Sweep Done in {time.time()-t_start_all:.1f}s! Found {len(ccz_hits)} VERIFIED CCZ hits! ===")

    # Now extract COMPACT Z+CZ witnesses for ALL verified CCZ hits using our exact race-free M4RI library!
    # Trick for compact witnesses: solve each hit's adjusted target `adj_m = target ^ ccz_terms`
    # using a single reverse sweep of Z+CZ with `libf2sweep.so` (which takes only ~75s total for ALL hits at once!!)!
    if ccz_hits:
        log(f"Extracting exact 81,920-input Z+CZ witnesses for all {len(ccz_hits)} verified CCZ hits...")
        f2lib = compile_cuda_lib()
        hit_names = sorted(ccz_hits.keys(), key=lambda n: -ccz_hits[n]["t_min"])
        adj_vecs = []
        adj_meta = []
        for nm in hit_names:
            h = ccz_hits[nm]
            adj = target_vecs[h["tidx"]].copy()
            for tr in h["sol"]["triples"]:
                adj ^= (state_vecs[tr[1]] & state_vecs[tr[2]] & state_vecs[tr[3]])
            adj_vecs.append(adj)
            adj_meta.append(h["meta"])
        adj_mat = np.ascontiguousarray(np.stack(adj_vecs, axis=0), dtype=np.uint64)

        from gpu_f2_sweep import run_reverse_sweep
        z_cz_res = run_reverse_sweep(
            f2lib, state_vecs, adj_mat, hit_names, adj_meta,
            sorted(z_cols + cz_cols, key=lambda x: (-x[0], 0 if x[2] < 0 else 1)),
            "CCZ_REMAINDER_WITNESS", max_R=30000, batch_K=2048
        )
        for nm in hit_names:
            if nm in z_cz_res["witnesses"]:
                ccz_hits[nm]["zcz_edits"] = z_cz_res["witnesses"][nm]["edits"]
                ccz_hits[nm]["n_zcz_edits"] = z_cz_res["witnesses"][nm]["n_edits"]
            else:
                log(f"  WARNING: witness extraction missed {nm}!")

    out_path = Path("/content/targeted_ccz_witnesses.json")
    out_path.write_text(json.dumps(ccz_hits, indent=2))
    tot_down = sum(h["meta"]["exp_toff"] for h in ccz_hits.values())
    tot_excl = sum(h["meta"]["excl_toff"] for h in ccz_hits.values())
    tot_ccz = sum(h["ccz_cost"] for h in ccz_hits.values())
    log(f"Saved {out_path} ({out_path.stat().st_size / 1e6:.2f} MB) | {len(ccz_hits)} hits | "
        f"gross_down={tot_down:.2f} T, gross_excl={tot_excl:.2f} T, new_ccz_cost={tot_ccz:.2f} T, "
        f"NET EST SAVING = {tot_down - tot_ccz:.2f} T/shot ({36*(tot_down - tot_ccz):.0f} cost points!!)")


if __name__ == "__main__":
    main()
