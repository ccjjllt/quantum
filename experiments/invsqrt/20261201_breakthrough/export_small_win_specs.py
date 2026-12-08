"""Export exact self-contained truth-table specs for the 5 small-support nonlinear windows
in c04bf1d0 using exact all-3.13M care sets (pure Python, NO kickmix).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

BASE_DIR = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX_PATH = BASE_DIR / "artifacts/20261201_breakthrough/exact_window_reductions/baseline_c04bf1d0.kmx"
CARE_PATH = BASE_DIR / "artifacts/20261201_breakthrough/win11690_v1/exact_care_sets.json"
OUT_PATH = BASE_DIR / "experiments/invsqrt/20261201_breakthrough/small_win_specs.json"


def parse_kmx(path: Path):
    ops = []
    for raw in path.read_text().splitlines():
        ln = raw.strip()
        if not ln:
            continue
        t = ln.split()
        if t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        cond = None
        if "if" in t:
            k = t.index("if")
            cond = int(t[k + 1][1:])
            t = t[:k]
        g = t[0]
        if g in ("X", "Z"):
            ops.append((g, [int(t[1][1:])], cond, raw))
        elif g in ("CX", "SWAP", "CZ"):
            ops.append((g, [int(t[1][1:]), int(t[2][1:])], cond, raw))
        elif g in ("CCX", "CSWAP", "CCZ"):
            ops.append((g, [int(t[1][1:]), int(t[2][1:]), int(t[3][1:])], cond, raw))
        elif g == "HMR":
            ops.append((g, [int(t[1][1:]), int(t[2][1:])], cond, raw))  # [q, b]
        elif g == "NEG":
            ops.append((g, [], cond, raw))
        elif g == "Z_POW":
            ops.append((g, [int(t[1][1:]), t[2]], cond, raw))
        elif g == "BIT_INVERT":
            ops.append((g, [int(t[1][1:])], cond, raw))
        elif g == "PUSH_CONDITION":
            ops.append((g, [cond], None, raw))
        elif g == "POP_CONDITION":
            ops.append((g, [], None, raw))
        else:
            raise ValueError(f"Unknown op: {raw}")
    return ops


def gf2_min_degree(care_pats: list[int], n_vars: int, target_bits: list[int]) -> tuple[int, list[int]]:
    """Find minimum algebraic degree of a Boolean function matching target_bits on care_pats."""
    n = len(care_pats)
    # Build monomials ordered by degree 0, 1, 2, ...
    # Precompute bit evaluation of each variable across care_pats as Python int bitmask
    var_masks = []
    for v in range(n_vars):
        m = 0
        for i, p in enumerate(care_pats):
            if (p >> v) & 1:
                m |= (1 << i)
        var_masks.append(m)
    all_ones = (1 << n) - 1
    tgt = 0
    for i, b in enumerate(target_bits):
        if b & 1:
            tgt |= (1 << i)

    from itertools import combinations
    basis: dict[int, tuple[int, list[int]]] = {}  # pivot_bit -> (vec, coeff_monos)
    # Keep track of basis monomials
    mono_list: list[int] = []

    def can_represent(vec: int):
        v = vec
        used = 0
        while v:
            piv = (v & -v).bit_length() - 1
            if piv not in basis:
                return None
            bv, bmask = basis[piv]
            v ^= bv
            used ^= bmask
        return used

    for deg in range(n_vars + 1):
        for comb in combinations(range(n_vars), deg):
            vec = all_ones
            mm = 0
            for v in comb:
                vec &= var_masks[v]
                mm |= (1 << v)
            idx = len(mono_list)
            mono_list.append(mm)
            # Reduce vec against basis
            v = vec
            cm = 1 << idx
            while v:
                piv = (v & -v).bit_length() - 1
                if piv in basis:
                    bv, bmask = basis[piv]
                    v ^= bv
                    cm ^= bmask
                else:
                    basis[piv] = (v, cm)
                    break
        sol = can_represent(tgt)
        if sol is not None:
            monos = [mono_list[i] for i in range(len(mono_list)) if (sol >> i) & 1]
            return deg, monos
    return -1, []


def analyze_window(name: str, pc_start: int, pc_end: int, ops, care_info: dict):
    """Exact pure-Python simulation of ops[pc_start:pc_end] on all care patterns and all internal HMR outcomes."""
    win_ops = ops[pc_start:pc_end]
    # Check PUSH/POP depth across entire circuit up to pc_end
    depth = 0
    for i in range(pc_start):
        if ops[i][0] == "PUSH_CONDITION":
            depth += 1
        elif ops[i][0] == "POP_CONDITION":
            depth -= 1

    # Gather qubits touched, bits written (HMR), bits read (cond)
    touched_qs = set()
    hmr_bits = []
    cond_bits = set()
    ccx_cnt = 0
    cswap_cnt = 0
    ccz_cnt = 0
    cond_toff_ops = []
    for rel, (g, args, cond, raw) in enumerate(win_ops):
        if cond is not None:
            cond_bits.add(cond)
        if g == "PUSH_CONDITION":
            cond_bits.add(args[0])
        elif g == "HMR":
            touched_qs.add(args[0])
            hmr_bits.append((pc_start + rel, args[0], args[1]))
        elif g in ("X", "Z"):
            touched_qs.add(args[0])
        elif g in ("CX", "SWAP", "CZ"):
            touched_qs.add(args[0]); touched_qs.add(args[1])
        elif g in ("CCX", "CSWAP", "CCZ"):
            touched_qs.add(args[0]); touched_qs.add(args[1]); touched_qs.add(args[2])
            if g == "CCX":
                if cond is None: ccx_cnt += 1
                else: cond_toff_ops.append((pc_start + rel, raw))
            elif g == "CSWAP":
                if cond is None: cswap_cnt += 1
                else: cond_toff_ops.append((pc_start + rel, raw))
            elif g == "CCZ":
                if cond is None: ccz_cnt += 1
                else: cond_toff_ops.append((pc_start + rel, raw))
        elif g == "Z_POW":
            touched_qs.add(args[0])

    hmr_set = {b for _, _, b in hmr_bits}
    # External bits used inside window
    ext_cond_bits = sorted(cond_bits - hmr_set)
    # Downstream uses of every HMR bit written in this window
    downstream = {}
    for _, q_m, b_m in hmr_bits:
        uses_in = []
        uses_after = []
        for idx in range(len(ops)):
            g, args, cond, raw = ops[idx]
            hit = (cond == b_m) or (g == "PUSH_CONDITION" and args[0] == b_m) or (g == "BIT_INVERT" and args[0] == b_m)
            if not hit:
                continue
            if pc_start <= idx < pc_end:
                uses_in.append((idx, raw))
            elif idx >= pc_end:
                uses_after.append((idx, raw))
        downstream[b_m] = {
            "measured_q": q_m,
            "uses_in_window": uses_in,
            "uses_after_window": uses_after,
            "pure_phase_after": all(ops[idx][0] in ("Z", "CZ", "CCZ", "NEG") for idx, _ in uses_after),
        }

    # Distinguish internal HMRs (used only inside window) vs exit HMRs (used after window)
    internal_hmrs = [b for _, _, b in hmr_bits if not downstream[b]["uses_after_window"]]
    exit_hmrs = [b for _, _, b in hmr_bits if downstream[b]["uses_after_window"]]

    # Clean vs non-clean inputs
    qs_care = care_info["qs"]
    clean_all = set(care_info["clean_all3m"])
    in_qs = [q for q in qs_care if q not in clean_all]
    anc_qs = sorted(touched_qs - set(in_qs))
    # Map care_xs (packed over qs_care) to bit patterns over in_qs
    in_idx_in_care = [qs_care.index(q) for q in in_qs]
    care_in_pats = []
    for p in care_info["care_xs"]:
        v = 0
        for j, idx in enumerate(in_idx_in_care):
            if (p >> idx) & 1:
                v |= (1 << j)
        care_in_pats.append(v)
    assert len(set(care_in_pats)) == len(care_in_pats), f"Duplicate care_in_pats in {name}!"

    # Check if every touched qubit is in in_qs or clean_all!
    unexpected_dirty = sorted((touched_qs - set(in_qs)) - clean_all)

    # Simulate window on all care patterns across:
    # - base transcript (all HMRs=0, all ext_cond_bits=0)
    # - single-bit flip for each exit_hmr (internal=0, ext=0) to get D_b(X)
    # - check invariance across all internal HMR outcomes (if <= 6 internal HMRs)
    all_qs = sorted(touched_qs | set(in_qs))
    q_to_pos = {q: i for i, q in enumerate(all_qs)}

    def sim_one(pat: int, bit_assign: dict[int, int]):
        # returns (out_q_dict, phase_mod2, measured_vals_before_reset)
        st = {q: 0 for q in all_qs}
        for j, q in enumerate(in_qs):
            st[q] = (pat >> j) & 1
        bv = dict(bit_assign)
        cstack = []
        act = True
        phase = 0
        meas_pre = {}
        for rel, (g, args, cond, raw) in enumerate(win_ops):
            if g == "PUSH_CONDITION":
                cstack.append(bool(bv.get(args[0], 0)))
                act = all(cstack)
                continue
            elif g == "POP_CONDITION":
                cstack.pop()
                act = all(cstack) if cstack else True
                continue
            if not act or (cond is not None and not bv.get(cond, 0)):
                continue
            if g == "X":
                st[args[0]] ^= 1
            elif g == "CX":
                st[args[1]] ^= st[args[0]]
            elif g == "SWAP":
                st[args[0]], st[args[1]] = st[args[1]], st[args[0]]
            elif g == "CCX":
                st[args[2]] ^= (st[args[0]] & st[args[1]])
            elif g == "CSWAP":
                if st[args[0]]:
                    st[args[1]], st[args[2]] = st[args[2]], st[args[1]]
            elif g == "HMR":
                q, b = args
                mval = bv.get(b, 0)
                meas_pre[b] = st[q]
                phase ^= (st[q] & mval)
                st[q] = 0
            elif g == "Z":
                phase ^= st[args[0]]
            elif g == "CZ":
                phase ^= (st[args[0]] & st[args[1]])
            elif g == "CCZ":
                phase ^= (st[args[0]] & st[args[1]] & st[args[2]])
            elif g == "NEG":
                phase ^= 1
            elif g == "BIT_INVERT":
                bv[args[0]] = bv.get(args[0], 0) ^ 1
            else:
                raise ValueError(f"Unsupported op in window {name}: {raw}")
        return st, phase, meas_pre

    # Base simulation (all HMRs=0, ext=0)
    base_out = []
    base_phase = []
    for pat in care_in_pats:
        st, ph, _ = sim_one(pat, {})
        base_out.append(st)
        base_phase.append(ph)

    # Identify clean outputs & active outputs
    out_clean_qs = [q for q in all_qs if all(st[q] == 0 for st in base_out)]
    out_active_qs = [q for q in all_qs if q not in out_clean_qs]

    # Check internal HMR invariance (quantum output + phase!)
    internal_phase_ok = True
    internal_val_ok = True
    if len(internal_hmrs) <= 6:
        for mask in range(1, 1 << len(internal_hmrs)):
            ba = {b: (mask >> i) & 1 for i, b in enumerate(internal_hmrs)}
            for idx, pat in enumerate(care_in_pats):
                st, ph, _ = sim_one(pat, ba)
                if st != base_out[idx]:
                    internal_val_ok = False
                if ph != base_phase[idx]:
                    internal_phase_ok = False
                if not internal_val_ok and not internal_phase_ok:
                    break
            if not internal_val_ok and not internal_phase_ok:
                break
    else:
        internal_phase_ok = None
        internal_val_ok = None

    # Extract exact phase debt D_b(X) for each exit HMR bit (and check value invariance + linearity in exit HMRs!)
    exit_debts = {}
    exit_val_invariant = {}
    for b in exit_hmrs:
        db = []
        val_ok = True
        for idx, pat in enumerate(care_in_pats):
            st, ph, _ = sim_one(pat, {b: 1})
            if st != base_out[idx]:
                val_ok = False
            db.append(ph ^ base_phase[idx])
        deg, monos = gf2_min_degree(care_in_pats, len(in_qs), db)
        exit_debts[b] = {"truth": db, "min_deg": deg, "n_monos": len(monos)}
        exit_val_invariant[b] = val_ok

    # Check if exit HMR phase contributions are strictly additive (no b_i * b_j cross terms!)
    exit_additive = True
    if 2 <= len(exit_hmrs) <= 5:
        for mask in range(1, 1 << len(exit_hmrs)):
            if mask.bit_count() < 2:
                continue
            ba = {b: (mask >> i) & 1 for i, b in enumerate(exit_hmrs)}
            for idx, pat in enumerate(care_in_pats):
                st, ph, _ = sim_one(pat, ba)
                exp_ph = base_phase[idx]
                for i, b in enumerate(exit_hmrs):
                    if (mask >> i) & 1:
                        exp_ph ^= exit_debts[b]["truth"][idx]
                if ph != exp_ph or st != base_out[idx]:
                    exit_additive = False
                    break
            if not exit_additive:
                break

    # Extract ext_cond_bits effects (e.g. b465, b468, b469 inside win_11690!)
    ext_effects = {}
    for b in ext_cond_bits:
        val_ok = True
        ph_diff = []
        for idx, pat in enumerate(care_in_pats):
            st, ph, _ = sim_one(pat, {b: 1})
            if st != base_out[idx]:
                val_ok = False
            ph_diff.append(ph ^ base_phase[idx])
        ext_effects[b] = {
            "val_invariant": val_ok,
            "ops": [(pc_start + rel, raw) for rel, (g, a, c, raw) in enumerate(win_ops) if c == b or (g == "PUSH_CONDITION" and a[0] == b)],
            "ph_truth": ph_diff,
        }

    # Degrees of each output bit over in_qs
    out_bit_info = {}
    for q in out_active_qs:
        bits = [st[q] for st in base_out]
        deg, monos = gf2_min_degree(care_in_pats, len(in_qs), bits)
        # Check if pass-through of an input wire
        passthrough = None
        for j, iq in enumerate(in_qs):
            in_bits = [(p >> j) & 1 for p in care_in_pats]
            if bits == in_bits:
                passthrough = f"q{iq}"
            elif bits == [x ^ 1 for x in in_bits]:
                passthrough = f"~q{iq}"
        out_bit_info[q] = {"min_deg": deg, "passthrough": passthrough, "truth": bits}

    # Check bijectivity of O(X) alone
    out_tuples = [tuple(st[q] for q in out_active_qs) for st in base_out]
    n_unique_out = len(set(out_tuples))

    # Print concise summary
    t_cost = ccx_cnt + cswap_cnt + ccz_cnt + 0.5 * len(cond_toff_ops)
    print(f"\n=== {name} [{pc_start}..{pc_end}) depth={depth} ===")
    print(f"  in_qs ({len(in_qs)}): {in_qs} | anc_qs ({len(anc_qs)}): {anc_qs} | unexpected_dirty: {unexpected_dirty}")
    print(f"  care patterns: {len(care_in_pats)} / {1<<len(in_qs)}")
    print(f"  cost: {ccx_cnt} uCCX + {cswap_cnt} uCSW + {ccz_cnt} uCCZ + {len(cond_toff_ops)} condToff = {t_cost:.1f} T/shot")
    if cond_toff_ops:
        print(f"  condToff ops: {cond_toff_ops}")
    print(f"  out_active ({len(out_active_qs)}): {out_active_qs} | out_clean ({len(out_clean_qs)}): {out_clean_qs} | unique O(X): {n_unique_out}/{len(care_in_pats)}")
    for q in out_active_qs:
        info = out_bit_info[q]
        print(f"    out q{q:2d}: min_deg={info['min_deg']} passthrough={info['passthrough']}")
    print(f"  internal_hmrs: {internal_hmrs} (val_ok={internal_val_ok}, phase_ok={internal_phase_ok})")
    print(f"  exit_hmrs: {exit_hmrs} (additive={exit_additive})")
    for b in exit_hmrs:
        ds = downstream[b]
        ed = exit_debts[b]
        print(f"    b{b}: val_inv={exit_val_invariant[b]} min_deg={ed['min_deg']} n_monos={ed['n_monos']} pure_phase_after={ds['pure_phase_after']} n_after={len(ds['uses_after_window'])}")
        for idx, raw in ds["uses_after_window"][:8]:
            print(f"        after @{idx}: {raw}")
        if len(ds["uses_after_window"]) > 8:
            print(f"        ... ({len(ds['uses_after_window']) - 8} more)")
    if ext_cond_bits:
        print(f"  ext_cond_bits: {ext_cond_bits}")
        for b, ef in ext_effects.items():
            print(f"    ext b{b}: val_inv={ef['val_invariant']} ops={ef['ops']}")
    print(f"  base_phase nonzero count: {sum(base_phase)}/{len(base_phase)}")

    return {
        "name": name,
        "pc_start": pc_start,
        "pc_end": pc_end,
        "in_qs": in_qs,
        "anc_qs": anc_qs,
        "all_qs": all_qs,
        "out_active_qs": out_active_qs,
        "out_clean_qs": out_clean_qs,
        "unexpected_dirty": unexpected_dirty,
        "n_care": len(care_in_pats),
        "care_in_pats": care_in_pats,
        "ccx_cnt": ccx_cnt,
        "cswap_cnt": cswap_cnt,
        "ccz_cnt": ccz_cnt,
        "cond_toff_ops": cond_toff_ops,
        "expected_t_cost": t_cost,
        "base_phase": base_phase,
        "out_bits": {str(q): out_bit_info[q] for q in out_active_qs},
        "internal_hmrs": internal_hmrs,
        "internal_val_ok": internal_val_ok,
        "internal_phase_ok": internal_phase_ok,
        "exit_hmrs": exit_hmrs,
        "exit_additive": exit_additive,
        "exit_debts": {str(b): exit_debts[b] for b in exit_hmrs},
        "exit_downstream": {str(b): downstream[b] for b in exit_hmrs},
        "ext_cond_bits": ext_cond_bits,
        "ext_effects": {str(b): ext_effects[b] for b in ext_cond_bits},
        "raw_ops": [(pc_start + rel, raw) for rel, (_, _, _, raw) in enumerate(win_ops)],
    }


def main():
    ops = parse_kmx(KMX_PATH)
    print(f"Parsed {len(ops)} ops from {KMX_PATH.name}")
    care = json.loads(CARE_PATH.read_text())

    # Exact end pcs for the 5 windows (check boundaries carefully!)
    WINDOWS = [
        ("win_9037",  9037,  9110),
        ("win_11690", 11690, 12104),
        ("win_21130", 21130, 21266),
        ("win_22179", 22179, 22361),
        ("win_22905", 22905, 22964),
    ]
    # Also inspect boundaries around each window to confirm exact start/end
    for nm, s, e in WINDOWS:
        print(f"\n--- Boundary check {nm} [{s}..{e}) ---")
        for i in [s - 2, s - 1, s, s + 1, e - 2, e - 1, e, e + 1]:
            print(f"  @{i:5d}: {ops[i][3]}")

    specs = {}
    for nm, s, e in WINDOWS:
        specs[nm] = analyze_window(nm, s, e, ops, care[nm])

    OUT_PATH.write_text(json.dumps(specs, indent=2))
    print(f"\nWrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
