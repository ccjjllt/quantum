"""Enrich small_win_specs.json with:
1. win_11690_stage1 (11690..11937): 1-bit target q18_mid (currently 6 CCX)
2. b1262_phase (22305..22396): exact immediate phase poly P_1262 on 8 active wires (currently 3 cond CCX = 1.5 T/shot)
3. b1315_phase (22930..23035): exact immediate phase poly P_1315 on 9 active wires (currently 2 cond CCX + 1 cond CCZ = 1.5 T/shot)
And immediately check r=1 (1 cond CCX + Z/CZ) for b1262_phase and b1315_phase!
"""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path("/Users/zhaohuaxiang/ccjjllt/quantum/.worktree/invsqrt")
KMX = BASE / "artifacts/20261201_breakthrough/exact_window_reductions/baseline_c04bf1d0.kmx"
SPECS_PATH = BASE / "experiments/invsqrt/20261201_breakthrough/small_win_specs.json"


def parse_kmx(path: Path):
    ops = []
    for raw in path.read_text().splitlines():
        ln = raw.strip()
        if not ln: continue
        t = ln.split()
        if t[0] in ("REGISTER", "APPEND_TO_REGISTER"): continue
        cond = None
        if "if" in t:
            k = t.index("if")
            cond = int(t[k + 1][1:])
            t = t[:k]
        g = t[0]
        if g in ("X", "Z"): ops.append((g, [int(t[1][1:])], cond, raw))
        elif g in ("CX", "SWAP", "CZ"): ops.append((g, [int(t[1][1:]), int(t[2][1:])], cond, raw))
        elif g in ("CCX", "CSWAP", "CCZ"): ops.append((g, [int(t[1][1:]), int(t[2][1:]), int(t[3][1:])], cond, raw))
        elif g == "HMR": ops.append((g, [int(t[1][1:]), int(t[2][1:])], cond, raw))
        elif g == "NEG": ops.append((g, [], cond, raw))
        elif g == "Z_POW": ops.append((g, [int(t[1][1:]), t[2]], cond, raw))
        elif g == "BIT_INVERT": ops.append((g, [int(t[1][1:])], cond, raw))
        elif g == "PUSH_CONDITION": ops.append((g, [cond], None, raw))
        elif g == "POP_CONDITION": ops.append((g, [], None, raw))
        else: raise ValueError(raw)
    return ops


def sim_slice(ops_slice, all_qs, init_dict, bit_assign):
    st = {q: init_dict.get(q, 0) for q in all_qs}
    bv = dict(bit_assign)
    cstack = []
    act = True
    phase = 0
    for g, args, cond, raw in ops_slice:
        if g == "PUSH_CONDITION":
            cstack.append(bool(bv.get(args[0], 0))); act = all(cstack); continue
        elif g == "POP_CONDITION":
            cstack.pop(); act = all(cstack) if cstack else True; continue
        if not act or (cond is not None and not bv.get(cond, 0)):
            continue
        if g == "X": st[args[0]] ^= 1
        elif g == "CX": st[args[1]] ^= st[args[0]]
        elif g == "SWAP": st[args[0]], st[args[1]] = st[args[1]], st[args[0]]
        elif g == "CCX": st[args[2]] ^= (st[args[0]] & st[args[1]])
        elif g == "CSWAP":
            if st[args[0]]: st[args[1]], st[args[2]] = st[args[2]], st[args[1]]
        elif g == "HMR":
            q, b = args
            phase ^= (st[q] & bv.get(b, 0))
            st[q] = 0
        elif g == "Z": phase ^= st[args[0]]
        elif g == "CZ": phase ^= (st[args[0]] & st[args[1]])
        elif g == "CCZ": phase ^= (st[args[0]] & st[args[1]] & st[args[2]])
        elif g == "NEG": phase ^= 1
        elif g == "BIT_INVERT": bv[args[0]] = bv.get(args[0], 0) ^ 1
        else: raise ValueError(raw)
    return st, phase


def main():
    ops = parse_kmx(KMX)
    specs = json.loads(SPECS_PATH.read_text())

    # 1. WIN_11690 Stage 1 [11690..11937): check wire states at 11937!
    sp11 = specs["win_11690"]
    in11 = sp11["in_qs"]
    pats11 = sp11["care_in_pats"]
    all11 = sp11["all_qs"]
    st_mid_list = []
    for p in pats11:
        init = {q: (p >> j) & 1 for j, q in enumerate(in11)}
        st, ph = sim_slice(ops[11690:11937], all11, init, {})
        st_mid_list.append(st)
    print("=== win_11690 Stage 1 [11690..11937) ===")
    # Check which wires are clean, linear, or nonlinear at 11937
    for q in all11:
        vals = [st[q] for st in st_mid_list]
        if all(v == 0 for v in vals):
            print(f"  q{q:2d} @11937: CLEAN (0)")
        else:
            # check if linear in in11
            lin = None
            for j, iq in enumerate(in11):
                iv = [(p >> j) & 1 for p in pats11]
                if vals == iv: lin = f"q{iq}"
                elif vals == [v ^ 1 for v in iv]: lin = f"~q{iq}"
            print(f"  q{q:2d} @11937: ones={sum(vals)}/{len(vals)} direct={lin}")
    # Also check b531 phase debt at 11937 (remember b531 is ALSO used in Stage 2!)
    b531_stage1 = []
    b531_stage2 = []
    for idx, p in enumerate(pats11):
        init = {q: (p >> j) & 1 for j, q in enumerate(in11)}
        st0, ph0 = sim_slice(ops[11690:11937], all11, init, {})
        st1, ph1 = sim_slice(ops[11690:11937], all11, init, {531: 1})
        assert st0 == st1
        b531_stage1.append(ph1 ^ ph0)
        st2_0, ph2_0 = sim_slice(ops[11937:12104], all11, st0, {})
        st2_1, ph2_1 = sim_slice(ops[11937:12104], all11, st0, {531: 1})
        assert st2_0 == st2_1
        b531_stage2.append(ph2_1 ^ ph2_0)
    print(f"  b531_stage1 == b531_stage2? {b531_stage1 == b531_stage2} (stage1 ones={sum(b531_stage1)}, stage2 ones={sum(b531_stage2)})")
    specs["win_11690_stage1"] = {
        "pc_start": 11690, "pc_end": 11937,
        "in_qs": in11, "all_qs": all11, "care_in_pats": pats11,
        "q18_mid": [st[18] for st in st_mid_list],
        "wire_states_11937": {str(q): [st[q] for st in st_mid_list] for q in all11},
    }

    # 2. b1262 immediate phase-repair block [22305..22396) (after HMR q34 b1262 at 22304)
    # Check exact boundaries of b1262 repair!
    print("\n=== b1262 immediate repair [22305..22396) ===")
    sp22 = specs["win_22179"]
    in22 = sp22["in_qs"]
    all22 = sp22["all_qs"]
    pats22 = sp22["care_in_pats"]
    # Simulate 22179..22305 to get exact state right AFTER HMR q34 b1262!
    pre_1262 = []
    p1262_truth = []
    val_inv_1262 = True
    for p in pats22:
        init = {q: (p >> j) & 1 for j, q in enumerate(in22)}
        st_pre, _ = sim_slice(ops[22179:22305], all22, init, {})
        pre_1262.append(st_pre)
        st0, ph0 = sim_slice(ops[22305:22396], all22, st_pre, {1262: 0})
        st1, ph1 = sim_slice(ops[22305:22396], all22, st_pre, {1262: 1})
        if st0 != st1:
            val_inv_1262 = False
        # Also verify internal HMRs b1263, b1264, b1265 give 0 phase change!
        for m in range(1, 8):
            ba = {1262: 1, 1263: m & 1, 1264: (m >> 1) & 1, 1265: (m >> 2) & 1}
            stm, phm = sim_slice(ops[22305:22396], all22, st_pre, ba)
            assert stm == st1 and phm == ph1, f"b1262 internal HMR mismatch m={m}"
        p1262_truth.append(ph1 ^ ph0)
    active_1262 = [q for q in all22 if any(st[q] for st in pre_1262)]
    clean_1262 = [q for q in all22 if q not in active_1262]
    pats_1262 = [sum(st[q] << k for k, q in enumerate(active_1262)) for st in pre_1262]
    # Check uniqueness
    m1262 = {}
    for pt, v in zip(pats_1262, p1262_truth):
        assert pt not in m1262 or m1262[pt] == v
        m1262[pt] = v
    print(f"  val_inv={val_inv_1262}, active_qs={active_1262}, clean_qs={clean_1262}, unique_pats={len(m1262)}, ones={sum(m1262.values())}")
    specs["b1262_phase"] = {
        "pc_start": 22305, "pc_end": 22396, "cond_bit": 1262,
        "cur_cond_toff": 3, "cur_t_cost": 1.5,
        "active_qs": active_1262, "clean_qs": clean_1262,
        "care_pats": sorted(m1262.keys()),
        "phase_truth": [m1262[k] for k in sorted(m1262.keys())],
    }

    # 3. b1315 immediate phase-repair block [22930..23027)
    end1315 = 23027
    print(f"\n=== b1315 immediate repair [22930..{end1315}) ===")
    sp29 = specs["win_22905"]
    in29 = sp29["in_qs"]
    all29 = sp29["all_qs"]
    pats29 = sp29["care_in_pats"]
    pre_1315 = []
    p1315_truth = []
    val_inv_1315 = True
    for p in pats29:
        init = {q: (p >> j) & 1 for j, q in enumerate(in29)}
        st_pre, _ = sim_slice(ops[22905:22930], all29, init, {})
        pre_1315.append(st_pre)
        st0, ph0 = sim_slice(ops[22930:end1315], all29, st_pre, {1315: 0})
        st1, ph1 = sim_slice(ops[22930:end1315], all29, st_pre, {1315: 1})
        if st0 != st1:
            val_inv_1315 = False
        for m in range(1, 4):
            stm, phm = sim_slice(ops[22930:end1315], all29, st_pre, {1315: 1, 1316: m & 1, 1317: (m >> 1) & 1})
            assert stm == st1 and phm == ph1
        p1315_truth.append(ph1 ^ ph0)
    active_1315 = [q for q in all29 if any(st[q] for st in pre_1315)]
    clean_1315 = [q for q in all29 if q not in active_1315]
    # Check if q11 is unused in 22930..end1315
    touched_1315 = set()
    for g, args, cond, raw in ops[22930:end1315]:
        if g in ("X", "Z", "HMR"): touched_1315.add(args[0])
        elif g in ("CX", "SWAP", "CZ"): touched_1315.update(args[:2])
        elif g in ("CCX", "CSWAP", "CCZ"): touched_1315.update(args[:3])
    active_1315_used = [q for q in active_1315 if q in touched_1315]
    pats_1315 = [sum(st[q] << k for k, q in enumerate(active_1315_used)) for st in pre_1315]
    m1315 = {}
    ok1315 = True
    for pt, v in zip(pats_1315, p1315_truth):
        if pt in m1315 and m1315[pt] != v: ok1315 = False
        m1315[pt] = v
    print(f"  val_inv={val_inv_1315}, active_used={active_1315_used}, clean={clean_1315}, unique_pats={len(m1315)}, consistent={ok1315}, ones={sum(m1315.values())}")
    if val_inv_1315 and ok1315:
        specs["b1315_phase"] = {
            "pc_start": 22930, "pc_end": end1315, "cond_bit": 1315,
            "cur_cond_toff": 3, "cur_t_cost": 1.5,
            "active_qs": active_1315_used, "clean_qs": clean_1315,
            "care_pats": sorted(m1315.keys()),
            "phase_truth": [m1315[k] for k in sorted(m1315.keys())],
        }

    SPECS_PATH.write_text(json.dumps(specs, indent=2))
    print(f"Updated {SPECS_PATH} ({SPECS_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
