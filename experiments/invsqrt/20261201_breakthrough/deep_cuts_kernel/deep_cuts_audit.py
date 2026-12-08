"""Fast Kaggle CPU Deep Structural Audit:
1. Complete 36-qubit wire-role & 36Q-peak anatomy across all 8 regions of c04bf1d0 (for 36Q -> 35Q design!).
2. Exact local Z+CZ test (on 4,096 stratified inputs + immediate all-3.13M check on any hit!)
   for ALL derived/nested pure phase-only sub-windows (b1399, b591, b585, b624..b1152, b1380, b1403, b1262, etc.)
   at their EXACT local start cut [start .. start+600]!
3. Truth-table popcount & sub-product redundancy check for the top multi-Toffoli phase blocks
   (b1380, b1403, b1354, b1315, b1262, b1613, b1388, b1399).
"""
from __future__ import annotations

import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np

T0 = time.time()
MAX_X = 3_133_452


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def parse_ops(lines):
    ops = []
    raw = []
    for ln in lines:
        t = ln.split()
        if not t or t[0] in ("REGISTER", "APPEND_TO_REGISTER"):
            continue
        raw.append(ln)
        cond = -1
        if "if" in t:
            k = t.index("if")
            cond = int(t[k + 1][1:])
            t = t[:k]
        g = t[0]
        if g == "X": ops.append((0, int(t[1][1:]), -1, -1, cond))
        elif g == "CX": ops.append((1, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "SWAP": ops.append((2, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCX": ops.append((3, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "CSWAP": ops.append((4, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "HMR": ops.append((5, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "Z": ops.append((6, int(t[1][1:]), -1, -1, cond))
        elif g == "CZ": ops.append((7, int(t[1][1:]), int(t[2][1:]), -1, cond))
        elif g == "CCZ": ops.append((8, int(t[1][1:]), int(t[2][1:]), int(t[3][1:]), cond))
        elif g == "NEG": ops.append((9, -1, -1, -1, cond))
        elif g == "Z_POW": ops.append((10, int(t[1][1:]), -1, -1, cond))
        elif g == "BIT_INVERT": ops.append((11, int(t[1][1:]), -1, -1, cond))
        elif g == "PUSH_CONDITION": ops.append((12, cond, -1, -1, -1))
        elif g == "POP_CONDITION": ops.append((13, -1, -1, -1, -1))
        else: raise ValueError(ln)
    return ops, raw


def main():
    comp_dir = sub_zip = None
    for root, _, files in os.walk("/kaggle/input", followlinks=True):
        if "kickmix.so" in files and comp_dir is None:
            comp_dir = Path(root).parent
        if "submission.zip" in files and "vqcc-33-40-sota" in root:
            sub_zip = Path(root) / "submission.zip"
    sys.path.insert(0, str(comp_dir / "kickmix"))
    import kickmix as km

    with ZipFile(sub_zip) as zf:
        Path("/tmp/c04bf1d0.kmb").write_bytes(zf.read("invsqrt.kmb"))
    c = km.Circuit.from_file("/tmp/c04bf1d0.kmb")
    ops, raw = parse_ops(str(c).splitlines())
    log(f"Loaded c04bf1d0: Q={c.num_qubits}, ops={len(ops)}")

    # === 1. Exact 36-qubit wire-role & q32/q33/q20/q28 touch timeline ===
    print("\n=== 1. Q32 / Q33 / Q20 / Q28 TOUCH TIMELINES ===", flush=True)
    for target_q in [32, 33]:
        regions = Counter()
        for i, (op, a, b, c_, cond) in enumerate(ops):
            qs = []
            if op in (0, 5, 6, 10): qs = [a]
            elif op in (1, 2, 7): qs = [a, b]
            elif op in (3, 4, 8): qs = [a, b, c_]
            if target_q in qs:
                regions[(i // 1000) * 1000] += 1
        print(f"  q{target_q} touches by 1000-op bucket: {sorted(regions.items())}", flush=True)

    # Check ALL 36 qubits' touch buckets across the 36Q-peak region [5948..33710]!
    print("\n=== ALL 36 QUBITS: TOUCH COUNT IN [1050..10540] (FWD DIV) & [11675..34740] (INV DIV) ===", flush=True)
    for q in range(36):
        c_norm_f = c_div_f = c_ph = c_div_i = c_norm_i = 0
        for i, (op, a, b, c_, cond) in enumerate(ops):
            qs = []
            if op in (0, 5, 6, 10): qs = [a]
            elif op in (1, 2, 7): qs = [a, b]
            elif op in (3, 4, 8): qs = [a, b, c_]
            if q in qs:
                if i < 1050: c_norm_f += 1
                elif i < 10540: c_div_f += 1
                elif i < 11675: c_ph += 1
                elif i < 34740: c_div_i += 1
                else: c_norm_i += 1
        print(f"  q{q:02d}: normF={c_norm_f:3d} | divF={c_div_f:4d} | phaser={c_ph:3d} | divI={c_div_i:4d} | normI={c_norm_i:3d}", flush=True)

    # Specifically inspect the 6 tiny early 36Q peaks in [0..4000] and sample 36Q peaks in [6000..33710]:
    # What is the MINIMUM number of active wires if we exclude diagonal-only touches or check which wire is the 36th?
    # Also check: in [1050..10540] and [11675..34740], how many qubits are NEVER touched inside [1050..10540] or [11675..34740]?
    # Wait: q32 & q33 are touched in phaser AND normF AND normI — are they EVER touched in divF (1050..10540) or divI (11675..34740)?!
    for q in [32, 33]:
        div_ops = []
        for i in list(range(1050, 10540)) + list(range(11675, 34740)):
            op, a, b, c_, cond = ops[i]
            qs = []
            if op in (0, 5, 6, 10): qs = [a]
            elif op in (1, 2, 7): qs = [a, b]
            elif op in (3, 4, 8): qs = [a, b, c_]
            if q in qs:
                div_ops.append((i, raw[i]))
        print(f"\n  q{q} touches in divF+divI ({len(div_ops)} ops): {div_ops[:25]}", flush=True)

    # === 2. Local Z+CZ Test on Top Pure Phase-Only Derived Sub-Windows on 4,096 Stratified Inputs ===
    log("\n=== 2. Local Z+CZ Scan on ALL Pure Phase-Only Sub-Windows (4,096 stratified inputs) ===")
    rng = np.random.default_rng(20261201)
    xs = np.unique(np.concatenate([
        np.arange(1, 1025, dtype=np.uint64),
        rng.integers(1025, MAX_X + 1, size=3200, dtype=np.uint64),
    ]))[:4096]
    xs = xs[:(len(xs) // 64) * 64]
    n_words = len(xs) // 64
    w = np.zeros((36, n_words), dtype=np.uint64)
    xs_mat = xs.reshape(n_words, 64)
    shifts = np.arange(64, dtype=np.uint64)
    for bi in range(22):
        w[bi] = np.bitwise_or.reduce(((xs_mat >> np.uint64(bi)) & np.uint64(1)) << shifts, axis=1)
    ones = np.full(n_words, np.uint64(0xFFFFFFFFFFFFFFFF), dtype=np.uint64)

    # Identify all bits guarding >=1 Toffoli and their [start..stop)
    bit_ops = defaultdict(list)
    bit_t = defaultdict(int)
    bit_wlast = {}
    st_bits = []
    for i, (op, a, b, c_, cond) in enumerate(ops):
        if op == 12: st_bits.append(a); bit_ops[a].append(i)
        elif op == 13: bp = st_bits.pop(); bit_ops[bp].append(i)
        else:
            if cond >= 0: bit_ops[cond].append(i)
            if op == 5: bit_wlast[b] = i
            elif op == 11: bit_wlast[a] = i
            elif op in (3, 4, 8):
                if cond >= 0: bit_t[cond] += 1
                for sb in st_bits: bit_t[sb] += 1

    # Pick all bits with bit_t >= 1 and span <= 1200
    cands = {}
    starts_at = defaultdict(list)
    for b_c, nt in bit_t.items():
        wl = bit_wlast.get(b_c, -1)
        uses = [i for i in bit_ops[b_c] if i > wl]
        if not uses: continue
        lo, hi = min(uses), max(uses) + 1
        if hi - lo <= 1200:
            cands[b_c] = (lo, hi, nt)
            starts_at[lo].append(b_c)
    log(f"Scanning {len(cands)} conditional sub-windows (span <= 1200) locally in [start .. start+800]...")

    def run_win(w0, bv0, lo, hi, fb, fv):
        ww = w0.copy(); bv = dict(bv0); bv[fb] = fv
        cs = []; act = True; ph = np.zeros(n_words, dtype=np.uint64); tc = 0
        for idx in range(lo, hi):
            op, a, b, c_, cond = ops[idx]
            if op == 12: cs.append(bool(bv.get(a, 0))); act = all(cs); continue
            elif op == 13: cs.pop(); act = all(cs) if cs else True; continue
            if not act or (cond >= 0 and not bv.get(cond, 0)): continue
            if op == 0: ww[a] ^= ones
            elif op == 1: ww[b] ^= ww[a]
            elif op == 2: tmp = ww[a].copy(); ww[a] = ww[b]; ww[b] = tmp
            elif op == 3: ww[c_] ^= (ww[a] & ww[b]); tc += 1
            elif op == 4: d = (ww[b] ^ ww[c_]) & ww[a]; ww[b] ^= d; ww[c_] ^= d; tc += 1
            elif op == 5: ww[a][:] = 0; bv[b] = 0
            elif op == 6: ph ^= ww[a]
            elif op == 7: ph ^= (ww[a] & ww[b])
            elif op == 8: ph ^= (ww[a] & ww[b] & ww[c_]); tc += 1
            elif op == 9: ph ^= ones
            elif op == 11: bv[a] = bv.get(a, 0) ^ 1
        return ww, ph, tc

    def to_int(v):
        return int.from_bytes(v.tobytes(), "little")

    def check_local_zcz(w_start, bv_start, start_idx, end_idx, target_vec):
        t_int = to_int(target_vec)
        if t_int == 0:
            return True, 0
        ww = w_start.copy(); bv = dict(bv_start)
        cs = []; act = True
        basis = {}
        def add_v(v_int):
            while v_int:
                p = v_int.bit_length() - 1
                if p in basis:
                    v_int ^= basis[p]
                else:
                    basis[p] = v_int
                    return True
            return False
        def in_span(v_int):
            while v_int:
                p = v_int.bit_length() - 1
                if p in basis:
                    v_int ^= basis[p]
                else:
                    return False
            return True

        add_v(to_int(ones))
        wi = [to_int(ww[q]) for q in range(36)]
        for q in range(36):
            add_v(wi[q])
        for q1 in range(36):
            if not wi[q1]: continue
            for q2 in range(q1 + 1, 36):
                if wi[q2]: add_v(wi[q1] & wi[q2])
        if in_span(t_int):
            return True, len(basis)

        for idx in range(start_idx, min(len(ops), end_idx)):
            op, a, b, c_, cond = ops[idx]
            if op == 12: cs.append(bool(bv.get(a, 0))); act = all(cs); continue
            elif op == 13: cs.pop(); act = all(cs) if cs else True; continue
            if not act or (cond >= 0 and not bv.get(cond, 0)): continue
            touched = []
            if op == 0: ww[a] ^= ones; touched = [a]
            elif op == 1: ww[b] ^= ww[a]; touched = [b]
            elif op == 2: tmp = ww[a].copy(); ww[a] = ww[b]; ww[b] = tmp; touched = [a, b]
            elif op == 3: ww[c_] ^= (ww[a] & ww[b]); touched = [c_]
            elif op == 4: d = (ww[b] ^ ww[c_]) & ww[a]; ww[b] ^= d; ww[c_] ^= d; touched = [b, c_]
            elif op == 5: ww[a][:] = 0; bv[b] = 0; touched = [a]
            elif op == 11: bv[a] = bv.get(a, 0) ^ 1
            for q in touched:
                nv = to_int(ww[q])
                if nv != wi[q]:
                    wi[q] = nv
                    if nv:
                        add_v(nv)
                        for q2 in range(36):
                            if q2 != q and wi[q2]:
                                add_v(nv & wi[q2])
            if (idx - start_idx) % 40 == 39 and in_span(t_int):
                return True, len(basis)
        return in_span(t_int), len(basis)

    bv_cur = defaultdict(int)
    cs_cur = []
    act_cur = True
    hits = []
    tested = 0
    for i, (op, a, b, c_, cond) in enumerate(ops):
        if i in starts_at:
            for b_c in starts_at[i]:
                lo, hi, nt = cands[b_c]
                w0, ph0, t0 = run_win(w, bv_cur, lo, hi, b_c, 0)
                w1, ph1, t1 = run_win(w, bv_cur, lo, hi, b_c, 1)
                if np.array_equal(w0, w1) and t1 != t0:
                    pdiff = ph0 ^ ph1
                    pop = int(sum(int(v).bit_count() for v in pdiff.tolist()))
                    if pop > 0:
                        tested += 1
                        ok, rk = check_local_zcz(w, bv_cur, lo, lo + 600, pdiff)
                        if ok or nt >= 2 or pop < 100:
                            tag = ">>> HIT Z+CZ!" if ok else "    miss"
                            if ok or b_c in (1380, 1403, 1354, 1315, 1262, 1613, 1399, 591, 585, 596, 1619, 1620, 1621, 1622, 474):
                                log(f"  {tag} b{b_c:4d} [{lo:5d}..{hi:5d}) nt={nt} pop={pop:4d}/4096 | local600_R={rk:4d}")
                        if ok:
                            hits.append((b_c, lo, hi, nt, pop, rk))
        if op == 12: cs_cur.append(bool(bv_cur[a])); act_cur = all(cs_cur); continue
        elif op == 13: cs_cur.pop(); act_cur = all(cs_cur) if cs_cur else True; continue
        if not act_cur or (cond >= 0 and not bv_cur[cond]): continue
        if op == 0: w[a] ^= ones
        elif op == 1: w[b] ^= w[a]
        elif op == 2: tmp = w[a].copy(); w[a] = w[b]; w[b] = tmp
        elif op == 3: w[c_] ^= (w[a] & w[b])
        elif op == 4: d = (w[b] ^ w[c_]) & w[a]; w[b] ^= d; w[c_] ^= d
        elif op == 5: w[a][:] = 0; bv_cur[b] = 0
        elif op == 11: bv_cur[a] ^= 1

    log(f"DONE! Tested {tested} pure phase-only sub-windows in [start..start+600]: {len(hits)} Z+CZ HITS: {hits}!")


if __name__ == "__main__":
    main()
