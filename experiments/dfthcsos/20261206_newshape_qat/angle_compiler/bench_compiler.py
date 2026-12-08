#!/usr/bin/env python3
import glob, sys
from pathlib import Path

def _find_comp():
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation"),
    ):
        if (p / "verifiers" / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    return Path(hits[0]).parent.parent.parent

_comp = _find_comp()
sys.path[:0] = [str(_comp / "kickmix"), str(_comp / "verifiers")]
import kickmix as km
assert hasattr(km, "Circuit"), f"Loaded wrong kickmix from {km.__file__}"

import math
from pathlib import Path
from typing import Sequence

import kickmix as km
import numpy as np


def popcount(x: int) -> int:
    return x.bit_count()


def mobius_anf_16(truth_bits_16: int) -> int:
    """Given 16-bit truth table T[v] (bit v for v in 0..15), return 16-bit ANF mask C[S] (bit S for S in 0..15).
    ANF(v) = XOR_{S subset of v} C[S]. Involution over GF(2)!"""
    c = truth_bits_16 & 0xFFFF
    for b in range(4):
        step = 1 << b
        # For indices with bit b == 1, xor from bit b == 0
        # Mask of elements with bit b == 0
        m0 = sum(1 << i for i in range(16) if not ((i >> b) & 1))
        c ^= (c & m0) << step
    return c & 0xFFFF


def gf2_rref_rows(rows: list[int]) -> tuple[list[int], list[int]]:
    """Return (basis_rows, coeff_masks_for_each_input_row) over GF(2).
    Here rows has length L (<= 16), each int is a bitmask of output columns (width <= 200).
    Returns basis_rows (length r) and row_coeffs (length L, each r-bit int expressing row v as XOR of basis_rows).
    Wait: simpler to do standard Gaussian elimination with row combinations tracked!"""
    L = len(rows)
    cur = list(rows)
    comb = [1 << i for i in range(L)]  # which original rows sum to cur[i] (Wait: we want BASIS of rowspace + express each original row in basis!)
    # Better: transpose or augment! Let's extract pivot indices!
    pivots = []  # (pivot_col, basis_vec, orig_row_index)
    reduced = []
    which = []
    # Standard basis construction on rows: maintain echelon form of distinct basis vectors,
    # Wait: if row v is reduced to 0 by pivot rows, the XOR of pivot row-markers IS the combo of basis rows!
    basis_vecs = []       # echelon vectors (for fast reduction)
    basis_pivots = []     # leading bit of each echelon vector
    orig_basis = []       # actual original vectors chosen as basis!
    basis_to_echelon_mask = []  # echelon[k] expressed as XOR of orig_basis? Even easier: record row_coeffs directly!
    # Let's track on transpose or solve iteratively:
    # Maintain reduced basis: each entry (piv_bit, ech_vec, combo_of_orig_basis)
    ech = []
    row_coeffs = [0] * L
    for i, vec in enumerate(rows):
        x = vec
        c = 0
        for b_idx, (pb, ev, orig_mask) in enumerate(ech):
            if (x >> pb) & 1:
                x ^= ev
                c ^= orig_mask
        if x != 0:
            pb = x.bit_length() - 1
            new_b = len(orig_basis)
            orig_basis.append(vec)
            # Notice x = vec ^ XOR_{(prev) in c} orig_basis[prev], so vec = x ^ ...
            # Wait: ech stores x expressed in orig_basis: orig_mask = (1 << new_b) ^ c
            ech.append((pb, x, (1 << new_b) ^ c))
            row_coeffs[i] = 1 << new_b
        else:
            row_coeffs[i] = c
    # Verify exact reconstruction!
    for i, vec in enumerate(rows):
        rec = 0
        rc = row_coeffs[i]
        for b_idx in range(len(orig_basis)):
            if (rc >> b_idx) & 1:
                rec ^= orig_basis[b_idx]
        assert rec == vec
    return orig_basis, row_coeffs


def low4_anf_monomial_schedule() -> list[tuple[int, tuple[int, int]]]:
    """Return ordered list of the 11 nonlinear subsets S in 0..15 (popcount >= 2)
    built inductively from lower subsets by a SINGLE pair product!
    Each entry: (S, (S_parent_a, single_bit_b)) so prod(S) = prod(S_parent_a) & x_{single_bit_b}."""
    nodes = []
    for pop in (2, 3, 4):
        for s in range(16):
            if s.bit_count() == pop:
                # Split off highest bit b
                b = s.bit_length() - 1
                a = s ^ (1 << b)
                nodes.append((s, (a, 1 << b)))
    assert len(nodes) == 11
    return nodes


class _KMXBuilder:
    """Minimal clean-ancilla-pooling KMX emitter for kickmix.Circuit."""

    def __init__(self) -> None:
        self.next_q = 0
        self.free_q: list[int] = []
        self.next_b = 0
        self.free_b: list[int] = []
        self.reg_order: list[tuple[str, list[int]]] = []
        self.lines: list[str] = []

    def alloc_qubits(self, count: int, name: str | None = None) -> list[int]:
        out: list[int] = []
        for _ in range(count):
            if self.free_q:
                out.append(self.free_q.pop())
            else:
                out.append(self.next_q)
                self.next_q += 1
        if name is not None:
            self.reg_order.append((name, out))
        return out

    def free(self, items) -> None:
        # Either qubit list/int or classical bit id
        pass

    def free_qubit(self, q: int) -> None:
        self.free_q.append(q)

    def alloc_bit(self) -> int:
        if self.free_b:
            return self.free_b.pop()
        b = self.next_b
        self.next_b += 1
        return b

    def free_bit(self, b: int) -> None:
        self.free_b.append(b)

    def cx(self, c: int, t: int) -> None:
        self.lines.append(f"CX q{c} q{t}")

    def x(self, t: int) -> None:
        self.lines.append(f"X q{t}")

    def ccx(self, c1: int, c2: int, t: int) -> None:
        self.lines.append(f"CCX q{c1} q{c2} q{t}")

    def init_and(self, c1: int, c2: int, t: int) -> None:
        self.lines.append(f"CCX q{c1} q{c2} q{t}")

    def hmr(self, q: int, bit: int) -> None:
        self.lines.append(f"HMR q{q} b{bit}")

    def z_if(self, q: int, bit: int) -> None:
        self.lines.append(f"Z q{q} if b{bit}")

    def cz_if(self, c1: int, c2: int, bit: int) -> None:
        self.lines.append(f"CZ q{c1} q{c2} if b{bit}")

    def finish_circuit(self) -> km.Circuit:
        hdr: list[str] = []
        for idx, (rname, qids) in enumerate(self.reg_order):
            for q in qids:
                hdr.append(f"APPEND_TO_REGISTER q{q} r{idx}")
            hdr.append(f'REGISTER r{idx} "{rname}"')
        return km.Circuit("\n".join(hdr + self.lines))


def compile_single_circuit(
    diffs_bitmasks: list[int],
    n_sel: int,
    J: int,
    brot: int,
    s_low: int = 4,
) -> tuple[km.Circuit, dict]:
    """Compile |a, z> -> |a, z ^ D_k(a)> for diffs_bitmasks of length <= 2^n_sel."""
    assert s_low == 4
    n_high = n_sel - s_low
    A_len = len(diffs_bitmasks)
    nb = J * brot

    # Pad diffs_bitmasks to multiple of 16
    H_active = (A_len + 15) // 16
    rows16 = diffs_bitmasks + [0] * (H_active * 16 - A_len)

    # Pre-analyze each high block H in 0 .. H_active - 1.
    # For each block, pick minimum CCX between:
    #   (A) pure 16-row RREF (const=1 terms apply via direct leaf CNOTs -> 0 CCX; non-1 terms -> 1 CCX each)
    #   (B) split constant base b_0 via direct leaf CNOTs (0 CCX) + 15-row RREF of (sub_rows[1:] ^ b_0)
    blocks = []  # (H, direct_const_mask, list_of_(basis_mask, anf))
    needed_low_subsets = set()
    for H in range(H_active):
        sub_rows = rows16[16 * H : 16 * (H + 1)]
        if not any(sub_rows):
            continue
        # Option A: M_16 RREF
        ob_A, rc_A = gf2_rref_rows(sub_rows)
        anfs_A = [mobius_anf_16(sum(((rc_A[v] >> bi) & 1) << v for v in range(16))) for bi in range(len(ob_A))]
        direct_A = 0
        terms_A = []
        for bm, anf in zip(ob_A, anfs_A):
            if bm == 0 or anf == 0:
                continue
            if anf == 1:
                direct_A ^= bm
            else:
                terms_A.append((bm, anf))

        # Option B: subtract b0 = sub_rows[0] directly, RREF on 15 diffs
        b0 = sub_rows[0]
        diffs15 = [sub_rows[v] ^ b0 for v in range(1, 16)]
        ob_B, rc_B = gf2_rref_rows(diffs15)
        terms_B = []
        for bi, bm in enumerate(ob_B):
            if bm == 0:
                continue
            tt16 = sum((((rc_B[v - 1] >> bi) & 1) << v) for v in range(1, 16))
            anf = mobius_anf_16(tt16)
            if anf != 0:
                terms_B.append((bm, anf))

        direct_mask, terms = (direct_A, terms_A) if len(terms_A) <= len(terms_B) else (b0, terms_B)
        for _, anf in terms:
            for S in range(16):
                if ((anf >> S) & 1) and S.bit_count() >= 2:
                    needed_low_subsets.add(S)
        blocks.append((H, direct_mask, terms))

    sched = low4_anf_monomial_schedule()
    closure = set(needed_low_subsets)
    for S, (pa, pb) in reversed(sched):
        if S in closure and pa.bit_count() >= 2:
            closure.add(pa)
    active_sched = [(S, pair) for S, pair in sched if S in closure]

    b = _KMXBuilder()
    sel = b.alloc_qubits(n_sel, "selection")
    word_regs = [b.alloc_qubits(brot, f"word_{j}") for j in range(J)]
    out_wires = [q for reg in word_regs for q in reg]

    low_wire: dict[int, int] = {1 << i: sel[i] for i in range(s_low)}
    low_hmr_info = []
    for S, (pa, pb) in active_sched:
        qa = low_wire[pa]
        qb = low_wire[pb]
        qt = b.alloc_qubits(1)[0]
        b.init_and(qa, qb, qt)
        low_wire[S] = qt
        low_hmr_info.append((S, qt, qa, qb))

    scratch_low = b.alloc_qubits(1)[0]
    active_map = {H: (direct_mask, terms) for H, direct_mask, terms in blocks}

    def emit_leaf(leaf_q: int, direct_mask: int, terms: list[tuple[int, int]]) -> None:
        if direct_mask:
            for idx in range(nb):
                if (direct_mask >> idx) & 1:
                    b.cx(leaf_q, out_wires[idx])
        for basis_mask, anf in terms:
            targets = [out_wires[idx] for idx in range(nb) if (basis_mask >> idx) & 1]
            if not targets:
                continue
            if anf == 1:
                for tq in targets:
                    b.cx(leaf_q, tq)
                continue
            is_single_pos = (anf & 1) == 0 and (anf & (anf - 1)) == 0
            if is_single_pos:
                only_S = anf.bit_length() - 1
                ctrl_q = low_wire[only_S]
                piv = targets[0]
                for tq in targets[1:]:
                    b.cx(piv, tq)
                b.ccx(leaf_q, ctrl_q, piv)
                for tq in targets[1:]:
                    b.cx(piv, tq)
            else:
                const_1 = bool(anf & 1)
                vars_S = [S for S in range(1, 16) if (anf >> S) & 1]
                for S in vars_S:
                    b.cx(low_wire[S], scratch_low)
                if const_1:
                    b.x(scratch_low)
                piv = targets[0]
                for tq in targets[1:]:
                    b.cx(piv, tq)
                b.ccx(leaf_q, scratch_low, piv)
                for tq in targets[1:]:
                    b.cx(piv, tq)
                if const_1:
                    b.x(scratch_low)
                for S in reversed(vars_S):
                    b.cx(low_wire[S], scratch_low)

    def has_any_block(prefix: int, bits_done: int) -> bool:
        shift = n_high - bits_done
        lo = prefix << shift
        hi = lo + (1 << shift)
        return any(lo <= H < hi for H in active_map)

    def walk_high(parent_q: int | None, prefix: int, bits_done: int) -> None:
        if bits_done == n_high:
            if prefix in active_map:
                assert parent_q is not None
                direct_mask, terms = active_map[prefix]
                emit_leaf(parent_q, direct_mask, terms)
            return

        bit_idx = s_low + (n_high - 1 - bits_done)
        x_q = sel[bit_idx]
        p0 = prefix << 1
        p1 = p0 | 1
        has0 = has_any_block(p0, bits_done + 1)
        has1 = has_any_block(p1, bits_done + 1)
        if not has0 and not has1:
            return

        if parent_q is None:
            if has1:
                walk_high(x_q, p1, bits_done + 1)
            if has0:
                b.x(x_q)
                walk_high(x_q, p0, bits_done + 1)
                b.x(x_q)
            return

        if has1 and has0:
            child = b.alloc_qubits(1)[0]
            b.init_and(parent_q, x_q, child)
            walk_high(child, p1, bits_done + 1)
            b.cx(parent_q, child)
            walk_high(child, p0, bits_done + 1)
            b.cx(parent_q, child)
            m = b.alloc_bit()
            b.hmr(child, m)
            b.cz_if(parent_q, x_q, m)
            b.free_bit(m)
            b.free_qubit(child)
        elif has1:
            child = b.alloc_qubits(1)[0]
            b.init_and(parent_q, x_q, child)
            walk_high(child, p1, bits_done + 1)
            m = b.alloc_bit()
            b.hmr(child, m)
            b.cz_if(parent_q, x_q, m)
            b.free_bit(m)
            b.free_qubit(child)
        else:
            child = b.alloc_qubits(1)[0]
            b.x(x_q)
            b.init_and(parent_q, x_q, child)
            b.x(x_q)
            walk_high(child, p0, bits_done + 1)
            m = b.alloc_bit()
            b.hmr(child, m)
            b.z_if(parent_q, m)
            b.cz_if(parent_q, x_q, m)
            b.free_bit(m)
            b.free_qubit(child)

    walk_high(None, 0, 0)
    b.free_qubit(scratch_low)

    for S, qt, qa, qb in reversed(low_hmr_info):
        m = b.alloc_bit()
        b.hmr(qt, m)
        b.cz_if(qa, qb, m)
        b.free_bit(m)
        b.free_qubit(qt)

    c = b.finish_circuit()
    stats = {
        "num_qubits": int(c.num_qubits),
        "static_toffoli_like": int(c.operation_statistics().num_toffoli_like),
        "low_cache_ccx": len(active_sched),
        "high_blocks": len(blocks),
        "sum_rank": sum(len(terms) for _, _, terms in blocks),
    }
    return c, stats


def compile_angle_family(
    angle_words: np.ndarray,
    J: int,
    brot: int,
    out_dir: Path | None = None,
    fmt: str = "kmb",
) -> tuple[tuple[km.Circuit, ...], dict]:
    """Compile complete angle_k_0 .. angle_k_{K-1} family for arbitrary (A, num_angles, J, brot)."""
    A_len, num_angles = angle_words.shape
    n_sel = (A_len - 1).bit_length()
    K = math.ceil(num_angles / J)
    padded_cols = K * J
    W_pad = np.zeros((A_len, padded_cols), dtype=np.int64)
    W_pad[:, :num_angles] = angle_words

    circuits = []
    per_k_stats = []
    prev_batch = np.zeros((A_len, J), dtype=np.int64)
    for k in range(K):
        cur_batch = W_pad[:, k * J : (k + 1) * J]
        diff = np.bitwise_xor(prev_batch, cur_batch)
        # Pack J words of width brot into little-endian integer bitmasks
        diffs_bitmasks = []
        for a in range(A_len):
            val = 0
            for j in range(J):
                val |= int(diff[a, j]) << (j * brot)
            diffs_bitmasks.append(val)
        circ, st = compile_single_circuit(diffs_bitmasks, n_sel=n_sel, J=J, brot=brot)
        assert circ.num_qubits <= 128, f"Q={circ.num_qubits} > 128 for k={k}"
        circuits.append(circ)
        per_k_stats.append(dict(st, k=k))
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = out_dir / f"angle_k_{k}.{fmt}"
            circ.to_file(out_file, format=fmt)
        prev_batch = cur_batch

    total_static_ccx = sum(s["static_toffoli_like"] for s in per_k_stats)
    max_q = max(s["num_qubits"] for s in per_k_stats)
    return tuple(circuits), {
        "A": A_len,
        "n_sel": n_sel,
        "J": J,
        "brot": brot,
        "K": K,
        "max_qubits": max_q,
        "total_static_ccx_per_pass": total_static_ccx,
        "total_static_ccx_both_passes": 2 * total_static_ccx,
        "per_k": per_k_stats,
    }

import json
import time
import numpy as np
from dfthcsos.scoreinfra.circuits import recover_words_from_circuits
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

OUT = Path("/kaggle/working")


def run_bench():
    t0 = time.time()
    rng = np.random.default_rng(20261206)
    configs = [
        (16, 47, 28, 7, [5, 8, 10, 13, 15]),
        (12, 63, 38, 7, [5, 13, 15]),
        (15, 63, 32, 7, [5, 13]),
    ]
    results = []
    for R, B, C, brot, Js in configs:
        A = 76 + R * B
        ang = rng.integers(0, 1 << brot, size=(A, 75), dtype=np.int64)
        ang[:, 30:] = rng.choice([0, 1, 63, 64, 65, 127], size=(A, 45), p=[0.4, 0.1, 0.1, 0.2, 0.1, 0.1])
        sf = SpinFreeData_V1(R=R, B=B, C=C, N=76, chi=10, beta=brot, optimize_qubits=True)
        qo, qi = sf.outer_state_prep_qubit_cost(), sf.inner_state_prep_qubit_cost()
        t_heur = sf.outer_state_prep() + sf.inner_state_prep() + sf.givens_rotations()
        for J in Js:
            t_start = time.time()
            run_dir = OUT / f"test_R{R}_B{B}_J{J}"
            circs, st = compile_angle_family(ang, J=J, brot=brot, out_dir=run_dir, fmt="kmb")
            rec_words, layout, toff_both = recover_words_from_circuits(
                circs, num_vectors=A, num_angles=75, shots_per_address=8, seed=12345
            )
            assert np.array_equal(rec_words, ang), f"Mismatch in recovered words for R={R},B={B},J={J}!"
            q_tot = qo["persistent"] + qi["persistent"] + J * brot + max(qo["temporary"], qi["temporary"], st["max_qubits"] - (st["n_sel"] + J * brot))
            t_tot = t_heur + toff_both
            proj_cost = 46.8616 * t_tot * q_tot
            row = {
                "R": R, "B": B, "C": C, "A": A, "brot": brot, "J": J, "K": st["K"],
                "angle_max_q": st["max_qubits"],
                "toff_both_passes": toff_both,
                "toff_per_pass": toff_both / 2.0,
                "Q_tot": q_tot, "T_tot": t_tot, "proj_cost_M": proj_cost / 1e6,
                "elapsed_s": time.time() - t_start,
            }
            results.append(row)
            print(f"[PASS] R={R} B={B} C={C} J={J:2d} (K={st['K']:2d}) | angQ={st['max_qubits']:3d} | G_pass={toff_both/2:6.1f} | Q={q_tot} T={t_tot:.0f} -> {proj_cost/1e6:.2f}M ({row['elapsed_s']:.1f}s)", flush=True)

    (OUT / "compiler_bench.json").write_text(json.dumps({"results": results, "total_s": time.time() - t0}, indent=2), encoding="utf-8")
    print(f"ALL BENCHMARKS PASSED in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    run_bench()
