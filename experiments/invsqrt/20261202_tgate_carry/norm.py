"""Local carry-phase obstructions for normalization and the phaser, on m565625.

Run this file with Python 3.12 and -B from the invsqrt worktree. The public
edits function is empty since the inspected replacements give no cost saving.
The proof applies to diagonal rotations on affine wire forms with free
X/CX/SWAP, Z/S/CZ and no additional nonlinear value gates. Gates may move
inside an affine interval. New nonlinear arithmetic or a second, non-affine
cut can escape this obstruction.

On any support, <=3 odd quarter-turn rotations that combine with diagonal
Cliffords to make a pure sign give a quadratic Boolean sign. To see this,
absorb even coefficients into S and allow a constant affine form. Modulo 2,
the XOR of the odd rotation predicates must be zero. With two predicates they
coincide. With three they are A, B and A xor B on the support. Choose signs
+,+,- by absorbing S powers, giving exponent 2AB in units of pi/4. The
Clifford exponents have form 2 sum(s_i L_i) + 4Q for affine L_i and quadratic
Q. Reducing modulo 4 forces AB to equal the parity of the odd L_i. Replacing
AB by that Boolean parity in the integer expression leaves four times a
quadratic (the mod-2 carry of a sum of bits). Thus failure of a quadratic
fit on even a finite subset excludes every such <=3 T solution.

On a full affine cube with nonzero cubic coefficient, seven odd parities are
necessary. Matching the degree-three coefficient modulo eight forces an odd
rotation on the three-variable parity. Matching each degree-two coefficient
modulo four then forces the three pair parities. Matching the linear
coefficients modulo two forces the three singleton parities. Free Clifford
gates do not change these constraints. Independent HMR outcomes can be fixed
in any universal equivalence claim. The sampled phaser transcript activates
the actual gate in each case.
"""

from itertools import combinations
from pathlib import Path
from random import Random
import sys

from semantics import source_lines

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "20261201_breakthrough"))
import build_joint_m428125 as km


def edits(lines):
    return {}


def rank(columns):
    pivots = {}
    for column in columns:
        while column:
            bit = column.bit_length()
            if bit not in pivots:
                pivots[bit] = column
                break
            column ^= pivots[bit]
    return len(pivots)


def state(ops, xs, pc, active_coin=None):
    one = (1 << len(xs)) - 1
    coins = {active_coin: one} if active_coin is not None else {}
    q, _, bits = km.sim_vec(ops, km.xs_to_qvecs(xs), len(xs), coins, stop_ln=pc)
    return q, bits


def cube_certificates(lines, ops):
    affines = {0, 255}
    for basis_column in (170, 204, 240):
        affines.update(v ^ basis_column for v in list(affines))
    for row in range(9):
        pc = 34460 + 11 * row
        low = 2 + 2 * row
        h = 1619 + row
        xs = [1 + (index << low) for index in range(8)]
        q, _ = state(ops, xs, pc)
        gate, wire, coin = lines[pc].split()
        assert gate == "HMR" and coin == f"b{h}"
        assert q[int(wire[1:])] == 1
        q, bits = state(ops, xs, pc + 1, h)
        assert bits[h] == 255 and set(q) <= affines
        q, _ = state(ops, xs, pc + 3, h)
        a, b, _ = (int(v[1:]) for v in lines[pc + 3].split()[1:4])
        control = int(lines[pc + 4].split()[1][1:])
        assert q[a] & q[b] & q[control] == 1
    pc = 33833
    xs = [(1 << 19) + (index << 16) for index in range(8)]
    q, bits = state(ops, xs, pc, 2334)
    assert bits[2334] == 255 and set(q) <= affines
    assert q[18] & q[19] & q[20] == 1
    print("Nine InvNorm rows and b2334 each have an eight-input affine cube "
          "with odd sign parity, requiring seven T gates in an isolated parity rewrite.")


def phaser_certificates(lines, ops):
    rng = Random(31525)
    xs = sorted(set(list(range(1,257)) + [
        rng.randint(1 << (2*j), min(3133452, (4 << (2*j))-1))
        for j in range(4,11) for _ in range(540)]))
    one = (1 << len(xs)) - 1
    for pc, guard, coin in [(10716,474,474), (11450,522,520), (12022,534,534)]:
        q, bits = state(ops, xs, pc, coin)
        assert bits[guard] == one
        a, b, c = [int(v[1:]) for v in lines[pc].split()[1:4]]
        cols = [one] + q + [u & v for u, v in combinations(q, 2)]
        before = rank(cols)
        assert rank(cols + [q[a] & q[b] & q[c]]) == before + 1
        print(f"PC {pc}, active b{guard}, {len(xs)} raw inputs, quadratic rank "
              f"{before} rises to {before+1} with the required sign.")


def inverse_shift_counterexample(lines, ops):
    prior_dir = HERE.parents[2] / "artifacts/20261201_breakthrough"
    original = (prior_dir / "exact_window_reductions/baseline_c04bf1d0.kmx").read_text().splitlines()
    trial = (prior_dir / "invnorm_s15_v1/invsqrt_invnorm_s15_m2.kmx").read_text().splitlines()
    assert original[34815:35374] == lines[33886:34445]
    tail_size = len(original) - 35374
    assert trial[:34815] == original[:34815] and trial[-tail_size:] == original[35374:]
    entry, _ = state(ops, [1], 33886)
    candidate = trial[34815:-tail_size]
    signatures = []
    for seq in [lines[33886:34445], candidate]:
        q, _, _ = km.sim_vec(km.parse_circuit(seq), entry, 1)
        signatures.append(sum((v & 1) << j for j,v in enumerate(q)))
    assert signatures == [0x3bf400001, 0xbf011405]
    repaired = original[35343:35355] + candidate
    q, _, _ = km.sim_vec(km.parse_circuit(repaired), entry, 1)
    corrected_word = sum((v & 1) << j for j,v in enumerate(q))
    assert corrected_word == 0x3bf400414
    print(f"Restoring the missing twelve flag instructions yields {corrected_word:#x}.")
    print("The archived 26-CCX inverse shift at raw x=1, zero transcript, "
          f"gives {signatures[1]:#x}; m565625 requires {signatures[0]:#x} "
          "on the 36 output wires of this slice.")


def archived_core_certificate():
    """Physical transfer on a single lane in coordinates z0..z9.

    Order the ten physical wires from high group to low. For e>0 the
    incoming top normalized bit G is injected through the previously clean
    low wire. Undo its fanout on the other input wires using that wire as
    control, then move it to coordinate z0. The other z_j are the normalized
    payload, in descending significance. The outputs for e=1 are z_j at
    position j. For e=2 the same is true at j+1 for j=0..8. At e=0 output
    maps z_j to position j-1 for j=1..9, with an unconstrained z0 column
    granted to the circuit. These charts grant modifications of the G fanout.

    Let A,B,C be the core maps selected at e=0,1,2. If invertible fixed
    input/output bases repaired the core, independent input columns v_j
    would satisfy A v_(j+1) = B v_j and C v_j = B v_(j+1) for j=0..8.
    Thus C and B A^-1 B agree on nine columns. The rank distances in
    these classes are at least 9,9,8 respectively, from the independent
    ordinary differences e_j+e_(j+1) or e_(j-1)+e_(j+1). With thirteen
    selector bits these distances must all be tight. No bypass from the
    original inputs straight to the outputs is assumed in this core search.
    """
    import ast
    script = HERE.parent / "20261201_breakthrough/build_invnorm_s15.py"
    constants = {}
    for node in ast.parse(script.read_text()).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in {"ORIG_GATES", "ORIG_PRODS"}:
                constants[node.targets[0].id] = ast.literal_eval(node.value)

    def product_column(setting, pos):
        value = 1 << pos
        for j, (_, operand) in enumerate(constants["ORIG_GATES"]):
            if setting >> j & 1 and (value & operand).bit_count() & 1:
                value |= 1 << (10+j)
        return sum(((value & mask).bit_count() & 1) << j
                   for j, mask in enumerate(constants["ORIG_PRODS"]))

    def linear(cols, v):
        result = 0
        while v:
            bit = v & -v
            result ^= cols[bit.bit_length()-1]
            v -= bit
        return result

    def inverse(cols):
        pivots = {}
        for j, v in enumerate(cols):
            coeff = 1 << j
            while v:
                bit = v.bit_length()
                if bit not in pivots:
                    pivots[bit] = v, coeff
                    break
                a,b = pivots[bit]
                v ^= a
                coeff ^= b
        if len(pivots) != 10:
            return None
        result = []
        for j in range(10):
            v, coeff = 1 << j, 0
            while v:
                a,b = pivots[v.bit_length()]
                v ^= a
                coeff ^= b
            result.append(coeff)
        return result

    matrices = [[product_column(setting,j) for j in range(10)]
                for setting in range(8192)]
    invertible = {s: inv for s, mat in enumerate(matrices)
                  if (inv := inverse(mat)) is not None}
    assert len(invertible) == 352
    pairs, triples = 0, 0
    for s0, a_inv in invertible.items():
        for s1 in invertible:
            difference = s0 ^ s1
            if difference.bit_count() != 9:
                continue
            pairs += 1
            b = matrices[s1]
            wanted = [linear(b, linear(a_inv, v)) for v in b]
            differing = [j for j in range(13) if difference >> j & 1]
            for subset in combinations(differing,4):
                flip = (8191 ^ difference) | sum(1 << j for j in subset)
                c = matrices[s0 ^ flip]
                nonzero_columns = {u ^ v for u,v in zip(c,wanted) if u != v}
                assert len(nonzero_columns) >= 2
                triples += 1
    assert (pairs, triples) == (1440,181440)
    print(f"Archived core, arbitrary invertible input/output rebasing. All "
          f"{triples} candidate e=0,1,2 triples fail the rank-one condition.")


if __name__ == "__main__":
    lines = source_lines()
    ops = km.parse_circuit(lines)
    cube_certificates(lines, ops)
    phaser_certificates(lines, ops)
    inverse_shift_counterexample(lines, ops)
    archived_core_certificate()
