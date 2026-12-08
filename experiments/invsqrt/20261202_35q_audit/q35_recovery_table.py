"""All legal inputs and every HMR history for the q35 recovery table at PC 20515.

At an enabled HMR the computational data resets to zero and its classical
output is a fresh Boolean variable. The shared BDD evaluator applies all
guarded classical updates and quantum data permutations literally and
requires every final data-plane node to be a leaf (transcript independent).
Diagonal phases have no effect on this register-recovery certificate.
"""
import json
from hashlib import sha256

from inverse_rows import SOURCE, SHA, WORKTREE, proof
from inverse_reachability import parse, state

TABLE = WORKTREE / "artifacts/20261201_breakthrough/retire_probe_v1/retire_probe_specs.json"
SUPPORT = [15, 16, 17, 18, 19, 20, 21, 30]
LAST_INPUT = 3133452
CUT = 20515
WIDTH = 14


def main():
    raw = SOURCE.read_bytes()
    assert sha256(raw).hexdigest() == SHA
    lines = raw.decode("ascii").splitlines()
    assert lines[12088] == "X q35" and lines[CUT] == "CX q35 q30"
    assert not any("q35" in line.split() for line in lines[12089:CUT])
    # Source-only proof of the three entry zeros. Follow each physical wire
    # backwards through any unconditional SWAP, stopping at its last reset.
    depth = 0
    depth_at = []
    for line in lines[:12089]:
        depth_at.append(depth)
        depth += int(line.startswith("PUSH_CONDITION")) - int(line == "POP_CONDITION")
    for index, expected_reset in ((22, 12072), (27, 12048), (34, 12080)):
        wire = f"q{index}"
        for pc in reversed(range(12089)):
            op, *args = lines[pc].partition(" if ")[0].split()
            if op == "SWAP" and wire in args:
                assert depth_at[pc] == 0 and " if " not in lines[pc]
                wire = next(x for x in args if x != wire)
            elif op == "HMR" and args[0] == wire:
                assert pc == expected_reset and depth_at[pc] == 0 and " if " not in lines[pc]
                break
            else:
                assert not (op in ("X", "CX", "CCX") and args[-1] == wire)
                assert not (op == "CSWAP" and wire in args[-2:])
        else:
            raise ValueError(f"Missing last reset for q{index}")
    print("PC 12089: last unconditional resets prove q22 = q27 = q34 = zero.")
    operators = {line.split()[0] for line in lines[:CUT]}
    diag = {"REGISTER", "APPEND_TO_REGISTER", "Z", "CZ", "CCZ", "Z_POW", "NEG"}
    data = {"PUSH_CONDITION", "POP_CONDITION", "HMR", "BIT_INVERT", "BIT_STORE0",
            "X", "CX", "CCX", "CSWAP", "SWAP"}
    assert operators <= diag | data
    ops = parse(lines[:CUT])
    assert len(ops) == sum(line.split()[0] in data for line in lines[:CUT])
    spec = json.loads(TABLE.read_text())["q35_at_20559"]
    assert spec["support"] == SUPPORT
    care = dict(zip(spec["uk"], spec["ut"], strict=True))
    assert len(care) == len(spec["uk"]) == 191
    full, lower_bits = proof.basis(WIDTH)
    seen = {}
    legal_inputs = 0
    for high in range((LAST_INPUT >> WIDTH)+1):
        planes = lower_bits + [full if high >> i & 1 else 0 for i in range(22-WIDTH)]
        wires = state(ops, planes, full)
        assert not (wires[22] | wires[27] | wires[34])
        active = full
        if high == 0:
            active ^= 1
        if high == LAST_INPUT >> WIDTH:
            active &= (1 << ((LAST_INPUT % (1 << WIDTH)) + 1)) - 1
        legal_inputs += active.bit_count()
        parts = [(0, active)]
        for bit, wire in enumerate(SUPPORT):
            parts = [(key | value << bit, mask) for key, part in parts
                     for value, mask in ((0, part & ~wires[wire]), (1, part & wires[wire]))
                     if mask]
        for key, mask in parts:
            value = wires[35] & mask
            assert value in (0, mask) and int(value == mask) == care[key]
            seen[key] = int(value == mask)
    assert seen == care and legal_inputs == LAST_INPUT
    print(f"PC {CUT}: {legal_inputs:,} legal inputs; all HMR histories; "
          f"{len(seen)} care keys verified; q22 = q27 = q34 = zero.")
    print("q35 is untouched in [12089,20515).")


if __name__ == "__main__":
    main()
