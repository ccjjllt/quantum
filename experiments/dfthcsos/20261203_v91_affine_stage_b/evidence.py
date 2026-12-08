"""Certify a cheaper V91 loader family on its reachable addresses and HMR branches."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import kickmix as km
import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _family_format(directory):
    files = {p.name for p in directory.glob("angle_k_*") if p.suffix in (".kmb", ".kmx")}
    for fmt in ("kmb", "kmx"):
        if files == {f"angle_k_{k}.{fmt}" for k in range(15)}:
            return fmt
    raise ValueError("source must contain exactly 15 contiguous loaders in a single format")


def _program(circuit):
    """Only the V91 gate set is certified. All measurement controls are phase-only."""
    data = circuit.register_data
    names = ["selection", *(f"word_{i}" for i in range(5))]
    require(all(key in data for key in names), "missing public register")
    require({k for k in data if k.startswith("word_") and k[5:].isdigit()} == set(names[1:]),
            "unexpected word registers")
    layout = []
    for name, width in zip(names, (11, 7, 7, 7, 7, 7), strict=True):
        reg = data[name]
        require(len(reg) == width and all(isinstance(q, km.q) for q in reg),
                f"invalid public register {name}")
        layout.extend(q.id for q in reg)
    require(len(set(layout)) == 46, "overlapping public qubits")
    require(circuit.num_qubits <= 128, f"ANGLE uses {circuit.num_qubits} qubits")
    counts = Counter()
    ops = []
    arities = {"X": 1, "CX": 2, "CCX": 3, "SWAP": 2, "Z": 1, "CZ": 2, "HMR": 1}
    for line in str(circuit).splitlines():
        fields = line.split()
        if not fields or fields[0] in {"REGISTER", "APPEND_TO_REGISTER"}:
            continue
        gate, *args = fields
        require(gate in arities, f"unsupported gate {gate}")
        bit = None
        if gate == "HMR":
            require(len(args) == 2, "unsupported HMR")
            bit = args.pop()
        elif "if" in args:
            require(gate in {"Z", "CZ"} and args[-2] == "if", "unsupported classical control")
            bit = args[-1]
            args = args[:-2]
        require(bit is None or (bit.startswith("b") and bit[1:].isdigit()),
                f"invalid classical bit in {line}")
        require(len(args) == arities[gate] and all(s.startswith("q") and s[1:].isdigit() for s in args),
                f"invalid qubit operands in {line}")
        wires = tuple(int(s[1:]) for s in args)
        require(len(set(wires)) == len(wires), f"aliased gate operands in {line}")
        counts[gate] += 1
        ops.append((gate, wires, bit))
    return tuple(layout), circuit.num_qubits, ops, counts


def _run(program, incoming, address_cols, ones):
    layout, n, ops, _ = program
    values = [0] * n
    for q, value in zip(layout, (*address_cols, *incoming), strict=True):
        values[q] = value
    # Each HMR creates a fresh binary outcome. Values are independent of all outcomes.
    # Its coefficient in the accumulated phase must vanish before reuse of that bit.
    debt = {None: 0}
    for gate, qs, bit in ops:
        a = qs[0]
        if gate == "HMR":
            require(debt.get(bit, 0) == 0, f"uncorrected phase before overwriting {bit}")
            debt[bit] = values[a]
            values[a] = 0
        elif gate in ("Z", "CZ"):
            require(bit in debt, f"phase controlled by unassigned {bit}")
            phase = values[a] if gate == "Z" else values[a] & values[qs[1]]
            debt[bit] ^= phase
        elif gate == "CCX":
            values[qs[2]] ^= values[a] & values[qs[1]]
        elif gate == "CX":
            values[qs[1]] ^= values[a]
        elif gate == "X":
            values[a] ^= ones
        else:  # SWAP
            b = qs[1]
            values[a], values[b] = values[b], values[a]
    require(not any(debt.values()), "nonzero final phase coefficient on reachable addresses")
    require(all(values[q] == val for q, val in zip(layout[:11], address_cols, strict=True)),
            "selection changed")
    require(not any(values[q] for q in set(range(n)) - set(layout)), "workspace not cleared")
    return tuple(values[q] for q in layout[11:])


def _bits(column):
    return int.from_bytes(np.packbits(column, bitorder="little").tobytes(), "little")


def _unpack(columns, n):
    words = np.zeros((n, 5), dtype=np.int64)
    for q, value in enumerate(columns):
        raw = value.to_bytes((n + 7) // 8, "little")
        bits = np.unpackbits(np.frombuffer(raw, np.uint8), count=n, bitorder="little")
        words[:, q // 7] |= bits.astype(np.int64) << (q % 7)
    return words


def _geometry(words, edges):
    """Exact mathematical input support, plus float64 vectors in official operation order."""
    support = np.zeros((len(words), 76), dtype=bool)
    support[:, 0] = True
    dead = np.zeros(words.shape, dtype=bool)
    u = support.astype(np.float64)
    visited = {0}
    for i, (parent, child) in enumerate(edges):
        require(parent in visited and child not in visited and 0 <= child < 76, "invalid Givens tree")
        visited.add(child)
        entering = support[:, parent].copy()
        w = words[:, i]
        dead[:, i] = ~entering
        support[:, parent] = entering & (w % 64 != 32)
        support[:, child] = entering & (w % 64 != 0)
        theta = np.pi * (w / 64)
        c, s = np.cos(theta), np.sin(theta)
        up, uc = u[:, parent].copy(), u[:, child].copy()
        u[:, parent] = c * up - s * uc
        u[:, child] = s * up + c * uc
    return dead, u


def _digest(path):
    return sha256(path.read_bytes()).hexdigest()


def accept_candidate(family_dir, slot, kmx_text, dead_mask_path, out_dir, *, companions=None):
    """Persist only an accepted integrated family. Raises ValueError upon certificate failure.

    family_dir contains submission.npz and 15 contiguous loaders of one format.
    companions maps optional additional slot numbers to replacement KMX text.
    An accepted result returns the same dict as out_dir/evidence.json.
    """
    source = Path(family_dir).resolve()
    dest = Path(out_dir).resolve()
    if dest.exists():
        raise FileExistsError(dest)
    require(source not in dest.parents and source != dest, "output inside source family")
    changes = dict(companions or {})
    require(slot not in changes, "duplicate primary and companion slot")
    changes[slot] = kmx_text
    require(all(isinstance(k, int) and 0 <= k < 15 for k in changes), "invalid loader index")
    fmt = _family_format(source)
    source_npz = source / "submission.npz"
    with np.load(source_npz, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    frozen = arrays["angle_words"]
    edges = arrays["tree_edges"]
    require(frozen.shape == (1219, 75) and np.issubdtype(frozen.dtype, np.integer)
            and np.all((frozen >= 0) & (frozen < 128)), "invalid V91 word oracle")
    require(edges.shape == (75, 2) and np.issubdtype(edges.dtype, np.integer), "invalid tree edges")
    provided = np.load(dead_mask_path, allow_pickle=False)
    require(provided.shape == frozen.shape and provided.dtype == np.bool_, "invalid dead mask")
    geometric_dead, base_u = _geometry(frozen, edges)
    allowed = geometric_dead & provided
    n = len(frozen)
    ones = (1 << n) - 1
    addresses = np.arange(n)
    address_cols = tuple(_bits((addresses >> i) & 1) for i in range(11))
    old_base = old_actual = (0,) * 35
    result = frozen.copy()
    public = None
    costs, source_hashes = [], {}
    replacements = {k: km.Circuit(text) for k, text in changes.items()}
    for k in range(15):
        name = f"angle_k_{k}.{fmt}"
        source_hashes[name] = _digest(source / name)
        base = _program(km.Circuit.from_file(str(source / name), format=fmt))
        if public is None:
            public = base[0]
        require(base[0] == public, f"k{k} source public register mismatch")
        expected = tuple(_bits((frozen[:, 5*k+j] >> i) & 1) for j in range(5) for i in range(7))
        require(_run(base, old_base, address_cols, ones) == expected, f"k{k} source/NPZ mismatch")
        require(_run(base, expected, address_cols, ones) == old_base, f"k{k} source inverse mismatch")
        new = _program(replacements[k]) if k in changes else base
        require(new[0] == public, f"k{k} replacement public register mismatch")
        if k in changes or old_actual != old_base:
            actual = _run(new, old_actual, address_cols, ones)
            require(_run(new, actual, address_cols, ones) == old_actual, f"k{k} inverse mismatch")
            result[:, 5*k:5*k+5] = _unpack(actual, n)
        else:
            actual = expected
        old_base, old_actual = expected, actual
        costs.append({"slot": k, "source_ccx": base[3]["CCX"], "candidate_ccx": new[3]["CCX"],
                      "source_qubits": base[1], "candidate_qubits": new[1]})
    changed = result != frozen
    invalid = changed & ~allowed
    if invalid.any():
        a, j = np.argwhere(invalid)[0]
        raise ValueError(f"{int(invalid.sum())} changes outside allowed dead cells; first address {a}, col {j}")
    new_dead, new_u = _geometry(result, edges)
    require(np.array_equal(geometric_dead, new_dead), "geometric support changed")
    max_u_diff = float(np.max(np.abs(base_u - new_u)))
    require(max_u_diff <= 1e-12, f"float64 vector deviation {max_u_diff}")
    before = sum(row["source_ccx"] for row in costs)
    after = sum(row["candidate_ccx"] for row in costs)
    require(after < before, f"no net Toffoli saving: {before} -> {after}")

    evidence = {
        "validation": "exact bitset on every reachable address and measurement branch; all 15 forward and inverse transitions",
        "official_verification": "not run by this script",
        "source_npz_sha256": _digest(source_npz), "source_loader_sha256": source_hashes,
        "mask_sha256": _digest(Path(dead_mask_path)),
        "source_ccx_per_pass": before, "candidate_ccx_per_pass": after,
        "toffolis_saved_per_pass": before-after, "toffolis_saved_forward_and_reverse": 2*(before-after),
        "source_peak_loader_qubits": max(row["source_qubits"] for row in costs),
        "candidate_peak_loader_qubits": max(row["candidate_qubits"] for row in costs),
        "replaced_slots": sorted(changes), "costs": costs,
        "addresses": n, "rotation_words": int(frozen.size),
        "geometric_dead_words": int(geometric_dead.sum()), "allowed_dead_words": int(allowed.sum()),
        "changed_words": int(changed.sum()), "changed_live_words": 0,
        "changed_words_by_slot": changed.reshape(n, 15, 5).sum(axis=(0, 2)).tolist(),
        "max_abs_float64_u_difference": max_u_diff,
        "output_format": fmt,
    }
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(prefix=".chem-candidate-", dir=dest.parent) as temp:
        ready = Path(temp) / "ready"
        full = ready / "dfthcsos"
        shutil.copytree(source, full)
        for k, text in changes.items():
            kmx = ready / f"angle_k_{k}.kmx"
            kmx.write_text(text, encoding="utf8")
            target = full / f"angle_k_{k}.{fmt}"
            if fmt == "kmx":
                shutil.copyfile(kmx, target)
            else:
                replacements[k].to_file(str(target), format="kmb")
            roundtrip = km.Circuit.from_file(str(target), format=fmt)
            require(str(roundtrip) == str(replacements[k]), f"k{k} serialized circuit differs")
        arrays["angle_words"] = result
        np.savez(full / "submission.npz", **arrays)
        evidence["candidate_npz_sha256"] = _digest(full / "submission.npz")
        evidence["candidate_loader_sha256"] = {p.name: _digest(full / p.name)
                                                for p in sorted(source.glob(f"angle_k_*.{fmt}"))}
        (ready / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
        dest.mkdir()  # Atomically reserve a fresh destination, including under concurrent calls.
        try:
            ready.rename(dest)
        except BaseException:
            dest.rmdir()
            raise
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("family", type=Path)
    parser.add_argument("slot", type=int)
    parser.add_argument("candidate_kmx", type=Path)
    parser.add_argument("dead_mask", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--companion", type=str, action="append", default=[], metavar="SLOT=FILE")
    args = parser.parse_args()
    others = {}
    for item in args.companion:
        key, path = item.split("=", 1)
        require(int(key) not in others, f"duplicate companion slot {key}")
        others[int(key)] = Path(path).read_text()
    print(json.dumps(accept_candidate(args.family, args.slot, args.candidate_kmx.read_text(),
                                      args.dead_mask, args.out, companions=others), indent=2))
