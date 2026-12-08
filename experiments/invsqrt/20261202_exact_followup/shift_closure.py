"""All hyperplanes between the inverse target span and the near-miss extended span."""
from collections import Counter
from functools import reduce
from operator import xor

from shift_refit import PARTIAL, input_columns
from normalizers import dependencies, echelon, linear_span, rank, reduce_basis


def spaces():
    records = [(e, j, x) for e in range(11)
               for j, x in enumerate(input_columns(e, 0x58d))]
    xs = [sum(((x >> k) & 1) << i for i, (_, _, x) in enumerate(records))
          for k in range(10)]
    ys = [sum(int(j == k) << i for i, (_, j, _) in enumerate(records))
          for k in range(10)]
    controls = linear_span([sum(int(e == k) << i for i, (e, _, _) in enumerate(records))
                            for k in range(11)])
    signals = list(xs)
    for mask, operand in PARTIAL:
        data = reduce(xor, (v for i, v in enumerate(signals) if (operand >> i) & 1), 0)
        signals.append(data & controls[mask])
    ambient = []
    for v in xs + ys + signals[10:]:
        if rank(ambient + [v]) > len(ambient):
            ambient.append(v)
    assert (rank(xs+ys), rank(signals), len(ambient)) == (19, 23, 24)
    return ambient, controls


def audit():
    ambient, controls = spaces()
    size = len(ambient)
    low = (1 << size)-1
    encoded = echelon([(v << size) ^ (1 << i) for i, v in enumerate(ambient)])
    rules = []
    for mask in controls[1:1024]:
        pairs = []
        for i, v in enumerate(ambient):
            remainder = reduce_basis((mask & v) << size, encoded)
            pairs.append((remainder >> size, (1 << i) ^ ((remainder & low) << size)))
        rules.append(list(dependencies(pairs)))
    results = Counter()
    for h in range(1, 32):
        normal = h << 19
        restricted = []
        for rule in rules:
            pairs = [((int((z & normal).bit_count() & 1) << 1) |
                      (((z >> size) & normal).bit_count() & 1), z) for z in rule]
            allowed = list(dependencies(pairs))
            if allowed:
                restricted.append(allowed)
        live = [1 << i for i in reversed(range(10))]
        while True:
            prev = len(live)
            for rule in restricted:
                for image in dependencies((reduce_basis(z & low, live), z >> size)
                                          for z in rule):
                    value = reduce_basis(image, live)
                    if value:
                        live.append(value)
                        live.sort(reverse=True)
            if len(live) == prev:
                break
        results[rank(live + [1 << i for i in range(10, 19)]) - len(live)] += 1
    assert results == {2: 2, 4: 8, 6: 14, 8: 7}
    print("Inverse missing output dimensions and hyperplane counts", sorted(results.items()))


if __name__ == "__main__":
    audit()
