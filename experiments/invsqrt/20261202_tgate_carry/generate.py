"""Build and check the 36-qubit m565625 phase-gadget rewrite with Python 3.12."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
from phase_leaves import edits
from semantics import ROOT, SOURCE, compare, expected_cost, source_lines

DEST = ROOT / "artifacts/20261202_tgate_carry/invsqrt_phase_leaves.kmx"


def build(lines):
    replacements = edits(lines)
    # b2124 is read but never written anywhere in this parent. Unset bits
    # read as zero, including when used in a PUSH condition.
    assert [i for i,l in enumerate(lines) if "b2124" in l.split()] == [11236,11246,21249]
    assert lines[11236]=="CCX q28 q20 q19 if b2124"
    assert lines[11246:11249]==["PUSH_CONDITION if b2124","CZ q28 q20 if b1717","POP_CONDITION"]
    assert lines[21249]=="CCZ q21 q19 q18 if b2124"
    for i in (11236,11246,11247,11248,21249):
        assert i not in replacements
        replacements[i]=[]
    result = [s for i,l in enumerate(lines) for s in replacements.get(i,[l])]
    return result


def main():
    parent=source_lines()
    candidate=build(parent)
    before=expected_cost(parent)
    after=expected_cost(candidate)
    assert before==after
    assert parent[:23]==candidate[:23]
    assert max(int(a[1:]) for l in candidate for a in l.split() if a.startswith('q'))==35
    compare(parent,candidate)
    # Independent coin-by-ID coupling also compares every retained classical
    # bit, including private guard storage, on a mixed 1,024-lane corpus.
    from random import Random
    from semantics import run
    rng=Random(2600100)
    inputs=list(range(1,129))+[rng.randrange(1,3133453) for _ in range(896)]
    def coins(h, occurrence):
        return Random(h+65536*occurrence).getrandbits(len(inputs))
    u=run(parent,inputs,coins)
    v=run(candidate,inputs,coins)
    assert u[:3]==v[:3]
    retained={int(t[1:]) for l in candidate for t in l.split() if t.startswith('b')}
    assert all(u[3].get(h,0)==v[3].get(h,0) for h in retained)
    body=("\n".join(candidate)+"\n").encode("ascii")
    assert DEST.resolve()!=SOURCE.resolve() and not DEST.is_symlink()
    DEST.parent.mkdir(parents=True,exist_ok=True)
    if DEST.exists():
        if DEST.read_bytes()!=body:
            raise FileExistsError(f"Different candidate already exists at {DEST}")
    else:
        with DEST.open("xb") as f:
            f.write(body)
    assert DEST.read_bytes()==body
    counts=[Counter(l.split()[0] for l in rows) for rows in (parent,candidate)]
    print("Static deltas:",{op:counts[1][op]-counts[0][op] for op in ('CCX','CCZ','HMR')})
    print("Expected Toffoli-like, T, generic rotations:",after["CCX"],after["T"],after["rotation"])
    print("Projected 36Q cost: 59955.60")
    print(len(candidate),"lines;",sha256(body).hexdigest(),DEST)


if __name__=="__main__":
    main()
