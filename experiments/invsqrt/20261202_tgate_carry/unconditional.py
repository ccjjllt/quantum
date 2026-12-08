"""Find phase-only effects of dropping one unguarded CCX along affine dataflow."""
from semantics import parse, source_lines


def scan(lines):
    ops=[parse(line) for line in lines]
    stack=[]
    guards=[]
    for op,a,b in ops:
        guards.append(bool(stack) or b is not None)
        if op=="PUSH_CONDITION":
            stack.append(b)
        elif op=="POP_CONDITION":
            stack.pop()
    count=0
    erased=[]
    for pc,(op,args,_) in enumerate(ops):
        if op!="CCX" or guards[pc]:
            continue
        count+=1
        # If the CCX is deleted, each flagged wire differs by its control
        # product. Stop when an operation needs a more general difference.
        effect={args[2]}
        angles=[]
        for j in range(pc+1,len(ops)):
            gate,a,_=ops[j]
            if gate=="CCX" and effect.intersection(a[:2]):
                break
            if gate=="CX" and a[0] in effect:
                if guards[j]:
                    break
                effect.symmetric_difference_update([a[1]])
            if gate in {"SWAP","CSWAP"} and effect.intersection(a):
                if gate=="CSWAP" or guards[j]:
                    break
                if (a[0] in effect)!=(a[1] in effect):
                    effect.symmetric_difference_update(a)
            if gate=="Z_POW" and a[0] in effect:
                angles.append(a[1])
            if gate=="HMR" and a[0] in effect:
                if guards[j]:
                    break
                effect.remove(a[0])
            if not effect:
                erased.append((pc,angles))
                break
    assert count==1200
    assert all(any(x.denominator!=1 for x in angles) for _,angles in erased)
    print(f"{count} unguarded CCXs, {len(erased)} affine difference cones fully reset; "
          "each such cone changes at least one non-eighth-turn rotation predicate.")


if __name__=="__main__":
    scan(source_lines())
