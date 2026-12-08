"""Exact certificates for diagonal corrections on the unchanged basis-value path."""
from phaser_d import parse, read_parent


def basis(columns):
    table = {}
    for v in columns:
        while v:
            j = v.bit_length()
            if j not in table:
                table[j] = v
                break
            v ^= table[j]
    return list(table.values())


def witness(lines, samples, coin, start, end, target_pc):
    count = len(samples)
    one = (1<<count)-1
    q = [sum((x>>j&1)<<k for k,x in enumerate(samples)) for j in range(22)] + [0]*14
    bits = {}
    stack = [one]
    observed = {one}
    target = None
    for i,line in enumerate(lines[:end]):
        op,w,b,guard,_ = parse(line)
        if i >= start:
            observed.update(q)
        on = stack[-1] & (one if guard is None else bits.get(guard,0))
        if i == target_pc:
            assert op == "CCZ" and on == one
            target = q[w[0]] & q[w[1]] & q[w[2]]
        if op == "PUSH_CONDITION":
            stack.append(on)
        elif op == "POP_CONDITION":
            stack.pop()
        elif op == "BIT_INVERT":
            bits[b] = bits.get(b,0) ^ on
        elif op == "BIT_STORE0":
            bits[b] = bits.get(b,0) & ~on
        elif op == "HMR":
            bits[b] = (bits.get(b,0) & ~on) | (on if b==coin else 0)
            q[w[0]] &= ~on
        elif op in {"SWAP","CSWAP"}:
            a,c = w[-2:]
            v = (q[a]^q[c]) & on
            if op == "CSWAP":
                v &= q[w[0]]
            q[a] ^= v
            q[c] ^= v
        elif op == "CCX":
            q[w[2]] ^= on & q[w[0]] & q[w[1]]
        elif op == "CX":
            q[w[1]] ^= on & q[w[0]]
        elif op == "X":
            q[w[0]] ^= on
    if end == len(lines):
        observed.update(q)
    linear = basis(observed)
    quadratic = basis(x&y for i,x in enumerate(linear) for y in linear[i:])
    return target,linear,(len(linear),len(quadratic),len(basis(quadratic+[target])))


def main():
    lines = read_parent()
    for samples,coin,lo,hi,target_pc,expected in [
        (range(1,16385),520,11436,12100,11450,(71,2024,2025)),
        (range(1,2049),534,12017,12650,12022,(58,1569,1570)),
        ([65536,81920,163840,180224,98304,114688,131072,147456],
         2334,33827,len(lines),33833,(4,7,8)),
    ]:
        target,linear,dims = witness(lines,samples,coin,lo,hi,target_pc)
        print(target_pc,dims)
        assert dims == expected
        if coin == 2334:
            assert target == 0x40
            assert len({tuple(v>>i&1 for v in linear) for i in range(8)}) == 8


if __name__ == "__main__":
    main()
