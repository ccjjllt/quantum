from recover_products import bits

class Writer:
    def __init__(self, allow_constant_phase=False, batch=5, word_bits=8, address_bits=11):
        self.ops = []
        self.allow_constant_phase = allow_constant_phase
        for j in range(batch + 1):
            wire_ids = range(address_bits) if j == 0 else range(address_bits + word_bits * (j - 1), address_bits + word_bits * j)
            for q in wire_ids:
                self.ops.append(f"APPEND_TO_REGISTER q{q} r{j}")
            name = "selection" if j == 0 else f"word_{j - 1}"
            self.ops.append(f'REGISTER r{j} "{name}"')

    def cx(self, a, b):
        return f"CX q{a} q{b}"

    def toggle(self, form, t):
        if form & 1:
            self.ops.append(f"X q{t}")
        self.ops.extend(self.cx(j, t) for j in bits(form >> 1))

    def factor(self, a, b):
        # Expose two independent affine parities, then return their undo.
        begin = len(self.ops)
        p = next(bits(a >> 1))
        self.toggle(a ^ (2 << p), p)
        if b & (2 << p):
            b ^= a ^ (2 << p)
        q = next(bits((b >> 1) & ~(1 << p)))
        self.toggle(b ^ (2 << q), q)
        return p, q, self.ops[begin:][::-1]

    def product(self, a, b, targets):
        if not targets:
            return
        t, *rest = targets
        fan = [self.cx(t, i) for i in rest]
        self.ops.extend(fan)
        if a <= 1 or b <= 1 or a >> 1 == b >> 1:
            if a == 1:
                self.toggle(b, t)
            elif b == 1 or a == b:
                self.toggle(a, t)
        else:
            p, q, undo = self.factor(a, b)
            self.ops.append(f"CCX q{p} q{q} q{t}")
            self.ops.extend(undo)
        self.ops.extend(reversed(fan))

    def erase(self, a, b, t):
        # The measurement phase can be discharged term-by-term in the raw
        # coordinates, including affine constants. No basis change occurs
        # between HMR and the phase discharge.
        self.ops.append(f"HMR q{t} b0")
        self.repair(a, b)

    def repair(self, a, b):
        single = set()
        pairs = set()
        for i in bits(a):
            for j in bits(b):
                if i == j or min(i, j) == 0:
                    single.symmetric_difference_update([max(i, j)])
                else:
                    pairs.symmetric_difference_update([tuple(sorted((i - 1, j - 1)))])
        if 0 in single:
            if not self.allow_constant_phase:
                raise ValueError("constant phase needs NEG support")
            self.ops.append("NEG if b0")
            single.remove(0)
        self.ops.extend(f"Z q{i - 1} if b0" for i in sorted(single))
        self.ops.extend(f"CZ q{i} q{j} if b0" for i, j in sorted(pairs))