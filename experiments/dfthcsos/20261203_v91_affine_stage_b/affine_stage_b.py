"""Bounded exact four-selector Stage B for one H8 special-column pair.

The SMT variables are four packed bank functions per column and five affine
coefficients per control. Bit k of a bank function is its value on bank k.
The first affine coefficient is the constant, followed by the four selectors.
Z3 is imported only when a synthesis attempt needs it.
"""

from __future__ import annotations

import random
import time


def _quotient(masks):
    pivots = {}
    for i, mask in enumerate(masks):
        value, coeff = mask, 1 << i
        for h in sorted(pivots, reverse=True):
            if value >> h & 1:
                row, tag = pivots[h]
                value ^= row
                coeff ^= tag
        if not value:
            raise ValueError("dependent quotient masks")
        pivots[value.bit_length() - 1] = value, coeff
    ordered = sorted(pivots.items(), reverse=True)

    def reduce(value):
        coeff = 0
        for h, (row, tag) in ordered:
            if value >> h & 1:
                value ^= row
                coeff ^= tag
        return value, coeff

    return reduce


def _xor(values):
    """Balanced expression tree for both packed integers and SMT bit-vectors."""
    values = list(values)
    if not values:
        return 0
    while len(values) > 1:
        pairs = [a ^ b for a, b in zip(values[::2], values[1::2])]
        if len(values) & 1:
            pairs.append(values[-1])
        values = pairs
    return values[0]


def _eval(coeff, code):
    return (coeff & (1 | code << 1)).bit_count() & 1


def _remaining(deadline):
    if time.monotonic() >= deadline:
        raise TimeoutError("Stage B time budget exhausted")


def _frame_seed(P, projected, rhs, width, nb, a2, used, seed, warm, pin, deadline):
    """Fit five anchor templates, then check their exact quadratic interpolation."""
    rng = random.Random(seed)
    n = len(P)
    intercept = 1 + 2 * n
    supports = [[j for j, m in enumerate(projected) if m >> q & 1] for q in range(width)]
    occupied = 0
    for w in rhs:
        occupied |= w
    rows = []
    for b in range(nb):
        _remaining(deadline)
        block = []
        for q, js in enumerate(supports):
            # K absorbs the x*y term on the anchor. Unconstrained pivot
            # coordinates carry zero RHS and need no row.
            if not js and not (occupied >> q & 1):
                continue
            row = ((rhs[b] >> q) & 1) | (1 << (intercept + q))
            for j in js:
                row |= ((int(P[j]["A1"]) >> b) & 1) << (2 * j + 1)
                row |= ((a2.get(j, 0) >> b) & 1) << (2 * j + 2)
            block.append(row)
        rows.append(block)

    def extend(piv, block):
        added = []
        for v in block:
            while v > 1:
                h = v.bit_length() - 1
                if h not in piv:
                    piv[h] = v
                    added.append(h)
                    break
                v ^= piv[h]
            if v == 1:
                for h in added:
                    del piv[h]
                return False
        return True

    order = list(range(nb))
    rng.shuffle(order)
    groups = []
    for b in order:
        _remaining(deadline)
        for bs, piv in groups:
            if extend(piv, rows[b]):
                bs.append(b)
                break
        else:
            if len(groups) < 5:
                piv = {}
                if not extend(piv, rows[b]):
                    raise AssertionError("single bank must have a free intercept")
                groups.append(([b], piv))
    vertices = []
    for _, piv in groups:
        v = 0
        for h in sorted(piv):
            row = piv[h]
            v |= (((row & 1) ^ ((row & v).bit_count() & 1)) << h)
        xs = [(v >> (2 * j + 1)) & 1 for j in range(n)]
        ys = [1 if j in used else (v >> (2 * j + 2)) & 1 for j in range(n)]
        d = (v >> intercept) ^ _xor(m for m, x, y in zip(projected, xs, ys) if x & y)
        vertices.append((xs, ys, d))
    vertices += [vertices[0]] * (5 - len(vertices))

    def interpolate(vals):
        return vals[0] | sum((v ^ vals[0]) << i for i, v in enumerate(vals[1:], 1))

    x = [interpolate([v[0][j] for v in vertices]) for j in range(n)]
    y = [interpolate([v[1][j] for v in vertices]) for j in range(n)]
    readout = [vertices[0][2]] + [v[2] ^ vertices[0][2] for v in vertices[1:]]
    best = [0] * nb
    distances = [width + 1] * nb
    bm = (1 << nb) - 1
    for code in range(16):
        _remaining(deadline)
        tag = 1 | (code << 1)
        d = _xor(r for i, r in enumerate(readout) if tag >> i & 1)
        residual = [w ^ d for w in rhs]
        for j, m in enumerate(projected):
            if not m:
                continue
            dx, dy = _eval(x[j], code), _eval(y[j], code)
            changes = (((int(P[j]["A1"]) if dx else 0)
                        ^ (a2.get(j, 0) if dy else 0) ^ (bm if dx & dy else 0)) & bm)
            while changes:
                bit = changes & -changes
                residual[bit.bit_length() - 1] ^= m
                changes ^= bit
        for b, r in enumerate(residual):
            known = warm[b] if b < len(warm) else None
            if pin and known not in (None, -1, code):
                continue
            score = r.bit_count()
            if score < distances[b] or (score == distances[b] and code == known):
                distances[b], best[b] = score, code
    return best, x, y, readout, not any(distances)


def _lift(P, target, col, tm, quotient, reduce, used_order, a2, codes, x, y, readout):
    coeffs = [0] * len(quotient)
    for b, code in enumerate(codes):
        tag = 1 | code << 1
        residual = target[b][col] ^ _xor(r for i, r in enumerate(readout) if tag >> i & 1)
        for j, p in enumerate(P):
            dx, dy = _eval(x[j], code), _eval(y[j], code)
            u = (a2.get(j, 0) >> b) & 1
            v = (int(p["A1"]) >> b) & 1
            if (v & dx) ^ (u & dy) ^ (dx & dy):
                residual ^= p["mask"]
        outside, coeff = reduce(residual)
        if outside:
            raise AssertionError(f"column {col} bank {b}: SMT lift residual {outside:#x}")
        for i in range(len(coeffs)):
            coeffs[i] |= ((coeff >> i) & 1) << b
    new_a2 = dict(zip(used_order, coeffs[len(tm):]))
    return dict(codes=codes, x=x, y=y, readout=readout,
                terminals=coeffs[:len(tm)], assigned=new_a2)


def _pinned_readout(P, projected, rhs, a2, codes, x, y):
    """Solve the affine direct fanout in all output coordinates at once."""
    piv = {}
    for b, code in enumerate(codes):
        tag = 1 | (code << 1)
        residual = rhs[b]
        for j, mask in enumerate(projected):
            dx, dy = _eval(x[j], code), _eval(y[j], code)
            v, u = (int(P[j]["A1"]) >> b) & 1, (a2.get(j, 0) >> b) & 1
            if (v & dx) ^ (u & dy) ^ (dx & dy):
                residual ^= mask
        while tag:
            h = tag.bit_length() - 1
            if h not in piv:
                piv[h] = tag, residual
                break
            row, output = piv[h]
            tag ^= row
            residual ^= output
        if not tag and residual:
            return None
    d = [0] * 5
    for h, (row, output) in sorted(piv.items()):
        d[h] = output ^ _xor(d[i] for i in range(h) if row >> i & 1)
    return d


def _solve_column(P, target, col, nb, width, tm, owned, a2, warm_codes,
                  pin_codes, hints, seed, deadline):
    # An owned single sets x=0,y=1 on this column. The opposite bank
    # coefficient A2 is thereby a completely free correction in its mask.
    quotient = list(tm)
    used = set()
    for j in owned:
        if _quotient(quotient)(P[j]["mask"])[0]:
            quotient.append(P[j]["mask"])
            used.add(j)
    used_order = [j for j in owned if j in used]
    reduce = _quotient(quotient)
    projected = [reduce(p["mask"])[0] for p in P]
    projected_rhs = [reduce(target[b][col])[0] for b in range(nb)]

    warm = list(warm_codes)[:nb] if warm_codes is not None else []
    known = [(b, int(code)) for b, code in enumerate(warm)
             if code is not None and code != -1]
    if any(code < 0 or code > 15 for _, code in known):
        raise ValueError("four-selector code must lie in 0..15")
    if (len(known) == nb and all(len(hints.get(k, [])) == len(P) for k in ("x", "y"))
            and all(v is not None for k in ("x", "y") for v in hints.get(k, []))
            and "x" in hints and "y" in hints):
        x = [0 if not projected[j] else int(c) for j, c in enumerate(hints["x"])]
        y = [(int(j in used) if not projected[j] else int(c) if j in a2 else 0)
             for j, c in enumerate(hints["y"])]
        readout = _pinned_readout(P, projected, projected_rhs, a2, warm, x, y)
        if readout is not None:
            return _lift(P, target, col, tm, quotient, reduce, used_order, a2,
                         warm, x, y, readout), "pinned witness"
    frame, sx, sy, sd, exact = _frame_seed(P, projected, projected_rhs, width, nb, a2,
                                            used, seed, warm, pin_codes, deadline)
    if exact:
        return _lift(P, target, col, tm, quotient, reduce, used_order, a2,
                     frame, sx, sy, sd), "affine frame"
    try:
        import z3
    except ModuleNotFoundError as exc:
        if exc.name != "z3":
            raise
        return None, "frame incomplete (optional z3-solver unavailable)"

    if not known and not hints:
        # Express the constructive seed in the same gauge as the SMT clauses.
        origin = frame[0]
        translated = [code ^ origin for code in frame]
        permutation = sorted(range(4), key=lambda i:
                             sum(((c >> i) & 1) << b for b, c in enumerate(translated)))
        frame = [sum(((c >> k) & 1) << i for i, k in enumerate(permutation))
                 for c in translated]

        def relabel(coeff):
            return _eval(coeff, origin) | sum(((coeff >> (k + 1)) & 1) << (i + 1)
                                              for i, k in enumerate(permutation))

        sx, sy = list(map(relabel, sx)), list(map(relabel, sy))
        d0 = sd[0] ^ _xor(sd[i + 1] for i in range(4) if origin >> i & 1)
        sd = [d0] + [sd[k + 1] for k in permutation]

    solver = z3.SolverFor("QF_BV")
    solver.set(random_seed=seed & 0x7fffffff)
    bm = (1 << nb) - 1
    zero, ones = z3.BitVecVal(0, nb), z3.BitVecVal(bm, nb)
    selectors = [z3.BitVec(f"s{i}", nb) for i in range(4)]
    init = getattr(solver, "set_initial_value", None)
    for i, selector in enumerate(selectors):
        bits = sum(((code >> i) & 1) << b for b, code in known)
        seed_bits = sum(((code >> i) & 1) << b for b, code in enumerate(frame))
        known_mask = sum(1 << b for b, _ in known)
        seed_bits = (seed_bits & ~known_mask) | bits
        if pin_codes and known:
            solver.add(selector & known_mask == bits)
        if init is not None:
            init(selector, z3.BitVecVal(seed_bits, nb))
    # With no labelled external hints, affine relabelling allows bank 0 at
    # the origin and arbitrary permutation of the selector functions.
    if not known and not hints:
        for selector in selectors:
            solver.add(selector & 1 == 0)
        for left, right in zip(selectors, selectors[1:]):
            solver.add(z3.ULE(left, right))

    def affine(name, fixed=None, hint=None):
        if fixed is not None:
            return fixed, (ones if fixed else zero)
        coeff = z3.BitVec(name, 5)
        if init is not None and hint is not None:
            init(coeff, z3.BitVecVal(int(hint), 5))
        bank_values = [ones, *selectors]
        terms = [z3.If(z3.Extract(i, i, coeff) == 1, v, zero)
                 for i, v in enumerate(bank_values)]
        return coeff, _xor(terms)

    hint_x = hints.get("x", sx)
    hint_y = hints.get("y", sy)
    if len(hint_x) != len(P) or len(hint_y) != len(P):
        raise ValueError("x/y hints require one five-bit coefficient per Stage A product")
    xc, yc, changes = [], [], []
    for j, p in enumerate(P):
        _remaining(deadline)
        if j in used or not projected[j]:
            # Terms whose masks vanish in the quotient can be fixed freely.
            # The residual reconstruction below still evaluates their change.
            x, y = 0, int(j in used)
            change = zero
        else:
            x, xs = affine(f"x{j}", hint=hint_x[j])
            second = a2.get(j)
            y, ys = affine(f"y{j}", fixed=0 if second is None else None,
                           hint=hint_y[j])
            # (A2+x)(A1+y) + A2*A1 = A1*x + A2*y + x*y.
            change = (xs & (int(p["A1"]) & bm))
            if second is not None:
                change = change ^ (ys & (second & bm)) ^ (xs & ys)
        xc.append(x)
        yc.append(y)
        changes.append(change)

    direct = []
    for q in range(width):
        _remaining(deadline)
        # Canonical quotient images are zero on all pivot coordinates.
        if reduce(1 << q)[0] != 1 << q:
            direct.append(0)
            continue
        direct_seed = sum(((r >> q) & 1) << i for i, r in enumerate(sd))
        d, values = affine(f"d{q}", hint=direct_seed)
        lhs = [values] + [v for v, mask in zip(changes, projected) if mask >> q & 1]
        rhs = sum(((w >> q) & 1) << b for b, w in enumerate(projected_rhs))
        solver.add(_xor(lhs) == rhs)
        direct.append(d)

    _remaining(deadline)
    solver.set(timeout=max(1, int((deadline - time.monotonic()) * 1000)))
    status = solver.check()
    if status != z3.sat:
        return None, str(status) if status == z3.unsat else solver.reason_unknown()
    model = solver.model()

    def extract(v):
        return v if isinstance(v, int) else model.eval(v, model_completion=True).as_long()

    selector_bits = [extract(s) for s in selectors]
    codes = [sum(((s >> b) & 1) << i for i, s in enumerate(selector_bits)) for b in range(nb)]
    x, y = list(map(extract, xc)), list(map(extract, yc))
    ds = list(map(extract, direct))
    readout = [sum(((d >> i) & 1) << q for q, d in enumerate(ds)) for i in range(5)]
    return _lift(P, target, col, tm, quotient, reduce, used_order, a2,
                 codes, x, y, readout), "sat"


def _emit_plan(P, target, H, A_real, special, tm, solutions, a2):
    regular = [l for l in range(1, 16) if l not in special]
    reg_index = {l: i for i, l in enumerate(regular)}
    prods, caches = [], []
    for j, p in enumerate(P):
        u, v = [], []
        for b in range(H):
            ur, vr = [], []
            for l in range(16):
                if l in solutions:
                    s = solutions[l]
                    code = s["codes"][b] if b < len(s["codes"]) else 0
                    x, y = _eval(s["x"][j], code), _eval(s["y"][j], code)
                elif l:
                    x, y = (int(p["y1"]) >> reg_index[l]) & 1, (int(p["y2"]) >> reg_index[l]) & 1
                else:
                    x, y = 0, 0
                ur.append(((a2.get(j, 0) >> b) & 1) ^ x)
                vr.append(((int(p["A1"]) >> b) & 1) ^ y)
            u.append(ur)
            v.append(vr)
        prods.append(dict(mask=p["mask"], u=u, v=v, kind="plane" if p["y2"] else "single"))

    for i, mask in enumerate(tm):
        c1, c2 = special[0], special[1] if len(special) == 2 else None
        alpha = solutions[c1]["terminals"][i]
        beta = solutions[c2]["terminals"][i] if c2 is not None else 0
        u = [[((alpha >> b) & 1) ^ int(l == c2) for l in range(16)] for b in range(H)]
        v = [[((beta >> b) & 1) ^ int(l == c1) for l in range(16)] for b in range(H)]
        prods.append(dict(mask=mask, u=u, v=v, kind="terminal"))

    for col in special:
        s = solutions[col]
        for i in range(4):
            banks = [b for b, code in enumerate(s["codes"]) if code >> i & 1]
            if banks:
                caches.append(dict(col=col, banks=banks, readout=s["readout"][i + 1]))
    values = [[0] * 16 for _ in range(H)]
    for p in prods:
        for b, row in enumerate(values):
            for l, (x, y) in enumerate(zip(p["u"][b], p["v"][b])):
                if x & y:
                    row[l] ^= p["mask"]
    for c in caches:
        for b in c["banks"]:
            values[b][c["col"]] ^= c["readout"]
    for a in range(A_real):
        b, l = divmod(a, 16)
        got = values[b][l] ^ values[b][0] ^ values[0][l] ^ values[0][0]
        if got != target[b][l]:
            raise AssertionError(f"Stage B reconstruction failed at address {a}")
    return dict(prods=prods, caches=caches, n_stage_a=len(P), n_term=len(tm),
                n_mixed=len(caches), special_cols=list(special),
                affine_witness=dict(terminal_masks=list(tm), columns=solutions))


def _mask_order(P, width, rng):
    groups = {}
    for q in range(width):
        group = max((p.get("grp", 1) for p in P if p["mask"] >> q & 1), default=1)
        groups.setdefault(group, []).append(q)
    for qs in groups.values():
        rng.shuffle(qs)
    by_tightness = sorted(groups, key=lambda g:
                          sum(p.get("grp", 1) == g for p in P) / len(groups[g]))
    return [1 << groups[g][i] for i in range(max(map(len, groups.values())))
            for g in by_tightness if i < len(groups[g])]


def stage_b_solve(P_stageA, T_full, H, A_real, nout, special_cols,
                  max_classes_per_col=None, time_limit=40.0, seed=0, verbose=True, *,
                  terminal_counts=(1, 2), terminal_mask_sets=None, codewords=None,
                  require_warm_codes=False, attempt_seconds=20.0, control_hints=None):
    """Build an exact Stage C plan or raise on exhaustion of the search budget.

    The old [5,5] constructor argument denotes four selector wires per column.
    [16,16] also selects the four-bit decoder. Terminal masks are expressed in
    the supplied nout-bit mixed-output basis. codewords and control_hints are
    keyed by low column; each code sequence is in ascending active-bank order.
    None/-1 leaves a bank's code free. Warm codes are pinned on the first round
    and used as initial assignments on later rounds unless require_warm_codes.
    For each column, optional x/y hints are 5-bit affine coefficients per product.
    Complete hints and bank codes are replayed by direct GF(2) elimination. If
    z3-solver is absent, bounded constructive frame attempts continue.
    """
    special = list(special_cols)
    if len(special) > 2 or len(set(special)) != len(special) or any(l < 1 or l > 15 for l in special):
        raise ValueError("affine Stage B accepts up to two distinct low columns in 1..15")
    if max_classes_per_col is not None and (len(max_classes_per_col) != len(special)
            or any(v not in (5, 16) for v in max_classes_per_col)):
        raise ValueError("use one four-selector budget (5 vertices or 16 codes) per special column")
    P = list(P_stageA)
    base_a2 = {j: int(p["A2"]) for j, p in enumerate(P) if p["y2"]}
    if not special:
        return _emit_plan(P, T_full, H, A_real, [], [], {}, base_a2)
    width_limit = 1 << nout
    counts = list(dict.fromkeys(n for n in terminal_counts if n <= nout))
    if not counts or any(n not in (1, 2) for n in counts):
        raise ValueError("select one or two independent terminal masks")
    supplied = None
    if terminal_mask_sets is not None:
        supplied = [tuple(masks) for masks in terminal_mask_sets]
        if not supplied:
            raise ValueError("terminal_mask_sets is empty")
        for tm in supplied:
            if len(tm) not in counts or any(not 0 < m < width_limit for m in tm):
                raise ValueError("invalid terminal mask or count")
            _quotient(tm)
    if time_limit <= 0 or attempt_seconds <= 0:
        raise ValueError("search budgets must be positive")
    codewords = codewords or {}
    control_hints = control_hints or {}
    rng = random.Random(seed)
    deadline = time.monotonic() + time_limit
    singles = [j for j, p in enumerate(P) if not p["y2"]]
    active = {c: sum(16 * b + c < A_real for b in range(H)) for c in special}
    if not all(active.values()):
        raise ValueError("empty special column")
    round_no = 0
    last_reason = "no attempt"
    while time.monotonic() < deadline:
        if supplied is not None:
            masks = list(supplied[round_no % len(supplied)])
            first_series = round_no < len(supplied)
        else:
            nterm = counts[round_no % len(counts)]
            masks = _mask_order(P, nout, rng)[:nterm]
            first_series = round_no < len(counts)
        order = special[:]
        single_order = singles[:]
        if not first_series:
            rng.shuffle(single_order)
            if len(order) == 2 and rng.getrandbits(1):
                order.reverse()
        assignments = {c: single_order[i::len(order)] for i, c in enumerate(order)}
        # Give each terminal count time for both columns even on a short run.
        series = len(supplied) if supplied is not None else len(counts)
        allot = min(attempt_seconds, time_limit / series) if first_series else attempt_seconds
        attempt_end = min(deadline, time.monotonic() + allot)
        solutions = {}
        a2 = dict(base_a2)
        for i, c in enumerate(order):
            now = time.monotonic()
            col_end = now + (attempt_end - now) / (len(order) - i)
            try:
                sol, last_reason = _solve_column(
                    P, T_full, c, active[c], nout, masks, assignments[c], a2,
                    codewords.get(c), require_warm_codes or first_series,
                    control_hints.get(c, {}), rng.randrange(1 << 30), col_end,
                )
            except TimeoutError:
                sol, last_reason = None, "wall time"
            if sol is None:
                break
            solutions[c] = sol
            a2.update(sol["assigned"])
        if len(solutions) == len(special):
            return _emit_plan(P, T_full, H, A_real, special, masks, solutions, a2)
        if verbose:
            print(f"[affine Stage B] attempt={round_no + 1} masks={masks} "
                  f"column={c} result={last_reason}", flush=True)
        round_no += 1
    raise RuntimeError(f"affine Stage B found no verified witness in {round_no} attempts "
                       f"within {time_limit:g}s (last result: {last_reason})")


def compile_affine_slot(words_all, slot_k, *, special_cols=None, seed=0,
                        time_limit=600., mu_seconds=30., mu_trials=12,
                        max_toffolis=210, verbose=True, **stage_b_options):
    """Kaggle entry point returning physical IR, KMX and checked resources.

    time_limit budgets the existing Stage A/B searches. mu_seconds is a
    separate SMT check budget; Stage C and physical verification finish after
    those searches. Supply the rewired 1219 x 75 word table for a new wiring.
    """
    from functools import partial
    from no_pfix import _compiler, build_zero_pfix
    from mu_search import find_bank_mu

    audited = {2:(5,13), 3:(7,3), 4:(3,7), 6:(4,11), 8:(11,4),
               9:(13,7), 10:(7,6), 12:(6,8), 13:(11,3), 14:(6,9)}
    special = list(audited.get(slot_k, (7,14)) if special_cols is None else special_cols)
    if len(special) != 2 or any(l < 3 or l >= 16 for l in special) or len(set(special)) != 2:
        raise ValueError("choose two distinct special lows outside the real tail 0,1,2")
    def physical(words, k, plan, **kwargs):
        mu = None
        if mu_seconds > 0:
            try:
                mu = find_bank_mu(words,k,plan,seconds=mu_seconds,seed=seed)
            except ModuleNotFoundError as exc:
                if exc.name != "z3":
                    raise
            except ValueError as exc:
                if verbose:
                    print(f"fixed readout parity probe skipped: {exc}",flush=True)
        ir, text, stats = build_zero_pfix(words,k,plan,max_toffolis=max_toffolis,
                                          seed=seed,mu_trials=mu_trials,bank_mu=mu)
        return ir, text, {**stats,"n_term":plan["n_term"],"n_stage_a":plan["n_stage_a"],
                          "n_mixed":plan["n_mixed"],"special_cols":special,
                          "affine_witness":plan["affine_witness"]}
    return _compiler().compile_slot(words_all,slot_k,special_cols=special,max_classes=[5,5],
                                    time_limit=time_limit,seed=seed,verbose=verbose,
                                    stage_b_solver=partial(stage_b_solve,**stage_b_options),
                                    plan_emitter=physical)
