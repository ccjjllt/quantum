"""Four-thread FP64 S1 progressive locking. All e2 measurements are local model diagnostics."""
import glob
import json
import os
import sys
import time
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "4"

import numpy as np
import torch
from scipy import linalg
from threadpoolctl import threadpool_limits

MOD, N, DELTA_ANG = 128, 76, np.pi / 64
TARGET_MHA = 19.5
LOCK_COUNTS = (1, 2, 4, 8, 14, 22, 32, 44, 56, 68, 80, 90, 98, 104, 108, 110, 111)
OUT = Path("/kaggle/working/s1_progressive")
SOURCE = "qcc-chem-s1-hinge-leaf-20261201"


def mounted(relative, slug=SOURCE, optional=False):
    # Scope reads to the named private kernel; ignore identically named foreign files.
    hits = sorted(Path(p) for p in glob.glob("/kaggle/input/**/" + slug + "/" + relative,
                                             recursive=True) if os.path.isfile(p))
    if not hits and optional:
        return None
    if len(hits) != 1:
        raise RuntimeError(f"Expected one {slug}/{relative}, found {hits}")
    return hits[0]


def find_verif_dir() -> Path:
    for p in (
        Path("/kaggle/input/competitions/google-verifiable-quantum-circuit-compilation/verifiers"),
        Path("/kaggle/input/google-verifiable-quantum-circuit-compilation/verifiers"),
    ):
        if (p / "dfthcsos" / "verify.py").is_file():
            return p
    hits = sorted(glob.glob("/kaggle/input/**/verifiers/dfthcsos/verify.py", recursive=True))
    if hits:
        return Path(hits[0]).parent.parent
    raise FileNotFoundError("verifiers/dfthcsos/verify.py not found under /kaggle/input")


def main():
    t0 = time.monotonic()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    DEV = torch.device("cpu")
    budget = float(os.getenv("S1_CPU_HOURS", "3"))
    if not 2 <= budget <= 4:
        raise ValueError("S1_CPU_HOURS must be in [2, 4]")
    end = t0 + budget * 3600
    lock_end = end - 14 * 60
    OUT.mkdir(parents=True, exist_ok=True)
    trace = OUT / "trace.jsonl"
    trace.write_text("")
    def emit(event, **values):
        record = {"event": event, "elapsed_s": round(time.monotonic() - t0, 2), **values}
        line = json.dumps(record, allow_nan=False)
        print(line, flush=True)
        with trace.open("a") as stream:
            stream.write(line + "\n")

    def save(name, **arrays):
        dest = OUT / (name + ".npz")
        tmp = dest.with_suffix(".tmp")
        with tmp.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(tmp, dest)

    vdir = find_verif_dir()
    sys.path.insert(0, str(vdir))
    km = sorted(vdir.parent.glob("**/kickmix*.so"))
    if km:
        sys.path.insert(0, str(km[0].parent))
    from dfthcsos.verify import load_inputs
    base = mounted("v91_base/submission.npz")
    seed = mounted("S1_R9_B111_C48_hinge_cont.npz")
    inp = load_inputs(base)
    with np.load(base, allow_pickle=False) as f:
        edges_list = [tuple(map(int, edge)) for edge in f["tree_edges"]]
    with np.load(seed, allow_pickle=False) as f:
        u, w, W = (f[key].astype(np.float64) for key in ("u_2b", "w", "W"))
        recorded_seed = float(f["e2_mha"])
    R, B, C = w.shape
    assert (R, B, C) == (9, 111, 48) and u.shape == (R, B, N) and W.shape == (R, C)
    pair_rows, pair_cols = np.triu_indices(N)
    M_pair = len(pair_rows)
    pair_scale_64 = np.where(pair_rows == pair_cols, 1., np.sqrt(2.))
    i = pair_rows[:, None]
    j = pair_cols[:, None]
    target = np.asarray(inp.ref["tei"][i, j, i.T, j.T], dtype=np.float64)
    s = inp.S[pair_rows, pair_cols].astype(np.float64)
    ident = (pair_rows == pair_cols).astype(np.float64)
    target += .5 * (np.outer(s, ident) + np.outer(ident, s))
    target *= np.outer(pair_scale_64, pair_scale_64)
    T_64 = np.ascontiguousarray((target + target.T) * .5)
    del inp, target
    torch_T = torch.from_numpy(T_64)
    ti, tj, ts = map(torch.from_numpy, (pair_rows, pair_cols, pair_scale_64))

    class SpectralE2Sq(torch.autograd.Function):
        @staticmethod
        def forward(ctx, X, V_pos, V_neg, norm_T_sq):
            G = X @ X.T
            Zp = X @ V_pos
            Zn = X @ V_neg if V_neg.shape[1] > 0 else None
            ctx.save_for_backward(X, G, Zp, V_pos, V_neg, Zn if Zn is not None else X.new_empty((0, 0)))
            val = torch.sum(G * G) - 2.0 * torch.sum(Zp * Zp) + norm_T_sq
            if Zn is not None:
                val = val + 2.0 * torch.sum(Zn * Zn)
            return torch.clamp(val, min=0.0)

        @staticmethod
        def backward(ctx, grad_out):
            X, G, Zp, V_pos, V_neg, Zn = ctx.saved_tensors
            grad_X = G @ X - Zp @ V_pos.T
            if V_neg.shape[1] > 0:
                grad_X = grad_X + Zn @ V_neg.T
            return (4.0 * grad_out) * grad_X, None, None, None

    class ExactFullE2Sq(torch.autograd.Function):
        @staticmethod
        def forward(ctx, X, T_mat, norm_T_sq):
            G = X @ X.T
            XT = X @ T_mat
            ctx.save_for_backward(X, G, XT)
            val = torch.sum(G * G) - 2.0 * torch.sum(XT * X) + norm_T_sq
            return torch.clamp(val, min=0.0)

        @staticmethod
        def backward(ctx, grad_out):
            X, G, XT = ctx.saved_tensors
            return (4.0 * grad_out) * (G @ X - XT), None, None

    eig_T, vec_T = np.linalg.eigh(T_64)
    norm_T_sq_exact = torch.tensor(float(np.sum(eig_T * eig_T)), dtype=torch.float64, device=DEV)
    pos_idx = np.flatnonzero(eig_T > 0.0)[::-1]
    neg_idx = np.flatnonzero(eig_T < -1e-8)
    tail_sq = np.cumsum((eig_T[pos_idx] ** 2)[::-1])[::-1]
    L_pos = int(np.sum(tail_sq > 1e-10))
    use_spectral_T = L_pos <= 1400
    if use_spectral_T:
        V_pos_t64 = torch.from_numpy(np.ascontiguousarray(vec_T[:, pos_idx[:L_pos]] * np.sqrt(eig_T[pos_idx[:L_pos]])[None, :], dtype=np.float64))
        V_neg_t64 = torch.from_numpy(np.ascontiguousarray(vec_T[:, neg_idx] * np.sqrt(-eig_T[neg_idx])[None, :], dtype=np.float64)) if len(neg_idx) else torch.zeros((M_pair, 0), dtype=torch.float64)
        norm_T_app_sq = torch.tensor(float(np.sum(eig_T[pos_idx[:L_pos]] ** 2) + np.sum(eig_T[neg_idx] ** 2)), dtype=torch.float64, device=DEV)
    emit("fast_e2_init", use_spectral=use_spectral_T, L_pos=L_pos, L_neg=len(neg_idx))
    emit("inputs", seed=str(seed), base=str(base), shape=[R,B,C], budget_hours=budget,
         lock_counts=LOCK_COUNTS, target_e2_mha=TARGET_MHA, threads=4, locked_order="descending sum_j h_j * delta_theta_j^2")

    def decode_theta_np(theta_np):
        v = np.zeros((theta_np.shape[0], N), dtype=np.float64)
        v[:, 0] = 1.0
        cs = np.cos(theta_np)
        sn = np.sin(theta_np)
        for j, (p, c) in enumerate(edges_list):
            vp = v[:, p].copy()
            vc = v[:, c].copy()
            v[:, p] = cs[:, j] * vp - sn[:, j] * vc
            v[:, c] = sn[:, j] * vp + cs[:, j] * vc
        return v

    def decode_theta_torch64(th_t):
        n = th_t.shape[0]
        cols = [torch.ones(n, dtype=torch.float64, device=DEV)] + [
            torch.zeros(n, dtype=torch.float64, device=DEV) for _ in range(N - 1)
        ]
        cs, sn = torch.cos(th_t), torch.sin(th_t)
        for j, (p, c) in enumerate(edges_list):
            vp, vc = cols[p], cols[c]
            cols[p] = cs[:, j] * vp - sn[:, j] * vc
            cols[c] = sn[:, j] * vp + cs[:, j] * vc
        return torch.stack(cols, dim=1)

    def encode_u_cont(u_np):
        v = u_np.astype(np.float64).copy()
        v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)
        th = np.zeros((len(v), N - 1), dtype=np.float64)
        for j in range(N - 2, -1, -1):
            p, c = edges_list[j]
            vp, vc = v[:, p].copy(), v[:, c].copy()
            ang = np.arctan2(vc, vp) % (2.0 * np.pi)
            th[:, j] = ang
            cs, sn = np.cos(ang), np.sin(ang)
            v[:, p] = cs * vp + sn * vc
            v[:, c] = -sn * vp + cs * vc
        return th

    def px_atoms(u_arr):
        return (u_arr[:, pair_rows] * u_arr[:, pair_cols] * pair_scale_64).T

    def px_unpack(v_vec):
        a = np.empty((N, N), dtype=np.float64)
        a[pair_rows, pair_cols] = a[pair_cols, pair_rows] = v_vec / pair_scale_64
        return a

    def compute_gn_diag_h(th_np, w_np):
        Rt, Bt, Ct = w_np.shape
        N2 = Rt * Bt
        u_all = decode_theta_np(th_np)
        P_all = (u_all[:, pair_rows] * u_all[:, pair_cols]) * pair_scale_64[None, :]
        P_3d = P_all.reshape(Rt, Bt, M_pair)
        X_rc = np.einsum("rbm,rbc->rcm", P_3d, w_np)
        h_out = np.empty((N2, N - 1), dtype=np.float64)
        half_pi_eye = (0.5 * np.pi) * np.eye(N - 1, dtype=np.float64)
        for idx in range(N2):
            r = idx // Bt
            b = idx % Bt
            th_row = th_np[idx]
            u = u_all[idx]
            z = w_np[r, b] @ X_rc[r]
            zz = float(z @ z)
            Zu = px_unpack(z) @ u
            J = 0.5 * (decode_theta_np(th_row[None, :] + half_pi_eye) - decode_theta_np(th_row[None, :] - half_pi_eye))
            h_out[idx] = 4.0 * zz * np.sum(J * J, axis=1) + 8.0 * (J @ Zu) ** 2
        return h_out


    def words(th):
        return np.rint(th / DELTA_ANG).astype(np.int64) % MOD

    def atoms(th):
        return px_atoms(decode_theta_np(th)).T.reshape(R, B, M_pair)

    def metrics(P, weights, offset=None):
        offset = W if offset is None else offset
        x = (weights.transpose(0, 2, 1) @ P).reshape(R*C, M_pair)
        residual = x.T @ x - T_64
        e = float(np.linalg.norm(residual)) * 1000.
        lam = float(.25 * np.sum((np.abs(weights).sum(1) + np.abs(offset + weights.sum(1)))**2))
        if not np.isfinite([e, lam]).all():
            raise FloatingPointError("nonfinite physical diagnostic")
        return dict(e2_mha=e, sq_mha2=e*e, budget_remaining_mha2=TARGET_MHA**2-e*e, lam_h2=lam)

    def profile(P, start, sweeps, stop):
        # With other groups fixed, project their residual onto the atom span and
        # keep its C largest positive eigenmodes. Pivoted QR also handles duplicates.
        weights = start.copy()
        current = metrics(P, weights)
        ranks, report, bases = [], [], []
        for sweep in range(sweeps):
            old = weights.copy()
            x = np.hstack([P[r].T @ weights[r] for r in range(R)])
            done = 0
            for r in range(R):
                if time.monotonic() >= stop:
                    break
                if len(bases) <= r:
                    q, tri, piv = linalg.qr(P[r].T, mode="economic", pivoting=True, check_finite=False)
                    diag = np.abs(tri.diagonal())
                    cutoff = np.finfo(float).eps * max(P[r].shape) * diag.max()
                    rank = int(np.count_nonzero(diag > cutoff))
                    q, tri = q[:, :rank], tri[:rank]
                    bases.append((q, tri, piv, q.T @ (T_64 @ q)))
                    ranks.append(rank)
                q, tri, piv, gram = bases[r]
                rank = len(tri)
                block = slice(r*C, (r+1)*C)
                proj = q.T @ x
                previous = proj[:, block].copy()
                proj[:, block] = 0.
                core = gram - proj @ proj.T
                y = np.zeros((rank, C))
                if rank:
                    vals, vec = np.linalg.eigh((core + core.T) * .5)
                    keep = min(C, rank)
                    y[:, :keep] = vec[:, -keep:] * np.sqrt(np.maximum(vals[-keep:], 0.))
                    a, _, bt = np.linalg.svd(y.T @ previous, full_matrices=False)
                    y = y @ (a @ bt)
                if rank == B:
                    coef = linalg.solve_triangular(tri, y, check_finite=False)
                elif rank:
                    coef = linalg.lstsq(tri, y, lapack_driver="gelsd", check_finite=False)[0]
                else:
                    coef = np.zeros((B, C))
                weights[r, piv, :] = coef
                x[:, block] = P[r].T @ weights[r]
                done += 1
            candidate = metrics(P, weights)
            accepted = candidate["e2_mha"] <= current["e2_mha"]
            if accepted:
                current = candidate
            else:
                weights = old
            report.append(dict(sweep=sweep+1, groups=done, accepted=accepted,
                               e2_mha=current["e2_mha"]))
            if done < R or not accepted:
                break
        return weights, current, {"ranks": ranks, "sweeps": report}

    class OutOfTime(Exception):
        pass

    def heal(th, weights, free, P, hdiag, max_iters, stop):
        # Alternate exact conditional weight fitting with a fixed-weight physical
        # angle solve. Only free rows are represented in the L-BFGS vector.
        ids = np.flatnonzero(free)
        if not len(ids) or time.monotonic() >= stop:
            return th, {"evals": 0}
        h = hdiag[ids]
        floor = max(1.e-7, float(np.median(h)) * .001)
        scale = torch.from_numpy(1 / np.sqrt(np.clip(h, floor, 1.e3)))
        th0 = torch.from_numpy(th[ids].copy())
        xi = torch.nn.Parameter(torch.zeros_like(th0))
        active_groups = []
        fixed = []
        for r in range(R):
            loc = np.flatnonzero(free[r*B:(r+1)*B])
            if len(loc):
                frozen = np.flatnonzero(~free[r*B:(r+1)*B])
                xf = torch.from_numpy(weights[r, frozen].T @ P[r, frozen])
                active_groups.append((len(loc), xf, torch.from_numpy(weights[r, loc].T.copy())))
            else:
                fixed.append(weights[r].T @ P[r])
        if fixed:
            other = np.vstack(fixed)
            obj_target = torch_T - torch.from_numpy(other.T @ other)
            obj_norm_sq = torch.sum(obj_target * obj_target)
        else:
            obj_target = torch_T
            obj_norm_sq = norm_T_sq_exact
        opt = torch.optim.LBFGS([xi], lr=1., max_iter=max_iters, max_eval=2*max_iters,
                                history_size=24, tolerance_grad=1.e-9, tolerance_change=1.e-12,
                                line_search_fn="strong_wolfe")
        best_e = float("inf")
        best_th = th[ids].copy()
        first, best_grad, evaluations = {}, {}, 0
        def closure():
            nonlocal best_e, best_th, first, best_grad, evaluations
            if time.monotonic() >= stop:
                raise OutOfTime
            opt.zero_grad()
            active = th0 + scale * xi
            u_free = decode_theta_torch64(active)
            p_free = u_free[:, ti] * u_free[:, tj] * ts
            blocks, off = [], 0
            for count, xf, wr in active_groups:
                blocks.append(xf + wr @ p_free[off:off+count])
                off += count
            x = torch.cat(blocks)
            if (not fixed) and use_spectral_T:
                squared = SpectralE2Sq.apply(x, V_pos_t64, V_neg_t64, norm_T_app_sq)
            else:
                squared = ExactFullE2Sq.apply(x, obj_target, obj_norm_sq)
            loss = 1.e4 * squared
            loss.backward()
            value = float(squared.detach())
            evaluations += 1
            if not np.isfinite(value):
                raise FloatingPointError("nonfinite angle objective")
            if value < best_e:
                grad = (xi.grad / scale / 1.e4).detach().numpy()
                best_th = active.detach().numpy().copy()
                snap_d = np.rint(best_th / DELTA_ANG) * DELTA_ANG - best_th
                best_grad = dict(physical_gradient_l2=float(np.linalg.norm(grad)),
                                 inf_norm=float(np.max(np.abs(grad))), positive=int((grad>0).sum()),
                                 negative=int((grad<0).sum()), zero=int((grad==0).sum()),
                                 slope_to_grid=float(np.sum(grad * snap_d)))
                if not first:
                    first = best_grad
                best_e = value
            return loss
        hit_deadline = False
        try:
            opt.step(closure)
        except OutOfTime:
            hit_deadline = True
        new = th.copy()
        new[ids] = best_th
        return new, dict(evals=evaluations, free_rows=len(ids), hit_deadline=hit_deadline,
                         first_gradient=first, best_gradient=best_grad)

    bests = {}
    def archive(label, code, weights, m, source, offset=None):
        offset = W if offset is None else offset
        old = bests.get(label)
        if old is None or m["e2_mha"] < old[0]:
            bests[label] = (m["e2_mha"], code.copy(), weights.copy(), offset.copy())
            save(label, W2=code.astype(np.uint8), w=weights, W=offset,
                 e2_mha=m["e2_mha"], lam_h2=m["lam_h2"], source=source)
            emit("new_best", label=label, source=source, **m)
            if label == "best_hard" and m["e2_mha"] < TARGET_MHA and (old is None or old[0] >= TARGET_MHA):
                emit("hard_target_hit", source=source, target_e2_mha=TARGET_MHA, **m)

    def coupled_snap(th, weights, P, h, risk, chosen, stop):
        # Replacing a single pair-space atom by p+a updates the residual E by
        # az' + za' + k aa', with z=X_r w_b and k=||w_b||^2. Cross terms
        # are evaluated exactly at fixed coefficients and all other current atoms.
        result = words(th)
        x = (weights.transpose(0, 2, 1) @ P).reshape(R*C, M_pair).copy()
        probed = changed = multi = 0
        for idx in chosen[np.argsort(-risk[chosen], kind="stable")]:
            if time.monotonic() >= stop:
                break
            r, b = divmod(int(idx), B)
            nearest = result[idx].copy()
            err = th[idx] / DELTA_ANG - np.rint(th[idx] / DELTA_ANG)
            top = np.argsort(-h[idx]*err**2, kind="stable")[:6]
            step = np.sign(err[top]).astype(int)
            # In each dimension the alternative lies on the other side of th.
            flips = [(j,) for j in range(6)]
            flips += [(j,k) for j in range(4) for k in range(j+1, 4)]
            flips += [tuple(range(6))]
            candidates = np.repeat(nearest[None], len(flips)+1, axis=0)
            for n, ids in enumerate(flips, 1):
                positions = list(ids)
                candidates[n,top[positions]] += step[positions]
            candidates %= MOD
            d = px_atoms(decode_theta_np(candidates * DELTA_ANG)).T - P[r,b]
            wr = weights[r,b]
            z = wr @ x[r*C:(r+1)*C]
            k = float(wr @ wr)
            dx = d @ x.T
            dT = d @ T_64
            aEz = dx @ (x @ z) - dT @ z
            aEa = (dx*dx).sum(1) - (dT*d).sum(1)
            az = d @ z
            aa = (d*d).sum(1)
            delta_sq = (4*aEz + 2*k*aEa + 2*aa*float(z@z) + 2*az**2
                        + 4*k*aa*az + (k*aa)**2)
            win = int(np.argmin(delta_sq))
            if delta_sq[win] >= delta_sq[0]-1.e-15:
                win = 0
            result[idx] = candidates[win]
            x[r*C:(r+1)*C] += wr[:,None]*d[win]
            distance = int(np.count_nonzero(result[idx]!=nearest))
            changed += int(distance>0)
            multi += int(distance>1)
            probed += 1
        return result, dict(scored_rows=probed, changed_rows=changed, multi_coordinate_rows=multi)

    def hard_shadow(th, weights, lock, locked_words, label, stage, stop):
        start = time.monotonic()
        code = words(th)
        assert np.array_equal(code[lock], locked_words[lock])
        p = atoms(code * DELTA_ANG)
        raw = metrics(p, weights)
        fitted, m, rep = profile(p, weights, 2, stop)
        archive("best_" + label, code, fitted, m, stage)
        archive("best_hard", code, fitted, m, stage + "_" + label)
        emit("hard_shadow", stage=stage, label=label, raw=raw, fitted=m, profile=rep,
             seconds=round(time.monotonic()-start, 2))
        return m

    th = encode_u_cont(u.reshape(-1, N))
    lock = np.zeros(R*B, dtype=bool)
    locked_words = np.zeros((R*B, N-1), dtype=np.int64)
    p = atoms(th)
    mixed = metrics(p, w)
    emit("continuous_seed", reported_e2_mha=recorded_seed, **mixed)
    if abs(mixed["e2_mha"]-recorded_seed) > 1.e-3:
        raise ValueError("Continuous S1 seed disagrees with its recorded target error")
    # Exact initial unscaled weight gradients for full squared error. The GN
    # diagonal below uses the half-squared-error convention used for angles.
    seed_x = w.transpose(0, 2, 1) @ p
    xf = seed_x.reshape(R*C, M_pair)
    residual = xf.T @ xf - T_64
    xe = (xf @ residual).reshape(R, C, M_pair)
    wg = 4 * (p @ xe.transpose(0, 2, 1))
    ph = (p*p).sum(2)[:, :, None]
    wh = 2*ph*(seed_x*seed_x).sum(2)[:,None,:] + 2*(p @ seed_x.transpose(0,2,1))**2
    qs = (0., .5, .9, .99, 1.)
    emit("seed_weight_gradient", quantiles=qs, grad_abs=np.quantile(np.abs(wg), qs).tolist(),
         physical_grad_l2=float(np.linalg.norm(wg)), positive=int((wg>0).sum()), negative=int((wg<0).sum()),
         half_squared_gn_diagonal=np.quantile(wh, qs).tolist())
    del residual, xf, xe, wg, wh, ph, seed_x
    hard_shadow(th, w, lock, locked_words, "before", "seed", lock_end)
    hom_path = mounted("hom_best_S1_R9_B111_C48_gnlbfgs.npz", "qcc-chem-lbfgs-hhomotopy-20261201", optional=True)
    if hom_path is not None:
        with np.load(hom_path, allow_pickle=False) as f:
            old_code = f["W2"].astype(np.int64)
            old_w, old_W = f["w"].astype(np.float64), f["W"].astype(np.float64)
            reported = float(f["e2_hard_fit"])
        if (old_code.shape != (R*B, N-1) or old_w.shape != w.shape or old_W.shape != W.shape
                or np.any((old_code<0) | (old_code>=MOD))):
            raise ValueError("Archived S1 homotopy candidate has incompatible shape or words")
        actual = metrics(atoms(old_code*DELTA_ANG), old_w, old_W)
        if abs(actual["e2_mha"]-reported) > 1.e-4:
            raise ValueError(f"Historical candidate failed tree/target replay: {actual} {reported}")
        emit("archive_replay", path=str(hom_path), recorded=reported, measured=actual)
        archive("best_hard", old_code, old_w, actual, "previous_homotopy", old_W)
    else:
        emit("archive_missing", filename="hom_best_S1_R9_B111_C48_gnlbfgs.npz")
    all_locked = False
    for k, count in enumerate(LOCK_COUNTS):
        begin = time.monotonic()
        if bests["best_hard"][0] < TARGET_MHA:
            break
        if begin >= lock_end:
            emit("lock_budget", next_count=count)
            break
        stage = f"lock_{count:03}"
        # Give later stages a fair share of the remaining wall clock. Every
        # phase rechecks its allocation; checkpoints survive a budget stop.
        stage_end = begin + (lock_end-begin)/(len(LOCK_COUNTS)-k)
        span = stage_end-begin
        previous = mixed
        old_code = words(th)
        h = compute_gn_diag_h(th, w)
        delta = np.rint(th / DELTA_ANG) * DELTA_ANG - th
        risk = np.sum(h * delta**2, axis=1)
        chosen = []
        for r in range(R):
            eligible = np.flatnonzero(~lock[r*B:(r+1)*B]) + r*B
            nadd = count - int(lock[r*B:(r+1)*B].sum())
            chosen.extend(eligible[np.argsort(-risk[eligible], kind="stable")[:nadd]])
        chosen = np.asarray(chosen, dtype=int)
        nearest_th = th.copy()
        nearest_th[chosen] = old_code[chosen] * DELTA_ANG
        nearest = metrics(atoms(nearest_th), w)
        proposed, coupled = coupled_snap(th, w, p, h, risk, chosen, begin+.13*span)
        trial_th = th.copy()
        trial_th[chosen] = proposed[chosen]*DELTA_ANG
        trial = metrics(atoms(trial_th), w)
        use_trial = trial["e2_mha"] < nearest["e2_mha"]
        coupled.update(whole_batch_accepted=use_trial, trial_e2_mha=trial["e2_mha"],
                       nearest_e2_mha=nearest["e2_mha"],
                       realized_gain_sq_mha2=nearest["sq_mha2"]-min(trial["sq_mha2"], nearest["sq_mha2"]))
        locked_words[chosen] = (proposed if use_trial else old_code)[chosen]
        lock[chosen] = True
        th[chosen] = locked_words[chosen] * DELTA_ANG
        assert np.array_equal(lock.reshape(R,B).sum(1), np.full(R,count))
        p = atoms(th)
        raw = metrics(p, w)
        emit("snap", stage=stage, previous=previous, raw=raw, added_rows=len(chosen), coupled=coupled,
             risk_sq_mha2=float(risk[chosen].sum()*1.e6),
             increment_sq_mha2=raw["sq_mha2"]-previous["sq_mha2"])
        w, mixed, rep = profile(p, w, 2, begin+.23*span)
        emit("mixed_profile", stage=stage, fitted=mixed, profile=rep,
             increment_sq_mha2=mixed["sq_mha2"]-raw["sq_mha2"])
        before = hard_shadow(th, w, lock, locked_words, "before", stage, begin+.33*span)
        for round_no, fraction in enumerate((.60,.88), 1):
            if bests["best_hard"][0] < TARGET_MHA or lock.all() or time.monotonic() >= begin + fraction*span:
                break
            old_th, m0 = th, mixed
            phase_end = begin+fraction*span
            heal_end = time.monotonic() + .84 * max(0., phase_end-time.monotonic())
            th, stats = heal(th, w, ~lock, p, h, 65, heal_end)
            p = atoms(th)
            physical = metrics(p, w)
            if physical["e2_mha"] > mixed["e2_mha"]:
                th, p, physical = old_th, atoms(old_th), mixed
            w, mixed, rep = profile(p, w, 2, phase_end)
            emit("heal", stage=stage, round=round_no, physical=physical, fitted=mixed,
                 optimizer=stats, profile=rep, increment_sq_mha2=mixed["sq_mha2"]-m0["sq_mha2"])
        if bests["best_hard"][0] < TARGET_MHA:
            after = before
        else:
            after = hard_shadow(th, w, lock, locked_words, "after", stage, stage_end)
        new_code = words(th)
        assert np.array_equal(new_code[lock], locked_words[lock])
        save("mixed_progress", theta=th, locked=lock.reshape(R,B), locked_words=locked_words,
             w=w, W=W, locked_count=count, e2_mha=mixed["e2_mha"])
        if count <= 2:
            save(stage + "_mixed", theta=th, w=w, W=W, locked=lock.reshape(R,B),
                 locked_words=locked_words, added_rows=chosen, e2_mha=mixed["e2_mha"])
        changed = (new_code != old_code)
        emit("stage_done", stage=stage, locked_per_group=count, mixed=mixed, hard_before=before,
             hard_after=after, changed_rows=int(changed.any(1).sum()), changed_angle_words=int(changed.sum()),
             increment_sq_mha2=mixed["sq_mha2"]-previous["sq_mha2"], seconds=round(time.monotonic()-begin,2))
        all_locked = bool(lock.all())

    # Reopen two atoms from the lowest-error hard state, including the replayed archive.
    # Compare against a coefficient-only control from exactly the same incumbent.
    tail_end = end-45
    returns = []
    emit("tail_start", baseline=bests["best_hard"][0], lock_path_complete=all_locked)
    tried_pairs = set()
    for trial in range(48):
        now = time.monotonic()
        if bests["best_hard"][0] < TARGET_MHA:
            break
        if len(returns) >= 12 and sum(returns[-12:]) < .005:
            emit("tail_diminishing_return", comparable_trials=12, gain_mha=sum(returns[-12:]))
            break
        if tail_end-now < 75:
            break
        trial_end = min(tail_end, now+115.)
        _, basecode, basew, W = bests["best_hard"]
        base_th = basecode*DELTA_ANG
        p = atoms(base_th)
        x = (basew.transpose(0,2,1) @ p).reshape(R*C, M_pair)
        e = x.T @ x - T_64
        z = np.einsum("rbc,rcm->rbm", basew, x.reshape(R,C,M_pair)).reshape(R*B, -1)
        # Shortlist atoms by orbital gradient, then screen an exact joint lattice move.
        ez = z @ e
        ud = decode_theta_np(base_th)
        drives = np.stack([px_unpack(ev) @ v for ev,v in zip(ez,ud)])
        tang = drives - (drives*ud).sum(1)[:,None]*ud
        order = np.argsort(-np.linalg.norm(tang, axis=1), kind="stable")[:48]
        half = np.eye(N-1)*(.5*np.pi)
        h = np.ones_like(base_th)
        edited = basecode[order].copy()
        for i, idx in enumerate(order):
            J = .5*(decode_theta_np(base_th[idx]+half)-decode_theta_np(base_th[idx]-half))
            h[idx] = 4*(z[idx]@z[idx])*(J*J).sum(1) + 8*(J@(px_unpack(z[idx])@ud[idx]))**2
            g = 4*J@drives[idx]
            j = int(np.argmax(np.abs(g)*DELTA_ANG-.5*h[idx]*DELTA_ANG**2))
            edited[i,j] = (int(edited[i,j]) + (-1 if g[j]>0 else 1)) % MOD
        d = px_atoms(decode_theta_np(edited*DELTA_ANG)).T - p.reshape(R*B, M_pair)[order]
        row_weights = basew.reshape(R*B,C)[order]
        overlaps = row_weights @ row_weights.T
        v = z[order] + .5*overlaps.diagonal()[:,None]*d
        dE = d @ e
        dd, vv, dv = d@d.T, v@v.T, d@v.T
        cross = 2*(dd*vv + dv*dv.T)
        single = 4*(dE*v).sum(1) + cross.diagonal()
        norm = np.sqrt(np.maximum(0., cross.diagonal()))
        cos = cross / np.maximum(norm[:,None]*norm[None,:], 1.e-300)
        # If two rows share a group, their coefficient overlap t adds
        # t*(d_i d_j.T+d_j d_i.T) to the sum of the two residual updates.
        t = overlaps * ((order//B)[:,None] == (order//B)[None,:])
        a = dd.diagonal()
        b = dv.diagonal()
        correction = (4*t*(dE@d.T + a[:,None]*dv.T + a[None,:]*dv + dd*(b[:,None]+b[None,:]))
                      + 2*t*t*(a[:,None]*a[None,:]+dd**2))
        joint = single[:,None]+single[None,:]+2*cross+correction
        pairs = [(i,j) for i in range(len(order)) for j in range(i+1,len(order))
                 if tuple(sorted((int(order[i]),int(order[j])))) not in tried_pairs]
        if not pairs:
            break
        anti = [(i,j) for i,j in pairs if cos[i,j] < -1.e-8]
        i,j = min(anti or pairs, key=lambda pair: joint[pair])
        positions = np.asarray([i,j])
        ids = order[positions]
        tried_pairs.add(tuple(sorted(map(int,ids))))
        guessed = basecode.copy()
        guessed[ids] = edited[positions]
        screen = dict(residual_cosine=float(cos[i,j]), cross_sq_mha2=float(2.e6*cross[i,j]),
                      joint_increment_sq_mha2=float(1.e6*joint[i,j]), same_group=bool(ids[0]//B==ids[1]//B))
        free = np.zeros(R*B, dtype=bool)
        free[ids] = True
        relaxed, info = heal(base_th, basew, free, p, h, 22, now+.40*(trial_end-now))
        code = words(relaxed)
        for idx in ids:
            if np.array_equal(code[idx], basecode[idx]):
                code[idx] = guessed[idx]
        proposed_p = atoms(code*DELTA_ANG)
        if not np.array_equal(code, guessed):
            guessed_p = atoms(guessed*DELTA_ANG)
            if metrics(guessed_p, basew)["e2_mha"] < metrics(proposed_p, basew)["e2_mha"]:
                code, proposed_p = guessed, guessed_p
        assert np.array_equal(np.flatnonzero((basecode!=code).any(1)), np.sort(ids))
        cw, control, rc = profile(p, basew, 1, now+.68*(trial_end-now))
        label = f"pair_{trial:02}"
        archive("best_hard", basecode, cw, control, label+"_control")
        if bests["best_hard"][0] < TARGET_MHA:
            break
        pw, candidate, rp = profile(proposed_p, basew, 1, trial_end)
        complete = rc["sweeps"][-1]["groups"] == rp["sweeps"][-1]["groups"] == R
        accepted = complete and candidate["e2_mha"] + 1.e-8 < control["e2_mha"]
        if accepted:
            archive("best_hard", code, pw, candidate, label)
        if complete:
            returns.append(max(0.,control["e2_mha"]-candidate["e2_mha"]))
        emit("pair_trial", trial=trial, rows=ids.tolist(), screen=screen, optimizer=info, control=control,
             candidate=candidate, control_profile=rc, pair_profile=rp, accepted=accepted,
             seconds=round(time.monotonic()-now,2))
    emit("done", all_locked=all_locked, locked_per_group=int(lock.sum()//R),
         best_hard_e2_mha=bests["best_hard"][0], tail_pairs=len(tried_pairs),
         best_progressive_before_mha=bests["best_before"][0],
         best_progressive_after_mha=bests.get("best_after", [None])[0],
         predecessor_polished_mha=42.5581, official_verifier_calls=0)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
