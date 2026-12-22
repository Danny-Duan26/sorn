"""Solvers, measurement and trial bookkeeping: everything that produces numbers.

The package is three modules, one per stage:

    problems.py     define the problem   (Problem, synthetic, Matrix Market)
    experiments.py  run the experiment   (this file)
    plotting.py     draw the figures

This file holds, in order: the Recorder that times and logs a single run, the
five solvers, and the Study/trial machinery that repeats them and caches the
trajectories.  A Study stores the FULL trajectory of every trial, so any
tolerance is a lookup rather than a re-run: all reported thresholds come from
the same runs with the same seeds and are directly comparable.

"""
import contextlib
import io
import pickle
import time
from pathlib import Path

import numpy as np
import scipy.linalg
import scipy.sparse

METRIC_KEY = {"loss": "losses", "residual": "residuals", "grad": "grads"}
FLOOR = 1e-18


# =========================================================================
# 1.  Recorder: time, flops and metrics for a single run
# =========================================================================

class Recorder:
    """Accumulate a solver trajectory.

    Parameters
    ----------
    problem : Problem
    x0 : ndarray
        Initial iterate; its metrics become the t=0 entry.
    log_growth : float
        >1 thins the log geometrically (use for solvers with very many cheap
        iterations, e.g. Kaczmarz).  1.0 logs every iteration.
    setup_time, setup_flops : float
        One-off cost paid before the first iteration (e.g. forming A^T A).
        Recorded as a SECOND point at t=setup_time holding the same metric
        values, so the curve starts at (0, initial) like every other solver and
        then shows a flat plateau while the setup runs.
    """

    __slots__ = ("prob", "t", "flops", "it", "log_growth", "_next", "converged",
                 "log", "stop_reason")

    def __init__(self, problem, x0, log_growth=1.0, setup_time=0.0,
                 setup_flops=0.0):
        self.prob = problem
        self.t = float(setup_time)
        self.flops = float(setup_flops) / 1e6
        self.it = 0
        self.log_growth = log_growth
        self._next = 1.0
        self.converged = False
        self.stop_reason = "max_iter"
        loss, res, grad = problem.metrics(x0)
        self.log = {"iters": [0], "times": [0.0], "flops": [0.0],
                    "losses": [loss], "residuals": [res], "grads": [grad]}
        if setup_time or setup_flops:
            self.log["iters"].append(0)
            self.log["times"].append(self.t)
            self.log["flops"].append(self.flops)
            self.log["losses"].append(loss)
            self.log["residuals"].append(res)
            self.log["grads"].append(grad)

    def work(self, dt, flops):
        """Charge algorithmic time and flops for one iteration."""
        self.t += dt
        self.flops += flops / 1e6
        self.it += 1

    def due(self):
        return self.it >= self._next

    def record(self, x, force=False):
        """Log the current point.  Returns (rel_loss, rel_residual, rel_grad)."""
        if not (force or self.due()):
            return None
        self._next = max(self._next * self.log_growth, self.it + 1)
        loss, res, grad = self.prob.metrics(x)
        self.log["iters"].append(self.it)
        self.log["times"].append(self.t)
        self.log["flops"].append(self.flops)
        self.log["losses"].append(loss)
        self.log["residuals"].append(res)
        self.log["grads"].append(grad)
        return loss, res, grad

    def finish(self, x, name):
        self.record(x, force=True)
        out = {k: np.asarray(v, dtype=float) for k, v in self.log.items()}
        out["name"] = name
        out["converged"] = self.converged
        out["stop_reason"] = self.stop_reason
        out["setup_time"] = self.log["times"][1] if len(self.log["times"]) > 1 else 0.0
        return out

# =========================================================================
# 2.  Solvers
# =========================================================================

METRIC_INDEX = {"loss": 0, "residual": 1, "grad": 2}


def _check(rec, x, tol, metric):
    """Record and test the stopping metric.  Returns True when converged."""
    vals = rec.record(x)
    if vals is None:
        return False
    if vals[METRIC_INDEX[metric]] <= tol:
        rec.converged = True
        rec.stop_reason = "tolerance"
        return True
    return False


def armijo(prob, x, direction, g, f_cur, c=1e-4, max_bt=50):
    """Backtracking line search shared by every line-search solver.

    Returns (x_new, flops).  Guarantees descent, which makes the loss (and
    hence the residual) monotone for all of them.
    """
    A, b = prob.A, prob.b
    slope = float(g @ direction)
    alpha, flops = 1.0, 0.0
    for _ in range(max_bt):
        xn = x + alpha * direction
        rn = A @ xn - b
        flops += prob.mn2
        if 0.5 * float(rn @ rn) <= f_cur + c * alpha * slope:
            return xn, flops
        alpha *= 0.5
    return x + 1e-4 * direction, flops


# ---------------------------------------------------------------- SORN / RPC

def sorn(prob, tol=1e-8, metric="residual", k=30, L_H=1e-8, a_scale=1.0,
         beta=0.1, hess_mode="auto", max_iter=2000, max_time=np.inf, rng=None,
         log_growth=1.0):
    """Randomly-pivoted-Cholesky quasi-Newton.

    Builds a rank-k factor F of H = A^T A by randomly pivoted Cholesky, then
    takes a Woodbury-preconditioned step  d = -(F F^T + D)^{-1} g.

    hess_mode
        "dense"  form H once (2mn^2), pivot columns are then free slices.
        "lazy"   never form H.  Column s of H is A^T(A[:,s]) for 2mn flops,
                 memoised, so the total is capped at 2mn^2: lazy is never
                 worse than dense in FLOPS, but its k sequential GEMVs run far
                 below GEMM throughput, so dense is often faster in SECONDS.
        "auto"   pick by k and n (a time-oriented heuristic).
    """
    rng = rng or np.random.default_rng()
    A, b, n = prob.A, prob.b, prob.n
    if hess_mode == "auto":
        hess_mode = "dense" if min(6 * k, n) * 3 >= n else "lazy"

    miss = [0]
    t0 = time.perf_counter()
    if hess_mode == "dense":
        H = A.T @ A
        diagH = np.diag(H).copy()
        setup_flops = n * prob.mn2
        col_flops = 0.0

        def column(s):
            return H[:, s].copy()
    else:
        diagH = np.einsum("ij,ij->j", A, A)
        setup_flops = prob.mn2
        col_flops = float(prob.mn2)
        cache = {}

        def column(s):
            c = cache.get(s)
            if c is None:
                c = cache[s] = A.T @ A[:, s]
                miss[0] += 1                      # only a miss costs flops
            return c.copy()
    setup_t = time.perf_counter() - t0

    x = np.zeros(n)
    rec = Recorder(prob, x, log_growth, setup_t, setup_flops)
    trace0 = max(float(diagH.sum()), 1e-300)

    for _ in range(max_iter):
        t0 = time.perf_counter()
        r = A @ x - b
        g = A.T @ r
        flops = 2 * prob.mn2

        # --- randomly pivoted Cholesky -> low-rank factor F ---------------
        # Exhaustion tests are RELATIVE.  Absolute ones (tot < 1e-14,
        # col[s] <= 0) never fire on an exactly low-rank A: the residual
        # diagonal reaches ~1e-14 but stays positive, so the factorisation
        # keeps pivoting on rounding noise and F picks up columns with
        # entries ~1e7, which destroys the Woodbury solve.
        diag = diagH.copy()
        F = np.zeros((n, k))
        for j in range(k):
            pr = np.maximum(diag, 0.0)
            tot = pr.sum()
            if tot <= 1e-12 * trace0:
                F = F[:, :j]
                break
            s = rng.choice(n, p=pr / tot)
            before = miss[0]
            col = column(s)
            flops += col_flops * (miss[0] - before)
            if j > 0:
                col -= F[:, :j] @ F[s, :j]
            if col[s] <= 1e-12 * diagH[s]:
                F = F[:, :j]
                break
            diag = np.maximum(0.0, diag - col ** 2 / col[s])
            F[:, j] = col / np.sqrt(col[s])
        kk = F.shape[1]
        flops += n * kk * (kk - 1) + 5 * n * kk       # sum_j 2nj + bookkeeping

        # --- Woodbury solve  (F F^T + D)^{-1} g ---------------------------
        if kk > 0:
            ad = np.abs(diag)
            D = a_scale * ad + beta * float(ad.max()) + max(L_H * trace0 / n, 1e-300)
            D_inv = 1.0 / D
            DinvF = D_inv[:, None] * F
            inner = np.eye(kk) + F.T @ DinvF         # (kk x n)(n x kk) = 2nk^2
            rhs = F.T @ (D_inv * g)
            direction = -D_inv * g + DinvF @ np.linalg.solve(inner, rhs)
            flops += 2 * n * kk * kk + 2 * kk ** 3 / 3 + 5 * n * kk
        else:
            direction = -g / (np.abs(diag) + 1e-10)

        x, ls = armijo(prob, x, direction, g, 0.5 * float(r @ r))
        rec.work(time.perf_counter() - t0, flops + ls)
        if _check(rec, x, tol, metric):
            break
        if rec.t >= max_time:
            rec.stop_reason = "max_time"
            break
    return x, rec.finish(x, f"SORN k={k}")


# ------------------------------------------------------------------- CGLS

def cgls(prob, tol=1e-8, metric="residual", max_iter=None, max_time=np.inf,
         rng=None, log_growth=1.0):
    """Conjugate gradients on the normal equations.

    Minimises ||Ax-b|| over the expanding Krylov subspace, so the residual is
    monotone and CGLS is residual-optimal there.  Note ||A^T r|| is NOT
    monotone -- it can spike by 10^3 between consecutive iterates -- so a
    gradient-based stopping test on this solver can fire on a transient dip.
    """
    A, b = prob.A, prob.b
    max_iter = max_iter or max(prob.m, prob.n)
    x = np.zeros(prob.n)
    r = b - A @ x
    s = A.T @ r
    p = s.copy()
    gamma = float(s @ s)
    rec = Recorder(prob, x, log_growth)

    for _ in range(max_iter):
        t0 = time.perf_counter()
        q = A @ p
        alpha = gamma / float(q @ q)
        x += alpha * p
        r -= alpha * q
        s = A.T @ r
        gamma_new = float(s @ s)
        p = s + (gamma_new / gamma) * p
        gamma = gamma_new
        rec.work(time.perf_counter() - t0,
                 2 * prob.mn2 + 4 * (prob.m + prob.n))
        if _check(rec, x, tol, metric):
            break
        if rec.t >= max_time:
            rec.stop_reason = "max_time"
            break
    return x, rec.finish(x, "CGLS")


# --------------------------------------------------------------- Kaczmarz

def kaczmarz(prob, tol=1e-8, metric="residual", max_iter=500000,
             max_time=np.inf, rng=None, log_growth=1.03, randomized=True):
    """Randomized Kaczmarz: one row projection per iteration.
    """
    rng = rng or np.random.default_rng()
    A, b, n = prob.A, prob.b, prob.n
    x = np.zeros(n)
    row_norms = np.einsum("ij,ij->i", A, A)
    probs = row_norms / row_norms.sum()
    rec = Recorder(prob, x, log_growth)

    for it in range(max_iter):
        t0 = time.perf_counter()
        i = rng.choice(prob.m, p=probs) if randomized else it % prob.m
        x += ((b[i] - A[i] @ x) / row_norms[i]) * A[i]
        rec.work(time.perf_counter() - t0, 3 * n)
        if _check(rec, x, tol, metric):
            break
        if rec.t >= max_time:
            rec.stop_reason = "max_time"
            break
    return x, rec.finish(x, "Kaczmarz")


# -------------------------------------------------------------------- GRN

def grn(prob, tol=1e-8, metric="residual", L_H=0.0, reg_power=0.5,
        max_iter=200, max_time=np.inf, rng=None, log_growth=1.0):
    """Gradient-regularized Newton:  d = -(H + lambda I)^{-1} g.

    lambda = L_H * ||g||^reg_power.  For a QUADRATIC objective the Hessian is
    constant, so its Lipschitz modulus is zero and the theory sets L_H = 0 --
    GRN then reduces to one exact normal-equations solve.  That is the default.

    On a rank-deficient A, lambda = 0 leaves A^T A singular; the Cholesky then
    fails and the code falls back to lstsq (reported).  Use a small positive
    L_H (e.g. 1e-6) on such problems: it keeps the system definite and is
    usually faster than the fallback.
    """
    A, b, n = prob.A, prob.b, prob.n
    t0 = time.perf_counter()
    H = A.T @ A                                   # constant: formed once
    setup_t = time.perf_counter() - t0
    setup_flops = n * prob.mn2

    x = np.zeros(n)
    rec = Recorder(prob, x, log_growth, setup_t, setup_flops)
    fallbacks = 0
    eye = np.eye(n)

    for _ in range(max_iter):
        t0 = time.perf_counter()
        r = A @ x - b
        g = A.T @ r
        flops = 2 * prob.mn2
        lam = L_H * float(np.linalg.norm(g)) ** reg_power
        M = H + lam * eye if lam else H
        try:
            direction = scipy.linalg.cho_solve(
                scipy.linalg.cho_factor(M, lower=True, check_finite=False),
                -g, check_finite=False)
            flops += n ** 3 / 3 + 2 * n ** 2
        except np.linalg.LinAlgError:
            direction = np.linalg.lstsq(M, -g, rcond=None)[0]
            flops += 2 * n ** 3
            fallbacks += 1
        x, ls = armijo(prob, x, direction, g, 0.5 * float(r @ r))
        rec.work(time.perf_counter() - t0, flops + ls)
        if _check(rec, x, tol, metric):
            break
        if rec.t >= max_time:
            rec.stop_reason = "max_time"
            break
    log = rec.finish(x, "GRN")
    log["cholesky_fallbacks"] = fallbacks
    return x, log


# ---------------------------------------------------------- Newton sketch

def newton_sketch(prob, tol=1e-8, metric="residual", sketch_dim=150,
                  sketch_type="block", max_iter=20000, max_time=np.inf,
                  rng=None, log_growth=1.0):
    """Block-coordinate Newton sketch:  d = S (S^T H S)^{-1} (-S^T g).

    S is n x s, so the VARIABLES are sketched, not the rows of A -- every
    equation is retained and the Hessian restricted to range(S) is EXACT.
    The step is the exact minimiser of the quadratic model over range(S)
    (not the projection of the full Newton step), so for a quadratic each
    iteration is an exact subspace minimisation and the loss is monotone.

    sketch_type
        "block"     one 1 per row of S
        "coord"     one 1 per COLUMN of S
        "gaussian"  dense S

    S^T H S = (A S)^T (A S), so H is never formed.
    """
    rng = rng or np.random.default_rng()
    A, b, n = prob.A, prob.b, prob.n
    s_dim = int(min(sketch_dim, n))
    x = np.zeros(n)
    rec = Recorder(prob, x, log_growth)

    for _ in range(max_iter):
        t0 = time.perf_counter()
        r = A @ x - b
        g = A.T @ r
        flops = 2 * prob.mn2

        if sketch_type == "gaussian":
            S = rng.standard_normal((n, s_dim)) / np.sqrt(s_dim)
            AS = A @ S
            STg = S.T @ g
            flops += 2 * prob.m * n * s_dim
        elif sketch_type == "coord":
            cols = rng.choice(n, size=s_dim, replace=False)
            S = scipy.sparse.csc_matrix(
                (np.ones(s_dim), (cols, np.arange(s_dim))), shape=(n, s_dim))
            AS = np.ascontiguousarray(A[:, cols])
            STg = g[cols]
            # a gather, not an arithmetic op: no flops charged
        else:
            groups = rng.integers(0, s_dim, size=n)
            S = scipy.sparse.csc_matrix(
                (np.ones(n), (np.arange(n), groups)), shape=(n, s_dim))
            AS = (S.T @ A.T).T
            STg = S.T @ g
            flops += prob.m * n
        STHS = AS.T @ AS
        flops += 2 * prob.m * s_dim ** 2

        try:
            z = scipy.linalg.cho_solve(
                scipy.linalg.cho_factor(STHS, lower=True, check_finite=False),
                -STg, check_finite=False)
            flops += s_dim ** 3 / 3 + 2 * s_dim ** 2
        except np.linalg.LinAlgError:
            z = np.linalg.lstsq(STHS, -STg, rcond=None)[0]
            flops += 2 * s_dim ** 3
        direction = S @ z

        x, ls = armijo(prob, x, direction, g, 0.5 * float(r @ r))
        rec.work(time.perf_counter() - t0, flops + ls)
        if _check(rec, x, tol, metric):
            break
        if rec.t >= max_time:
            rec.stop_reason = "max_time"
            break
    # RSN: randomized subspace Newton, the short name used in the literature
    label = {"block": "RSN", "coord": "RSN (coord)"}.get(
        sketch_type, "RSN (Gaussian)")
    return x, rec.finish(x, f"{label} s={s_dim}")


SOLVERS = {"sorn": sorn, "cgls": cgls, "kaczmarz": kaczmarz, "grn": grn,
           "sketch": newton_sketch}

# =========================================================================
# 3.  Trials, aggregation and the Study cache
# =========================================================================

def run_trials(problem, solver, trials=5, seed0=100, warmup=True, **kw):
    """Run `solver` `trials` times and return the list of trajectories.

    Deterministic solvers (cgls, grn) produce identical iterates every time;
    the repeats then measure only timing variance, which is still worth having.
    A warm-up run is executed and DISCARDED: the first call pays BLAS page-in
    and can be several times slower, which would swamp millisecond-scale gaps.
    """
    fn = SOLVERS[solver] if isinstance(solver, str) else solver
    out = []
    with contextlib.redirect_stdout(io.StringIO()):
        if warmup:
            fn(problem, rng=np.random.default_rng(seed0), **kw)
        for i in range(trials):
            out.append(fn(problem, rng=np.random.default_rng(seed0 + i), **kw)[1])
    return out


STATS = ("median", "mean", "geomean")


def aggregate(trajectories, xkey="iters", metric="loss", n_grid=400,
              stat="median"):
    """Resample trials onto a common grid; return (grid, centre, lo, hi).

    `lo`/`hi` are the pointwise MIN and MAX across trials.

    `stat` picks the centre line:

    * "median" (default) -- the typical trial at each x.  Robust to a single
      straggler, and identical whether taken in log space or linear space,
      since the median commutes with a monotone transform.  It also matches
      the statistic the cost tables report.
    * "mean" -- the plain arithmetic average.  On a log axis this is pulled
      to the worst trial: the average of 1e-8 and 1e-2 is 5e-3, which rides
      the top of the band.  One slow trial then shows up as a flat shelf in
      the centre line that no individual run ever traced.
    * "geomean" -- the average of log10, exponentiated.

    Resampling is ALWAYS done on log10(y), whichever statistic is chosen:
    these curves fall many decades between logged points, and interpolating
    them linearly would draw a solver as flat until it suddenly drops.

    A trial that stopped on its tolerance is held at its final value past its
    own endpoint (it really did stay there).  A trial stopped by a budget
    becomes NaN past its endpoint and abstains, rather than voting its last,
    worst value across the rest of the axis.
    """
    ykey = METRIC_KEY[metric]
    xs = [np.asarray(t[xkey], float) for t in trajectories]
    ys = [np.asarray(t[ykey], float) for t in trajectories]
    ok = [bool(t["converged"]) for t in trajectories]

    grid = np.linspace(0.0, max(x[-1] for x in xs), n_grid)
    curves = []
    for x, y, conv in zip(xs, ys, ok):
        v = np.log10(np.maximum(y, FLOOR))
        ci = np.interp(grid, x, v)
        ci[grid < x[0]] = np.nan                # no data before the run began
        if not conv:
            ci[grid > x[-1]] = np.nan           # do not fabricate a tail
        curves.append(ci)
    C = np.asarray(curves)

    valid = np.any(np.isfinite(C), axis=0)
    mean = np.full(grid.shape, np.nan)   # the centre line, per `stat`
    lo = np.full(grid.shape, np.nan)
    hi = np.full(grid.shape, np.nan)
    L = 10.0 ** C                       # back to the metric's own units
    if stat not in STATS:
        raise ValueError(f"stat must be one of {STATS}, got {stat!r}")
    if stat == "median":
        mean[valid] = np.nanmedian(L[:, valid], axis=0)
    elif stat == "mean":
        mean[valid] = np.nanmean(L[:, valid], axis=0)
    else:
        mean[valid] = 10.0 ** np.nanmean(C[:, valid], axis=0)
    lo[valid] = np.nanmin(L[:, valid], axis=0)
    hi[valid] = np.nanmax(L[:, valid], axis=0)
    return grid, mean, lo, hi


def _crossing(traj, xkey, ykey, tol):
    """Where a trajectory first reaches tol, log-interpolated between points."""
    y = np.asarray(traj[ykey], float)
    x = np.asarray(traj[xkey], float)
    below = np.nonzero(y <= tol)[0]
    if len(below) == 0:
        return None
    j = below[0]
    if j == 0:
        return x[0]
    a = np.log10(max(y[j - 1], FLOOR))
    c = np.log10(max(y[j], FLOOR))
    t = np.log10(tol)
    w = (a - t) / (a - c) if a != c else 1.0
    return x[j - 1] + w * (x[j] - x[j - 1])


def cost_to_tolerance(trajectories, tol, metric="loss"):
    """Cost to reach `tol`, as mean / min / max / median over trials.

    Returns a dict with one entry per axis plus `reached` and `n_trials`.
    Statistics are computed only over the trials that reached the tolerance;
    always read them alongside `reached`, since a partial result is
    survivorship-biased (the trials that failed were the slow ones).
    """
    ykey = METRIC_KEY[metric]
    out = {"n_trials": len(trajectories)}
    hit = None
    for axis in ("iters", "times", "flops"):
        vals = [_crossing(t, axis, ykey, tol) for t in trajectories]
        good = [v for v in vals if v is not None]
        hit = len(good)
        if good:
            out[axis] = {"mean": float(np.mean(good)), "min": float(np.min(good)),
                         "max": float(np.max(good)), "median": float(np.median(good))}
        else:
            out[axis] = None
    out["reached"] = hit
    out["floor"] = float(np.median([np.asarray(t[ykey]).min()
                                    for t in trajectories]))
    return out


class _ProblemStub:
    """Stands in for a Problem inside a saved Study (no A, no b)."""

    __slots__ = ("name", "m", "n", "b_norm", "g0", "f0")

    def __init__(self, name, m, n, b_norm, g0, f0):
        self.name, self.m, self.n = name, m, n
        self.b_norm, self.g0, self.f0 = b_norm, g0, f0

    def absolute(self, rel_residual):
        return rel_residual * self.b_norm

    def __repr__(self):
        return f"Problem({self.name!r}, {self.m}x{self.n}) [stub]"


class Study:
    """A problem plus a named collection of multi-trial solver runs."""

    def __init__(self, problem, trials=5):
        self.problem = problem
        self.trials = trials
        self.runs = {}
        self.meta = {"created": time.strftime("%Y-%m-%d %H:%M"),
                     "reference": problem.reference(),
                     "numerical_rank": problem.numerical_rank()}

    def add(self, label, solver, seed0=100, trials=None, **kw):
        """Add a multi-trial run.

        `trials` overrides the study default.  Use trials=1 for a solver with
        no random component (cgls, grn): its iterates are identical every
        time, so repeats only resample timing noise and a min..max band drawn
        from them would imply a spread the method does not have.
        """
        if label in self.runs:
            return self
        self.runs[label] = run_trials(self.problem, solver,
                                      trials=trials or self.trials,
                                      seed0=seed0, **kw)
        return self

    def cost(self, label, tol, metric="loss"):
        return cost_to_tolerance(self.runs[label], tol, metric)

    def table(self, tol, metric="loss", labels=None, stat="median"):
        """Rows of (label, iters, time_ms, Mflop, reached, n) at `tol`."""
        rows = []
        for lab in (labels or self.runs):
            c = cost_to_tolerance(self.runs[lab], tol, metric)
            if c["iters"] is None:
                rows.append((lab, None, None, None, c["reached"],
                             c["n_trials"], c["floor"]))
            else:
                rows.append((lab, c["iters"][stat], c["times"][stat] * 1e3,
                             c["flops"][stat], c["reached"], c["n_trials"],
                             c["floor"]))
        return rows

    # A Study pickle must not carry the matrix: A alone is 40 MB for a
    # 5000x1000 problem, and nothing downstream (tables, plots) needs it.
    # Keep a lightweight stub with the fields plotting and reporting use.
    def __getstate__(self):
        st = self.__dict__.copy()
        p = st["problem"]
        st["problem"] = _ProblemStub(p.name, p.m, p.n, p.b_norm, p.g0, p.f0)
        return st

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self, fh)
        return path

    def __repr__(self):
        return (f"Study({self.problem.name!r}, {len(self.runs)} runs, "
                f"{self.trials} trials)")


def load_study(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)
