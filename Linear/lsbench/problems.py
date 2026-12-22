"""Least-squares problems and the metrics every solver is judged by."""
import numpy as np
import scipy.io


class Problem:
    """min_x 0.5 ||A x - b||^2, with the normalisations used for reporting.

    All three metrics are RELATIVE and equal 1.0 at x = 0, so they mean the
    same thing across problems of different scale.  (An absolute tolerance
    silently encodes the scale of b: multiplying b by 10 changes the measured
    cost by 20x at fixed absolute tolerance, and by nothing at fixed relative
    tolerance.)
    """

    def __init__(self, A, b, name="problem"):
        self.A = np.ascontiguousarray(A, dtype=np.float64)
        self.b = np.ascontiguousarray(b, dtype=np.float64)
        self.name = name
        self.m, self.n = self.A.shape
        self.g0 = float(np.linalg.norm(self.A.T @ self.b))   # ||grad|| at x=0
        self.b_norm = float(np.linalg.norm(self.b))
        self.f0 = 0.5 * self.b_norm ** 2
        self.mn2 = 2.0 * self.m * self.n                     # flops of one matvec

    def metrics(self, x):
        """(relative loss, relative residual, relative gradient) at x."""
        r = self.A @ x - self.b
        rn = float(np.linalg.norm(r))
        return (0.5 * rn * rn / self.f0,
                rn / self.b_norm,
                float(np.linalg.norm(self.A.T @ r)) / self.g0)

    def absolute(self, rel_residual):
        """Convert a relative residual to ||Ax-b||."""
        return rel_residual * self.b_norm

    def spectrum(self):
        return np.linalg.svd(self.A, compute_uv=False)

    def numerical_rank(self, rtol=1e-10):
        s = self.spectrum()
        return int((s > s[0] * rtol).sum())

    def reference(self):
        """What a backward-stable direct solver (LAPACK) achieves here.

        Nothing below this level is meaningful in double precision; use it to
        sanity-check that a reported tolerance is actually attainable.
        """
        x = np.linalg.lstsq(self.A, self.b, rcond=None)[0]
        loss, res, grad = self.metrics(x)
        return {"rel_loss": loss, "rel_residual": res, "rel_grad": grad}

    def __repr__(self):
        return f"Problem({self.name!r}, {self.m}x{self.n})"


def synthetic_low_rank(m=5000, n=1000, rank=15, noise_level=1e-5, seed=0,
                       sigma_max=100.0, sigma_min=1.0, name=None):
    """Tall matrix with `rank` dominant singular values plus an isotropic tail.

    The tail matters: with noise_level > 0 the matrix is numerically full rank
    and the spectrum has a floor near noise_level*(sqrt(m)+sqrt(n)), which is
    what limits how far any solver can drive the residual.
    """
    rng = np.random.default_rng(seed)
    U, _ = np.linalg.qr(rng.standard_normal((m, rank)))
    V, _ = np.linalg.qr(rng.standard_normal((n, rank)))
    A = U @ np.diag(np.linspace(sigma_max, sigma_min, rank)) @ V.T
    if noise_level:
        A = A + noise_level * rng.standard_normal((m, n))
    return A, name or f"synthetic {m}x{n} rank {rank}"


def from_matrix_market(path, name=None):
    from pathlib import Path
    A = scipy.io.mmread(str(path))
    A = A.toarray() if hasattr(A, "toarray") else np.asarray(A)
    return np.asarray(A, dtype=np.float64), name or Path(path).stem


def make_problem(kind="synthetic", rhs_seed=1, rhs_scale=10.0, **kw):
    """Build a Problem with a consistent right-hand side b = A x_truth.

    The system is CONSISTENT, so the residual goes to zero and `rel_residual`
    is a meaningful accuracy measure.  For inconsistent data use the excess
    loss instead, since rel_loss then floors at f*/f0.
    """
    if kind == "synthetic":
        A, name = synthetic_low_rank(**kw)
    elif kind == "matrix_market":
        A, name = from_matrix_market(**kw)
    else:
        raise ValueError(f"unknown problem kind {kind!r}")
    x_truth = rhs_scale * np.random.default_rng(rhs_seed).standard_normal(A.shape[1])
    return Problem(A, A @ x_truth, name=name)
