#!/usr/bin/env python
"""Why k is set where it is: the Hessian's diagonal mass concentrates.

SORN approximates the EOT dual Hessian

    J_F = (1/eps) [[Diag(P1), P], [P^T, Diag(P^T 1)]]

by a rank-k randomly pivoted Cholesky factor.  RPC samples pivots with
probability proportional to the diagonal, so the rank it needs is governed by
how fast the sorted diagonal decays: if r coordinates already carry 99% of the
trace, a sketch of rank >= r sees essentially all of the curvature, and
raising k past that buys nothing.  That is the whole justification for the k
in each experiment, and this script measures it.

Method.  Run a few Sinkhorn sweeps to get off theta = 0 -- at theta = 0 the
kernel is exp(-C/eps), which is extremely peaked and says more about the cost
matrix than about the Hessian at a relevant iterate -- then read the diagonal
there.  It is available for free from the scaling vectors:

    diag = [u * (K v) ; v * (K^T u)] / eps,

since exp((f_i + g_j - C_ij)/eps) = u_i K_ij v_j.  No second n x n matrix is
built, which matters at 11139 genes where one is already ~1 GB.

How many sweeps, and why it is not a free choice.  Measured at eps = 0.01:

    problem    r(99%) @10    r(99%) @50
    gaussian         22            21      stable
    gene           1709          1711      stable
    KD              130            90      44% apart

Gaussian and gene are insensitive, KD is not: its diagonal has a long tail
(r(99.9%) falls from 743 to 481 over the same sweeps) that keeps sharpening
as Sinkhorn converges, so an early read overstates the rank needed.  The
default is therefore 50, not 10.  Quote the sweep count whenever r is
quoted -- for KD it changes the answer.

    python plotting/hessian_rank_profile.py
    python plotting/hessian_rank_profile.py --sweeps 50 --problems gene
"""
import argparse
import os
import pickle
import sys

import numpy as np
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from problems import build_problem                                # noqa: E402

PROBLEMS = ["gaussian", "kd_cat", "gene"]
# kd_dog and kd_coffee are not in the default list: kd_cat is the instance in
# the figure, so ask for the others explicitly, e.g.
#     --problems gaussian kd_dog gene
OUT = "results/hessian_rank_profile.pkl"


def profile(a, b, C, eps, sweeps):
    """Sorted Hessian diagonal and its cumulative fraction, after `sweeps`."""
    n = len(a)
    with np.errstate(over="ignore", under="ignore"):
        K = np.exp(-C / eps)
    u = np.ones(n)
    v = np.ones(n)
    for _ in range(sweeps):
        v = b / np.maximum(K.T @ u, 1e-300)
        u = a / np.maximum(K @ v, 1e-300)
    row = u * (K @ v)          # (P 1)_i
    col = v * (K.T @ u)        # (P^T 1)_j
    del K
    d = np.concatenate([row, col]) / eps
    d = np.sort(np.maximum(d, 0.0))[::-1]
    total = d.sum()
    if not np.isfinite(total) or total <= 0:
        raise SystemExit("Hessian diagonal is degenerate; check eps")
    return d, np.cumsum(d) / total


def r_at(cum, frac):
    """Smallest rank whose diagonal mass reaches `frac` of the trace."""
    i = np.searchsorted(cum, frac)
    return int(min(i + 1, len(cum)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", default=PROBLEMS)
    ap.add_argument("--epsilon", type=float, default=0.01,
                    help="must match the figure this feeds; the main "
                         "comparison is at 0.01")
    ap.add_argument("--sweeps", type=int, default=50,
                    help="Sinkhorn sweeps before the diagonal is read. 50, "
                         "not 10: see the table in the module docstring, "
                         "where KD moves 44%% between the two.")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--force", action="store_true",
                    help="recompute problems already in the cache")
    args = ap.parse_args()

    store = {}
    if os.path.exists(args.out):
        store = pickle.load(open(args.out, "rb"))

    base = yaml.safe_load(open(args.config))["problem"]
    for name in args.problems:
        key = (name, args.epsilon, args.sweeps)
        if key in store and not args.force:
            print(f"{name}: cached, skipping (--force to redo)")
            continue
        cfg = dict(base)
        cfg["type"] = name
        cfg["epsilon"] = args.epsilon
        a, b, C = build_problem(cfg)
        k = base.get(name, {}).get("rank")
        d, cum = profile(a, b, C, args.epsilon, args.sweeps)
        dim = len(d)
        store[key] = {"diag": d, "cum": cum, "dim": dim, "k": k,
                      "epsilon": args.epsilon, "sweeps": args.sweeps,
                      "r99": r_at(cum, 0.99), "r999": r_at(cum, 0.999),
                      "r90": r_at(cum, 0.90)}
        s = store[key]
        print(f"{name:24} dim={dim:<7} r(90%)={s['r90']:<6} "
              f"r(99%)={s['r99']:<6} ({100*s['r99']/dim:.1f}% of dim)  "
              f"r(99.9%)={s['r999']:<6} k used={k}")
        del a, b, C
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        pickle.dump(store, open(args.out, "wb"))

    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
