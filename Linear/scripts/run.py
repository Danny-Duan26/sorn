#!/usr/bin/env python3
"""Run all methods on both problems and draw figures/overview_k170.png.

    python scripts/run.py               # resumes from figures/*.pkl if present
    python scripts/run.py --force       # re-run everything
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib                                              # noqa: E402
matplotlib.use("Agg")
import numpy as np                                             # noqa: E402

from lsbench.problems import make_problem                      # noqa: E402
from lsbench.experiments import Study, load_study              # noqa: E402
from lsbench import plotting                                   # noqa: E402

RECORD_TOL = 1e-11
RECORD_METRIC = "residual"
FIG = ROOT / "figures"

MARAGAL = dict(kind="matrix_market", path=str(ROOT / "data" / "Maragal_2.mtx"))
SYNTHETIC = dict(kind="synthetic", m=5000, n=1000, rank=15, noise_level=1e-5)

PROBLEMS = {
    "synthetic": dict(
        title="Synthetic", problem=SYNTHETIC,
        k=30, sketch_dim=30, grn_L_H=0.0, hess="dense", tol_abs=1e-4,
        caps=dict(sorn=600, cgls=600, kaczmarz=400000, grn=40, sketch=60000),
        secs=dict(sorn=30, cgls=30, grn=30, sketch=90, kaczmarz=20)),
    "maragal170": dict(
        title="Maragal_2  (k = 170)", problem=MARAGAL,
        k=170, sketch_dim=170, grn_L_H=1e-6, hess="auto", tol_abs=1e-4,
        caps=dict(sorn=400, cgls=1500, kaczmarz=400000, grn=40, sketch=60000),
        secs=dict(sorn=30, cgls=30, grn=30, sketch=90, kaczmarz=20)),
}


def build(name, trials, force):
    cfg = PROBLEMS[name]
    cache = FIG / f"study_{name}.pkl"
    prob = make_problem(**cfg["problem"])
    if cache.exists() and not force:
        st = load_study(cache)
        st.problem = prob
        print(f"{name}: resuming {cache.name} ({len(st.runs)} run(s) done)")
    else:
        st = Study(prob, trials=trials)
        print(f"{name}: {prob}  numerical rank {prob.numerical_rank()}")

    def step(label, solver, **kw):
        if label in st.runs:
            return
        st.add(label, solver, tol=RECORD_TOL, metric=RECORD_METRIC, **kw)
        st.save(cache)
        print(f"  ran {label}")

    caps, secs = cfg["caps"], cfg["secs"]
    step(f"SORN k={cfg['k']}", "sorn", k=cfg["k"], hess_mode=cfg["hess"],
         max_iter=caps["sorn"], max_time=secs["sorn"])
    step("CGLS", "cgls", trials=1, max_iter=caps["cgls"], max_time=secs["cgls"])
    step("GRN", "grn", trials=1, L_H=cfg["grn_L_H"], max_iter=caps["grn"],
         max_time=secs["grn"])
    step(f"RSN s={cfg['sketch_dim']}", "sketch", sketch_dim=cfg["sketch_dim"],
         max_iter=caps["sketch"], max_time=secs["sketch"])
    step("Kaczmarz", "kaczmarz", max_iter=caps["kaczmarz"],
         max_time=secs["kaczmarz"])
    return st


def spectrum(prob, name):
    f = FIG / f"spectrum_{name}.npy"
    if f.exists():
        return np.load(f)
    s = prob.spectrum()
    np.save(f, s)
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--trials", type=int, default=10)
    ap.add_argument("--force", action="store_true", help="ignore cached runs")
    a = ap.parse_args()

    FIG.mkdir(exist_ok=True)
    rows = []
    for name, cfg in PROBLEMS.items():
        st = build(name, a.trials, a.force)
        tol = (cfg["tol_abs"] / st.problem.b_norm) ** 2
        plotting.print_table(st, tol)
        rows.append(dict(study=st, tol=tol, spectrum=spectrum(st.problem, name),
                         title=cfg["title"]))

    out = FIG / "overview_k170.png"
    plotting.plot_overview(rows, outfile=out)
    print(f"\nwrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
