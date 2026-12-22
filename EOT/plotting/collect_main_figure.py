"""
Gather the pickles for the main comparison figure into one directory.

Why this exists
---------------
The runs for the three problems were produced at different times, on two
different machines, and they live in three places:

    results/gaussian/
    results/kd_cat/
    results_server/gene/            (pulled from the server)

Selection is by name, and the name is computed from config.yaml -- the same
function main.py uses to decide where to write a run.  So the figure shows
exactly the runs that

    python main.py --problem gaussian
    python main.py --problem kd_cat
    python main.py --problem gene

produce with no --set and no --tag, and a run made with different settings
can never be picked up by accident: it has a different filename and is not
looked for.  (It is also how a tag stopped being needed at all; the earlier
version of this script chose among tagged variants with a preference table.)

Each chosen record is checked against the config that named it, and any
disagreement -- a parameter the record stores differently from what the config
now says -- is printed and written into the manifest rather than silently
accepted.

Nothing is moved, renamed or deleted.  The chosen files are COPIED to
results/figure_main/<problem>/<solver>.pkl, and the provenance of each copy --
source path, iteration count, wall time, final gradient norm -- is written to
manifest.json beside them, so any line in the figure can be traced back to the
file and the run that produced it.

A problem with no runs at all is dropped from the manifest's column order, so
an incomplete set of results gives a one- or two-column figure instead of one
with an empty panel.  A problem that ran but is missing SOME of its solvers is
a different matter -- that quietly changes what the figure claims -- and is
reported as MISSING with a nonzero exit.

Usage
-----
    python plotting/collect_main_figure.py --dry-run     # report only
    python plotting/collect_main_figure.py               # write the copies
    python plotting/collect_main_figure.py --eps 0.001
    python plotting/collect_main_figure.py --problems gaussian gene
"""

import argparse
import inspect
import json
import os
import pickle
import shutil
import sys
import time

import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from main import (build_filename, merge_solver_cfg,                # noqa: E402
                  SOLVER_REGISTRY)

# Where to look for each problem's runs.  Several directories per problem, so a
# rerun pulled from the server lands in the figure whichever of these it goes
# into; earlier directories win ties.
SOURCES = {
    "gaussian": ["results/gaussian"],
    "kd_dog": ["results/kd_dog"],
    "kd_cat": ["results/kd_cat"],
    "kd_coffee": ["results/kd_coffee"],
    "gene": ["results_server/gene", "results/gene"],
}

# Column order of the figure, and the display names for the column titles.
# kd_cat, not kd_dog: the concentrated instance is the one in the paper's
# figure.  kd_dog is collected by asking for it, --problems gaussian kd_dog
# gene.
PROBLEM_ORDER = ["gaussian", "kd_cat", "gene"]
PROBLEM_LABEL = {
    "gaussian": "Gaussian",
    "kd_dog": "Knowledge distillation (dog)",
    "kd_cat": "Knowledge distillation (cat)",
    "kd_coffee": "Knowledge distillation (coffee)",
    "gene": "scRNA (pbmc3k)",
}

# Every solver the figure draws.  Missing ones are reported, not fatal.
SOLVERS = [
    "Sinkhorn", "Newton", "GRN", "SORN", "Sinkhorn_Newton",
    "Newton_Sketch", "SGN", "KCRN", "SSCN", "AGD", "LBFGS",
]

OUTDIR = "results/figure_main"


def repair_time(t, e):
    """Undo the duplicate-zero bug in runs recorded before 2026-12-10.

    Seven of the eleven solvers used to end with

        metrics['time'].pop()
        metrics['time'].insert(0, 0)
        metrics['time'].pop()

    The first pop correctly trims the time list (seeded with 0.0, appended
    once per iteration, so N+1 entries for N errors) down to N.  The insert
    then prepends a SECOND zero and the last pop drops the final real time.
    The result pairs every error with the timestamp of the iteration before
    it, and puts two points at t=0 -- which is why those curves appeared to
    start after their first iteration.

    newton_method (Newton and GRN) never had the extra pair, so in a figure
    the affected curves sat one iteration to the LEFT of the unaffected ones.
    That is not a cosmetic difference: on gene one SORN iteration is ~50 s.

    solvers.py no longer does this, so runs from 2026-12-10 on are already
    right and are returned untouched.  For older ones the repair is exact
    but costs the final point, whose timestamp the last pop() destroyed.
    """
    t, e = list(t), list(e)
    if len(t) > 1 and t[0] == 0 and t[1] == 0:
        t = [0.0] + t[2:]
        e = e[:len(t)]
    return t, e[:len(t)]


def summarise(rec):
    """Iterations, wall time and final gradient norm of one run."""
    m = rec.get("metrics", {})
    t, err = repair_time(m.get("time", []), m.get("error", []))
    return {
        "iters": len(err),
        "wall": float(t[-1]) if t else float("nan"),
        "final_error": float(err[-1]) if err else float("nan"),
    }


def expected_name(cfg, problem, solver, eps):
    """(merged solver settings, filename) for one problem/solver, from config.

    The filename is main.py's, so this is a prediction of where that run was
    written -- not a search.
    """
    block = cfg["problem"][problem]
    sub = {k: v for k, v in block.items() if k != "solvers"}
    per = (block.get("solvers") or {}).get(solver)
    base = next((s for s in cfg["solvers"] if s["name"] == solver), None)
    if base is None:
        return None, None
    merged = merge_solver_cfg(base, per)
    pcfg = {"type": problem, "epsilon": eps, problem: sub}
    return merged, build_filename(merged, pcfg, "")


def find(problem, name):
    """The first SOURCES directory holding `name`, or None."""
    for d in SOURCES[problem]:
        path = os.path.join(d, name)
        if os.path.exists(path):
            return path
    return None


def check(rec, merged, cfg, problem, eps):
    """Ways the stored record disagrees with the config that named it.

    Only differences that could change the numbers are reported:

      * a solver parameter the config sets and the record does not, or sets
        differently.  A parameter the record omits whose config value is the
        function's own default is not a difference -- the run used that value.
      * rank and L_H, but only for the solvers that are handed them.  The
        problem-level rank reaches SORN and the sketching methods and nobody
        else, so a Sinkhorn run recorded under a different rank ran exactly
        the same iteration.

    The run's own `tag` field is reported separately, as provenance: these
    runs were made before their settings were the config's defaults, and the
    field records how they were produced, not a disagreement.
    """
    out = []
    func = SOLVER_REGISTRY[rec.get("solver", merged["name"])][0]
    defaults = {k: v.default for k, v in inspect.signature(func).parameters.items()
                if v.default is not inspect.Parameter.empty}
    want = {k: v for k, v in merged.items() if k not in ("name", "max_time")}
    got = dict(rec.get("solver_params") or {})
    got.pop("max_time", None)
    for k in sorted(set(want) | set(got)):
        if k not in got:
            if defaults.get(k, object()) != want[k]:
                out.append(f"solver_params missing {k}={want[k]!r} "
                           f"(function default {defaults.get(k)!r})")
        elif k not in want:
            if defaults.get(k, object()) != got[k]:
                out.append(f"solver_params has extra {k}={got[k]!r}")
        elif got[k] != want[k]:
            out.append(f"solver_params {k}: run {got[k]!r} != config {want[k]!r}")
    block = cfg["problem"][problem]
    pp = rec.get("problem_params") or {}
    _, rank_param, L_H_param = SOLVER_REGISTRY[rec.get("solver", merged["name"])]
    for k, used in (("rank", rank_param), ("L_H", L_H_param)):
        if used and k in block and pp.get(k) != block[k]:
            out.append(f"problem {k}: run {pp.get(k)!r} != config {block[k]!r}")
    try:
        if abs(float(rec.get("epsilon", -1)) - float(eps)) > 1e-15:
            out.append(f"epsilon: run {rec.get('epsilon')!r} != {eps!r}")
    except (TypeError, ValueError):
        out.append(f"epsilon: run {rec.get('epsilon')!r} unreadable")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", type=float, default=0.01)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--outdir", default=OUTDIR)
    ap.add_argument("--dry-run", action="store_true",
                    help="report the selection; copy nothing")
    ap.add_argument("--problems", nargs="+", default=None,
                    help="columns to collect, in order; default "
                         + " ".join(PROBLEM_ORDER) + ". Use "
                         "'gaussian kd_dog gene' for the dog instead of the "
                         "cat, with --outdir results/figure_main_dog")
    args = ap.parse_args()
    order = args.problems or PROBLEM_ORDER
    unknown = [p for p in order if p not in SOURCES]
    if unknown:
        raise SystemExit(f"unknown problem(s): {unknown}; "
                         f"known: {sorted(SOURCES)}")

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    print(f"selecting the runs {args.config} names, at eps={args.eps}")

    manifest = {
        "epsilon": args.eps,
        "collected": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": os.path.abspath(args.config),
        "problem_order": order,
        "problem_label": PROBLEM_LABEL,
        "runs": {},
    }
    missing, mismatched = [], []
    found = {}

    for problem in order:
        lookups = {}
        for solver in SOLVERS:
            merged, name = expected_name(cfg, problem, solver, args.eps)
            lookups[solver] = (merged, name,
                               find(problem, name) if name else None)
        if not any(path for _, _, path in lookups.values()):
            continue                      # never run: reported below

        print(f"\n=== {problem} ===")
        print(f"  {'solver':17}{'iters':>7}{'wall':>9}{'final |g|':>12}"
              f"   source")
        dest_dir = os.path.join(args.outdir, problem)
        if not args.dry_run:
            os.makedirs(dest_dir, exist_ok=True)

        for solver in SOLVERS:
            merged, name, path = lookups[solver]
            if name is None:
                print(f"  {solver:17}-- not in config's solver list --")
                missing.append(f"{problem}/{solver}")
                continue
            if path is None:
                print(f"  {solver:17}-- MISSING --   expected {name}")
                missing.append(f"{problem}/{solver}")
                continue
            found[problem] = found.get(problem, 0) + 1
            with open(path, "rb") as f:
                rec = pickle.load(f)

            s = summarise(rec)
            print(f"  {solver:17}{s['iters']:7d}{s['wall']:9.1f}"
                  f"{s['final_error']:12.2e}   {path}")
            notes = check(rec, merged, cfg, problem, args.eps)
            if rec.get("tag"):
                print(f"  {'':17}  made as: --tag {rec['tag']}")
            for n in notes:
                print(f"  {'':17}  note: {n}")
            if notes:
                mismatched.append(f"{problem}/{solver}")

            dest = os.path.join(dest_dir, f"{solver}.pkl")
            if not args.dry_run:
                shutil.copy2(path, dest)

            manifest["runs"][f"{problem}/{solver}"] = {
                "problem": problem,
                "solver": solver,
                "tag": rec.get("tag"),
                "variant": None,
                "variant_label": None,
                "source": path,
                "dest": dest,
                "config_solver_params": {k: v for k, v in merged.items()
                                         if k != "name"},
                "config_notes": notes,
                "solver_params": rec.get("solver_params", {}),
                "problem_params": rec.get("problem_params", {}),
                **s,
            }

    # A problem with nothing on disk is dropped from the column order rather
    # than left in it: the plotter draws one column per entry, so leaving it
    # would put an empty panel in the figure.  Its solvers are reported as
    # not-run, not as missing -- "gene was never run here" is a different
    # thing from "gene ran but two of its eleven solvers are absent", and only
    # the second means the figure is quietly incomplete.
    not_run = [p for p in order if not found.get(p)]
    if not_run:
        for p in not_run:
            print(f"\n{p}: no runs on disk -- column dropped. To include it: "
                  f"python main.py --problem {p}")
        missing = [m for m in missing if m.split("/")[0] not in not_run]
    present = [p for p in order if found.get(p)]
    if not present:
        raise SystemExit("\nno runs found for any requested problem; "
                         "nothing to collect")
    manifest["problem_order"] = present
    manifest["problem_order_requested"] = order

    if not args.dry_run:
        os.makedirs(args.outdir, exist_ok=True)
        mpath = os.path.join(args.outdir, "manifest.json")
        with open(mpath, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"\nwrote {len(manifest['runs'])} runs + {mpath}")
    else:
        print(f"\ndry run: would collect {len(manifest['runs'])} runs")

    if mismatched:
        print(f"\nrecord differs from config ({len(mismatched)}): "
              f"{', '.join(mismatched)}")
    if missing:
        print(f"\nMISSING ({len(missing)}):")
        for m in missing:
            print(f"  {m}")
        # Nonzero, so "is this collection complete?" can be answered by
        # running this with --dry-run rather than by reimplementing the
        # filename rules.  Note the manifest above is written first: an
        # incomplete collection is still plottable, just not the paper's.
        sys.exit(1)


if __name__ == "__main__":
    main()
