"""
Experiment runner.

Usage:
    python main.py --problem gaussian
    python main.py --problem gaussian --skip Sinkhorn Newton
    python main.py --problem gaussian --only SORN KCRN
    python main.py --problem gaussian --config config.yaml  # explicit config path

Any config value can be overridden from the command line with --set, using a
dotted path. The value is parsed as YAML, so types come out right:

    python main.py --problem gaussian --set problem.epsilon=0.001
    python main.py --problem gaussian --set problem.gaussian.rank=50 --tag k50
    python main.py --problem gaussian --set problem.gaussian.truncate=50 \
                                      --set problem.gaussian.delta=1e-4

A solver's settings can differ per problem.  The global `solvers:` list holds
the defaults; a `solvers:` mapping inside a problem block overrides them for
that problem only, and a null value drops a key so the solver's own default
applies:

    problem:
      gene:
        solvers:
          Sinkhorn: {max_iter: 5000}
          LBFGS:    {max_iter: 5000, m: null, H0: null}

This is what lets `python main.py --problem <p>` reproduce a published figure
with no --set and no --tag: every budget that figure used lives in the config,
under the problem it belongs to.

Sweeps need no extra machinery -- loop in the shell, and give each run a --tag
so the results do not overwrite one another:

    for g in 0.01 0.005 0.001; do
        python main.py --problem gaussian --set problem.epsilon=$g --tag eps$g
    done

For each solver listed in the config, runs it on the chosen problem and saves
metrics to results/{problem}/{solver}_{problem}_eps{epsilon}_{params}[_{tag}].pkl
"""

import argparse
import inspect
import os
import pickle
import yaml

from problems import build_problem
from solvers import (
    sinkhorn_algorithm,
    sinkhorn_log_algorithm,
    newton_method,
    ron_method,
    sinkhorn_newton_method,
    newton_sketch_method,
    sgn_method,
    kcrn_method,
    sscn_method,
    agd_method,
    lbfgs_method,
)

# name -> (function, rank_param_or_None, L_H_param_or_None)
#
# Solver arguments come from the solver's own config block, filtered against
# the function signature, so any argument a solver accepts (max_iter, tol,
# warm_start_iter, ...) can be set in config.yaml or with --set. rank and L_H
# are taken from the problem block, since they are tied to the problem.
SOLVER_REGISTRY = {
    "Sinkhorn":        (sinkhorn_algorithm,    None,           None),
    "Sinkhorn_Log":    (sinkhorn_log_algorithm, None,          None),
    "Newton":          (newton_method,         None,           None),
    "GRN":             (newton_method,         None,           "L_H"),
    "SORN":            (ron_method,            "k",            "L_H"),
    "Sinkhorn_Newton": (sinkhorn_newton_method, None,          None),
    "Newton_Sketch":   (newton_sketch_method,  "sketch_dim",   None),
    "SGN":             (sgn_method,            "sketch_dim",   None),
    "KCRN":            (kcrn_method,           "lanczos_iter", None),
    "SSCN":            (sscn_method,           "sketch_dim",   None),
    "AGD":             (agd_method,            None,           None),
    "LBFGS":           (lbfgs_method,          None,           None),
}


def _descend(node, key, dotted):
    """One step of a dotted path. Integer keys index lists; names index dicts.

    Solver blocks are a list, so a name is also accepted there and matched
    against the solver's "name" field: solvers.SORN.max_iter works as well as
    solvers.3.max_iter.
    """
    if isinstance(node, list):
        if key.lstrip("-").isdigit():
            return node[int(key)]
        for item in node:
            if isinstance(item, dict) and item.get("name") == key:
                return item
        raise KeyError(f"--set {dotted}: no list entry named {key!r}")
    if not isinstance(node, dict) or key not in node:
        raise KeyError(f"--set {dotted}: no config section {key!r}")
    return node[key]


def set_by_path(cfg, dotted, raw):
    """cfg["a"]["b"] = yaml(raw), for dotted == "a.b". Used by --set.

    Supports list indices and solver names, so all of these work:
        problem.epsilon=0.001
        problem.gaussian.rank=50
        solvers.SORN.max_iter=200
        solvers.0.max_iter=200
    """
    keys = dotted.split(".")
    node = cfg
    for k in keys[:-1]:
        node = _descend(node, k, dotted)
    last = keys[-1]
    if isinstance(node, list):
        node[int(last)] = yaml.safe_load(raw)
        return
    if last not in node:
        print(f"  [note] --set {dotted} adds a key not present in the config")
    node[last] = yaml.safe_load(raw)


def merge_solver_cfg(base, override):
    """Per-problem solver settings merged over the global ones.

    A null in the override drops the key, so a problem can ask for the
    solver's own default and get a filename that does not name the parameter
    -- which is how the gene L-BFGS run, made before the defaults moved, is
    expressed without reintroducing a tag.
    """
    out = dict(base)
    for k, v in (override or {}).items():
        if v is None:
            out.pop(k, None)
        else:
            out[k] = v
    return out


def build_filename(solver_cfg, problem_cfg, results_dir, tag=None):
    """Build a deterministic result filename from config values.

    Problem-level solver parameters (rank, L_H) are included, so runs that
    differ only in those do not overwrite one another.
    """
    name = solver_cfg["name"]
    ptype = problem_cfg["type"]
    eps = problem_cfg["epsilon"]
    sub = problem_cfg.get(ptype, {})
    # max_time is a wall-clock budget, not a setting of the method, and it
    # is machine-dependent; keeping it out of the name means a rerun under a
    # different budget lands on the same file rather than a near-duplicate.
    params = {k: v for k, v in solver_cfg.items()
              if k not in ("name", "max_time")}
    for k in ("rank", "L_H", "truncate", "delta"):
        if sub.get(k) is not None:
            params[k] = sub[k]
    param_str = "_".join(f"{k}{v}" for k, v in params.items())
    suffix = f"_{tag}" if tag else ""
    return os.path.join(results_dir, f"{name}_{ptype}_eps{eps}_{param_str}{suffix}.pkl")


def run_experiment(cfg, tag=None):
    ptype = cfg["problem"]["type"]
    results_dir = os.path.join(cfg["output"]["results_dir"], ptype)
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(cfg["output"]["figures_dir"], exist_ok=True)
    print(f"Building problem: {ptype}")
    a, b, C = build_problem(cfg["problem"])
    epsilon = cfg["problem"]["epsilon"]
    problem_sub = {k: v for k, v in cfg["problem"][ptype].items()
                   if k != "solvers"}
    per_problem = cfg["problem"][ptype].get("solvers") or {}
    rank = problem_sub["rank"]
    L_H  = problem_sub["L_H"]
    unknown = [n for n in per_problem if n not in SOLVER_REGISTRY]
    if unknown:
        raise SystemExit(f"problem.{ptype}.solvers names unknown solver(s): "
                         f"{unknown}")

    for solver_cfg in cfg["solvers"]:
        name = solver_cfg["name"]
        if name not in SOLVER_REGISTRY:
            print(f"  [SKIP] Unknown solver: {name}")
            continue
        solver_cfg = merge_solver_cfg(solver_cfg, per_problem.get(name))

        func, rank_param, L_H_param = SOLVER_REGISTRY[name]
        accepted = set(inspect.signature(func).parameters)
        kwargs = {k: v for k, v in solver_cfg.items()
                  if k != "name" and k in accepted}
        ignored = [k for k in solver_cfg if k != "name" and k not in accepted]
        if ignored:
            print(f"  [note] {name} does not accept {ignored}; ignored")
        if rank_param is not None:
            kwargs[rank_param] = rank
        if L_H_param is not None:
            kwargs[L_H_param] = L_H
        # max_time comes from the problem unless the solver's own block set
        # it; it is not part of the filename either way.
        kwargs.setdefault("max_time", problem_sub["max_time"])

        print(f"\n--- Running {name} ---")
        _, metrics, total_iter = func(a, b, C, epsilon, **kwargs)

        final_error = metrics["error"][-1] if metrics.get("error") else None
        elapsed = metrics["time"][-1] if metrics.get("time") else float("nan")
        print(f"  Time: {elapsed:.4f}s | Iters: {total_iter} | Final grad norm: {final_error:.2e}")

        out_path = build_filename(solver_cfg, cfg["problem"], results_dir, tag)
        # Self-describing: the metrics are stored with the configuration that
        # produced them, so plots can label a run correctly even when values
        # were overridden with --set.
        record = {
            "metrics": metrics,
            "solver": name,
            "problem": ptype,
            "epsilon": epsilon,
            "problem_params": dict(problem_sub),
            "solver_params": {k: v for k, v in solver_cfg.items() if k != "name"},
            "tag": tag,
        }
        with open(out_path, "wb") as f:
            pickle.dump(record, f)
        print(f"  Saved → {out_path}")


VALID_PROBLEMS = ["gaussian", "gene", "kd_dog", "kd_cat", "kd_coffee"]

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--problem", required=True, choices=VALID_PROBLEMS,
                        help="Problem type to solve")
    parser.add_argument("--skip", nargs="+", default=[],
                        help="Solver names to skip")
    parser.add_argument("--only", nargs="+", default=[],
                        help="Run only these solvers (overrides --skip)")
    parser.add_argument("--from", dest="start_from", default=None,
                        help="Start from this solver, skipping all before it")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--set", dest="overrides", nargs="+", default=[],
                        metavar="KEY=VALUE",
                        help="Override any config value, e.g. "
                             "--set problem.epsilon=0.001 problem.gaussian.rank=50")
    parser.add_argument("--tag", default=None,
                        help="Suffix appended to result filenames, so sweeps "
                             "do not overwrite one another")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    cfg["problem"]["type"] = args.problem

    for item in args.overrides:
        if "=" not in item:
            raise ValueError(f"--set expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        set_by_path(cfg, key.strip(), raw.strip())
        print(f"  [override] {key.strip()} = {raw.strip()}")

    if args.only:
        cfg["solvers"] = [s for s in cfg["solvers"] if s["name"] in args.only]
    else:
        if args.start_from:
            names = [s["name"] for s in cfg["solvers"]]
            if args.start_from not in names:
                raise ValueError(f"Unknown solver: {args.start_from!r}. Valid names: {names}")
            idx = names.index(args.start_from)
            cfg["solvers"] = cfg["solvers"][idx:]
        if args.skip:
            cfg["solvers"] = [s for s in cfg["solvers"] if s["name"] not in args.skip]

    run_experiment(cfg, tag=args.tag)
