"""Least-squares solver benchmark: randomly-pivoted-Cholesky Newton and baselines.

Three modules, one per stage:

    problems.py     define the problem
    experiments.py  run the experiment (Recorder + solvers + trials + cache)
    plotting.py     draw the figures
"""

from .problems import (Problem, make_problem, synthetic_low_rank,
                       from_matrix_market)
from .experiments import (Recorder, SOLVERS, sorn, cgls, kaczmarz,
                          grn, newton_sketch, run_trials, aggregate,
                          cost_to_tolerance, Study, load_study)

__all__ = ["Problem", "make_problem", "synthetic_low_rank",
           "from_matrix_market", "Recorder", "SOLVERS", "sorn", "cgls",
           "kaczmarz", "grn", "newton_sketch", "run_trials", "aggregate",
           "cost_to_tolerance", "Study", "load_study"]
__version__ = "1.1.0"
