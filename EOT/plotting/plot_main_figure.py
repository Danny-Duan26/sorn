"""
The main comparison figure: gradient norm vs iteration and vs wall time, one
column per problem, over an optional top row of Hessian-trace profiles.

Reads only what collect_main_figure.py gathered, so the figure is a function of
results/figure_main/manifest.json and nothing else.  Run the collector first.

    python plotting/collect_main_figure.py
    python plotting/plot_main_figure.py

The column count follows the manifest: collect only gaussian and knowledge
distillation and you get a two-column figure, with no empty panel where gene
would have been.  From a notebook, call make_figure() and save() instead:

    import plot_main_figure as P
    fig = P.make_figure()
    P.save(fig, "figures/main_comparison")

Styling matches the figure in the paper, with two deliberate departures, both
noted at CONFIG below.

Runs that diverged are drawn up to their last finite value and marked, rather
than dropped: a baseline that overflows to inf is a result, and silently
omitting it would leave an unexplained gap in the legend.
"""

import argparse
import json
import os
import pickle
import sys

from collect_main_figure import repair_time

import matplotlib
# Agg only when this file is run as a script.  Imported from a notebook the
# inline backend is already in place, and forcing Agg there means the figure
# is written but never displayed.
if "ipykernel" not in sys.modules and not os.environ.get("MPLBACKEND"):
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Style.  Two changes from the paper's original styling, both fixing
# legibility rather than taste:
#   LBFGS  was 'teal', the same colour as Sinkhorn_Newton -- with 11 series on
#          one axis those two lines were indistinguishable.  Now 'olive'.
#   GRN    was 'y', which on a white ground is hard to read at line width 2 and
#          is one of the two main baselines.  Now dark goldenrod: same hue,
#          legible.
# Pass --strict-notebook-colors to restore the original two values exactly.
CONFIG = {
    "Sinkhorn":        {"label": "Sinkhorn",                "color": "b",        "marker": "o", "rank_label": None},
    # Same hue and a dashed line, because this is the SAME algorithm as the row
    # above -- only the arithmetic differs. Giving it a fresh hue would read as
    # a fifth method competing with the others rather than as the stabilised
    # form of the first one.
    "Sinkhorn_Log":    {"label": "Sinkhorn (log-domain)",   "color": "b",        "marker": "P", "rank_label": None, "linestyle": "--"},
    "Newton":          {"label": "Newton",                  "color": "r",        "marker": "s", "rank_label": None},
    "GRN":             {"label": "GRN",                     "color": "#b8860b",  "marker": "x", "rank_label": None},
    "SORN":            {"label": r"$\mathbf{SORN\ (Ours)}$", "color": "g",        "marker": "^", "rank_label": "rank"},
    "Sinkhorn_Newton": {"label": "Sinkhorn-Newton",         "color": "teal",     "marker": "<", "rank_label": None},
    "Newton_Sketch":   {"label": "RSN",                     "color": "m",        "marker": "D", "rank_label": "sketch_dim"},
    "SGN":             {"label": "SGN",                     "color": "orange",   "marker": "h", "rank_label": "sketch_dim"},
    "KCRN":            {"label": "Krylov-CRN",              "color": "c",        "marker": "*", "rank_label": "Krylov_dim"},
    "SSCN":            {"label": "SSCN",                    "color": "k",        "marker": "p", "rank_label": "sketch_dim"},
    "AGD":             {"label": "NAGD",                    "color": "brown",    "marker": "v", "rank_label": None},
    "LBFGS":           {"label": "L-BFGS",                  "color": "olive",    "marker": "_", "rank_label": None},
}
NOTEBOOK_COLORS = {"GRN": "y", "LBFGS": "teal"}

TOL = 1e-8

# Default end of the time axis, per column, in seconds.
#
# Not derived from the data on purpose. Two tempting rules both mislead:
# scaling SORN's wall time crops the baselines mid-descent (on gaussian it
# hides five of the seven methods that reach tolerance, so the panel reads
# "only SORN converges"), and taking the longest run stretches gene to 4000 s
# because of two first-order methods that were flat after 500 s.
#
# These are the wall-clock budgets the runs were actually given: 100 s for
# gaussian and KD, and 2000 s for gene, which is where the 2026-12-10 reruns
# were capped. Override per column with --time-max, or switch to the
# SORN-relative rule with --time-scale.
TIME_AXIS = {"gaussian": 20.0, "kd_cat": 5.0, "kd_dog": 40.0,
             "kd_coffee": 20.0, "gene": 1000.0}

# End of the iteration axis, per column.  Chosen so the ordering is visible
# and the plateau after it is not: the cat is settled by 100, the dog and the
# coffee take many more cheap iterations and need 200 (not the full 1200 it
# would take to show every curve flat), and gene's iterations cost minutes
# apiece so 60 is most of the run.
ITER_AXIS = {"gaussian": 200, "kd_cat": 100, "kd_dog": 200,
             "kd_coffee": 200, "gene": 60}

# Profile-row x-limit, where the automatic 1.6x rule gives too narrow a window.
PROFILE_XMAX = {"kd_cat": 60}

# Newton is omitted. On these problems Sinkhorn-Newton is the same algorithm
# with a better linear solve (matrix-free preconditioned CG in place of a
# direct factorisation of the same Jacobian), so plotting both spends a legend
# entry and a colour on a duplicate.
#
# On the line search: every Newton-type solver here carries the same Armijo
# backtrack -- newton_method (GRN), ron_method (SORN), newton_sketch_method,
# sgn_method, kcrn_method and sscn_method all do -- so enabling it for
# sinkhorn_newton_method puts that method on the same footing as the rest
# rather than giving it an advantage. It simply is not in the published
# Brauer et al. algorithm, and on KD and scRNA it is what the method needs to
# converge at all.
OMIT = {"Newton"}


def finite_prefix(y):
    """Indices up to the last finite, positive value, plus whether it diverged.

    A log axis cannot show inf or a non-positive value, and np.nan breaks the
    line.  Rather than filtering scattered bad points -- which would join two
    unrelated parts of a trajectory with a straight segment and invent
    behaviour that never happened -- the curve is cut at the first bad point.
    """
    y = np.asarray(y, dtype=float)
    good = np.isfinite(y) & (y > 0)
    if not good.any():
        return 0, True
    first_bad = np.argmin(good) if not good.all() else len(y)
    return int(first_bad), bool(first_bad < len(y))


def draw(ax, x, y, style, label, logx=False):
    n = min(len(x), len(y))
    if n == 0:
        return False
    cut, diverged = finite_prefix(y[:n])
    if cut == 0:
        return False
    xs, ys = np.asarray(x[:cut], float), np.asarray(y[:cut], float)
    # Markers thinned so 5000-point curves do not become solid bands.
    every = max(1, cut // 12)
    ax.plot(xs, ys, linestyle=style.get("linestyle", "-"), color=style["color"], marker=style["marker"],
            markersize=5, markevery=every, linewidth=2.4 if "SORN" in label else 1.6,
            alpha=1.0 if "SORN" in label else 0.85, label=label, zorder=5 if "SORN" in label else 3)
    if diverged:
        # The run stopped being finite here. Mark it so the short line is not
        # read as "converged and stopped".
        ax.plot(xs[-1], ys[-1], marker="x", color=style["color"], markersize=11,
                markeredgewidth=2.5, linestyle="none", zorder=6)
    ax.set_yscale("log")
    if logx:
        ax.set_xscale("log")
    return True


def draw_profile(ax, p, LAB, k=None, problem=None):
    """Cumulative fraction of the Hessian trace against sketch rank.

    The x range stops just past whichever of r(99%) and k is larger. On the
    full range the curve is a vertical line at the origin followed by a flat
    one -- true, and useless: for gene, r(99%) is under a tenth of the 22278
    dual dimension.
    """
    cum, dim, r99 = p["cum"], p["dim"], p["r99"]
    if k is None:
        k = p["k"]
    # 1.6x the larger of r(99%) and k, so both dashed markers sit inside the
    # panel with room to show the curve flat afterwards.  PROFILE_XMAX
    # overrides it where that window is too tight to read as a curve: on
    # kd_cat r(99%)=6 and k=10, and a 16-wide axis renders the saturation as
    # three straight segments instead of a rise that visibly flattens.
    xmax = int(min(dim, PROFILE_XMAX.get(problem,
                                         max(1.6 * max(r99, k or 0), 10))))
    r = np.arange(1, xmax + 1)
    ax.plot(r, cum[:xmax], color="#1c5cab", linewidth=2.2, zorder=3)
    ax.axhline(0.99, color="0.35", linestyle=":", linewidth=1.1, zorder=1)
    ax.axvline(r99, color="#1c5cab", linestyle="--", linewidth=1.5, zorder=2,
               label=f"$r(99\\%)={r99}$  ({100 * r99 / dim:.1f}%)")
    if k:
        ax.axvline(k, color="firebrick", linestyle="--", linewidth=1.5,
                   zorder=2, label=f"$k={k}$")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.045)
    ax.grid(True, which="major", alpha=0.25)
    ax.tick_params(labelsize=LAB - 3)
    # The dimension goes in the axis label and the percentage in the legend.
    # As a free-floating annotation it landed on top of the curve, which on
    # gaussian and KD rises almost vertically out of the origin.
    ax.set_xlabel(f"sketch rank $r$   (of $2n={dim}$)", fontsize=LAB)
    ax.legend(loc="lower right", fontsize=LAB - 4, frameon=False)


# Every knob, with the value the published figure uses.  make_figure() takes
# these as keyword arguments and the CLI below exposes each as a flag, so the
# notebook and the command line cannot drift apart.
DEFAULTS = dict(
    indir="results/figure_main",
    max_iter=100,
    annotate_variants=False,
    time_scale=None,
    time_max={},
    iter_max={},
    logx_time=False,
    strict_notebook_colors=False,
    profile="results/hessian_rank_profile.pkl",
    no_profile=False,
    profile_sweeps=50,
    no_dividers=False,
)


class _Opts:
    """DEFAULTS with keyword overrides, read by attribute like argparse."""

    def __init__(self, **kw):
        unknown = set(kw) - set(DEFAULTS)
        if unknown:
            raise TypeError(f"unknown option(s): {sorted(unknown)}; "
                            f"known: {sorted(DEFAULTS)}")
        self.__dict__.update(DEFAULTS)
        self.__dict__.update(kw)


def make_figure(**kw):
    """Build the comparison figure and return it, without saving.

        import plot_main_figure as P
        fig = P.make_figure(time_max={"gene": 500})

    Draws one column per problem in the manifest's problem_order, so a
    manifest holding one or two problems gives a one- or two-column figure.
    """
    return _build(_Opts(**kw))


def save(fig, out="figures/main_comparison"):
    """Write <out>.pdf and <out>.png, creating the directory if need be."""
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    for ext in ("pdf", "png"):
        p = f"{out}.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        print(f"wrote {p}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", default=DEFAULTS["indir"])
    ap.add_argument("--out", default="figures/main_comparison")
    ap.add_argument("--max-iter", type=int, default=100,
                    help="iteration-axis limit for a problem absent from "
                         "ITER_AXIS")
    ap.add_argument("--annotate-variants", action="store_true",
                    help="append [line search] etc. to legend labels")
    ap.add_argument("--time-scale", type=float, default=None,
                    help="end every time axis at this multiple of SORN's wall "
                         "time instead of the budget in TIME_AXIS; crops any "
                         "baseline slower than SORN, so check what it hides")
    ap.add_argument("--time-max", nargs="+", default=[], metavar="PROBLEM=SECONDS",
                    help="override the time axis for one column, e.g. "
                         "--time-max kd_dog=100")
    ap.add_argument("--iter-max", nargs="+", default=[], metavar="PROBLEM=N",
                    help="override the iteration axis for one column, e.g. "
                         "--iter-max kd_dog=100. Takes precedence over "
                         "ITER_AXIS, which --max-iter does not.")
    ap.add_argument("--logx-time", action="store_true",
                    help="log scale on the time row")
    ap.add_argument("--strict-notebook-colors", action="store_true",
                    help="restore the notebook's exact GRN/LBFGS colours")
    ap.add_argument("--profile", default="results/hessian_rank_profile.pkl",
                    help="cache from plotting/hessian_rank_profile.py. If "
                         "present, a top row shows how the Hessian's diagonal "
                         "mass concentrates, which is what justifies each "
                         "column's rank k.")
    ap.add_argument("--no-profile", action="store_true",
                    help="omit the top row even if the cache exists")
    ap.add_argument("--profile-sweeps", type=int, default=50,
                    help="which cached profile to use (sweep count). 50 "
                         "matches hessian_rank_profile.py's default; KD's "
                         "r(99%%) is 44%% higher if read at 10.")
    ap.add_argument("--no-dividers", action="store_true",
                    help="omit the rules separating the three columns")
    args = ap.parse_args()
    # PROBLEM=VALUE pairs on the command line, plain dicts everywhere else.
    args.time_max = dict(_pair(it, float) for it in args.time_max)
    args.iter_max = dict(_pair(it, int) for it in args.iter_max)

    fig = _build(args)
    save(fig, args.out)


def _pair(item, cast):
    k, v = item.split("=", 1)
    return k, cast(v)


def _build(args):
    if args.strict_notebook_colors:
        for k, c in NOTEBOOK_COLORS.items():
            CONFIG[k]["color"] = c

    time_max, iter_max = args.time_max, args.iter_max

    with open(os.path.join(args.indir, "manifest.json")) as f:
        man = json.load(f)

    problems = man["problem_order"]
    labels = man["problem_label"]

    # A single legend entry speaks for every column, so a solver must use the
    # same variant in each.  If gaussian and KD use a line-searched
    # Sinkhorn-Newton and gene still uses the raw one, the legend would label
    # the gene curve as something it is not.  Refuse to do that quietly.
    by_solver = {}
    for key, rec in man["runs"].items():
        # Compare the legend annotation, not the raw tag: "long" and
        # "long2000" are different tags that mean the same thing to a reader,
        # and it is the reader the legend has to be true for.
        by_solver.setdefault(rec["solver"], {})[rec["problem"]] = \
            rec.get("variant_label")
    inconsistent = {s_: v for s_, v in by_solver.items()
                    if s_ not in OMIT and len(set(v.values())) > 1}
    if inconsistent:
        print("WARNING: a solver uses different variants across columns, so one")
        print("         legend entry cannot describe them all. Rerun the odd")
        print("         column, or drop the variant from PREFER, before using")
        print("         this figure:")
        for s_, v in inconsistent.items():
            shown = ", ".join(f"{p_}={v.get(p_)}" for p_ in problems)
            print(f"           {s_}: {shown}")
        print()
    LAB = 15

    # Top row: the diagonal-mass profile that sets k. Only drawn if every
    # column has one at this epsilon -- a row with a gap in it would invite
    # the reader to compare two problems against a blank.
    prof = {}
    if not args.no_profile and os.path.exists(args.profile):
        with open(args.profile, "rb") as f:
            cache = pickle.load(f)
        for pr in problems:
            key = (pr, float(man["epsilon"]), args.profile_sweeps)
            if key in cache:
                prof[pr] = cache[key]
        if len(prof) != len(problems):
            miss = [pr for pr in problems if pr not in prof]
            print(f"profile row omitted: no cache at eps={man['epsilon']}, "
                  f"sweeps={args.profile_sweeps} for {', '.join(miss)}.")
            print(f"  run: python plotting/hessian_rank_profile.py "
                  f"--epsilon {man['epsilon']} --sweeps {args.profile_sweeps}")
            prof = {}
    nrow = 3 if prof else 2

    # No sharey: the three problems reach very different gradient-norm floors,
    # so a shared row scale leaves the first two columns mostly blank.
    # squeeze=False so axes is always 2-D: with one column matplotlib would
    # otherwise hand back a 1-D array and axes[row][col] would index the wrong
    # axis.  Width scales with the column count and height does not, so every
    # panel keeps the same 5.6 x 3.75 in shape whether one problem is plotted
    # or three.
    fig, axes = plt.subplots(nrow, len(problems), squeeze=False,
                             figsize=(5.6 * len(problems), 4.5 + 4.5 * nrow / 2))

    handles = {}
    for col, problem in enumerate(problems):
        ax_it, ax_t = axes[nrow - 2][col], axes[nrow - 1][col]

        prof_ax = axes[0][col] if prof else None

        runs = {k.split("/")[1]: v for k, v in man["runs"].items()
                if v["problem"] == problem}
        if not runs:
            for ax in (ax_it, ax_t):
                ax.text(0.5, 0.5, f"no data\n{problem}", ha="center", va="center",
                        transform=ax.transAxes)
            continue

        # The time axis ends just past SORN rather than at the configured
        # budget. The budget differs per problem and is far longer than any
        # second-order method needs, so using it would compress every
        # interesting curve into the left edge.
        budget = TIME_AXIS.get(
            problem,
            max((r["problem_params"].get("max_time") or 0) for r in runs.values()))
        sorn_wall = runs.get("SORN", {}).get("wall")
        if args.time_scale and sorn_wall and np.isfinite(sorn_wall):
            budget = args.time_scale * sorn_wall
        if problem in time_max:
            budget = time_max[problem]

        # SORN last, so it is drawn over the baselines.
        order = sorted(runs, key=lambda s: s == "SORN")
        for solver in order:
            if solver not in CONFIG or solver in OMIT:
                continue
            rec = runs[solver]
            style = CONFIG[solver]

            # The rank/sketch dimension differs per problem (300 / 200 / 2000),
            # so it is annotated once per column instead of going in the label.
            # Putting it in the label would give every rank-based method three
            # legend entries, one per column.
            label = style["label"]
            # The variant annotation is off by default: it is the same for all
            # three columns, so it belongs in the caption rather than in the
            # legend. The consistency check above still uses it.
            if args.annotate_variants and rec.get("variant_label"):
                label += f" [{rec['variant_label']}]"

            with open(rec["dest"], "rb") as f:
                m = pickle.load(f)["metrics"]
            # Older pickles pair each error with the previous iteration's
            # timestamp; see repair_time.
            tms, err = repair_time(m.get("time", []), m.get("error", []))

            n_it = iter_max.get(problem,
                                ITER_AXIS.get(problem, args.max_iter))
            ok = draw(ax_it, np.arange(min(len(err), n_it)),
                      err[:n_it], style, label)
            cut = int(np.searchsorted(tms, budget)) if budget else len(tms)
            draw(ax_t, tms[:cut], err[:cut], style, label, logx=args.logx_time)

            if ok and solver not in handles:
                handles[solver] = plt.Line2D(
                    [], [], color=style["color"], marker=style["marker"],
                    linewidth=2.4 if solver == "SORN" else 1.6, markersize=5,
                    label=label)

        for ax in (ax_it, ax_t):
            ax.axhline(TOL, color="grey", linestyle=":", linewidth=1, zorder=1)
            ax.grid(True, which="major", alpha=0.25)
            ax.tick_params(labelsize=LAB - 3)
        # The title names the column, so it goes on whichever panel is at the
        # top of it -- the profile when that row is drawn, otherwise the
        # iteration panel. Left on ax_it with a profile row above, it would
        # sit halfway down the page labelling nothing in particular.
        axes[0][col].set_title(f"{labels.get(problem, problem)}\n"
                               rf"$\varepsilon={man['epsilon']}$",
                               fontsize=LAB + 1, pad=12)
        ax_it.set_xlabel("Iteration", fontsize=LAB)
        ax_t.set_xlabel("Wall time (s)", fontsize=LAB)
        ax_t.set_xlim(left=0 if not args.logx_time else None)

        # Take the rank from the solvers that actually consume it. The others
        # carry whatever problem-level rank was in config when they ran, and
        # after a partial rerun those disagree -- picking the first non-None
        # would annotate the column with a number no plotted curve used.
        ranks = {r["problem_params"].get("rank")
                 for s_, r in runs.items()
                 if CONFIG.get(s_, {}).get("rank_label")
                 and s_ not in OMIT
                 and r["problem_params"].get("rank") is not None}
        if len(ranks) > 1:
            print(f"WARNING: {problem}: rank-based solvers disagree on rank "
                  f"{sorted(ranks)}; rerun the stragglers. Annotating the "
                  f"smallest.")
        rank = min(ranks) if ranks else None
        if rank is not None:
            ax_it.text(0.97, 0.955, f"rank / sketch dim $= {rank}$",
                       transform=ax_it.transAxes, ha="right", va="top",
                       fontsize=LAB - 3, color="0.25")
        # Drawn here, not above, so the k line comes from the runs actually
        # plotted rather than from whatever config.yaml held when the profile
        # was cached.
        if prof_ax is not None:
            draw_profile(prof_ax, prof[problem], LAB, k=rank, problem=problem)

    axes[nrow - 2][0].set_ylabel(r"$\|\nabla F\|$", fontsize=LAB + 2)
    axes[nrow - 1][0].set_ylabel(r"$\|\nabla F\|$", fontsize=LAB + 2)
    if prof:
        axes[0][0].set_ylabel("cumulative fraction\nof Hessian trace",
                              fontsize=LAB - 1)

    keys = sorted(handles, key=lambda s: s == "SORN")   # SORN last
    # Two legend columns per figure column, so the legend stays about as wide
    # as the plots instead of running off a narrow one-column figure.  A
    # narrower legend is taller, so the space reserved for it grows with it;
    # at three columns this is the 2 rows and 0.11 the published figure uses.
    ncol = max(2, min(6, 2 * len(problems)))
    rows = -(-len(keys) // ncol)
    # One legend row is 0.02 of the figure height at this font size, and the
    # published three-column figure reserves 0.11 for its two rows.  Growing
    # the reservation by one row-height per extra row keeps the gap between
    # the plots and the legend the same instead of letting it open up.
    bottom = 0.11 + 0.02 * max(0, rows - 2)
    fig.legend([handles[k] for k in keys],
               [handles[k].get_label() for k in keys], loc="lower center",
               ncol=ncol, fontsize=LAB - 2, frameon=False,
               bbox_to_anchor=(0.5, 0.005))
    fig.tight_layout(rect=(0, bottom, 1, 1))

    # Rules between the columns. The three columns are different problems,
    # not three views of one, and with nine panels on a page the eye
    # otherwise reads across a row before reading down a column.
    if not args.no_dividers and len(problems) > 1:
        top = max(axes[0][c].get_position().y1 for c in range(len(problems)))
        bot = min(axes[-1][c].get_position().y0 for c in range(len(problems)))
        for c in range(len(problems) - 1):
            x = 0.5 * (axes[0][c].get_position().x1
                       + axes[0][c + 1].get_position().x0)
            fig.add_artist(plt.Line2D([x, x], [bot - 0.015, top + 0.015],
                                      transform=fig.transFigure,
                                      color="0.72", linewidth=1.8,
                                      zorder=0))

    # An x marks a run that stopped being finite; say which, so the figure
    # caption can be written without re-reading the pickles.
    bad = [k for k, v in man["runs"].items()
           if v["solver"] not in OMIT and v["problem"] in problems
           and (not np.isfinite(v["final_error"]) or v["final_error"] <= 0)]
    if bad:
        print("\ndiverged (marked with x in the figure):")
        for k in bad:
            print(f"  {k}: final |g| = {man['runs'][k]['final_error']}")

    return fig


if __name__ == "__main__":
    main()
