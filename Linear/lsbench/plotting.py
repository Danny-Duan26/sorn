"""The overview figure: spectrum of A, then loss vs iteration and vs time."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .experiments import aggregate, METRIC_KEY, _crossing

SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SPECTRUM_COLOR = "#0d366b"

# (key, label, scale, symlog threshold, smallest right-hand limit)
AXES = (("iters", "iteration", "linear", None, 10.0),
        ("times", "wall-clock time (s)", "linear", None, 0.0))

LABEL = dict(fontsize=12, color=INK, fontweight="semibold")
YLABEL = {"loss": r"relative least-squares error  $\|Ax-b\|^2/\|b\|^2$"}
OURS = "SORN"
GAP_MIN, GAP_NEAR = 2.0, 0.6


def _mark_ours(legend, texts):
    first = True
    for entry, label in zip(legend.get_texts(), texts):
        if not label.startswith(OURS):
            continue
        entry.set_fontweight("bold")
        if first:
            entry.set_text(f"{label} (ours)")
            first = False
    return legend


def _cluster_max(vals, gap_min=GAP_MIN, gap_near=GAP_NEAR):
    v = sorted(vals)
    n = len(v)
    if n < 3:
        return v[-1]
    keep = (n + 1) // 2
    gaps = {i: v[i + 1] / v[i] for i in range(keep - 1, n - 1) if v[i] > 0}
    if not gaps:
        return v[-1]
    biggest = max(gaps.values())
    if biggest < gap_min:
        return v[-1]
    cut = min(i for i, r in gaps.items() if r >= gap_near * biggest)
    return v[cut]


def _xmax(study, labels, xkey, metric, tol, pad=1.08, floor=0.0):
    ykey = METRIC_KEY[metric]
    reach = []
    for lab in labels:
        vals = [_crossing(t, xkey, ykey, tol) for t in study.runs[lab]]
        good = [v for v in vals if v is not None]
        if len(good) == len(vals):
            reach.append(float(np.median(good)))
    if not reach:
        return None
    return max(_cluster_max(reach) * pad, floor)


def _style(ax, xlabel, xscale, ylim, xmax=None, linthresh=1.0):
    ax.set_yscale("log")
    if xscale == "symlog":
        ax.set_xscale("symlog", linthresh=linthresh)
    ax.set_xlim(0, xmax)
    ax.set_ylim(*ylim)
    ax.set_xlabel(xlabel, **LABEL)
    ax.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9.5, length=3)


def _draw(ax, trajs, xkey, metric, color, lw=2.2):
    g, mid, lo, hi = aggregate(trajs, xkey=xkey, metric=metric, stat="median")
    if len(trajs) > 1:
        ax.fill_between(g, lo, hi, color=color, alpha=0.18, lw=0, zorder=2)
    ax.plot(g, mid, color=color, lw=lw, zorder=3, solid_capstyle="round")


def print_table(study, tol, metric="loss"):
    rows = study.table(tol, metric=metric)
    w = max(len(r[0]) for r in rows) + 1
    print(f"\n  {'method':<{w}} {'iters':>9} {'time(ms)':>10} {'Mflop':>11}  reached")
    for lab, it, ms, mf, hit, n, floor in rows:
        if it is None:
            print(f"  {lab:<{w}} {'--':>9} {'--':>10} {'--':>11}  "
                  f"{hit}/{n}  (floor {floor:.1e})")
        else:
            flag = "" if hit == n else f"  [{hit}/{n} only]"
            print(f"  {lab:<{w}} {it:>9.1f} {ms:>10.1f} {mf:>11.1f}  {hit}/{n}{flag}")
    return rows


def _family(label):
    for sep in (" k=", " s="):
        if sep in label:
            return label.split(sep)[0]
    return label


def _spectrum_panel(ax, s):
    s = np.asarray(s)
    pos = s[s > 0]
    ax.scatter(np.arange(1, len(s) + 1), np.where(s > 0, s, np.nan),
               s=max(14.0, 9000.0 / len(s)), color=SPECTRUM_COLOR, lw=0,
               alpha=0.9, zorder=3)
    ax.set_yscale("log")
    ax.set_xlim(-0.035 * len(s), 1.035 * len(s))
    ax.set_ylim(max(pos.min() * 0.5, pos[0] * 1e-18), pos[0] * 3)
    ax.set_xlabel("index $i$", **LABEL)
    ax.set_ylabel(r"singular value  $\sigma_i(A)$", **LABEL)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(GRID)
    ax.tick_params(colors=INK_2, labelsize=9.5, length=3)


def plot_overview(rows, metric="loss", ytop=3.0, outfile=None,
                  figsize=(16.5, 9.6)):
    """`rows`: dicts with keys study, tol, spectrum, title."""
    fams, colors = [], {}
    for r in rows:
        for lab in r["study"].runs:
            f = _family(lab)
            if f not in colors:
                colors[f] = PALETTE[len(fams) % len(PALETTE)]
                fams.append(f)

    fig, axes = plt.subplots(len(rows), 3, figsize=figsize, facecolor=SURFACE,
                             squeeze=False)
    fig.subplots_adjust(left=0.062, right=0.995, top=0.90, bottom=0.075,
                        wspace=0.23, hspace=0.30)

    for i, r in enumerate(rows):
        st, tol = r["study"], r["tol"]
        labels = list(st.runs)
        for ax in axes[i]:
            ax.set_facecolor(SURFACE)
        _spectrum_panel(axes[i][0], r["spectrum"])
        for ax, (xkey, xlabel, sc, lt, floor) in zip(axes[i][1:], AXES):
            for lab in labels:
                _draw(ax, st.runs[lab], xkey, metric, colors[_family(lab)])
            _style(ax, xlabel, sc, (tol, ytop),
                   _xmax(st, labels, xkey, metric, tol, floor=floor), lt)
        axes[i][1].set_ylabel(YLABEL[metric], **LABEL)
        top = axes[i][0].get_position().y1
        fig.text(0.062, top + 0.018, r["title"],
                 fontsize=12.5, color=INK, fontweight="semibold", va="bottom")

    _mark_ours(
        fig.legend([Line2D([], [], color=colors[f], lw=2.6) for f in fams],
                   fams, loc="upper right", bbox_to_anchor=(0.995, 0.995),
                   ncol=len(fams), frameon=False, fontsize=10, labelcolor=INK,
                   handlelength=1.7, columnspacing=2.0),
        fams)
    if outfile:
        fig.savefig(outfile, dpi=150, facecolor=SURFACE)
    return fig
