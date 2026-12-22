# SORN: Stochastic Overestimated Regularized Newton

Code for the paper's main comparison of first- and second-order algorithms on
the **Entropic Optimal Transport (EOT)** dual.

`SORN` overestimates the dual Hessian with a rank-`k` randomly pivoted Cholesky
factor plus a diagonal shift, and solves the resulting system by Woodbury.

## Structure

```
EOT/
├── config.yaml                        # every setting the figure uses
├── main.py                            # run solvers  -> results/<problem>/
├── problems.py                        # problem generators
├── solvers.py                         # solver implementations
├── dog.jpg, img_chelsea.jpg,          # inputs to the three distillation
│   img_coffee.jpg                     #   problems
├── plotting/
│   ├── hessian_rank_profile.py        # top row: Hessian diagonal concentration
│   ├── collect_main_figure.py         # gather the runs the figure needs
│   └── plot_main_figure.py            # -> figures/main_comparison.pdf
├── plot_main_figure.ipynb             # the same figure, inline and tweakable
├── results/                           # auto-populated, not committed
└── figures/                           # auto-populated, not committed
```

## Reproducing the main figure

```bash
pip install -r requirements.txt

# 1. Run the solvers: one command per problem, nothing else to pass
python main.py --problem gaussian
python main.py --problem kd_cat
python main.py --problem gene

# 2. Measure how fast each problem's Hessian trace concentrates (the top row,
#    and the justification for each column's sketch rank k)
python plotting/hessian_rank_profile.py

# 3. Gather the runs the figure needs into results/figure_main/
python plotting/collect_main_figure.py

# 4. Draw it
python plotting/plot_main_figure.py          # figures/main_comparison.pdf
```

Steps 3 and 4 are also `plot_main_figure.ipynb`, which shows the figure inline
and exposes the same options as keyword arguments.

No step takes a `--tag` or a `--set`: every setting the figure uses lives in
`config.yaml`, `main.py` names each result file after those settings, and
`collect_main_figure.py` asks `config.yaml` for the name of each run it needs.
A file made with different settings therefore cannot end up in the figure.

### Fewer than three columns

Step 1 is three independent commands and the figure does not need all of them.
`collect_main_figure.py` drops a problem with no results from the column order
and says so, so running only

```bash
python main.py --problem gaussian
python main.py --problem kd_cat
```

gives a two-column figure rather than a three-column one with an empty panel.
Step 2 profiles all three problems by default, so pass it the same subset:

```bash
python plotting/hessian_rank_profile.py --problems gaussian kd_cat
```

A problem that ran but is *missing some of its solvers* is reported as
`MISSING` and the collector exits nonzero, because that silently changes what
the figure claims. `--problems gaussian kd_dog gene` picks the columns by
hand.

### Cost

From an empty `results/`: gaussian ~10 min, `kd_cat` ~15 min (plus a one-off
torchvision weight download), gene ~7 h on a compute server.
Results are not distributed with the code.

SORN draws its Cholesky pivots at random and most solvers stop on a wall-clock
budget rather than at tolerance, so a rerun reproduces the figure's shape and
ordering, not its curves point for point. `main.py` **overwrites** a result
file that already exists; use `--only` or `--skip` to re-run part of a problem
without losing the rest.

## Running one problem

```bash
python main.py --problem gaussian
python main.py --problem gene
python main.py --problem kd_cat
```

```bash
# Run only specific solvers
python main.py --problem gaussian --only SORN KCRN

# Skip solvers whose results are already saved
python main.py --problem gaussian --skip Sinkhorn Newton

# Resume from a specific solver (skips all before it)
python main.py --problem gaussian --from SORN
```

## Configuration

All parameters live in `config.yaml`. Problem-level settings -- the sketch
rank, the regularization constant and the wall-clock cutoff -- are nested under
each problem type:

```yaml
problem:
  epsilon: 0.01
  gaussian:
    n: 2000
    rank: 50        # sketch rank for the subspace solvers
    L_H: 0.001      # curvature constant for GRN and SORN
    max_time: 100   # wall-clock cutoff, seconds
```

The global `solvers:` list holds each method's own hyperparameters:

```yaml
solvers:
  - name: SORN
    max_iter: 2000
```

A problem may override those for itself, which is how the gene column gets its
smaller iteration caps without a command-line flag:

```yaml
problem:
  gene:
    solvers:
      SORN:     {max_iter: 600}
      Sinkhorn: {max_iter: 5000, max_time: 2000}
```

A `null` in an override drops the key, so that solver falls back to its own
default. `max_time` is a clock budget rather than a method setting and is left
out of result filenames.

### Where a setting lives

| Where | Scope | Example |
|---|---|---|
| `problem:` | every problem | `epsilon` |
| `problem.<type>:` | one problem, every solver | `n`, `rank`, `L_H`, `max_time`, `seed` |
| `solvers:` | one solver, every problem | `max_iter`, `m`, `alpha` |
| `problem.<type>.solvers.<Name>:` | one solver on one problem | the gene caps above |

The more specific wins. Anything a solver's function accepts can go in the
last two; the per-method settings and their defaults are in the Algorithms
table below.

## Running with different parameters

### Edit `config.yaml` (the durable way)

Change the value, re-run the problem, collect, plot. The result filename is
built from the config, so a changed setting writes a *new* file rather than
overwriting the old one, and the collector then looks for exactly that name:

```bash
# halve the sketch rank on the Gaussian column
$EDITOR config.yaml                             # problem.gaussian.rank: 25
python main.py --problem gaussian --only SORN Newton_Sketch SGN KCRN SSCN
python plotting/collect_main_figure.py
python plotting/plot_main_figure.py
```

Only the sketching solvers consume `rank`, so `--only` saves re-running the
other seven. The figure's k annotation and the red `k` line in the top row both
come from the runs, so they follow automatically.

### `--set KEY=VALUE` (the throwaway way)

Overrides any config path for one invocation, dotted from the root:

```bash
python main.py --problem gaussian --set problem.epsilon=0.005
python main.py --problem gene     --set problem.gene.rank=500 problem.gene.max_time=600
python main.py --problem gaussian --set solvers.SORN.max_iter=50
```

`--set` goes through the same naming rule, so an ε = 0.005 run lands in
`..._eps0.005_...` and is picked up by

```bash
python plotting/collect_main_figure.py --eps 0.005
python plotting/plot_main_figure.py --indir results/figure_main
```

Add `--tag myrun` to append a suffix and keep several variants of one setting
side by side.

### Plot-side parameters

Axis windows, the legend, which solvers are drawn: these are arguments to
`plot_main_figure.py`, not config, since they change the picture and not the
numbers.

```bash
python plotting/plot_main_figure.py \
    --time-max gene=500 kd_cat=10 \
    --iter-max gaussian=100 \
    --logx-time --no-dividers
```

`--help` lists them all, and `plot_main_figure.ipynb` takes the same names as
keyword arguments to `make_figure()`.

## Algorithms

| Config name       | Method                                                      | Own settings (default) |
|-------------------|-------------------------------------------------------------|------------------------|
| `Sinkhorn`        | Sinkhorn–Knopp iterative scaling                            | — |
| `Sinkhorn_Log`    | Sinkhorn in the log domain: same iteration, stabilized      | — |
| `Newton`          | Exact Newton                                                | `reg: false` |
| `GRN`             | Global Regularised Newton                                   | `reg: true` |
| `SORN`            | **Proposed** — Stochastic Overestimated Regularized Newton  | — |
| `Sinkhorn_Newton` | Sinkhorn–Newton: the same Jacobian solved by matrix-free CG | `cg_maxit: null`, `cg_tol: null` |
| `Newton_Sketch`   | Randomized subspace Newton                                  | — |
| `SGN`             | Sketchy global Newton                                       | `L: 10` |
| `KCRN`            | Krylov cubic regularized Newton                             | `M: 0.01` |
| `SSCN`            | Stochastic subspace cubic Newton                            | `M: 0.01` |
| `AGD`             | Nesterov accelerated gradient descent                       | `alpha: 0.01`, `momentum: true` |
| `LBFGS`           | Limited-memory BFGS                                         | `m: 50`, `H0: 0.1` |

Every solver also takes `max_iter`, `max_time` and `warm_start_iter`. The
sketch size and the curvature constant are **not** in this table: `rank` is
handed to each sketching solver under its own name (SORN's `k`, Newton
Sketch's / SGN's / SSCN's `sketch_dim`, Krylov-CRN's `lanczos_iter`) and `L_H`
to GRN and SORN, both from the problem block, so that the methods are compared
at equal sketch size on each problem.

Two of these run but are not drawn. `Sinkhorn_Log` is never collected: the
figure is at ε = 0.01, where plain Sinkhorn does not underflow, so the
log-domain form is the baseline to quote at smaller ε and a duplicate here.
`Newton` is collected but sits in `plot_main_figure.py`'s `OMIT`, because
Sinkhorn–Newton is the same algorithm with a better linear solve and plotting
both spends a legend entry and a colour on a duplicate.

## Problem types

| `--problem` value | Description                                                | Extra dependency |
|-------------------|------------------------------------------------------------|------------------|
| `gaussian`        | 1D Gaussian marginals, random cost matrix                  | —                |
| `gene`            | PBMC3k single-cell RNA-seq, L1 cost in PCA space           | `scanpy`         |
| `kd_cat`          | ResNet50/18 softmax marginals, L2 cost on class embeddings | `torch`          |
| `kd_coffee`       | the same, on a less concentrated image                     | `torch`          |
| `kd_dog`          | the same, on the least concentrated image                  | `torch`          |

`gene` downloads PBMC3k through `scanpy` on first use. The distillation
problems download ResNet50 and ResNet18 weights through `torchvision`.

### The three distillation instances

`kd_cat`, `kd_coffee` and `kd_dog` are the same construction on different
images. `kd_cat` is the middle column of the main figure; to use another image
instead, run it and name it in the collect and plot steps:

| `--problem` | image             |
|-------------|-------------------|
| `kd_cat`    | `img_chelsea.jpg` |
| `kd_coffee` | `img_coffee.jpg`  |
| `kd_dog`    | `dog.jpg`         |

```bash
python main.py --problem kd_dog
python plotting/hessian_rank_profile.py --problems kd_dog
python plotting/collect_main_figure.py \
    --problems gaussian kd_dog gene --outdir results/figure_main_dog
python plotting/plot_main_figure.py \
    --indir results/figure_main_dog --out figures/main_comparison_dog
```

To try your own image, point `image:` in one of the three blocks in
`config.yaml` at it.
