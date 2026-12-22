# SORN for Least Squares

Code for the paper's least-squares experiment: **SORN** against four baselines on

$$\min_x \tfrac12\|Ax-b\|^2 .$$

## Structure

```
Linear/
├── scripts/run.py        # run every solver on both problems, draw the figure
├── lsbench/
│   ├── problems.py       # synthetic generator, Matrix Market loader
│   ├── experiments.py    # solvers, repeated trials, result cache
│   └── plotting.py       # the figure
├── data/Maragal_2.mtx    # SuiteSparse test matrix
└── figures/              # auto-populated, not committed
```

## Reproducing the figure

```bash
pip install -r requirements.txt
python scripts/run.py                 # figures/overview_k170.png
```

Results are cached in `figures/study_<problem>.pkl` after every solver, so an
interrupted run resumes where it stopped and a second run only redraws the
figure.

| Option | Effect |
|---|---|
| `--trials N` | repeats per solver (default 10); the figure plots the median with a min–max band |
| `--force` | ignore the cache and re-run everything |

Wall-clock times depend on the machine; iteration counts do not.

## Algorithms

| Name | Method |
|---|---|
| `SORN` | **Proposed** — Stochastic Overestimated Regularized Newton |
| `CGLS` | Conjugate gradients on the normal equations |
| `GRN` | Gradient-regularized Newton (exact Hessian) |
| `RSN` | Randomized subspace Newton (sketched Hessian) |
| `Kaczmarz` | Randomized row projection |

## Problems

| Problem | Size | Rank | SORN `k` / RSN `s` |
|---|---|---|---|
| Synthetic | 5000 × 1000 | rank-15 signal plus `1e-5` noise | 30 / 30 |
| Maragal_2 ([SuiteSparse](https://sparse.tamu.edu/NYPA/Maragal_2)) | 555 × 350 | 171 | 170 / 170 |

All settings are in the `PROBLEMS` dictionary at the top of `scripts/run.py`.
