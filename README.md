# SORN: Stochastic Overestimated Regularized Newton

An implementation of SORN (Stochastic Overestimated Regularized Newton), a
Newton-type method, together with the code for the paper's experiments. The overestimated
Hessian approximation is built with a randomly pivoted Cholesky (RPC)
factorization, which aims to capture the major curvature of the Hessian
cheaply.

The repository contains two comparisons, each self-contained with its own
README and requirements:

| Folder | Comparison |
|---|---|
| [`EOT/`](EOT/) | SORN against first- and second-order methods on the entropic optimal transport dual |
| [`Linear/`](Linear/) | SORN against iterative and randomized solvers on linear least squares |
