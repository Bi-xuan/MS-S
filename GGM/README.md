# Graphical lasso support path

From the MS-S root, pass an array with one observation per row and one
variable per column. This example counts each undirected edge once.

```python
import numpy as np
from GGM import glasso_path

rng = np.random.default_rng(42)
X = rng.multivariate_normal(np.zeros(3), [[1, .7, .2], [.7, 1, .4], [.2, .4, 1]], size=500)
path = glasso_path(X)
for rho, edges in zip(path["rho_grid"], path["support_edges"]):
    print(f"rho={rho:.5g}  edges={len(edges)}")

custom = glasso_path(X, rho_grid=[.5, .2, .05])
mask = custom["support_masks"][1]  # rho = 0.2
theta = custom["precisions"][1]
```

The default assumes a known zero mean and uses `S = X.T @ X / n`.
Set `assume_centered=False` to subtract the sample means. The solver follows
[Friedman, Hastie and Tibshirani, Section 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3019769/#S2)
and penalizes every precision entry, including the diagonal.

The default grid has 50 logarithmically spaced values from the largest
absolute off-diagonal entry of S down to 1% of that value. If S is diagonal,
all graphs are empty and the grid starts at the largest variance, or 1 if
all variances vanish. A supplied grid retains its order and duplicates.
Positive penalties work with singular S. A zero penalty requires full rank.

For each grid index, `support_masks` stores an upper-triangular Boolean mask
with the diagonal included. Its strict upper triangle represents entries of
the symmetric precision matrix with absolute value above `zero_tol`
(default `1e-8`). The same edges appear as zero-based pairs in
`support_edges`. The path retains repeated graphs and allows edges to drop
out as the penalty decreases.

## BIC and extended BIC

Use the same empirical covariance that generated the glasso path. With
known zero mean the example above continues as follows.

```python
from GGM import select_ebic

fit = select_ebic(X.T @ X / len(X), len(X), path["support_masks"])
for gamma, i in zip(fit["gammas"], fit["selected_index"]):
    print(gamma, fit["edge_counts"][i], fit["support_masks"][i])
    print(path["rho_grid"][fit["candidate_index"] == i])
```

For a path computed with `assume_centered=False`, subtract column means
before forming the empirical covariance. Each distinct graph gets a new
unpenalized precision estimate with zeros imposed on all missing edges.
The solver updates one row and column at a time, allowing nonchordal graphs.
It stops when the maximum covariance mismatch over free entries, measured
in correlation units, is at most `tol`. A failure to converge raises an error.
The solver uses dense matrix inversions and is intended for small graphs.

Following [Foygel and Drton (2010), equations 1–2 and Section 3.1](https://proceedings.neurips.cc/paper_files/paper/2010/file/072b030ba126b2f4b2374f342be9ed44-Paper.pdf),
minimize the following criterion with natural logarithms, omitting the
constant in the Gaussian log likelihood.

```text
n * (trace(S @ Theta) - logdet(Theta)) + q * (log(n) + 4 * gamma * log(p))
```

Here q counts undirected edges once and excludes the diagonal. The default
gamma values are 0 (ordinary BIC), 0.5 and 1. In an exact tie the smaller
graph wins, followed by the first occurrence on the path.

### Archived MS-S trials

Run from the repository root with a directory containing
`num_samples_*/seed_*/glasso_path.npz` files produced by `GGM.run_support_paths`.

```sh
python -m GGM.run_ebic /path/to/GGM --gammas 0 0.5 1
```

Outputs go to `EBIC/` under the input directory unless `--output` is given.

- `candidate_scores.csv` records one row per trial, graph and gamma.
  `rho_ranges` stores the first and last sampled penalties for each
  consecutive run of that graph, including runs of length one.
- `selections.csv` contains only the winners. Edge indices start at zero.
- `summary.csv` groups by sample size and gamma. For the MS-S simulation
  with isotropic innovations, `exact_precision_count` compares with the
  population precision support (threshold 1e-10 using unit innovation
  variance). `exact_lambda_count` separately compares with the strictly
  upper-triangular transition edges. Neither is used for selection.
- Each `num_samples_*/seed_*/ebic.npz` includes the input covariance,
  rho grid, mapping to distinct graphs, refitted precisions and masks,
  scores indexed by gamma and candidate, and winning indices and fits.
