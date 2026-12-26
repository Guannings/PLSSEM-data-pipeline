"""
A second, independent implementation of the PLS path-model estimator.

The analysis scripts estimate the models with the R package `seminr`. This
file re-implements the same estimator in NumPy from its textbook description
(Mode A outer weights, path-weighting inner scheme), sharing no code with
seminr. It is used for two things:

  * checking the R point estimates against a second implementation
    (tests/test_r_pipeline.py compares the two to six decimals), and
  * the recovery simulation, which refits the model about a million and a
    half times and would be slow through R.

Only what those two uses need is implemented: path coefficients, loadings,
R-squared, rho_A, the consistent-PLS correction of the paths, and a row
bootstrap. Missing values are not handled; the caller passes complete data.

The algorithm, for standardised items X:
  1. Start every construct as the plain sum of its items.
  2. Inner step: replace each construct score by a weighted sum of its
     neighbours in the path model. A predictor of the construct is weighted
     by its regression coefficient, a construct it predicts by its correlation.
  3. Outer step (Mode A): the new weight of an item is its covariance with
     that inner score. Rescale so every construct score has variance one.
  4. Repeat 2-3 until the weights stop changing.
  5. Path coefficients are least-squares regressions between the final scores.
"""

from dataclasses import dataclass

import numpy as np


@dataclass
class PLSFit:
    constructs: list          # construct names, in the order of the matrices below
    paths: dict               # {(source, target): coefficient}
    consistent_paths: dict    # the same after the consistent-PLS correction
    loadings: dict            # {item: loading on its own construct}
    r_squared: dict           # {target: R-squared}
    rho_a: dict               # {construct: Dijkstra-Henseler reliability}
    correlations: np.ndarray  # correlations between construct scores
    iterations: int
    converged: bool           # False if the weights were still moving at max_iter


def _layout(columns, blocks, structure):
    """Membership matrix (items x constructs) and adjacency (source x target)."""
    constructs = list(blocks)
    col = {name: i for i, name in enumerate(columns)}
    member = np.zeros((len(columns), len(constructs)))
    for j, construct in enumerate(constructs):
        member[[col[item] for item in blocks[construct]], j] = 1.0
    adjacency = np.zeros((len(constructs), len(constructs)), dtype=bool)
    for target, sources in structure.items():
        for source in sources:
            adjacency[constructs.index(source), constructs.index(target)] = True
    return constructs, member, adjacency


def _standardise(a):
    a = a - a.mean(axis=0)
    sd = a.std(axis=0, ddof=1)
    if np.any(sd == 0):
        raise ValueError("a column has no variance and cannot be standardised")
    return a / sd


def _regressions(corr, adjacency):
    """Standardised coefficients of every target on its sources, and R-squared."""
    k = corr.shape[0]
    coef = np.zeros((k, k))
    r2 = np.zeros(k)
    for j in np.flatnonzero(adjacency.any(axis=0)):
        s = adjacency[:, j]
        beta = np.linalg.solve(corr[np.ix_(s, s)], corr[s, j])
        coef[s, j] = beta
        r2[j] = beta @ corr[s, j]
    return coef, r2


def estimate(x, member, adjacency, tol=1e-7, max_iter=300):
    """
    Core estimator on a complete numeric array (rows = respondents).

    Returns (path matrix, loading matrix, R-squared, weights, construct
    correlations, iterations). path[i, j] is the coefficient of i -> j.
    """
    n = x.shape[0]
    z = _standardise(np.asarray(x, dtype=float))
    w = member.copy()
    for iteration in range(max_iter + 1):
        y = _standardise(z @ w)
        corr = y.T @ y / (n - 1)
        # inner weights: correlation for constructs this one predicts ...
        inner = corr * adjacency.T
        # ... and regression coefficients for the constructs that predict it
        inner += _regressions(corr, adjacency)[0]
        proxy = _standardise(y @ inner)
        w_new = (z.T @ proxy) / (n - 1) * member
        w_new = w_new / (z @ w_new).std(axis=0, ddof=1)
        change = np.abs(w_new - w).sum()
        w = w_new
        if change < tol:
            break
    y = z @ w
    corr = y.T @ y / (n - 1)
    loadings = (z.T @ y) / (n - 1) * member
    coef, r2 = _regressions(corr, adjacency)
    return coef, loadings, r2, w, corr, iteration


def rho_a(x, member, weights):
    """Dijkstra-Henseler rho_A of each construct (reliability of its score)."""
    z = _standardise(np.asarray(x, dtype=float))
    n = z.shape[0]
    out = np.zeros(member.shape[1])
    for j in range(member.shape[1]):
        items = member[:, j] > 0
        w = weights[items, j]
        s = z[:, items].T @ z[:, items] / (n - 1)
        ww = np.outer(w, w)
        off = lambda m: m - np.diag(np.diag(m))
        out[j] = (w @ w) ** 2 * (w @ off(s) @ w) / (w @ off(ww) @ w)
    return out


def consistent_paths(corr, reliabilities, adjacency):
    """
    Consistent PLS (Dijkstra and Henseler): divide each correlation between two
    construct scores by the square root of the product of their reliabilities,
    then redo the regressions. Undoes the shrinkage caused by item noise.

    The correction has no usable answer when a reliability is zero or negative,
    or when a corrected correlation leaves the range -1 to 1. Both happen when
    a construct's weights break down (some positive, some negative), which
    occurs in small samples for a construct only weakly tied to the others.
    Every path is then returned as NaN.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.sqrt(np.outer(reliabilities, reliabilities))
        adjusted = corr / scale
    np.fill_diagonal(adjusted, 1.0)
    admissible = np.all(reliabilities > 0) and np.all(np.abs(adjusted) <= 1.0)
    if not admissible:                      # NaN entries fail the test above too
        return np.full(corr.shape, np.nan)
    return _regressions(adjusted, adjacency)[0]


def fit_pls(data, blocks, structure, tol=1e-7, max_iter=300):
    """
    Fit a PLS path model.

    data      : pandas DataFrame holding the item columns (others are ignored)
    blocks    : {construct: [item column names]}
    structure : {target construct: [source constructs]}
    """
    columns = [item for items in blocks.values() for item in items]
    x = data[columns].to_numpy(dtype=float)
    if np.isnan(x).any():
        raise ValueError("missing values are not handled here; pass complete data")
    constructs, member, adjacency = _layout(columns, blocks, structure)
    coef, loadings, r2, w, corr, iterations = estimate(x, member, adjacency, tol, max_iter)
    reliab = rho_a(x, member, w)
    coef_c = consistent_paths(corr, reliab, adjacency)
    pairs = [(i, j) for j in range(len(constructs)) for i in range(len(constructs))
             if adjacency[i, j]]
    return PLSFit(
        constructs=constructs,
        paths={(constructs[i], constructs[j]): float(coef[i, j]) for i, j in pairs},
        consistent_paths={(constructs[i], constructs[j]): float(coef_c[i, j]) for i, j in pairs},
        loadings={columns[r]: float(loadings[r, j])
                  for j in range(len(constructs)) for r in np.flatnonzero(member[:, j])},
        r_squared={constructs[j]: float(r2[j]) for j in np.flatnonzero(adjacency.any(axis=0))},
        rho_a={constructs[j]: float(reliab[j]) for j in range(len(constructs))},
        correlations=corr,
        iterations=iterations,
        converged=iterations < max_iter,
    )


def bootstrap_paths(x, member, adjacency, n_boot, rng, tol=1e-7, max_iter=300):
    """
    Row bootstrap: resample respondents with replacement and refit.

    Returns two arrays of shape (n_boot, constructs, constructs), the path
    matrices of every resample and the same after the consistent-PLS
    correction (NaN where it has no usable answer), and the number of
    resamples whose weights had not settled after max_iter rounds. Those are
    kept, as seminr keeps them.
    """
    n = x.shape[0]
    k = member.shape[1]
    plain = np.empty((n_boot, k, k))
    corrected = np.empty((n_boot, k, k))
    not_converged = 0
    for b in range(n_boot):
        sample = x[rng.integers(0, n, n)]
        coef, _, _, w, corr, iterations = estimate(sample, member, adjacency, tol, max_iter)
        not_converged += iterations >= max_iter
        plain[b] = coef
        corrected[b] = consistent_paths(corr, rho_a(sample, member, w), adjacency)
    return plain, corrected, int(not_converged)
