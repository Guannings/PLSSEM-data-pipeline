"""The independent NumPy implementation of the estimator."""

import numpy as np
import pandas as pd
import pytest

from crosscheck.pls_numpy import (
    _layout, _regressions, bootstrap_paths, consistent_paths, estimate, fit_pls)

BLOCKS = {"X": ["x1", "x2", "x3", "x4"], "M": ["m1", "m2", "m3", "m4"],
          "Y": ["y1", "y2", "y3", "y4"]}
STRUCTURE = {"M": ["X"], "Y": ["X", "M"]}


def toy_data(n=2000, seed=0, noise=0.6):
    """Three constructs with known links, four noisy items each."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    m = 0.6 * x + rng.normal(scale=0.8, size=n)
    y = 0.3 * x + 0.5 * m + rng.normal(scale=0.7, size=n)
    cols = {}
    for name, score in (("x", x), ("m", m), ("y", y)):
        for i in range(1, 5):
            cols[f"{name}{i}"] = score + rng.normal(scale=noise, size=n)
    return pd.DataFrame(cols)


def test_paths_are_regressions_between_the_construct_scores():
    fit = fit_pls(toy_data(), BLOCKS, STRUCTURE)
    corr = fit.correlations
    x, m, y = (fit.constructs.index(c) for c in ("X", "M", "Y"))
    assert fit.paths[("X", "M")] == pytest.approx(corr[x, m])
    expected = np.linalg.solve(corr[np.ix_([x, m], [x, m])], corr[[x, m], y])
    assert fit.paths[("X", "Y")] == pytest.approx(expected[0])
    assert fit.paths[("M", "Y")] == pytest.approx(expected[1])
    assert fit.r_squared["M"] == pytest.approx(corr[x, m] ** 2)
    assert 0 < fit.r_squared["Y"] < 1


def test_estimates_do_not_depend_on_the_scale_of_an_item():
    data = toy_data()
    rescaled = data.copy()
    rescaled["x1"] = rescaled["x1"] * 7 + 100
    rescaled["y3"] = rescaled["y3"] / 3 - 5
    a = fit_pls(data, BLOCKS, STRUCTURE)
    b = fit_pls(rescaled, BLOCKS, STRUCTURE)
    for key in a.paths:
        assert a.paths[key] == pytest.approx(b.paths[key], abs=1e-9)
    for item in a.loadings:
        assert a.loadings[item] == pytest.approx(b.loadings[item], abs=1e-9)


def test_item_noise_shrinks_the_paths_and_the_correction_undoes_it():
    """The mechanism behind results/recovery.csv, on a case small enough to follow."""
    truth = 0.6 / np.sqrt(0.6 ** 2 + 0.8 ** 2)          # X -> M between the scores
    clean = fit_pls(toy_data(n=40_000, noise=0.05), BLOCKS, STRUCTURE)
    noisy = fit_pls(toy_data(n=40_000, noise=1.5), BLOCKS, STRUCTURE)
    assert clean.paths[("X", "M")] == pytest.approx(truth, abs=0.01)
    assert noisy.paths[("X", "M")] < truth - 0.1
    assert noisy.consistent_paths[("X", "M")] == pytest.approx(truth, abs=0.02)
    assert noisy.rho_a["X"] < clean.rho_a["X"] <= 1.0


def test_correction_changes_nothing_when_the_scores_are_perfectly_reliable():
    fit = fit_pls(toy_data(), BLOCKS, STRUCTURE)
    columns = [i for items in BLOCKS.values() for i in items]
    _, _, adjacency = _layout(columns, BLOCKS, STRUCTURE)
    plain = _regressions(fit.correlations, adjacency)[0]
    corrected = consistent_paths(fit.correlations, np.ones(3), adjacency)
    np.testing.assert_allclose(plain, corrected)


def test_bootstrap_is_reproducible_and_centred_on_the_estimate():
    data = toy_data(n=500)
    columns = [i for items in BLOCKS.values() for i in items]
    constructs, member, adjacency = _layout(columns, BLOCKS, STRUCTURE)
    x = data[columns].to_numpy(dtype=float)
    estimate_ = estimate(x, member, adjacency)[0]
    one, one_c, stuck = bootstrap_paths(x, member, adjacency, 200, np.random.default_rng(5))
    two, _, _ = bootstrap_paths(x, member, adjacency, 200, np.random.default_rng(5))
    three, _, _ = bootstrap_paths(x, member, adjacency, 200, np.random.default_rng(6))
    np.testing.assert_array_equal(one, two)
    assert not np.array_equal(one, three)
    assert one.shape == one_c.shape == (200, 3, 3) and stuck == 0
    i, j = constructs.index("M"), constructs.index("Y")
    assert abs(one[:, i, j].mean() - estimate_[i, j]) < 0.02
    # no path in the model, no estimate
    assert np.all(one[:, j, i] == 0)


def test_bootstrap_spread_is_the_sampling_error_of_a_sample_this_size():
    """A resample must have as many rows as the data: half as many inflates the SD by 1.4."""
    data = toy_data(n=800, seed=3)
    columns = [i for items in BLOCKS.values() for i in items]
    constructs, member, adjacency = _layout(columns, BLOCKS, STRUCTURE)
    x = data[columns].to_numpy(dtype=float)
    r = estimate(x, member, adjacency)[0][constructs.index("X"), constructs.index("M")]
    draws, _, _ = bootstrap_paths(x, member, adjacency, 600, np.random.default_rng(1))
    spread = draws[:, constructs.index("X"), constructs.index("M")].std(ddof=1)
    textbook = (1 - r ** 2) / np.sqrt(800)        # standard error of a correlation
    assert 0.8 < spread / textbook < 1.2


def test_a_fit_that_has_not_settled_says_so():
    data = toy_data(n=300)
    assert fit_pls(data, BLOCKS, STRUCTURE).converged
    assert not fit_pls(data, BLOCKS, STRUCTURE, max_iter=1).converged


def test_correction_refuses_impossible_reliabilities_and_correlations():
    blocks = {"X": ["x1", "x2"], "Y": ["y1", "y2"]}
    _, _, adjacency = _layout(["x1", "x2", "y1", "y2"], blocks, {"Y": ["X"]})
    corr = np.array([[1.0, 0.4], [0.4, 1.0]])
    fine = consistent_paths(corr, np.array([0.8, 0.9]), adjacency)
    assert fine[0, 1] == pytest.approx(0.4 / np.sqrt(0.72))
    # a negative reliability, a zero one, and one so small the correlation passes 1
    for reliabilities in ([-0.3, 0.9], [0.0, 0.9], [0.1, 0.9]):
        assert np.isnan(consistent_paths(corr, np.array(reliabilities), adjacency)).all()


def test_missing_values_are_refused():
    data = toy_data(n=100)
    data.loc[3, "m2"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        fit_pls(data, BLOCKS, STRUCTURE)


def test_an_item_with_one_value_is_refused():
    data = toy_data(n=100)
    data["y4"] = 3.0
    with pytest.raises(ValueError, match="no variance"):
        fit_pls(data, BLOCKS, STRUCTURE)
