"""The recovery simulation, run at a size small enough for a test."""

import numpy as np
import pandas as pd
import pytest

from crosscheck.pls_numpy import bootstrap_paths
from crosscheck.recovery_simulation import (
    draw_survey, interval, model_layout, one_survey, point_estimates, run, summarise)
from data_prep.generate_synthetic_data import STRUCTURAL_MODELS, population_paths

SHARES = ["covers_built_in_pls", "covers_built_in_plsc", "excludes_zero_pls",
          "excludes_zero_plsc", "covers_large_sample_pls",
          "plsc_surveys_with_any_left_out", "plsc_surveys_without_estimate"]


@pytest.fixture(scope="module")
def small_run():
    return run(reps=6, n_boot=30, sizes=[150, 300], seed=1, large_n=3000, workers=1)


def test_one_row_per_path_model_and_sample_size(small_run):
    counts = small_run.groupby(["model", "n"]).size().to_dict()
    assert counts == {("baseline", 150): 5, ("baseline", 300): 5,
                      ("withE", 150): 9, ("withE", 300): 9}
    assert not small_run.isna().any().any()
    for column in SHARES:
        assert small_run[column].between(0, 1).all(), column
    # with 6 surveys every share is a multiple of 1/6
    assert np.allclose((small_run[SHARES] * 6).round(), small_run[SHARES] * 6)


def test_surveys_differ_from_one_another(small_run):
    """Identical surveys would give every estimate a spread of zero."""
    assert (small_run.sd_pls > 0.01).all() and (small_run.sd_plsc > 0.01).all()
    seeds = np.random.SeedSequence([1, 150]).spawn(2)
    first, second = point_estimates(150, seeds[0]), point_estimates(150, seeds[1])
    assert not np.allclose(first["withE"][0], second["withE"][0])
    again = point_estimates(150, np.random.SeedSequence([1, 150]).spawn(2)[0])
    np.testing.assert_array_equal(first["withE"][0], again["withE"][0])


def test_same_seed_gives_the_same_table_with_any_number_of_workers(small_run):
    again = run(reps=6, n_boot=30, sizes=[150, 300], seed=1, large_n=3000, workers=2)
    pd.testing.assert_frame_equal(small_run, again)
    other = run(reps=6, n_boot=30, sizes=[150], seed=2, large_n=3000, workers=1)
    assert not np.allclose(other.mean_pls, small_run[small_run.n == 150].mean_pls)


def test_intervals_of_one_survey_come_from_its_own_resamples():
    """Rebuild one survey's intervals by hand from the same random stream."""
    seed = np.random.SeedSequence([7, 150]).spawn(1)[0]
    survey = one_survey((150, seed, 40))
    frame, rng = draw_survey(150, np.random.SeedSequence([7, 150]).spawn(1)[0])
    for model in STRUCTURAL_MODELS:
        columns, _, member, adjacency = model_layout(model)
        x = frame[columns].to_numpy(dtype=float)
        plain, corrected, stuck = bootstrap_paths(x, member, adjacency, 40, rng)
        np.testing.assert_allclose(survey[model]["plain_ci"],
                                   np.percentile(plain, [2.5, 97.5], axis=0))
        usable = np.isfinite(corrected).all(axis=(1, 2))
        np.testing.assert_allclose(survey[model]["corrected_ci"],
                                   np.percentile(corrected[usable], [2.5, 97.5], axis=0))
        assert survey[model]["left_out"] == pytest.approx(1 - usable.mean())
        assert survey[model]["not_converged"] == stuck / 40
        # the two estimators give different intervals, so they cannot be swapped unnoticed
        assert not np.allclose(survey[model]["plain_ci"], survey[model]["corrected_ci"],
                               equal_nan=True)


def fake_survey(model, value, low, high, corrected=None, left_out=0.0):
    """A survey whose every path has the same estimate and interval."""
    _, constructs, _, adjacency = model_layout(model)
    shape = adjacency.shape
    fill = lambda v: np.where(adjacency, v, 0.0)
    corrected = value + 0.1 if corrected is None else corrected
    return {model: {
        "plain": fill(value), "corrected": fill(corrected),
        "plain_ci": np.stack([fill(low), fill(high)]),
        "corrected_ci": np.stack([fill(low + 0.1), fill(high + 0.1)]),
        "left_out": left_out, "not_converged": 0.25,
    }}


def test_summary_counts_what_it_says_it_counts():
    """Four made-up surveys with hand-checkable answers (baseline model)."""
    model = "baseline"
    _, constructs, _, adjacency = model_layout(model)
    truth = population_paths(model)[("AT", "PBC")]            # 0.4867
    limits = {model: (np.where(adjacency, 0.40, 0.0), np.where(adjacency, 0.47, 0.0))}
    surveys = [
        fake_survey(model, 0.45, 0.35, 0.55),                 # covers 0.4867 and 0.40
        fake_survey(model, 0.41, 0.33, 0.47),                 # misses 0.4867 from below, covers 0.40
        fake_survey(model, 0.60, 0.50, 0.70, left_out=0.2),   # misses 0.4867 from above, misses 0.40
        fake_survey(model, -0.30, -0.50, -0.10, corrected=np.nan),  # excludes zero on the negative side
    ]
    rows = pd.DataFrame(summarise(model, 600, surveys, limits)).set_index(["source", "target"])
    row = rows.loc[("AT", "PBC")]
    estimates = np.array([0.45, 0.41, 0.60, -0.30])
    assert row.built_in == pytest.approx(truth)
    assert row.large_sample_pls == 0.40 and row.large_sample_plsc == 0.47
    assert row.mean_pls == pytest.approx(estimates.mean())
    assert row.bias_pls == pytest.approx(estimates.mean() - truth)
    assert row.sd_pls == pytest.approx(estimates.std(ddof=1))
    assert row.covers_built_in_pls == 0.25
    assert row.covers_large_sample_pls == 0.5
    assert row.excludes_zero_pls == 1.0                       # three above zero, one below
    # the corrected columns use the three surveys that have a corrected estimate
    assert row.plsc_surveys_without_estimate == 0.25
    assert row.mean_plsc == pytest.approx(np.mean([0.55, 0.51, 0.70]))
    assert row.covers_built_in_plsc == pytest.approx(2 / 3)   # 0.45-0.65 and 0.43-0.57 cover it
    assert row.plsc_resamples_left_out == pytest.approx(0.05)
    assert row.plsc_surveys_with_any_left_out == 0.25
    assert row.resamples_not_converged == 0.25
    # an interval that straddles zero does not exclude it
    straddling = [fake_survey(model, 0.02, -0.05, 0.09)] * 2
    flat = pd.DataFrame(summarise(model, 600, straddling, limits))
    assert (flat.excludes_zero_pls == 0).all()


def test_resamples_without_an_estimate_are_left_out_and_counted():
    rng = np.random.default_rng(0)
    draws = rng.normal(0.4, 0.05, size=(200, 2, 2))
    clean, none_left_out = interval(draws)
    assert none_left_out == 0
    broken = draws.copy()
    broken[:10, 0, 1] = np.nan                      # ten resamples failed
    ci, left_out = interval(broken)
    assert left_out == pytest.approx(0.05)
    assert np.isfinite(ci).all()
    np.testing.assert_allclose(ci, np.percentile(draws[10:], [2.5, 97.5], axis=0))
    # counting a failed resample as a miss would have dragged the interval to NaN
    assert np.isnan(np.percentile(broken, [2.5, 97.5], axis=0)).any()
