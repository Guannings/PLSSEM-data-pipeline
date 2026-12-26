"""The synthetic-data generator and the cleaning step."""

import numpy as np
import pandas as pd

from data_prep.clean_survey_data import clean_frame
from data_prep.generate_synthetic_data import (
    BI_COEF, CONSTRUCTS, DEMOGRAPHICS, PBC_COEF, RESIDUAL_SD, STRUCTURAL_MODELS,
    make_dataset, population_paths)

ITEMS = [f"{c}{i}" for c, k in CONSTRUCTS.items() for i in range(1, k + 1)]


def test_generator_writes_the_documented_schema():
    df = make_dataset(300, np.random.default_rng(7))
    assert DEMOGRAPHICS["District"] == list(range(1, 25))
    assert len(ITEMS) == 61
    assert list(df.columns) == ITEMS + list(DEMOGRAPHICS) + ["Unnamed: 0", "Unnamed: 99"]
    assert df[ITEMS].isin([1, 2, 3, 4, 5]).all().all()
    for column, codes in DEMOGRAPHICS.items():
        assert df[column].isin(codes).all()


def test_generator_adds_the_duplicates_and_junk_the_cleaner_removes():
    raw = make_dataset(300, np.random.default_rng(7))
    assert len(raw) == 300 + 3
    clean, junk, duplicates = clean_frame(raw)
    assert junk == ["Unnamed: 0", "Unnamed: 99"]
    assert duplicates == 3
    assert len(clean) == 300
    assert list(clean.columns) == ITEMS + list(DEMOGRAPHICS)
    assert not clean.duplicated().any()


def test_generator_is_reproducible_for_a_seed():
    a = make_dataset(200, np.random.default_rng(11))
    b = make_dataset(200, np.random.default_rng(11))
    c = make_dataset(200, np.random.default_rng(12))
    pd.testing.assert_frame_equal(a, b)
    assert not a[ITEMS].equals(c[ITEMS])


def test_cleaner_keeps_respondents_who_differ_in_one_answer():
    frame = pd.DataFrame({"AT1": [1, 1, 1], "AT2": [2, 2, 3], "Unnamed: 5": [None] * 3})
    clean, junk, duplicates = clean_frame(frame)
    assert junk == ["Unnamed: 5"]
    assert duplicates == 1
    assert clean.to_dict("list") == {"AT1": [1, 1], "AT2": [2, 3]}


def test_built_in_paths_match_a_regression_on_the_construct_scores():
    """population_paths is algebra; check it against brute force."""
    rng = np.random.default_rng(3)
    n = 400_000
    score = {c: rng.normal(0, 1, n) for c in ("AT", "SN", "E")}
    score["PBC"] = sum(b * score[c] for c, b in PBC_COEF.items()) + rng.normal(0, RESIDUAL_SD, n)
    score["BI"] = sum(b * score[c] for c, b in BI_COEF.items()) + rng.normal(0, RESIDUAL_SD, n)
    z = {c: (v - v.mean()) / v.std() for c, v in score.items()}
    for model, structure in STRUCTURAL_MODELS.items():
        built_in = population_paths(model)
        for target, sources in structure.items():
            x = np.column_stack([z[s] for s in sources])
            beta = np.linalg.lstsq(x, z[target], rcond=None)[0]
            for source, b in zip(sources, beta):
                assert abs(built_in[(source, target)] - b) < 0.006, (model, source, target)


def test_built_in_paths_have_the_values_the_readme_quotes():
    with_e = population_paths("withE")
    assert round(with_e[("AT", "PBC")], 2) == 0.49
    assert round(with_e[("SN", "PBC")], 2) == 0.38
    assert round(with_e[("PBC", "BI")], 2) == 0.43
    assert with_e[("E", "AT")] == 0 and with_e[("E", "SN")] == 0
    # leaving E out of the model changes what the BI equation should return
    assert round(population_paths("baseline")[("PBC", "BI")], 2) == 0.48
