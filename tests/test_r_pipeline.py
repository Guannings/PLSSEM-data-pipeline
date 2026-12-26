"""
The R analysis itself. These tests need R with seminr; see conftest.py.

Three kinds of check:
  * `fresh_r_run` runs both R scripts on regenerated synthetic data with 100
    bootstrap resamples. Point estimates do not depend on the number of
    resamples, so they must equal the committed tables in results/.
  * `urban_rerun` repeats the urban script with the committed settings
    (5,000 resamples). The bootstrap is seeded per resample, so every column
    must come out the same: intervals, p-values, the Holm correction, the
    HTMT bounds, the effects and the verdicts.
  * Short R snippets feed the functions data built to trip each check: a
    missing answer, a wrong-signed path, an item on the wrong construct, two
    constructs that are one, a difference that is really there.
"""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import RESULTS, md5, run
from crosscheck.pls_numpy import fit_pls
from data_prep.generate_synthetic_data import CONSTRUCTS, STRUCTURAL_MODELS

pytestmark = pytest.mark.r

TABLES = ["groups", "quality", "paths", "htmt", "effects", "group_differences"]
MODEL_CONSTRUCTS = {"baseline": ["AT", "SN", "PBC", "BI"],
                    "withE": ["AT", "SN", "PBC", "BI", "E"]}
KEYS = {
    "groups": ["Survey", "Group"],
    "paths": ["Survey", "Group", "Model", "From", "To"],
    "quality": ["Survey", "Group", "Model", "Construct"],
    "htmt": ["Survey", "Group", "Model", "Construct_1", "Construct_2"],
    "effects": ["Survey", "Group", "Model", "From", "To", "Effect"],
    "group_differences": ["Survey", "Split", "Model", "From", "To"],
}
# columns that do not depend on the bootstrap
POINT_ESTIMATES = {
    "groups": ["N", "Unassigned_on_split", "Status"],
    "paths": ["Beta", "f2", "VIF"],
    "quality": ["Cronbach_alpha", "CR_rhoC", "rhoA", "AVE", "R_squared", "Adj_R_squared",
                "Min_loading", "Items_below_loading_limit", "Max_item_VIF",
                "Items_loading_higher_elsewhere", "FL_sqrt_AVE", "FL_max_correlation",
                "FL_ok"],
    "htmt": ["HTMT"],
    "effects": ["Estimate"],
    "group_differences": ["Beta_a", "Beta_b", "Difference"],
}


def r_script(tmp_path, code, env=None, expect_failure=False):
    """Run a few lines of R from the repo root."""
    script = tmp_path / "snippet.R"
    script.write_text('source("analysis/plssem_functions.R")\n' + code)
    if not expect_failure:
        return run(["Rscript", str(script)], env=env)
    import os
    import subprocess
    from conftest import ROOT
    done = subprocess.run(["Rscript", str(script)], cwd=ROOT, capture_output=True,
                          text=True, env=dict(os.environ, **(env or {})))
    assert done.returncode != 0, "the R snippet was expected to stop with an error"
    return done.stderr


def assert_same(fresh, kept, columns, label):
    assert list(fresh.index) == list(kept.index), label
    for column in columns:
        if pd.api.types.is_numeric_dtype(kept[column]):
            gap = (fresh[column] - kept[column]).abs().max()
            assert not gap > 2e-6, (label, column, gap)
            assert fresh[column].isna().equals(kept[column].isna()), (label, column)
        else:
            assert fresh[column].fillna("").tolist() == kept[column].fillna("").tolist(), (
                label, column)


def committed_inputs_are_the_synthetic_data(synthetic_dir, prefix):
    committed = json.loads((RESULTS / f"{prefix}_run_info.json").read_text())
    for entry in committed["inputs"].values():
        assert md5(synthetic_dir / entry["file"]) == entry["md5"], (
            "the regenerated synthetic data differs from the data behind results/")
    return committed


@pytest.fixture(scope="session")
def urban_rerun(need_r, synthetic_dir, tmp_path_factory):
    """The urban script again, with the settings the committed tables record."""
    committed = committed_inputs_are_the_synthetic_data(synthetic_dir, "urban")
    out = tmp_path_factory.mktemp("urban_rerun")
    run(["Rscript", "analysis/run_metro_grouping.R"],
        env={"PLSSEM_NBOOT": str(committed["bootstrap_resamples"]),
             "PLSSEM_SEED": str(committed["seed"]),
             "PLSSEM_DATA_DIR": str(synthetic_dir), "PLSSEM_OUT_DIR": str(out)})
    return out


# ------------------------------------------------------- the scripts as run
def test_fresh_run_writes_every_table(fresh_r_run):
    for prefix in ("demographics", "urban"):
        for table in TABLES:
            frame = pd.read_csv(fresh_r_run / f"{prefix}_{table}.csv")
            assert len(frame) > 0, (prefix, table)
        assert (fresh_r_run / f"{prefix}_report.xlsx").stat().st_size > 10_000
        info = json.loads((fresh_r_run / f"{prefix}_run_info.json").read_text())
        assert info["bootstrap_resamples"] == 100 and info["seed"] == 42
        paths = pd.read_csv(fresh_r_run / f"{prefix}_paths.csv")
        assert (paths.Resamples_used == 100).all()


@pytest.mark.parametrize("prefix", ["demographics", "urban"])
def test_point_estimates_equal_the_committed_results(fresh_r_run, synthetic_dir, prefix):
    committed_inputs_are_the_synthetic_data(synthetic_dir, prefix)
    for table, columns in POINT_ESTIMATES.items():
        fresh = pd.read_csv(fresh_r_run / f"{prefix}_{table}.csv").set_index(KEYS[table])
        kept = pd.read_csv(RESULTS / f"{prefix}_{table}.csv").set_index(KEYS[table])
        assert_same(fresh, kept, columns, f"{prefix}_{table}")


def test_rerun_with_the_committed_settings_reproduces_every_column(urban_rerun):
    """Intervals, p-values, corrections and verdicts, not only point estimates."""
    for table in TABLES:
        fresh = pd.read_csv(urban_rerun / f"urban_{table}.csv")
        kept = pd.read_csv(RESULTS / f"urban_{table}.csv")
        assert list(fresh.columns) == list(kept.columns), table
        columns = [c for c in kept.columns if c not in KEYS[table]]
        assert_same(fresh.set_index(KEYS[table]), kept.set_index(KEYS[table]), columns,
                    f"urban_{table}")


def test_workbook_does_not_carry_the_login_name(fresh_r_run):
    import re
    import zipfile
    core = zipfile.ZipFile(fresh_r_run / "urban_report.xlsx").read("docProps/core.xml").decode()
    authors = re.findall(r"<dc:creator>(.*?)</dc:creator>", core) + re.findall(
        r"<cp:lastModifiedBy>(.*?)</cp:lastModifiedBy>", core)
    assert authors and set(authors) == {"plssem-data-pipeline"}


def test_second_implementation_reproduces_the_r_estimates(fresh_r_run, surveys):
    paths = pd.read_csv(fresh_r_run / "demographics_paths.csv")
    quality = pd.read_csv(fresh_r_run / "demographics_quality.csv")
    halves = {"full": lambda d: d, "city1": lambda d: d[d.City == 1],
              "female": lambda d: d[d.Gender == 2], "agehi": lambda d: d[d.Age >= 4]}
    compared = 0
    for survey, frame in surveys.items():
        for group, pick in halves.items():
            for model, structure in STRUCTURAL_MODELS.items():
                blocks = {c: [f"{c}{i}" for i in range(1, CONSTRUCTS[c] + 1)]
                          for c in MODEL_CONSTRUCTS[model]}
                fit = fit_pls(pick(frame), blocks, structure)
                rows = paths[(paths.Survey == survey) & (paths.Group == group)
                             & (paths.Model == model)]
                assert len(rows) == len(fit.paths) and rows.N.iloc[0] == len(pick(frame))
                for row in rows.itertuples():
                    assert fit.paths[(row.From, row.To)] == pytest.approx(row.Beta, abs=2e-6)
                    compared += 1
                rows = quality[(quality.Survey == survey) & (quality.Group == group)
                               & (quality.Model == model)]
                for row in rows.itertuples():
                    assert fit.rho_a[row.Construct] == pytest.approx(row.rhoA, abs=2e-6)
                    assert min(fit.loadings[f"{row.Construct}{i}"]
                               for i in range(1, CONSTRUCTS[row.Construct] + 1)
                               ) == pytest.approx(row.Min_loading, abs=2e-6)
                    if not pd.isna(row.R_squared):
                        assert fit.r_squared[row.Construct] == pytest.approx(
                            row.R_squared, abs=2e-6)
    assert compared == 2 * 4 * (5 + 9)


def test_corrected_estimates_match_the_r_package_too(need_r, synthetic_dir, surveys, tmp_path):
    """The recovery check's corrected paths against seminr's own consistent PLS."""
    out = tmp_path / "plsc.csv"
    r_script(tmp_path, f"""
df <- read.csv("{synthetic_dir / 'survey_b_clean.csv'}", fileEncoding = "UTF-8-BOM")
factors <- do.call(constructs, lapply(MODELS$withE$constructs, function(name) {{
  reflective(name, multi_items(name, 1:ITEM_COUNTS[[name]]))
}}))
model <- quietly(estimate_pls(df, factors, MODELS$withE$structure))
coef <- model$path_coef
rows <- which(coef != 0, arr.ind = TRUE)
write.csv(data.frame(From = rownames(coef)[rows[, 1]], To = colnames(coef)[rows[, 2]],
                     Beta = coef[rows]), "{out}", row.names = FALSE)
""")
    blocks = {c: [f"{c}{i}" for i in range(1, CONSTRUCTS[c] + 1)]
              for c in MODEL_CONSTRUCTS["withE"]}
    fit = fit_pls(surveys["survey_b"], blocks, STRUCTURAL_MODELS["withE"])
    table = pd.read_csv(out)
    assert len(table) == 9
    for row in table.itertuples():
        assert fit.consistent_paths[(row.From, row.To)] == pytest.approx(row.Beta, abs=1e-9)
        assert abs(fit.consistent_paths[(row.From, row.To)]
                   - fit.paths[(row.From, row.To)]) > 1e-4


def test_urban_split_covers_everyone_in_the_synthetic_data(fresh_r_run):
    groups = pd.read_csv(fresh_r_run / "urban_groups.csv")
    assert sorted(groups.Group.unique()) == ["lower", "metro"]
    assert (groups.groupby("Survey").N.sum() == 600).all()
    assert (groups.Unassigned_on_split == 0).all()


# ----------------------------------------------- data built to trip a check
def test_respondent_with_a_missing_answer_joins_neither_half(need_r, tmp_path):
    out = tmp_path / "groups.csv"
    r_script(tmp_path, f"""
df <- data.frame(City     = c(1, 2, NA, 1, 2, NA,  2),
                 District = c(3, 1,  2, NA, 20, 5, NA),
                 Gender   = c(1, 2,  1, NA,  2, 1,  2),
                 Income   = c(1, 4, NA,  6,  2, 3,  5))
g <- c(build_groups(df, SPLITS[c("city", "gender", "income")]),
       build_groups(df, URBAN_SPLIT, include_full = FALSE))
tab <- data.frame(label = names(g),
                  blank_rows = vapply(g, function(x) sum(is.na(x$rows)), 1L),
                  unassigned = vapply(g, function(x) as.integer(x$unassigned), 1L),
                  rows = vapply(g, function(x) paste(x$rows, collapse = " "), ""))
write.csv(tab, "{out}", row.names = FALSE)
""")
    tab = pd.read_csv(out, dtype={"rows": str}).set_index("label")
    assert (tab.blank_rows == 0).all()
    assert tab.loc["full", "rows"] == "1 2 3 4 5 6 7"
    assert tab.loc["city1", "rows"] == "1 4" and tab.loc["city2", "rows"] == "2 5 7"
    assert tab.loc["city1", "unassigned"] == 2
    assert tab.loc["male", "rows"] == "1 3 6" and tab.loc["female", "rows"] == "2 5 7"
    assert tab.loc["male", "unassigned"] == 1
    assert tab.loc["inclo", "rows"] == "1 5 6" and tab.loc["inchi", "rows"] == "2 4 7"
    assert tab.loc["inclo", "unassigned"] == 1
    # urban split: city 1 (whatever the district), or city 2 in a listed district.
    # Row 7 is in city 2 with no district, so it cannot be placed and is left out.
    assert tab.loc["metro", "rows"] == "1 2 4" and tab.loc["lower", "rows"] == "5"
    assert tab.loc["metro", "unassigned"] == 3


def test_split_on_a_column_the_data_lacks_stops_with_a_clear_message(need_r, tmp_path):
    message = r_script(tmp_path, """
df <- data.frame(City = c(1, 2), Gender = c(1, 2))
build_groups(df, SPLITS["income"])
""", expect_failure=True)
    assert "no column named Income" in message


def test_subgroup_under_fifty_is_skipped_and_its_split_not_compared(need_r, synthetic_dir,
                                                                    tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    frame = pd.read_csv(synthetic_dir / "survey_a_clean.csv", encoding="utf-8-sig")
    women = frame.index[frame.Gender == 2]
    frame.loc[women[30:], "Gender"] = 1                      # 30 women are left
    frame.to_csv(data_dir / "survey_a_clean.csv", index=False, encoding="utf-8-sig")
    out = tmp_path / "out"
    r_script(tmp_path, f"""
tabs <- run_survey("survey_a", SPLITS[c("gender", "city")], include_full = FALSE)
dir.create("{out}")
write.csv(tabs$groups, "{out}/groups.csv", row.names = FALSE)
write.csv(tabs$paths, "{out}/paths.csv", row.names = FALSE)
write.csv(tabs$group_differences, "{out}/differences.csv", row.names = FALSE)
""", env={"PLSSEM_NBOOT": "50", "PLSSEM_DATA_DIR": str(data_dir)})
    groups = pd.read_csv(out / "groups.csv").set_index("Group")
    assert groups.loc["female", "N"] == 30
    assert groups.loc["female", "Status"] == "skipped: too few rows"
    assert groups.loc["male", "Status"] == "estimated"
    assert "female" not in set(pd.read_csv(out / "paths.csv").Group)
    assert set(pd.read_csv(out / "differences.csv").Split) == {"city"}


def test_significant_path_with_the_wrong_sign_is_not_supported(need_r, synthetic_dir,
                                                                tmp_path):
    """Reverse every BI item: paths into BI turn negative and stay 'significant'."""
    out = tmp_path / "paths.csv"
    r_script(tmp_path, f"""
df <- read.csv("{synthetic_dir / 'survey_a_clean.csv'}", fileEncoding = "UTF-8-BOM")
bi <- paste0("BI", 1:12)
df[bi] <- 6 - df[bi]
write.csv(table_paths(fit_model(df, "baseline")), "{out}", row.names = FALSE)
""", env={"PLSSEM_NBOOT": "100"})
    paths = pd.read_csv(out)
    into_bi = paths[paths.To == "BI"]
    assert len(into_bi) == 3
    assert (into_bi.Beta < 0).all() and (into_bi.CI_high < 0).all()
    assert (into_bi.t_value.abs() > 1.96).all()          # the old rule said "yes"
    assert (into_bi.Sig != "ns").all()
    assert (into_bi.Supported == "no").all()
    assert (paths[paths.To == "PBC"].Supported == "yes").all()


def test_item_filed_under_the_wrong_construct_is_reported(need_r, synthetic_dir, tmp_path):
    """Swap the answers to AT1 and BI1: each now belongs to the other construct."""
    out = tmp_path / "quality.csv"
    r_script(tmp_path, f"""
df <- read.csv("{synthetic_dir / 'survey_a_clean.csv'}", fileEncoding = "UTF-8-BOM")
swap <- df$AT1; df$AT1 <- df$BI1; df$BI1 <- swap
write.csv(table_quality(fit_model(df, "baseline")), "{out}", row.names = FALSE)
""", env={"PLSSEM_NBOOT": "50"})
    quality = pd.read_csv(out).set_index("Construct")
    assert quality.loc["AT", "Items_loading_higher_elsewhere"] == 1
    assert quality.loc["BI", "Items_loading_higher_elsewhere"] == 1
    assert quality.loc["SN", "Items_loading_higher_elsewhere"] == 0
    assert quality.loc["AT", "Items_below_loading_limit"] >= 1
    assert quality.loc["AT", "Min_loading"] < 0.5


def test_two_constructs_that_are_one_fail_discriminant_validity(need_r, synthetic_dir,
                                                                tmp_path):
    """Replace every SN item by the matching AT item with a little noise added."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    frame = pd.read_csv(synthetic_dir / "survey_a_clean.csv", encoding="utf-8-sig")
    rng = np.random.default_rng(0)
    for i in range(1, 13):
        nudge = rng.choice([-1, 0, 1], size=len(frame), p=[0.15, 0.7, 0.15])
        frame[f"SN{i}"] = (frame[f"AT{i}"] + nudge).clip(1, 5)
    frame.to_csv(data_dir / "survey_a_clean.csv", index=False, encoding="utf-8-sig")
    out = tmp_path / "out"
    r_script(tmp_path, f"""
df <- read.csv("{data_dir / 'survey_a_clean.csv'}", fileEncoding = "UTF-8-BOM")
fit <- fit_model(df, "baseline")
dir.create("{out}")
write.csv(table_quality(fit), "{out}/quality.csv", row.names = FALSE)
write.csv(table_htmt(fit), "{out}/htmt.csv", row.names = FALSE)
""", env={"PLSSEM_NBOOT": "100"})
    quality = pd.read_csv(out / "quality.csv").set_index("Construct")
    assert quality.loc["AT", "FL_ok"] == "no" and quality.loc["SN", "FL_ok"] == "no"
    assert quality.loc["BI", "FL_ok"] == "yes"
    htmt = pd.read_csv(out / "htmt.csv").set_index(["Construct_1", "Construct_2"])
    assert htmt.loc[("AT", "SN"), "HTMT"] > 0.95
    assert htmt.loc[("AT", "SN"), "Below_limit"] == "no"
    assert htmt.loc[("PBC", "BI"), "Below_limit"] == "yes"
    assert htmt.loc[("PBC", "BI"), "CI_low"] < htmt.loc[("PBC", "BI"), "HTMT"] < htmt.loc[
        ("PBC", "BI"), "Upper_95_one_sided"] <= htmt.loc[("PBC", "BI"), "CI_high"]


def test_comparison_finds_a_difference_that_is_really_there(need_r, synthetic_dir, tmp_path):
    """
    Positive control. For the women, shuffle the PBC answers among respondents:
    nothing leads to PBC for them any more, while the men are untouched.
    """
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    frame = pd.read_csv(synthetic_dir / "survey_a_clean.csv", encoding="utf-8-sig")
    women = frame.index[frame.Gender == 2]
    pbc = [f"PBC{i}" for i in range(1, 13)]
    frame.loc[women, pbc] = frame.loc[women, pbc].sample(frac=1, random_state=1).to_numpy()
    frame.to_csv(data_dir / "survey_a_clean.csv", index=False, encoding="utf-8-sig")
    out = tmp_path / "differences.csv"
    r_script(tmp_path, f"""
tabs <- run_survey("survey_a", SPLITS, include_full = FALSE)
d <- tabs$group_differences
d$p_holm <- ave(d$p_value, d$Model, FUN = function(p) p.adjust(p, "holm"))
write.csv(d, "{out}", row.names = FALSE)
""", env={"PLSSEM_NBOOT": "200", "PLSSEM_DATA_DIR": str(data_dir)})
    d = pd.read_csv(out)
    assert d.groupby("Model").size().to_dict() == {"baseline": 40, "withE": 72}
    gender = d[d.Split == "gender"].set_index(["Model", "From", "To"])
    # the two largest built-in differences survive the correction ...
    for model in ("baseline", "withE"):
        at_pbc = gender.loc[(model, "AT", "PBC")]
        pbc_bi = gender.loc[(model, "PBC", "BI")]
        assert 0.52 < at_pbc.Difference < 0.62 and at_pbc.p_holm < 0.001      # "about 0.57"
        assert 0.38 < pbc_bi.Difference < 0.48 and pbc_bi.p_holm < 0.01       # "about 0.43"
        # ... with 200 resamples, where a p-value counted from the draws could
        # not get below 2/201 and so could never pass a correction over 72
        assert at_pbc.p_value < 2 / 201 / 72
        # the third is real too, and is narrowly missed: README, section 4
        sn_pbc = gender.loc[(model, "SN", "PBC")]
        assert 0.32 < sn_pbc.Difference < 0.38                                 # "about 0.35"
        assert 0.10 < sn_pbc.SE < 0.12                                         # "0.11"
        assert sn_pbc.p_value < 0.002 and 0.05 < sn_pbc.p_holm < 0.08
    # the splits that were left alone stay quiet
    others = d[d.Split != "gender"]
    assert (others.p_holm > 0.05).all()


def test_model_with_nothing_mediated_has_no_effects_table(need_r, synthetic_dir, tmp_path):
    out = tmp_path / "answer.txt"
    r_script(tmp_path, f"""
df <- read.csv("{synthetic_dir / 'survey_a_clean.csv'}", fileEncoding = "UTF-8-BOM")
model <- quietly(estimate_pls(df, measurement_model(c("AT", "BI")),
                              relationships(paths(from = "AT", to = "BI"))))
boot <- quietly(bootstrap_model(model, nboot = 30, cores = 1, seed = 1))
effects <- table_effects(list(boot_summary = summary(boot)))
writeLines(if (is.null(effects)) "none" else "some", "{out}")
""")
    assert out.read_text().strip() == "none"


def test_tracked_results_folder_refuses_other_data(need_r, synthetic_dir, tmp_path):
    """results/ may only be overwritten by a run on the data it was made from."""
    tracked = tmp_path / "results"
    tracked.mkdir()
    record = {"inputs": {s: {"file": f"{s}_clean.csv", "md5": "0" * 32, "rows": 600}
                         for s in ("survey_a", "survey_b")}}
    (tracked / "demographics_run_info.json").write_text(json.dumps(record))
    env = {"PLSSEM_DATA_DIR": str(synthetic_dir), "PLSSEM_OUT_DIR": str(tracked)}
    message = r_script(tmp_path, 'guard_tracked_results("demographics")\n', env=env,
                       expect_failure=True)
    assert "reserved for the synthetic run" in message
    # the same data as recorded is let through, and so is any other folder
    for survey in ("survey_a", "survey_b"):
        record["inputs"][survey]["md5"] = md5(synthetic_dir / f"{survey}_clean.csv")
    (tracked / "demographics_run_info.json").write_text(json.dumps(record))
    r_script(tmp_path, 'guard_tracked_results("demographics")\n', env=env)
    elsewhere = tmp_path / "r_results"
    elsewhere.mkdir()
    (elsewhere / "demographics_run_info.json").write_text(json.dumps(
        {"inputs": {s: {"md5": "0" * 32} for s in ("survey_a", "survey_b")}}))
    r_script(tmp_path, 'guard_tracked_results("demographics")\n',
             env=dict(env, PLSSEM_OUT_DIR=str(elsewhere)))
