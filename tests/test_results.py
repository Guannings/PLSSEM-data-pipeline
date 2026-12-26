"""
The committed tables in results/, and the numbers the README quotes from them.

Nothing here needs R: the tables are read as files. The README's tables and
sentences are rebuilt from the result files and must appear in the README
word for word, so a rerun that changes a number fails here until the README
is updated. tests/test_r_pipeline.py ties the tables themselves to the code.
"""

import json
import math
import re
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from conftest import RESULTS, ROOT, md5
from crosscheck.pls_numpy import fit_pls
from crosscheck.recovery_simulation import model_layout, point_estimates
from data_prep.generate_synthetic_data import (
    CONSTRUCTS, DEMOGRAPHICS, STRUCTURAL_MODELS, population_paths)
from figures.draw_path_diagrams import PATHS_GEOM, draw_diagram, label_text, load_paths

README = (ROOT / "README.md").read_text(encoding="utf-8")
MODEL_CONSTRUCTS = {"baseline": ["AT", "SN", "PBC", "BI"],
                    "withE": ["AT", "SN", "PBC", "BI", "E"]}
PATH_ORDER = [("AT", "PBC"), ("SN", "PBC"), ("E", "PBC"), ("AT", "BI"), ("SN", "BI"),
              ("PBC", "BI"), ("E", "BI"), ("E", "AT"), ("E", "SN")]


def table(name):
    return pd.read_csv(RESULTS / f"{name}.csv")


def run_info(prefix):
    return json.loads((RESULTS / f"{prefix}_run_info.json").read_text())


def holm(p):
    """Holm's step-down correction, written out so R's p.adjust is not trusted blindly."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    m = len(p)
    stepped = np.maximum.accumulate(np.minimum(1.0, (m - np.arange(m)) * p[order]))
    out = np.empty(m)
    out[order] = stepped
    return out


def percent(share):
    return f"{100 * share:.0f}%"


# ---------------------------------------------------------------- provenance
def test_results_were_made_from_the_synthetic_data(synthetic_dir):
    for prefix in ("demographics", "urban"):
        info = run_info(prefix)
        assert info["bootstrap_resamples"] == 5000 and info["seed"] == 42
        assert sorted(info["inputs"]) == ["survey_a", "survey_b"]
        for entry in info["inputs"].values():
            assert entry["rows"] == 600
            assert md5(synthetic_dir / entry["file"]) == entry["md5"], (
                "results/ was not produced from the synthetic data")
        assert (table(f"{prefix}_paths").Resamples_used == 5000).all()


def test_results_hold_summaries_only():
    """No table in results/ may carry a respondent-level column."""
    answers = re.compile(r"^(AT|SN|PBC|BI|E)\d+$")
    files = sorted(RESULTS.glob("*.csv"))
    assert len(files) == 13
    for path in files:
        frame = pd.read_csv(path)
        assert not [c for c in frame.columns if answers.match(c)], path.name
        assert not set(frame.columns) & set(DEMOGRAPHICS), path.name
        assert len(frame) < 700, path.name
    assert (RESULTS / "path_diagram.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


# ------------------------------------------------------------ internal checks
def test_every_group_is_accounted_for():
    groups = table("demographics_groups")
    assert len(groups) == 34 and (groups.Status == "estimated").all()
    for _, survey in groups.groupby("Survey"):
        assert survey[survey.Group == "full"].N.iloc[0] == 600
        halves = survey[survey.Group != "full"]
        assert halves.Split.nunique() == 8
        for _, pair in halves.groupby("Split"):
            assert len(pair) == 2
            assert pair.N.sum() + pair.Unassigned_on_split.iloc[0] == 600
    urban = table("urban_groups")
    assert (urban.groupby("Survey").N.sum() == 600).all()


def test_table_sizes():
    assert len(table("demographics_paths")) == 2 * 17 * (5 + 9)
    assert len(table("demographics_quality")) == 2 * 17 * (4 + 5)
    assert len(table("demographics_htmt")) == 2 * 17 * (6 + 10)
    assert len(table("demographics_group_differences")) == 2 * 8 * (5 + 9)
    assert len(table("urban_paths")) == 2 * 2 * (5 + 9)
    assert len(table("urban_group_differences")) == 2 * (5 + 9)


@pytest.mark.parametrize("prefix", ["demographics", "urban"])
def test_supported_means_right_sign_and_interval_clear_of_zero(prefix):
    paths = table(f"{prefix}_paths")
    rule = (paths.Beta > 0) & (paths.CI_low > 0)
    assert (rule == (paths.Supported == "yes")).all()
    assert (paths.CI_low <= paths.Beta).all() and (paths.Beta <= paths.CI_high).all()
    # the stars follow the bootstrap t-value
    stars = np.select([paths.p_value < 0.001, paths.p_value < 0.01, paths.p_value < 0.05],
                      ["***", "**", "*"], "ns")
    assert (stars == paths.Sig).all()
    # (the table is rounded to six decimals, hence the tolerances)
    assert np.allclose(paths.t_value, paths.Beta / paths.Boot_SD, rtol=1e-4, atol=1e-4)
    normal = NormalDist()
    p = np.array([2 * normal.cdf(-abs(t)) for t in paths.t_value])
    assert np.abs(p - paths.p_value).max() < 2e-6


@pytest.mark.parametrize("prefix", ["demographics", "urban"])
def test_group_comparison_is_what_it_says(prefix):
    d = table(f"{prefix}_group_differences")
    np.testing.assert_allclose(d.Difference, d.Beta_a - d.Beta_b, atol=2e-6)
    np.testing.assert_allclose(d.z_value, d.Difference / d.SE, rtol=2e-4, atol=2e-5)
    normal = NormalDist()
    p = np.array([2 * normal.cdf(-abs(z)) for z in d.z_value])
    assert np.abs(p - d.p_value).max() < 2e-5
    for _, family in d.groupby(["Survey", "Model"]):
        assert np.abs(holm(family.p_value) - family.p_holm).max() < 1e-4
    # the interval comes from the same draws as the standard error
    assert ((d.CI_low <= d.Difference) & (d.Difference <= d.CI_high)).all()
    width = (d.CI_high - d.CI_low) / d.SE
    assert width.between(3.5, 4.4).all()                 # about 2 x 1.96 standard errors
    assert ((d.Supported_a != d.Supported_b) == (d.Verdicts_differ == "yes")).all()
    # the verdict columns repeat the paths table
    paths = table(f"{prefix}_paths").set_index(["Survey", "Group", "Model", "From", "To"])
    for row in d.itertuples():
        for group, beta, verdict in ((row.Group_a, row.Beta_a, row.Supported_a),
                                     (row.Group_b, row.Beta_b, row.Supported_b)):
            source = paths.loc[(row.Survey, group, row.Model, row.From, row.To)]
            assert source.Beta == pytest.approx(beta, abs=2e-6)
            assert source.Supported == verdict


def test_two_halves_were_resampled_independently():
    """
    If draw i of both halves used the same resampling pattern, the standard
    error of a difference would drift from the two halves' own standard errors.
    """
    d = table("demographics_group_differences")
    paths = table("demographics_paths").set_index(["Survey", "Group", "Model", "From", "To"])
    ratio = []
    for row in d.itertuples():
        a = paths.loc[(row.Survey, row.Group_a, row.Model, row.From, row.To)].Boot_SD
        b = paths.loc[(row.Survey, row.Group_b, row.Model, row.From, row.To)].Boot_SD
        ratio.append(row.SE / math.hypot(a, b))
    ratio = np.array(ratio)
    assert abs(ratio.mean() - 1) < 0.01
    assert ratio.std() < 0.03


@pytest.mark.parametrize("prefix", ["demographics", "urban"])
def test_htmt_bound_sits_at_or_above_the_estimate(prefix):
    h = table(f"{prefix}_htmt")
    assert (h.CI_low <= h.Upper_95_one_sided).all()
    assert (h.Upper_95_one_sided <= h.CI_high).all()
    assert (h.Upper_95_one_sided >= h.HTMT).all()
    assert ((h.Upper_95_one_sided < 0.85) == (h.Below_limit == "yes")).all()


def test_effects_add_up():
    for prefix in ("demographics", "urban"):
        e = table(f"{prefix}_effects")
        wide = e.pivot_table(index=["Survey", "Group", "Model", "From", "To"],
                             columns="Effect", values="Estimate")
        np.testing.assert_allclose(wide["total"], wide["direct"] + wide["indirect"],
                                   atol=3e-6)
        # the direct effect is the path coefficient
        paths = table(f"{prefix}_paths").set_index(["Survey", "Group", "Model", "From", "To"])
        np.testing.assert_allclose(wide["direct"], paths.loc[wide.index, "Beta"], atol=2e-6)
    # AT -> BI goes through PBC only, so its indirect effect is a product of two paths
    paths = table("demographics_paths").set_index(["Survey", "Group", "Model", "From", "To"])
    wide = table("demographics_effects").pivot_table(
        index=["Survey", "Group", "Model", "From", "To"], columns="Effect", values="Estimate")
    for (survey, group, model, source, target), row in wide.iterrows():
        if model == "baseline":
            product = (paths.loc[(survey, group, model, source, "PBC")].Beta
                       * paths.loc[(survey, group, model, "PBC", target)].Beta)
            assert row["indirect"] == pytest.approx(product, abs=3e-6)


def test_second_implementation_reproduces_the_committed_estimates(surveys):
    """R wrote results/; NumPy, sharing no code with it, must agree."""
    paths = table("demographics_paths")
    quality = table("demographics_quality")
    halves = {"full": lambda d: d, "city2": lambda d: d[d.City == 2],
              "male": lambda d: d[d.Gender == 1], "inclo": lambda d: d[d.Income <= 3]}
    for survey, frame in surveys.items():
        for group, pick in halves.items():
            for model, structure in STRUCTURAL_MODELS.items():
                blocks = {c: [f"{c}{i}" for i in range(1, CONSTRUCTS[c] + 1)]
                          for c in MODEL_CONSTRUCTS[model]}
                fit = fit_pls(pick(frame), blocks, structure)
                assert fit.converged
                rows = paths[(paths.Survey == survey) & (paths.Group == group)
                             & (paths.Model == model)]
                assert len(rows) == len(fit.paths) and rows.N.iloc[0] == len(pick(frame))
                for row in rows.itertuples():
                    assert fit.paths[(row.From, row.To)] == pytest.approx(row.Beta, abs=2e-6)
                rows = quality[(quality.Survey == survey) & (quality.Group == group)
                               & (quality.Model == model)]
                for row in rows.itertuples():
                    assert fit.rho_a[row.Construct] == pytest.approx(row.rhoA, abs=2e-6)


# ------------------------------------------------------------------- figure
def test_figure_shows_the_numbers_in_the_paths_table(tmp_path):
    paths, n = load_paths(RESULTS / "demographics_paths.csv", "survey_b", "female")
    kept = table("demographics_paths")
    kept = kept[(kept.Survey == "survey_b") & (kept.Group == "female")
                & (kept.Model == "baseline")].set_index(["From", "To"])
    assert n == kept.N.iloc[0] and set(paths) == set(PATHS_GEOM)
    for key, (coef, sig, supported) in paths.items():
        row = kept.loc[tuple(key.split("->"))]
        assert coef == row.Beta and sig == row.Sig and supported == (row.Supported == "yes")
    assert label_text(0.4049, "***") == "0.40***" and label_text(-0.031, "ns") == "-0.03"
    # every baseline path is supported in the committed run, so make one that is not
    edited = table("demographics_paths")
    weak = ((edited.Survey == "survey_b") & (edited.Group == "female")
            & (edited.Model == "baseline") & (edited.From == "AT") & (edited.To == "BI"))
    assert weak.sum() == 1
    edited.loc[weak, ["Beta", "Sig", "Supported"]] = [0.03, "ns", "no"]
    edited.to_csv(tmp_path / "paths.csv", index=False)
    changed, _ = load_paths(tmp_path / "paths.csv", "survey_b", "female")
    assert changed["AT->BI"] == (0.03, "ns", False)
    assert all(supported for key, (_, _, supported) in changed.items() if key != "AT->BI")
    picture = tmp_path / "diagram.png"
    draw_diagram("test", changed, picture)
    assert picture.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    with pytest.raises(FileNotFoundError, match="not found"):
        load_paths(tmp_path / "nothing.csv", "survey_a", "full")
    with pytest.raises(ValueError, match="no rows"):
        load_paths(RESULTS / "demographics_paths.csv", "survey_a", "nobody")


# ------------------------------------------------------------------ recovery
def test_recovery_table_matches_its_settings():
    settings = json.loads((RESULTS / "recovery.json").read_text())
    assert settings["surveys_per_sample_size"] == 500
    assert settings["bootstrap_resamples"] == 500
    assert settings["sample_sizes"] == [150, 300, 600]
    assert settings["large_survey_size"] == 200_000
    recovery = table("recovery")
    assert len(recovery) == 3 * (5 + 9)
    assert (recovery.plsc_surveys_without_estimate == 0).all()
    assert (recovery.resamples_not_converged < 0.001).all()
    # shares of 500 surveys are multiples of 1/500
    for column in ("covers_built_in_pls", "covers_built_in_plsc", "excludes_zero_pls",
                   "covers_large_sample_pls"):
        assert np.allclose((recovery[column] * 500).round(), recovery[column] * 500)


def test_committed_recovery_averages_follow_from_the_seeds():
    """
    Redo every survey of the committed simulation without its bootstrap (a few
    seconds) and require the average estimates in results/recovery.csv.
    """
    settings = json.loads((RESULTS / "recovery.json").read_text())
    recovery = table("recovery").set_index(["model", "n", "source", "target"])
    for n in settings["sample_sizes"]:
        seeds = np.random.SeedSequence([settings["seed"], n]).spawn(
            settings["surveys_per_sample_size"])
        fits = [point_estimates(n, seed) for seed in seeds]
        for model in STRUCTURAL_MODELS:
            _, constructs, _, _ = model_layout(model)
            for (source, target), built_in in population_paths(model).items():
                i, j = constructs.index(source), constructs.index(target)
                row = recovery.loc[(model, n, source, target)]
                plain = np.array([fit[model][0][i, j] for fit in fits])
                corrected = np.array([fit[model][1][i, j] for fit in fits])
                assert row.built_in == pytest.approx(built_in, abs=1e-6)
                assert row.mean_pls == pytest.approx(plain.mean(), abs=2e-6)
                assert row.sd_pls == pytest.approx(plain.std(ddof=1), abs=2e-6)
                assert row.bias_pls == pytest.approx(plain.mean() - built_in, abs=2e-6)
                assert row.mean_plsc == pytest.approx(corrected.mean(), abs=2e-6)
                assert row.bias_plsc == pytest.approx(corrected.mean() - built_in, abs=2e-6)


# ----------------------------------------------------- the README's numbers
def recovery_rows(n=600, model="withE"):
    r = table("recovery")
    r = r[(r.model == model) & (r.n == n)].set_index(["source", "target"])
    rows = []
    for source, target in PATH_ORDER:
        x = r.loc[(source, target)]
        rows.append(f"| {source} → {target} | {x.built_in:.3f} | {x.mean_pls:.3f} | "
                    f"{percent(x.covers_built_in_pls)} | {x.mean_plsc:.3f} | "
                    f"{percent(x.covers_built_in_plsc)} |")
    return rows


def measurement_rows():
    q = table("demographics_quality")
    q = q[(q.Group == "full") & (q.Model == "withE")].set_index(["Survey", "Construct"])
    rows = []
    for construct in ["AT", "SN", "PBC", "BI", "E"]:
        a, b = q.loc[("survey_a", construct)], q.loc[("survey_b", construct)]
        cells = [f"{a[c]:.{d}f} / {b[c]:.{d}f}" for c, d in
                 (("Cronbach_alpha", 3), ("CR_rhoC", 3), ("AVE", 3), ("Min_loading", 3),
                  ("Max_item_VIF", 2))]
        rows.append(f"| {construct} | " + " | ".join(cells) + " |")
    return rows


def path_rows(survey="survey_a", group="full", model="baseline"):
    p = table("demographics_paths")
    p = p[(p.Survey == survey) & (p.Group == group) & (p.Model == model)]
    p = p.set_index(["From", "To"])
    rows = []
    for source, target in [x for x in PATH_ORDER if x in p.index]:
        x = p.loc[(source, target)]
        rows.append(f"| {source} → {target} | {x.Beta:.3f} | {x.CI_low:.3f} to "
                    f"{x.CI_high:.3f} | {x.f2:.3f} | {x.Supported} |")
    return rows


def readme_facts():
    """Every sentence-level number the README quotes, as it is written there."""
    facts = {}
    q = table("demographics_quality")
    p = table("demographics_paths")
    d = table("demographics_group_differences")
    e = table("demographics_effects")
    u = table("urban_group_differences")
    r = table("recovery")
    h_full = table("demographics_htmt")
    h = pd.concat([h_full, table("urban_htmt")])

    # --- section 1: recovery
    with_e = r[r.model == "withE"]
    at600 = with_e[with_e.n == 600].set_index(["source", "target"])
    at150 = with_e[with_e.n == 150].set_index(["source", "target"])
    strong = [("AT", "PBC"), ("SN", "PBC"), ("PBC", "BI")]
    short = [-100 * at600.loc[k].bias_pls / at600.loc[k].built_in for k in strong]
    facts["shortfall"] = f"{math.floor(min(short))} to {math.ceil(max(short))}% too small"
    base = r[(r.model == "baseline") & (r.n == 600)].set_index(["source", "target"])
    x = base.loc[("AT", "BI")]
    facts["shifted effect"] = (f"AT → BI comes out {100 * x.bias_pls / x.built_in:.0f}% too "
                               f"large ({x.mean_pls:.3f} against {x.built_in:.3f})")
    key = ("AT", "PBC")
    facts["large survey"] = (f"gives {at600.loc[key].large_sample_pls:.3f} for AT → PBC "
                             f"against a built-in {at600.loc[key].built_in:.3f}")
    facts["coverage 600"] = (f"contains the built-in AT → PBC in only "
                             f"{percent(at600.loc[key].covers_built_in_pls)} of the surveys")
    facts["coverage 150"] = (f"at 150 respondents, in "
                             f"{percent(at150.loc[key].covers_built_in_pls)}")
    own = r.covers_large_sample_pls
    facts["own target"] = (f"contain it {percent(own.min())} to {percent(own.max())} of the "
                           f"time over all sample sizes and both models, "
                           f"{percent(own.mean())} on average")
    nonzero = at600[at600.built_in != 0]
    worst = math.ceil(1000 * nonzero.bias_plsc.abs().max()) / 1000
    facts["corrected bias"] = f"within {worst:.3f} of the built-in values"
    facts["corrected coverage"] = (f"{percent(nonzero.covers_built_in_plsc.min())} to "
                                   f"{percent(nonzero.covers_built_in_plsc.max())}")
    left_out = with_e[with_e.n == 150].plsc_resamples_left_out.iloc[0]
    facts["left out"] = f"{100 * left_out:.1f}% of the resamples gave no usable answer"
    zero = with_e[with_e.built_in == 0].excludes_zero_pls
    assert len(zero) == 6
    facts["false alarms"] = (f"exclude zero in {percent(zero.min())} to {percent(zero.max())} "
                             f"of the surveys ({percent(zero.mean())} on average)")
    baseline_value = population_paths("baseline")[("PBC", "BI")]
    extended_value = population_paths("withE")[("PBC", "BI")]
    facts["two targets"] = f"(PBC → BI {baseline_value:.3f} rather than {extended_value:.3f})"

    # --- section 2: measurement
    full = q[(q.Group == "full") & (q.Model == "withE")]
    low = full.groupby("Survey").Items_below_loading_limit.sum()
    facts["low loadings"] = (f"{low['survey_a']} of the 61 items in survey A and "
                             f"{low['survey_b']} in survey B load below 0.708")
    weak = q[q.AVE < 0.5]
    facts["low AVE"] = (f"{len(weak)} of the {len(q)} construct rows, "
                        f"{(weak.Construct == 'PBC').sum()} of them PBC")
    top = h_full[(h_full.Group == "full") & (h_full.Model == "withE")].sort_values("HTMT").iloc[-1]
    assert {top.Construct_1, top.Construct_2} == {"PBC", "BI"}
    letter = {"survey_a": "A", "survey_b": "B"}[top.Survey]
    facts["HTMT full"] = (f"is {top.HTMT:.3f} (PBC and BI, survey {letter}), with a one-sided "
                          f"95% bootstrap bound of {top.Upper_95_one_sided:.3f}")
    assert (h.Below_limit == "yes").all()
    facts["HTMT all"] = (f"Over both runs ({len(h)} rows: every pair, group and model) the "
                         f"largest bound is {h.Upper_95_one_sided.max():.3f}")
    outside = h[h.HTMT < h.CI_low]
    assert set(outside.Construct_1) | set(outside.Construct_2) == {"AT", "SN", "E"}
    facts["HTMT interval"] = f"In {len(outside)} of those rows"
    assert (q.FL_ok == "yes").all() and q.Items_loading_higher_elsewhere.sum() == 0
    facts["VIF"] = (f"the largest item VIF is {q.Max_item_VIF.max():.2f} and the largest "
                    f"structural VIF {p.VIF.max():.2f}")

    # --- section 3: paths
    ind = e[(e.Survey == "survey_a") & (e.Group == "full") & (e.Model == "baseline")
            & (e.From == "AT") & (e.To == "BI")].set_index("Effect")
    facts["indirect"] = (f"the indirect effect of AT on BI is {ind.Estimate['indirect']:.3f} "
                         f"(interval {ind.CI_low['indirect']:.3f} to "
                         f"{ind.CI_high['indirect']:.3f}), on top of the direct "
                         f"{ind.Estimate['direct']:.3f}")
    assert ((p.Sig != "ns") == (p.Supported == "yes")).all()   # "they agree in every row"

    # --- section 4: subgroups (extended model only: the baseline repeats five paths)
    ext = d[d.Model == "withE"]
    facts["comparisons"] = (f"that is {len(ext)} comparisons, of which "
                            f"**{(ext.p_value < 0.05).sum()} have p < 0.05**")
    facts["chance"] = f"about {0.05 * len(ext):.0f}"
    assert (d.p_holm < 0.05).sum() == 0 and (u.p_holm < 0.05).sum() == 0
    facts["holm"] = f"the smallest corrected p-value is {ext.p_holm.min():.2f}"
    facts["verdicts"] = f"In {(ext.Verdicts_differ == 'yes').sum()} of those comparisons"
    u_ext = u[u.Model == "withE"]
    facts["urban"] = (f"{(u_ext.p_value < 0.05).sum()} of {len(u_ext)} comparisons is below "
                      f"0.05 before the correction and none after "
                      f"(smallest corrected p-value {u_ext.p_holm.min():.2f})")
    family = len(ext) // 2                                   # comparisons per survey
    needed = NormalDist().inv_cdf(1 - 0.05 / family / 2)
    facts["blunt"] = (f"the standard error of a difference averages {ext.SE.mean():.2f}, and "
                      f"the correction over {family} comparisons asks for a difference of "
                      f"{needed:.1f} standard errors")
    facts["detectable"] = f"has to be about {needed * ext.SE.mean():.2f}"
    return facts


def test_readme_tables_are_the_committed_tables():
    for row in recovery_rows() + measurement_rows() + path_rows():
        assert row in README, row


def test_readme_sentences_quote_the_committed_numbers():
    for name, text in readme_facts().items():
        assert text in README, f"{name}: expected the README to say '{text}'"
    assert "500 synthetic surveys of 600" in README
    assert "One survey of 200,000 respondents" in README


def test_readme_claims_about_the_other_recovery_rows_hold():
    """'show the same pattern': strong paths short at every size, in both models."""
    r = table("recovery")
    strong = r[r.built_in > 0.3]
    assert len(strong) == 3 * (3 + 3)
    assert (strong.bias_pls < -0.015).all() and (strong.bias_plsc.abs() < 0.011).all()
    assert (strong[strong.n == 600].covers_built_in_pls < 0.86).all()
    assert (strong.covers_built_in_plsc > 0.91).all()
    # coverage of the built-in value falls as the sample grows
    for _, path in strong.groupby(["model", "source", "target"]):
        by_size = path.sort_values("n").covers_built_in_pls.tolist()
        assert by_size[0] > by_size[1] > by_size[2]
    assert (r[r.n == 600].plsc_resamples_left_out < 0.0001).all()


def test_readme_no_longer_makes_the_withdrawn_claims():
    lowered = README.lower()
    before_corrections = lowered.split("## corrections")[0]
    assert "publication-ready results" not in before_corrections
    assert "independent cross-validation" not in before_corrections
    assert "illustrative placeholders" not in lowered
    assert "crossval/" not in README
    # nothing is asserted about the study the pipeline was first written for
    for phrase in ("original study", "original analysis"):
        assert phrase not in before_corrections, phrase
    # the legal text was moved below the overview, not shortened
    disclaimer = README[README.index("## Important Disclaimer"):]
    assert disclaimer.count("\n### ") == 7 and "RELEASING THE AUTHOR" in disclaimer
    assert README.index("## What a run on the synthetic data shows") < README.index(
        "## Important Disclaimer")
